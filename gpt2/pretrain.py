"""在已经用 GPT-2 词表编码的分片上，从零预训练 124M GPT-2。"""

import argparse
import json
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path

import torch

from gpt2.model import GPT2
from gpt2.performance import monitor_training
from gpt2.shards import TokenShards
from gpt2.snapshots import open_archive, save_snapshot, snapshot_steps
from gpt2.training import (
    TrainConfig, atomic_save, capture_rng, evaluate_batches, learning_rate,
    make_optimizer, restore_rng, update_parameters,
)


VOCAB_SIZE = 50_257
BLOCK_SIZE = 1_024
TOKENS_PER_STEP = 524_288
CHECKPOINT_FORMAT = "gpt2-pretrain-v1"


def shard_batches(
    shards: TokenShards, start: int, batch_size: int, block_size: int, count: int,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """从全局偏移 start 依次读 count 个微批。输入和目标均为 (B,T)。"""
    width = batch_size * block_size
    for index in range(count):
        yield shards.batch(start + index * width, batch_size, block_size)


def checkpoint_signature(
    config: TrainConfig, vocab_size: int, train: TokenShards, val: TokenShards,
) -> dict:
    """记录决定训练进度的数据与配置。有效批固定时，可以重新划分微批。"""
    settings = asdict(config)
    del settings["batch_size"], settings["accumulation_steps"]
    return {
        "train_manifest_sha256": train.fingerprint,
        "val_manifest_sha256": val.fingerprint,
        "config": settings,
        "vocab_size": vocab_size,
        "tokens_per_step": config.block_size * config.batch_size * config.accumulation_steps,
    }


def save_pretrain_checkpoint(
    path: Path, model: GPT2, optimizer: torch.optim.Optimizer, step: int, signature: dict,
    archive_id: str | None = None,
) -> None:
    """保存整个参数更新完成后的状态。next_token 指向下一步的第一个输入。"""
    state = {
        "format": CHECKPOINT_FORMAT,
        "signature": signature,
        "step": step,
        "next_token": step * signature["tokens_per_step"],
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        **capture_rng(model.embeddings.wte.weight.device),
    }
    if archive_id is not None:
        state["archive_id"] = archive_id
    atomic_save(path, state)


def read_pretrain_checkpoint(path: Path, signature: dict) -> dict:
    """把断点读到 CPU，先核对清单、日程与 token 游标，再交给训练器恢复。"""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format") != CHECKPOINT_FORMAT or state.get("signature") != signature:
        raise ValueError("pretraining checkpoint format, configuration or shard manifests differ")
    step = state["step"]
    if type(step) is not int or not 0 <= step <= signature["config"]["steps"]:
        raise ValueError("invalid saved optimizer step")
    if state["next_token"] != step * signature["tokens_per_step"]:
        raise ValueError("saved token cursor differs from the completed step count")
    return state


def run_pretraining(
    train_manifest: Path, val_manifest: Path, checkpoint: Path, config: TrainConfig,
    device: torch.device, *, vocab_size: int = VOCAB_SIZE, resume: bool = False,
    stop_after: int | None = None, eval_interval: int = 250, eval_batches: int = 16,
    checkpoint_interval: int = 250, eval_batch_size: int = 4, snapshot_dir: Path | None = None,
) -> None:
    """在分片上训练一段，按间隔评估、保存并监测。断点只落在完整的更新之后。"""
    end = config.steps if stop_after is None else stop_after
    if not 1 <= end <= config.steps or min(eval_interval, eval_batches, checkpoint_interval, eval_batch_size) < 1:
        raise ValueError("invalid stop step, evaluation settings or checkpoint interval")
    if checkpoint.exists() and not resume:
        raise FileExistsError(f"{checkpoint} already exists; choose a new path or use --resume")

    train, val = TokenShards(train_manifest), TokenShards(val_manifest)
    signature = checkpoint_signature(config, vocab_size, train, val)
    tokens_per_step = signature["tokens_per_step"]
    # 下一 token 是最后一条监督标签，因此 N 个输入需要 N+1 个 token。
    if end * tokens_per_step + 1 > len(train):
        raise ValueError(f"training shards contain at most {(len(train) - 1) // tokens_per_step} complete steps")
    if eval_batches * eval_batch_size * config.block_size + 1 > len(val):
        raise ValueError("validation shards are too short for the requested evaluation batches")

    state = read_pretrain_checkpoint(checkpoint, signature) if resume else None
    start = state["step"] if state is not None else 0
    if end <= start:
        raise ValueError("stop step must be after the loaded checkpoint")
    steps_to_save = snapshot_steps(config.steps) if snapshot_dir is not None else set()
    archive_id = None
    if snapshot_dir is not None:
        archive_id = open_archive(snapshot_dir, signature, steps_to_save, state)
    elif state is not None and state.get("archive_id"):
        raise ValueError("resuming this run requires its --snapshot-dir")
    torch.manual_seed(config.seed)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    with torch.device(device):
        model = GPT2(
            vocab_size=vocab_size, max_seq_len=config.block_size, embedding_dim=config.embedding_dim,
            num_heads=config.num_heads, num_layers=config.num_layers, use_sdpa=True,
        )
    optimizer = make_optimizer(model, config)
    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        restore_rng(state, model.embeddings.wte.weight.device)
        del state  # 释放加载时的权重副本与已搬到设备的 AdamW 状态。

    metadata = {
        "device": str(device), "parameters": sum(p.numel() for p in model.parameters()),
        "start_step": start, "end_step": end, "tokens_per_step": tokens_per_step,
        "start_token": start * tokens_per_step, "start_shard": train.locate(start * tokens_per_step),
        "train_tokens": len(train), "val_tokens": len(val), "vocab_size": vocab_size,
        "train_manifest_sha256": train.fingerprint, "val_manifest_sha256": val.fingerprint,
        "config": asdict(config), "eval_batch_size": eval_batch_size, "eval_batches": eval_batches,
        "eval_interval": eval_interval, "checkpoint_interval": checkpoint_interval,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
    }
    with monitor_training(checkpoint, device, metadata) as performance:
        for step in range(start, end + 1):
            metrics = {"step": step, "tokens_seen": step * tokens_per_step}
            if step > start:
                position = (step - 1) * tokens_per_step
                with performance.measure("update", step):
                    batches = shard_batches(
                        train, position, config.batch_size, config.block_size, config.accumulation_steps,
                    )
                    metrics["train_loss"] = update_parameters(model, optimizer, batches, config, step)
                metrics.update(lr=learning_rate(step, config), read_from=train.locate(position))
            if step == start or step == end or step % eval_interval == 0:
                with performance.measure("evaluation", step):
                    batches = shard_batches(val, 0, eval_batch_size, config.block_size, eval_batches)
                    metrics["val_loss"] = evaluate_batches(model, batches)
            if step in steps_to_save and (step > start or not resume):
                with performance.measure("snapshot", step):
                    save_snapshot(snapshot_dir, model, step, signature, archive_id)
            if step > start and (step == end or step % checkpoint_interval == 0):
                with performance.measure("checkpoint", step):
                    save_pretrain_checkpoint(checkpoint, model, optimizer, step, signature, archive_id)
            performance.record("progress", **metrics)
            print(json.dumps(metrics | {"elapsed_s": performance.timing()["elapsed_s"]}), flush=True)


def main() -> None:
    """指定清单与训练段落。--steps 定义整条日程，--stop-after 控制本次停在哪一步。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--snapshot-dir", type=Path, help="历史权重目录，正式长训及续训时指定同一份持久存储")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--steps", type=int, default=19_073)
    parser.add_argument("--warmup-steps", type=int, default=715)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--batch-size", type=int, default=8, help="微批序列数，总批量保留 524288 token")
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--checkpoint-interval", type=int, default=250)
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    parser.add_argument("--deterministic", action="store_true", help="CUDA 上还需预设 CUBLAS_WORKSPACE_CONFIG=:4096:8")
    args = parser.parse_args()
    width = args.batch_size * BLOCK_SIZE
    if width < 1 or TOKENS_PER_STEP % width:
        parser.error("--batch-size must divide the 512 sequences in a full batch")
    config = TrainConfig(
        block_size=BLOCK_SIZE, num_layers=12, num_heads=12, embedding_dim=768,
        steps=args.steps, warmup_steps=args.warmup_steps, batch_size=args.batch_size,
        accumulation_steps=TOKENS_PER_STEP // width, peak_lr=6e-4, min_lr=6e-5,
    )
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
    run_pretraining(
        args.train_manifest, args.val_manifest, args.checkpoint, config, torch.device(args.device),
        resume=args.resume, stop_after=args.stop_after, eval_interval=args.eval_interval,
        eval_batches=args.eval_batches, checkpoint_interval=args.checkpoint_interval, snapshot_dir=args.snapshot_dir,
    )


if __name__ == "__main__":
    main()
