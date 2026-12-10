"""在已经用 GPT-2 词表编码的分片上，从零预训练 124M GPT-2。

单卡直接运行 `python -m gpt2.pretrain ...`；单机多卡用
`torchrun --standalone --nproc_per_node=N -m gpt2.pretrain ...`，按数据并行（DDP）切分每步的微批。
"""

import argparse
import json
import os
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from gpt2.model import GPT2
from gpt2.performance import monitor_training
from gpt2.shards import TokenShards
from gpt2.snapshots import open_archive, save_snapshot, snapshot_steps
from gpt2.training import (
    TrainConfig, atomic_save, batch_loss, capture_rng, evaluate_batches, learning_rate,
    load_optimizer_state, make_optimizer, restore_rng,
)


VOCAB_SIZE = 50_257  # GPT-2 tokenizer 的真实词表，数据里的编号都小于它。
# 输出层补到 128 的倍数，矩阵乘法能整块对齐 GPU。多出的 47 行从不作为输入或目标，
# 分析、评测和生成前用 gpt2.snapshots.trim_vocab 切回 VOCAB_SIZE。
MODEL_VOCAB_SIZE = 50_304
BLOCK_SIZE = 1_024
TOKENS_PER_STEP = 524_288
# 固定版本的 FineWeb-Edu 训练清单共 9,853,755,380 个 token，只够 18,794 个完整更新；
# 数据只过一遍，不像 build-nanogpt 那样回到开头补满 19,073 步。
TRAIN_STEPS = 18_794
CHECKPOINT_FORMAT = "gpt2-pretrain-v1"


@dataclass(frozen=True)
class Distributed:
    """本进程在数据并行中的位置。单进程训练时 rank=0、world_size=1。"""

    rank: int = 0
    world_size: int = 1

    @property
    def is_main(self) -> bool:
        """只有 0 号进程写断点、快照和终端输出。"""
        return self.rank == 0

    def mean(self, value: torch.Tensor) -> torch.Tensor:
        """各进程标量的平均值。每个进程分到的样本数相同，平均后等于全体样本的均值。"""
        if self.world_size == 1:
            return value
        total = value.detach().clone()
        dist.all_reduce(total)  # 默认求和；gloo 不支持 AVG。
        return total / self.world_size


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
    """记录决定训练进度的数据与配置。有效批固定时，可以重新划分微批或改变卡数。"""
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


def retained_checkpoint_path(checkpoint: Path, step: int) -> Path:
    """长期保留的完整断点放在主断点旁边的目录，不被后续保存覆盖。"""
    return checkpoint.with_name(checkpoint.name + ".retained") / f"step-{step:06d}.pt"


def update_parameters(
    net: torch.nn.Module, model: GPT2, optimizer: torch.optim.Optimizer,
    batches: Iterator[tuple[torch.Tensor, torch.Tensor]], config: TrainConfig, step: int,
    distributed: Distributed,
) -> tuple[float, float]:
    """做一次参数更新，返回全体微批的平均 loss 和裁剪前的全局梯度范数。

    net 是实际前向的模块（可能经 torch.compile 和 DDP 包装），model 是底层 GPT2。
    本进程只处理分到的 accumulation_steps / world_size 个 (B,T) 微批，每个按
    1/本进程微批数缩放；DDP 再对各进程梯度取平均，结果等于全体微批的平均梯度。
    多卡时只在最后一个微批的反向传播里同步梯度，前面的微批只在本卡累积。
    """
    net.train()
    rate = learning_rate(step, config)
    for group in optimizer.param_groups:
        group["lr"] = rate
    optimizer.zero_grad(set_to_none=True)
    local_steps = config.accumulation_steps // distributed.world_size
    losses = []
    for index, (x, y) in enumerate(batches):
        if distributed.world_size > 1:
            net.require_backward_grad_sync = index == local_steps - 1
        loss = batch_loss(net, x, y)  # 本微批 B×T 个目标的平均 loss。
        (loss / local_steps).backward()
        losses.append(loss.detach())
    if len(losses) != local_steps:
        raise ValueError("microbatch count differs from this process's share of accumulation_steps")
    # 梯度已在各进程间平均，裁剪和记录的都是全局梯度范数，每个进程得到同一个值。
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip, error_if_nonfinite=True)
    optimizer.step()
    return distributed.mean(torch.stack(losses).mean()).item(), norm.item()


def run_pretraining(
    train_manifest: Path, val_manifest: Path, checkpoint: Path, config: TrainConfig,
    device: torch.device, *, vocab_size: int = MODEL_VOCAB_SIZE, resume: bool = False,
    stop_after: int | None = None, eval_interval: int = 250, eval_batches: int = 16,
    checkpoint_interval: int = 250, eval_batch_size: int = 4, snapshot_dir: Path | None = None,
    retain_interval: int | None = None, compile_model: bool = False,
    distributed: Distributed = Distributed(),
) -> None:
    """在分片上训练一段，按间隔评估、保存并监测。断点只落在完整的更新之后。

    多进程时每步的 accumulation_steps 个微批按进程号连续切分，验证批同样均分；
    只有 0 号进程保存主断点、长期断点和历史快照。
    """
    end = config.steps if stop_after is None else stop_after
    if not 1 <= end <= config.steps or min(eval_interval, eval_batches, checkpoint_interval, eval_batch_size) < 1:
        raise ValueError("invalid stop step, evaluation settings or checkpoint interval")
    if retain_interval is not None and retain_interval < 1:
        raise ValueError("retain_interval must be positive")
    world = distributed.world_size
    if config.accumulation_steps % world or eval_batches % world:
        raise ValueError("accumulation_steps and eval_batches must divide evenly across processes")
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
    if snapshot_dir is not None and distributed.is_main:
        archive_id = open_archive(snapshot_dir, signature, steps_to_save, state)
    elif snapshot_dir is None and state is not None and state.get("archive_id"):
        raise ValueError("resuming this run requires its --snapshot-dir")
    torch.manual_seed(config.seed)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    with torch.device(device):
        model = GPT2(
            vocab_size=vocab_size, max_seq_len=config.block_size, embedding_dim=config.embedding_dim,
            num_heads=config.num_heads, num_layers=config.num_layers, use_sdpa=True,
        )
    # CUDA 上用融合 AdamW：数学上与默认实现相同，把各参数的更新合进少数几个内核（12-11 加速表单卡约快 5%）。
    fused_adamw = device.type == "cuda"
    optimizer = make_optimizer(model, config, fused=fused_adamw)
    if state is not None:
        model.load_state_dict(state["model"])
        load_optimizer_state(optimizer, state["optimizer"], fused=fused_adamw)  # 旧断点存的是普通 AdamW。
        restore_rng(state, model.embeddings.wte.weight.device)
        del state  # 释放加载时的权重副本与已搬到设备的 AdamW 状态。

    # 先编译再包 DDP；评估直接用编译后的模型，不经过 DDP。
    compiled = torch.compile(model) if compile_model else model
    net = compiled
    if world > 1:
        net = DistributedDataParallel(compiled, device_ids=[device.index] if device.type == "cuda" else None)
    local_steps = config.accumulation_steps // world
    local_evals = eval_batches // world
    width = config.batch_size * config.block_size
    eval_width = eval_batch_size * config.block_size

    metadata = {
        "device": str(device), "parameters": sum(p.numel() for p in model.parameters()),
        "start_step": start, "end_step": end, "tokens_per_step": tokens_per_step,
        "start_token": start * tokens_per_step, "start_shard": train.locate(start * tokens_per_step),
        "train_tokens": len(train), "val_tokens": len(val), "vocab_size": vocab_size,
        "train_manifest_sha256": train.fingerprint, "val_manifest_sha256": val.fingerprint,
        "config": asdict(config), "eval_batch_size": eval_batch_size, "eval_batches": eval_batches,
        "eval_interval": eval_interval, "checkpoint_interval": checkpoint_interval,
        "retain_interval": retain_interval, "compile": compile_model, "fused_adamw": fused_adamw,
        "rank": distributed.rank, "world_size": world,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
    }
    with monitor_training(checkpoint, device, metadata) as performance:
        for step in range(start, end + 1):
            metrics = {"step": step, "tokens_seen": step * tokens_per_step}
            if step > start:
                position = (step - 1) * tokens_per_step
                with performance.measure("update", step):
                    batches = shard_batches(
                        train, position + distributed.rank * local_steps * width,
                        config.batch_size, config.block_size, local_steps,
                    )
                    loss, norm = update_parameters(net, model, optimizer, batches, config, step, distributed)
                metrics.update(
                    train_loss=loss, grad_norm=norm, lr=learning_rate(step, config),
                    read_from=train.locate(position),
                )
            if step == start or step == end or step % eval_interval == 0:
                with performance.measure("evaluation", step):
                    batches = shard_batches(
                        val, distributed.rank * local_evals * eval_width,
                        eval_batch_size, config.block_size, local_evals,
                    )
                    # NCCL 只能归约 GPU 上的张量，标量要放回训练设备。
                    metrics["val_loss"] = distributed.mean(
                        torch.tensor(evaluate_batches(compiled, batches), device=device),
                    ).item()
            if distributed.is_main:
                if step in steps_to_save and (step > start or not resume):
                    with performance.measure("snapshot", step):
                        save_snapshot(snapshot_dir, model, step, signature, archive_id)
                if step > start and (step == end or step % checkpoint_interval == 0):
                    with performance.measure("checkpoint", step):
                        save_pretrain_checkpoint(checkpoint, model, optimizer, step, signature, archive_id)
                if step > start and retain_interval is not None and step % retain_interval == 0:
                    with performance.measure("checkpoint", step):
                        save_pretrain_checkpoint(
                            retained_checkpoint_path(checkpoint, step), model, optimizer, step, signature, archive_id,
                        )
            performance.record("progress", **metrics)
            if distributed.is_main:
                print(json.dumps(metrics | {"elapsed_s": performance.timing()["elapsed_s"]}), flush=True)


def main() -> None:
    """指定清单与训练段落。--steps 定义整条日程，--stop-after 控制本次停在哪一步。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--snapshot-dir", type=Path, help="历史权重目录，正式长训及续训时指定同一份持久存储")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--steps", type=int, default=TRAIN_STEPS)
    parser.add_argument("--warmup-steps", type=int, default=715)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--batch-size", type=int, default=8, help="每张卡一次前向的序列数，总批量保留 524288 token")
    parser.add_argument("--vocab-size", type=int, default=MODEL_VOCAB_SIZE, help="模型输出层行数，不小于 50257")
    parser.add_argument("--eval-interval", type=int, default=250)
    # 默认每次评估 640 × 16 × 1024 = 10,485,760 个 token，与 build-nanogpt 的 8 卡验证量相同。
    parser.add_argument("--eval-batches", type=int, default=640)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--checkpoint-interval", type=int, default=250)
    parser.add_argument("--retain-interval", type=int, default=1000, help="每隔这么多步另存一份不被覆盖的完整断点")
    parser.add_argument("--compile", action="store_true", help="用 torch.compile 编译模型")
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    parser.add_argument("--deterministic", action="store_true", help="CUDA 上还需预设 CUBLAS_WORKSPACE_CONFIG=:4096:8")
    args = parser.parse_args()
    if args.vocab_size < VOCAB_SIZE:
        parser.error(f"--vocab-size must be at least {VOCAB_SIZE}")
    width = args.batch_size * BLOCK_SIZE
    if width < 1 or TOKENS_PER_STEP % width:
        parser.error("--batch-size must divide the 512 sequences in a full batch")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = Distributed()
    device = torch.device(args.device)
    if world_size > 1:
        local_rank = int(os.environ["LOCAL_RANK"])
        if args.device == "cuda":
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        # 保存 1.5 GB 断点时其他进程会在下一次同步处等待，超时留足余量。
        dist.init_process_group("nccl" if args.device == "cuda" else "gloo", timeout=timedelta(minutes=30))
        distributed = Distributed(rank=dist.get_rank(), world_size=dist.get_world_size())
    if (TOKENS_PER_STEP // width) % distributed.world_size:
        parser.error("the number of microbatches per step must divide evenly across processes")

    config = TrainConfig(
        block_size=BLOCK_SIZE, num_layers=12, num_heads=12, embedding_dim=768,
        steps=args.steps, warmup_steps=args.warmup_steps, batch_size=args.batch_size,
        accumulation_steps=TOKENS_PER_STEP // width, peak_lr=6e-4, min_lr=6e-5,
    )
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
    try:
        run_pretraining(
            args.train_manifest, args.val_manifest, args.checkpoint, config, device,
            vocab_size=args.vocab_size, resume=args.resume, stop_after=args.stop_after,
            eval_interval=args.eval_interval, eval_batches=args.eval_batches,
            eval_batch_size=args.eval_batch_size, checkpoint_interval=args.checkpoint_interval,
            snapshot_dir=args.snapshot_dir, retain_interval=args.retain_interval,
            compile_model=args.compile, distributed=distributed,
        )
        if distributed.world_size > 1:
            dist.barrier()  # 等 0 号进程写完最后的断点再退出。
    finally:
        if distributed.world_size > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
