"""阶段 6 的逐步加速表：从纯 FP32 出发，每一行比上一行多开一项加速，测每步耗时、吞吐、MFU 和峰值显存。

顺序沿用 Karpathy 复现 GPT-2 时的做法：TF32 → BF16 → torch.compile → SDPA（FlashAttention）
→ 词表补齐到 50304 → 融合 AdamW。每行都从同一份初始权重、同一批真实 token 出发，
逐步 loss 与上一行比较，用来证明这项加速没有改变训练结果。

用法（CUDA 上）：
    python -m gpt2.speedup --tokens val.npy --peak-tflops 312 --output speedup.json
"""

import argparse
import json
import statistics
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from gpt2.model import GPT2
from gpt2.shards import read_array
from gpt2.training import TrainConfig, make_optimizer

VOCAB_SIZE = 50_257
PADDED_VOCAB_SIZE = 50_304


@dataclass(frozen=True)
class Stage:
    """加速表的一行。每个字段对应一项可单独开关的加速。"""

    name: str
    tf32: bool = False
    bf16: bool = False
    compile: bool = False
    sdpa: bool = False
    vocab_size: int = VOCAB_SIZE
    fused_adamw: bool = False


def stages() -> list[Stage]:
    """返回累加的各行：第 k 行在第 k-1 行的基础上只多开一项。"""
    rows = [Stage("fp32")]
    for name, change in [
        ("+tf32", {"tf32": True}),
        ("+bf16", {"bf16": True}),
        ("+compile", {"compile": True}),
        ("+sdpa", {"sdpa": True}),
        ("+vocab50304", {"vocab_size": PADDED_VOCAB_SIZE}),
        ("+fused_adamw", {"fused_adamw": True}),
    ]:
        rows.append(replace(rows[-1], name=name, **change))
    return rows


def flops_per_token(model: GPT2, block_size: int) -> int:
    """一次训练（前向 + 反向）每个 token 的浮点运算数，沿用 nanoGPT 的估算。

    6N 覆盖所有矩阵乘法，N 不含位置嵌入；12·L·T·C 是注意力里 QK^T 与加权求和两次矩阵乘法。
    """
    params = sum(p.numel() for p in model.parameters())  # 共享的 wte/lm_head 只计一次。
    params -= model.embeddings.wpe.weight.numel()
    layers, width = len(model.blocks), model.ln_f.normalized_shape[0]
    return 6 * params + 12 * layers * block_size * width


def pad_vocab(weights: dict[str, torch.Tensor], vocab_size: int, generator: torch.Generator) -> dict[str, torch.Tensor]:
    """把词表补齐到 vocab_size：原有行不变，新增行按 N(0, 0.02) 初始化，并保持 wte 与 lm_head 共享。

    这样补齐前后的模型从同一组真实词元权重出发，逐步 loss 可以直接比较。
    """
    table = weights["embeddings.wte.weight"]  # (V, C)
    extra = vocab_size - table.shape[0]
    if extra < 0:
        raise ValueError("vocab_size is smaller than the existing table")
    rows = torch.randn(extra, table.shape[1], generator=generator) * 0.02  # (V_pad - V, C)
    padded = dict(weights)
    padded["embeddings.wte.weight"] = torch.cat([table, rows.to(table.dtype)])  # (V_pad, C)
    padded["lm_head.weight"] = padded["embeddings.wte.weight"]
    return padded


def build_model(stage: Stage, initial: dict[str, torch.Tensor], config: TrainConfig) -> GPT2:
    """按 stage 的注意力实现和词表大小建模型，载入共同的初始权重。"""
    model = GPT2(
        vocab_size=stage.vocab_size, max_seq_len=config.block_size, embedding_dim=config.embedding_dim,
        num_heads=config.num_heads, num_layers=config.num_layers, use_sdpa=stage.sdpa,
    )
    weights = initial
    if stage.vocab_size != initial["embeddings.wte.weight"].shape[0]:
        weights = pad_vocab(initial, stage.vocab_size, torch.Generator().manual_seed(config.seed + 1))
    model.load_state_dict(weights)
    return model


def set_tf32(enabled: bool) -> None:
    """控制 float32 矩阵乘法与卷积是否用 TF32。BF16 autocast 之外剩下的 float32 运算也受它影响。"""
    torch.backends.cuda.matmul.allow_tf32 = enabled
    torch.backends.cudnn.allow_tf32 = enabled


def run_stage(
    stage: Stage, initial: dict[str, torch.Tensor], tokens: np.ndarray, config: TrainConfig,
    device: torch.device, warmup: int,
) -> dict:
    """训练 config.steps 步，返回逐步 loss、计时（去掉前 warmup 步）与峰值显存。

    每步读 accumulation_steps 个 (B, T) 微批，顺序取 tokens 中连续的窗口，各行读到的数据完全相同。
    学习率固定为 peak_lr，只比较速度和逐步 loss，不模拟完整的学习率日程。
    """
    set_tf32(stage.tf32)
    torch.manual_seed(config.seed)
    model = build_model(stage, initial, config).to(device)
    optimizer = make_optimizer(model, config, fused=stage.fused_adamw)
    net = torch.compile(model) if stage.compile else model
    precision = torch.autocast(device.type, dtype=torch.bfloat16) if stage.bf16 else nullcontext()
    window = config.batch_size * config.block_size
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    losses, seconds = [], []
    position = 0
    for _ in range(config.steps):
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        step_loss = torch.zeros((), device=device)
        for _ in range(config.accumulation_steps):
            ids = torch.from_numpy(tokens[position : position + window + 1].astype(np.int64))  # (B*T+1,)
            position += window
            x = ids[:-1].view(config.batch_size, config.block_size).to(device)  # (B, T)
            y = ids[1:].view(config.batch_size, config.block_size).to(device)  # (B, T)
            with precision:
                logits = net(x)  # (B, T, V)
            loss = F.cross_entropy(logits.float().flatten(0, 1), y.reshape(-1))
            (loss / config.accumulation_steps).backward()
            step_loss += loss.detach() / config.accumulation_steps
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()
        losses.append(step_loss.item())  # .item() 等 GPU 做完这一步，计时才准确。
        seconds.append(time.perf_counter() - start)

    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    step_s = statistics.median(seconds[warmup:])
    tokens_per_step = window * config.accumulation_steps
    return {
        "stage": asdict(stage), "losses": losses, "step_seconds": seconds,
        "median_step_ms": 1000 * step_s, "tokens_per_s": tokens_per_step / step_s,
        "flops_per_token": flops_per_token(model, config.block_size), "peak_memory_bytes": peak,
    }


def table(results: list[dict], peak_flops: float) -> str:
    """把各行结果排成 Markdown 表；loss 差值是本行与上一行逐步 loss 的最大绝对差。"""
    lines = [
        "| 配置 | 每步 ms | token/s | 相对 FP32 | MFU | 峰值显存 GiB | 与上一行的最大 loss 差 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    base = results[0]["tokens_per_s"]
    for index, row in enumerate(results):
        mfu = row["tokens_per_s"] * row["flops_per_token"] / peak_flops
        diff = "—" if index == 0 else f"{max(abs(a - b) for a, b in zip(row['losses'], results[index - 1]['losses'])):.2e}"
        lines.append(
            f"| {row['stage']['name']} | {row['median_step_ms']:.1f} | {row['tokens_per_s']:,.0f} | "
            f"{row['tokens_per_s'] / base:.2f}× | {100 * mfu:.1f}% | {row['peak_memory_bytes'] / 2**30:.2f} | {diff} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tokens", type=Path, required=True, help="一维 uint16 的 .npy 真实 token")
    parser.add_argument("--peak-tflops", type=float, required=True, help="该 GPU 的 BF16 稠密峰值，MFU 的分母")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--accumulation-steps", type=int, default=2)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=10, help="计时时跳过的前几步，含编译")
    args = parser.parse_args()

    device = torch.device("cuda")
    config = TrainConfig(
        block_size=1024, num_layers=12, num_heads=12, embedding_dim=768, batch_size=args.batch_size,
        accumulation_steps=args.accumulation_steps, steps=args.steps, warmup_steps=0,
        peak_lr=6e-4, min_lr=6e-5,
    )
    tokens = read_array(args.tokens)
    needed = args.steps * args.accumulation_steps * args.batch_size * 1024 + 1
    if tokens.size < needed:
        raise ValueError(f"need {needed} tokens, got {tokens.size}")
    torch.manual_seed(config.seed)
    initial = GPT2(vocab_size=VOCAB_SIZE).state_dict()  # 所有行共用这组初始权重。

    results = []
    for stage in stages():
        row = run_stage(stage, initial, tokens, config, device, args.warmup)
        results.append(row)
        print(json.dumps({key: row[key] for key in ("median_step_ms", "tokens_per_s", "peak_memory_bytes")} | {"stage": stage.name}), flush=True)
        torch.compiler.reset()

    args.output.write_text(json.dumps({
        "device": torch.cuda.get_device_name(device), "torch": torch.__version__,
        "peak_tflops": args.peak_tflops, "config": asdict(config), "results": results,
    }, indent=1))
    print(table(results, args.peak_tflops * 1e12))


if __name__ == "__main__":
    main()
