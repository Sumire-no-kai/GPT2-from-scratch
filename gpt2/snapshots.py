"""预训练的历史权重，仅用于离线分析。"""

import json
import math
import uuid
from pathlib import Path

import torch

from gpt2.model import GPT2
from gpt2.training import atomic_save


def snapshot_steps(total: int) -> set[int]:
    """每翻倍取三个对数间隔，含初始化和实际末步。"""
    return {0, total} | {
        round(2 ** (index / 3))
        for index in range(3 * math.ceil(math.log2(total)) + 1)
        if round(2 ** (index / 3)) <= total
    }


def open_archive(directory: Path, signature: dict, steps: set[int], state: dict | None) -> str:
    manifest = directory / "archive.json"
    if state is None:
        directory.mkdir(parents=True, exist_ok=True)
        if any(directory.iterdir()):
            raise FileExistsError(f"choose an empty snapshot directory: {directory}")
        archive_id = uuid.uuid4().hex
        with manifest.open("x") as stream:
            json.dump({"archive_id": archive_id, "signature": signature, "steps": sorted(steps)}, stream)
        return archive_id

    info = json.loads(manifest.read_text())
    archive_id = state.get("archive_id")
    if not archive_id or info != {"archive_id": archive_id, "signature": signature, "steps": sorted(steps)}:
        raise ValueError("checkpoint and snapshot archive differ")
    for step in steps:
        if step <= state["step"] and not (directory / f"step-{step:06d}.pt").is_file():
            raise FileNotFoundError(f"missing historical snapshot at step {step}")
    return archive_id


def trim_vocab(weights: dict[str, torch.Tensor], vocab_size: int = 50_257) -> dict[str, torch.Tensor]:
    """把输出层补齐过的权重切回前 vocab_size 行，返回可载入 GPT2(vocab_size) 的新字典。

    训练时词表补到 50304，多出的行从不作为输入或目标。J-lens 分析、HellaSwag、
    文本生成和与官方权重对比都先调用本函数，softmax 就只覆盖真实词表。
    """
    table = weights["embeddings.wte.weight"]  # (V_padded, C)
    if table.shape[0] < vocab_size:
        raise ValueError(f"weights have {table.shape[0]} vocabulary rows, fewer than {vocab_size}")
    trimmed = dict(weights)
    trimmed["embeddings.wte.weight"] = table[:vocab_size]  # (V, C)
    trimmed["lm_head.weight"] = trimmed["embeddings.wte.weight"]  # 保持输入表与输出层共享。
    return trimmed


def save_snapshot(directory: Path, model: GPT2, step: int, signature: dict, archive_id: str) -> None:
    # 两个键指向同一个参数。转换一次，避免序列化两份 BF16 词表。
    weights = {name: tensor.to(device="cpu", dtype=torch.bfloat16)
               for name, tensor in model.named_parameters()}
    weights["lm_head.weight"] = weights["embeddings.wte.weight"]
    atomic_save(directory / f"step-{step:06d}.pt", {
        "format": "gpt2-weights-bf16-v1", "archive_id": archive_id, "step": step,
        "tokens_seen": step * signature["tokens_per_step"], "signature": signature,
        "model": weights,
    })
