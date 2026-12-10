"""顺序读取已分词的 uint16 NumPy 分片。清单定义固定的数据顺序。"""

import argparse
import hashlib
import json
from bisect import bisect_right
from dataclasses import asdict, dataclass
from itertools import accumulate
from pathlib import Path

import numpy as np
import torch


@dataclass(frozen=True)
class Shard:
    """相对于清单的文件名、token 数和整个 .npy 文件的指纹。"""

    file: str
    tokens: int
    sha256: str


def read_array(path: Path) -> np.ndarray:
    """只映射一维 uint16 分片，打开时无须把整个文件读进内存。"""
    tokens = np.load(path, mmap_mode="r", allow_pickle=False)
    if not isinstance(tokens, np.ndarray) or tokens.ndim != 1 or tokens.dtype != np.dtype("<u2") or not tokens.size:
        raise ValueError(f"expected a nonempty one-dimensional uint16 shard: {path}")
    return tokens


def file_sha256(path: Path) -> str:
    """分块计算文件指纹，保持固定的临时内存占用。"""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_manifest(output: Path, paths: list[Path]) -> None:
    """按指定顺序生成清单，文件名相对清单目录，便于搬到另一台机器。"""
    if not paths:
        raise ValueError("at least one token shard is required")
    base = output.parent.resolve()
    records = [
        Shard(path.resolve().relative_to(base).as_posix(), read_array(path).size, file_sha256(path))
        for path in paths
    ]
    with output.open("x", encoding="utf-8") as file:
        json.dump({"version": 1, "shards": [asdict(record) for record in records]}, file, indent=2)
        file.write("\n")


class TokenShards:
    """把多个分片视作一根连续的 token 流，用全局偏移读一个窗口。"""

    def __init__(self, manifest: Path) -> None:
        """读小清单并计算分片边界，实际读取时才打开数据文件。"""
        contents = json.loads(manifest.read_text(encoding="utf-8"))
        if contents.get("version") != 1 or not contents.get("shards"):
            raise ValueError(f"invalid shard manifest: {manifest}")
        self.base = manifest.parent
        self.shards = [Shard(**row) for row in contents["shards"]]
        for shard in self.shards:
            path = Path(shard.file)
            if path.is_absolute() or ".." in path.parts or type(shard.tokens) is not int or shard.tokens <= 0:
                raise ValueError(f"invalid shard entry: {shard.file}")
            if len(shard.sha256) != 64 or any(c not in "0123456789abcdef" for c in shard.sha256):
                raise ValueError(f"invalid shard fingerprint: {shard.file}")
        self.ends = list(accumulate(shard.tokens for shard in self.shards))
        ordered = json.dumps([asdict(shard) for shard in self.shards], sort_keys=True).encode()
        self.fingerprint = hashlib.sha256(ordered).hexdigest()
        self._cached_index = -1
        self._cached_tokens: np.ndarray | None = None
        self._verified: set[int] = set()

    def __len__(self) -> int:
        """所有分片相加后的 token 数。"""
        return self.ends[-1]

    def locate(self, position: int) -> tuple[int, int]:
        """把全局 token 偏移转换为分片下标和该分片内的偏移。"""
        if not 0 <= position < len(self):
            raise ValueError(f"token position {position} outside stream of length {len(self)}")
        index = bisect_right(self.ends, position)
        return index, position - (self.ends[index - 1] if index else 0)

    def _open_shard(self, index: int) -> np.ndarray:
        """切片时打开对应分片。每个进程首次使用该分片时核对内容。"""
        if index == self._cached_index:
            assert self._cached_tokens is not None
            return self._cached_tokens
        shard = self.shards[index]
        path = self.base / shard.file
        if index not in self._verified and file_sha256(path) != shard.sha256:
            raise ValueError(f"shard fingerprint mismatch: {path}")
        tokens = read_array(path)
        if tokens.size != shard.tokens:
            raise ValueError(f"shard length differs from manifest: {path}")
        self._verified.add(index)
        self._cached_index, self._cached_tokens = index, tokens
        return tokens

    def batch(self, position: int, batch_size: int, block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """读 B×T+1 个连续 token，返回形状均为 (B,T) 的 x 和后移一位的 y。"""
        needed = batch_size * block_size + 1
        if min(batch_size, block_size) < 1 or position < 0 or position + needed > len(self):
            raise ValueError(f"batch at token {position} needs {needed} available tokens")
        # 只复制本窗口，并转成 embedding 能索引的 int64。切片可越过多个分片。
        window = np.empty(needed, dtype=np.int64)
        index, offset = self.locate(position)
        filled = 0
        while filled < needed:
            tokens = self._open_shard(index)
            count = min(needed - filled, tokens.size - offset)
            window[filled : filled + count] = tokens[offset : offset + count]
            filled += count
            index, offset = index + 1, 0
        ids = torch.from_numpy(window)  # (B*T+1,)
        return ids[:-1].view(batch_size, block_size), ids[1:].view(batch_size, block_size)


def main() -> None:
    """从命令行生成训练或验证清单，按文件名排序以固定数据顺序。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("shards", nargs="+", type=Path)
    args = parser.parse_args()
    write_manifest(args.output, sorted(args.shards))


if __name__ == "__main__":
    main()
