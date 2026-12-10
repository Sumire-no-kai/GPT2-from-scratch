import io
import json
import os
import shutil
import socket
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

import torch.distributed as dist
import torch.multiprocessing as mp

from gpt2.model import GPT2
from gpt2.pretrain import Distributed, retained_checkpoint_path, run_pretraining
from gpt2.snapshots import snapshot_steps, trim_vocab
from gpt2.shards import TokenShards, write_manifest
from gpt2.training import TrainConfig, batch_loss


SEGMENT_SETTINGS = dict(vocab_size=17, eval_batches=2, eval_batch_size=1, eval_interval=2, checkpoint_interval=2)


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def data_parallel_worker(rank, world_size, port, train, val, checkpoint, config):
    """torch.multiprocessing.spawn 的入口：用 gloo 在 CPU 上跑同一段训练。"""
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        with redirect_stdout(io.StringIO()):
            run_pretraining(
                train, val, checkpoint, config, torch.device("cpu"),
                distributed=Distributed(rank, world_size), **SEGMENT_SETTINGS,
            )
        dist.barrier()
    finally:
        dist.destroy_process_group()


class PretrainingTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.data = self.root / "data"
        self.data.mkdir()
        self.ids = [(i * 3 + i // 4) % 17 for i in range(55)]
        self.shards = [self.data / f"train-{i}.npy" for i in range(3)]
        for path, tokens in zip(self.shards, (self.ids[:16], self.ids[16:19], self.ids[19:]), strict=True):
            np.save(path, np.array(tokens, dtype=np.uint16))
        self.train = self.data / "train.json"
        write_manifest(self.train, self.shards)
        np.save(self.data / "val.npy", np.array(self.ids[::-1], dtype=np.uint16))
        self.val = self.data / "val.json"
        write_manifest(self.val, [self.data / "val.npy"])
        self.config = TrainConfig(
            block_size=4, num_layers=1, num_heads=2, embedding_dim=8,
            batch_size=1, accumulation_steps=2, steps=4, warmup_steps=1,
        )

    def run_segment(self, path, *, config=None, train=None, val=None, **kwargs):
        with redirect_stdout(io.StringIO()):
            run_pretraining(
                train or self.train, val or self.val, path, config or self.config, torch.device("cpu"),
                **(SEGMENT_SETTINGS | kwargs),
            )

    def progress(self, checkpoint, rank=0):
        """读出某个进程的逐步记录。"""
        for log in checkpoint.with_name(checkpoint.name + ".performance").glob("*/training.jsonl"):
            events = [json.loads(line) for line in log.read_text().splitlines()]
            if events[0]["rank"] == rank:
                return [event for event in events if event["event"] == "progress"]
        raise FileNotFoundError(f"no log for rank {rank}")

    def tiny_model(self, vocab_size=17):
        torch.manual_seed(self.config.seed)
        return GPT2(vocab_size=vocab_size, max_seq_len=4, embedding_dim=8, num_heads=2, num_layers=1, use_sdpa=True)

    def load(self, path):
        return torch.load(path, map_location="cpu", weights_only=True)

    def assert_same_state(self, left, right):
        if isinstance(left, torch.Tensor):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        elif isinstance(left, dict):
            self.assertEqual(left.keys(), right.keys())
            for key in left:
                self.assert_same_state(left[key], right[key])
        elif isinstance(left, (list, tuple)):
            self.assertEqual(len(left), len(right))
            for before, after in zip(left, right, strict=True):
                self.assert_same_state(before, after)
        else:
            self.assertEqual(left, right)

    def test_windows_cross_multiple_shards_and_require_final_target(self):
        reader = TokenShards(self.train)
        self.assertEqual(reader.locate(16), (1, 0))
        self.assertEqual(reader.locate(19), (2, 0))
        for offset in (0, 14, 16, len(self.ids) - 9):
            x, y = reader.batch(offset, 2, 4)
            self.assertEqual(x.shape, (2, 4))
            self.assertEqual(y.shape, (2, 4))
            self.assertEqual(x.dtype, torch.long)
            self.assertEqual(x.flatten().tolist(), self.ids[offset:offset + 8])
            self.assertEqual(y.flatten().tolist(), self.ids[offset + 1:offset + 9])
        with self.assertRaisesRegex(ValueError, "needs 9 available tokens"):
            reader.batch(len(self.ids) - 8, 2, 4)

    def test_verifies_actual_shard_before_returning_tokens(self):
        reader = TokenShards(self.train)
        np.save(self.shards[1], np.zeros(3, dtype=np.uint16))
        with self.assertRaisesRegex(ValueError, "shard fingerprint mismatch"):
            reader.batch(14, 2, 4)

    def test_resumed_state_matches_continuous_with_relocated_data(self):
        continuous = self.root / "continuous.pt"
        split = self.root / "split.pt"
        self.run_segment(continuous)
        self.run_segment(split, stop_after=2)
        halfway = self.load(split)
        self.assertEqual((halfway["step"], halfway["next_token"]), (2, 16))
        self.assertTrue(halfway["optimizer"]["state"])
        moved = self.root / "new-location"
        shutil.copytree(self.data, moved)
        moved_checkpoint = self.root / "restored.pt"
        shutil.copyfile(split, moved_checkpoint)
        self.run_segment(moved_checkpoint, resume=True, train=moved / "train.json", val=moved / "val.json")
        self.assert_same_state(self.load(continuous), self.load(moved_checkpoint))
        [log] = (self.root / "restored.pt.performance").glob("*/training.jsonl")
        events = [json.loads(line) for line in log.read_text().splitlines()]
        self.assertEqual((events[0]["start_step"], events[0]["start_token"], events[0]["start_shard"]), (2, 16, [1, 0]))
        self.assertEqual(events[-1]["completed_updates"], 2)

    def test_historical_weights_survive_resume_and_load_for_analysis(self):
        checkpoint = self.root / "train.pt"
        archive = self.root / "history"
        self.run_segment(checkpoint, snapshot_dir=archive, stop_after=2)
        half = self.load(checkpoint)
        step_zero = archive / "step-000000.pt"
        original = step_zero.read_bytes()
        self.run_segment(checkpoint, snapshot_dir=archive, resume=True)
        self.assertEqual(step_zero.read_bytes(), original)
        for step, reference in [(0, None), (2, half), (4, self.load(checkpoint))]:
            snapshot = self.load(archive / f"step-{step:06d}.pt")
            self.assertEqual((snapshot["step"], snapshot["tokens_seen"]), (step, step * 8))
            self.assertNotIn("optimizer", snapshot)
            torch.manual_seed(self.config.seed)
            model = GPT2(vocab_size=17, max_seq_len=4, embedding_dim=8, num_heads=2, num_layers=1, use_sdpa=True)
            expected = model.state_dict() if reference is None else reference["model"]
            for name, weights in expected.items():
                self.assert_same_state(snapshot["model"][name], weights.bfloat16())
            model.load_state_dict(snapshot["model"], strict=True)
            self.assertTrue(torch.isfinite(model(torch.tensor([[1, 2, 3]]))).all())
            self.assertIs(model.embeddings.wte.weight, model.lm_head.weight)
        steps = snapshot_steps(19_073)
        self.assertIn(0, steps)
        self.assertIn(19_073, steps)
        self.assertTrue(40 <= len(steps) <= 50)

    def test_historical_archive_must_follow_its_checkpoint(self):
        checkpoint = self.root / "train.pt"
        archive = self.root / "archive"
        self.run_segment(checkpoint, snapshot_dir=archive, stop_after=2)
        with self.assertRaisesRegex(ValueError, "snapshot-dir"):
            self.run_segment(checkpoint, resume=True)
        with self.assertRaisesRegex(FileExistsError, "empty snapshot"):
            self.run_segment(self.root / "other.pt", snapshot_dir=archive)
        (archive / "step-000000.pt").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "historical snapshot"):
            self.run_segment(checkpoint, snapshot_dir=archive, resume=True)

    def test_resume_rejects_changed_order_schedule_or_cursor(self):
        path = self.root / "protected.pt"
        self.run_segment(path, stop_after=2)
        other_order = self.data / "reordered.json"
        write_manifest(other_order, self.shards[::-1])
        with self.assertRaisesRegex(ValueError, "shard manifests differ"):
            self.run_segment(path, resume=True, train=other_order)
        with self.assertRaisesRegex(ValueError, "configuration or shard manifests differ"):
            self.run_segment(path, resume=True, config=replace(self.config, warmup_steps=2))
        state = self.load(path)
        state["next_token"] += 1
        torch.save(state, path)
        with self.assertRaisesRegex(ValueError, "saved token cursor"):
            self.run_segment(path, resume=True)

    def test_resume_can_regroup_microbatches_but_preserves_effective_batch(self):
        path = self.root / "regroup.pt"
        self.run_segment(path, stop_after=2)
        regrouped = replace(self.config, batch_size=2, accumulation_steps=1)
        self.run_segment(path, resume=True, config=regrouped)
        state = self.load(path)
        self.assertEqual((state["step"], state["next_token"]), (4, 32))

    def test_logs_global_gradient_norm_before_clipping(self):
        path = self.root / "norm.pt"
        self.run_segment(path, stop_after=1)
        logged = [row for row in self.progress(path) if "grad_norm" in row]
        self.assertEqual([row["step"] for row in logged], [1])
        # 独立参考：同样的初始权重和第 1 步的两个微批，直接对平均 loss 反向传播。
        model = self.tiny_model()
        reader = TokenShards(self.train)
        loss = sum(batch_loss(model, *reader.batch(index * 4, 1, 4)) for index in range(2)) / 2
        loss.backward()
        expected = torch.sqrt(sum(p.grad.pow(2).sum() for p in model.parameters()))
        self.assertAlmostEqual(logged[0]["grad_norm"], expected.item(), places=6)
        self.assertAlmostEqual(logged[0]["train_loss"], loss.item(), places=6)

    def test_retained_checkpoints_are_kept_beside_the_rolling_checkpoint(self):
        path = self.root / "kept.pt"
        split = self.root / "split.pt"
        self.run_segment(path, retain_interval=2)
        self.run_segment(split, stop_after=2)
        folder = retained_checkpoint_path(path, 0).parent
        self.assertEqual(sorted(p.name for p in folder.iterdir()), ["step-000002.pt", "step-000004.pt"])
        self.assert_same_state(self.load(retained_checkpoint_path(path, 2)), self.load(split))
        self.assert_same_state(self.load(retained_checkpoint_path(path, 4)), self.load(path))

    def test_padded_vocabulary_trims_back_to_token_vocabulary(self):
        path = self.root / "padded.pt"
        self.run_segment(path, vocab_size=24)
        weights = self.load(path)["model"]
        self.assertEqual(weights["embeddings.wte.weight"].shape, (24, 8))
        padded = self.tiny_model(24)
        padded.load_state_dict(weights)
        trimmed = self.tiny_model(17)
        trimmed.load_state_dict(trim_vocab(weights, 17), strict=True)
        self.assertIs(trimmed.embeddings.wte.weight, trimmed.lm_head.weight)
        ids = torch.tensor([[1, 5, 16, 3]])
        with torch.no_grad():
            torch.testing.assert_close(trimmed(ids), padded(ids)[..., :17], rtol=0, atol=1e-6)
        with self.assertRaisesRegex(ValueError, "fewer than 25"):
            trim_vocab(weights, 25)

    def test_compiled_training_matches_eager_training(self):
        eager = self.root / "eager.pt"
        compiled = self.root / "compiled.pt"
        self.run_segment(eager)
        self.run_segment(compiled, compile_model=True)
        left, right = self.load(eager)["model"], self.load(compiled)["model"]
        self.assertEqual(left.keys(), right.keys())  # 存的是底层模型，没有 _orig_mod 前缀。
        for name in left:
            torch.testing.assert_close(right[name], left[name], rtol=1e-4, atol=1e-5)

    def test_two_process_data_parallel_matches_single_process(self):
        single = self.root / "single.pt"
        parallel = self.root / "parallel.pt"
        self.run_segment(single)
        mp.spawn(
            data_parallel_worker, nprocs=2, join=True,
            args=(2, free_port(), self.train, self.val, parallel, self.config),
        )
        left, right = self.load(single), self.load(parallel)
        self.assertEqual((right["step"], right["next_token"]), (4, 32))
        for name in left["model"]:
            torch.testing.assert_close(right["model"][name], left["model"][name], rtol=1e-5, atol=1e-6)
        expected, rank0, rank1 = self.progress(single), self.progress(parallel, 0), self.progress(parallel, 1)
        for key in ("train_loss", "grad_norm", "val_loss"):
            reference = [row.get(key) for row in expected]
            for rows in (rank0, rank1):
                for got, want in zip((row.get(key) for row in rows), reference, strict=True):
                    if want is None:
                        self.assertIsNone(got)
                    else:
                        self.assertAlmostEqual(got, want, places=5)

    def test_rejects_work_that_cannot_split_evenly_across_processes(self):
        with self.assertRaisesRegex(ValueError, "divide evenly"):
            self.run_segment(self.root / "uneven.pt", distributed=Distributed(rank=0, world_size=3))

    def test_fails_before_training_when_token_budget_is_unavailable(self):
        path = self.root / "too-long.pt"
        with self.assertRaisesRegex(ValueError, "at most 6 complete steps"):
            self.run_segment(path, config=replace(self.config, steps=7))
        self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
