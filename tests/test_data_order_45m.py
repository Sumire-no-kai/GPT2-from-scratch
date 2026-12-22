"""数据顺序研究：45M 公开实验重算脚本的检查。不联网，用手写的小日志。"""

import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "reports" / "data-order" / "scripts" / "reanalyze_45m.py"
spec = importlib.util.spec_from_file_location("reanalyze_45m", SCRIPT)
reanalyze = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reanalyze)


def evaluation(step, losses, arc=0.30):
    """一条评测记录；val_loss 按来源项目的做法取四个分数段的等权平均。"""
    record = {"step": step, "val_loss": sum(losses) / 4, "hellaswag_acc": 0.25, "piqa_acc": 0.55, "arc_easy_acc": arc}
    record.update({f"val_loss_{b}": x for b, x in zip(reanalyze.BUCKETS, losses)})
    return record


class Reanalyze45MTests(unittest.TestCase):
    def test_token_shares_cover_the_whole_corpus(self):
        self.assertAlmostEqual(sum(reanalyze.TOKEN_SHARE.values()), 1.0)
        self.assertEqual(tuple(reanalyze.TOKEN_SHARE), reanalyze.BUCKETS)

    def test_natural_mix_weights_buckets_by_token_share(self):
        losses = dict(zip(reanalyze.BUCKETS, (4.0, 3.0, 2.0, 1.0)))
        self.assertAlmostEqual(reanalyze.natural_mix(losses), 0.560 * 4 + 0.300 * 3 + 0.119 * 2 + 0.021 * 1)
        # 等权平均是 2.5；按语料占比加权后，结果由占 56% 的最低分段主导。
        self.assertGreater(reanalyze.natural_mix(losses), 3.3)

    def test_evaluations_skips_training_records_and_converts_accuracy_to_percent(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "metrics.jsonl"
            lines = [{"step": 0, "train_loss": 10.9, "lr": 1e-4}, evaluation(50, (4.0, 3.0, 2.0, 1.0), arc=0.31)]
            path.write_text("\n".join(json.dumps(x) for x in lines) + "\n\n")
            by_step = reanalyze.evaluations(path)
        self.assertEqual(list(by_step), [50])
        row = by_step[50]
        self.assertAlmostEqual(row["loss_equal"], 2.5)
        self.assertAlmostEqual(row["top_minus_natural"], 1.0 - row["loss_natural"])
        self.assertAlmostEqual(row["arc_easy"], 31.0)

    def test_paired_matches_runs_by_seed(self):
        result = reanalyze.paired([1.0, 2.0, 4.0], [1.5, 2.0, 3.0])  # 差值是 -0.5、0、+1
        self.assertAlmostEqual(result["mean"], 1 / 6)
        self.assertAlmostEqual(result["se"], math.sqrt(0.5833333333333334 / 3))
        self.assertEqual((result["negative"], result["n"]), (1, 3))
        with self.assertRaises(ValueError):
            reanalyze.paired([1.0, 2.0], [1.0])

    def test_analyse_separates_a_shared_change_from_a_shift(self):
        runs = {}
        for schedule in reanalyze.SCHEDULES:
            for seed in reanalyze.SEEDS:
                base = 4.0 + 0.01 * (seed - 42)  # 不同种子的整体水平不同，配对后应当抵消
                for order in reanalyze.ORDERS:
                    # 升序：最高分段降 0.1，其余三段升 0.1。降序相反。cooldown 四段一起降 0.05。
                    delta = {"shuffle": (0, 0, 0, 0), "ascending": (0.1, 0.1, 0.1, -0.1),
                             "descending": (-0.1, -0.1, -0.1, 0.1), "cooldown": (-0.05,) * 4}[order]
                    wobble = 0.001 * (seed % 2)  # 让配对差值有一点波动，标准误才有定义
                    losses = tuple(base + d * (1 + wobble) for d in delta)
                    runs[schedule, seed, order] = {step: reanalyze.metrics_of(evaluation(step, losses))
                                                   for step in (0, 50)}
        summary, trajectory = reanalyze.analyse(runs)
        self.assertEqual(summary["final_step"], 50)
        self.assertEqual(len(trajectory), len(reanalyze.SCHEDULES) * 3 * 2)

        ascending = summary["order_minus_shuffle"]["cosine"]["ascending"]
        self.assertEqual(ascending["loss_40_50"]["negative"], 6)  # 最高分段：6 个种子都更好
        self.assertEqual(ascending["loss_natural"]["negative"], 0)  # 按语料占比加权：6 个种子都更差
        self.assertAlmostEqual(ascending["loss_natural"]["mean"], 0.1 * (1 - 2 * 0.021), places=3)
        self.assertAlmostEqual(ascending["top_minus_natural"]["mean"], -0.1 - 0.1 * (1 - 2 * 0.021), places=3)

        cooldown = summary["order_minus_shuffle"]["cosine"]["cooldown"]
        self.assertAlmostEqual(cooldown["loss_natural"]["mean"], -0.05, places=3)
        self.assertAlmostEqual(cooldown["top_minus_natural"]["mean"], 0.0, places=6)  # 四段一起变，没有偏移

    def test_analyse_refuses_runs_evaluated_at_different_steps(self):
        row = reanalyze.metrics_of(evaluation(0, (4.0, 3.0, 2.0, 1.0)))
        runs = {(s, seed, o): {0: row} for s in reanalyze.SCHEDULES for seed in reanalyze.SEEDS for o in reanalyze.ORDERS}
        runs["cosine", 42, "ascending"] = {0: row, 50: row}
        with self.assertRaises(ValueError):
            reanalyze.analyse(runs)


if __name__ == "__main__":
    unittest.main()
