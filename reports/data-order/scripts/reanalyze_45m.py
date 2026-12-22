"""Recompute how document order changes the loss on each quality-score bucket, from the public 45M GPT-2 runs.

Source: https://huggingface.co/NoeFlandre/gpt2-fineweb-edu-curriculum-learning (MIT licence, Noé Flandre), pinned
to one revision. It holds 48 runs: 4 document orders x 2 learning-rate schedules x 6 initialization seeds. Each
run's metrics.jsonl has 36 evaluation records (every 50 steps and after the last step) with the validation loss on
four FineWeb-Edu score buckets of 500k tokens each, and three benchmark accuracies.

Every effect is "order minus shuffle" at the same schedule and seed, so a negative loss difference means the
order did better than shuffling.

Usage: python reanalyze_45m.py CACHE OUT
  CACHE  directory for the 48 logs (about 12.5 MB; each is downloaded once and then reused)
  OUT    receives runs_45m.csv, paired_45m.json and trajectory_45m.csv
"""

import csv
import hashlib
import json
import math
import statistics
import sys
import urllib.request
from pathlib import Path

REPO = "NoeFlandre/gpt2-fineweb-edu-curriculum-learning"
REVISION = "a7323ff50d5be34265e2ec2e33a7ef1cc5c3dea3"
SCHEDULES = ("constant", "cosine")
ORDERS = ("shuffle", "ascending", "cooldown", "descending")
SEEDS = tuple(range(42, 48))
BUCKETS = ("25_30", "30_35", "35_40", "40_50")  # educational score in [2.5, 3), [3, 3.5), [3.5, 4), [4, 5]
# Share of GPT-2 tokens per bucket over all of FineWeb-Edu sample-10BT, from the source's model card.
TOKEN_SHARE = {"25_30": 0.560, "30_35": 0.300, "35_40": 0.119, "40_50": 0.021}
BENCHMARKS = ("arc_easy", "piqa", "hellaswag")
METRICS = (*(f"loss_{b}" for b in BUCKETS), "loss_equal", "loss_natural", "top_minus_natural", *BENCHMARKS)


def run_dir(schedule, seed, order):
    return f"runs/lr6e-4-{schedule}_params45.2M_tokens899.7M_init{seed}_data42/{order}"


def fetch(cache, schedule, seed, order):
    """Return the local path of one run's metrics.jsonl, downloading it at the pinned revision if it is missing."""
    relative = f"{run_dir(schedule, seed, order)}/metrics.jsonl"
    path = cache / relative
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"https://huggingface.co/{REPO}/resolve/{REVISION}/{relative}", timeout=120) as r:
            data = r.read()
        partial = path.with_suffix(".part")  # an interrupted download must not be mistaken for a complete log
        partial.write_bytes(data)
        partial.replace(path)
    return path


def natural_mix(losses):
    """Weight the four bucket losses by each bucket's share of tokens in the corpus.

    The source's own `val_loss` weights the buckets equally, which gives the top bucket (2.1% of tokens) a weight
    of 25%. This is an approximation of the loss on naturally mixed text, not a direct measurement.
    """
    return sum(TOKEN_SHARE[b] * losses[b] for b in BUCKETS)


def metrics_of(record):
    """Turn one evaluation record of the source into this analysis's metrics. Accuracies are in percent."""
    losses = {b: record[f"val_loss_{b}"] for b in BUCKETS}
    row = {f"loss_{b}": losses[b] for b in BUCKETS}
    row["loss_equal"] = record["val_loss"]
    row["loss_natural"] = natural_mix(losses)
    # How much easier the top bucket is than the natural mix. Its change between two orders is the shift
    # towards high-score text, as opposed to a change that all buckets share.
    row["top_minus_natural"] = losses["40_50"] - row["loss_natural"]
    row.update({name: 100 * record[f"{name}_acc"] for name in BENCHMARKS})
    return row


def evaluations(path):
    """Map each evaluation step of one run to its metrics, skipping the training-step records."""
    records = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return {record["step"]: metrics_of(record) for record in records if "val_loss" in record}


def paired(treated, control):
    """Mean and standard error of treated - control over runs matched by seed, and how many differences are negative."""
    d = [t - c for t, c in zip(treated, control, strict=True)]
    return {"mean": statistics.fmean(d), "se": statistics.stdev(d) / math.sqrt(len(d)),
            "negative": sum(x < 0 for x in d), "n": len(d)}


def effects(runs, schedule, order, step):
    """Paired difference from shuffle for every metric, at one schedule, order and evaluation step."""
    return {m: paired([runs[schedule, seed, order][step][m] for seed in SEEDS],
                      [runs[schedule, seed, "shuffle"][step][m] for seed in SEEDS]) for m in METRICS}


def analyse(runs):
    """Reduce {(schedule, seed, order): evaluations} to the final-step summary and the per-step trajectory."""
    steps = {key: tuple(sorted(by_step)) for key, by_step in runs.items()}
    if len(set(steps.values())) != 1:
        raise ValueError("runs were evaluated at different steps, so they cannot be paired")
    steps = next(iter(steps.values()))
    final = steps[-1]
    summary = {
        "final_step": final,
        "shuffle_mean": {s: {m: statistics.fmean(runs[s, seed, "shuffle"][final][m] for seed in SEEDS)
                             for m in METRICS} for s in SCHEDULES},
        "order_minus_shuffle": {s: {o: effects(runs, s, o, final) for o in ORDERS[1:]} for s in SCHEDULES},
    }
    trajectory = [(s, o, step, effects(runs, s, o, step)) for s in SCHEDULES for o in ORDERS[1:] for step in steps]
    return summary, trajectory


def main(cache, out):
    out.mkdir(parents=True, exist_ok=True)
    runs, digests = {}, {}
    for key in ((s, seed, o) for s in SCHEDULES for seed in SEEDS for o in ORDERS):
        path = fetch(cache, *key)
        digests[key] = hashlib.sha256(path.read_bytes()).hexdigest()
        runs[key] = evaluations(path)
    summary, trajectory = analyse(runs)
    final = summary["final_step"]

    with open(out / "runs_45m.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["schedule", "init_seed", "order", "step", *METRICS, "metrics_sha256"])
        for (schedule, seed, order), by_step in runs.items():
            w.writerow([schedule, seed, order, final, *(f"{by_step[final][m]:.6f}" for m in METRICS),
                        digests[schedule, seed, order]])

    with open(out / "trajectory_45m.csv", "w", newline="") as f:
        w = csv.writer(f)
        # Per metric: mean and standard error of "order minus shuffle" over the seeds, and how many seeds are negative.
        w.writerow(["schedule", "order", "step", *(f"{m}_{stat}" for m in METRICS for stat in ("mean", "se", "negative"))])
        for schedule, order, step, effect in trajectory:
            w.writerow([schedule, order, step, *(cell for m in METRICS for cell in (
                f"{effect[m]['mean']:.6f}", f"{effect[m]['se']:.6f}", effect[m]["negative"]))])

    source = {"repository": f"https://huggingface.co/{REPO}", "revision": REVISION, "licence": "MIT",
              "copyright": "Copyright (c) 2026 Noé Flandre", "files": len(runs)}
    (out / "paired_45m.json").write_text(json.dumps(
        {"source": source, "token_share": TOKEN_SHARE, "seeds": list(SEEDS), **summary}, indent=1) + "\n")

    for schedule in SCHEDULES:
        print(f"{schedule}: natural-mix loss of shuffle {summary['shuffle_mean'][schedule]['loss_natural']:.3f}")
        for order, effect in summary["order_minus_shuffle"][schedule].items():
            cells = (f"{m} {effect[m]['mean']:+.4f}±{effect[m]['se']:.4f} ({effect[m]['negative']}/{effect[m]['n']} <0)"
                     for m in ("loss_40_50", "loss_natural", "top_minus_natural", "arc_easy"))
            print(f"  {order:10s} " + "  ".join(cells))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
