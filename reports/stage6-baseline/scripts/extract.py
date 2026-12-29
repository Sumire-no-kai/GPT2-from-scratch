"""Reduce the raw logs and evaluation outputs of the stage-6 baseline to the small files the report uses.

Inputs (the Google Drive backups, not kept in the repository):
  RAW/train.log                         rank-0 stdout of the 8xH100 run
  RAW/logs/export/*.log, *.jsonl        short tests, per-rank events and GPU samples (export-logs-20261210.tar.xz)
  RAW/losses.json, karpathy_val.json    per-window validation losses (gpt2-eval-20261211/)
  RAW/mc_results.json, speedup-a100.json, shards.json, trajectory.json

Usage: python extract.py RAW OUT
"""

import csv
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np

RAW, OUT = Path(sys.argv[1]), Path(sys.argv[2])
EXPORT = RAW / "logs" / "export"
OUT.mkdir(parents=True, exist_ok=True)


def rows(path):
    return [json.loads(line) for line in open(path) if line.startswith('{"step"')]


def paired(a, b):
    """Mean and standard error of b - a over matched windows or questions."""
    d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    return {"diff": float(d.mean()), "se": float(d.std(ddof=1) / np.sqrt(d.size)), "negative_pct": float(100 * (d < 0).mean()), "n": int(d.size)}


def accuracy_changes(before, after):
    """Count paired answer changes and give the two-sided exact McNemar p-value."""
    gains = sum(a < b for a, b in zip(before, after, strict=True))
    losses = sum(a > b for a, b in zip(before, after, strict=True))
    # Under the null, each discordant pair favours either checkpoint with probability 1/2.
    n = gains + losses
    tail = sum(math.comb(n, k) for k in range(min(gains, losses) + 1))
    return {"gains": gains, "losses": losses, "mcnemar_p": min(1.0, 2 * tail / 2**n)}


# ---- formal run: per-step metrics ----
run = rows(RAW / "train.log")
with open(OUT / "metrics.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["step", "tokens_seen", "train_loss", "grad_norm", "lr", "val_loss", "shard", "elapsed_s"])
    for r in run:
        w.writerow([r["step"], r["tokens_seen"], r.get("train_loss", ""), r.get("grad_norm", ""), r.get("lr", ""),
                    r.get("val_loss", ""), r["read_from"][0] if "read_from" in r else "", r["elapsed_s"]])

events = [[json.loads(line) for line in open(EXPORT / f"training-rank{k}.jsonl")] for k in range(8)]
start, end = events[0][0], events[0][-1]
ranks_agree = all(e[1:-1] == events[0][1:-1] for e in events[1:])

# step durations from consecutive elapsed times; steps that also evaluated or saved are listed separately
el = {r["step"]: r["elapsed_s"] for r in run if "train_loss" in r}
durations = {s: el[s] - el[s - 1] for s in el if s - 1 in el}
plain = [v for s, v in durations.items() if s % 250]  # no evaluation or checkpoint on these steps
slowest = sorted(durations.items(), key=lambda kv: -kv[1])[:5]

gpu = []
for k in range(8):
    gpu += [json.loads(line) for line in open(EXPORT / f"gpu-rank{k}.jsonl")]
update = [g for g in gpu if g.get("phase_at_query") == "update" and g.get("gpu_busy_pct") is not None]

val = [(r["step"], r["val_loss"]) for r in run if "val_loss" in r]
best = min(val, key=lambda sv: sv[1])
run_summary = {
    "start": {k: start[k] for k in ("parameters", "tokens_per_step", "train_tokens", "val_tokens", "vocab_size", "config",
                                    "eval_batch_size", "eval_batches", "compile", "world_size")},
    "end": end, "ranks_agree": ranks_agree, "progress_events_per_rank": len(events[0]) - 2,
    "median_plain_step_s": statistics.median(plain), "slowest_steps": slowest,
    "gpu_update_phase": {"samples": len(update),
                         "busy_pct_median": statistics.median(g["gpu_busy_pct"] for g in update),
                         "busy_pct_p10": float(np.percentile([g["gpu_busy_pct"] for g in update], 10)),
                         "power_w_median": statistics.median(g["board_power_w"] for g in update),
                         "vram_used_mib_max": max(g["vram_used_mib"] for g in update),
                         "sm_clock_mhz_median": statistics.median(g["sm_clock_mhz"] for g in update)},
    "val_best": best, "val_final": val[-1],
}
(OUT / "run_summary.json").write_text(json.dumps(run_summary, indent=1))

# ---- short tests: scaling and resume ----
scaling = {"steady_state_tokens_per_s": {"1": 316640, "2": 598175, "4": 1192606, "8": 2330490},
           "steady_state_note": "computed on the pod from per-step update timings, excluding the compiling first step; "
                                "the per-step files were on the pod's container disk and were not archived",
           "archived": {}}
for n in (1, 2, 4, 8):
    r = rows(EXPORT / f"scale-{n}.log")
    summary = next(json.loads(line)["performance_summary"] for line in open(EXPORT / f"scale-{n}.log") if '"performance_summary"' in line)
    scaling["archived"][str(n)] = {"loss_step12": [x for x in r if x["step"] == 12 and "train_loss" in x][0]["train_loss"],
                                   "per_rank_tokens_per_s_incl_compile": summary["update_tokens_per_s"]}
(OUT / "scaling.json").write_text(json.dumps(scaling, indent=1))

split_b, cont = rows(EXPORT / "split-b.log"), rows(EXPORT / "cont.log")
resume = {"continuous_step20": [r for r in cont if r["step"] == 20][0], "resumed_step20": [r for r in split_b if r["step"] == 20][0]}
(OUT / "resume.json").write_text(json.dumps(resume, indent=1))

# ---- evaluation ----
losses, kv, mc = (json.loads((RAW / name).read_text()) for name in ("losses.json", "karpathy_val.json", "mc_results.json"))
evaluation = {"our_val": {m: float(np.mean(losses[m]["val_head"]["real_vocab"])) for m in losses},
              "karpathy_val": {m: float(np.mean(kv["losses"][m]["real_vocab"])) for m in kv["losses"]},
              "karpathy_val_documents": kv["documents"], "paired": {}}
for split, data in (("our_val", {m: losses[m]["val_head"]["real_vocab"] for m in losses}),
                    ("karpathy_val", {m: kv["losses"][m]["real_vocab"] for m in kv["losses"]})):
    for m in ("s17000", "final"):
        evaluation["paired"][f"{split}:{m}-official"] = paired(data["official"], data[m])
    evaluation["paired"][f"{split}:final-s17000"] = paired(data["s17000"], data["final"])
evaluation["multiple_choice"] = {m: {t: {k: float(np.mean(v)) for k, v in r.items()} for t, r in mc[m].items()} for m in mc}
for t in ("arc_easy", "piqa"):
    for k in ("acc", "acc_norm"):
        for m in ("s17000", "final"):
            evaluation["paired"][f"{t}:{k}:{m}-official"] = paired(mc["official"][t][k], mc[m][t][k])
        evaluation["paired"][f"{t}:{k}:final-s17000"] = paired(mc["s17000"][t][k], mc["final"][t][k])
    evaluation["paired"][f"{t}:acc:final-s17000"].update(
        accuracy_changes(mc["s17000"][t]["acc"], mc["final"][t]["acc"])
    )
(OUT / "evaluation.json").write_text(json.dumps(evaluation, indent=1))

speed = json.loads((RAW / "speedup-a100.json").read_text())
(OUT / "speedup.json").write_text(json.dumps(speed, indent=1))

for name in ("shards.json", "trajectory.json"):
    if (RAW / name).exists():
        data = json.loads((RAW / name).read_text())
        if name == "shards.json":
            data.pop("window_losses")  # per-window arrays stay in the Drive archive
        (OUT / name).write_text(json.dumps(data, indent=1))
print("ranks agree:", ranks_agree, "| best val:", best, "| median plain step s:", round(run_summary["median_plain_step_s"], 4))
