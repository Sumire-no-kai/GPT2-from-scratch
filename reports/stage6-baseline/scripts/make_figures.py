"""Draw the report's figures from reports/stage6-baseline/data into reports/stage6-baseline/figures (vector PDF).

Usage: python make_figures.py DATA FIGURES [NOTES_FIGURES]
With NOTES_FIGURES, PNG copies of the loss, speed-up and trajectory figures are also written there for the notes.
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

DATA, FIG = Path(sys.argv[1]), Path(sys.argv[2])
NOTES = Path(sys.argv[3]) if len(sys.argv) > 3 else None
FIG.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7.5, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.titlelocation": "left", "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight",
})
FULL, HALF = (6.3, 2.5), (3.05, 2.3)
TOKENS_PER_STEP = 524_288


def load(name):
    return json.loads((DATA / name).read_text())


def smooth(x, w):
    return np.convolve(x, np.ones(w) / w, mode="valid")


rows = list(csv.DictReader(open(DATA / "metrics.csv")))
train = [r for r in rows if r["train_loss"]]
step = np.array([int(r["step"]) for r in train])
tl = np.array([float(r["train_loss"]) for r in train])
gn = np.array([float(r["grad_norm"]) for r in train])
lr = np.array([float(r["lr"]) for r in train])
shard = np.array([int(r["shard"]) for r in train])
vs = np.array([int(r["step"]) for r in rows if r["val_loss"]])
vl = np.array([float(r["val_loss"]) for r in rows if r["val_loss"]])
evaluation = load("evaluation.json")
official_val = evaluation["our_val"]["official"]
W = 100
ts, tls = step[W - 1 :], smooth(tl, W)

# 1. loss curves
fig, (a, b) = plt.subplots(1, 2, figsize=FULL)
a.plot(ts * TOKENS_PER_STEP / 1e9, tls, color=BLUE, lw=1.1, label=f"train ({W}-step mean)")
a.plot(vs * TOKENS_PER_STEP / 1e9, vl, color=ORANGE, lw=1.4, label="validation")
a.axhline(official_val, color=INK2, lw=0.8, ls="--")
a.text(4.6, official_val + 0.05, f"OpenAI GPT-2 124M ({official_val:.3f})", color=INK2, fontsize=7)
a.set(ylim=(2.6, 4.6), xlabel="training tokens (billions)", ylabel="loss", title="(a) full run")
a.legend(loc="upper right")
m, mv = ts >= 12000, vs >= 12000
b.plot(ts[m], tls[m], color=BLUE, lw=1.0)
b.plot(vs[mv], vl[mv], color=ORANGE, lw=1.4, marker="o", ms=2)
best = int(vs[np.argmin(vl)])
b.axvline(best, color=INK2, lw=0.7, ls=":")
b.annotate(f"min {vl.min():.4f} at step {best}", (best, vl.min()), xytext=(12300, 2.86), fontsize=7, color=INK,
           arrowprops=dict(arrowstyle="-", lw=0.5, color=INK2))
b.annotate(f"final {vl[-1]:.4f}", (vs[-1], vl[-1]), xytext=(16400, 2.80), fontsize=7, color=INK,
           arrowprops=dict(arrowstyle="-", lw=0.5, color=INK2))
b.set(ylim=(2.75, 3.17), xlabel="step", title="(b) last third")
fig.tight_layout(); fig.savefig(FIG / "loss.pdf")
if NOTES: fig.savefig(NOTES / "06-loss.png", dpi=200)
plt.close(fig)

# 2. drift: train minus validation, and per-shard mean train loss
fig, (a, b) = plt.subplots(1, 2, figsize=FULL)
gap_steps = vs[(vs >= ts[0]) & (vs <= ts[-1])]
gap = [tls[np.searchsorted(ts, s)] - vl[list(vs).index(s)] for s in gap_steps]
a.axhline(0, color=INK2, lw=0.7)
a.plot(gap_steps, gap, color=BLUE, lw=1.3)
a.set(xlabel="step", ylabel="train $-$ validation loss", title="(a) train minus validation loss")
shards = np.arange(shard.max() + 1)
means = np.array([tl[shard == k].mean() for k in shards])
b.plot(shards[5:], means[5:], color=BLUE, lw=1.2, marker="o", ms=1.8)
b.set(xlabel="training shard (100M tokens each, read in order)", ylabel="mean train loss", title="(b) mean train loss per shard")
fig.tight_layout(); fig.savefig(FIG / "drift.pdf"); plt.close(fig)

# 3. optimisation signals
fig, (a, b) = plt.subplots(1, 2, figsize=FULL)
a.plot(step[W - 1 :], smooth(gn, W), color=BLUE, lw=1.1)
a.set(ylim=(0, 1.2), xlabel="step", ylabel="global gradient norm (pre-clip)", title=f"(a) gradient norm ({W}-step mean)")
b.plot(step, lr * 1e4, color=BLUE, lw=1.1)
b.set(xlabel="step", ylabel=r"learning rate ($\times 10^{-4}$)", title="(b) schedule: 715 warm-up steps, cosine to 6e-5")
fig.tight_layout(); fig.savefig(FIG / "optim.pdf"); plt.close(fig)

# 4. scaling
scaling = load("scaling.json")["steady_state_tokens_per_s"]
gpus = np.array([1, 2, 4, 8]); tps = np.array([scaling[str(g)] for g in gpus]) / 1e6
fig, a = plt.subplots(figsize=HALF)
a.plot(gpus, gpus * tps[0], color=INK2, lw=0.8, ls="--", label="linear")
a.plot(gpus, tps, color=BLUE, lw=1.4, marker="o", ms=3.5, label="measured")
for g, t in zip(gpus[1:], tps[1:]):
    a.annotate(f"{100 * t / (g * tps[0]):.0f}%", (g, t), xytext=(4, -10), textcoords="offset points", fontsize=7, color=INK)
a.set(xticks=gpus, ylim=(0, 2.7), xlabel="H100 GPUs (one node)", ylabel="tokens/s (millions)", title="Data-parallel scaling")
a.legend(loc="upper left")
fig.tight_layout(); fig.savefig(FIG / "scaling.pdf"); plt.close(fig)

# 5. speedup ladder
speed = load("speedup.json")
names = [r["stage"]["name"].replace("+vocab50304", "+vocab 50304").replace("+fused_adamw", "+fused AdamW")
         .replace("fp32", "FP32").replace("+tf32", "+TF32").replace("+bf16", "+BF16").replace("+sdpa", "+SDPA (Flash)")
         for r in speed["results"]]
tok = np.array([r["tokens_per_s"] for r in speed["results"]]) / 1e3
fig, a = plt.subplots(figsize=HALF)
y = np.arange(len(names))[::-1]
a.barh(y, tok, color=BLUE, height=0.62)
for yy, t in zip(y, tok):
    a.text(t + 2, yy, f"{t / tok[0]:.2f}$\\times$", va="center", fontsize=7, color=INK)
a.set(yticks=y, yticklabels=names, xlim=(0, tok.max() * 1.22), xlabel="tokens/s (thousands)", title="Single A100-40GB, cumulative")
a.grid(axis="y", visible=False)
fig.tight_layout(); fig.savefig(FIG / "speedup.pdf")
if NOTES: fig.savefig(NOTES / "06-speedup.png", dpi=200)
plt.close(fig)

# 6. shard samples and 7. trajectory (from the Colab report job)
if (DATA / "shards.json").exists():
    sh = load("shards.json")
    order = ["val_other", "shard49", "shard90", "shard95", "shard98"]
    labels = ["val", "49", "90", "95", "98"]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(6.3, 2.3))
    a.bar(range(5), [1e3 * sh["stats"][k]["jsd_vs_val_head"] for k in order], color=BLUE, width=0.6)
    a.set(xticks=range(5), xticklabels=labels, title=r"(a) JSD vs validation ($\times 10^{3}$)")
    b.bar(range(5), [sh["stats"][k]["duplicate_token_pct"] for k in order], color=BLUE, width=0.6)
    b.set(xticks=range(5), xticklabels=labels, title="(b) duplicated tokens (%)")
    cmp = sh["checkpoint_comparison"]; keys = ["val_other", "shard49", "shard90", "shard95", "shard98", "shard98_unseen"]
    c.axhline(0, color=INK2, lw=0.7)
    c.errorbar(range(6), [cmp[k]["diff"] for k in keys], yerr=[2 * cmp[k]["se"] for k in keys], fmt="o", ms=3, color=ORANGE, lw=1)
    c.set(xticks=range(6), xticklabels=labels + ["98*"], title="(c) loss: final − step 17000")
    for ax in (a, b, c):
        ax.set_xlabel("sample (shard)")
    fig.tight_layout(w_pad=2.0); fig.savefig(FIG / "shards.pdf"); plt.close(fig)

if (DATA / "trajectory.json").exists():
    tr = load("trajectory.json")
    snaps = sorted([t for t in tr if t["label"] == "snapshot" and t["step"] > 0], key=lambda t: t["step"])
    off = next(t for t in tr if t["label"] == "official")
    x = np.array([t["step"] for t in snaps]) * TOKENS_PER_STEP / 1e9
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.2))
    for ax, key, title in zip(axes, ("val_loss_2m", "arc_acc_norm", "piqa_acc_norm"),
                              ("(a) validation loss (2M tokens)", "(b) ARC-Easy acc_norm", "(c) PIQA acc_norm")):
        scale = 1 if key == "val_loss_2m" else 100
        ax.plot(x, [scale * t[key] for t in snaps], color=BLUE, lw=1.3, marker="o", ms=2.2)
        ax.axhline(scale * off[key], color=INK2, lw=0.8, ls="--")
        ax.set(xscale="log", xlabel="training tokens (billions)", title=title)
    axes[0].set_ylim(2.9, 5)
    axes[1].set_ylabel("accuracy (%)")
    fig.tight_layout(); fig.savefig(FIG / "trajectory.pdf")
    if NOTES: fig.savefig(NOTES / "06-trajectory.png", dpi=200)
    plt.close(fig)
print("figures:", sorted(p.name for p in FIG.glob("*.pdf")))
