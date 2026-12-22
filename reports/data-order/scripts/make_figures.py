"""Draw the figures of the 45M reanalysis from reports/data-order/data.

Usage: python make_figures.py DATA FIGURES
Each figure is written as a vector PDF and as a PNG preview for the README.
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DATA, FIG = Path(sys.argv[1]), Path(sys.argv[2])
FIG.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7.5, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.titlelocation": "left", "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight",
})
SCHEDULES = {"constant": "constant learning rate", "cosine": "cosine decay to 10% of peak"}
# Orders are identities: one hue and one marker each. Score buckets are ordered: one hue, light to dark.
ORDERS = {"ascending": (BLUE, "o"), "cooldown": (ORANGE, "s"), "descending": (AQUA, "^")}
BUCKETS = {"loss_25_30": ("[2.5, 3)", 0.560, "#84b9f3"), "loss_30_35": ("[3, 3.5)", 0.300, "#338ced"),
           "loss_35_40": ("[3.5, 4)", 0.119, "#1b64be"), "loss_40_50": ("[4, 5]", 0.021, "#0e3d7e")}
LAST_STEP = 1716

runs = {(r["schedule"], int(r["init_seed"]), r["order"]): r for r in csv.DictReader(open(DATA / "runs_45m.csv"))}
seeds = sorted({seed for _, seed, _ in runs})
trajectory = {}
for r in csv.DictReader(open(DATA / "trajectory_45m.csv")):
    trajectory.setdefault((r["schedule"], r["order"]), []).append(r)


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)


def series(schedule, order, column):
    rows = trajectory[schedule, order]
    return [int(r["step"]) for r in rows], [float(r[column]) for r in rows]


# 1. final step: order minus shuffle on each score bucket and under the two ways of averaging the buckets
columns = [*((key, f"{label.strip('[])').replace(', ', '–')}\n{share:.0%}") for key, (label, share, _) in BUCKETS.items()),
           ("loss_natural", "natural\nmix"), ("loss_equal", "equal\nweights")]
positions = [0, 1.15, 2.3, 3.45, 5.1, 6.6]
fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.7), sharey=True)
for ax, (schedule, title) in zip(axes, SCHEDULES.items()):
    ax.axhline(0, color=INK2, lw=0.8)
    ax.axvline(4.2, color=GRID, lw=0.8)
    for dodge, (order, (color, marker)) in zip((-0.2, 0, 0.2), ORDERS.items()):
        means = []
        for x, (key, _) in zip(positions, columns):
            d = [float(runs[schedule, s, order][key]) - float(runs[schedule, s, "shuffle"][key]) for s in seeds]
            ax.scatter([x + dodge] * len(d), d, s=5, color=color, alpha=0.35, linewidths=0, zorder=2)
            means.append(sum(d) / len(d))
        ax.plot([x + dodge for x in positions[:4]], means[:4], color=color, lw=1.2, zorder=3)
        ax.scatter([x + dodge for x in positions], means, s=26, color=color, marker=marker, edgecolors="white",
                   linewidths=0.8, zorder=4, label=order)
    ax.set_xticks(positions, [label for _, label in columns], fontsize=7)
    ax.set(title=f"({'ab'[schedule == 'cosine']}) {title}", xlim=(-0.6, 7.3))
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("validation loss minus shuffle (nats)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08),
           handletextpad=0.2, columnspacing=1.4)
fig.supxlabel("score bucket of the validation text with its share of corpus tokens; then two averages of the four buckets",
              fontsize=8, y=-0.12)
save(fig, "45m-final")

# 2. the same differences at every evaluation step
share = [s for _, s, _ in BUCKETS.values()]
colors = [color for _, _, color in BUCKETS.values()]
# What each order reads over training, as (fraction of the run, colour). Approximate: it assumes the training
# pool has the corpus's token shares. Cooldown reads the lowest-scoring 80% shuffled, then the top 20% shuffled.
reading = {"ascending": list(zip(share, colors)), "cooldown": [(0.8, "#c8c8c8"), (0.2, INK2)],
           "descending": list(zip(share[::-1], colors[::-1]))}
fig, axes = plt.subplots(3, 2, figsize=(6.3, 6.4), sharex=True, sharey=True)
for row, order in zip(axes, ORDERS):
    for ax, (schedule, title) in zip(row, SCHEDULES.items()):
        ax.axhline(0, color=INK2, lw=0.8)
        left = 0.0
        for fraction, color in reading[order]:
            ax.fill_between([left * LAST_STEP, (left + fraction) * LAST_STEP], -0.14, -0.128, color=color, linewidth=0)
            left += fraction
        for key, (label, _, color) in BUCKETS.items():
            ax.plot(*series(schedule, order, f"{key}_mean"), color=color, lw=1.3, label=f"score {label}")
        ax.plot(*series(schedule, order, "loss_natural_mean"), color=INK, lw=1.6, label="natural mix")
        ax.set(title=f"{order}, {title}", xlim=(0, LAST_STEP + 24), ylim=(-0.14, 0.14))
        ax.grid(axis="x", visible=False)
axes[0][0].text(20, -0.122, "strip: score bucket being read (approximate)", fontsize=6.5, color=INK2, va="bottom")
axes[1][0].text(20, -0.122, "lowest-scoring 80% of tokens, shuffled", fontsize=6.5, color=INK2, va="bottom")
axes[1][0].text(LAST_STEP, -0.122, "top 20%", fontsize=6.5, color=INK2, va="bottom", ha="right")
for ax in axes[-1]:
    ax.set_xlabel("training step (524,288 tokens each)")
fig.supylabel("validation loss minus shuffle (nats)", fontsize=8)
handles, names = axes[0][0].get_legend_handles_labels()
fig.legend(handles, names, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.02), handlelength=1.6, columnspacing=1.2)
fig.tight_layout()
save(fig, "45m-trajectory")

# 3. ARC-Easy over training
fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.5), sharey=True)
for ax, (schedule, title) in zip(axes, SCHEDULES.items()):
    ax.axhline(0, color=INK2, lw=0.8)
    for order, (color, _) in ORDERS.items():
        steps, mean = series(schedule, order, "arc_easy_mean")
        _, se = series(schedule, order, "arc_easy_se")
        ax.fill_between(steps, [m - e for m, e in zip(mean, se)], [m + e for m, e in zip(mean, se)], color=color,
                        alpha=0.15, linewidth=0)
        ax.plot(steps, mean, color=color, lw=1.3, label=order)
    ax.set(title=f"({'ab'[schedule == 'cosine']}) {title}", xlabel="training step", xlim=(0, LAST_STEP + 24))
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("ARC-Easy minus shuffle (points)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08),
           handlelength=1.4, columnspacing=1.4)
save(fig, "45m-arc-easy")
