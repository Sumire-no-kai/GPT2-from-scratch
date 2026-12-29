# Stage 6 baseline training report

[`report.pdf`](report.pdf) is the English technical report on training GPT-2 124M from scratch on 8×H100: setup, the data-parallel training system, the speed-up ladder, training dynamics (including the end-of-run validation rise), evaluation against OpenAI's GPT-2, decisions and costs.

## Contents

- `report.tex`: the source. Build with [Tectonic](https://tectonic-typesetting.github.io/): `tectonic report.tex`. The author's name needs the Noto Sans CJK SC font installed.
- `figures/`: vector figures drawn by `scripts/make_figures.py`.
- `data/`: measurements for the figures and typeset result tables. Table 8 summarises billing records separately.
  - `metrics.csv`: per-step training loss, gradient norm, learning rate, validation loss and shard of the 8×H100 run.
  - `run_summary.json`, `scaling.json`, `resume.json`: timing, GPU samples, scaling and resume tests.
  - `evaluation.json`: validation loss on two splits and ARC-Easy / PIQA accuracy. The primary metric is `acc`. The archive's `acc_norm` uses UTF-8 byte length including the leading space (labelled “per byte” in the report). The final-versus-17,000 `acc` comparisons include gains, losses and exact two-sided McNemar p-values. Approximate 95% intervals in percentage points are `100 × (diff ± 1.96 × se)`.
  - `speedup.json`: the single-A100 speed-up ladder, including per-step losses and timings.
  - `shards.json`, `trajectory.json`: shard samples vs validation, and evaluation over BF16 snapshots.
- `scripts/extract.py`: reduces the raw logs and evaluation outputs to `data/`.
- `scripts/make_figures.py`: draws `figures/` from `data/` (and, with a third argument, PNG copies for the stage notes).

## Rebuilding

To rebuild the figures and PDF from the checked-in measurements, run these commands from this directory with NumPy, Matplotlib and Tectonic installed.

```sh
python scripts/make_figures.py data figures
tectonic report.tex
```

To regenerate the measurements, `python scripts/extract.py RAW data` expects the separately archived inputs listed at the top of the script. Unpack the training log archive under `RAW/logs/` and include the two JSON files from the evaluation archive's `report/` directory at the root of `RAW`. The original steady-state scaling timings were lost when the training node was released. The script preserves the four recorded rates and extracts the separate compile-inclusive rates from the logs.

The speed-up ladder is produced by `python -m gpt2.speedup` (see `gpt2/speedup.py`).
