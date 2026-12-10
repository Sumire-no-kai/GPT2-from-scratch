# Stage 6 baseline training report

[`report.pdf`](report.pdf) is the English technical report on training GPT-2 124M from scratch on 8×H100: setup, the data-parallel training system, the speed-up ladder, training dynamics (including the end-of-run validation rise), evaluation against OpenAI's GPT-2, decisions and costs.

## Contents

- `report.tex`: the source. Build with [Tectonic](https://tectonic-typesetting.github.io/): `tectonic report.tex`. The author's name needs the Noto Sans CJK SC font installed.
- `figures/`: vector figures drawn by `scripts/make_figures.py`.
- `data/`: the small files every table and figure is built from.
  - `metrics.csv`: per-step training loss, gradient norm, learning rate, validation loss and shard of the 8×H100 run.
  - `run_summary.json`, `scaling.json`, `resume.json`: timing, GPU samples, scaling and resume tests.
  - `evaluation.json`: validation loss on two splits and ARC-Easy / PIQA accuracy, with paired differences.
  - `speedup.json`: the single-A100 speed-up ladder, including per-step losses and timings.
  - `shards.json`, `trajectory.json`: shard samples vs validation, and evaluation over BF16 snapshots.
- `scripts/extract.py`: reduces the raw logs and evaluation outputs to `data/`.
- `scripts/make_figures.py`: draws `figures/` from `data/` (and, with a third argument, PNG copies for the stage notes).

## Rebuilding

The raw inputs are not in the repository: the run's logs (`train.log`, `export-logs-20261210.tar.xz`) and the per-window and per-question evaluation outputs are archived with the checkpoints.

```sh
python scripts/extract.py RAW data
python scripts/make_figures.py data figures ../../notes/qa/figures
tectonic report.tex
```

The speed-up ladder is produced by `python -m gpt2.speedup` (see `gpt2/speedup.py`).
