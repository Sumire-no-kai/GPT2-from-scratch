# Data-order study: reanalysis of the public 45M runs

This folder holds the first part of the data-order study (plan: [`docs/research-data-order.md`](../../docs/research-data-order.md), step P1). It recomputes, from public training logs, how the order of documents changes the loss on each quality-score bucket. No model is trained or evaluated here.

## Source and licence

The logs come from Noé Flandre's [`gpt2-fineweb-edu-curriculum-learning`](https://huggingface.co/NoeFlandre/gpt2-fineweb-edu-curriculum-learning) at revision `a7323ff50d5be34265e2ec2e33a7ef1cc5c3dea3`: a 45.2M-parameter GPT-2 trained on 900M tokens of FineWeb-Edu, with 4 document orders × 2 learning-rate schedules × 6 initialization seeds. The project is released under the MIT licence, Copyright (c) 2026 Noé Flandre. The files in `data/` are derived from its `metrics.jsonl` logs; the logs themselves are not copied here. The experiments are the source author's work and any use of these numbers must cite that project.

## Contents

- `scripts/reanalyze_45m.py`: downloads the 48 logs at the pinned revision (about 12.5 MB, cached) and writes `data/`. It uses only the standard library.
- `scripts/make_figures.py`: draws `figures/` from `data/` (needs matplotlib).
- `data/runs_45m.csv`: one row per run at the final step (1,716), with the SHA-256 of the log it came from.
- `data/paired_45m.json`: "order minus shuffle" at the final step, paired by seed: mean, standard error and the number of seeds with a negative difference.
- `data/trajectory_45m.csv`: the same paired differences at each of the 36 evaluation steps.
- `figures/`: each figure as a vector PDF and a PNG preview.
- Tests: `tests/test_data_order_45m.py` (no network).

## Rebuilding

```sh
python scripts/reanalyze_45m.py CACHE data
python scripts/make_figures.py data figures
```

`CACHE` is any directory outside the repository.

## Definitions

- **Score buckets**: the source evaluates on four validation sets of 500k tokens each, with educational scores in [2.5, 3), [3, 3.5), [3.5, 4) and [4, 5].
- **Equal weights**: the mean of the four bucket losses. This is the source's own `val_loss` (checked on all 1,728 evaluation records; the largest difference is 1.2e-5). It gives the top bucket a weight of 25%, although that bucket holds 2.1% of the corpus's tokens.
- **Natural mix**: the four bucket losses weighted by each bucket's share of corpus tokens (56.0%, 30.0%, 11.9%, 2.1%, from the source's model card). It approximates the loss on naturally mixed text; it is not measured directly.
- **Shift**: the change in "top-bucket loss minus natural-mix loss". A change that all buckets share leaves it at zero.
- **Pairing**: at step 0 the four orders of one seed agree to within 6e-8 nats, so a seed fixes the initialization and runs can be paired by seed.

## Findings

All numbers are "order minus shuffle" at the final step, mean ± standard error over six seeds. A negative loss difference means the order did better.

| Schedule | Order | Top bucket [4, 5] | Natural mix | Equal weights | Shift | ARC-Easy (points) |
|---|---|---:|---:|---:|---:|---:|
| constant | ascending | −0.064 ± 0.003 | +0.065 ± 0.004 | +0.017 ± 0.004 | −0.129 ± 0.001 | +1.34 ± 0.17 |
| constant | cooldown | −0.067 ± 0.007 | +0.011 ± 0.007 | −0.019 ± 0.007 | −0.077 ± 0.001 | +0.53 ± 0.34 |
| constant | descending | +0.091 ± 0.007 | +0.014 ± 0.007 | +0.044 ± 0.007 | +0.077 ± 0.001 | −2.87 ± 0.49 |
| cosine | ascending | −0.025 ± 0.004 | +0.029 ± 0.004 | +0.009 ± 0.004 | −0.054 ± <0.001 | −1.04 ± 0.61 |
| cosine | cooldown | −0.019 ± 0.005 | +0.008 ± 0.005 | −0.002 ± 0.005 | −0.027 ± <0.001 | −0.25 ± 0.39 |
| cosine | descending | +0.056 ± 0.005 | +0.003 ± 0.005 | +0.023 ± 0.005 | +0.054 ± 0.001 | −1.10 ± 0.29 |

![Loss difference from shuffle on each score bucket at the final step](figures/45m-final.png)

1. **No order beats shuffling on the natural mix.** The closest is descending with cosine decay (+0.003 ± 0.005). Ascending is the worst order under both schedules, and it is behind shuffle in all six seeds.
2. **The ranking of the orders depends on how the buckets are weighted.** With equal weights, cooldown is best and descending is worst. With the natural mix, shuffle is best and ascending is worst.
3. **The effect of an order is a shift towards what was read last.** Ascending lowers the loss on the top bucket and raises it on the lowest one; descending does the reverse. With cosine decay the two shifts are almost equal and opposite (−0.054 and +0.054).
4. **Cosine decay shrinks both sides.** For ascending, the gain on the top bucket, the cost on the natural mix and the shift all fall by 55–61% compared with a constant learning rate.

![Loss difference from shuffle on each score bucket during training](figures/45m-trajectory.png)

5. **For most of the run, ascending is behind shuffle on every bucket.** This includes the lowest bucket, which is all it has read until about step 960: its mean difference there is positive at 32 of 35 evaluations (constant) and 33 of 35 (cosine). On the natural mix, ascending is behind in all six seeds at 13 of the 14 evaluations from step 200 to step 850 (constant) and at all 14 (cosine). The gain on the top bucket appears only at the end: from step 1,500 with a constant learning rate (6/6 from then on), and from step 1,600 with cosine decay (6/6 from step 1,700).
6. **The last 16 steps of ascending raise the loss on all four buckets** relative to shuffle when the learning rate is constant, in all six seeds. This includes the top bucket (+0.011 ± 0.003). Those steps read roughly the highest-scoring 1% of the data. The cause is not known.

![ARC-Easy difference from shuffle during training](figures/45m-arc-easy.png)

7. **ARC-Easy follows how recently the model read high-score text.** With a constant learning rate, the mean for ascending is below shuffle at every evaluation up to step 1,500 and above it from step 1,550 (+1.0 ± 0.3 at step 1,600, 6/6). Descending is ahead at every evaluation up to step 700 (+1.9 ± 0.2 at step 150, 6/6) and ends behind (−2.9 ± 0.5, 6/6). With cosine decay, ascending is never above shuffle, and no order ends above it.

## Limits

- This is an exploratory reanalysis: the comparisons were chosen after looking at the data, and many metrics were examined.
- The seeds change only the initialization. All runs of one order read the same documents in the same sequence, so the standard errors do not include variation from the data. Bumps that every curve shares at one step come from the single shuffled sequence that all comparisons use as their baseline.
- The models are small and far from converged: the natural-mix loss of shuffle is 3.918 with a constant learning rate and 4.084 with cosine decay. Part of what cosine decay "shrinks" may just be the smaller updates late in the run.
- ARC-Easy is at 33–37% (chance is 25%), so benchmark differences are only leads.
- The strip under each trajectory panel assumes the training pool has the same score mix as the whole corpus. The source did not record the pool's own mix.
