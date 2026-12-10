"""Local final-layer, positive-direction J-share pilot on the official GPT-2 124M."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from gpt2.model import GPT2
from gpt2.weights import load_gpt2_weights


def readout(vectors, dictionary):
    """Greedy nonnegative pursuit for 25 steps, an approximation to sparse NNLS."""
    residual = F.normalize(vectors).clone()
    for step in range(25):
        gain, token = (residual @ dictionary.T).max(dim=1)
        if step == 0:
            first_token = token
        residual -= gain.clamp_min(0)[:, None] * dictionary[token]
    return 1 - residual.square().sum(1), first_token


@torch.inference_mode()
def run(weights, validation):
    torch.set_num_threads(4)
    rng = torch.Generator().manual_seed(20261128)
    model = GPT2().eval()
    load_gpt2_weights(model, weights)
    projection = model.blocks[-1].mlp.c_proj
    # Fold in the final gain and the mean subtraction of GPT-2 LayerNorm.
    rows = model.lm_head.weight * model.ln_f.weight
    dictionary = F.normalize(rows - rows.mean(1, keepdim=True))
    ids = torch.randperm(projection.in_features, generator=rng)[:64]
    directions = projection.weight.T[ids]
    width = projection.out_features
    random = torch.randn(768, width, generator=rng)
    null = torch.cat([readout(batch, dictionary)[0] for batch in random.split(32)])
    scores, targets = readout(directions, dictionary)
    cutoff = null[:512].quantile(0.99)
    selected = (scores > cutoff).nonzero().flatten()
    # Evaluate up to eight flagged neurons. Fix targets before reading validation tokens.
    selected = selected[scores[selected].argsort(descending=True)[:8]]
    tokens = np.load(validation, mmap_mode="r")
    windows = [tokens[i:i + 64] for i in np.linspace(0, len(tokens) - 64, 32, dtype=int)]
    inputs = torch.tensor(np.stack(windows).astype(np.int64))
    activations, residuals = [], []
    def capture_activation(module, args):
        activations.append(args[0].flatten(0, 1))
    def capture_residual(module, args, out):
        residuals.append(out.flatten(0, 1))
    hooks = [projection.register_forward_pre_hook(capture_activation),
             model.blocks[-1].register_forward_hook(capture_residual)]
    try:
        for batch in inputs.split(4):
            model(batch)
    finally:
        for hook in hooks:
            hook.remove()
    activation, residual = torch.cat(activations), torch.cat(residuals)

    def logits(x):
        return model.lm_head(model.ln_f(x)).log_softmax(-1)

    interventions = []
    ordinary = (scores - scores.median()).abs().argsort()[:4]
    for index in torch.cat((selected, ordinary)).tolist():
        neuron, target = ids[index].item(), targets[index].item()
        a = activation[:, neuron]
        positions = a.topk(16).indices
        positions = positions[a[positions] > 0]
        if not len(positions):
            continue
        r = residual[positions]
        original = logits(r)[:, target]
        delta = a[positions, None] * directions[index]
        drop = original - logits(r - delta)[:, target]
        # Same positions, same perturbation norms, isotropic directions.
        controls = F.normalize(torch.randn(32, width, generator=rng))
        null_drops = torch.stack([(original - logits(r - delta.norm(dim=1, keepdim=True) * v)[:, target]).mean()
                                  for v in controls])
        # Match a different unit by its activation profile on the same positions.
        distance = (activation[positions] - a[positions, None]).square().mean(0)
        distance[neuron] = float("inf")
        other = distance.argmin().item()
        other_delta = activation[positions, other, None] * projection.weight[:, other]
        matched = (original - logits(r - other_delta)[:, target]).mean().item()
        interventions.append(dict(neuron=neuron, token=target, positions=len(positions),
                                  group="high" if index in selected.tolist() else "median",
                                  matched_neuron=other, matched_mean_drop=matched,
                                  mean_drop=drop.mean().item(), random_p95=null_drops.quantile(.95).item()))
    bf_rows = model.lm_head.weight.bfloat16().float() * model.ln_f.weight.bfloat16().float()
    bf_dictionary = F.normalize(bf_rows - bf_rows.mean(1, keepdim=True))
    bf_scores, bf_targets = readout(directions.bfloat16().float(), bf_dictionary)
    bf_null = torch.cat([readout(batch, bf_dictionary)[0] for batch in random[:512].split(32)])
    bf_flags = bf_scores > bf_null.quantile(.99)
    positives, recovered = readout(dictionary[1000:1016], dictionary)
    return dict(bf16_flag_changes=int((bf_flags != (scores > cutoff)).sum()),
                bf16_target_changes=int((targets != bf_targets).sum()),
                bf16_max_score_error=(bf_scores - scores).abs().max().item(),
                positive_min=positives.min().item(), positive_targets=int((recovered == torch.arange(1000, 1016)).sum()),
                layer_zero_based=11, seed=20261128, neurons=64, null_calibration=512,
                null_holdout=256, cutoff=cutoff.item(), high=int((scores > cutoff).sum()),
                null_high=int((null[512:] > cutoff).sum()), median=scores.median().item(),
                null_median=null[512:].median().item(), ids=ids.tolist(), scores=scores.tolist(),
                first_tokens=targets.tolist(), null_scores=null.tolist(), interventions=interventions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("data/gpt2/model.safetensors"))
    parser.add_argument("--validation", type=Path, default=Path("data/fineweb-edu-10bt/sdpa-pilot/val.npy"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.weights, args.validation)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print({k: v for k, v in result.items() if k not in {"ids", "scores", "first_tokens", "null_scores"}})
