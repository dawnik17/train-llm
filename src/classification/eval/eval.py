"""
Basic classification metrics for models' logits (eval/run.py).
Precision, recall and F1 are macro: averaged over the classes that have rows in the split.

python -m classification.eval.eval a.npz[:decision.json] b.npz ...
"""

import json
import sys

import numpy as np
import torch


def headline(path):
    npz, _, decision = path.partition(":")
    data = np.load(npz)
    z, y = (
        torch.from_numpy(data["logits"]).float(),
        torch.from_numpy(data["labels"]).long(),
    )

    if decision:
        d = json.load(open(decision))
        z = z * torch.tensor(d["scale"]) / d["temperature"] + d["tau"] * torch.tensor(
            d["log_prior"]
        )

    pred, top5 = (
        z.softmax(-1).max(1).indices,
        z.topk(5).indices,
    )
    tp, support, guessed = (
        torch.bincount(x, minlength=z.shape[1]).float() for x in (y[pred == y], y, pred)
    )
    macro = lambda per_class: per_class[support > 0].mean().item()

    return {
        "top1": (pred == y).float().mean().item(),
        "top5": (top5 == y[:, None]).any(1).float().mean().item(),
        "precision": macro(tp / guessed.clamp_min(1)),
        "recall": macro(tp / support.clamp_min(1)),
        "f1": macro(2 * tp / (support + guessed).clamp_min(1)),
    }


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(path, " ".join(f"{k}={v:.4f}" for k, v in headline(path).items()))
