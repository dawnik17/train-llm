"""Decision layer, fitted on held-out logits (eval/run.py) without training: score.weight rows rescaled to the mean
row norm (rows of rarely trained classes shrink in training), then temperature T and prior weight tau' minimize NLL
of softmax(z / T + tau' log prior). The scale and T are folded into score.weight (a new checkpoint that serves as
is); tau' and the prior go to decision.json, applied client side by decide() (vLLM's score heads have no bias).

python -m classification.eval.decision <val.npz> <checkpoint> <out> --counts counts.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file


def fit(z, y, log_prior):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    z, y, log_prior = z.to(device), y.to(device), log_prior.to(device)
    t, tau = torch.zeros((), device=device, requires_grad=True), torch.zeros(
        (), device=device, requires_grad=True
    )
    opt = torch.optim.LBFGS([t, tau], max_iter=100, line_search_fn="strong_wolfe")

    def nll():
        opt.zero_grad()
        loss = F.cross_entropy(z / t.exp() + tau * log_prior, y)
        loss.backward()
        return loss

    opt.step(nll)
    return t.exp().item(), tau.item()


def head(src):
    shard = json.load(open(src / "model.safetensors.index.json"))["weight_map"][
        "score.weight"
    ]
    return shard, load_file(src / shard)


def fold(src, dst, scale):
    """dst: src's files symlinked, except the shard holding score.weight, rewritten with row i times scale[i]."""
    shard, tensors = head(src)
    dst.mkdir(parents=True)
    for f in src.iterdir():
        if f.name != shard:
            (dst / f.name).symlink_to(f.resolve())
    w = tensors["score.weight"]
    tensors["score.weight"] = (w.float() * scale[:, None]).to(w.dtype)
    save_file(tensors, dst / shard, metadata={"format": "pt"})


def decide(logits, d, labels):
    """One row's class from the folded checkpoint's logits."""
    z = torch.as_tensor(logits).float() + d["tau"] * torch.tensor(d["log_prior"])
    return labels[int(z.argmax())]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("val")
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--counts", required=True)
    a = ap.parse_args()
    data = np.load(a.val)
    z, y = (
        torch.from_numpy(data["logits"]).float(),
        torch.from_numpy(data["labels"]).long(),
    )
    prior = torch.tensor(json.load(open(a.counts)), dtype=torch.float)
    log_prior = (prior.clamp_min(1) / prior.sum()).log()
    norm = head(a.checkpoint)[1]["score.weight"].float().norm(dim=1)
    scale = norm.mean() / norm
    temperature, tau = fit(z * scale, y, log_prior)
    fold(a.checkpoint, a.out, scale / temperature)
    d = {
        "temperature": temperature,
        "scale": scale.tolist(),
        "tau": tau,
        "log_prior": log_prior.tolist(),
    }
    (a.out / "decision.json").write_text(json.dumps(d))
    print(f"T={temperature:.3f} tau'={tau:.3f}; {a.out}/decision.json")


if __name__ == "__main__":
    main()
