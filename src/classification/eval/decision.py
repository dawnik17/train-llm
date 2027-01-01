"""
https://arxiv.org/abs/1910.09217
https://arxiv.org/abs/2007.07314
https://arxiv.org/abs/1706.04599
https://arxiv.org/abs/1901.06852

For class i with raw logit z_i:
final_i = z_i * scale_i / T  +  tau * log_prior_i
    - we learn tau and T

python -m classification.eval.decision <val.npz> <checkpoint> <out> --counts counts.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file


def fit(logits, labels, log_prior):
    """
    https://arxiv.org/pdf/2007.07314

    Section 4.1 and 5.1
    eq 9 (after training; post-hoc)and eq 10 (during training)
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logits, labels, log_prior = (
        logits.to(device),
        labels.to(device),
        log_prior.to(device),
    )
    t, tau = torch.zeros((), device=device, requires_grad=True), torch.zeros(
        (), device=device, requires_grad=True
    )
    opt = torch.optim.LBFGS([t, tau], max_iter=100, line_search_fn="strong_wolfe")

    def nll():
        opt.zero_grad()
        loss = F.cross_entropy(logits / t.exp() + tau * log_prior, labels)
        loss.backward()
        return loss

    opt.step(nll)
    return t.exp().item(), tau.item()


def head(src):
    # Dict of which safetensor file contains a given model weight component
    # Example: 'sound_encoder.encoder.layers.6.conv.norm.num_batches_tracked': 'model-00001-of-00018.safetensors'
    shard = json.load(open(src / "model.safetensors.index.json"))
    shard = shard["weight_map"]["score.weight"]
    return shard, load_file(src / shard)


def fold(src, dst, scale, bias):
    """dst: src's files symlinked, except the shard holding score.weight, rewritten with row i times scale[i] and
    with score.bias, and the index, which lists score.bias."""
    shard, tensors = head(src)
    index = "model.safetensors.index.json"
    dst.mkdir(parents=True)

    for f in src.iterdir():
        if f.name not in (shard, index):
            (dst / f.name).symlink_to(f.resolve())

    w = tensors["score.weight"]
    tensors["score.weight"] = (w.float() * scale[:, None]).to(w.dtype)
    # Centered: same argmax and softmax, and small logits keep more precision in the clients' float16
    tensors["score.bias"] = (bias - bias.mean()).float().contiguous()
    save_file(tensors, dst / shard, metadata={"format": "pt"})

    weights = json.loads((src / index).read_text())
    weights["weight_map"]["score.bias"] = shard
    (dst / index).write_text(json.dumps(weights, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("val", type=Path, help="Validation logits and labels")
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--counts", required=True, help="List of the class counts")
    a = ap.parse_args()

    data = np.load(a.val)
    logits, labels = (
        torch.from_numpy(data["logits"]).float(),
        torch.from_numpy(data["labels"]).long(),
    )

    # log(count_class_i / count_total)
    prior = torch.tensor(json.load(open(a.counts)), dtype=torch.float)
    log_prior = (prior.clamp_min(1) / prior.sum()).log()

    """
    score_weight: [num_classes, hidden_dim]

    norm = torch.sqrt((score_weight.float() ** 2).sum(-1))
        - shape: [num_classes]
        - L2 norm of each row of score_weight i.e. of each class
    
    scale = norm.mean() / norm i.e. [num_classes]
    """
    score_weight = head(a.checkpoint)[1]["score.weight"]
    norm = score_weight.float().norm(dim=1)
    scale = norm.mean() / norm

    """
    https://arxiv.org/pdf/1910.09217: Page 5 eq 3
    Divide each class's weights by norm, because rare classes end up with smaller norms.
    
    Scaling logits is same as scaling the weights; 
    i.e. X . (W . Scale) = (X . W) . Scale
    => logit * scale = logit * mean_norm / norm
    """
    temperature, tau = fit(logits * scale, labels, log_prior)
    fold(a.checkpoint, a.out, scale=scale / temperature, bias=tau * log_prior)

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
