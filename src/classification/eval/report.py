"""Scoreboard for models' logits (eval/run.py) on the same split: metrics, top-1 by listing length, the string-match
baseline (the leaf name in the title), and paired tests against the first model: a bootstrap over duplicate clusters
(95% CI of the top-1 difference) and McNemar, Holm-corrected.

python -m classification.eval.report <rows.jsonl> <labels.json> <counts.json> a.npz[:decision.json] b.npz ...
(a model's decision.json from eval/decision.py is applied to its logits as decide() does)
"""

import argparse
import json
import math
import re

import numpy as np
import torch

from classification.finetune.utils import path_ids

LENGTHS = [0, 100, 300, 1000, math.inf]  # listing tokens, estimated as characters / 4


def text(row):
    """The user turn's text: the listing."""
    return "\n".join(
        x["text"] for x in row["messages"][-1]["content"] if x["type"] == "text"
    )


def metrics(z, y, counts, paths):
    p = z.softmax(-1)
    conf, pred = p.max(1)
    hit = (pred == y).float()
    m = {
        "top1": hit.mean(),
        "top5": (z.topk(5).indices == y[:, None]).any(1).float().mean(),
    }
    tp, support, guessed = (
        torch.bincount(x, minlength=z.shape[1]).float() for x in (y[pred == y], y, pred)
    )
    m["macro_f1"] = (2 * tp / (support + guessed).clamp_min(1))[support > 0].mean()
    unseen = counts[y] == 0
    m[f"top1_unseen (n={int(unseen.sum())})"] = hit[unseen].mean()
    gold, guess = paths[y], paths[pred]
    m["hier_f1"] = (
        2
        * ((gold == guess) & (gold >= 0)).sum()
        / ((gold >= 0).sum() + (guess >= 0).sum())
    )
    m["nll"] = -p[torch.arange(len(y)), y].clamp_min(1e-12).log().mean()
    bins = (conf * 15).long().clamp_max(14)
    m["ece"] = sum(
        (bins == b).float().mean()
        * (hit[bins == b].mean() - conf[bins == b].mean()).abs()
        for b in range(15)
        if (bins == b).any()
    )
    return {k: float(v) for k, v in m.items()}, hit.numpy()


def string_match(rows, labels, counts):
    """The class whose leaf name is in the title (longest match; shared names go to the most frequent class),
    else the most frequent class."""
    norm = lambda s: re.findall(r"\w+", s.lower())
    names = {
        " ".join(norm(labels[i].split(" > ")[-1])): int(i) for i in np.argsort(counts)
    }
    out = []
    for r in rows:
        title = re.search(r"^Title: (.*)$", text(r), re.M)
        w = norm(title[1] if title else "")
        grams = (
            " ".join(w[i : i + n])
            for n in range(min(len(w), 8), 0, -1)
            for i in range(len(w) - n + 1)
        )
        out.append(
            next((names[g] for g in grams if g in names), int(np.argmax(counts)))
        )
    return np.array(out)


def bootstrap(a, b, groups, n=1000):
    """95% CI of mean(a - b), resampling duplicate clusters with Poisson(1) weights."""
    _, g = np.unique(groups, return_inverse=True)
    diff, size, rng = np.bincount(g, a - b), np.bincount(g), np.random.default_rng(0)
    stats = [
        (w * diff).sum() / (w * size).sum() for w in rng.poisson(1, (n, len(size)))
    ]
    return np.percentile(stats, [2.5, 97.5])


def mcnemar(a, b):
    n01, n10 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    return math.erfc(math.sqrt(max(abs(n01 - n10) - 1, 0) ** 2 / max(n01 + n10, 1) / 2))


def holm(ps):
    out, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(np.argsort(ps)):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = running
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("rows")
    ap.add_argument("labels")
    ap.add_argument("counts")
    ap.add_argument("models", nargs="+")
    a = ap.parse_args()
    rows, labels, counts = (
        [json.loads(line) for line in open(a.rows)],
        json.load(open(a.labels)),
        json.load(open(a.counts)),
    )
    y, groups = torch.tensor([r["label"] for r in rows]), [
        str(r.get("group", i)) for i, r in enumerate(rows)
    ]
    length = np.digitize([len(text(r)) / 4 for r in rows], LENGTHS[1:-1])
    results, hits = {}, {}
    for path in a.models:
        npz, _, decision = path.partition(":")
        z = torch.from_numpy(np.load(npz)["logits"]).float()
        if decision:
            d = json.load(open(decision))
            z = z * torch.tensor(d["scale"]) / d["temperature"] + d[
                "tau"
            ] * torch.tensor(d["log_prior"])
        results[path], hits[path] = metrics(
            z, y, torch.tensor(counts), path_ids(labels)
        )
        for k in range(len(LENGTHS) - 1):
            sel = length == k
            results[path][
                f"top1 @ {LENGTHS[k]}-{LENGTHS[k + 1]} tokens (n={int(sel.sum())})"
            ] = (hits[path][sel].mean() if sel.any() else float("nan"))
    print("| metric | " + " | ".join(a.models) + " |\n|---|" + "---|" * len(a.models))
    for key in results[a.models[0]]:
        print(
            f"| {key} | "
            + " | ".join(f"{results[m][key]:.4f}" for m in a.models)
            + " |"
        )
    print(
        f"\nstring-match baseline top-1: {(string_match(rows, labels, counts) == y.numpy()).mean():.4f}"
    )
    base, others = a.models[0], a.models[1:]
    adjusted = holm([mcnemar(hits[m], hits[base]) for m in others])
    for m, p in zip(others, adjusted):
        lo, hi = bootstrap(hits[m], hits[base], groups)
        print(
            f"{m} - {base}: top-1 {hits[m].mean() - hits[base].mean():+.4f} (95% CI {lo:+.4f}, {hi:+.4f}), McNemar-Holm p={p:.2g}"
        )


if __name__ == "__main__":
    main()
