"""
The reranker's probability for each candidate of a choice row (data.py): the next token's distribution over the
candidates' letters, from a vLLM chat server started with --logprobs-mode processed_logprobs, one prefill per row.
--fuse adds w * log p(letter) to the classifier's log-probabilities (a non-candidate gets its row's smallest p), w
picked by val top-1, and writes both splits' fused logits for eval/report.py.

python -m classification.rerank.score <choice.jsonl> <out.npz> --url http://127.0.0.1:8100,http://127.0.0.1:8101
python -m classification.rerank.score --fuse <val.npz> <val logits.npz[:decision.json]> <test.npz> <test logits> <out>
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

from classification.finetune.data import request
from classification.rerank.data import LETTERS, logits

WEIGHTS = [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10]


def choose(url, row, ids):
    """The probability of each of the row's candidates, in its order."""
    body = {
        "model": "cls",
        "messages": request(row)["messages"],
        "max_tokens": 1,
        "logprobs": True,
        "top_logprobs": len(ids),
        "allowed_token_ids": ids,
        "return_tokens_as_token_ids": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    r = requests.post(f"{url}/v1/chat/completions", json=body, timeout=600)
    r.raise_for_status()
    top = r.json()["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    lp = dict((int(t["token"].split(":")[1]), t["logprob"]) for t in top)
    lp = np.array([lp.get(i, -np.inf) for i in ids])
    return np.exp(lp - np.logaddexp.reduce(lp))


def score(path, out, urls, workers=64):
    rows, urls = [json.loads(line) for line in open(path)], urls.split(
        ","
    )  # rows round-robin over the servers
    k = len(rows[0]["candidates"])
    tokenize = lambda x: requests.post(
        f"{urls[0]}/tokenize",
        json={"model": "cls", "prompt": x, "add_special_tokens": False},
    )
    ids = [tokenize(x).json()["tokens"][0] for x in LETTERS[:k]]
    with ThreadPoolExecutor(workers) as pool:
        p = np.stack(
            list(
                pool.map(
                    lambda i: choose(urls[i % len(urls)], rows[i], ids),
                    range(len(rows)),
                )
            )
        )
    c, y = np.array([r["candidates"] for r in rows]), np.array(
        [r["label"] for r in rows]
    )
    np.savez(out, probs=p, candidates=c, labels=y)
    print(
        f"{out}: reranker top-1 {(c[np.arange(len(y)), p.argmax(1)] == y).mean():.4f}, gold among the candidates "
        f"{(c == y[:, None]).any(1).mean():.4f}; picks by letter {np.round(np.bincount(p.argmax(1), minlength=k) / len(y), 3)}"
    )


def fuse(z, s, w):
    """The classifier's log-probabilities plus w * log p(letter); a non-candidate gets its row's smallest p."""
    lp = z - np.logaddexp.reduce(z, axis=1, keepdims=True)
    p = np.log(np.clip(s["probs"], 1e-9, 1))
    out = lp + w * p.min(1, keepdims=True)
    rows = np.arange(len(z))[:, None]
    out[rows, s["candidates"]] = lp[rows, s["candidates"]] + w * p
    return out


def fuse_splits(val, val_logits, test, test_logits, out):
    s = {"val": np.load(val), "test": np.load(test)}
    z = {"val": logits(val_logits), "test": logits(test_logits)}
    top1 = lambda f, split: (f.argmax(1) == s[split]["labels"]).mean()
    w = max(WEIGHTS, key=lambda w: (top1(fuse(z["val"], s["val"], w), "val"), -w))
    for split in ("val", "test"):
        f = fuse(z[split], s[split], w)
        np.savez(
            f"{out}-{split}.npz", logits=f.astype(np.float16), labels=s[split]["labels"]
        )
        print(
            f"{split}: classifier top-1 {top1(z[split], split):.4f}, fused (w={w}) {top1(f, split):.4f}"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--url", default="http://127.0.0.1:8100")
    ap.add_argument("--fuse", action="store_true")
    a = ap.parse_args()
    fuse_splits(*a.paths) if a.fuse else score(*a.paths, a.url)


if __name__ == "__main__":
    main()
