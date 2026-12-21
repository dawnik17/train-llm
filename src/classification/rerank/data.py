"""
Stage 3 reranking as one choice: a row's photo and listing, then a classifier's top K classes under the letters A..P,
and the question; the answer is the gold class's letter. The candidates come shuffled, so their order holds no answer.

python -m classification.rerank.data <rows.jsonl> <logits.npz>[:decision.json] <labels.json> <out.jsonl> [--k 16] [--train]

--train writes the answer as an assistant turn (generation/finetune trains on it) and, where the classifier missed the
gold, puts it in place of the last candidate.
"""

import argparse
import json
import random

import numpy as np

LETTERS = "ABCDEFGHIJKLMNOP"
QUESTION = "Which candidate is the product's category? Answer with its letter only."


def choice(row, candidates, labels):
    """The row's messages with the candidates and the question after its listing."""
    system, user = row["messages"]
    options = "\n".join(f"{x}: {labels[c]}" for x, c in zip(LETTERS, candidates))
    text = {"type": "text", "text": f"Candidates:\n{options}\n{QUESTION}"}
    return [system, {**user, "content": user["content"] + [text]}]


def logits(path):
    """A logits npz, with a decision.json (eval/decision.py) applied as eval/report.py applies it."""
    npz, _, decision = path.partition(":")
    z = np.load(npz)["logits"].astype(np.float32)
    if decision:
        d = json.load(open(decision))
        z = z * np.array(d["scale"]) / d["temperature"] + d["tau"] * np.array(
            d["log_prior"]
        )
    return z


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    for arg in ("rows", "logits", "labels", "out"):
        ap.add_argument(arg)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--train", action="store_true")
    a = ap.parse_args()
    labels = json.load(open(a.labels))
    top = (-logits(a.logits)).argsort(1)[:, : a.k].tolist()
    with open(a.out, "w") as f:
        for i, (line, cands) in enumerate(zip(open(a.rows), top)):
            row = json.loads(line)
            if a.train and row["label"] not in cands:
                cands[-1] = row["label"]
            random.Random(i).shuffle(cands)
            messages = choice(row, cands, labels)
            if a.train:
                messages.append(
                    {"role": "assistant", "content": LETTERS[cands.index(row["label"])]}
                )
            f.write(
                json.dumps(
                    {"messages": messages, "label": row["label"], "candidates": cands}
                )
                + "\n"
            )


if __name__ == "__main__":
    main()
