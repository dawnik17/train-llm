"""
Every class's logit for each row of a split, from vLLM classifier servers (rows round-robin over the URLs).
--mask hides the user turn's items for robustness checks: image (text only) or text (image only).

python -m classification.eval.run <rows.jsonl> <out.npz> --url http://127.0.0.1:8100,http://127.0.0.1:8101 [--mask image]
"""

import argparse
import base64
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

from classification.finetune.data import request


def logits(url, row):
    r = requests.post(f"{url}/pooling", json=request(row), timeout=600)
    r.raise_for_status()
    return np.frombuffer(
        base64.b64decode(r.json()["data"][0]["data"]), dtype=np.float16
    )


def run(urls, rows, workers=64):
    urls = urls.split(",")
    with ThreadPoolExecutor(workers) as pool:
        return np.stack(
            list(
                pool.map(
                    lambda i: logits(urls[i % len(urls)], rows[i]), range(len(rows))
                )
            )
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("rows")
    ap.add_argument("out")
    ap.add_argument("--url", default="http://127.0.0.1:8100")
    ap.add_argument("--mask", nargs="*", default=[], choices=["image", "text"])
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(a.rows)]
    for r in rows:
        user = r["messages"][-1]
        user["content"] = [x for x in user["content"] if x["type"] not in a.mask]
    np.savez(
        a.out, logits=run(a.url, rows), labels=np.array([r["label"] for r in rows])
    )


if __name__ == "__main__":
    main()
