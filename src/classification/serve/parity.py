"""Serving parity: vLLM's logits and AutoModel's bf16 logits, both against AutoModel in float32 on the same rows.

Production's rule (wmt-gemma3-4b-classification/utils/parity): with thousands of classes, bf16 rounding alone flips
a share of top-1 answers, so the server passes when its top-1 error is within twice AutoModel's own bf16 error.
python -m classification.serve.parity <checkpoint> <rows.jsonl> --url http://127.0.0.1:8100   (AutoModel container)
"""

import argparse
import json

import numpy as np
import torch
from nemo_automodel import NeMoAutoModelForImageTextToText
from transformers import AutoProcessor

from classification.eval.run import run
from classification.finetune.data import ClassificationCollator, ClassificationDataset


@torch.no_grad()
def automodel_logits(ckpt, rows, dtype=torch.bfloat16):
    model = (
        NeMoAutoModelForImageTextToText.from_pretrained(  # the SFT recipe's entry class; sdpa for Gemma 4's
            ckpt,
            torch_dtype=dtype,
            trust_remote_code=True,
            attn_implementation="sdpa",  # 512-dim heads
        )
        .cuda()
        .eval()
    )
    if dtype == torch.float32 and hasattr(
        model, "vision_projector"
    ):  # AutoModel's Omni rounds ViT features to bf16
        model.vision_projector.register_forward_pre_hook(
            lambda m, args: (args[0].float(), *args[1:])
        )
    processor = AutoProcessor.from_pretrained(ckpt, trust_remote_code=True)
    collate = ClassificationCollator(processor)
    out = []
    for row in rows:
        batch = collate([ClassificationDataset.example(row)])
        batch.pop("labels")
        batch = {
            k: v.cuda().to(dtype if v.is_floating_point() else v.dtype)
            for k, v in batch.items()
        }
        out.append(model(**batch).logits[0].float().cpu())
    del model
    torch.cuda.empty_cache()
    return torch.stack(out).numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ckpt")
    ap.add_argument("rows")
    ap.add_argument("--url", default="http://127.0.0.1:8100")
    ap.add_argument("-n", type=int, default=500)
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(a.rows)][: a.n]
    ref = automodel_logits(a.ckpt, rows, torch.float32)
    print(f"{len(rows)} rows vs AutoModel float32:   cos min   cos mean   top-1")
    top1 = {}
    for name, x in [
        ("AutoModel bf16", automodel_logits(a.ckpt, rows)),
        ("vLLM", run(a.url, rows).astype(np.float32)),
    ]:
        cos = (
            (x * ref).sum(-1)
            / np.linalg.norm(x, axis=-1)
            / np.linalg.norm(ref, axis=-1)
        )
        top1[name] = (x.argmax(-1) == ref.argmax(-1)).mean()
        print(f"{name:34s} {cos.min():.5f}   {cos.mean():.5f}   {top1[name]:.3f}")
    ok = 1 - top1["vLLM"] <= 2 * (1 - top1["AutoModel bf16"]) + 1 / len(rows)
    print(
        "PASS: within twice AutoModel's own bf16 error"
        if ok
        else "FAIL: vLLM is off by more than bf16 rounding"
    )


if __name__ == "__main__":
    main()
