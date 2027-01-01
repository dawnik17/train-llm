"""
python3 -m classification.eval.logits <checkpoint> <out> val.jsonl test.jsonl   # writes <out>-val.npz, <out>-test.npz
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from vllm import LLM, PoolingParams


def prompt(row, tokenizer):
    """The row's messages as the model's chat template writes them, and its photo."""
    text = tokenizer.apply_chat_template(
        row["messages"],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    photos = [
        Image.open(x["image_path"]).convert("RGB")
        for x in row["messages"][-1]["content"]
        if x["type"] == "image"
    ]
    return {"prompt": text, "multi_modal_data": {"image": photos}}


def main():
    checkpoint, out, *splits = sys.argv[1:]
    llm = LLM(
        checkpoint,
        trust_remote_code=True,
        max_model_len=8192,
        limit_mm_per_prompt={"image": 1, "video": 0},
        disable_chunked_mm_input=True,
        enable_prefix_caching=False,
        mm_processor_cache_gb=0,
        gpu_memory_utilization=0.8,
    )
    for split in splits:
        rows = [json.loads(line) for line in open(split)]
        outputs = llm.encode(
            [prompt(row, llm.get_tokenizer()) for row in rows],
            pooling_task="classify",
            pooling_params=PoolingParams(use_activation=False),  # logits, not softmax
            tokenization_kwargs={"add_special_tokens": False},  # the template has them
        )
        np.savez(
            f"{out}-{Path(split).stem}.npz",
            logits=np.stack([o.outputs.data.float().numpy() for o in outputs]),
            labels=np.array([row["label"] for row in rows]),
        )


if __name__ == "__main__":
    main()
