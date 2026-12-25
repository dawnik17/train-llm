"""
The SeuenceClassifier class, and its starting checkpoint.

1. Model: a stock AutoModel VLM (Gemma 4, Nemotron Omni; Gemma 3 is transformers' own class) plus a `score` head
   [classes, hidden] on the last real token's final hidden state: model(**batch).logits is [batch, classes].
   With cosine_scale in the config, a cosine head: scale x cos(hidden state, class row).
   Registered with AutoModel through pyproject entry points, by the architecture names the checkpoint carries.

2. Checkpoint: symlinked base weights plus score.safetensors, the head initialized from the class names; AutoModel
   trains it and vLLM serves it unchanged (serve/models.py).

python -m classification.finetune.model <base dir> <new dir> --labels labels.json [--image-tokens N]
python -m classification.finetune.model <base dir> <new dir> --num-labels 7000 --image-tokens 280  # random head
python -m classification.finetune.model <Stage 1 dir> <new dir> --labels labels.json --head-from-model  # from Stage 1
python -m classification.finetune.model <Stage 1 dir> <new dir> --labels labels.json --head-from-model --cosine-scale 50
"""

import argparse
import functools
import json
import re
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from nemo_automodel.components.models.gemma4_moe.model import (
    Gemma4ForConditionalGeneration,
)
from nemo_automodel.components.models.nemotron_omni.model import (
    NemotronOmniForConditionalGeneration,
)
from nemo_automodel.components.training.model_output_utils import (
    get_final_hidden_states,
)
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from transformers import AutoTokenizer
from transformers.modeling_outputs import SequenceClassifierOutput


class CosineLinear(nn.Linear):
    """The cosine head (config cosine_scale): scale x cos(hidden state, class row), in fp32."""

    def __init__(self, hidden, classes, scale):
        super().__init__(hidden, classes, bias=False)
        self.scale = scale

    def forward(self, hidden):
        return self.scale * F.linear(
            F.normalize(hidden.float(), dim=-1), F.normalize(self.weight.float(), dim=-1)
        )


def for_sequence_classification(base):
    class Classifier(base):
        @functools.wraps(base.__init__)
        def __init__(self, config, *args, **kwargs):
            super().__init__(config, *args, **kwargs)
            hidden, scale = config.get_text_config().hidden_size, getattr(config, "cosine_scale", None)
            self.score = (
                CosineLinear(hidden, config.num_labels, scale)
                if scale
                else nn.Linear(hidden, config.num_labels, bias=False)
            )

        def forward(self, attention_mask, logits_to_keep=1, **kwargs):
            # AutoModel swaps loss_fn for its MaskedCrossEntropy on models whose forward lacks logits_to_keep
            out = super().forward(
                attention_mask=attention_mask,
                output_hidden_states=True,
                logits_to_keep=1,
                **kwargs,
            )
            last = attention_mask.cumsum(-1).argmax(-1)
            hidden = get_final_hidden_states(out)[torch.arange(len(last)), last]
            return SequenceClassifierOutput(logits=self.score(hidden))

    Classifier.__name__ = Classifier.__qualname__ = base.__name__.replace(
        "ForConditionalGeneration", "ForSequenceClassification"
    )
    return Classifier


# NeMo AutoModel doesn;t have a Gemma 3 implementation of its own, and
# transformers already ships this classifier. forward only adds
class Gemma3ForSequenceClassification(transformers.Gemma3ForSequenceClassification):
    def forward(self, *args, logits_to_keep=None, **kwargs):
        """
        logits_to_keep: without it, AutoModel swaps loss_fn by its own MaskedCrossEntropy Loss
        https://github.com/NVIDIA-NeMo/Automodel/blob/main/nemo_automodel/recipes/vlm/finetune.py#L186-L192
        """
        return super().forward(*args, **kwargs)


Gemma4ForSequenceClassification = for_sequence_classification(
    Gemma4ForConditionalGeneration
)
NemotronOmniForSequenceClassification = for_sequence_classification(
    NemotronOmniForConditionalGeneration
)

ARCH = {
    "Gemma3ForConditionalGeneration": "Gemma3ForSequenceClassification",
    "Gemma4ForConditionalGeneration": "Gemma4ForSequenceClassification",
    "NemotronH_Nano_Omni_Reasoning_V3": "NemotronOmniForSequenceClassification",
}


def write_json(path, obj):
    path.unlink(
        missing_ok=True
    )  # never write through a symlink into the base checkpoint
    path.write_text(json.dumps(obj, indent=2))


def head_from_names(src, weight_map, labels):
    """
    Each row the mean output embedding of the label's tokens (it scores a class by the average next-token logit of
    its name: a zero-shot start), centered over labels (shared tokens such as " > " and the top levels would
    otherwise favor one-word classes) and normalized to the embedding's mean row norm.
    """
    # Get the embedding weights from the model
    keys = [k for k in weight_map if re.search(r"(lm_head|embed_tokens)\.weight$", k)]
    key = min(keys, key=lambda k: "lm_head" not in k)

    with safe_open(src / weight_map[key], "pt") as f:
        emb = f.get_tensor(key).float()

    # Tokenize the labels
    tok = AutoTokenizer.from_pretrained(src, trust_remote_code=True)
    rows = torch.stack(
        [
            emb[tok(label, add_special_tokens=False).input_ids].mean(0)
            for label in labels
        ]
    )
    return F.normalize(rows - rows.mean(0), dim=-1) * emb.norm(dim=-1).mean()


@torch.no_grad()
def head_from_model(src, labels, temperature=0.02, batch=64):
    """
    Use this while using the embedding stage (stage-1) checkpoint!
    """
    from nemo_automodel import NeMoAutoModelForImageTextToText
    from transformers import AutoProcessor

    from classification.finetune.data import ClassificationCollator

    model = NeMoAutoModelForImageTextToText.from_pretrained(
        str(src),
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    model = model.cuda().eval()
    collate = ClassificationCollator(
        AutoProcessor.from_pretrained(str(src), trust_remote_code=True)
    )
    rows = []
    for i in range(0, len(labels), batch):
        b = collate(
            [
                {
                    "conversation": [
                        {"role": "user", "content": [{"type": "text", "text": label}]}
                    ],
                    "label": 0,
                }
                for label in labels[i : i + batch]
            ]
        )
        b.pop("labels")
        rows.append(model(**{k: v.cuda() for k, v in b.items()}).logits.float().cpu())
    rows = torch.cat(rows)
    return F.normalize(rows, dim=-1) / (temperature * rows.norm(dim=-1).mean())


def set_image_budget(src, dst, cfg, tokens):
    """Image tokens per photo, in both the config vLLM reads and the processor config training reads."""
    if cfg["model_type"] == "gemma4":
        cfg["vision_config"]["default_output_length"] = tokens
        name = "processor_config.json"
        p = json.loads((src / name).read_text())
        p["image_seq_length"] = tokens
        p["image_processor"].update(max_soft_tokens=tokens, image_seq_length=tokens)

    else:  # Nemotron Omni: 16 px patches, 4 patches per token after pixel shuffle
        patches = dict(
            min_num_patches=min(1024, 4 * tokens), max_num_patches=4 * tokens
        )
        cfg["vision_config"].update(patches)
        cfg["vision_config"]["args"].update(patches)
        name = "preprocessor_config.json"
        p = json.loads((src / name).read_text()) | patches

    write_json(dst / name, p)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    head = ap.add_mutually_exclusive_group(required=True)
    head.add_argument(
        "--labels",
        type=Path,
        help="JSON list of class names; the index is the class id",
    )
    head.add_argument(
        "--num-labels", type=int, help="a random head with this many classes instead"
    )
    ap.add_argument(
        "--image-tokens", type=int, help="image budget; default: the base model's"
    )
    ap.add_argument(
        "--head-from-model",
        action="store_true",
        help="head rows from the source model's class-name embeddings",
    )
    ap.add_argument(
        "--cosine-scale",
        type=float,
        help="a cosine head: the logits are this x cos (1 / Stage 1's temperature: 50)",
    )
    a = ap.parse_args()

    src, dst = a.src.resolve(), a.dst
    dst.mkdir(parents=True)
    for f in src.iterdir():
        (dst / f.name).symlink_to(f.resolve())
    cfg = json.loads((src / "config.json").read_text())
    if (src / "model.safetensors.index.json").exists():
        index = json.loads((src / "model.safetensors.index.json").read_text())
    else:
        with safe_open(src / "model.safetensors", "pt") as f:
            index = {
                "metadata": {},
                "weight_map": dict.fromkeys(f.keys(), "model.safetensors"),
            }

    labels = (
        json.loads(a.labels.read_text())
        if a.labels
        else [f"class_{i}" for i in range(a.num_labels)]
    )
    hidden = (cfg.get("text_config") or cfg["llm_config"])["hidden_size"]
    if a.head_from_model:
        score = head_from_model(src, labels)
    elif a.labels:
        score = head_from_names(src, index["weight_map"], labels)
    else:
        score = 0.02 * torch.randn(len(labels), hidden)
    save_file(
        {"score.weight": score.to(torch.bfloat16).contiguous()},
        dst / "score.safetensors",
    )
    index["weight_map"]["score.weight"] = "score.safetensors"

    arch = cfg["architectures"][0]  # a base model, or a Stage 1 <Model>ForEmbedding
    classifier = ARCH.get(
        arch, arch.replace("ForEmbedding", "ForSequenceClassification")
    )
    cfg.update(architectures=[classifier], id2label=dict(enumerate(labels)))
    if a.cosine_scale:
        cfg["cosine_scale"] = a.cosine_scale
    if a.image_tokens:
        set_image_budget(src, dst, cfg, a.image_tokens)
    write_json(dst / "config.json", cfg)
    write_json(dst / "model.safetensors.index.json", index)
    print(f"{dst}: {cfg['architectures'][0]}")


if __name__ == "__main__":
    main()
