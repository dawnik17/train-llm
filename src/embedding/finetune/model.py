"""
The embedding model, its loss, and its starting checkpoint.
python -m embedding.finetune.model <checkpoint dir> <new dir>
"""

import argparse
import functools
import json
from pathlib import Path

import torch
from nemo_automodel.components.models.gemma4_moe.model import (
    Gemma4ForConditionalGeneration,
)
from nemo_automodel.components.models.nemotron_omni.model import (
    NemotronOmniForConditionalGeneration,
)
from nemo_automodel.components.training.model_output_utils import (
    get_final_hidden_states,
)
from transformers.modeling_outputs import SequenceClassifierOutput


def for_embedding(base):
    class Embedder(base):
        @functools.wraps(
            base.__init__
        )  # AutoModel routes constructor arguments by this signature
        def __init__(self, config, *args, **kwargs):
            super().__init__(config, *args, **kwargs)
            if hasattr(
                self, "vision_model"
            ):  # Omni's RADIO blocks (an nn.Sequential) escape AutoModel's checkpointing
                self.vision_model.radio_model.model.grad_checkpointing = True

        def forward(self, attention_mask, logits_to_keep=1, **kwargs):
            # AutoModel swaps loss_fn for its MaskedCrossEntropy on models whose forward lacks logits_to_keep
            rhs = {k[4:]: kwargs.pop(k) for k in list(kwargs) if k.startswith("rhs_")}
            sides = [self.embed(attention_mask, **kwargs)]
            sides += [self.embed(**rhs)] if rhs else []
            return SequenceClassifierOutput(logits=torch.cat(sides))

        def embed(self, attention_mask, **kwargs):
            out = super().forward(
                attention_mask=attention_mask,
                output_hidden_states=True,
                logits_to_keep=1,
                **kwargs,
            )

            # the last real token, with left or right padding
            last = attention_mask.cumsum(-1).argmax(-1)
            return get_final_hidden_states(out)[torch.arange(len(last)), last]

    Embedder.__name__ = Embedder.__qualname__ = base.__name__.replace(
        "ForConditionalGeneration", "ForEmbedding"
    )
    return Embedder


Gemma4ForEmbedding = for_embedding(Gemma4ForConditionalGeneration)
NemotronOmniForEmbedding = for_embedding(NemotronOmniForConditionalGeneration)


ARCH = {
    "Gemma4ForConditionalGeneration": "Gemma4ForEmbedding",
    "NemotronH_Nano_Omni_Reasoning_V3": "NemotronOmniForEmbedding",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    a = ap.parse_args()

    src, dst = a.src.resolve(), a.dst
    dst.mkdir(parents=True)
    for f in src.iterdir():
        (dst / f.name).symlink_to(f.resolve())

    for name in (
        "config.json",
        "model.safetensors.index.json",
    ):  # rewritten, never through a symlink
        obj = json.loads((src / name).read_text())
        if name == "config.json":
            arch = obj["architectures"][0]
            obj["architectures"] = [
                ARCH.get(
                    arch, arch.replace("ForSequenceClassification", "ForEmbedding")
                )
            ]
        else:
            obj["weight_map"].pop("score.weight", None)

        (dst / name).unlink()
        (dst / name).write_text(json.dumps(obj, indent=2))
    print(f"{dst}: {json.loads((dst / 'config.json').read_text())['architectures'][0]}")


if __name__ == "__main__":
    main()
