"""
Stage 1 embedding pretraining. An experiment is config/v1.yml merged with each --experiment (config/<name>.yml or
a YAML path), in order; any other --dotted.key value overrides one key.

torchrun --nproc-per-node 8 -m embedding.finetune.run --experiment bolt
"""

import argparse

from nemo_automodel.components.config.loader import ConfigNode, translate_value

from embedding.finetune.trainer import EmbeddingTrainer
from embedding.finetune.utils import load_config


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--experiment", nargs="+", required=True)
    a, overrides = ap.parse_known_args()

    cfg = ConfigNode(load_config(a.experiment))
    args = iter(overrides)
    for arg in args:  # --key value or --key=value
        key, _, value = arg.lstrip("-").partition("=")
        cfg.set_by_dotted(key, translate_value(value or next(args)))

    EmbeddingTrainer(cfg).train()


if __name__ == "__main__":
    main()
