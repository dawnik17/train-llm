"""Multimodal SFT with NeMo AutoModel's VLM recipe. An experiment is config/v1.yml merged with each --experiment
(config/<name>.yml or a YAML path), in order; any other --dotted.key value overrides one key.

torchrun --nproc-per-node 8 -m generation.finetune.run --experiment omni
torchrun --nproc-per-node 8 -m generation.finetune.run --experiment gemma4 --step_scheduler.local_batch_size 2
"""

import argparse
from pathlib import Path

import yaml
from nemo_automodel.components.config.loader import ConfigNode, translate_value
from nemo_automodel.recipes.vlm.finetune import FinetuneRecipeForVLM

CONFIG = Path(__file__).parent / "config"


def merge(a, b):
    for k, v in b.items():
        a[k] = (
            merge(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
        )
    return a


def config(experiments, overrides):
    """config/v1.yml, then each experiment in order (later keys win), then the --key value overrides."""
    cfg = {}
    for name in ["v1", *experiments]:
        merge(
            cfg,
            yaml.safe_load(
                open(
                    name if name.endswith((".yml", ".yaml")) else CONFIG / f"{name}.yml"
                )
            ),
        )
    cfg = ConfigNode(cfg)
    args = iter(overrides)
    for arg in args:  # --key value or --key=value
        key, _, value = arg.lstrip("-").partition("=")
        cfg.set_by_dotted(key, translate_value(value or next(args)))
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--experiment", nargs="+", required=True)
    a, overrides = ap.parse_known_args()
    recipe = FinetuneRecipeForVLM(config(a.experiment, overrides))
    recipe.setup()
    recipe.run_train_validation_loop()


if __name__ == "__main__":
    main()
