"""
Stage 2 SFT. An experiment is config/v1.yml merged with each --experiment (config/<name>.yml or a YAML path), in
order; any other --dotted.key value overrides one key.

torchrun --nproc-per-node 8 -m classification.finetune.run --experiment omni
torchrun --nproc-per-node 8 -m classification.finetune.run --experiment omni omni-vision      # photo-heavy traffic
torchrun --nproc-per-node 8 -m classification.finetune.run --experiment omni src/classification/align/grpo/config/v1.yml \
    --model.pretrained_model_name_or_path <SFT checkpoint> --processor.pretrained_model_name_or_path <SFT checkpoint>
"""

import argparse
import os

"""
Every process copies the checkpoint's Python files before importing them. 
In one shared folder, a process can import a file that another is still writing; 
it crashes and the others wait for it forever.
Works around https://github.com/huggingface/transformers/issues/50843; 
remove once the image's transformers has the fix.
"""
os.environ["HF_MODULES_CACHE"] = f"/tmp/hf_modules/{os.environ.get('LOCAL_RANK', 0)}"

from nemo_automodel.components.config.loader import ConfigNode, translate_value

from classification.finetune.trainer import ClassificationTrainer
from classification.finetune.utils import load_config


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--experiment", nargs="+", required=True)
    a, overrides = ap.parse_known_args()
    cfg = ConfigNode(load_config(a.experiment))
    args = iter(overrides)
    for arg in args:  # --key value or --key=value
        key, _, value = arg.lstrip("-").partition("=")
        cfg.set_by_dotted(key, translate_value(value or next(args)))
    ClassificationTrainer(cfg).train()


if __name__ == "__main__":
    main()
