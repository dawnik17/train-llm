#!/usr/bin/env bash
# Stage 1, then Stage 2, on 8 GPUs. Runs in the NeMo AutoModel image, from the repo root (see README.md):
#   recipes/classify/train.sh <run name>
# If it stops midway, run it again with the same name: it resumes from the last checkpoint.
set -eo pipefail

export HF_HOME=$PWD/.cache/hf
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

BASE=models/omni
RUN=${1:?give the run a name, e.g. omni-v1}

pip install -q --no-deps --no-build-isolation -e .

# Stage 1, unless Stage 2 has started
if [ ! -d runs/sft/$RUN ]; then
  if [ ! -d runs/embed/$RUN ]; then
    rm -rf .cache/ckpt/$RUN-embed
    python -m embedding.finetune.model $BASE .cache/ckpt/$RUN-embed --image-tokens 256
  fi
  torchrun --nproc-per-node 8 -m embedding.finetune.run --experiment omni \
    --model.pretrained_model_name_or_path .cache/ckpt/$RUN-embed \
    --processor.pretrained_model_name_or_path .cache/ckpt/$RUN-embed \
    --checkpoint.checkpoint_dir runs/embed/$RUN

  rm -rf .cache/ckpt/$RUN-s1
  python -m classification.finetune.model runs/embed/$RUN/LATEST/model/consolidated .cache/ckpt/$RUN-s1 \
    --labels data/stage2/labels.json --head-from-model --cosine-scale 50
fi

# Stage 2
torchrun --nproc-per-node 8 -m classification.finetune.run --experiment omni \
  --model.pretrained_model_name_or_path .cache/ckpt/$RUN-s1 \
  --processor.pretrained_model_name_or_path .cache/ckpt/$RUN-s1 \
  --checkpoint.checkpoint_dir runs/sft/$RUN
