#!/usr/bin/env bash
# Decision layer and evaluation of a run trained by train.sh, on one GPU. Runs in the serving image, from the repo root
# (see README.md):
#   recipes/classify/evaluate.sh <run name>
set -eo pipefail

export HF_HOME=$PWD/.cache/hf
export HF_HUB_OFFLINE=1
export PYTHONPATH=$PWD/src  # this repo's code, not the image's copy

RUN=${1:?the run name given to train.sh}
CKPT=runs/sft/$RUN/LATEST/model/consolidated

# Logits on val and test, from vLLM
mkdir -p runs/eval
python3 -m classification.eval.logits $CKPT runs/eval/$RUN data/stage2/val.jsonl data/stage2/test.jsonl

# Decision layer: fitted on val, written with the model to runs/serve/$RUN (replaces the folder if it exists)
rm -rf runs/serve/$RUN
python3 -m classification.eval.decision runs/eval/$RUN-val.npz $CKPT runs/serve/$RUN --counts data/stage2/counts.json

# Evaluation on test: without, then with the decision layer
python3 -m classification.eval.eval runs/eval/$RUN-test.npz runs/eval/$RUN-test.npz:runs/serve/$RUN/decision.json | tee runs/eval/$RUN-scores.txt
