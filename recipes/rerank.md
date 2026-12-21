# Stage 3: reranking the classifier's top 16 with one choice

Every command in the order it was run, from the repo root. The idea comes from
[rerank-as-decision](https://github.com/Ryenhails/rerank-as-decision) (one prompt holds the query and up to 16
candidates under the letters A to P; the next-token probabilities of the letters are the ranking, one prefill, nothing
generated) and [C2FT](https://arxiv.org/abs/2611.41501) (train on the model's own confusions, shuffled, so it compares
them). Here the query is a product (photo and listing) and the candidates are the classifier's top 16 classes, in
shuffled order. Code: `src/classification/rerank/` (`data.py` writes the choice rows, `score.py` reads the letters from
a vLLM server and fuses them with the classifier).

Headroom (test, decision layer): top-1, top-5 and top-16 are 56.2%, 81.7% and 90.3% for Omni, Stage 1 + 2, and 54.0%,
80.0% and 89.4% for Bolt; 42% of Omni's top-1 errors are a sibling, parent or child of the gold class.

## 1. Data

The best Omni and Bolt classifiers were trained on the old splits (36,562 train, 1,965 val rows); the notebook's
rebuild draws a different val, so their held-out rows are the old val. `data/catalogue-v1` holds the old splits in the
new row format (the new rows of the same products, matched by image file or title) and the shared test split.

```bash
python - <<'EOF'
import json, shutil
from pathlib import Path
old, new, out = Path("data/catalogue_old"), Path("data/catalogue"), Path("data/catalogue-v1")
assert json.load(open(old / "labels.json")) == json.load(open(new / "labels.json"))
key = lambda img, label, title: (img.split("/")[-1], label) if img else (label, title)
rows = {}
for split in ("train", "val"):
    for line in open(new / f"{split}.jsonl"):
        r = json.loads(line); u = r["messages"][1]["content"]
        img = next((x["image_path"] for x in u if x["type"] == "image"), None)
        title = next(x["text"] for x in u if x["type"] == "text").split("\n")[1].removeprefix("Title: ")
        rows[key(img, r["label"], title)] = line
out.mkdir(exist_ok=True)
for split in ("train", "val"):
    lines = [rows[key(r["image"], r["label"], r["fields"]["title"])] for r in map(json.loads, open(old / f"{split}.jsonl"))]
    (out / f"{split}.jsonl").write_text("".join(lines))
for f in ("test.jsonl", "labels.json"):
    shutil.copy(new / f, out / f)
shutil.copy(old / "counts.json", out / "counts.json")
EOF
for m in omni bolt; do
  python -m classification.rerank.data data/catalogue-v1/val.jsonl \
      runs/eval/cat/$m-s2-full-val.npz:runs/serve/$m-s2-full/decision.json data/catalogue-v1/labels.json \
      data/rerank/$m-val-k16.jsonl --k 16
done
```

## 2. Zero-shot probe

No training: the base generative models answer the choice over the val top 16 (Omni's for the base Omni and Gemma 4
31B, Bolt's for the base Bolt). Servers: `src/classification/serve/serve.sh` with `--logprobs-mode processed_logprobs`
(the returned log-probabilities are then the allowed letters'). Meanwhile the best classifiers score their training rows,
the reranker's training candidates.

```bash
S=src/classification/serve/serve.sh
OMNI=/sadata/nikkothari/walmart/defect-detection-full/.cache/nim/ngc/hub/models--nim--nvidia--nemotron-3-nano-omni-30b-a3b-reasoning/snapshots/hf-a5fba9e_nim_bf16
BOLT=/sadata/nikkothari/cache/hf/hub/models--nvidia--NVIDIA-Nemotron-3.5-Bolt-E4B-BF16/snapshots/49843eed8db1f1c616c47af75cfd36e07aec0667
GPU=0 PORT=8100 bash $S $OMNI --logprobs-mode processed_logprobs &
GPU=1 PORT=8101 bash $S $BOLT --logprobs-mode processed_logprobs &
GPU=2 PORT=8102 bash $S .cache/hf/gemma4-31b --logprobs-mode processed_logprobs &
for g in 3 4 5; do GPU=$g PORT=810$g bash $S runs/sft/omni-s2-full/LATEST/model/consolidated & done
for g in 6 7; do GPU=$g PORT=810$g bash $S runs/sft/bolt-s2-full/LATEST/model/consolidated & done
wait
python -m classification.rerank.score data/rerank/omni-val-k16.jsonl runs/eval/rerank/zs-omni-val.npz --url http://127.0.0.1:8100
python -m classification.rerank.score data/rerank/bolt-val-k16.jsonl runs/eval/rerank/zs-bolt-val.npz --url http://127.0.0.1:8101
GPU=2 PORT=8102 bash $S /sadata/nikkothari/cache/hf/hub/models--google--gemma-4-31B-it/snapshots/842da3794eaa0b77d5f08bae87a17459d91ff475 \
    --logprobs-mode processed_logprobs   # .cache/hf/gemma4-31b holds no weights
python -m classification.rerank.score data/rerank/omni-val-k16.jsonl runs/eval/rerank/zs-gemma31-val.npz --url http://127.0.0.1:8102
python -m classification.rerank.score --fuse runs/eval/rerank/zs-omni-val.npz \
    runs/eval/cat/omni-s2-full-val.npz:runs/serve/omni-s2-full/decision.json runs/eval/rerank/zs-omni-val.npz \
    runs/eval/cat/omni-s2-full-val.npz:runs/serve/omni-s2-full/decision.json /tmp/zs-omni   # and so for the others
python -m classification.eval.run data/catalogue-v1/train.jsonl runs/eval/cat/omni-s2-full-train.npz \
    --url http://127.0.0.1:8103,http://127.0.0.1:8104,http://127.0.0.1:8105
python -m classification.eval.run data/catalogue-v1/train.jsonl runs/eval/cat/bolt-s2-full-train.npz \
    --url http://127.0.0.1:8106,http://127.0.0.1:8107
docker stop cls-0 cls-1 cls-2 cls-3 cls-4 cls-5 cls-6 cls-7
```

Zero-shot, on val (1,965 rows, top 16, gold among them 90.4% for Omni and 89.4% for Bolt):

| reranker | its candidates | reranker alone | classifier | fused (best w on val) |
|---|---|---|---|---|
| base Omni | Omni's | 44.3% | 55.6% | 55.6% (w = 0) |
| base Bolt | Bolt's | 46.2% | 54.0% | 54.0% (w = 0) |
| Gemma 4 31B | Omni's | 48.5% | 55.6% | 55.6% (w = 0) |

No model, not even the 31B one, helps zero-shot: the report's finding that small models lower the first stage
holds here at every size tried. They do read the task (16 options, chance 6%), and the letter picks are close to
uniform (base Omni leans to A to D, 7 to 10% each against 4 to 5% for the last letters), so shuffling holds the
order bias down. The next step is therefore decision tuning: the base model trained to answer the choice.

## 3. Decision tuning

Training candidates are the classifiers' top 16 on their own training rows, as C2FT mines the model's own confusions.
The Omni classifier has memorized them (in-sample top-1 98.7%, Bolt 86.0%), so each training set is the gold and the
15 classes nearest to it; shuffled, and with the gold put in when missing, the answer is a letter. Both chat templates
render the serving prompt as the training text up to the letter (Omni's with an empty `<think></think>`).

```bash
L=data/catalogue-v1/labels.json
for m in omni bolt; do
  D=runs/serve/$m-s2-full/decision.json
  python -m classification.rerank.data data/catalogue-v1/train.jsonl runs/eval/cat/$m-s2-full-train.npz:$D $L \
      data/rerank/$m-train-k16-sft.jsonl --k 16 --train
  python -m classification.rerank.data data/catalogue-v1/val.jsonl runs/eval/cat/$m-s2-full-val.npz:$D $L \
      data/rerank/$m-val-k16-sft.jsonl --k 16 --train
  python -m classification.rerank.data data/catalogue-v1/test.jsonl runs/eval/cat/$m-s2-full-test.npz:$D $L \
      data/rerank/$m-test-k16.jsonl --k 16
done
```

The Omni reranker, in the AutoModel container on 8 GPUs (45 minutes: 2 epochs of 143 steps at 8.8 s, a checkpoint
each; loss per answer token 0.65 at the start, 0.24 after one epoch, val 0.506):

```bash
docker run --rm --name train-rerank-omni --gpus '"device=0,1,2,3,4,5,6,7"' --ipc=host -v /sadata:/sadata \
  -w /sadata/nikkothari/train-llm -e HF_HOME=/sadata/nikkothari/cache/hf -e HF_HUB_OFFLINE=1 --entrypoint bash \
  nvcr.io/nvidia/nemo-automodel:26.10.00 -c "pip install -q --no-deps -e . > /dev/null 2>&1; \
  torchrun --nproc-per-node 8 -m generation.finetune.run --experiment omni src/classification/rerank/config/omni.yml" \
  > .cache/logs/train-rerank-omni.log 2>&1
```

The rest runs as one queue, `.cache/queue-rerank.sh`: once the Omni training ends, each of its epochs is served on
two GPUs (`serve.sh <checkpoint> --logprobs-mode processed_logprobs`), scores `data/rerank/omni-{val,test}-k16.jsonl`,
is fused with the classifier (`score.py --fuse`, w on val) and compared with it (`eval/report.py`, paired), while the
Bolt reranker trains on GPUs 0 to 3 (`--experiment src/classification/rerank/config/bolt.yml`); then Bolt's epochs are
evaluated the same way. A model keeps its better epoch's consolidated weights only if they beat its classifier on val;
its other checkpoints, optimizer states and training shards are deleted. The results are appended below.

```bash
bash .cache/queue-rerank.sh > .cache/logs/queue-rerank.log 2>&1
```

## 4. Results (appended by .cache/queue-rerank.sh)

### Omni reranker

Epoch 1:

```
runs/eval/rerank/omni-e0-val.npz: reranker top-1 0.4896, gold among the candidates 0.9038; picks by letter [0.066 0.044 0.07  0.08  0.057 0.059 0.065 0.065 0.062 0.069 0.061 0.066
 0.053 0.063 0.065 0.056]
runs/eval/rerank/omni-e0-test.npz: reranker top-1 0.5001, gold among the candidates 0.9027; picks by letter [0.07  0.055 0.06  0.063 0.057 0.06  0.062 0.057 0.062 0.078 0.058 0.066
 0.056 0.07  0.066 0.06 ]
val: classifier top-1 0.5557, fused (w=0.25) 0.5644
test: classifier top-1 0.5621, fused (w=0.25) 0.5630
| metric | runs/eval/cat/omni-s2-full-test-dl.npz | runs/eval/rerank/omni-e0-fused-test.npz |
|---|---|---|
| top1 | 0.5621 | 0.5630 |
| top5 | 0.8170 | 0.8243 |
| macro_f1 | 0.5136 | 0.5186 |
| top1_unseen (n=105) | 0.1619 | 0.2286 |
| hier_f1 | 0.7928 | 0.7953 |
| nll | 1.9666 | 2.0267 |
| ece | 0.0628 | 0.1420 |
| top1 @ 0-100 tokens (n=3404) | 0.4965 | 0.4965 |
| top1 @ 100-300 tokens (n=3734) | 0.5723 | 0.5745 |
| top1 @ 300-1000 tokens (n=2384) | 0.6376 | 0.6388 |
| top1 @ 1000-inf tokens (n=136) | 0.6029 | 0.5809 |

string-match baseline top-1: 0.0335
runs/eval/rerank/omni-e0-fused-test.npz - runs/eval/cat/omni-s2-full-test-dl.npz: top-1 +0.0008 (95% CI -0.0033, +0.0048), McNemar-Holm p=0.73
```

Epoch 2:

```
no checkpoint for epoch 2
```

The training stopped at step 219 of 286: every rank raised `CUDA error: unspecified launch failure`, a device fault
(the GPUs show no ECC or remapping errors afterwards). The first Bolt run ran out of memory at step 2 (8 rows per GPU:
the loss's logits over Gemma 4's 262K-token vocabulary took 44 GiB); `config/bolt.yml` now has 2, and the queue ran
again for Bolt alone, on 8 GPUs:

```bash
BOLT_GPUS=0,1,2,3,4,5,6,7 bash .cache/queue-rerank.sh >> .cache/logs/queue-rerank.log 2>&1
```

Kept: epoch 1's weights, runs/rerank/omni/epoch_0_step_142/model/consolidated.

Trained on in-sample candidates, the reranker alone reaches 50.0% on test (44.3% zero-shot) but adds nothing
significant to the classifier (+0.08 points). Its training sets were the gold and its 15 nearest classes, while at
test the set is centered on the classifier's guess; the next run trains on cross-fitted candidates instead. The
second Bolt run was cut at step 236 of 286 (its queue's agent session restarted, and the SIGTERM reached torchrun), so
one queue now evaluates Bolt's epoch 1 and then runs the cross-fit:

```bash
bash .cache/queue-crossfit.sh > .cache/logs/queue-crossfit.log 2>&1
```

### Bolt reranker

Epoch 1 (the training was cut in epoch 2, at step 236 of 286, when the agent session that ran the queue restarted):

```
runs/eval/rerank/bolt-e0-val.npz: reranker top-1 0.5145, gold among the candidates 0.8941; picks by letter [0.074 0.072 0.077 0.096 0.054 0.056 0.058 0.071 0.061 0.055 0.051 0.052
 0.052 0.058 0.058 0.053]
runs/eval/rerank/bolt-e0-test.npz: reranker top-1 0.5056, gold among the candidates 0.8945; picks by letter [0.088 0.074 0.07  0.077 0.054 0.053 0.06  0.067 0.06  0.061 0.056 0.056
 0.056 0.06  0.055 0.055]
val: classifier top-1 0.5399, fused (w=0.5) 0.5562
test: classifier top-1 0.5402, fused (w=0.5) 0.5556
| metric | runs/eval/cat/bolt-s2-full-test-dl.npz | runs/eval/rerank/bolt-e0-fused-test.npz |
|---|---|---|
| top1 | 0.5402 | 0.5556 |
| top5 | 0.8000 | 0.8126 |
| macro_f1 | 0.4866 | 0.5070 |
| top1_unseen (n=105) | 0.2381 | 0.3048 |
| hier_f1 | 0.7793 | 0.7912 |
| nll | 2.0811 | 3.2019 |
| ece | 0.0604 | 0.1885 |
| top1 @ 0-100 tokens (n=3404) | 0.4686 | 0.4862 |
| top1 @ 100-300 tokens (n=3734) | 0.5423 | 0.5560 |
| top1 @ 300-1000 tokens (n=2384) | 0.6355 | 0.6523 |
| top1 @ 1000-inf tokens (n=136) | 0.6029 | 0.5882 |

string-match baseline top-1: 0.0335
runs/eval/rerank/bolt-e0-fused-test.npz - runs/eval/cat/bolt-s2-full-test-dl.npz: top-1 +0.0154 (95% CI +0.0106, +0.0201), McNemar-Holm p=6.7e-10
```

Kept: runs/rerank/bolt/epoch_0_step_142/model/consolidated (the best fused val top-1); the rest deleted.

### Omni reranker, cross-fitted candidates

Two Omni classifiers (the best recipe, on the even and the odd training rows) scored the rows they did not see;
the reranker trained on those top 16 and is compared here with the in-sample one.

cross-fitted train: top-1 0.4745, top-16 0.8620

Epoch 1:

```
runs/eval/rerank/omni-cf-e0-val.npz: reranker top-1 0.5155, gold among the candidates 0.9038; picks by letter [0.068 0.055 0.065 0.071 0.076 0.054 0.065 0.064 0.069 0.065 0.075 0.059
 0.053 0.056 0.052 0.052]
runs/eval/rerank/omni-cf-e0-test.npz: reranker top-1 0.5257, gold among the candidates 0.9027; picks by letter [0.063 0.066 0.056 0.06  0.083 0.055 0.064 0.062 0.069 0.072 0.069 0.057
 0.055 0.062 0.052 0.053]
val: classifier top-1 0.5557, fused (w=0.75) 0.5740
test: classifier top-1 0.5621, fused (w=0.75) 0.5754
| metric | runs/eval/cat/omni-s2-full-test-dl.npz | runs/eval/rerank/omni-cf-e0-fused-test.npz |
|---|---|---|
| top1 | 0.5621 | 0.5754 |
| top5 | 0.8170 | 0.8323 |
| macro_f1 | 0.5136 | 0.5291 |
| top1_unseen (n=105) | 0.1619 | 0.2952 |
| hier_f1 | 0.7928 | 0.8022 |
| nll | 1.9666 | 2.1152 |
| ece | 0.0628 | 0.1785 |
| top1 @ 0-100 tokens (n=3404) | 0.4965 | 0.5065 |
| top1 @ 100-300 tokens (n=3734) | 0.5723 | 0.5865 |
| top1 @ 300-1000 tokens (n=2384) | 0.6376 | 0.6548 |
| top1 @ 1000-inf tokens (n=136) | 0.6029 | 0.6029 |

string-match baseline top-1: 0.0335
runs/eval/rerank/omni-cf-e0-fused-test.npz - runs/eval/cat/omni-s2-full-test-dl.npz: top-1 +0.0133 (95% CI +0.0079, +0.0184), McNemar-Holm p=1.4e-06
```

Epoch 2:

```
runs/eval/rerank/omni-cf-e1-val.npz: reranker top-1 0.5155, gold among the candidates 0.9038; picks by letter [0.069 0.058 0.068 0.075 0.058 0.056 0.069 0.058 0.069 0.058 0.069 0.06
 0.059 0.063 0.059 0.053]
runs/eval/rerank/omni-cf-e1-test.npz: reranker top-1 0.5242, gold among the candidates 0.9027; picks by letter [0.065 0.069 0.056 0.061 0.061 0.064 0.065 0.059 0.065 0.063 0.063 0.06
 0.065 0.067 0.06  0.057]
val: classifier top-1 0.5557, fused (w=0.5) 0.5771
test: classifier top-1 0.5621, fused (w=0.5) 0.5756
| metric | runs/eval/cat/omni-s2-full-test-dl.npz | runs/eval/rerank/omni-cf-e1-fused-test.npz |
|---|---|---|
| top1 | 0.5621 | 0.5757 |
| top5 | 0.8170 | 0.8333 |
| macro_f1 | 0.5136 | 0.5321 |
| top1_unseen (n=105) | 0.1619 | 0.2762 |
| hier_f1 | 0.7928 | 0.8047 |
| nll | 1.9666 | 2.0838 |
| ece | 0.0628 | 0.1716 |
| top1 @ 0-100 tokens (n=3404) | 0.4965 | 0.5053 |
| top1 @ 100-300 tokens (n=3734) | 0.5723 | 0.5854 |
| top1 @ 300-1000 tokens (n=2384) | 0.6376 | 0.6581 |
| top1 @ 1000-inf tokens (n=136) | 0.6029 | 0.6250 |

string-match baseline top-1: 0.0335
runs/eval/rerank/omni-cf-e1-fused-test.npz - runs/eval/cat/omni-s2-full-test-dl.npz: top-1 +0.0136 (95% CI +0.0086, +0.0188), McNemar-Holm p=4.4e-07
```

Kept: runs/rerank/omni-cf/epoch_1_step_285/model/consolidated (the best fused val top-1); the rest deleted.
