# Classifier on Nemotron 3 Nano Omni

Product photo and listing in, category out. Trained in two stages, served with vLLM.

**You need:** 8 GPUs with 140 GB each (we used H200s), Docker with the NVIDIA Container Toolkit, 4 TB of free disk.
Run everything from the repo root.

## Steps

**1. Download the base model** (62 GB) and the vision code it loads

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -U huggingface_hub
hf download nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16 \
  --revision a5fba9ed825b7a641606d97c8f189ce01e3a7cf0 --local-dir models/omni
HF_HOME=.cache/hf hf download nvidia/C-RADIOv2-H --include "*.py"
```

**2. Download the training image** (NeMo AutoModel)

```bash
docker pull nvcr.io/nvidia/nemo-automodel:26.10.00
```

**3. Build the serving image** (vLLM 0.32 plus our classifier)

```bash
docker build -t classification-vllm:0.32.0 -f src/classification/serve/Dockerfile .
```

**4. Add your data** to `data/stage1/` and `data/stage2/`, in the [format below](#data-format). Start with a small sample:
the minimum sizes train in under an hour.

**5. Train**, Stage 1 then Stage 2. `omni-v1` is the run's name; use a new one every time.

```bash
docker run --rm -it --gpus all --ipc=host -v "$PWD:$PWD" -w "$PWD" --entrypoint bash \
  nvcr.io/nvidia/nemo-automodel:26.10.00 recipes/classify/train.sh omni-v1
```

**6. Build the decision layer and evaluate**, on one GPU. Prints the test scores without and with the decision layer. If
the second line is worse, `val.jsonl` doesn't match `test.jsonl` (see [Data format](#data-format)).

```bash
docker run --rm -it --gpus '"device=0"' --ipc=host -v "$PWD:$PWD" -w "$PWD" --entrypoint bash \
  classification-vllm:0.32.0 recipes/classify/evaluate.sh omni-v1
```

**7. Serve** the final model, `runs/serve/omni-v1`, on port 8100. Stop it with `docker rm -f cls-0`.

```bash
src/classification/serve/serve.sh runs/serve/omni-v1
```

```bash
curl -s http://127.0.0.1:8100/classify -H 'Content-Type: application/json' -d '{
  "messages": [
    {"role": "system", "content": "<the system prompt from your Stage 2 data>"},
    {"role": "user", "content": [
      {"type": "image_url", "image_url": {"url": "https://example.com/photo.jpg"}},
      {"type": "text", "text": "Product listing\nTitle: Airplane Piggy Bank\nBrand: Child to Cherish"}
    ]}
  ],
  "add_generation_prompt": true,
  "chat_template_kwargs": {"enable_thinking": false}
}' | python3 -c 'import json, sys; d = json.load(sys.stdin)["data"][0]; print(d["label"], max(d["probs"]))'
```

<details>
<summary><b id="data-format">Data format</b></summary>

Both stages use JSONL, one row per line. Keep the images inside the repo folder, for example in `data/images/`.
Write listings the same way in both stages and in production; leave out the fields a product doesn't have:

```
Product listing
Title: ...
Brand: ...
Description: ...
Key features:
- ...
Specifications:
- ...
```

**Stage 1**: pairs that belong together

| file in `data/stage1/` | `lhs` | `rhs` | `group` |
|---|---|---|---|
| `photo-listing.jsonl` | photo | its listing | product id |
| `product-category.jsonl` | photo and listing | its category path | category path |
| `photo-photo.jsonl` | photo | another photo of the same product | product id |

```json
{"lhs": {"image": "data/images/123-a.jpg", "text": null}, "rhs": {"image": null, "text": "Product listing\nTitle: ..."}, "group": "123"}
{"lhs": {"image": "data/images/123-a.jpg", "text": "Product listing\nTitle: ..."}, "rhs": {"image": null, "text": "Home > Decor > Piggy Banks"}, "group": "Home > Decor > Piggy Banks"}
{"lhs": {"image": "data/images/123-a.jpg", "text": null}, "rhs": {"image": "data/images/123-b.jpg", "text": null}, "group": "123"}
```

- Every `lhs` needs an image.
- The other rows of a batch are the wrong answers, except those with the same `group`.
- You need at least 80K pairs in total and 768 in each file. We used 1M.
- In `photo-photo.jsonl`, skip photos that many products share, such as logos and size charts.
- To add or drop a file, edit `files` in `src/embedding/finetune/config/v1.yml` and its instruction in  
`src/embedding/data/sources.yml`.

**Stage 2**: products with their category

| file in `data/stage2/` | contents |
|---|---|
| `train.jsonl` | labelled products |
| `val.jsonl` | labelled products, to fit the decision layer |
| `test.jsonl` | labelled products, for the final score |
| `labels.json` | list of category paths; a category's position is its `label` |
| `counts.json` | number of `train.jsonl` rows per category, in the same order |

`train.jsonl`, `val.jsonl` and `test.jsonl`, one product per line:

```json
{"messages": [{"role": "system", "content": "You are a product classifier. ..."}, {"role": "user", "content": [{"type": "image", "image_path": "data/images/123-a.jpg"}, {"type": "text", "text": "Product listing\nTitle: ..."}]}], "label": 2}
```

`labels.json`, where `"label": 2` above is the third category, Piggy Banks:

```json
["Home > Decor > Candles", "Home > Decor > Clocks", "Home > Decor > Piggy Banks"]
```

`counts.json`, here 12 candles, 3 clocks and 7 piggy banks in `train.jsonl`:

```json
[12, 3, 7]
```

- Sample `val.jsonl` and `test.jsonl` the same way, with the category mix you expect in production. The decision layer  
learns that mix, so a skewed `val.jsonl` makes the model worse.
- Use one system prompt for every row, and the same one in production.

</details>

<details>
<summary><b>Notes</b></summary>

- Each checkpoint is about 480 GB.
- The final model links to files in `runs/sft/`. To move it, copy it with `cp -rL runs/serve/omni-v1 <destination>`.
- If training stops, run step 5 again with the same name. It resumes from the last checkpoint.
- Learning rate and epochs: `src/embedding/finetune/config/v1.yml` for Stage 1, and
`src/classification/finetune/config/omni.yml` for Stage 2. We tuned them on public data, so check them on yours.

</details>
