"""What the model sees, from a JSONL row to a batch.

1. Rows (JSONL, built by classification/data/dataset.ipynb): {"messages": [system turn, user turn], "label": class id}.
2. ClassificationDataset (config: dataset): row -> example {"conversation", "label"}: the messages, each photo a
   {"type": "image", "image": PIL image} item.
3. ClassificationCollator (config: dataloader.collate_fn): examples -> the batch model.forward takes: input_ids and
   attention_mask [batch, tokens] (right-padded), the processor's image tensors, labels [batch, 1]. There is no
   assistant turn: the model pools the prompt's last token into the class logits, as vLLM's /pooling does.
4. request: a row -> the vLLM /pooling request; serving sees the same prompt (eval/run.py).
"""

import base64
import json
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from datasets import concatenate_datasets, load_dataset
from PIL import Image
from torch.utils.data import Dataset
from transformers import ProcessorMixin


def images(messages, item):
    """The messages with each {"type": "image", "image_path"} content item replaced by item(image_path)."""
    return [
        (
            {
                **m,
                "content": [
                    item(x["image_path"]) if x["type"] == "image" else x
                    for x in m["content"]
                ],
            }
            if isinstance(m["content"], list)
            else m
        )
        for m in messages
    ]


class ClassificationDataset(Dataset):
    """
    files: a JSONL path or {path: rows to sample, -1 for all}.

    Input Sample, one JSON object per line:
        {
            "messages": [
                {"role": "system", "content": "You are a product taxonomy classifier for an online retail catalog. ..."},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image_path": "data/catalogue/images/train-0.jpg"},
                        {"type": "text", "text": "Product listing\nTitle: Airplane Piggy Bank\nBrand: Child to Cherish\nDescription: The sweetest gift!"}
                    ]
                }
            ],
            "label": 6172
        }

    label: the class id, the class name's index in labels.json (6172: "Home & Garden > Decor > Piggy Banks & Money
        Jars > Piggy Banks").
    """

    def __init__(self, files):
        files = {files: -1} if isinstance(files, str) else files
        # One raw line per row: the json loader decodes a string turn that is itself JSON ("6172") into an int
        parts = [load_dataset("text", data_files=path, split="train") for path in files]
        self.rows = concatenate_datasets(
            [
                d if n == -1 else d.shuffle(seed=42).select(range(n))
                for d, n in zip(parts, files.values())
            ]
        )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.example(json.loads(self.rows[i]["text"]))

    @staticmethod
    def example(row):
        photo = lambda path: {"type": "image", "image": Image.open(path).convert("RGB")}
        return {"conversation": images(row["messages"], photo), "label": row["label"]}


@dataclass
class ClassificationCollator:
    processor: ProcessorMixin

    @classmethod
    def collate(cls, examples, processor):
        """The config's collate_fn: AutoModel calls collate_fn(examples, processor=processor) for every batch."""
        return cls(processor)(examples)

    def __call__(self, examples):
        # transformers gives a keyword the template doesn't use (Gemma 3's has no enable_thinking) to the processor in
        # place of processor_kwargs
        thinking = "enable_thinking" in str(self.processor.chat_template)
        batch = self.processor.apply_chat_template(
            [e["conversation"] for e in examples],
            add_generation_prompt=True,  # the pooled last token, as vLLM renders the prompt
            tokenize=True,
            return_dict=True,
            processor_kwargs={
                "padding": True,
                "padding_side": "right",  # the tokenizers pad left; left pads would run through Nemotron's Mamba state
                "return_tensors": None,  # "pt" can't stack photos of different sizes
            },
            **({"enable_thinking": False} if thinking else {}),
        )
        batch = {k: self.tensor(v) for k, v in batch.items()}
        batch["labels"] = torch.tensor([[e["label"]] for e in examples])
        return batch

    @staticmethod
    def tensor(value):
        """
        A processor output as one tensor. Per-image tensors of different sizes are zero-padded to the largest and
        stacked (Nemotron Omni's dynamic resolution: the model crops each photo back to its imgs_sizes, as vLLM does).
        """
        if isinstance(value, list) and value and isinstance(value[0], torch.Tensor):
            shape = [max(s) for s in zip(*(x.shape for x in value))]
            return torch.stack(
                [
                    F.pad(
                        x,
                        [
                            p
                            for d in reversed(range(x.dim()))
                            for p in (0, shape[d] - x.shape[d])
                        ],
                    )
                    for x in value
                ]
            )
        return torch.as_tensor(value)


def request(row):
    """The vLLM /pooling request for one row: every class's logit, as base64 float16."""

    def image_url(path):
        with open(path, "rb") as f:
            url = "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()
        return {"type": "image_url", "image_url": {"url": url}}

    return {
        "messages": images(row["messages"], image_url),
        "add_generation_prompt": True,
        "task": "classify",
        "chat_template_kwargs": {"enable_thinking": False},
        "use_activation": False,
        "encoding_format": "base64",
        "embed_dtype": "float16",
    }
