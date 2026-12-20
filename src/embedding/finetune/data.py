"""
1. Task files (built by embedding.data.*, listed with their instruction in embedding/data/sources.yml): rows
   {"lhs": {"image", "text"}, "rhs": {"image", "text"}, "group"}.
2. PairDataset (config: dataset): files {path: rows to sample, -1 for all} -> examples {"lhs", "rhs", "group"}, each
   side a chat prompt: the left side's instruction, the photo, the text. Rows come in blocks of `block` rows from one
   file, in a shuffled block order, and the dataloader does not shuffle (dataloader.shuffle: false), so every
   micro-batch on every GPU holds one task and the in-batch negatives are of its kind. `block` must be a multiple of
   local_batch_size x GPUs.
3. PairCollator (config: dataloader.collate_fn): examples -> one batch for model.forward: the left sides' input_ids
   and attention_mask [batch, tokens] (right-padded) and image tensors, and the right sides' under rhs_ keys, padded
   on their own (a category name is not padded to a photo and a listing); labels [batch, 1] are the groups as stable
   ids, for the loss's false-negative mask.
"""

import bisect
import random
import zlib
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from datasets import Features, Value, concatenate_datasets, load_dataset
from PIL import Image
from torch.utils.data import Dataset
from transformers import ProcessorMixin

MANIFEST = Path(__file__).parents[1] / "data" / "sources.yml"
SIDE = {"image": Value("string"), "text": Value("string")}
FEATURES = Features({"lhs": SIDE, "rhs": SIDE, "group": Value("string")})


def prompt(side, instruction=None):
    image = Image.open(side["image"]).convert("RGB") if side["image"] else None
    content = [{"type": "text", "text": instruction}] if instruction else []
    content += [{"type": "image"}] if image else []
    content += [{"type": "text", "text": side["text"]}] if side["text"] else []
    return {"messages": [{"role": "user", "content": content}], "image": image}


class PairDataset(Dataset):
    def __init__(self, files, block=1024, seed=42):
        """
        arg files: str or dict
        {"path/to/file.jsonl": -1 for all rows or N rows}
        -1 for all rows, n for N rows sampled at random
        """
        files = {files: -1} if isinstance(files, str) else files
        manifest = yaml.safe_load(open(MANIFEST))

        parts, blocks, self.ends, self.instructions = [], [], [], []
        for path, n in files.items():
            d = load_dataset(
                "json", data_files=path, split="train", features=FEATURES
            ).shuffle(seed=seed)
            d = d if n == -1 else d.select(range(min(n, len(d))))

            start = self.ends[-1] if self.ends else 0
            blocks += [
                range(start + i, start + i + block)
                for i in range(0, len(d) - block + 1, block)
            ]
            parts.append(d)

            self.ends.append(start + len(d))
            self.instructions.append(manifest[path]["instruction"])

        self.rows = concatenate_datasets(parts)
        random.Random(seed).shuffle(blocks)
        self.order = [i for b in blocks for i in b]

    def __len__(self):
        return len(self.order)

    def __getitem__(self, i):
        j = self.order[i]
        row = self.rows[j]
        instruction = self.instructions[bisect.bisect_right(self.ends, j)]
        return {
            "lhs": prompt(row["lhs"], instruction),
            "rhs": prompt(row["rhs"]),
            "group": row["group"],
        }


@dataclass
class PairCollator:
    """
    max_tokens bounds each text: every prompt on a side of a micro-batch is padded to that side's longest, so the
    bound sets a micro-batch's memory, and with it how many pairs (in-batch negatives) fit.
    """

    processor: ProcessorMixin
    max_tokens: int = 512

    @classmethod
    def collate(cls, features, processor, **kwargs):
        """The config's collate_fn: AutoModel calls collate_fn(examples, processor=processor) for every batch."""
        return cls(processor, **kwargs)(features)

    def __call__(self, features):
        batch = self.merge([self.encode(f["lhs"]) for f in features])
        rhs = self.merge([self.encode(f["rhs"]) for f in features])
        batch |= {f"rhs_{k}": v for k, v in rhs.items()}
        batch["labels"] = torch.tensor(
            [[zlib.crc32(f["group"].encode())] for f in features]
        )
        return batch

    def encode(self, example):
        tokenizer = self.processor.tokenizer
        for part in example["messages"][0]["content"]:
            ids = tokenizer(part.get("text", ""), add_special_tokens=False).input_ids
            if len(ids) > self.max_tokens:
                part["text"] = tokenizer.decode(ids[: self.max_tokens])

        text = self.processor.apply_chat_template(
            example["messages"],
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,
        )
        return self.processor(  # the chat template has the BOS
            text=[text],
            images=[[example["image"]]] if example["image"] else None,
            return_tensors="pt",
            add_special_tokens=False,
        )

    def merge(self, parts):
        """
        One batch from per-prompt processor outputs. Per-token tensors are right-padded (left pads would run through
        Nemotron's Mamba state before the prompt); per-image tensors are zero-padded to a common size and stacked
        (Nemotron Omni's dynamic resolution: the model crops each photo back to its imgs_sizes).
        """
        n, pad_id = (
            max(p["input_ids"].shape[1] for p in parts),
            self.processor.tokenizer.pad_token_id,
        )
        batch = {}
        for key in dict.fromkeys(k for p in parts for k in p):
            if all(
                key in p and p[key].shape[:2] == p["input_ids"].shape for p in parts
            ):
                batch[key] = torch.cat(
                    [
                        self.pad_to(p[key], (1, n), pad_id if key == "input_ids" else 0)
                        for p in parts
                    ]
                )
            else:
                images = [x for p in parts if key in p for x in p[key]]
                shape = [max(s) for s in zip(*(x.shape for x in images))]
                batch[key] = torch.stack([self.pad_to(x, shape) for x in images])
        return batch

    @staticmethod
    def pad_to(x, shape, value=0):
        """x padded at the end of every dimension to `shape`."""
        return F.pad(
            x,
            [n for d in reversed(range(x.dim())) for n in (0, shape[d] - x.shape[d])],
            value=value,
        )
