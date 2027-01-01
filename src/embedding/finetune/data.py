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
    # system prompt
    system = [{"role": "system", "content": instruction}] if instruction else []

    # user prompt
    image = Image.open(side["image"]).convert("RGB") if side["image"] else None
    content = [{"type": "image", "image": image}] if image else []
    content += [{"type": "text", "text": side["text"]}] if side["text"] else []
    user = [{"role": "user", "content": content}]

    return {"messages": system + user}


class PairDataset(Dataset):
    def __init__(self, files, block=1024, seed=42):
        """
        arg files: str or dict
        {"path/to/file.jsonl": -1 for all rows or N rows}
        -1 for all rows, n for N rows sampled at random

        Input Sample, one JSON object per line:
        {
            'lhs': {
                        'image': 'data/images/123.jpg',
                        'text': None
                   },
            'rhs': {
                        'image': None,
                        'text': 'Product listing\nTitle: The Thing (PS2)\nBrand: PlayStation\nDescription: ...'},
                    },
            'group': 'B00006G2PO',
        }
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

    def __call__(self, examples):
        batch = self.encode([e["lhs"]["messages"] for e in examples])
        rhs = self.encode([e["rhs"]["messages"] for e in examples])
        batch |= {f"rhs_{k}": v for k, v in rhs.items()}

        batch["labels"] = torch.tensor(
            [[zlib.crc32(e["group"].encode())] for e in examples]
        )
        return batch

    def encode(self, examples):
        # Cut the texts before the template is applied, so the photo and the generation prompt stay whole
        tokenizer = self.processor.tokenizer
        texts = [
            part
            for messages in examples
            for m in messages
            if isinstance(m["content"], list)
            for part in m["content"]
            if part["type"] == "text"
        ]
        if texts:  # a photo-photo side has none
            ids = tokenizer(
                [part["text"] for part in texts],
                add_special_tokens=False,
                truncation=True,
                max_length=self.max_tokens,
            ).input_ids
            for part, x in zip(texts, ids):
                if len(x) == self.max_tokens:
                    part["text"] = tokenizer.decode(x)

        # transformers gives a keyword the template doesn't use (Gemma 3's has no enable_thinking)
        # to the processor in place of processor_kwargs
        thinking = "enable_thinking" in str(self.processor.chat_template)
        batch = self.processor.apply_chat_template(
            examples,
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
