import json
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from datasets import concatenate_datasets, load_dataset
from PIL import Image
from torch.utils.data import Dataset
from transformers import ProcessorMixin


class VLChatFineTuneDataset(Dataset):
    """
    files: a JSONL path or {path: rows to sample, -1 for all}.

    Input Sample, one JSON object per line:
        {
            "messages": [
                {"role": "system", "content": You are a helpful assistant.},
                {
                    'role': 'user',
                    'content': [
                        {
                            'type': 'image',
                            'image_path': 'data/catalogue/images/train-0.jpg'
                        },
                        {
                            'type': 'text',
                            'text': 'Product listing\nTitle: Airplane Piggy Bank\nBrand: Child to Cherish\nDescription: The sweetest gift!'
                        }
                    ]
                },
                {
                    'role': 'assistant',
                    'content': 'This is the assistant response.',
                    'reasoning_content': 'Assistant thinking and reasoning text.'
                }
            ]
        }
    """

    def __init__(self, files):
        files = {files: -1} if isinstance(files, str) else files
        # One raw line per row: the json loader decodes an answer that is itself JSON ("6172") into an int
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

    def example(self, row):
        for turn in row["messages"]:
            content = turn["content"]

            if isinstance(content, list):
                for item in content:
                    if item["type"] == "image":
                        item["image"] = Image.open(item["image_path"]).convert("RGB")
                        del item["image_path"]
                        
        return {"conversation": row["messages"]}


@dataclass
class VLChatCollator:
    """
    Examples {"conversation": chat messages, a photo as a {"type": "image", "image": PIL image} item} -> the batch
    FinetuneRecipeForVLM takes, for any processor with a chat template. The template renders each conversation, as vLLM
    does when serving; the loss covers each assistant turn from after `response_start` through `response_end`
    (Nemotron: "<|im_start|>assistant\n" and "<|im_end|>", Gemma 3: "<start_of_turn>model\n" and "<end_of_turn>"), which
    are read off the chat template unless given.
    """

    processor: ProcessorMixin
    response_start: str | None = None
    response_end: str | None = None

    @classmethod
    def collate(cls, examples, processor, response_start=None, response_end=None):
        """The config's collate_fn: AutoModel calls collate_fn(examples, processor=processor) for every batch."""
        return cls(processor, response_start, response_end)(examples)

    def __post_init__(self):
        if self.response_start is None or self.response_end is None:
            user = [{"role": "user", "content": "u"}]
            prompt = self.processor.apply_chat_template(user, tokenize=False)
            turn = self.processor.apply_chat_template(
                user + [{"role": "assistant", "content": "ANSWER"}], tokenize=False
            )
            head, tail = turn[len(prompt) :].split("ANSWER")
            # The role line opens the turn; what the template adds after it (Nemotron's <think></think>) is the answer's
            self.response_start = (
                self.response_start or head[: head.find("\n") + 1] or head
            )
            self.response_end = self.response_end or tail.split("\n")[0]

    def __call__(self, examples):
        batch = self.processor.apply_chat_template(
            [e["conversation"] for e in examples],
            tokenize=True,
            return_dict=True,
            processor_kwargs={
                "padding": True,
                "padding_side": "right",  # the tokenizers pad left; left pads would run through Nemotron's Mamba state
                "return_tensors": None,  # "pt" can't stack photos of different sizes
            },
        )
        batch = {k: self.tensor(v) for k, v in batch.items()}

        # AutoModel's VLM loss doesn't shift (it scores the logits at t against labels[:, t]), 
        # so shift here: the target at t is the token at t + 1, and the last position has none
        batch["labels"] = F.pad(
            self.labels(batch["input_ids"])[:, 1:], (0, 1), value=-100
        )
        return batch

    def labels(self, input_ids):
        """input_ids with -100 outside the assistant turns."""
        encode = lambda s: self.processor.tokenizer.encode(s, add_special_tokens=False)
        start, end = encode(self.response_start), encode(self.response_end)[0]
        labels = torch.full_like(input_ids, -100)
        for row, ids in enumerate(input_ids.tolist()):
            for i in range(len(ids) - len(start) + 1):
                if ids[i : i + len(start)] == start:
                    j = ids.index(end, i + len(start)) + 1
                    labels[row, i + len(start) : j] = input_ids[row, i + len(start) : j]
            if (labels[row] == -100).all():
                raise ValueError(
                    f"Row {row} has no assistant turn opened by {self.response_start!r}: "
                    "pass response_start and response_end for this chat template"
                )
        return labels

    @staticmethod
    def tensor(value):
        """
        A processor output as one tensor. Per-image tensors of different sizes are zero-padded to the largest and
        stacked (Nemotron Omni's dynamic resolution: the model crops each photo back to its imgs_sizes).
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
