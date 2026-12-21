from nemo_automodel.recipes.vlm.finetune import FinetuneRecipeForVLM
import torch.nn as nn
import torch
import torch.nn.functional as F
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn


class EmbeddingTrainer(FinetuneRecipeForVLM):
    def train(self):
        self.setup()
        self.run_train_validation_loop()


class EmbeddingLoss(nn.Module):
    """
    Symmetric InfoNCE at `temperature`: each left side against the right sides of every GPU's micro-batch,
    and each right side against the left sides.
    Pairs that share a group, other than the true pair, are not negatives.
    """

    def __init__(self, temperature=0.02):
        super().__init__()
        self.temperature = temperature

    def forward(self, logits, labels, num_label_tokens=None, **_):
        """
        "logits": [2 x pairs, hidden]: the left sides, then the right sides
        "labels": [pairs, 1] group ids
        "num_label_tokens": the number of label tokens in the batch
        """
        lhs, rhs = F.normalize(logits.float(), dim=-1).chunk(2)
        group = labels.flatten()
        on = dist.is_initialized()

        gather = (lambda x: torch.cat(dist_nn.all_gather(x))) if on else (lambda x: x)
        target = (dist.get_rank() if on else 0) * len(group) + torch.arange(
            len(group), device=group.device
        )

        mask = group[:, None] == gather(group)[None]
        mask[torch.arange(len(group)), target] = False
        loss = sum(
            F.cross_entropy(
                (a @ gather(b).T / self.temperature).masked_fill(mask, float("-inf")),
                target,
                reduction="sum",
            )
            for a, b in ((lhs, rhs), (rhs, lhs))
        )
        return loss / 2 / num_label_tokens
