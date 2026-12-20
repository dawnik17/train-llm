from nemo_automodel.recipes.vlm.finetune import FinetuneRecipeForVLM
import torch.nn as nn
import torch
import json
import torch.nn.functional as F

from classification.finetune.utils import coarse_ids


class ClassificationTrainer(FinetuneRecipeForVLM):
    def train(self):
        self.setup()
        self.run_train_validation_loop()


class ClassificationLoss(nn.Module):
    """
    Logit-adjusted cross-entropy (Menon et al., 2021) in fp32, plus cross-entropy on coarser taxonomy levels,
    whose probabilities are sums of leaf probabilities.

    counts: JSON list of training examples per class; tau * log(prior) is added to the logits (tau=0: plain CE).
    labels: labels.json (" > " paths), for the coarse levels at `depths`, weighted by `aux`.
    """

    def __init__(self, counts=None, tau=1.0, labels=None, depths=(1, 2), aux=0.1):
        super().__init__()
        prior = (
            torch.tensor(json.load(open(counts)), dtype=torch.float)
            if counts
            else torch.ones(1)
        )
        self.log_prior = tau * (prior.clamp_min(1) / prior.sum()).log()
        self.parents = (
            [coarse_ids(json.load(open(labels)), d) for d in depths]
            if labels and aux
            else []
        )
        self.aux = aux

    def forward(self, logits, labels, num_label_tokens=None, **_):
        """
        "logits": [batch, classes]: the logits for each class
        "labels": [batch, 1]: the labels for each example
        "num_label_tokens": the number of label tokens in the batch
        """
        logits = logits.float().flatten(0, -2) + self.log_prior.to(logits.device)
        labels = labels.flatten()

        loss = F.cross_entropy(logits, labels, reduction="sum")
        p = logits.softmax(-1)
        for parent in self.parents:
            parent = parent.to(p.device)
            coarse = p.new_zeros(len(p), int(parent.max()) + 1).index_add_(1, parent, p)
            loss = loss + self.aux * F.nll_loss(
                coarse.clamp_min(1e-12).log(), parent[labels], reduction="sum"
            )
        return loss / num_label_tokens