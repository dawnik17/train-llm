from nemo_automodel.recipes.vlm.finetune import FinetuneRecipeForVLM
import torch.nn as nn
import torch
import json
import torch.nn.functional as F


class ClassificationTrainer(FinetuneRecipeForVLM):
    def train(self):
        self.setup()
        self.run_train_validation_loop()


class ClassificationLoss(nn.Module):
    def __init__(self, counts=None, tau=1.0, labels=None, depths=(1, 2), aux=0.1):
        super().__init__()
        prior = (
            torch.tensor(json.load(open(counts)), dtype=torch.float)
            if counts
            else torch.ones(1)
        )
        self.log_prior = tau * (prior.clamp_min(1) / prior.sum()).log()
        self.parents = (
            [self.coarse_ids(json.load(open(labels)), d) for d in depths]
            if labels and aux
            else []
        )
        self.aux = aux

    @staticmethod
    def coarse_ids(labels, depth, delimiter=" > "):
        """
        labels = [
            "Home > Decor > Candles", 
            "Home > Decor > Clocks", 
            "Home > Kitchen > Pans", 
            "Toys > Games > Puzzles"
        ]
        depth = 1; return [0, 0, 0, 1] i.e. [Home, Home, Home, Toys]
        depth =2; return [0, 0, 1, 2] i.e. ["Home > Decor", "Home > Decor", "Home > Kitchen", "Toys > Games"]
        """
        prefixes = [delimiter.join(label.split(delimiter)[:depth]) for label in labels]
        index = {p: i for i, p in enumerate(dict.fromkeys(prefixes))}
        return torch.tensor([index[p] for p in prefixes])

    def forward(self, logits, labels, num_label_tokens=None, **_):
        """
        "logits": [batch, classes]: the logits for each class
        "labels": [batch, 1]: the labels for each example
        "num_label_tokens": the number of label tokens in the batch
        """

        """
        # correction during training (first line of this fn)
        https://arxiv.org/pdf/2007.07314
        Section 4.1 and 5.1
        eq 9 (after training; post-hoc)and eq 10 (during training)
        """

        """
        Loss = Main Loss + aux * (Level 1 Loss + Level 2 Loss)
        Say the product is a clock (label = 1) and the model predicts p = [0.5, 0.3, 0.1, 0.1].

        Main Loss: -log(0.3) = 1.204

        index_add_ sums the probabilities within each group:
        Level 1:  Home = 0.5 + 0.3 + 0.1 = 0.9, Toys = 0.1. The true group is Home, so the loss is -log(0.9) = 0.105
        Level 2: Home > Decor = 0.5 + 0.3 = 0.8, so the loss is -log(0.8) = 0.223
        Total Loss= 1.204 + 0.1 x (0.105 + 0.223) = 1.237, where 0.1 is aux.
        """
        logits = logits.float().flatten(0, -2) + self.log_prior.to(logits.device)
        labels = labels.flatten()

        # Main Loss
        loss = F.cross_entropy(logits, labels, reduction="sum")

        # Auxiliary Losses
        p = logits.softmax(-1)
        for parent in self.parents:
            parent = parent.to(p.device)
            coarse = p.new_zeros(len(p), int(parent.max()) + 1).index_add_(1, parent, p)
            loss = loss + self.aux * F.nll_loss(
                coarse.clamp_min(1e-12).log(), parent[labels], reduction="sum"
            )
        return loss / num_label_tokens
