"""Training objectives for the proposed model and ablation D."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def class_balanced_weights(counts, beta):
    """Cui et al. (CVPR 2019): weight_c = (1 - beta) / (1 - beta ** n_c), summed to C."""
    counts = np.asarray(counts, dtype=np.float64)
    if (counts <= 0).any() or not 0 <= beta < 1:
        raise ValueError("Class counts must be positive and 0 <= beta < 1.")
    weights = (1.0 - beta) / (1.0 - np.power(beta, counts))
    return weights / weights.sum() * len(counts)


class ClassBalancedFocalLoss(nn.Module):
    """Class-balanced focal loss: -w_y (1 - p_y)^gamma log p_y (Lin et al., ICCV 2017).

    w_y raises the Enrolled minority, and the focal term down-weights students
    the network already classifies confidently, so training concentrates on
    the ambiguous Enrolled/Dropout boundary identified in the Lab 3 audit.
    """

    def __init__(self, counts, beta=0.999, gamma=2.0):
        super().__init__()
        self.gamma = float(gamma)
        self.register_buffer(
            "weights", torch.tensor(class_balanced_weights(counts, beta), dtype=torch.float32)
        )

    def forward(self, logits, target):
        log_probabilities = F.log_softmax(logits, dim=1)
        log_true = log_probabilities.gather(1, target.unsqueeze(1)).squeeze(1)
        focal = (1.0 - log_true.exp()).clamp_min(0).pow(self.gamma)
        return (-self.weights[target] * focal * log_true).mean()


def build_objective(config, train_labels):
    if config["loss"] == "ce":
        return nn.CrossEntropyLoss()
    if config["loss"] == "cb_focal":
        counts = np.bincount(train_labels, minlength=config["outputs"])
        return ClassBalancedFocalLoss(
            counts, beta=config["class_balance_beta"], gamma=config["focal_gamma"]
        )
    raise ValueError(f"Unknown loss {config['loss']!r}.")
