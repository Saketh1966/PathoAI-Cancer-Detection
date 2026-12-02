"""Loss functions and class-imbalance weighting for pathology classification."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_class_weights(labels: list[int] | np.ndarray, num_classes: int) -> torch.Tensor:
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    total = counts.sum()
    weights = total / (num_classes * counts)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


class FocalLoss(nn.Module):
    """Multi-class Focal Loss with optional inverse-frequency class weights."""

    def __init__(self, weight: torch.Tensor | None = None, gamma: float = 2.0) -> None:
        super().__init__()
        self.register_buffer("weight", weight if weight is not None else None)
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce)
        focal = ((1.0 - pt) ** self.gamma) * ce
        return focal.mean()


def build_loss(
    loss_name: str,
    class_weights: torch.Tensor | None = None,
    gamma: float = 2.0,
) -> nn.Module:
    if loss_name == "focal_weighted":
        return FocalLoss(weight=class_weights, gamma=gamma)
    if loss_name == "focal":
        return FocalLoss(weight=None, gamma=gamma)
    if loss_name == "weighted_ce":
        return nn.CrossEntropyLoss(weight=class_weights)
    return nn.CrossEntropyLoss()
