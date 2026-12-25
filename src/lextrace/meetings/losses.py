"""Class-balanced and focal loss functions targeting hard minority meeting roles.

Motivation from baseline measurements:
- Baseline DistilBERT achieved 0.8393 macro-F1 overall, with LEGAL_REFERENCE=1.00
  and SCHEDULED_EVENT=1.00, while DOCUMENT_STATUS lagged at 0.38 (confused with FACT).
- Inverse-sqrt class weighting + FocalLoss focus gradients on hard, confusable spans.
"""
from __future__ import annotations

from collections import Counter
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_class_weights(
    label_ids: Sequence[int],
    num_classes: int,
    *,
    power: float = 0.5,
    max_weight: float = 4.0,
) -> torch.Tensor:
    """Compute smoothed inverse-frequency weights (normalized so mean weight == 1.0)."""
    counts = Counter(label_ids)
    total = max(len(label_ids), 1)
    weights = []
    for c in range(num_classes):
        cnt = max(counts.get(c, 0), 1)
        w = (total / (num_classes * cnt)) ** power
        weights.append(min(float(w), max_weight))
    tensor = torch.tensor(weights, dtype=torch.float32)
    mean_val = float(tensor.mean().item())
    if mean_val > 0:
        tensor = tensor / mean_val
    return tensor


class FocalLoss(nn.Module):
    """Multi-class Focal Loss with optional per-class weighting and label smoothing."""

    def __init__(
        self,
        *,
        gamma: float = 2.0,
        weight: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight)
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits,
            targets,
            weight=self.weight,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        pt = torch.exp(-ce.clamp(max=20.0))
        focal = ((1.0 - pt) ** self.gamma) * ce
        return focal.mean()
