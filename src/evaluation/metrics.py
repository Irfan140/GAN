"""GAN evaluation metrics implemented with PyTorch and NumPy."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


@torch.no_grad()
def score_images(discriminator: nn.Module, images: torch.Tensor) -> np.ndarray:
    """Return discriminator probabilities for a batch of images."""
    logits = discriminator(images)
    return torch.sigmoid(logits.float()).detach().cpu().numpy()


def summarize_scores(scores: np.ndarray) -> dict[str, float]:
    """Summarise discriminator scores for generated or real images."""
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    if values.size == 0:
        return {"count": 0.0, "mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "count": float(values.size),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def tail_mean(values: list[float], count: int) -> float:
    """Average the last ``count`` values, which is the tuning objective."""
    tail = values[-count:] if count > 0 else []
    if not tail:
        return 0.0
    return float(sum(tail) / len(tail))
