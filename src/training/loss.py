"""Binary cross-entropy-with-logits loss for the adversarial game."""

from __future__ import annotations

from torch import nn


def build_loss(name: str) -> nn.Module:
    """Build the requested GAN loss."""
    normalized = name.lower().replace("-", "_")
    if normalized in {"bce", "bce_loss", "binary_cross_entropy"}:
        return nn.BCEWithLogitsLoss()
    raise ValueError(f"Unsupported loss: {name}")
