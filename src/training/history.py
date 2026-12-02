"""Mutable training history shared by checkpoints, plots, and tuning."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class History:
    """Per-iteration losses and discriminator scores."""

    g_loss: list[float] = field(default_factory=list)
    d_loss: list[float] = field(default_factory=list)
    d_x: list[float] = field(default_factory=list)
    d_g_z1: list[float] = field(default_factory=list)
    d_g_z2: list[float] = field(default_factory=list)
