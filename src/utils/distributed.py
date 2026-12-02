"""Single-process helpers.

The GAN update order is sequential, so this project intentionally does not use
DistributedDataParallel. These helpers keep a common interface for code that
needs to reason about the current process.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Mapping

if TYPE_CHECKING:
    import torch
    from torch import nn


@dataclass(frozen=True)
class DistributedState:
    """Runtime information for the single training process."""

    enabled: bool = False
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1


def is_distributed() -> bool:
    """Return whether DDP is active; always false for this project."""
    return False


def get_rank() -> int:
    """Return the current process rank."""
    return 0


def get_world_size() -> int:
    """Return the number of participating processes."""
    return 1


def is_main_process() -> bool:
    """Return whether this is the main process."""
    return True


def setup_distributed() -> DistributedState:
    """Return the single-process state."""
    return DistributedState()


def cleanup_distributed() -> None:
    """No-op for the single-process pipeline."""


def barrier() -> None:
    """No-op for the single-process pipeline."""


def unwrap_model(model: nn.Module) -> nn.Module:
    """Return the underlying module when weights came from a wrapped model."""
    return getattr(model, "module", model)


def reduce_metrics(
    metrics: Mapping[str, float],
    device: torch.device | str,
) -> dict[str, float]:
    """Return scalar metrics unchanged for one process."""
    del device
    return {name: float(value) for name, value in metrics.items()}
