"""Fixed-noise sample generation and grid rendering."""

from __future__ import annotations

from pathlib import Path

import torch
import torchvision.utils as vutils
from torch import nn


def sample_latent(
    count: int,
    z_dim: int,
    device: torch.device | str,
    seed: int | None = None,
) -> torch.Tensor:
    """Create a fixed noise batch, optionally using a dedicated seed."""
    if count < 1:
        raise ValueError("count must be at least 1")
    if seed is not None:
        torch.manual_seed(seed)
    return torch.randn(count, z_dim, 1, 1, device=device)


@torch.no_grad()
def generate_images(generator: nn.Module, noise: torch.Tensor) -> torch.Tensor:
    """Generate images from a latent batch without tracking gradients."""
    return generator(noise)


def save_sample_grid(images: torch.Tensor, path: str | Path, rows: int) -> Path:
    """Write a tensor batch as one grid image and return its path."""
    if rows < 1:
        raise ValueError("rows must be at least 1")
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    vutils.save_image(
        images.detach().cpu(),
        output_path,
        nrow=rows,
        padding=2,
        normalize=True,
    )
    return output_path
