"""Evaluate a trained generator with the discriminator."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn

from .metrics import score_images, summarize_scores
from .samples import generate_images, sample_latent, save_sample_grid


@torch.inference_mode()
def evaluate_generator(
    generator: nn.Module,
    discriminator: nn.Module,
    dataloader: Iterable[Any],
    device: torch.device | str,
    model_config: Mapping[str, Any],
    evaluation_config: Mapping[str, Any],
) -> dict[str, Any]:
    """Generate samples, score them, and save the evaluation grid."""
    selected_device = torch.device(device)
    generator.eval()
    discriminator.eval()

    noise = sample_latent(
        count=int(evaluation_config["num_samples"]),
        z_dim=int(model_config["z_dim"]),
        device=selected_device,
        seed=int(evaluation_config["seed"]),
    )
    fake_images = generate_images(generator, noise)
    fake_scores = score_images(discriminator, fake_images)

    real_images, _ = next(iter(dataloader))
    real_images = real_images.to(selected_device)[: int(evaluation_config["num_samples"])]
    real_scores = score_images(discriminator, real_images)

    grid_path = Path(evaluation_config["output_path"])
    save_sample_grid(
        fake_images,
        grid_path,
        rows=int(evaluation_config["grid_rows"]),
    )

    metrics: dict[str, Any] = {}
    metrics.update(
        {
            f"fake_{name}": value
            for name, value in summarize_scores(fake_scores).items()
        }
    )
    metrics.update(
        {
            f"real_{name}": value
            for name, value in summarize_scores(real_scores).items()
        }
    )
    metrics["grid_path"] = str(grid_path)
    return metrics
