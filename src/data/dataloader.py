"""DataLoader construction for the single-process GAN training loop."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch.utils.data import DataLoader

from .dataset import DatasetInfo, get_dataset


@dataclass(frozen=True)
class DataBundle:
    """A loader plus the image metadata needed by the model and transforms."""

    loader: DataLoader
    image_size: int
    image_channels: int
    dataset_size: int


def create_dataloader(
    data_config: Mapping[str, Any],
    batch_size: int,
    device: torch.device | str,
) -> DataBundle:
    """Build the MNIST DataLoader with configured worker and memory options."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    info: DatasetInfo = get_dataset(data_config)
    num_workers = int(data_config["num_workers"])
    if num_workers < 0:
        raise ValueError("num_workers cannot be negative")

    parallel = num_workers > 0
    loader = DataLoader(
        info.dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=bool(data_config["pin_memory"]) and torch.device(device).type == "cuda",
        persistent_workers=parallel,
        prefetch_factor=2 if parallel else None,
    )
    return DataBundle(
        loader=loader,
        image_size=info.image_size,
        image_channels=info.image_channels,
        dataset_size=len(info.dataset),
    )


get_dataloader = create_dataloader
