"""Dataset discovery for the configured image dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from torch.utils.data import Dataset
from torchvision import datasets

from .transforms import get_image_transform


@dataclass(frozen=True)
class DatasetInfo:
    """A dataset and the metadata needed to build the GAN."""

    dataset: Dataset
    image_size: int
    image_channels: int


def get_dataset(data_config: Mapping[str, Any]) -> DatasetInfo:
    """Load the configured training dataset with the GAN preprocessing."""
    dataset_name = str(data_config.get("dataset", "")).lower()
    if dataset_name != "mnist":
        raise ValueError(f"Unsupported dataset: {dataset_name!r}")

    image_size = int(data_config["image_size"])
    image_channels = int(data_config["image_channels"])
    transform = get_image_transform(
        image_size=image_size,
        image_channels=image_channels,
        normalize_mean=data_config["normalize_mean"],
        normalize_std=data_config["normalize_std"],
    )
    data_dir = Path(data_config["data_dir"]).expanduser()
    dataset = datasets.MNIST(
        root=str(data_dir),
        train=True,
        download=bool(data_config["download"]),
        transform=transform,
    )
    return DatasetInfo(
        dataset=dataset,
        image_size=image_size,
        image_channels=image_channels,
    )
