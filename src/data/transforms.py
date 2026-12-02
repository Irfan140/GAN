"""Transforms for configurable grayscale or RGB image datasets."""

from __future__ import annotations

from collections.abc import Sequence

from torchvision import transforms


def get_image_transform(
    image_size: int | Sequence[int],
    image_channels: int,
    normalize_mean: Sequence[float],
    normalize_std: Sequence[float],
) -> transforms.Compose:
    """Resize images, set their channel count, and normalise them to [-1, 1]."""
    if isinstance(image_size, int):
        size = (image_size, image_size)
    else:
        size = tuple(int(value) for value in image_size)
        if len(size) != 2:
            raise ValueError("image_size must be an int or a two-item sequence")

    if image_channels not in {1, 3}:
        raise ValueError("image_channels must be 1 or 3")
    mean = tuple(float(value) for value in normalize_mean)
    std = tuple(float(value) for value in normalize_std)
    if len(mean) != image_channels or len(std) != image_channels:
        raise ValueError("normalize_mean and normalize_std must match image_channels")

    steps: list[transforms.Transform] = [transforms.Resize(size)]
    if image_channels == 1:
        steps.append(transforms.Grayscale(num_output_channels=1))
    steps.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    return transforms.Compose(steps)
