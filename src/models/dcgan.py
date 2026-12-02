"""Generator and Discriminator for the MNIST DCGAN.

The layer layout and state-dict keys match the trained weight files written
under ``outputs/weights/``. A ``.pth`` file stores weights only, so changing
these modules requires retraining or a compatible checkpoint conversion.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn


class Generator(nn.Module):
    """Map a latent vector to a single-channel 64x64 image."""

    def __init__(self, z_dim: int, features: int, image_channels: int) -> None:
        super().__init__()
        self.main = nn.Sequential(
            # input layer
            nn.ConvTranspose2d(z_dim, features * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(features * 8),
            nn.ReLU(True),
            # 1st hidden layer
            nn.ConvTranspose2d(features * 8, features * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(features * 4),
            nn.ReLU(True),
            # 2nd hidden layer
            nn.ConvTranspose2d(features * 4, features * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(features * 2),
            nn.ReLU(True),
            # 3rd hidden layer
            nn.ConvTranspose2d(features * 2, features, 4, 2, 1, bias=False),
            nn.BatchNorm2d(features),
            nn.ReLU(True),
            # output layer
            nn.ConvTranspose2d(features, image_channels, 4, 2, 1, bias=False),
            nn.Tanh(),
        )

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        """Return generated images for a batch of latent vectors."""
        return self.main(latent)


class Discriminator(nn.Module):
    """Classify an image as real or fake."""

    def __init__(
        self,
        features: int,
        image_channels: int,
        leaky_relu_slope: float,
    ) -> None:
        super().__init__()
        self.main = nn.Sequential(
            # 1st layer
            nn.Conv2d(image_channels, features, 4, 2, 1, bias=False),
            nn.LeakyReLU(leaky_relu_slope, inplace=True),
            # 2nd layer
            nn.Conv2d(features, features * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(features * 2),
            nn.LeakyReLU(leaky_relu_slope, inplace=True),
            # 3rd layer
            nn.Conv2d(features * 2, features * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(features * 4),
            nn.LeakyReLU(leaky_relu_slope, inplace=True),
            # 4th layer
            nn.Conv2d(features * 4, features * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(features * 8),
            nn.LeakyReLU(leaky_relu_slope, inplace=True),
            # output layer
            nn.Conv2d(features * 8, 1, 4, 1, 0, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return one real-image probability per input image."""
        return self.main(images).view(-1, 1).squeeze(1)


def build_generator(
    model_config: Mapping[str, Any],
    image_channels: int,
) -> Generator:
    """Build the Generator using the configured architecture dimensions."""
    return Generator(
        z_dim=int(model_config["z_dim"]),
        features=int(model_config["generator_features"]),
        image_channels=image_channels,
    )


def build_discriminator(
    model_config: Mapping[str, Any],
    image_channels: int,
) -> Discriminator:
    """Build the Discriminator using the configured architecture dimensions."""
    return Discriminator(
        features=int(model_config["discriminator_features"]),
        image_channels=image_channels,
        leaky_relu_slope=float(model_config["leaky_relu_slope"]),
    )


def weights_init(
    conv_std: float,
    batchnorm_mean: float,
    batchnorm_std: float,
) -> Any:
    """Return the DCGAN initialiser for convolutions and batch norms."""
    def initialize(module: nn.Module) -> None:
        name = module.__class__.__name__
        if "Conv" in name:
            nn.init.normal_(module.weight.data, 0.0, conv_std)
        elif "BatchNorm" in name:
            nn.init.normal_(module.weight.data, batchnorm_mean, batchnorm_std)
            nn.init.constant_(module.bias.data, 0.0)

    return initialize


def create_networks(
    model_config: Mapping[str, Any],
    image_channels: int,
    device: torch.device | str,
) -> tuple[Generator, Discriminator]:
    """Create, initialise, and move both networks to the training device."""
    initializer = weights_init(
        conv_std=float(model_config["init_conv_std"]),
        batchnorm_mean=float(model_config["init_batchnorm_mean"]),
        batchnorm_std=float(model_config["init_batchnorm_std"]),
    )
    generator = build_generator(model_config, image_channels).to(device)
    generator.apply(initializer)
    discriminator = build_discriminator(model_config, image_channels).to(device)
    discriminator.apply(initializer)
    return generator, discriminator
