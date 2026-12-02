"""Generate a 4x4 grid of digits from the trained generator."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import torch
import torchvision.utils as vutils

from src.evaluation.samples import generate_images, sample_latent
from src.models.dcgan import build_discriminator, build_generator
from src.training.checkpoint import load_weights
from src.utils.config import load_pipeline_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate digits with the DCGAN.")
    parser.add_argument("--config", default="configs/train.yaml")
    args = parser.parse_args()

    config = load_pipeline_config(args.config)
    inference_config = dict(config["inference"])
    device = torch.device("cpu")

    generator = build_generator(
        config["model"], int(config["data"]["image_channels"])
    ).to(device)
    generator_path = Path(config["weights"]["generator"])
    if not generator_path.is_file():
        raise SystemExit(
            f"Generator weights not found at {generator_path}. Train first with "
            "`python train.py --config configs/train.yaml`, or place compatible "
            "weights there."
        )
    generator = load_weights(
        generator,
        generator_path,
        device=device,
    )
    generator.eval()
    print("Generator loaded")

    try:
        discriminator = build_discriminator(
            config["model"], int(config["data"]["image_channels"])
        ).to(device)
        discriminator = load_weights(
            discriminator,
            config["weights"]["discriminator"],
            device=device,
        )
        discriminator.eval()
        print("Discriminator loaded")
    except Exception as error:
        print("Discriminator not loaded, skipping score check:", error)
        discriminator = None

    noise = sample_latent(
        count=int(inference_config["num_samples"]),
        z_dim=int(config["model"]["z_dim"]),
        device=device,
        seed=int(inference_config["seed"]),
    )
    fake_images = generate_images(generator, noise)
    if discriminator is not None:
        with torch.no_grad():
            scores = discriminator(fake_images)
        print("Discriminator score for fake images (0 = fake, 1 = real):")
        print("Mean score:", float(scores.mean()))

    output_path = Path(inference_config["output_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    vutils.save_image(
        fake_images,
        output_path,
        nrow=int(inference_config["grid_rows"]),
        normalize=True,
    )
    print("Saved to", output_path)

    grid = vutils.make_grid(
        fake_images.detach().cpu(),
        nrow=int(inference_config["grid_rows"]),
        normalize=True,
    )
    figure, axes = plt.subplots(figsize=(8, 8))
    axes.axis("off")
    axes.set_title("Generated digits")
    if grid.shape[0] == 1:
        axes.imshow(grid[0].numpy(), cmap="gray")
    else:
        axes.imshow(grid.permute(1, 2, 0).numpy())
    if matplotlib.get_backend().lower() not in {"agg", "pdf", "svg", "ps"}:
        plt.show()
    plt.close(figure)


if __name__ == "__main__":
    main()
