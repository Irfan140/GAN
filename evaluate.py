"""Evaluate a trained generator and score its samples with the discriminator."""

from __future__ import annotations

import argparse
import json

from src.data.dataloader import create_dataloader
from src.evaluation.evaluate import evaluate_generator
from src.models.dcgan import build_discriminator, build_generator
from src.tracking.mlflow_utils import load_environment
from src.training.checkpoint import load_networks, load_weights
from src.utils.config import load_pipeline_config
from src.utils.device import get_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the MNIST DCGAN.")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Resumable training checkpoint; defaults to the configured weights.",
    )
    args = parser.parse_args()

    load_environment()
    config = load_pipeline_config(args.config)
    device = get_device(str(config["device"]))
    evaluation_config = dict(config["evaluation"])
    data_bundle = create_dataloader(
        data_config=config["data"],
        batch_size=int(evaluation_config["real_batch_size"]),
        device=device,
    )
    generator = build_generator(
        config["model"], data_bundle.image_channels
    ).to(device)
    discriminator = build_discriminator(
        config["model"], data_bundle.image_channels
    ).to(device)

    if args.checkpoint:
        load_networks(args.checkpoint, generator, discriminator, device=device)
    else:
        load_weights(
            generator,
            config["weights"]["generator"],
            device=device,
        )
        load_weights(
            discriminator,
            config["weights"]["discriminator"],
            device=device,
        )

    metrics = evaluate_generator(
        generator=generator,
        discriminator=discriminator,
        dataloader=data_bundle.loader,
        device=device,
        model_config=config["model"],
        evaluation_config=evaluation_config,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
