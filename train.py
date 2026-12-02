"""Train the DCGAN on MNIST with the configured single-GPU settings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

import torch

from src.data.dataloader import create_dataloader
from src.evaluation.metrics import tail_mean
from src.evaluation.plots import plot_losses, save_history
from src.evaluation.samples import sample_latent
from src.models.dcgan import create_networks
from src.tracking.mlflow_utils import MLflowTracker, load_environment
from src.training.checkpoint import CheckpointManager, save_weights
from src.training.loss import build_loss
from src.training.trainer import GANTrainer
from src.utils.config import load_pipeline_config
from src.utils.device import configure_backends, get_device
from src.utils.seed import set_seed


def _flatten_config(
    values: Mapping[str, Any],
    prefix: str = "",
) -> dict[str, Any]:
    """Flatten nested config sections for MLflow parameters."""
    flattened: dict[str, Any] = {}
    for key, value in values.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            flattened.update(_flatten_config(value, name))
        else:
            flattened[name] = value
    return flattened


def run_training(
    config_path: str = "configs/train.yaml",
    overrides: Mapping[str, Any] | None = None,
    resume: str | None = None,
) -> dict[str, Any]:
    """Run one single-process DCGAN training session."""
    load_environment()
    config = load_pipeline_config(config_path)
    config.update(dict(overrides or {}))
    device = get_device(str(config["device"]))
    configure_backends(device)
    set_seed(int(config["seed"]))

    print(f"PyTorch {torch.__version__} | device: {device}")
    print(
        f"epochs {config['epochs']} | batch {config['batch_size']} | "
        f"lr {config['learning_rate']} | seed {config['seed']}"
    )

    data_bundle = create_dataloader(
        data_config=config["data"],
        batch_size=int(config["batch_size"]),
        device=device,
    )
    print(f"MNIST: {data_bundle.dataset_size} training images")
    generator, discriminator = create_networks(
        model_config=config["model"],
        image_channels=data_bundle.image_channels,
        device=device,
    )
    optimizer_generator = torch.optim.Adam(
        generator.parameters(),
        lr=float(config["learning_rate"]),
        betas=(float(config["beta1"]), float(config["beta2"])),
    )
    optimizer_discriminator = torch.optim.Adam(
        discriminator.parameters(),
        lr=float(config["learning_rate"]),
        betas=(float(config["beta1"]), float(config["beta2"])),
    )
    fixed_noise = sample_latent(
        count=int(config["sample_count"]),
        z_dim=int(config["model"]["z_dim"]),
        device=device,
    )
    checkpoint_manager = CheckpointManager(config["checkpoint_dir"])
    tracker_config = dict(config["mlflow"])
    tracker = MLflowTracker(
        enabled=bool(tracker_config["enabled"]),
        tracking_uri=tracker_config.get("tracking_uri"),
        experiment_name=str(tracker_config["experiment_name"]),
        run_name=str(config["experiment_name"]),
    )

    trainer = GANTrainer(
        generator=generator,
        discriminator=discriminator,
        optimizer_generator=optimizer_generator,
        optimizer_discriminator=optimizer_discriminator,
        criterion=build_loss(str(config["loss"])),
        dataloader=data_bundle.loader,
        device=device,
        config=config,
        checkpoint_manager=checkpoint_manager,
        fixed_noise=fixed_noise,
        tracker=tracker,
    )
    resume_value = resume or config.get("resume")
    resume_path = checkpoint_manager.resolve_resume(
        str(resume_value) if resume_value else None
    )

    try:
        tracker.start_run()
        tracker.log_params(_flatten_config(config))
        if resume_path is not None:
            trainer.resume(resume_path)
        history = trainer.fit()

        generator_path, discriminator_path = save_weights(
            generator,
            discriminator,
            config["weights"]["generator"],
            config["weights"]["discriminator"],
        )
        loss_curve_path = plot_losses(history, config["artifacts"]["loss_curve"])
        history_path = save_history(history, config["artifacts"]["history"])
        for path, artifact_path in (
            (generator_path, "weights"),
            (discriminator_path, "weights"),
            (loss_curve_path, "artifacts"),
            (history_path, "artifacts"),
        ):
            tracker.log_artifact(path, artifact_path=artifact_path)

        result = {
            "epochs": int(config["epochs"]),
            "steps": trainer.step,
            "final_loss_G": tail_mean(
                history.g_loss, int(config["tail_iterations"])
            ),
            "final_loss_D": tail_mean(
                history.d_loss, int(config["tail_iterations"])
            ),
            "generator": str(generator_path),
            "discriminator": str(discriminator_path),
            "loss_curve": str(loss_curve_path),
            "history": str(history_path),
        }
        print(json.dumps(result, indent=2))
        return result
    finally:
        tracker.end_run()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the MNIST DCGAN.")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--resume", nargs="?", const="latest", default=None)
    parser.add_argument("--params-file", default=None)
    args = parser.parse_args()

    overrides: dict[str, Any] = {}
    if args.params_file:
        with Path(args.params_file).open("r", encoding="utf-8") as handle:
            overrides.update(json.load(handle))
    try:
        run_training(args.config, overrides=overrides, resume=args.resume)
    except KeyboardInterrupt:
        print("\ninterrupted - resume with train.py --resume")
        raise SystemExit(130)


if __name__ == "__main__":
    main()
