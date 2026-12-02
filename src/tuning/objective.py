"""Optuna objective for one single-GPU DCGAN tuning trial."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch

from src.data.dataloader import create_dataloader
from src.evaluation.metrics import tail_mean
from src.evaluation.samples import sample_latent
from src.models.dcgan import create_networks
from src.tracking.mlflow_utils import MLflowTracker
from src.training.loss import build_loss
from src.training.trainer import GANTrainer
from src.utils.device import configure_backends, get_device
from src.utils.seed import set_seed


def objective(trial: Any, config: Mapping[str, Any]) -> float:
    """Train one trial and return its tail-mean generator loss."""
    tuning_config = dict(config["tuning"])
    trial_config = dict(config)
    trial_config["learning_rate"] = trial.suggest_float(
        "learning_rate",
        float(tuning_config["learning_rate_min"]),
        float(tuning_config["learning_rate_max"]),
        log=True,
    )
    trial_config["beta1"] = trial.suggest_categorical(
        "beta1", list(tuning_config["beta1_values"])
    )
    trial_config["batch_size"] = trial.suggest_categorical(
        "batch_size", list(tuning_config["batch_sizes"])
    )
    trial_config["epochs"] = int(tuning_config["epochs"])
    trial_config["sample_every"] = 0
    trial_config["checkpoint_every"] = 0
    trial_config["sample_dir"] = str(
        Path(config["output_dir"]) / "tuning" / f"trial_{trial.number}" / "samples"
    )
    trial_config["resume"] = None

    set_seed(int(config["seed"]))
    device = get_device(str(config["device"]))
    configure_backends(device)
    data_bundle = create_dataloader(
        data_config=config["data"],
        batch_size=int(trial_config["batch_size"]),
        device=device,
    )
    generator, discriminator = create_networks(
        model_config=config["model"],
        image_channels=data_bundle.image_channels,
        device=device,
    )
    optimizer_generator = torch.optim.Adam(
        generator.parameters(),
        lr=float(trial_config["learning_rate"]),
        betas=(float(trial_config["beta1"]), float(trial_config["beta2"])),
    )
    optimizer_discriminator = torch.optim.Adam(
        discriminator.parameters(),
        lr=float(trial_config["learning_rate"]),
        betas=(float(trial_config["beta1"]), float(trial_config["beta2"])),
    )
    fixed_noise = sample_latent(
        count=int(config["sample_count"]),
        z_dim=int(config["model"]["z_dim"]),
        device=device,
    )
    tracker_config = dict(config["mlflow"])
    tracker = MLflowTracker(
        enabled=bool(tracker_config["enabled"]),
        tracking_uri=tracker_config.get("tracking_uri"),
        experiment_name=f"{tracker_config['experiment_name']}-tuning",
        run_name=f"trial-{trial.number}",
    )
    with tracker:
        tracker.log_params(
            {
                "trial": trial.number,
                "learning_rate": trial_config["learning_rate"],
                "beta1": trial_config["beta1"],
                "beta2": trial_config["beta2"],
                "batch_size": trial_config["batch_size"],
                "epochs": trial_config["epochs"],
                "seed": config["seed"],
                "device": str(device),
            }
        )
        trainer = GANTrainer(
            generator=generator,
            discriminator=discriminator,
            optimizer_generator=optimizer_generator,
            optimizer_discriminator=optimizer_discriminator,
            criterion=build_loss(str(config["loss"])),
            dataloader=data_bundle.loader,
            device=device,
            config=trial_config,
            checkpoint_manager=None,
            fixed_noise=fixed_noise,
            tracker=tracker,
        )
        history = trainer.fit()
    return tail_mean(history.g_loss, int(config["tail_iterations"]))
