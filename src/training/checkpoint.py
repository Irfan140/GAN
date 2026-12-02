"""Checkpoint persistence and weight loading for both GAN networks."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn

from .history import History


class CheckpointManager:
    """Save and restore resumable GAN training state."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)

    @property
    def latest_path(self) -> Path:
        return self.directory / "latest.pt"

    def save(
        self,
        path: str | Path,
        *,
        generator: nn.Module,
        discriminator: nn.Module,
        optimizer_generator: torch.optim.Optimizer,
        optimizer_discriminator: torch.optim.Optimizer,
        scaler: torch.amp.GradScaler,
        epoch: int,
        batch: int,
        step: int,
        history: History,
        config: Mapping[str, Any] | None = None,
    ) -> Path:
        """Write the full state needed to resume at the next batch."""
        checkpoint_path = Path(path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        state: dict[str, Any] = {
            "epoch": epoch,
            "batch": batch,
            "step": step,
            "netG": generator.state_dict(),
            "netD": discriminator.state_dict(),
            "optimizerG": optimizer_generator.state_dict(),
            "optimizerD": optimizer_discriminator.state_dict(),
            "scaler": scaler.state_dict() if scaler.is_enabled() else None,
            "history": asdict(history),
            "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None,
        }
        if config is not None:
            state["config"] = dict(config)
        torch.save(state, checkpoint_path)
        return checkpoint_path

    def load(
        self,
        path: str | Path,
        *,
        generator: nn.Module,
        discriminator: nn.Module,
        optimizer_generator: torch.optim.Optimizer | None = None,
        optimizer_discriminator: torch.optim.Optimizer | None = None,
        scaler: torch.amp.GradScaler | None = None,
        device: torch.device | str = "cpu",
    ) -> tuple[int, int, int, History]:
        """Restore a checkpoint and return its next epoch, batch, and step."""
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        generator.load_state_dict(_clean_state_dict(checkpoint["netG"]))
        discriminator.load_state_dict(_clean_state_dict(checkpoint["netD"]))
        if optimizer_generator is not None and "optimizerG" in checkpoint:
            optimizer_generator.load_state_dict(checkpoint["optimizerG"])
        if optimizer_discriminator is not None and "optimizerD" in checkpoint:
            optimizer_discriminator.load_state_dict(checkpoint["optimizerD"])
        if (
            scaler is not None
            and checkpoint.get("scaler") is not None
            and scaler.is_enabled()
        ):
            scaler.load_state_dict(checkpoint["scaler"])
        if "rng" in checkpoint:
            torch.set_rng_state(checkpoint["rng"])
        if checkpoint.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        history = History(**checkpoint.get("history", {}))
        return (
            int(checkpoint["epoch"]),
            int(checkpoint["batch"]),
            int(checkpoint["step"]),
            history,
        )

    def resolve_resume(self, resume: str | None) -> Path | None:
        """Turn a resume value into a concrete path."""
        if not resume:
            return None
        path = self.latest_path if resume == "latest" else Path(resume)
        if not path.exists():
            if resume == "latest":
                print(f"no checkpoint at {path}, starting fresh")
                return None
            raise SystemExit(f"checkpoint not found: {path}")
        return path


def save_weights(
    generator: nn.Module,
    discriminator: nn.Module,
    generator_path: str | Path,
    discriminator_path: str | Path,
) -> tuple[Path, Path]:
    """Write plain state dicts, the layout inference and evaluation load."""
    generator_file = Path(generator_path)
    discriminator_file = Path(discriminator_path)
    generator_file.parent.mkdir(parents=True, exist_ok=True)
    discriminator_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(generator.state_dict(), generator_file)
    torch.save(discriminator.state_dict(), discriminator_file)
    return generator_file, discriminator_file


def load_weights(
    model: nn.Module,
    path: str | Path,
    device: torch.device | str = "cpu",
) -> nn.Module:
    """Load a plain state dict or a training checkpoint into a network."""
    state = torch.load(path, map_location=device, weights_only=False)
    if isinstance(state, dict):
        for key in ("generator", "discriminator"):
            if key in state:
                state = state[key]
                break
    model.load_state_dict(_clean_state_dict(state))
    return model


def load_networks(
    path: str | Path,
    generator: nn.Module,
    discriminator: nn.Module,
    device: torch.device | str = "cpu",
) -> None:
    """Load both networks from a training checkpoint."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    generator.load_state_dict(_clean_state_dict(checkpoint["netG"]))
    discriminator.load_state_dict(_clean_state_dict(checkpoint["netD"]))


def _clean_state_dict(state: Mapping[str, Any]) -> dict[str, Any]:
    """Strip DataParallel's ``module.`` prefix from checkpoint keys."""
    return {key.replace("module.", ""): value for key, value in state.items()}
