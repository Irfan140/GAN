"""Loss curves and training history artifacts."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from src.training.history import History  # noqa: E402


def plot_losses(history: History, path: str | Path) -> Path:
    """Write the generator and discriminator loss curve."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(figsize=(10, 4), dpi=120)
    axes.plot(history.d_loss, label="D loss", alpha=0.8)
    axes.plot(history.g_loss, label="G loss", alpha=0.8)
    axes.set_xlabel("iteration")
    axes.set_ylabel("loss")
    axes.set_title("DCGAN training losses")
    axes.legend()
    figure.tight_layout()
    figure.savefig(output_path)
    plt.close(figure)
    return output_path


def save_history(history: History, path: str | Path) -> Path:
    """Write per-iteration losses as JSON."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(asdict(history), indent=2), encoding="utf-8")
    return output_path
