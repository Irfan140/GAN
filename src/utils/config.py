"""Configuration loading helpers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file and return its contents as a dictionary."""
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return data or {}


def _config_path(value: str, train_config_path: Path) -> Path:
    """Resolve a config reference from the project or train-config directory."""
    candidate = Path(value)
    if candidate.is_absolute():
        return candidate
    project_candidate = train_config_path.parent.parent / candidate
    for path in (candidate, project_candidate, train_config_path.parent / candidate):
        if path.exists():
            return path
    return train_config_path.parent / candidate


def _resolve_project_path(value: str, project_root: Path) -> str:
    """Resolve a configured path against the repository root."""
    path = Path(value).expanduser()
    if path.is_absolute():
        return str(path)
    return str(project_root / path)


def _resolve_artifact_paths(config: dict[str, Any], project_root: Path) -> None:
    """Resolve every configurable input and output path in place."""
    data = config["data"]
    data["data_dir"] = _resolve_project_path(str(data["data_dir"]), project_root)
    for key in ("output_dir", "sample_dir", "checkpoint_dir"):
        config[key] = _resolve_project_path(str(config[key]), project_root)
    for section, keys in (
        ("weights", ("generator", "discriminator")),
        ("artifacts", ("loss_curve", "history")),
        ("inference", ("output_path",)),
        ("evaluation", ("output_path",)),
        ("tuning", ("journal_path", "best_params_path")),
    ):
        values = config[section]
        for key in keys:
            values[key] = _resolve_project_path(str(values[key]), project_root)


def _apply_kaggle_paths(config: dict[str, Any]) -> None:
    """Write runtime artifacts under /kaggle/working when running on Kaggle."""
    kaggle_output_dir = Path(config["data"]["kaggle_output_dir"])
    if config["data"].get("kaggle_data_dir"):
        config["data"]["data_dir"] = str(config["data"]["kaggle_data_dir"])

    for key in ("output_dir", "sample_dir", "checkpoint_dir"):
        config[key] = str(kaggle_output_dir / Path(config[key]))
    for section, keys in (
        ("weights", ("generator", "discriminator")),
        ("artifacts", ("loss_curve", "history")),
        ("inference", ("output_path",)),
        ("evaluation", ("output_path",)),
    ):
        values = config[section]
        for key in keys:
            values[key] = str(kaggle_output_dir / Path(values[key]))


def _running_on_kaggle() -> bool:
    return bool(os.getenv("KAGGLE_KERNEL_RUN_TYPE") or os.getenv("KAGGLE_URL_BASE"))


def load_pipeline_config(path: str | Path) -> dict[str, Any]:
    """Load training, model, and data configuration into one dictionary."""
    train_path = Path(path).resolve()
    config = load_yaml(train_path)
    data_path = _config_path(config.get("data_config", "data.yaml"), train_path)
    model_path = _config_path(config.get("model_config", "model.yaml"), train_path)
    config["data"] = load_yaml(data_path)
    config["model"] = load_yaml(model_path)
    project_root = train_path.parent.parent
    if _running_on_kaggle():
        _apply_kaggle_paths(config)
    _resolve_artifact_paths(config, project_root)

    tracking_uri = config.get("mlflow", {}).get("tracking_uri")
    if (
        tracking_uri
        and "://" not in str(tracking_uri)
        and not str(tracking_uri).startswith("file:")
    ):
        config["mlflow"]["tracking_uri"] = _resolve_project_path(
            str(tracking_uri), project_root
        )
    return config
