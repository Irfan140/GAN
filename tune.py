"""Tune DCGAN hyperparameters with Optuna, then train the final model."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import optuna
import torch
from optuna.samplers import TPESampler
from optuna.storages.journal import JournalFileBackend

from src.data.dataset import get_dataset
from src.tracking.mlflow_utils import MLflowTracker, load_environment
from src.tuning.objective import objective
from src.utils.config import load_pipeline_config


def _create_storage(journal_path: Path) -> optuna.storages.JournalStorage:
    """Create shared journal storage for trials and resumes."""
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    return optuna.storages.JournalStorage(JournalFileBackend(str(journal_path)))


def _trial_counts(study: optuna.Study) -> tuple[int, int]:
    """Count completed and unsuccessful trials in a study."""
    trials = study.get_trials(deepcopy=False)
    completed = sum(
        trial.state == optuna.trial.TrialState.COMPLETE for trial in trials
    )
    unsuccessful = sum(
        trial.state in {
            optuna.trial.TrialState.FAIL,
            optuna.trial.TrialState.PRUNED,
        }
        for trial in trials
    )
    return completed, unsuccessful


def _fail_interrupted_trials(study: optuna.Study) -> int:
    """Mark trials left running after the previous process stopped."""
    interrupted = [
        trial.number
        for trial in study.get_trials(deepcopy=False)
        if trial.state == optuna.trial.TrialState.RUNNING
    ]
    for trial_number in interrupted:
        study.tell(trial_number, state=optuna.trial.TrialState.FAIL)
    return len(interrupted)


def _find_resume_study(
    storage: optuna.storages.JournalStorage,
    study_prefix: str,
    study_name: str | None = None,
) -> str:
    """Find a requested study or the newest study matching the prefix."""
    summaries = optuna.study.get_all_study_summaries(storage=storage)
    if study_name:
        if not any(summary.study_name == study_name for summary in summaries):
            raise ValueError(
                f"Optuna study {study_name!r} was not found in the shared journal."
            )
        return study_name

    matches = [
        summary
        for summary in summaries
        if summary.study_name == study_prefix
        or summary.study_name.startswith(f"{study_prefix}-")
    ]
    if not matches:
        raise ValueError(
            f"No Optuna study matching {study_prefix!r} was found in the journal."
        )
    matches.sort(
        key=lambda summary: summary.datetime_start.timestamp()
        if summary.datetime_start is not None
        else 0,
        reverse=True,
    )
    return matches[0].study_name


def _run_final_training(
    config_path: Path,
    best_params_path: Path | None,
) -> None:
    """Run the final training entry point with the best trial parameters."""
    command = [
        sys.executable,
        str(config_path.parent.parent / "train.py"),
        "--config",
        str(config_path),
    ]
    if best_params_path is not None:
        command.extend(["--params-file", str(best_params_path)])
    subprocess.run(command, cwd=config_path.parent.parent, check=True)


def _visible_cuda_devices() -> list[str]:
    """Return identifiers for CUDA devices visible to this process."""
    if not torch.cuda.is_available():
        return []
    device_count = torch.cuda.device_count()
    configured_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    if configured_devices is None or configured_devices.strip().lower() == "all":
        return [str(index) for index in range(device_count)]
    identifiers = [
        identifier.strip()
        for identifier in configured_devices.split(",")
        if identifier.strip()
    ]
    return identifiers[:device_count]


def _worker_assignments(
    device_preference: str,
) -> list[tuple[str | None, str]]:
    """Assign one isolated worker to each requested or visible GPU."""
    if device_preference in {"auto", "cuda"}:
        gpu_ids = _visible_cuda_devices()
        if gpu_ids:
            return [(gpu_id, "cuda:0") for gpu_id in gpu_ids]
        if device_preference == "cuda":
            raise RuntimeError(
                "CUDA was requested for tuning, but no CUDA devices are visible."
            )
        return [(None, device_preference)]

    if device_preference.startswith("cuda:"):
        gpu_ids = _visible_cuda_devices()
        if not gpu_ids:
            raise RuntimeError(
                f"CUDA device {device_preference!r} was requested, but no CUDA "
                "devices are visible."
            )
        try:
            requested_index = int(device_preference.partition(":")[2])
        except ValueError as error:
            raise ValueError(
                f"Invalid CUDA device preference: {device_preference!r}."
            ) from error
        if requested_index < 0 or requested_index >= len(gpu_ids):
            raise ValueError(
                f"CUDA index {requested_index} is outside the {len(gpu_ids)} "
                "visible device(s)."
            )
        return [(gpu_ids[requested_index], "cuda:0")]

    return [(None, device_preference)]


def _run_trial_worker(
    *,
    config_path: str,
    study_name: str,
    n_trials: int,
    worker_seed: int,
    device: str,
) -> None:
    """Run a fixed share of a study inside one isolated worker process."""
    load_environment()
    resolved_config_path = Path(config_path).resolve()
    config = load_pipeline_config(resolved_config_path)
    config["device"] = device
    storage = _create_storage(Path(config["tuning"]["journal_path"]))
    study = optuna.load_study(
        study_name=study_name,
        storage=storage,
        sampler=TPESampler(seed=worker_seed),
    )
    print(
        f"worker pid={os.getpid()} device={device} trials={n_trials}",
        flush=True,
    )
    study.optimize(
        lambda trial: objective(trial, config),
        n_trials=n_trials,
        timeout=config["tuning"].get("timeout_seconds"),
        gc_after_trial=True,
        catch=(Exception,),
    )


def _run_parallel_trials(
    *,
    config_path: Path,
    config: dict[str, Any],
    study_name: str,
    study: optuna.Study,
    n_trials: int,
) -> None:
    """Run Optuna workers in separate processes, one per selected GPU."""
    assignments = _worker_assignments(str(config["device"]))
    max_parallel_trials = config["tuning"].get("max_parallel_trials")
    if max_parallel_trials is not None:
        max_parallel_trials = int(max_parallel_trials)
        if max_parallel_trials < 1:
            raise ValueError("tuning.max_parallel_trials must be at least 1.")
        assignments = assignments[:max_parallel_trials]

    worker_count = min(len(assignments), n_trials)
    assignments = assignments[:worker_count]
    if worker_count > 1 and bool(config["mlflow"]["enabled"]):
        tracker_config = dict(config["mlflow"])
        print("Initializing MLflow before starting parallel workers.", flush=True)
        MLflowTracker(
            enabled=True,
            tracking_uri=tracker_config.get("tracking_uri"),
            experiment_name=f"{tracker_config['experiment_name']}-tuning",
        )
    if worker_count > 1:
        print("Preparing the dataset before starting parallel workers.", flush=True)
        get_dataset(config["data"])
    base_trials, extra_trials = divmod(n_trials, worker_count)
    project_root = config_path.parent.parent
    worker_script = Path(__file__).resolve()
    processes: list[subprocess.Popen[bytes]] = []
    worker_devices: list[str] = []

    try:
        for worker_index, (gpu_id, device) in enumerate(assignments):
            worker_trials = base_trials + int(worker_index < extra_trials)
            worker_device = "cuda:0" if gpu_id is not None else device
            worker_devices.append(gpu_id if gpu_id is not None else worker_device)
            environment = os.environ.copy()
            environment["PYTHONUNBUFFERED"] = "1"
            if gpu_id is not None:
                environment["CUDA_VISIBLE_DEVICES"] = gpu_id

            command = [
                sys.executable,
                str(worker_script),
                "--_worker",
                "--config",
                str(config_path),
                "--_study-name",
                study_name,
                "--_worker-trials",
                str(worker_trials),
                "--_worker-seed",
                str(int(config["seed"]) + worker_index),
                "--_worker-device",
                worker_device,
            ]
            print(
                f"Starting tuning worker {worker_index + 1}/{worker_count} "
                f"on {worker_devices[-1]} for {worker_trials} trial(s).",
                flush=True,
            )
            processes.append(
                subprocess.Popen(command, cwd=project_root, env=environment)
            )

        exit_codes = [process.wait() for process in processes]
    except BaseException:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            process.wait()
        _fail_interrupted_trials(study)
        raise

    if any(exit_code != 0 for exit_code in exit_codes):
        _fail_interrupted_trials(study)
        raise RuntimeError(
            "One or more Optuna workers exited unsuccessfully: "
            f"{exit_codes}."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune and train the MNIST DCGAN.")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_study-name", default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--_worker-trials", type=int, default=None, help=argparse.SUPPRESS
    )
    parser.add_argument("--_worker-seed", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--_worker-device", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--skip-final-training", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume the newest study matching tuning.study_name.",
    )
    parser.add_argument(
        "--resume-study",
        metavar="NAME",
        help="Resume a specific Optuna study by its full name.",
    )
    args = parser.parse_args()

    if args._worker:
        if (
            args._study_name is None
            or args._worker_trials is None
            or args._worker_device is None
        ):
            parser.error("Incomplete arguments for an internal tuning worker.")
        _run_trial_worker(
            config_path=args.config,
            study_name=args._study_name,
            n_trials=args._worker_trials,
            worker_seed=args._worker_seed,
            device=args._worker_device,
        )
        return

    load_environment()
    if args.resume and args.resume_study:
        raise ValueError("Use either --resume or --resume-study, not both.")

    config_path = Path(args.config).resolve()
    config = load_pipeline_config(config_path)
    tuning_config = dict(config["tuning"])
    n_trials = int(tuning_config["n_trials"])
    if n_trials < 1:
        raise ValueError("tuning.n_trials must be at least 1.")

    journal_path = Path(tuning_config["journal_path"])
    storage = _create_storage(journal_path)
    study_prefix = str(tuning_config["study_name"])
    seed = int(config["seed"])
    sampler = TPESampler(seed=seed)
    if args.resume_study:
        study_name = _find_resume_study(
            storage,
            study_prefix=study_prefix,
            study_name=args.resume_study,
        )
    elif args.resume:
        study_name = _find_resume_study(storage, study_prefix=study_prefix)
    else:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        study_name = f"{study_prefix}-{run_id}-{uuid.uuid4().hex[:6]}"
        optuna.create_study(
            study_name=study_name,
            storage=storage,
            sampler=sampler,
            direction="minimize",
        )

    study = optuna.load_study(
        study_name=study_name,
        storage=storage,
        sampler=sampler,
    )
    if args.resume or args.resume_study:
        interrupted = _fail_interrupted_trials(study)
        if interrupted:
            print(
                f"Marked {interrupted} interrupted trial(s) as failed before "
                "resuming.",
                flush=True,
            )
    completed_before, _ = _trial_counts(study)
    remaining = max(0, n_trials - completed_before)
    print(
        f"Optuna study: {study_name} "
        f"({completed_before}/{n_trials} completed; journal: {journal_path}).",
        flush=True,
    )

    if remaining:
        _run_parallel_trials(
            config_path=config_path,
            config=config,
            study_name=study_name,
            study=study,
            n_trials=remaining,
        )

    study = optuna.load_study(study_name=study_name, storage=storage)
    completed_trials = [
        trial
        for trial in study.get_trials(deepcopy=False)
        if trial.state == optuna.trial.TrialState.COMPLETE
    ]
    failed_trials = sum(
        trial.state in {
            optuna.trial.TrialState.FAIL,
            optuna.trial.TrialState.PRUNED,
        }
        for trial in study.get_trials(deepcopy=False)
    )

    best_params_path: Path | None = None
    best_params: dict[str, Any] | None = None
    if completed_trials:
        best_params = dict(study.best_params)
        best_params_path = Path(tuning_config["best_params_path"])
        best_params_path.parent.mkdir(parents=True, exist_ok=True)
        with best_params_path.open("w", encoding="utf-8") as handle:
            json.dump(best_params, handle, indent=2)
    else:
        print(
            "No trial completed successfully; final training will use the base "
            "parameters from configs/train.yaml.",
            flush=True,
        )

    print(
        json.dumps(
            {
                "study_name": study_name,
                "completed_trials": len(completed_trials),
                "failed_or_pruned_trials": failed_trials,
                "target_completed_trials": n_trials,
                "best_value": study.best_value if completed_trials else None,
                "best_params": best_params,
                "best_params_path": str(best_params_path)
                if best_params_path
                else None,
            },
            indent=2,
        ),
        flush=True,
    )

    if not args.skip_final_training:
        _run_final_training(config_path, best_params_path)


if __name__ == "__main__":
    main()
