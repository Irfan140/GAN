"""Tune DCGAN hyperparameters with Optuna, then train the final model."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import optuna
from optuna.samplers import TPESampler
from optuna.storages.journal import JournalFileBackend

from src.tracking.mlflow_utils import load_environment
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune and train the MNIST DCGAN.")
    parser.add_argument("--config", default="configs/train.yaml")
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
        study.optimize(
            lambda trial: objective(trial, config),
            n_trials=remaining,
            timeout=tuning_config.get("timeout_seconds"),
            gc_after_trial=True,
            catch=(Exception,),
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
