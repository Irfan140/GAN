# Repository Guidelines

## Project Structure & Module Organization

This repository is a modular PyTorch DCGAN project for MNIST digit generation. The generator maps a 100-dimensional latent vector to a 1x64x64 grayscale image; the discriminator scores real and generated digits. Keep the architecture and adversarial update order aligned with `GAN_implementation.ipynb`, which is retained as a reference only.

Root entry points are `train.py`, `tune.py`, `evaluate.py`, and `inference.py`. Keep implementation in `src/`: `data/` loads MNIST and builds the DataLoader, `models/` defines the Generator and Discriminator, `training/` owns the adversarial loop, loss, and checkpoints, `evaluation/` calculates score metrics and renders sample grids, `tracking/` integrates MLflow, `tuning/` defines Optuna trials, and `utils/` contains configuration, device, seed, and single-process helpers. Edit hyperparameters and paths in `configs/`; Kaggle upload assets live in `kaggle/`. Runtime datasets, checkpoints, MLflow data, and tuning studies belong in `data/`, `outputs/`, and `experiments/`, not in source control.

### Dataset and model conventions

- Training uses MNIST, resized to 64x64 and normalised to `[-1, 1]`.
- The dataset and image settings live in `configs/data.yaml`; architecture dimensions live in `configs/model.yaml`.
- The Generator and Discriminator state-dict keys must remain compatible with `weights/generator.pth` and `weights/discriminator.pth`.
- The GAN trains in one process on one GPU. Do not add `DistributedDataParallel`; the adversarial updates are sequential.
- Fixed-noise sample grids are written under `outputs/samples/`, and the committed `dcgan_training.gif` records the original training progression.

## Build, Test, and Development Commands

- `uv sync` installs the project dependencies from `pyproject.toml` and `uv.lock`.
- `python train.py --config configs/train.yaml` trains with the configured settings.
- `python tune.py --config configs/train.yaml` runs Optuna tuning and then final training.
- `python evaluate.py --config configs/train.yaml` scores generated samples with the discriminator.
- `python inference.py --config configs/train.yaml` writes `output/generated.png` from the committed weights.
- `python -m compileall train.py tune.py evaluate.py inference.py src` checks Python syntax without starting training.

Run commands from the repository root. Adjust dataset paths and run settings in `configs/data.yaml`, `configs/model.yaml`, and `configs/train.yaml` rather than hard-coding them in modules.

## Coding Style & Naming Conventions

Use four spaces for Python indentation, `snake_case` for modules, functions, and variables, and `PascalCase` for classes. Keep each module focused on its existing responsibility and preserve the configurable paths and settings. No formatter or linter is currently configured; keep changes consistent with nearby code and use type annotations where they clarify interfaces.

## Testing Guidelines

No automated test suite is currently tracked. For code changes, run the compile command above and perform a focused manual check of the affected entry point or component. Do not use a full training run as a routine syntax check; it downloads data and consumes compute. A short smoke run with `max_batches` is acceptable when the training loop itself changes.

## Commit & Pull Request Guidelines

Recent history follows Conventional Commit prefixes, for example `feat: ...` and `fix: ...`. Use a short imperative summary, such as `fix: preserve checkpoint resume state`. Pull requests should explain the behavior changed, list validation performed, and call out config or checkpoint changes. Include relevant logs for training or tuning behavior changes.

## Security & Configuration Tips

Keep Kaggle and MLflow credentials in an untracked `.env` file or Kaggle Secrets. Use `.env.example` only for placeholder values, and never commit tokens, downloaded datasets, checkpoints, or MLflow run data. The committed `weights/` files are the distributed inference artifacts; do not add unrelated training checkpoints to source control.
