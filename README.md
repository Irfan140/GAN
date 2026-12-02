# MNIST DCGAN

A modular PyTorch DCGAN that generates 64x64 grayscale handwritten digits from a 100-dimensional latent vector. It trains on MNIST, tunes hyperparameters with Optuna, saves checkpoints, and logs runs to the project's DagsHub MLflow server.

![DCGAN training progression](dcgan_training.gif)

*Generator samples from a fixed noise vector as training progresses.*

The current configuration uses [MNIST](https://pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html), downloaded automatically by `torchvision`. The reusable implementation lives in `src/`.

## Dataset and model

Training uses the MNIST training split with two preprocessing steps:

- Resize each image to 64x64.
- Convert to a tensor and normalise from `[0, 1]` to `[-1, 1]`.

The Generator maps a 100-dimensional latent vector to a 1x64x64 image with `ConvTranspose2d`, `BatchNorm2d`, `ReLU`, and a final `Tanh`. The Discriminator returns logits; `BCEWithLogitsLoss` combines sigmoid and binary cross-entropy for numerically stable AMP training. Trained state dicts are written to `outputs/weights/` and are not committed to the repository.

The adversarial loop updates D on a real batch, updates D on a generated batch, then updates G through the updated discriminator. Both networks use binary cross-entropy.

| Parameter | Value |
| --- | --- |
| Dataset | MNIST |
| Image size | 64x64, grayscale |
| Latent dimension | 100 |
| Generator / discriminator features | 64 |
| Epochs | 5 |
| Batch size | 128 |
| Optimizer | Adam (`lr=2e-4`, `betas=(0.5, 0.999)`) |
| Loss | Binary cross-entropy |
| Seed | 1 |

## GPU and training modes

Each GAN training run uses one process on one GPU. The D and G updates are inherently sequential, so this project does not use DDP. Optuna tuning launches isolated worker processes, one per visible GPU by default; each worker runs trials on its assigned GPU.

| Command | GPU use | What it does |
| --- | --- | --- |
| `python train.py` | One GPU, or CPU when CUDA is unavailable | Runs the configured training session |
| `python tune.py` | One GPU per worker; workers run trials concurrently | Runs Optuna trials, then trains the best configuration on one GPU |
| `python evaluate.py` | One GPU, or CPU | Generates samples and scores them with the discriminator |

The default config trains for five epochs. Tuning runs 20 trials with ten epochs per trial, using one worker per visible GPU by default, then runs the final five-epoch training on one GPU. Set `tuning.max_parallel_trials` to cap the number of concurrent workers. Best parameters are saved to `experiments/best_params.json`.

## Configuration and credentials

- `configs/data.yaml`: dataset, data path, image size, channels, normalisation, workers, and memory settings.
- `configs/model.yaml`: latent dimension, network widths, LeakyReLU slope, and weight initialisation.
- `configs/train.yaml`: epochs, batch size, learning rate, Adam betas, loss, logging and sampling intervals, checkpoint paths, evaluation output path, MLflow, and Optuna settings including the concurrent worker limit.

All paths and hyperparameters are read from these files. For DagsHub tracking, copy `.env.example` to `.env` and put real credentials in `.env` only:

```bash
cp .env.example .env
```

MLflow defaults to the [DagsHub tracking server](https://dagshub.com/irfanmehmud140/GAN.mlflow). Copy `.env.example` to `.env` and put your DagsHub access token in `MLFLOW_TRACKING_PASSWORD`:

```dotenv
MLFLOW_TRACKING_URI=https://dagshub.com/irfanmehmud140/GAN.mlflow
MLFLOW_TRACKING_USERNAME=irfanmehmud140
MLFLOW_TRACKING_PASSWORD=<DAGSHUB_ACCESS_TOKEN>
```

The token needs write access to the repository. The tuning runs are in the `dcgan-mnist-tuning` experiment; final training runs are in `dcgan-mnist`. A remote tracking failure fails the training run or tuning trial instead of silently leaving it out of the dashboard. For local-only tracking, change `MLFLOW_TRACKING_URI` to `./experiments/mlruns`.

## Run on Kaggle

Upload `kaggle/kaggle_train.ipynb` manually through the Kaggle notebook UI; no Kaggle CLI setup is required. The notebook clones this GitHub repository, installs dependencies, reads the configs, runs Optuna tuning, trains the best configuration, and evaluates the result. Push code changes to GitHub before running the notebook, and make the repository public or configure GitHub authentication for the clone.

1. Open the Kaggle Notebook editor and select **File → Import Notebook**.
2. Import `kaggle/kaggle_train.ipynb` from your computer.
3. In notebook settings, enable **Internet** and select the **GPU T4 x1** accelerator.
4. Under **Add-ons → Secrets**, add and attach `MLFLOW_TRACKING_PASSWORD` with your DagsHub access token. Remote tracking is required by the notebook.
5. Confirm the GitHub clone URL in the notebook, then choose **Run All**.

The tuning cell runs Optuna and then the final training stage:

```python
!python GAN/tune.py --config GAN/configs/train.yaml
```

The next cell evaluates the result:

```python
!python GAN/evaluate.py --config GAN/configs/train.yaml --checkpoint /kaggle/working/outputs/checkpoints/latest.pt
```

For a single fixed-parameter run, use this command instead:

```python
!python GAN/train.py --config GAN/configs/train.yaml
```

Kaggle writes runtime artifacts under `/kaggle/working`: checkpoints in `/kaggle/working/outputs/checkpoints`, trained weights in `/kaggle/working/outputs/weights`, and sample grids in `/kaggle/working/outputs/samples`. The path rewrite is automatic when `KAGGLE_KERNEL_RUN_TYPE` or `KAGGLE_URL_BASE` is set.

## Local commands

Run from the project root after installing dependencies:

```bash
uv sync
```

### Train once

```bash
uv run train.py --config configs/train.yaml
```

Training writes `outputs/weights/generator.pth` and `outputs/weights/discriminator.pth`, resumable checkpoints to `outputs/checkpoints/`, fixed-noise grids to `outputs/samples/`, a loss curve to `outputs/loss_curve.png`, and per-iteration losses to `outputs/history.json`.

Resume from `outputs/checkpoints/latest.pt` or a specific checkpoint:

```bash
uv run train.py --config configs/train.yaml --resume
uv run train.py --config configs/train.yaml --resume outputs/checkpoints/epoch_003.pt
```

### Tune and train with the best parameters

```bash
uv run tune.py --config configs/train.yaml
```

Tuning uses a shared Optuna journal at `experiments/optuna.log`. By default, it starts one isolated worker per visible GPU; set `CUDA_VISIBLE_DEVICES` to choose the GPUs or set `tuning.max_parallel_trials` to cap the worker count. Each worker runs independent trials on one GPU. The best parameters are saved to `experiments/best_params.json`, and final training starts automatically on one GPU. Add `--skip-final-training` to stop after tuning. To continue a study after an interrupted session:

```bash
uv run tune.py --config configs/train.yaml --resume
```

To resume a specific study, pass `--resume-study <full-study-name>`; the name is printed when the study starts. Resume only after the previous tuning process has stopped.

To tune first and train later with the saved parameters:

```bash
uv run tune.py --config configs/train.yaml --skip-final-training
uv run train.py --config configs/train.yaml --params-file experiments/best_params.json
```

### Evaluate

```bash
uv run evaluate.py --config configs/train.yaml
```

Evaluation loads the configured weights, generates 16 samples with seed 42, saves the grid to `outputs/evaluation/generated.png`, and prints the discriminator score summary for generated and real images. To evaluate a resumable checkpoint instead, pass `--checkpoint outputs/checkpoints/latest.pt`.

## Project structure

```text
GAN/
├── train.py                  # Training entry point
├── tune.py                   # Optuna tuning + final training
├── evaluate.py               # Discriminator score evaluation
├── configs/
│   ├── data.yaml
│   ├── model.yaml
│   └── train.yaml
├── src/
│   ├── data/                 # MNIST dataset and DataLoader
│   ├── models/               # Generator and Discriminator
│   ├── training/             # Adversarial loop, loss, checkpoints
│   ├── evaluation/           # Metrics, sample grids, loss plots
│   ├── tracking/             # MLflow and credential loading
│   ├── tuning/               # Optuna objective
│   └── utils/                # Config, device, seed, process helpers
├── kaggle/                   # Manual Kaggle upload notebook
├── experiments/              # MLflow data, Optuna journal, best_params.json
├── outputs/                  # Checkpoints, weights, samples, loss curve, history
├── dcgan_training.gif        # Training progression
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Checkpoints and MLflow

Checkpoints are saved under `outputs/checkpoints/`:

- `latest.pt` after each epoch and every configured batch interval
- `epoch_NNN.pt` at each epoch boundary

Each checkpoint contains both networks, both Adam states, the AMP scaler, RNG state, and the loss history, so `--resume` continues at the exact batch. Final plain state dicts are written to `outputs/weights/generator.pth` and `outputs/weights/discriminator.pth` for evaluation.

MLflow logs the resolved parameters, per-iteration generator and discriminator losses plus `D(x)` / `D(G(z))` scores, sample images, final tail-mean losses, and saved weights to DagsHub. Tuning trials appear in the `dcgan-mnist-tuning` experiment; final training appears in `dcgan-mnist`.

## Notes

- Trained weights live under `outputs/weights/` and are ignored by git. Train the model or copy compatible weights there before running evaluation from a fresh checkout.
- Training with the default paths overwrites `outputs/weights/*.pth`. Use `configs/train.yaml` to point training at a different weights directory when experimenting.
- `weights_init` uses the DCGAN initialization: convolutions use `N(0, 0.02)`, batch norms use `N(1, 0.02)`, and batch-norm biases start at zero.
- `dcgan_training.gif` records the original training progression.
