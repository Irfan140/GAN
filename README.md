# MNIST DCGAN

A modular PyTorch DCGAN that generates 64x64 grayscale handwritten digits from a 100-dimensional latent vector. It trains on MNIST, tunes hyperparameters with Optuna, saves checkpoints, and logs runs to local MLflow or a remote MLflow server such as DagsHub.

![DCGAN training progression](dcgan_training.gif)

*Generator samples from a fixed noise vector as training progresses.*

The current configuration uses [MNIST](https://pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html), downloaded automatically by `torchvision`. The original training notebook is kept in `GAN_implementation.ipynb` for reference; the reusable implementation lives in `src/`.

## Dataset and model

Training uses the MNIST training split with two preprocessing steps:

- Resize each image to 64x64.
- Convert to a tensor and normalise from `[0, 1]` to `[-1, 1]`.

The Generator maps a 100-dimensional latent vector to a 1x64x64 image with `ConvTranspose2d`, `BatchNorm2d`, `ReLU`, and a final `Tanh`. The Discriminator uses `Conv2d`, `LeakyReLU(0.2)`, and a final `Sigmoid`. Trained state dicts are written to `outputs/weights/` and are not committed to the repository.

The adversarial loop follows the notebook order: update D on a real batch, update D on a generated batch, then update G through the updated discriminator. Both networks use binary cross-entropy.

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

The GAN trains in one process on one GPU. The D and G updates are inherently sequential, so this project does not use DDP.

| Command | GPU use | What it does |
| --- | --- | --- |
| `python train.py` | One GPU, or CPU when CUDA is unavailable | Runs the configured training session |
| `python tune.py` | One GPU per trial, trials run sequentially | Runs Optuna trials, then trains the best configuration |
| `python evaluate.py` | One GPU, or CPU | Generates samples and scores them with the discriminator |
| `python inference.py` | CPU | Generates `output/generated.png` from the trained weights in `outputs/weights/` |

The default config trains for five epochs. Tuning runs 20 trials with ten epochs per trial and then runs the final five-epoch training. Best parameters are saved to `experiments/best_params.json`.

## Configuration and credentials

- `configs/data.yaml`: dataset, data path, image size, channels, normalisation, workers, and memory settings.
- `configs/model.yaml`: latent dimension, network widths, LeakyReLU slope, and weight initialisation.
- `configs/train.yaml`: epochs, batch size, learning rate, Adam betas, loss, logging and sampling intervals, checkpoint paths, inference and evaluation paths, MLflow, and Optuna settings.

All paths and hyperparameters are read from these files. For local use, copy `.env.example` to `.env` and keep real credentials in `.env` only:

```bash
cp .env.example .env
```

Local MLflow metadata is stored in `experiments/mlflow.db`, with artifacts under `experiments/mlruns`. To use a remote MLflow server, override the tracking URI and credentials:

```dotenv
MLFLOW_TRACKING_URI=https://dagshub.com/<DAGSHUB_USERNAME>/GAN.mlflow
MLFLOW_TRACKING_USERNAME=<DAGSHUB_USERNAME>
MLFLOW_TRACKING_PASSWORD=<DAGSHUB_ACCESS_TOKEN>
MLFLOW_EXPERIMENT_NAME=dcgan-mnist
```

The DagsHub token needs write access to the repository. On Kaggle, store it as a Kaggle Secret named `DAGSHUB_TOKEN`; `load_environment()` retrieves known secrets automatically when running on Kaggle.

## Run on Kaggle

Upload `kaggle/kaggle_train.ipynb` manually through the Kaggle notebook UI; no Kaggle CLI setup is required. The notebook clones this GitHub repository, installs dependencies, reads the configs, runs Optuna tuning, trains the best configuration, and evaluates the result. Push code changes to GitHub before running the notebook, and make the repository public or configure GitHub authentication for the clone.

1. Open the Kaggle Notebook editor and select **File → Import Notebook**.
2. Import `kaggle/kaggle_train.ipynb` from your computer.
3. In notebook settings, enable **Internet** and select the **GPU T4 x1** accelerator.
4. Under **Add-ons → Secrets**, attach `DAGSHUB_TOKEN` if you want remote MLflow tracking. This is optional; local MLflow works without it.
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

Tuning uses a shared Optuna journal at `experiments/optuna.log`. The best parameters are saved to `experiments/best_params.json`, and final training starts automatically. Add `--skip-final-training` to stop after tuning. To continue a study after an interrupted session:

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

### Generate images

```bash
uv run inference.py --config configs/train.yaml
```

Inference loads `outputs/weights/generator.pth` and `outputs/weights/discriminator.pth`, samples 16 digits in a 4x4 grid with seed 42, scores the fakes, and writes `output/generated.png`. Train the model first, or copy compatible weights into `outputs/weights/`, because weights are not committed.

## Project structure

```text
GAN/
├── train.py                  # Training entry point
├── tune.py                   # Optuna tuning + final training
├── evaluate.py               # Discriminator score evaluation
├── inference.py              # Grid generation from trained weights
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
├── output/                   # Inference grid (runtime)
├── GAN_implementation.ipynb  # Original notebook, reference only
├── dcgan_training.gif        # Training progression
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Checkpoints and MLflow

Checkpoints are saved under `outputs/checkpoints/`:

- `latest.pt` after each epoch and every configured batch interval
- `epoch_NNN.pt` at each epoch boundary

Each checkpoint contains both networks, both Adam states, the AMP scaler, RNG state, and the loss history, so `--resume` continues at the exact batch. Final plain state dicts are written to `outputs/weights/generator.pth` and `outputs/weights/discriminator.pth` for inference and evaluation.

MLflow logs the resolved parameters, per-iteration generator and discriminator losses plus `D(x)` / `D(G(z))` scores, sample images, final tail-mean losses, and the saved weights. Local metadata is in `experiments/mlflow.db`; artifacts are in `experiments/mlruns`. Set `MLFLOW_TRACKING_URI` to a remote MLflow URL to log future runs there instead.

## Notes

- Trained weights live under `outputs/weights/` and are ignored by git. Train the model or copy compatible weights there before running evaluation or inference from a fresh checkout.
- Training with the default paths overwrites `outputs/weights/*.pth`. Use `configs/train.yaml` to point training at a different weights directory when experimenting.
- `weights_init` keeps the notebook's initialisation: convolutions use `N(0, 0.02)`, batch norms use `N(1, 0.02)`, and batch-norm biases start at zero.
- `GAN_implementation.ipynb` is a reference for the original training flow and GIF generation, not the supported training entry point.
