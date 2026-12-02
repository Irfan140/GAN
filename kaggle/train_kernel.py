# Kaggle entry point for the MNIST DCGAN.
#
#   kaggle kernels push -p kaggle
#   kaggle kernels status irfan140/gan-dcgan-training
#   kaggle kernels output irfan140/gan-dcgan-training -p kaggle-output
#
# The kernel clones this repository, installs the direct dependencies, tunes
# with Optuna, and trains the best configuration. Runtime artifacts are written
# under /kaggle/working (checkpoints, weights, samples).
#
# Optional: attach a DAGSHUB_TOKEN Kaggle Secret for remote MLflow tracking.
# Without it, MLflow stores runs locally in the cloned repository.

import os
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/Irfan140/GAN.git"
SRC = Path("/kaggle/working/GAN")
WORK = Path("/kaggle/working")


def run(command: list[str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True)


if not SRC.exists():
    run(["git", "clone", "--depth", "1", REPO, str(SRC)])

run(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "--no-input",
        "-r",
        str(SRC / "requirements.txt"),
    ]
)

os.chdir(SRC)
run(
    [
        sys.executable,
        str(SRC / "tune.py"),
        "--config",
        str(SRC / "configs" / "train.yaml"),
    ]
)
run(
    [
        sys.executable,
        str(SRC / "evaluate.py"),
        "--config",
        str(SRC / "configs" / "train.yaml"),
        "--checkpoint",
        str(WORK / "outputs" / "checkpoints" / "latest.pt"),
    ]
)
