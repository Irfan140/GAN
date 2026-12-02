"""The adversarial training loop and its per-batch helpers.

The update order is D on real, D on fake, then G through the updated
discriminator. Keep that order when changing this module.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from src.evaluation.metrics import tail_mean
from src.evaluation.samples import generate_images, save_sample_grid
from src.training.checkpoint import CheckpointManager
from src.training.history import History


class GANTrainer:
    """Run the DCGAN adversarial loop for one process on one device."""

    def __init__(
        self,
        *,
        generator: nn.Module,
        discriminator: nn.Module,
        optimizer_generator: optim.Optimizer,
        optimizer_discriminator: optim.Optimizer,
        criterion: nn.Module,
        dataloader: DataLoader,
        device: torch.device | str,
        config: Mapping[str, Any],
        checkpoint_manager: CheckpointManager | None,
        fixed_noise: torch.Tensor,
        tracker: Any | None = None,
        history: History | None = None,
        step: int = 0,
        start_epoch: int = 0,
        start_batch: int = 0,
    ) -> None:
        self.generator = generator
        self.discriminator = discriminator
        self.optimizer_generator = optimizer_generator
        self.optimizer_discriminator = optimizer_discriminator
        self.criterion = criterion
        self.dataloader = dataloader
        self.device = torch.device(device)
        self.config = dict(config)
        self.checkpoint_manager = checkpoint_manager
        self.fixed_noise = fixed_noise
        self.tracker = tracker
        self.history = history or History()
        self.step = step
        self.start_epoch = start_epoch
        self.start_batch = start_batch
        self.use_amp = bool(self.config["amp"]) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.sample_dir = Path(self.config["sample_dir"])
        self.real_label = float(self.config["real_label"])
        self.fake_label = float(self.config["fake_label"])

    def resume(self, path: str | Path) -> int:
        """Restore optimizer, scaler, history, and RNG state from a checkpoint."""
        if self.checkpoint_manager is None:
            raise RuntimeError("A CheckpointManager is required to resume training.")
        epoch, batch, step, history = self.checkpoint_manager.load(
            path,
            generator=self.generator,
            discriminator=self.discriminator,
            optimizer_generator=self.optimizer_generator,
            optimizer_discriminator=self.optimizer_discriminator,
            scaler=self.scaler,
            device=self.device,
        )
        self.history = history
        self.step = step
        self.start_epoch = epoch
        self.start_batch = batch
        print(
            f"resumed from {path} (epoch {epoch}, batch {batch}, step {step})"
        )
        return step

    def fit(self) -> History:
        """Run all configured epochs, checkpointing and sampling as it goes."""
        epochs = int(self.config["epochs"])
        log_every = int(self.config["log_every"])
        sample_every = int(self.config["sample_every"])
        checkpoint_every = int(self.config["checkpoint_every"])
        max_batches = int(self.config["max_batches"])
        print(
            f"mixed precision: {'on' if self.use_amp else 'off'} | "
            f"workers: {self.dataloader.num_workers}"
        )

        for epoch in range(self.start_epoch, epochs):
            for batch_index, (real, _) in enumerate(self.dataloader):
                if epoch == self.start_epoch and batch_index < self.start_batch:
                    continue

                metrics = self._train_batch(real)
                if batch_index % log_every == 0:
                    self._log_metrics(metrics, epoch, batch_index)
                if sample_every > 0 and self.step % sample_every == 0:
                    self._save_sample(self.step)
                if (
                    checkpoint_every > 0
                    and self.step > 0
                    and self.step % checkpoint_every == 0
                ):
                    self._save_checkpoint(
                        "latest.pt",
                        epoch=epoch,
                        batch=batch_index + 1,
                        step=self.step,
                    )
                    if self.checkpoint_manager is not None:
                        print(
                            f"checkpoint: {self.checkpoint_manager.latest_path}"
                        )

                self.step += 1
                if max_batches > 0 and batch_index + 1 >= max_batches:
                    break

            self._save_checkpoint(
                f"epoch_{epoch + 1:03d}.pt",
                epoch=epoch + 1,
                batch=0,
                step=self.step,
            )
            self._save_checkpoint(
                "latest.pt",
                epoch=epoch + 1,
                batch=0,
                step=self.step,
            )
            if self.checkpoint_manager is not None:
                print(
                    f"epoch {epoch + 1}/{epochs} done "
                    f"({self.step} batches seen), checkpoint saved"
                )
            else:
                print(f"epoch {epoch + 1}/{epochs} done ({self.step} batches seen)")

        final_path = save_sample_grid(
            generate_images(self.generator, self.fixed_noise),
            self.sample_dir / "final.png",
            rows=int(self.config["sample_grid_rows"]),
        )
        if self.tracker is not None:
            self.tracker.log_artifact(final_path, artifact_path="samples")
            self.tracker.log_metrics(
                {
                    "final/loss_G": tail_mean(
                        self.history.g_loss, int(self.config["tail_iterations"])
                    ),
                    "final/loss_D": tail_mean(
                        self.history.d_loss, int(self.config["tail_iterations"])
                    ),
                    "final/D_x": tail_mean(
                        self.history.d_x, int(self.config["tail_iterations"])
                    ),
                    "final/D_G_z": tail_mean(
                        self.history.d_g_z2,
                        int(self.config["tail_iterations"]),
                    ),
                },
                step=self.step,
            )
        return self.history

    def _train_batch(self, real: torch.Tensor) -> dict[str, float]:
        """Apply one D update and one G update in the adversarial order."""
        netD = self.discriminator
        netG = self.generator
        real = real.to(self.device, non_blocking=True)
        batch_size = real.size(0)

        # (1) Update D on a real batch: maximise log D(x)
        netD.zero_grad(set_to_none=True)
        label = torch.full(
            (batch_size,), self.real_label, dtype=torch.float, device=self.device
        )
        with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
            output = netD(real)
            errD_real = self.criterion(output, label)
        self.scaler.scale(errD_real).backward()
        d_x = torch.sigmoid(output.float()).mean().item()

        # (2) Update D on a fake batch: minimise log D(G(z))
        noise = torch.randn(
            batch_size, int(self.config["model"]["z_dim"]), 1, 1, device=self.device
        )
        with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
            fake = netG(noise)
            output = netD(fake.detach())
            label.fill_(self.fake_label)
            errD_fake = self.criterion(output, label)
        self.scaler.scale(errD_fake).backward()
        d_g_z1 = torch.sigmoid(output.float()).mean().item()
        errD = errD_real + errD_fake
        self.scaler.step(self.optimizer_discriminator)

        # (3) Update G: fake labels are real for the generator's cost
        netG.zero_grad(set_to_none=True)
        label.fill_(self.real_label)
        with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
            output = netD(fake)
            errG = self.criterion(output, label)
        self.scaler.scale(errG).backward()
        d_g_z2 = torch.sigmoid(output.float()).mean().item()
        self.scaler.step(self.optimizer_generator)
        self.scaler.update()

        self.history.g_loss.append(errG.item())
        self.history.d_loss.append(errD.item())
        self.history.d_x.append(d_x)
        self.history.d_g_z1.append(d_g_z1)
        self.history.d_g_z2.append(d_g_z2)
        return {
            "loss_D": errD.item(),
            "loss_G": errG.item(),
            "D_x": d_x,
            "D_G_z1": d_g_z1,
            "D_G_z2": d_g_z2,
        }

    def _log_metrics(
        self,
        metrics: Mapping[str, float],
        epoch: int,
        batch_index: int,
    ) -> None:
        print(
            f"[{epoch + 1}/{int(self.config['epochs'])}]"
            f"[{batch_index}/{len(self.dataloader)}]\t"
            f"Loss_D: {metrics['loss_D']:.4f}\t"
            f"Loss_G: {metrics['loss_G']:.4f}\t"
            f"D(x): {metrics['D_x']:.4f}\t"
            f"D(G(z)): {metrics['D_G_z1']:.4f} / {metrics['D_G_z2']:.4f}"
        )
        if self.tracker is not None:
            self.tracker.log_metrics(dict(metrics), step=self.step)

    def _save_sample(self, step: int) -> None:
        path = save_sample_grid(
            generate_images(self.generator, self.fixed_noise),
            self.sample_dir / f"step_{step:06d}.png",
            rows=int(self.config["sample_grid_rows"]),
        )
        if self.tracker is not None:
            self.tracker.log_artifact(path, artifact_path="samples")

    def _save_checkpoint(
        self,
        name: str,
        *,
        epoch: int,
        batch: int,
        step: int,
    ) -> None:
        if self.checkpoint_manager is None:
            return
        self.checkpoint_manager.save(
            self.checkpoint_manager.directory / name,
            generator=self.generator,
            discriminator=self.discriminator,
            optimizer_generator=self.optimizer_generator,
            optimizer_discriminator=self.optimizer_discriminator,
            scaler=self.scaler,
            epoch=epoch,
            batch=batch,
            step=step,
            history=self.history,
            config=self.config,
        )
