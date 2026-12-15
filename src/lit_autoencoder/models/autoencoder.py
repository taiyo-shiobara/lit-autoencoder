"""LightningModule of the autoencoder of the Lightning tutorial."""

from typing import Literal

import lightning as pl
import torch
from lightning.pytorch.cli import OptimizerCallable
from torch import Tensor, nn

Batch = tuple[Tensor, Tensor]
Stage = Literal["train", "val", "test"]


class LitAutoEncoder(pl.LightningModule):
    """Autoencoder that reconstructs images from latent vectors with a mean squared error loss.

    The encoder, the decoder and the optimizer are injected, so that a config chooses them.
    The tutorial instead closed over module-level globals and trained without validation or test.

    Args:
        encoder: Network mapping flattened images of shape (B, P) to latents of shape (B, D).
        decoder: Network mapping latents of shape (B, D) to flattened images of shape (B, P).
        optimizer: Builds the optimizer from the model parameters.
    """

    def __init__(
        self,
        encoder: nn.Module,
        decoder: nn.Module,
        optimizer: OptimizerCallable = torch.optim.Adam,
    ) -> None:
        super().__init__()
        # Under LightningCLI this stores the class paths and init args of the injected modules,
        # so load_from_checkpoint rebuilds the model from the checkpoint alone.
        self.save_hyperparameters()
        self.encoder = encoder
        self.decoder = decoder
        self.optimizer = optimizer

    def forward(self, images: Tensor) -> Tensor:
        """Encode images.

        Args:
            images: Images of shape (B, 1, 28, 28) or flattened images of shape (B, P), float32.

        Returns:
            Latent vectors of shape (B, D), float32.
        """
        return self.encoder(images.reshape(images.size(0), -1))

    def reconstruct(self, images: Tensor) -> Tensor:
        """Encode and decode images.

        Args:
            images: Images of shape (B, 1, 28, 28) or flattened images of shape (B, P), float32.

        Returns:
            Reconstructed flattened images of shape (B, P), float32.
        """
        return self.decoder(self.forward(images))

    def compute_loss(self, images: Tensor) -> Tensor:
        """Return the mean squared error between images and their reconstruction.

        Args:
            images: Images of shape (B, 1, 28, 28) or flattened images of shape (B, P), float32.

        Returns:
            Scalar loss, float32.
        """
        targets = images.reshape(images.size(0), -1)
        reconstructions = self.reconstruct(images)
        # Without this check mse_loss would broadcast or fail with an unclear message.
        if reconstructions.shape != targets.shape:
            raise ValueError(
                f"The reconstruction has shape {tuple(reconstructions.shape)}, "
                f"but the flattened images have shape {tuple(targets.shape)}."
            )
        return nn.functional.mse_loss(reconstructions, targets)

    def _run_step(self, batch: Batch, stage: Stage) -> Tensor:
        """Compute and log the loss of one batch; labels are not used."""
        images, _ = batch
        loss = self.compute_loss(images)
        self.log(
            f"{stage}_loss",
            loss,
            prog_bar=True,
            on_step=stage == "train",
            on_epoch=True,
            batch_size=images.size(0),
        )
        return loss

    def training_step(self, batch: Batch, batch_idx: int) -> Tensor:
        """Return the training loss of one batch of (images, labels)."""
        return self._run_step(batch, "train")

    def validation_step(self, batch: Batch, batch_idx: int) -> Tensor:
        """Return the validation loss of one batch of (images, labels)."""
        return self._run_step(batch, "val")

    def test_step(self, batch: Batch, batch_idx: int) -> Tensor:
        """Return the test loss of one batch of (images, labels)."""
        return self._run_step(batch, "test")

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """Build the injected optimizer over the parameters of the model."""
        return self.optimizer(self.parameters())
