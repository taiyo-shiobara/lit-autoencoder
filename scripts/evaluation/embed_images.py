"""Embed random images with a trained checkpoint and log the latent vectors."""

import logging
from pathlib import Path

import torch
from jsonargparse import CLI

from lit_autoencoder.evaluation.embedding import embed_images
from lit_autoencoder.models.autoencoder import LitAutoEncoder

logger = logging.getLogger(__name__)


def main(checkpoint_path: Path, num_images: int = 4, seed: int = 0) -> None:
    """Load the checkpoint and log the latents of num_images uniform random images.

    Args:
        checkpoint_path: .ckpt file written by scripts/training/train_autoencoder.py.
        num_images: Number of random images to embed.
        seed: Seed of the random images.
    """
    model = LitAutoEncoder.load_from_checkpoint(checkpoint_path, map_location="cpu")
    logger.info("Loaded %s", checkpoint_path)
    generator = torch.Generator().manual_seed(seed)
    images = torch.rand(num_images, 1, 28, 28, generator=generator)
    logger.info("Latents of %d random images:\n%s", num_images, embed_images(model, images))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    CLI(main)
