"""Embedding of images with a trained autoencoder.

The tutorial's inference snippet used ``torch`` without importing it, hard-coded the checkpoint
path, and had to rebuild the encoder and decoder to load the checkpoint.
"""

import torch

from lit_autoencoder.models.autoencoder import LitAutoEncoder


@torch.no_grad()
def embed_images(model: LitAutoEncoder, images: torch.Tensor) -> torch.Tensor:
    """Return the latent vectors of images, with the model in eval mode.

    Args:
        model: Trained autoencoder.
        images: Images of shape (B, 1, 28, 28) or flattened images of shape (B, P), float32.

    Returns:
        Latent vectors of shape (B, D), float32, on the device of the model.
    """
    model.eval()
    return model(images.to(model.device))
