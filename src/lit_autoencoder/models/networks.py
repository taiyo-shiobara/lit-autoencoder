"""Fully connected encoder and decoder networks of the autoencoder.

The tutorial built both networks as module-level ``nn.Sequential`` globals with fixed sizes.
Here each network is a class whose sizes are ``__init__`` arguments, so a config can pick the
network and its sizes through ``class_path`` and ``init_args`` and inject it into the model.
"""

from torch import Tensor, nn

MNIST_NUM_PIXELS = 28 * 28


def _check_positive(**dims: int) -> None:
    """Raise ValueError naming every dimension that is not a positive integer."""
    invalid_dims = {name: value for name, value in dims.items() if value <= 0}
    if invalid_dims:
        raise ValueError(f"Dimensions must be positive integers, got {invalid_dims}.")


def _check_feature_dim(features: Tensor, expected_dim: int, name: str) -> None:
    """Raise ValueError unless features has shape (B, expected_dim)."""
    if features.ndim != 2 or features.size(1) != expected_dim:
        raise ValueError(f"{name} must have shape (B, {expected_dim}), got {tuple(features.shape)}.")


class MLPEncoder(nn.Module):
    """Map flattened images to latent vectors with a two-layer perceptron.

    The defaults reproduce the encoder of the Lightning tutorial.

    Args:
        input_dim: Number of pixels of one flattened image.
        hidden_dim: Width of the hidden layer.
        latent_dim: Dimension of the latent vector.
    """

    def __init__(self, input_dim: int = MNIST_NUM_PIXELS, hidden_dim: int = 64, latent_dim: int = 3) -> None:
        super().__init__()
        _check_positive(input_dim=input_dim, hidden_dim=hidden_dim, latent_dim=latent_dim)
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, images: Tensor) -> Tensor:
        """Encode flattened images.

        Args:
            images: Flattened images of shape (B, input_dim), float32.

        Returns:
            Latent vectors of shape (B, latent_dim), float32.
        """
        _check_feature_dim(images, self.input_dim, "images")
        return self.layers(images)


class MLPDecoder(nn.Module):
    """Map latent vectors back to flattened images with a two-layer perceptron.

    The defaults reproduce the decoder of the Lightning tutorial.

    Args:
        latent_dim: Dimension of the latent vector.
        hidden_dim: Width of the hidden layer.
        output_dim: Number of pixels of one flattened image.
    """

    def __init__(self, latent_dim: int = 3, hidden_dim: int = 64, output_dim: int = MNIST_NUM_PIXELS) -> None:
        super().__init__()
        _check_positive(latent_dim=latent_dim, hidden_dim=hidden_dim, output_dim=output_dim)
        self.latent_dim = latent_dim
        self.output_dim = output_dim
        self.layers = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, latents: Tensor) -> Tensor:
        """Decode latent vectors.

        Args:
            latents: Latent vectors of shape (B, latent_dim), float32.

        Returns:
            Reconstructed flattened images of shape (B, output_dim), float32.
        """
        _check_feature_dim(latents, self.latent_dim, "latents")
        return self.layers(latents)
