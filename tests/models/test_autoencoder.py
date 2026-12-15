from functools import partial

import pytest
import torch
from torch import nn

from lit_autoencoder.models.autoencoder import LitAutoEncoder
from lit_autoencoder.models.networks import MLPDecoder, MLPEncoder


class ZeroDecoder(nn.Module):
    """Fake decoder that ignores its input and returns zero images of shape (B, output_dim)."""

    def __init__(self, output_dim: int = 784) -> None:
        super().__init__()
        self.output_dim = output_dim
        # One parameter so that an optimizer can be built over the model.
        self.unused = nn.Parameter(torch.zeros(1))

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        return torch.zeros(latents.size(0), self.output_dim)


def make_autoencoder(latent_dim: int = 3) -> LitAutoEncoder:
    return LitAutoEncoder(
        encoder=MLPEncoder(latent_dim=latent_dim), decoder=MLPDecoder(latent_dim=latent_dim)
    )


@pytest.mark.parametrize("latent_dim", [2, 3, 16])
def test_forward_returns_latents_of_images(fake_images: torch.Tensor, latent_dim: int) -> None:
    model = make_autoencoder(latent_dim)
    assert model(fake_images).shape == (fake_images.size(0), latent_dim)


def test_forward_accepts_flattened_images() -> None:
    assert make_autoencoder()(torch.rand(3, 784)).shape == (3, 3)


def test_reconstruct_returns_flattened_images(fake_images: torch.Tensor) -> None:
    assert make_autoencoder().reconstruct(fake_images).shape == (fake_images.size(0), 784)


def test_compute_loss_matches_hand_calculation() -> None:
    # Every pixel is 0.5 and the fake decoder outputs 0, so the MSE is 0.5 ** 2 = 0.25.
    model = LitAutoEncoder(encoder=MLPEncoder(), decoder=ZeroDecoder())
    images = torch.full((2, 1, 28, 28), 0.5)
    assert model.compute_loss(images).item() == pytest.approx(0.25)


def test_compute_loss_rejects_reconstruction_of_wrong_size() -> None:
    model = LitAutoEncoder(encoder=MLPEncoder(), decoder=ZeroDecoder(output_dim=100))
    with pytest.raises(ValueError, match="reconstruction"):
        model.compute_loss(torch.rand(2, 1, 28, 28))


def test_training_step_returns_scalar_loss_with_grad(fake_images: torch.Tensor) -> None:
    labels = torch.zeros(fake_images.size(0), dtype=torch.long)
    loss = make_autoencoder().training_step((fake_images, labels), batch_idx=0)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert loss.requires_grad


def test_configure_optimizers_uses_injected_optimizer() -> None:
    model = LitAutoEncoder(
        encoder=MLPEncoder(), decoder=MLPDecoder(), optimizer=partial(torch.optim.SGD, lr=0.1)
    )
    optimizer = model.configure_optimizers()
    assert isinstance(optimizer, torch.optim.SGD)
    assert optimizer.param_groups[0]["lr"] == 0.1


def test_configure_optimizers_defaults_to_adam_of_tutorial() -> None:
    # The tutorial uses optim.Adam(self.parameters(), lr=1e-3); 1e-3 is also Adam's default.
    optimizer = make_autoencoder().configure_optimizers()
    assert isinstance(optimizer, torch.optim.Adam)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-3)


def test_training_reduces_loss_on_fixed_batch(fake_images: torch.Tensor) -> None:
    # Gradient steps on one fixed batch must lower its loss if the gradients flow.
    torch.manual_seed(0)
    model = LitAutoEncoder(
        encoder=MLPEncoder(), decoder=MLPDecoder(), optimizer=partial(torch.optim.Adam, lr=1e-2)
    )
    optimizer = model.configure_optimizers()
    initial_loss = model.compute_loss(fake_images).item()
    for _ in range(50):
        optimizer.zero_grad()
        loss = model.compute_loss(fake_images)
        loss.backward()
        optimizer.step()
    assert loss.item() < initial_loss
