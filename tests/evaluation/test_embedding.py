import torch

from lit_autoencoder.evaluation.embedding import embed_images
from lit_autoencoder.models.autoencoder import LitAutoEncoder
from lit_autoencoder.models.networks import MLPDecoder, MLPEncoder


def make_autoencoder() -> LitAutoEncoder:
    return LitAutoEncoder(encoder=MLPEncoder(latent_dim=5), decoder=MLPDecoder(latent_dim=5))


def test_embed_images_returns_latents_without_grad(fake_images: torch.Tensor) -> None:
    latents = embed_images(make_autoencoder(), fake_images)
    assert latents.shape == (fake_images.size(0), 5)
    assert not latents.requires_grad


def test_embed_images_matches_encoder_output(fake_images: torch.Tensor) -> None:
    model = make_autoencoder()
    expected = model.encoder(fake_images.reshape(fake_images.size(0), -1)).detach()
    torch.testing.assert_close(embed_images(model, fake_images), expected)


def test_embed_images_puts_model_in_eval_mode(fake_images: torch.Tensor) -> None:
    model = make_autoencoder()
    model.train()
    embed_images(model, fake_images)
    assert not model.training
