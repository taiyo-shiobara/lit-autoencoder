import pytest
import torch

from lit_autoencoder.models.networks import MLPDecoder, MLPEncoder


def test_mlp_encoder_returns_latent_shape() -> None:
    encoder = MLPEncoder(input_dim=784, hidden_dim=32, latent_dim=5)
    assert encoder(torch.rand(4, 784)).shape == (4, 5)


def test_mlp_decoder_returns_output_shape() -> None:
    decoder = MLPDecoder(latent_dim=5, hidden_dim=32, output_dim=784)
    assert decoder(torch.rand(4, 5)).shape == (4, 784)


def test_mlp_encoder_default_matches_tutorial_parameter_count() -> None:
    # The tutorial encoder is Linear(784, 64) -> ReLU -> Linear(64, 3):
    # (784 * 64 + 64) + (64 * 3 + 3) = 50240 + 195 = 50435 parameters.
    encoder = MLPEncoder()
    assert sum(p.numel() for p in encoder.parameters()) == 50435


def test_mlp_decoder_default_matches_tutorial_parameter_count() -> None:
    # The tutorial decoder is Linear(3, 64) -> ReLU -> Linear(64, 784):
    # (3 * 64 + 64) + (64 * 784 + 784) = 256 + 50960 = 51216 parameters.
    decoder = MLPDecoder()
    assert sum(p.numel() for p in decoder.parameters()) == 51216


def test_mlp_encoder_rejects_wrong_input_dim() -> None:
    with pytest.raises(ValueError, match="784"):
        MLPEncoder()(torch.rand(2, 100))


def test_mlp_decoder_rejects_wrong_latent_dim() -> None:
    with pytest.raises(ValueError, match="3"):
        MLPDecoder()(torch.rand(2, 4))


@pytest.mark.parametrize("kwargs", [{"input_dim": 0}, {"hidden_dim": -1}, {"latent_dim": 0}])
def test_mlp_encoder_rejects_non_positive_dims(kwargs: dict[str, int]) -> None:
    with pytest.raises(ValueError, match="positive"):
        MLPEncoder(**kwargs)


@pytest.mark.parametrize("kwargs", [{"latent_dim": 0}, {"hidden_dim": 0}, {"output_dim": -5}])
def test_mlp_decoder_rejects_non_positive_dims(kwargs: dict[str, int]) -> None:
    with pytest.raises(ValueError, match="positive"):
        MLPDecoder(**kwargs)
