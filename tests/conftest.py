"""Fixtures shared by the tests. No test downloads MNIST: they use small seeded fake images."""

import pytest
import torch
from fakes import make_fake_images, make_fake_loader
from torch.utils.data import DataLoader


@pytest.fixture
def fake_images() -> torch.Tensor:
    return make_fake_images()


@pytest.fixture
def fake_loader(fake_images: torch.Tensor) -> DataLoader[tuple[torch.Tensor, ...]]:
    return make_fake_loader(fake_images)
