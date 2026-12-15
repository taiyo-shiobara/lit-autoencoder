"""Small seeded fakes injected in place of MNIST in the tests."""

import lightning as pl
import torch
from torch.utils.data import DataLoader, TensorDataset

NUM_FAKE_IMAGES = 16


def make_fake_images(num_images: int = NUM_FAKE_IMAGES, seed: int = 0) -> torch.Tensor:
    """Return seeded uniform images of shape (num_images, 1, 28, 28), float32, in [0, 1)."""
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(num_images, 1, 28, 28, generator=generator)


def make_fake_loader(images: torch.Tensor, batch_size: int = 8) -> DataLoader[tuple[torch.Tensor, ...]]:
    """Return a loader of (image, label) pairs like MNIST, with every label 0."""
    labels = torch.zeros(images.size(0), dtype=torch.long)
    return DataLoader(TensorDataset(images, labels), batch_size=batch_size)


class FakeImageDataModule(pl.LightningDataModule):
    """Data module of seeded fake images, injected in place of MNISTDataModule in the tests."""

    def __init__(self, num_images: int = NUM_FAKE_IMAGES, batch_size: int = 8) -> None:
        super().__init__()
        self.images = make_fake_images(num_images)
        self.batch_size = batch_size

    def train_dataloader(self) -> DataLoader[tuple[torch.Tensor, ...]]:
        return make_fake_loader(self.images, self.batch_size)

    def val_dataloader(self) -> DataLoader[tuple[torch.Tensor, ...]]:
        return make_fake_loader(self.images, self.batch_size)

    def test_dataloader(self) -> DataLoader[tuple[torch.Tensor, ...]]:
        return make_fake_loader(self.images, self.batch_size)
