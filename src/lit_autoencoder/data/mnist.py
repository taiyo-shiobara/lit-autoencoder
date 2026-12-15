"""Download and loading of MNIST.

The tutorial downloaded MNIST to ``os.getcwd()`` inside the training script and loaded it with
``DataLoader(dataset)``, whose default batch size is 1. Here the download is an explicit step
(scripts/data/download_mnist.py), the data lives under data/ of the project, and the batch size,
the workers and the validation split are arguments.
"""

from pathlib import Path

import lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor

from lit_autoencoder.data.splits import load_split

MNIST_NUM_TRAIN_SAMPLES = 60_000
DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_SPLITS_PATH = Path("data/splits/mnist_val0.1_seed0.npz")

ImageDataset = Dataset[tuple[torch.Tensor, int]]


def download_mnist(raw_dir: Path = DEFAULT_RAW_DIR) -> None:
    """Download the MNIST training and test sets into raw_dir/MNIST.

    Args:
        raw_dir: Directory that receives the MNIST directory.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    for is_train in (True, False):
        MNIST(raw_dir, train=is_train, download=True)


class MNISTDataModule(pl.LightningDataModule):
    """Loaders of the MNIST training, validation and test sets.

    Images are float32 tensors of shape (1, 28, 28) in [0, 1].

    Args:
        raw_dir: Directory holding the MNIST directory written by download_mnist.
        splits_path: .npz file of the train / validation indices written by scripts/data/make_splits.py.
        batch_size: Number of images in one batch.
        num_workers: Number of DataLoader worker processes.
    """

    def __init__(
        self,
        raw_dir: Path = DEFAULT_RAW_DIR,
        splits_path: Path = DEFAULT_SPLITS_PATH,
        batch_size: int = 64,
        num_workers: int = 0,
    ) -> None:
        super().__init__()
        if batch_size <= 0:
            raise ValueError(f"batch_size must be a positive integer, got {batch_size}.")
        self.raw_dir = Path(raw_dir)
        self.splits_path = Path(splits_path)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.train_dataset: ImageDataset | None = None
        self.val_dataset: ImageDataset | None = None
        self.test_dataset: ImageDataset | None = None

    def _check_data_exists(self) -> None:
        """Raise FileNotFoundError naming the build script if the data has not been built."""
        missing_paths = [p for p in (self.raw_dir / "MNIST", self.splits_path) if not p.exists()]
        if missing_paths:
            raise FileNotFoundError(
                f"Missing {[str(p) for p in missing_paths]}. "
                "Build the data with `bash scripts/data/build_all.sh` first."
            )

    def setup(self, stage: str) -> None:
        """Build the datasets that stage needs from the downloaded files and the saved split."""
        self._check_data_exists()
        if stage in ("fit", "validate") and self.train_dataset is None:
            train_indices, val_indices = load_split(self.splits_path)
            full_train = MNIST(self.raw_dir, train=True, transform=ToTensor())
            self.train_dataset = Subset(full_train, train_indices.tolist())
            self.val_dataset = Subset(full_train, val_indices.tolist())
        if stage == "test" and self.test_dataset is None:
            self.test_dataset = MNIST(self.raw_dir, train=False, transform=ToTensor())

    def _build_loader(
        self, dataset: ImageDataset | None, should_shuffle: bool
    ) -> DataLoader[tuple[torch.Tensor, int]]:
        if dataset is None:
            raise RuntimeError("Call setup() before asking for a DataLoader.")
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=should_shuffle,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
        )

    def train_dataloader(self) -> DataLoader[tuple[torch.Tensor, int]]:
        """Return the shuffled loader of the training set."""
        return self._build_loader(self.train_dataset, should_shuffle=True)

    def val_dataloader(self) -> DataLoader[tuple[torch.Tensor, int]]:
        """Return the loader of the validation set."""
        return self._build_loader(self.val_dataset, should_shuffle=False)

    def test_dataloader(self) -> DataLoader[tuple[torch.Tensor, int]]:
        """Return the loader of the test set."""
        return self._build_loader(self.test_dataset, should_shuffle=False)
