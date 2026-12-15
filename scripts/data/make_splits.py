"""Write the train / validation index file of the MNIST training set for one seed."""

from pathlib import Path

import numpy as np
from jsonargparse import CLI

from lit_autoencoder.data.splits import save_split, split_indices


def main(num_samples: int, val_fraction: float, seed: int, splits_path: Path) -> None:
    """Draw the split with the seed and save it to splits_path.

    Args:
        num_samples: Number of samples of the MNIST training set.
        val_fraction: Fraction of the training set that goes to validation.
        seed: Seed of the generator that draws the split.
        splits_path: Path of the .npz file to write.
    """
    train_indices, val_indices = split_indices(num_samples, val_fraction, np.random.default_rng(seed))
    save_split(splits_path, train_indices, val_indices)


if __name__ == "__main__":
    CLI(main)
