"""Train / validation split of the MNIST training set, saved as index files.

MNIST defines its training and test sets but no validation set, so the validation set is drawn
from the training set with a seeded generator and saved under data/splits/.
"""

from pathlib import Path

import numpy as np


def split_indices(
    num_samples: int, val_fraction: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Return the train and validation indices drawn with rng.

    Args:
        num_samples: Number of samples to split.
        val_fraction: Fraction of the samples that go to validation, in (0, 1).
        rng: Random number generator that draws the permutation.

    Returns:
        Train indices of shape (num_samples - num_val,), int64, and validation indices of
        shape (num_val,), int64, where num_val = int(num_samples * val_fraction).
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}.")
    num_val = int(num_samples * val_fraction)
    if num_val == 0 or num_val == num_samples:
        raise ValueError(
            f"Splitting {num_samples} samples with val_fraction {val_fraction} "
            "leaves the training or validation set empty."
        )
    permutation = rng.permutation(num_samples)
    return permutation[num_val:], permutation[:num_val]


def save_split(path: Path, train_indices: np.ndarray, val_indices: np.ndarray) -> None:
    """Save the train and validation indices to an .npz file, creating its directory.

    Args:
        path: Path of the .npz file.
        train_indices: Train indices of shape (N_train,), int64.
        val_indices: Validation indices of shape (N_val,), int64.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, train=train_indices, val=val_indices)


def load_split(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load the train and validation indices saved by save_split.

    Args:
        path: Path of the .npz file.

    Returns:
        Train indices of shape (N_train,), int64, and validation indices of shape (N_val,), int64.
    """
    with np.load(path) as split:
        return split["train"], split["val"]
