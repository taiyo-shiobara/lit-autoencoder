from pathlib import Path

import numpy as np
import pytest

from lit_autoencoder.data.splits import load_split, save_split, split_indices


def test_split_indices_sizes_match_hand_calculation() -> None:
    # 100 samples with val_fraction 0.2: int(100 * 0.2) = 20 validation, 80 training.
    train_indices, val_indices = split_indices(100, 0.2, np.random.default_rng(0))
    assert len(train_indices) == 80
    assert len(val_indices) == 20


def test_split_indices_are_disjoint_and_cover_all_samples() -> None:
    train_indices, val_indices = split_indices(50, 0.3, np.random.default_rng(0))
    assert set(train_indices).isdisjoint(val_indices)
    assert set(train_indices) | set(val_indices) == set(range(50))


def test_split_indices_are_reproducible_with_same_seed() -> None:
    first, _ = split_indices(100, 0.1, np.random.default_rng(123))
    second, _ = split_indices(100, 0.1, np.random.default_rng(123))
    np.testing.assert_array_equal(first, second)


def test_split_indices_differ_with_different_seeds() -> None:
    first, _ = split_indices(100, 0.1, np.random.default_rng(1))
    second, _ = split_indices(100, 0.1, np.random.default_rng(2))
    assert not np.array_equal(first, second)


@pytest.mark.parametrize("val_fraction", [0.0, 1.0, -0.1, 1.5])
def test_split_indices_rejects_fraction_outside_open_interval(val_fraction: float) -> None:
    with pytest.raises(ValueError, match="val_fraction"):
        split_indices(10, val_fraction, np.random.default_rng(0))


def test_split_indices_rejects_empty_validation_set() -> None:
    # int(5 * 0.1) = 0 validation samples.
    with pytest.raises(ValueError, match="empty"):
        split_indices(5, 0.1, np.random.default_rng(0))


def test_save_split_then_load_split_returns_same_indices(tmp_path: Path) -> None:
    train_indices, val_indices = split_indices(30, 0.2, np.random.default_rng(0))
    path = tmp_path / "nested" / "split.npz"
    save_split(path, train_indices, val_indices)
    loaded_train, loaded_val = load_split(path)
    np.testing.assert_array_equal(loaded_train, train_indices)
    np.testing.assert_array_equal(loaded_val, val_indices)
