from pathlib import Path

import pytest

from lit_autoencoder.data.mnist import MNISTDataModule


def test_mnist_data_module_defaults_to_project_data_dir() -> None:
    # The tutorial wrote MNIST to os.getcwd(); the data now lives under data/ of the project.
    data_module = MNISTDataModule()
    assert data_module.raw_dir == Path("data/raw")
    assert data_module.splits_path.parent == Path("data/splits")


def test_mnist_data_module_default_batch_size_is_not_tutorial_one() -> None:
    # The tutorial left DataLoader at its default batch_size=1.
    assert MNISTDataModule().batch_size > 1


@pytest.mark.parametrize("batch_size", [0, -1])
def test_mnist_data_module_rejects_non_positive_batch_size(batch_size: int) -> None:
    with pytest.raises(ValueError, match="batch_size"):
        MNISTDataModule(batch_size=batch_size)


def test_mnist_data_module_setup_without_data_names_build_script(tmp_path: Path) -> None:
    data_module = MNISTDataModule(raw_dir=tmp_path / "raw", splits_path=tmp_path / "split.npz")
    with pytest.raises(FileNotFoundError, match=r"build_all\.sh"):
        data_module.setup("fit")


def test_mnist_data_module_loader_before_setup_raises() -> None:
    with pytest.raises(RuntimeError, match="setup"):
        MNISTDataModule().train_dataloader()
