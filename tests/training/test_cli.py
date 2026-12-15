from pathlib import Path

import torch
import yaml
from fakes import FakeImageDataModule, make_fake_images

from lit_autoencoder.models.autoencoder import LitAutoEncoder
from lit_autoencoder.models.networks import MLPEncoder
from lit_autoencoder.training.cli import RunDirCLI, find_next_run_name


def test_find_next_run_name_starts_at_one(tmp_path: Path) -> None:
    assert find_next_run_name(tmp_path / "missing") == "run_001"


def test_find_next_run_name_adds_one_to_largest(tmp_path: Path) -> None:
    # run_001 and run_003 exist, so the next run is 3 + 1 = 4; a gap is not filled.
    for name in ["run_001", "run_003", "notes"]:
        (tmp_path / name).mkdir()
    assert find_next_run_name(tmp_path) == "run_004"


def write_config(path: Path, save_dir: Path, latent_dim: int) -> Path:
    """Write a fit config like configs/explore/ with a small CPU trainer."""
    mlp_dims = {"input_dim": 784, "hidden_dim": 8}
    config = {
        "seed_everything": 0,
        "trainer": {
            "accelerator": "cpu",
            "max_steps": 2,
            "limit_val_batches": 1,
            "enable_progress_bar": False,
            "logger": {
                "class_path": "lightning.pytorch.loggers.CSVLogger",
                "init_args": {"save_dir": str(save_dir), "name": "mlp_autoencoder"},
            },
        },
        "model": {
            "class_path": "lit_autoencoder.models.autoencoder.LitAutoEncoder",
            "init_args": {
                "encoder": {
                    "class_path": "lit_autoencoder.models.networks.MLPEncoder",
                    "init_args": {**mlp_dims, "latent_dim": latent_dim},
                },
                "decoder": {
                    "class_path": "lit_autoencoder.models.networks.MLPDecoder",
                    "init_args": {
                        "latent_dim": latent_dim,
                        "hidden_dim": 8,
                        "output_dim": 784,
                    },
                },
                "optimizer": {"class_path": "torch.optim.Adam", "init_args": {"lr": 1.0e-2}},
            },
        },
    }
    path.write_text(yaml.safe_dump(config))
    return path


def run_fit(config_path: Path) -> None:
    RunDirCLI(
        subclass_mode_model=True,
        datamodule_class=FakeImageDataModule,
        args=["fit", "--config", str(config_path)],
    )


def test_run_dir_cli_saves_each_run_in_next_run_directory(tmp_path: Path) -> None:
    config_path = write_config(tmp_path / "default.yaml", tmp_path / "outputs", latent_dim=4)
    run_fit(config_path)
    run_fit(config_path)
    parent = tmp_path / "outputs" / "mlp_autoencoder"
    assert sorted(p.name for p in parent.iterdir()) == ["run_001", "run_002"]
    assert (parent / "run_001" / "config.yaml").exists()
    assert (parent / "run_001" / "metrics.csv").exists()


def test_checkpoint_of_cli_run_loads_without_passing_modules(tmp_path: Path) -> None:
    # The tutorial had to rebuild encoder and decoder and pass them to load_from_checkpoint.
    config_path = write_config(tmp_path / "default.yaml", tmp_path / "outputs", latent_dim=4)
    run_fit(config_path)
    checkpoints = list((tmp_path / "outputs" / "mlp_autoencoder" / "run_001").rglob("*.ckpt"))
    assert len(checkpoints) == 1

    model = LitAutoEncoder.load_from_checkpoint(checkpoints[0], map_location="cpu")
    assert isinstance(model.encoder, MLPEncoder)
    assert model.encoder.latent_dim == 4
    with torch.no_grad():
        assert model(make_fake_images(2)).shape == (2, 4)
