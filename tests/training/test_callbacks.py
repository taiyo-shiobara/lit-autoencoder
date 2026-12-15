import json
from pathlib import Path

import lightning as pl
import pytest
from fakes import FakeImageDataModule
from lightning.pytorch.loggers import CSVLogger

from lit_autoencoder.models.autoencoder import LitAutoEncoder
from lit_autoencoder.models.networks import MLPDecoder, MLPEncoder
from lit_autoencoder.training.callbacks import RunManifestWriter


def fit_with_manifest(log_dir: Path) -> Path:
    """Fit one step with RunManifestWriter and return the run directory."""
    pl.seed_everything(7)
    trainer = pl.Trainer(
        accelerator="cpu",
        max_steps=1,
        limit_val_batches=1,
        logger=CSVLogger(save_dir=log_dir, name="mlp_autoencoder", version="run_001"),
        callbacks=[RunManifestWriter()],
        enable_checkpointing=False,
        enable_progress_bar=False,
    )
    model = LitAutoEncoder(encoder=MLPEncoder(), decoder=MLPDecoder())
    trainer.fit(model, datamodule=FakeImageDataModule())
    return log_dir / "mlp_autoencoder" / "run_001"


def test_run_manifest_writer_records_seed_and_command(tmp_path: Path) -> None:
    run_dir = fit_with_manifest(tmp_path)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["seed"] == "7"
    assert isinstance(manifest["command"], list)
    assert "git_commit" in manifest
    assert "started_at" in manifest


def test_run_manifest_writer_records_no_commit_outside_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    run_dir = fit_with_manifest(tmp_path)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["git_commit"] is None
