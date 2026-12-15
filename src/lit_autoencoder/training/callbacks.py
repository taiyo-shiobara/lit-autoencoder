"""Callbacks that record how a run was made."""

import json
import logging
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import lightning as pl
from lightning.pytorch.utilities import rank_zero_only

logger = logging.getLogger(__name__)


def read_git_commit() -> str | None:
    """Return the commit SHA of the working directory, or None outside a Git repository."""
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    return result.stdout.strip()


class RunManifestWriter(pl.Callback):
    """Write manifest.json (seed, command, commit, start time) into the run directory.

    LightningCLI already saves the resolved config.yaml; the manifest adds what the config
    does not hold: the command line and the commit of the code that ran.
    """

    @rank_zero_only
    def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Write the manifest once, before the first training step."""
        if trainer.log_dir is None:
            logger.warning("The trainer has no log_dir; manifest.json is not written.")
            return
        run_dir = Path(trainer.log_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            # seed_everything stores the seed in this variable; None if no seed was set.
            "seed": os.environ.get("PL_GLOBAL_SEED"),
            "command": sys.argv,
            "git_commit": read_git_commit(),
            "started_at": datetime.now(UTC).isoformat(),
        }
        manifest_path = run_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2))
        logger.info("Wrote the run manifest to %s", manifest_path)
