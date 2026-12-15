"""LightningCLI that saves each run in its own run_<NNN> directory."""

from pathlib import Path

from lightning.pytorch.cli import LightningCLI


def find_next_run_name(parent: Path) -> str:
    """Return the next unused run_<NNN> name under parent.

    Args:
        parent: Directory holding the run directories; it may not exist yet.

    Returns:
        run_<NNN>, where NNN is one more than the largest existing number, or 001.
    """
    numbers = [int(p.name.removeprefix("run_")) for p in parent.glob("run_[0-9][0-9][0-9]")]
    return f"run_{max(numbers, default=0) + 1:03d}"


class RunDirCLI(LightningCLI):
    """LightningCLI that names the CSVLogger version run_<NNN>.

    The run directory is <save_dir>/<name>/run_<NNN>/, and LightningCLI saves the resolved
    config.yaml there, next to metrics.csv and the checkpoints.
    """

    def before_instantiate_classes(self) -> None:
        """Set the CSVLogger version to the next run name, alone or in a list of loggers."""
        loggers = self.config[self.subcommand].trainer.logger
        if not isinstance(loggers, list):
            loggers = [loggers]
        csv_logger = next(
            (lg for lg in loggers if str(lg.get("class_path", "")).endswith(".CSVLogger")), None
        )
        if csv_logger is None:
            raise ValueError("RunDirCLI needs a CSVLogger in trainer.logger to name the run.")
        parent = Path(csv_logger.init_args.save_dir) / csv_logger.init_args.name
        csv_logger.init_args.version = find_next_run_name(parent)
