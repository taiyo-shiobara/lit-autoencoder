"""Train, validate and test the autoencoder from a config."""

from lit_autoencoder.training.cli import RunDirCLI

if __name__ == "__main__":
    RunDirCLI(subclass_mode_model=True, subclass_mode_data=True)
