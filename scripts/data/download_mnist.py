"""Download MNIST into the directory given by the config."""

from jsonargparse import CLI

from lit_autoencoder.data.mnist import download_mnist

if __name__ == "__main__":
    CLI(download_mnist)
