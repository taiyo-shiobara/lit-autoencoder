#!/usr/bin/env bash
# Rebuild data/ from nothing: download MNIST, then write the validation split.
set -euo pipefail
cd "$(dirname "$0")/../.."
uv run python scripts/data/download_mnist.py --config configs/data/mnist/download.yaml
uv run python scripts/data/make_splits.py --config configs/data/mnist/splits.yaml
