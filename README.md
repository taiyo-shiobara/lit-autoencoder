# lit-autoencoder

PyTorch Lightning の公式チュートリアル「Lightning in 15 minutes」の MNIST オートエンコーダを、
人工知能応用特論Ⅰで学んだこと（uv でのパッケージ管理、型ヒント、pytest、Dev Container、実験管理）を使って
書き直したリポジトリです。

- 変更元: <https://lightning.ai/docs/pytorch/stable/starter/introduction.html>
  （「2: Define a LightningModule」から「5: Use the model」までのコード）

## 変更元からの主な変更点

| 変更元の問題 | このリポジトリでの対応 |
|---|---|
| 依存ライブラリの版が固定されていない（`pip install lightning` のみ） | uv で管理し、`pyproject.toml`・`uv.lock`・`.python-version` を Git に入れた |
| 型ヒントと docstring がない | すべての関数に型ヒントと Google スタイルの docstring（テンソルの形と dtype 付き）を付け、Ruff の `ANN` 規則で検査する |
| テストがない | pytest のテストを `tests/` に置いた（`src/` と同じ構成。MNIST をダウンロードせず数秒で終わる） |
| encoder / decoder がグローバル変数で、大きさを変えるにはコードの書き換えが必要 | `MLPEncoder` / `MLPDecoder` クラスにし、config の `class_path` で選んでモデルに注入する |
| ハイパーパラメータがコードに直書き | `LightningCLI` で `configs/` の YAML から読み込む。1 回だけ変える値は `--model.init_args.optimizer.init_args.lr=...` で上書きできる |
| `DataLoader(dataset)` のバッチサイズが既定値の 1 のまま | `MNISTDataModule` の引数にし、既定値を 64 にした |
| `MNIST(os.getcwd(), download=True)` で、実行した場所にデータが落ちる | データの取得は `scripts/data/build_all.sh` で明示的に行い、`data/raw/` に置く |
| 検証・テスト用のデータがない | 訓練データの 10% をシード固定で検証用に分け、分割の index を `data/splits/` に保存する。テストデータで最終評価する |
| 乱数シードを固定していない | `seed_everything` と `deterministic: true` を config に書く |
| `load_from_checkpoint` に encoder / decoder を作り直して渡す必要がある | `LightningCLI` が注入したモジュールの設定をチェックポイントに保存するので、パスだけで読み込める |
| 推論コードで `torch` を import していない | `scripts/evaluation/embed_images.py` にまとめた |
| 出力が `lightning_logs/version_<n>/` に溜まり、どの設定の結果かわからない | `outputs/explore/<実験 ID>/<手法名>/run_<連番>/` に、解決済みの `config.yaml`・`metrics.csv`・チェックポイント・`manifest.json`（シード・コマンド・コミット）を保存する |

## ディレクトリ構成

```
configs/
├── data/mnist/                 # config of the data download and split
└── explore/EXP-20261215-01/    # training configs (default.yaml and the latent16.yaml difference)
scripts/
├── data/                       # build_all.sh, download_mnist.py, make_splits.py
├── training/train_autoencoder.py
└── evaluation/embed_images.py
src/lit_autoencoder/
├── data/                       # MNISTDataModule, train / validation split
├── models/                     # MLPEncoder, MLPDecoder, LitAutoEncoder
├── training/                   # RunDirCLI, RunManifestWriter
└── evaluation/                 # embed_images
tests/                          # same layout as src/lit_autoencoder/
docs/experiments/               # experiment notes
```

## 環境構築

[uv](https://docs.astral.sh/uv/) を入れたうえで、次を実行します。
VS Code の Dev Container（`.devcontainer/`）で開くと、`uv sync` まで自動で実行されます。

```bash
uv sync
```

## 使い方

### データの準備

```bash
bash scripts/data/build_all.sh
```

MNIST を `data/raw/` にダウンロードし、検証用の分割を `data/splits/mnist_val0.1_seed0.npz` に保存します。
データを共有ストレージに置いている場合は、ダウンロードの代わりにシンボリックリンクを張ってから分割を作ります。

```bash
mkdir -p data && ln -s /path/to/shared/raw ./data/raw
uv run python scripts/data/make_splits.py --config configs/data/mnist/splits.yaml
```

### 学習とテスト

```bash
uv run python scripts/training/train_autoencoder.py fit \
  --config configs/explore/EXP-20261215-01/default.yaml

# Evaluate the best checkpoint of that run on the test set.
uv run python scripts/training/train_autoencoder.py test \
  --config configs/explore/EXP-20261215-01/default.yaml \
  --ckpt_path outputs/explore/EXP-20261215-01/mlp_autoencoder/run_001/checkpoints/<file>.ckpt

# Latent dimension 16: the second config overrides the first.
uv run python scripts/training/train_autoencoder.py fit \
  --config configs/explore/EXP-20261215-01/default.yaml \
  --config configs/explore/EXP-20261215-01/latent16.yaml
```

### 学習済みモデルで画像を埋め込む

```bash
uv run python scripts/evaluation/embed_images.py \
  --checkpoint_path outputs/explore/EXP-20261215-01/mlp_autoencoder/run_001/checkpoints/<file>.ckpt
```

## テストと静的検査

```bash
uv run pytest
uv run ruff format --check .
uv run ruff check .
uv run mypy src scripts
```
