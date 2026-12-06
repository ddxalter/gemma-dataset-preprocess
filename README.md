# Gemma Dataset Preprocess

Apple Silicon（MLX）上の Gemma 4 を使って、英語データセットを日本語へ翻訳しつつ指定した文体スタイルへ変換するための実験・一括実行基盤です。

## 主な機能

- **対象データセット対応**:
  - `openai/gsm8k`（`main` / `socratic`、`train` / `test`）
  - `databricks/databricks-dolly-15k`（`train`、カテゴリ絞り込み可）
  - ローカル `.jsonl` ファイル（GSM8K / Dolly 形式）
- **Gemma 4 (MLX) 高速バッチ推論**:
  - `mlx-lm` の `gemma4` ローダーによりテキスト推論のみを読み込み（Vision / Audio Tower をスキップして 16GB Unified Memory を節約）
  - `batch_generate` による並列バッチ生成、`enable_thinking=False` のデフォルト無効化、定期的な `mx.clear_cache()`
  - モデルエイリアス対応: `e2b`（プロトタイピング・デバッグ用） / `e4b`（プロンプト調整・本番実行用）
- **中断・再開できる一括実行**:
  - チャンクごとに `results.jsonl` / `errors.jsonl` へ逐次フラッシュ、`--resume` で処理済みレコードを自動スキップ
  - `Ctrl+C` 中断時も進捗と `run_meta.json` を安全に保存
- **品質バリデーション＆自動リトライ**:
  - 必須タグ欠落、日本語未翻訳、GSM8K の `<<...>>` 計算タグ残存・最終答え `#### <数値>` 不一致、他言語文字の誤混入を自動検知
  - 失敗時はエラー内容をフィードバックして自動リトライし、それでも失敗したレコードは `errors.jsonl` へ分離（後から `retry-failed` で再実行可能）
- **確認・エクスポート**:
  - `inspect` で原文と翻訳結果を並べて確認、`export` で重複排除済みのクリーンな JSONL / Parquet を出力

## セットアップ

Python 環境は `uv` を利用します（Python 3.13 推奨）。

```bash
uv sync
```

利用可能なプリセットを確認:

```bash
uv run gemma-preprocess list-presets
```

## 使い方

### 1. スモークテスト・プロトタイピング（E2B）

まずは少数件で動作確認と出力スタイル確認を行います。

```bash
# GSM8K（先頭 16 件）
uv run gemma-preprocess run -c configs/gsm8k_casual.yaml --limit 16 --output-dir outputs/dev_gsm8k_e2b

# Dolly-15k（先頭 16 件）
uv run gemma-preprocess run -c configs/dolly15k_casual.yaml --limit 16 --output-dir outputs/dev_dolly15k_e2b

# 出力を原文と並べて確認
uv run gemma-preprocess inspect outputs/dev_gsm8k_e2b --limit 5
```

### 2. 全件の一括実行（E2B / E4B）

プロンプト調整や本番の一括実行では `--model e4b` を指定します。途中で中断しても、同じコマンドを再実行すれば `--resume`（デフォルト有効）により未処理分から再開します。

```bash
# openai/gsm8k (train: 7,473件) を E4B で一括実行
uv run gemma-preprocess run -c configs/gsm8k_casual.yaml --model e4b --output-dir outputs/gsm8k_train_e4b

# openai/gsm8k (test: 1,319件) を E4B で一括実行
uv run gemma-preprocess run -c configs/gsm8k_casual.yaml --split test --model e4b --output-dir outputs/gsm8k_test_e4b

# databricks/databricks-dolly-15k (train: 15,011件) を E4B で一括実行
uv run gemma-preprocess run -c configs/dolly15k_casual.yaml --model e4b --output-dir outputs/dolly15k_train_e4b
```

> **16GB Unified Memory での調整の目安**:
> - `e2b` 実測: `batch_size=4` でピークメモリ約 3.4〜3.5 GB、約 0.6〜0.7 rec/s（8件スモーク時）。メモリに余裕があるため `e2b` では `--batch-size 8` 程度まで上げられます。
> - `e4b` で長いコンテキストが多い Dolly-15k を回す際、メモリ使用量が高い場合は `--batch-size 2`（または `1`）へ下げて実行してください。

### 3. 失敗レコードのみ再実行

```bash
uv run gemma-preprocess inspect outputs/gsm8k_train_e4b --errors --limit 5
uv run gemma-preprocess retry-failed outputs/gsm8k_train_e4b --model e4b --batch-size 2
```

### 4. クリーンなデータセットとしてエクスポート

```bash
# Parquet 形式（Hugging Face datasets 等でそのまま読み込み可能）
uv run gemma-preprocess export outputs/gsm8k_train_e4b outputs/gsm8k_ja_casual_train.parquet

# 原文カラム付きの JSONL 形式
uv run gemma-preprocess export outputs/dolly15k_train_e4b outputs/dolly15k_ja_casual.jsonl --include-source
```

### 5. 文体スタイルのカスタマイズ

組み込みスタイルは `casual_ja`（[style_example.md](style_example.md) 準拠）と `polite_ja` があります。独自の文体を試す場合は [configs/styles/example_custom.yaml](configs/styles/example_custom.yaml) をコピーして編集し、`--style` にパスを渡します。

```bash
uv run gemma-preprocess run -c configs/gsm8k_casual.yaml --style configs/styles/example_custom.yaml --limit 10
```

## ディレクトリ構成

```text
├── AGENTS.md
├── style_example.md
├── pyproject.toml
├── configs/
│   ├── gsm8k_casual.yaml
│   ├── dolly15k_casual.yaml
│   └── styles/example_custom.yaml
├── src/gemma_dataset_preprocess/
│   ├── cli.py          # Typer CLI (run / retry-failed / inspect / export / stats / list-presets)
│   ├── datasets.py     # GSM8K / Dolly-15k / ローカルJSONLローダー
│   ├── engine.py       # MLX (mlx-lm) 推論エンジン・テスト用モックエンジン
│   ├── exporter.py     # JSONL / Parquet エクスポーター
│   ├── models.py       # Pydantic スキーマ・プリセット定義
│   ├── parser.py       # 思考ブロック除去・XMLタグパーサー
│   ├── prompts.py      # プロンプト・文体プリセット管理
│   ├── runner.py       # チェックポイント・リトライ付きバッチランナー
│   └── validators.py   # 品質・整合性バリデータ
└── tests/
    ├── test_datasets_and_parser.py
    └── test_runner_and_exporter.py
```

## 開発・テスト

```bash
uv run ruff check src tests
uv run pytest
```
