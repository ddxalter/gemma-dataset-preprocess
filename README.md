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
- **Human Handcrafted Example 作成ブラウザツール (`handcraft`)**:
  - データセット（`openai/gsm8k` / `databricks/databricks-dolly-15k` / ローカル `.jsonl`）から複数例をピックアップし、**左に原文・右に改変エディタ**を並べて作成
  - **ID 指定**（整数 ID・範囲 `0-4`・`record_id`）に加え、**Seed 値保存付きランダム ID 発行**（`sparse_fisher_yates_v1`）でサンプル抽出の完全な再現性を確保
  - 各カード・未入力一括の **Gemma 4 簡易翻訳ボタン**（`e2b` / `e4b` 切替・遅延ロード・メモリ解放対応）とリアルタイム品質チェック
  - **Submit** でバッチ JSON・`handcrafted.jsonl`・`sessions.jsonl`（Seed 履歴）を保存し、保存履歴から再読込・同一 Seed 再抽出が可能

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

組み込みスタイルは `casual_ja`（[notes/style_example.md](notes/style_example.md) 準拠）と `polite_ja` があります。独自の文体を試す場合は [configs/styles/example_custom.yaml](configs/styles/example_custom.yaml) をコピーして編集し、`--style` にパスを渡します。

```bash
uv run gemma-preprocess run -c configs/gsm8k_casual.yaml --style configs/styles/example_custom.yaml --limit 10
```

### 6. Human Handcrafted Example 作成ツール（ブラウザ UI）

プロンプト調整用の few-shot 例やゴールドサンプルを人間が作成するためのローカルブラウザツールを起動できます。

```bash
# デフォルト起動（http://127.0.0.1:8765 を自動で開きます）
uv run gemma-preprocess handcraft

# 出力先・モデル・ポートを指定して起動
uv run gemma-preprocess handcraft --port 8765 --model e2b --style casual_ja --output-dir outputs/handcrafted
```

主なワークフロー:
1. **データセット選択**: `openai/gsm8k`（`main` / `socratic`、`train` / `test`）、`databricks/databricks-dolly-15k`（カテゴリ絞り込み可）、またはローカル `.jsonl` を選択します。
2. **サンプル抽出**:
   - **ランダム ID 発行**: `Seed値` と `件数` を指定して「ランダムID発行して読込」を押すと、決定論的アルゴリズム（`sparse_fisher_yates_v1`）で複数例を抽出します。同じ条件・同じ Seed 値なら何度でも同一 ID 列が再現されます。
   - **ID 指定**: `0, 5, 42` / `0-4` / `gsm8k:main:train:000042` のように直接指定してピックアップできます。
3. **左右対比編集 & Gemma 簡易翻訳**: バッチ全体の説明・方針 (`Description`) と各サンプルごとのメモを記入でき、左側に原文、右側に改変エディタが並びます。各カードの「Gemma簡易翻訳」または「未入力を一括翻訳」で Gemma 4（E2B / E4B）の下書きを生成し、手作業で文体を磨けます（モデルは初回翻訳時に遅延ロードされ、ヘッダーの「メモリ解放」でいつでも解放できます）。
4. **Submit（保存）**: 「Submit（保存）」を押すと、全体 `description`・Seed 値・抽出モード・ID 一覧とともに以下が保存されます。
   - `<output-dir>/batches/<submission_id>_<batch_name>.json`（再現性メタデータ付きバッチ JSON）
   - `<output-dir>/handcrafted.jsonl`（全提出サンプルの追記 JSONL）
   - `<output-dir>/sessions.jsonl`（提出履歴ログ・UI の「保存履歴」から再読込や「同じSeedで再抽出」が可能）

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
│   ├── cli.py          # Typer CLI (run / retry-failed / inspect / export / stats / list-presets / handcraft)
│   ├── datasets.py     # GSM8K / Dolly-15k / ローカルJSONLローダー
│   ├── engine.py       # MLX (mlx-lm) 推論エンジン・テスト用モックエンジン
│   ├── exporter.py     # JSONL / Parquet エクスポーター
│   ├── handcraft.py    # Handcrafted Example の抽出(Seed再現)・簡易翻訳・保存サービス
│   ├── models.py       # Pydantic スキーマ・プリセット定義
│   ├── parser.py       # 思考ブロック除去・XMLタグパーサー
│   ├── prompts.py      # プロンプト・文体プリセット管理
│   ├── runner.py       # チェックポイント・リトライ付きバッチランナー
│   ├── validators.py   # 品質・整合性バリデータ
│   ├── web_server.py   # Handcraft Studio 用ローカル HTTP サーバー & JSON API
│   └── web/            # ブラウザ UI (index.html / styles.css / app.js)
└── tests/
    ├── test_datasets_and_parser.py
    ├── test_handcraft_and_server.py
    └── test_runner_and_exporter.py
```

## 開発・テスト

```bash
uv run ruff check src tests
uv run pytest
```
