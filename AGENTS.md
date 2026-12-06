# Gemma Dataset Preprocess

ローカルで行う実験的なプロジェクトです。
Gemma4を使って既存データセットを言語を翻訳し文体スタイルを調整したデータセットを作るための実験や推論の基盤を整備します。

python環境はuvを利用します。

使用モデルはMLX-Community版のE2BまたはE4Bです。
プロトタイピングや単純なデバッグではE2Bを使います。プロンプトの微調整や本番実行の段階になればE4Bを試します。
- mlx-community/gemma-4-e2b-it-4bit
- mlx-community/gemma-4-e4b-it-4bit

対象データセット
- openai/gsm8k
- databricks/databricks-dolly-15k

実行環境
- macOS / Apple Silicon
- Unified Memory: 16GB
