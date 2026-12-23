# 比較分析の再計算

[実験README](../README.md)の環境を作り、親ディレクトリで実行する。

- `./analyze.sh` は保存済みの地点別診断と実ゲーム結果を読み、元候補の順位・CEM各反復・選択則・マップ別成績・対応比較と図を再計算する。出力先は `runs/analysis/`。
- `./analyze.sh full` は追加で各モデルの診断、目標の差し替え、LeWAMの改善前後32候補、対照操作などをCPUで再生成・再生する。事前に `python prepare.py eval`、`python prepare.py commands`（ランダム対照用に訓練デモも取得）、`python -m experiments.doom_baselines.vjepa data/vjepa.pt` を実行する。計時値は環境に依存する。
- [原レポート](REPORT.md)のInJEPAは途中時点の54地点、潜在診断は共通9地点。完了後の主結果は[最終表](../reference/RESULTS.md)で参照できる。本文は当時の解釈を残し、スクリプトで書き換えない。
