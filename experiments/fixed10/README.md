# 固定長10判断の逆方向ワールドモデル

E1M1〜E1M9のhuman-playでエンコーダーから共同学習したモデル。画面4枚と直前の操作を512次元に符号化し、10判断先の目標から9中間潜在を逆再帰で生成する。各候補の40 ticcmdを順方向に展開し、目標に最も近いと予測した列を選ぶ。構造・訓練損失・MAP01との差分は [仕様書](SPEC.md)、保留54地点の記録は [evaluation.json](reference/evaluation.json)、温度と候補数の比較は [summary.json](reference/summary.json) にある。

## RGBDM版の逆方向Transformer

履歴の重なりを学習するモデルと、予測した9状態から開始潜在を復元するモデルを収録した。3モデルの層構成、損失の重み、保存重みの使い方、同一54地点での候補生成・選択の比較は [移植用仕様と評価](TRANSFER.md) にまとめた。

## RGB版の保存重みでの推論

以下はLinux、Python 3.12でリポジトリをcloneした後のコマンド。GPU学習にはCUDA対応のPyTorchを使う。視覚エンコーダーは同じリポジトリの `model/encoder.py` を使用する。

```bash
cd experiments/fixed10
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python smoke.py
```

同梱の `weights/e1_best.pt` はseed 17、20,000更新のうち検証損失で選んだ19,250更新時点の重み。CPUスモークテストは合成入力から8候補を生成する。実入力では `smoke.py` のrgbの先頭4枚を現在履歴、末尾4枚を目標履歴に置き換え、actionsの先頭4組に各現在画像の直前4 ticcmdを入れる。未来の操作はゼロでよい。コマンドは候補×10判断×4 tic×4フィールド、コストは候補ごとの潜在MSE。

## データと実ゲーム評価の準備

元実験ディレクトリ `atomic-task/experiments/vizdoom_freedoom2_map01/` から、以下をこのREADMEと同じディレクトリに対応する相対配置でコピーするか、手元の資産で用意する。Gitには学習データ、デモzip、ゲームWAD、DSDAバイナリを含めていない。

| 用途 | 必要ファイル |
|---|---|
| 画像・操作の学習入力および評価入力 | `data/uvmax_lower_96/` 全体。index.json、segments以下のRGB JPEGバンク・timing、native以下のticcmd。分割の記録は `reference/manifest.json` |
| デモ再生と開始状態の復元 | `data/dsda_human_multimap/` の training_uv_max.jsonl、commands.jsonl、videos.jsonl、commands.jsonlのarchive欄が参照するzip、tools/usrのDSDAリソース・ライブラリ |
| ゲーム資産 | `data/e1m1_assets/doom1.wad` と `E1M1.wad`。収録時と同じハッシュを再生時に照合 |
| 実行環境 | PATH上のffmpeg、DSDA-Doom 0.27.5のendpointプローブ。元ホストとABIが一致する場合は `runs/uvmax_idm4_s17/endpoint/dsda-probe` を `tools/dsda-probe` にコピー |

プローブを対象ホストでリンクする場合はDSDA-Doom 0.27.5のビルド済みCMakeディレクトリ（Unix Makefiles）を指定する。

```bash
mkdir -p tools
python uvmax_build_endpoint_probe.py /path/to/dsda-build tools/dsda-probe
```

保存重みで54地点を再評価し、同じ候補群を32本に拡張するコマンド。実行結果は独立した出力ディレクトリに保存する。

```bash
export E1_FIXED10_OUT="$PWD/runs/replay"
mkdir -p "$E1_FIXED10_OUT"
cp weights/e1_best.pt "$E1_FIXED10_OUT/policy.pt"
cp reference/manifest.json "$E1_FIXED10_OUT/manifest.json"
python e1_fixed10_eval.py
python e1_fixed10_sampling.py
```

## ランダム初期値からの学習

上記データとプローブを準備し、systemdユーザーサービスが利用できるLinuxホストのGPU 0で実行する。MLflowサーバーを同ホストの127.0.0.1:5000で起動しておく。監視サービスは使用中のPython環境で学習を起動し、15分ごとに進捗を確認する。

```bash
unset E1_FIXED10_OUT
python e1_fixed10_watch.py install
```

進捗・再開点・MLflow run IDは `runs/e1_fixed10_scratch_s17/` に保存する。20,000更新後に選択重みで実ゲーム評価を実行する。手元の評価データと比較できる元実験の実測値は、8候補のいずれかが到達7/54、順方向モデルが選んだ候補が到達2/54。元の実行はPyTorch 2.11.0+cu128、NumPy 2.5.5、OpenCV 5.1.0、MLflow 3.14.0。
