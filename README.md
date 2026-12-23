# Doom E1　先行研究4手法と逆方向WMの比較

[再現手順と全10条件](experiments/doom_e1/README.md) · [最終結果](experiments/doom_e1/reference/RESULTS.md) · [詳細分析](experiments/doom_e1/comparison_analysis/REPORT.md)

固定90地点、各4,096候補。推論用重み、選択スコア、候補操作列、実ゲームの成否、データ再生成と学習のコードを収録。clone後、Python 3.12とvenvがあれば次のコマンドで全成績を再集計できます。

```bash
cd experiments/doom_e1
./setup.sh offline
```

![Doom E1の候補生成・選択の比較](experiments/doom_e1/comparison_analysis/comparison.png)

目標入力と更新数は条件により異なります。図は主な20,000更新の条件を示します。InJEPAの1,000更新と継続学習の50,000更新は最終結果に収録しています。

---

> Doom E1 最新の学習済みモデル2種は [C4ベースライン](experiments/doom_c4/README.md) を参照してください。

# SuperTuxKart 逆方向再帰ワールドモデル

Lighthouse の教師走行を収録し、196×196 の RGB・深度画像から幅512の7段逆方向再帰WMと操作ヘッドを同時学習する実験です。現行の実験を会話で「192×192」と呼ぶ場合も、この196×196の設定を使います。

## 新しいサーバーで起動する

clone したディレクトリを Codex で開き、「今の192×192の学習を回して」と指示してください。シェルからは次の1コマンドです。

```bash
./scripts/run-current.sh
```

初回は2つの仮想環境とゲーム資産を用意し、教師データを収録・照合してから学習を開始します。既定の出力先は `runs/solo196_width512/` です。同じ出力先でもう一度起動すると、完了した走行を再利用し、学習は最後に保存した更新から再開します。移植元サーバーのデータや重みの転送は不要です。

### 実行環境

- Linux x86_64、glibc 2.34 以上、venv が使える CPython 3.12、Bash と `flock`。Python を明示する場合は `PYTHON312=/path/to/python3.12` を指定します。
- 既定の学習には CUDA 12.8 版 PyTorch が動き、bfloat16 に対応する NVIDIA GPU を使います。元の環境は RTX 5090、Python 3.12.3、PyTorch 2.11.0+cu128 です。196版を動かしたプロセスの常駐メモリは約16 GiBでした。評価を並列化する分のホストメモリも確保します。
- ゲームにはヘッドレス描画が動く Mesa/EGL と PySuperTuxKart2 0.7.4 を使います。録画には FFmpeg を使い、ゲーム環境に `imageio-ffmpeg` もインストールします。初回はパッケージとゲーム資産を取得するネットワーク接続が必要です。ゲーム資産は圧縮時約726 MBで、保存先は `STK_CACHE_HOME`（既定は `.assets/`）、取得済みの公式アーカイブは `STK_ASSET_ARCHIVE` で指定できます。
- 教師データのうち学習・検証に採用する圧縮済み274区間は元の収録で約2 GBです。これに加えて、Python環境、ゲーム資産、6 seedの重み・再開用ファイル・評価動画用の空き容量を用意します。

### 実行例

```bash
# 1 seed の収録・学習・評価を、指定したデータディスクで実行
./scripts/run-current.sh all --seed 17 --work-dir /scratch/stk/solo196

# 6個のうち、このホストに割り当てたseedの学習・評価を実行
./scripts/run-current.sh all --seeds 27 28 29

# すでに収録済みの196版データを使う場合（data直下にlap_receipts/と走行ディレクトリ）
./scripts/run-current.sh all --data-dir /datasets/stk/solo196/data --work-dir /scratch/stk/solo196

# 個別の段階とオプションを確認
./scripts/run-current.sh --help
```

## 再現する条件

| 項目 | 設定 |
|---|---|
| 教師 | Lighthouse の単独走行50本、独立した検証走行2本、操作ラベルは指定の10本 |
| 入力・モデル | 196×196 RGBD、4フレーム履歴、8×8パッチ、空間・時間エンコーダー各2層、幅512 |
| 学習 | ランダム初期化、7段のWM損失と操作損失の係数は各1、先読み100判断 |
| 更新 | 既定のseedは17・18・19・27・28・29。各8,000更新、映像バッチ20・操作バッチ128 |
| 評価 | 検証操作損失が最小の方策を選択し、コースを10等分した目標で新規50条件と既存8条件を実走 |

`configs/` に教師走行の条件、操作ラベルの対象、元実験の軌跡ハッシュ、評価の開始条件、96版の比較値を収めています。再収録時は区間ごとに操作・進捗のハッシュと画像形状を照合します。描画環境によって画像バイト列が変わることがあり、準備時に元のアーカイブと完全一致した区間数も表示します。同じ画像を使いたい場合は元の196版データを `--data-dir` で指定します。

出力先の `train_17.log` にseed 17の更新数・検証損失が記録されます。選択済みの方策は `labels_10/seed_17/policy.pt`、途中再開用の状態は同じディレクトリの `resume.pt` に保存します。初回100更新と以降500更新ごとに再開状態を保存します。CPUで前のseedを実走評価しながら、GPUで次のseedを学習します。既定の6 seedすべての評価が完了すると、出力先の `comparison.json` に結果がまとまります。

複数台で分担する場合も、教師走行50本、操作ラベル付き10本、検証走行2本、評価58条件は共通です。例えば元サーバーに 17・18・19 を割り当てた場合、別サーバーは `all --seeds 27 28 29` を担当できます。1個ずつ渡す場合は `all --seed N` を使います。各seedの重み・再開状態は担当ホストに保存されます。部分実行の集計は、例えば `groups/seeds_27_28_29/summary.json` に出力されます。

全6個の評価が終わったら、各サーバーの集計JSONを1台に集めて次を実行します。グループの集計ファイルの代わりに、個別の `seed_N/comparison.json` も指定できます。同じseedの二重計上や欠落がある場合はエラーになります。

```bash
python3 merge_seed_results.py server-a/summary.json server-b/summary.json --out comparison.json
```

### IS計算サーバーをGPUワーカーにする

元のサーバーで従来の `run_196x512.py all` が動いている場合は、`scripts/dispatch_is.py` を同じサーバーで実行できます。元のランナーは6個の先頭から、IS側は末尾から未着手のseedを1件ずつ確保します。割当先は元の実験の `runs/solo196_width512/dispatch/seed_N.json` に記録され、再起動後も引き継がれます。従来のランナー用の対応差分が `scripts/legacy-runner-dispatch.patch` です。

IS側はログインノード上で固定依存の学習用 `.venv` とGitの作業ディレクトリを準備し、元と同じ `data/` と相対パス形式の `source.json` を配置します。ジョブは `scripts/is-train.sbatch` を使い、A100 MIG 40GBを1基、low QoSで要求します。環境構築はログインノード、GPU学習と検証は割り当てられた計算ノードで行います。学習が中断・再キューされた場合は保存済みチェックポイントから再開します。

元サーバーでの起動例です。パスは各環境の実際の場所に置き換えます。既に動作中のコントローラは `dispatch/is-slurm/controller.lock` で多重起動を防ぎます。

```bash
python3 -u scripts/dispatch_is.py --host stk-worker \
  --legacy-dir /path/to/experiments/supertuxkart_reverse_wm \
  --train-python /path/to/source-training-venv/bin/python \
  --remote-dir /home/USER/reverse-recursive-wm
```

コントローラは投入済みのジョブIDを保持し、GPU検証が完了した方策とそのハッシュを照合して元サーバーに取り込みます。元サーバーが58条件のCPU実走を担当し、全6個の評価がそろうと集計します。Slurmの状態は `ssh stk-worker 'squeue --me'`、ジョブの出力はIS側の `runs/solo196_width512/slurm-*-JOBID.log` で確認できます。

## 実装の照合

`UPSTREAM.sha256` は元プロジェクトの `experiments/` を起点にした、取り込み元の主要ファイルのハッシュです。セットアップ後、次のテストで、短いCPU学習と保存・再開後の結果の一致を確認できます。

```bash
.venv/bin/python -m unittest discover -s tests -v
```
