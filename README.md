# Doom E1 三人称視点の逆方向WM · A256

新しいマシンでDSDAの公開デモを取得し、操作列を復元してTPS視点で再生し、20,000更新の学習を開始するための独立ブランチです。元サーバーの動画、操作配列、モデル、MLflow、GPU待ちの設定は不要です。

## 最短の起動手順

Ubuntu 24.04 x86-64、Python 3.12、BF16に対応したNVIDIA GPUとCUDA 12.8版PyTorchを実行できるドライバを想定しています。元の実験機はRTX 5090です。TPS画像と分岐だけで約169 GiBを使いました。ビルド、一時ファイル、仮想環境、チェックポイントを含めて**空き250 GiB以上の作業ディスク**にcloneすることを推奨します。配布元へのネットワーク接続が必要です。

```bash
sudo apt-get update
sudo apt-get install -y git python3.12-venv cmake patch build-essential pkg-config \
  libsdl2-dev libsdl2-mixer-dev libzip-dev zlib1g-dev libgl-dev libglu1-mesa-dev
git clone --depth 1 --single-branch --branch research/doom-tps-a256 \
  https://github.com/zenboooooon/reverse-recursive-wm.git doom-tps-a256
cd doom-tps-a256
./run.sh smoke
./run.sh all
```

`smoke` は任意の事前確認です。3本のTPS再生に必要なデモ、1地点8分岐の操作元デモ、DINOv2を取得します。CPUで初期状態、各損失、20操作の生成を確認し、重みは更新しません。最後に `CPU smoke OK` が出れば成功です。

`all` はデータの準備をフォアグラウンドで行い、完了後に学習をユーザーのsystemdサービスで起動します。データ作成中に接続を切る場合は、tmux内で実行するか、以下のようにログを残してください。ログアウト中のsystemd継続にはユーザーマネージャーが稼働する環境が必要です。

```bash
mkdir -p runs
nohup ./run.sh all >> runs/prepare.log 2>&1 </dev/null &
tail -f runs/prepare.log
```

## 各工程を別々に実行する

| コマンド | 実行内容 |
|---|---|
| `./run.sh setup` | 仮想環境、ゲーム資産、DSDA-Doom 0.27.5のビルド、TPSカメラ、凍結DINOv2の取得 |
| `./run.sh commands` | セットアップ、全デモZIPの取得、LMPの復号、学習順序と検証・分岐操作の照合 |
| `./run.sh prepare` | 上記に加え、全TPS画像、分岐、検証データを作成。CPUでロードと推論まで確認 |
| `./run.sh train` | 準備済みのデータで20,000更新の学習を開始・再開 |
| `./run.sh status` | 変換件数、直近の更新、保存時刻、学習ログ、監視タイマーを表示 |
| `./run.sh stop` | このディレクトリの学習を停止。準備中の処理は実行端末で中断 |
| `./run.sh foreground` | 準備後、端末や割り当てジョブ内で学習を実行。systemd不要 |

- GPUを確保する前に `./run.sh prepare` まで実行できます。学習に使うディレクトリを共有し、GPU割り当て内で `./run.sh foreground` を起動します。Slurm割り当て内では `train` と `all` の学習部分もジョブ内で動きます。ISサーバーではQoSを `normal` にします。
- ネットワーク中断後は同じコマンドを再実行します。取得済みのZIP、完成したデモと分岐を検査して再利用します。学習可能になった時点で `runs/axes_tps_a256/ready.json` が作成されます。`all` はこのファイルがあれば学習に進みます。
- 公開デモの差し替えや削除で取得に失敗した場合は、該当する元のZIPを `archives/doom/` 以下に持つキャッシュを `DSDA_CACHE=/path/to/cache ./run.sh prepare` で指定できます。SHA-256の異なるデモは採用しません。
- 先にGPUなしで環境だけ確認する場合は `TORCH_BUILD=cpu ./run.sh smoke` が使えます。学習前に `TORCH_BUILD=cu128 ./run.sh setup` でCUDA版に切り替えます。DINOv2の取得済みファイルは `DINO_WEIGHTS=/path/to/dinov2_vits14_pretrain.pth` で指定できます。
- 既定はビルド4並列、動画4並列、分岐3並列、学習ローダー8ワーカーです。`JOBS=8 RENDER_WORKERS=12 BRANCH_WORKERS=4 LOADER_WORKERS=8 CUDA_VISIBLE_DEVICES=0 ./run.sh all` のように変更できます。学習は先頭の可視GPUを1枚使い、空き14 GiB未満なら120秒ごとに再確認します。14 GiBは起動時の確認値です。実際に必要なメモリは環境に依存します。

## データと検査内容

1. [入力一覧](inputs/)に収録元、デモ識別子、ZIP内のファイル名、ハッシュ、区間、分割、検証位置、分岐用の参照位置、操作語彙を固定しました。動画、操作列、ゲーム資産、事前学習重みはGitに含みません。[prepare.py](prepare.py) が [Doom Speed Demo Archive](https://dsdarchive.com/) から取得し、[decode.py](decode.py) がLMPの前進、横移動、旋回、ボタンを35 tic/秒で復元します。
2. [assets.sh](assets.sh) と [engine.sh](engine.sh) がDebianのシェアウェア版、E1M1マップと [DSDA-Doom](https://github.com/kraflab/dsda-doom/tree/v0.27.5) を準備します。[追従カメラ](uvmax_chase_view.h) は背後112単位、高さ+22を基本に壁と天井で補正します。[再生処理](axes_tps_render.py) は通常視点の描画なし再生とTPS再生で、移動記録、マップ、時刻と操作位置が一致することを確認します。
3. UV Max 452本とその他1,438本、合計13,448,179フレームを変換します。全3,040区間からUV Maxの検証・テスト用129区間と同一セッション・デモを除き、元実験と同じ2,911区間を学習に使います。UV Maxは658区間、他カテゴリは2,253区間です。seed 17で64万窓を生成し、順序と検証512窓分の操作を元のハッシュで照合します。
4. [分岐作成](axes_tps_forks.py) では学習用の人間走行から操作を切り出し、固定の参照位置で組み合わせます。4,320地点のうち訓練対象の3,456地点で各8本、合計27,648本です。全分岐の操作をハッシュで照合し、実ゲームで再生した最初の4操作分の画面を保存します。人間の元走行は `human-play`、生成した分岐は `random-branch` として区別し、分岐は局所遷移評価器の画面入れ替えに使います。

## 学習条件と保存場所

[モデル](axes_block4.py) と [学習ループ](train.py) は元のA256・1層版に対応します。RGBのみを192×192に整形し、[DINOv2 ViT-S/14](https://github.com/facebookresearch/dinov2) を凍結します。それ以外はseed 17の初期値から学習します。潜在はT128、A64×4、D256の計640次元です。1操作は4 ticで、目標に直前の操作履歴を含めます。20操作先から16、12、8、4操作後の潜在を逆方向に生成します。Dに操作履歴は入れません。バッチ32、AdamW、学習率0.0001です。

- 進捗と重みは `runs/axes_tps_a256/a64/` に保存します。初回と250更新ごとに検証し、`best.pt`、再開用の `resume.pt` と `previous.pt`、節目の `step10000.pt` と `step20000.pt` を残します。再開時はモデル、optimizer、CUDA乱数、更新数、条件をチェックします。
- 学習ログは `runs/axes_tps_a256/train.log`、監視ログは同じ場所の `watch.log` です。systemdでは初回と15分ごとに永続タイマーが確認します。停止指示と完了を尊重し、進捗がないまま繰り返す異常終了は再試行を打ち切ります。フォアグラウンド版は割り当て内の親プロセスが15分ごとに監視します。
- MLflowは既定で `runs/mlflow.db` に保存します。ローカル表示は `.venv/bin/mlflow ui --backend-store-uri "sqlite:///$PWD/runs/mlflow.db" --host 127.0.0.1` です。
- このブランチの対象はデータ再作成と学習です。人間・機械各90地点での比較評価は含めていません。

## 移植時の確認範囲

新規のCPU仮想環境でセットアップ、3デモのTPS化、1地点8分岐の再生、初期モデル全266テンソルの照合、損失計算、20操作の生成を確認しました。デモ1本は公開配布元から取得し、全1,890本の検査には保存済みZIPを使用しました。全64万窓の順序、検証操作、全分岐操作が元実験と一致しました。移植版で全デモの再描画やGPUで20,000更新の再実行は行っていません。レンダラーやGPUの環境によって画素や学習結果に差が生じることがあります。
