# Doom E1 の下位ワールドモデル比較

[最終結果と地点別CSV](reference/RESULTS.md) · [先行研究別の分析](comparison_analysis/REPORT.md) · [4手法の移植内容](experiments/doom_baselines/ENCODER_REVIEW.md) · [C4の仕様](../doom_c4/BASELINE.md)

E1M1〜E1M9の各マップで2走行×5地点を固定し、各地点で4,096本から選んだ1本をDSDA-Doomで実行した。10操作（40 tic）後に同じエピソード・マップでXYZ距離36以内かつ方位差15度以内なら成功とする。途中の再計画は行わない。Oracleは事後に全候補を実行し、成功列が1本でもあった地点数。

| タグ | 条件 | 更新数 | 選択成功 /90 | Oracle /90 |
|---|---|---:|---:|---:|
| A | 逆方向、人間走行のみ | 20,000 | 20 | 72 |
| branch | 逆方向、分岐あり | 20,000 | 24 | 72 |
| forward | 順方向対照 | 20,000 | 13 | 69 |
| no_goal | 逆方向、目標操作履歴なし | 20,000 | 7 | 61 |
| actswm | ActSWM | 20,000 | 0 | 67 |
| lewm | LeWM | 20,000 | 1 | 74 |
| lewam | LeWAM | 20,000 | 2 | 77 |
| injepa | InJEPA、参考 | 1,000 | 8 | 9 |
| A5 | Aから継続 | 50,000 | 9 | 76 |
| branch5 | branchから継続 | 50,000 | 13 | 76 |

**入力条件に差がある。** C4系はRGB・深度・敵マスク4枚に加え、no_goal以外では目標直前の実測4操作も使う。先行4手法の目標は最終RGB静止画1枚。InJEPAは外部事前学習を使い、更新数も少ない。Aは時間順位と中間MSEで上位4本、branchは局所評価も加えて上位32本を残す。両者とも残った列の中で中間MSEが最小の1本を選ぶ。この90地点は学習から除外したが選択規則の調整には使った。手法別の計算量も異なる。数値は今回のDoom移植版での探索的比較である。

## 1. まず元の成績を再集計する

Linux x86-64、Bash、CPython 3.12とvenvを使用。以下はこのディレクトリから実行する。全ブランチの履歴は不要。モデルを含むため初回取得はGB単位になる。

```bash
git clone --branch research/doom-e1-comparison --single-branch --depth 1 \
  https://github.com/zenboooooon/reverse-recursive-wm.git
cd reverse-recursive-wm/experiments/doom_e1
./setup.sh offline
```

最初のNumPy取得後はネットワーク・GPU・ゲーム不要。`.venv/bin/python verify.py` で何度でも再実行できる。配布ファイルの検査は `sha256sum -c SHA256SUMS --quiet` で行う。

[verify.py](verify.py) は[条件一覧](reference/index.json)から各NPZを読み、10条件×90地点×4,096候補についてスコアだけから再選択する。候補番号、160バイトの操作列、成否、地点別成功本数、3集計値を保存記録と比較し、不一致なら異常終了する。全候補の成否は当時のゲーム再生結果を使う。順位の同点は平均順位、順位和の同点は生成順。重複候補も分母に含める。

## 2. 新しい環境で実ゲーム再生を確認する

Ubuntu 24.04を想定。以下はゲームのビルド依存と図用フォントを導入し、固定版のPython依存、ゲーム資産、センサー付きDSDA-Doom 0.27.5とエンドポイント計測プログラムを用意する。パッケージ取得にはネットワークが必要。CPUだけで再生する場合は `TORCH_BUILD=cpu ./setup.sh` を使う。

```bash
sudo apt-get update
sudo apt-get install -y python3.12-venv git cmake patch build-essential pkg-config \
  libsdl2-dev libsdl2-mixer-dev libzip-dev zlib1g-dev libgl-dev libglu1-mesa-dev fonts-noto-cjk
./setup.sh
source .venv/bin/activate
python -m unittest discover -s experiments/doom_baselines -t .
./analyze.sh
```

セットアップは評価デモ18本を取得し、記録された開始状態と教師操作40 ticの終点を照合してから、選択した900本の成否を実ゲームで確認する。別途全候補を再生する場合は次を使う。CPUで多数の子プロセスを順次起動するため、まず1地点で試せる。

```bash
python verify.py --replay all --models A lewm --sites 1
python verify.py --replay all --workers 4
```

- [資産準備](assets.sh)はDebianのシェアウェア版と公開マップソースを使用。[エンジン準備](engine.sh)はソースのSHA-256を検証し、[センサーの変更](dsda-0.27.5-sensors.patch)と[計測コード](uvmax_endpoint_probe.c)を使ってビルドする。ゲーム資産、DSDAの実行ファイル、デモZIPはGitに含めていない。
- [DSDAデモ一覧](inputs/commands.jsonl)に出典、プレイヤー、ZIP内のファイル名、ハッシュを保存。既取得のZIPがある場合は `python prepare.py replay --cache /path/to/cache` のように `archives/doom/` を含むディレクトリを指定できる。取得済みZIPは再利用し、デモの内容が違う場合は停止する。
- `./analyze.sh` は保存済みの候補と診断CSVを使い、順位、CEM反復、走行単位の区間などを `runs/analysis/` に出力する。[追加分析の手順](comparison_analysis/REPRODUCE.md)を参照。

## 3. 配布重みで候補生成からやり直す

元環境はRTX 5090、PyTorch 2.11.0+cu128、Python 3.12.3。評価画像の再収録時は一時センサーファイル用に数十GBの空きを確保する。全条件は個別プロセスで実行する。

```bash
python prepare.py eval
python inference.py A --device cpu --smoke
python inference.py A --sites 1
# InJEPAのときだけ必要な外部の凍結Encoder
python -m experiments.doom_baselines.vjepa data/vjepa.pt
for tag in A branch forward no_goal A5 branch5 actswm lewm lewam injepa; do
    python inference.py "$tag"
done
```

`--smoke` は先頭1地点で2候補の推論だけを行う。通常は90地点の全候補を再生成・再生し、元の候補との一致本数、選択番号、成功数を `runs/predictions/<タグ>/<重みハッシュ>/` に保存する。同じ出力先では完了地点を再利用する。変更後に再測定する場合は新しい `--out` を指定する。InJEPAの4,096候補は元環境でも1地点約8分を要した。

[配布重み](weights/)は元の精度を保持し、optimizerを除いた。A、branchは[既存の2ファイル](../doom_c4/README.md)を参照する。InJEPAの学習部分はテンソル名で分割し、読み込み時に結合する。外部のV-JEPA 2.1 ViT-Bは公式配布元から取得してハッシュを検査する。元のチェックポイントのハッシュは[一覧](reference/index.json)に、配布版のハッシュは[SHA256SUMS](SHA256SUMS)にある。

## 4. 初期重みから再学習する場合

この節の学習は明示的に起動したときだけ実行する。BF16対応CUDA GPU、十分なホストメモリと共有メモリ、数百GBの空きディスクが必要。全体で500GB以上の空きを推奨。作業ディスク上にcloneするか、空の `data/` と `runs/` をそのディスクに置く。デモの公開配布元が利用可能であることが前提。

```bash
python prepare.py train --workers 3
# branchを学習する場合に追加
python prepare.py branches --workers 3
# コマンドと出力先を表示するだけ
python retrain.py A
# 学習開始。systemdユーザーサービスを使う
./train.sh A
```

- seed 17、batch 32。共通の学習データ2,911区間、[固定順序](inputs/schedule.npy)は160万窓。20,000更新では先頭64万窓を使う。分岐版は4,320起点から毎更新4起点×8本×5操作を追加。検証用512窓も保存した。InJEPAは元の学習率スケジュールの最初の1,000更新を実行する。
- 引数は表のタグ。1条件ずつ実行する。A5とbranch5はそれぞれ新たに学習したAとbranchの20,000更新時点のoptimizer・CUDA乱数状態から継続する。MLflowはC4の実行時にローカルSQLiteを使う。実行後は `python retrain.py タグ` が表示する `inference.py --checkpoint` のコマンドで評価する。
- `./train.sh A` は初回と15分ごとの永続監視を設定する。`runs/watch/A/` に実行ログと状態が残る。保存間隔はC4で250更新、先行4手法で1,000更新。異常終了時にはsystemdが再起動回数を制限しつつ再試行する。手動停止は `./train.sh A stop`、再開は同じ開始コマンド。ログアウト中も継続するにはユーザーのsystemdが稼働する環境を使う。ISのSlurmではQoS normalを使用する。

## 確認範囲

元の候補から全10条件の成績を再集計し、新しくビルドしたDSDAで選択した900本の成否が一致した。4手法の単体テスト51件、全10条件のCPU推論、InJEPA以外の各1地点でGPU生成と全候補再生を確認した。逆方向Aの1地点では4,096本中1本の操作列が異なったが、選択番号と全候補の成否は一致した。

同じデモを再描画しても一部のRGB画素が変わることがある。再収録時は入力ハッシュの差を `runs/*.differences.json` に記録する。再学習や異なるGPUでのビット単位の一致は保証しない。`--strict` を付けると推論時の操作列、選択番号、成否の差をエラーにできる。全モデルの再学習と全地点の再推論はこの配布作業では実施していない。
