# Visual AntMaze Medium 階層型逆方向WM 実験仕様書

2026-12-18 設計版 v0.1 ｜ **準備のみ。学習開始は別途指示を受けてから。**

**採用版は [下位WM仕様](LOWER.md) を参照。** リポジトリ全体で model/encoder.py を共有する。

## 目的と比較条件

到達可能な近未来の目標に対して逆方向WMが成功する行動列をどれだけ生成・選択できるかを測る。次に、その能力が長距離の目標到達に役立つかを調べる。1操作は環境の step 1回。Doomのtic換算を持ち込まない。

| 条件 | 上位の学習で使う遠方目標 | 毎回の局所予測 | 実行してから再計画 |
|---|---|---|---|
| Fixed-10 | 各走行の終端画像 | 10操作先 | 10操作 |
| Fixed-5 | 同上 | 10操作先 | 5操作 |
| Random-10 | 同一走行の一様抽出した未来画像 | 10操作先 | 10操作 |
| Random-5 | 同上 | 10操作先 | 5操作 |

**全条件で評価時の最終ゴールは環境から受け取る同じ静止画1枚。** エピソード内で保持する。5操作更新では後半5操作を破棄し、実観測を取り込んで上位から新たに10操作先を予測する。例えば時刻0で10、5で15、10で20を狙う。以前の局所目標までの残り5操作を解き直す処理は含めない。

1 seedにつき下位一式を1つ、上位を2つ学習する。上位2つは同じ下位重みを共有し、各上位を2通りの更新間隔で評価する。

## 別マシンでの準備

Linux x86_64、Python 3.12、GPU実行時は対応するNVIDIAドライバとEGLを想定。clone先の experiments/antmazeで実行する。以下は学習を行わない。

```bash
sha256sum -c SHA256SUMS
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python -m unittest -v test_protocol test_upper test_lower
export MUJOCO_GL=egl
python prepare.py --data datasets --download --env
python -m pip freeze > machine-packages.txt
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
```

requirements.txt は手元の主要バージョン。全依存のロックではない。参照元のPyTorchは2.11.0+cu128。GPU環境に応じて対応する同バージョンのwheelを先に導入する。EGLが使えない場合はOSMesaのランタイムを入れ、別プロセスで MUJOCO_GL=osmesa を試す。データのみの確認は --env を省く。Pythonの -O は検査を無効化するので使わない。

既存のデータを転送する場合は下記2ファイルを datasets/ に置き、--download を省く。別ディレクトリの場合は --data で指定する。SHA-256は [prepare.py](prepare.py) 内に固定。異なるファイルを検出したら出所を確認する。既存キャッシュは上書きしない。

| ファイル | 走行数 | 画像数 |
|---|---:|---:|
| visual-antmaze-medium-navigate-v0.npz | 1,000 | 1,001,000 |
| visual-antmaze-medium-navigate-v0-val.npz | 100 | 100,100 |

各走行は1,001観測、1,000有効遷移。RGB uint8 64×64×3、行動 float32 8次元。終端行の行動は使わない。圧縮データ約2.3 GiB、画像展開約12.6 GiB、D=512の状態・目標のFP16キャッシュ約2.1 GiB。環境と重みの保存領域を別に確保する。大きな画像配列は分割処理または展開後のメモリマップを推奨。

## 確定事項と暫定値

確定事項は下位先行・完全凍結、局所10操作、静止画4枚複製、9段逆再帰、時間情報あり、固定と一様ランダムの2学習、5と10の2実行間隔。下位はDへの操作履歴なし＋分岐識別版を採用。

| 未確定項目 | 初回の提案値 |
|---|---|
| 潜在次元 D | 512（採用済み） |
| ランダム目標距離 | 20〜200操作、両端を含む離散一様分布 |
| 評価時の仮定距離 H | 100で固定。50、200は副評価 |
| 上位履歴 | 幅128、2層、4ヘッドの因果Transformer、最大64トークン |
| 最適化 | AdamW、学習率0.0003、weight decay 0.01、勾配ノルム上限1 |
| 上位予算 | 1 epochを初回案とし、同じ開始点順・バッチサイズ・更新数で比較 |
| 候補数 | 主評価 K=256。計算量比較は5更新で128も試す |
| seedと試行数 | 動作確認はseed 0、各タスク10回。本評価は学習seed 0,1,2、各タスク50回を提案 |

仮値は結果を見る前に決めて設定ファイルに保存する。過去のE1で試した11〜200や停止済み途中重みは本実験に使わない。

## 1. 下位WMを学習し、選定して凍結する

1. 学習ファイルのみで学習。検証100走行を固定した走行IDで選定用と下位の最終評価用に分ける。暫定案は先頭50と後半50。全時間窓は親走行の分割を継承する。公式5タスクはモデル選択に使わない。
2. 時刻 t の現在潜在 s[t] は画像 t−3…t と各画像に入る直前操作。a[i] は画像 i から i+1 への行動。走行初期は最初の画像で左詰め分を補い、欠損フレームと操作を個別にマスクする。実行済みのゼロ操作は有効。
3. 目標潜在 g[t] は画像 t のみを4回複製。全画像有効、操作は全て無効。下位学習、上位教師、遠方目標、公式評価で統一する。実際の未来4枚を使う既存重みには入力分布の差があるため、静止画条件で再評価する。
4. s[t] と g[t+10] から逆方向に9個の中間潜在を生成し、IDM等で時間順の10操作に復元する。候補評価器もこの段階で完成させる。下位の仕様と移植差分は LOWER.md を参照。
5. 保留軌跡の同一開始状態から10操作を再計画なしで実行。候補1本、K本中1本でも成功する割合、選択後成功率、全候補成功率、終点XY誤差、推論時間を記録。Kは1,4,16,64,256を基本とし、大きなKは追加検証。実状態復元にはqpos・qvel等を使い、教師行動の再生で一致を確認する。座標は採点専用。成功半径と復元許容誤差は実験前に固定する。再生未検証の地点で実到達率を主張しない。
6. 選定後は視覚・履歴Encoder、逆方向WM、IDM、順方向Dynamics、候補選択器を全てevalモード・勾配無効にする。下位のパラメータとバッファを上位optimizerから除外。凍結前後の重みハッシュを照合する。

## 2. 下位WMの接続と潜在キャッシュ

[protocol.py](protocol.py) の Lower に合わせた lower_adapter.py を使用する。外部境界はNumPy、内部のデバイス・正規化・レイアウト変換はアダプタが担当する。

| API | 返り値 |
|---|---|
| encode(frames, incoming, valid, has_action) | float32 [B,D]。画像 [B,4,64,64,3]、操作 [B,4,8]、各マスク bool [B,4] |
| select(current, goal, candidates, seed) | 選択済み操作列 float32 [B,10,8]、範囲 −1…1。候補生成と採点を内包 |
| upper(states, current, goal, horizon) | 履歴 [B,t+1,D]、現在画像潜在 [B,D]、最終目標 [B,D]、仮定距離から局所目標 [B,D] を返す |

接続後に protocol.check_lower(lower, D) を実行し、実データでも学習時と推論時の入力・出力一致を確認する。候補別の到達率測定にはFrozenLower.propose で全候補とコストを取得する。

凍結済み下位で各走行の全時刻について s[t], g[t] を作成。推奨保存形式は cache/<lower_sha256>/<split>/<episode>.npz の states, goals 各 [1001,D] float16。index.json に元データSHA、下位SHA、前処理、D、走行ID、分割、dtypeを記録。下位や前処理を変更したらキャッシュを作り直す。

## 3. 上位plannerを同じ初期状態から2通り学習する

共通の開始時刻 t は0〜980。走行終端 T=1000。1 epochで981,000開始点。現在から遠方に向かう経路の教師を、遠方から順に9段で予測する。学習用のゴールは走行内で完結させる。

- Fixed は H=T−t として g[T] を与える。各走行の記録終端であり、公式タスクの成功地点とは限らない。
- Random は H を整数区間 [20,min(200,T−t)] から開始点ごとに一様抽出し g[t+H] を与える。終端近くで上限が短くなるため全サンプルの周辺分布は一様ではない。乱数は並び替えと分離し、再開時に復元する。
- 9段の教師は j=1…9 について g[t+H−round(j(H−10)/9)]。最後は必ず g[t+10]。全段の潜在MSEの平均を最小化する。到達可能性は評価指標とし、下位経由の損失は加えない。
- 現在までの履歴と g[t] を条件に、遠方目標を最初の入力とし、以後は自分の予測を再帰入力する。教師潜在は損失にのみ使う。履歴トークンは t から10刻みで遡り、各トークンはその時点までの11状態を要約する。5操作更新でも10刻みを維持し、最新時刻に揃える。エピソード境界を越えない。
- 時間特徴の案は H/1000 と各段の残距離比。d[j]=H−j(H−10)/9 として d[j]/d[j−1] を使う。2値を線形射影して各段に加える。評価時は両方式とも毎回同じ仮定距離を入力し、正解到達時間は使わない。Fixedは評価時に学習時と異なる時間条件になり得る。
- 検証は同じ保留開始点、同じ走行終端画像、同じ時間条件。主評価は仮定距離100での10操作先MSE。実際の残距離を与える結果は診断用に分離する。各方式で同じ選定基準を使い、最後の重みも保存する。

FixedとRandomでは距離分布も変わる。差をゴール固定の効果だけに帰属しない。必要なら共通距離帯20〜200で層別集計する。

## 4. 統合評価と報告

[protocol.episode](protocol.py) は1エピソード分。公式環境のtask_id 1〜5で初期状態・目標・seedを4条件で揃える。reset時の info['goal'] を保持し、terminated または truncated で直ちに停止する。実際に送った操作だけを履歴に入れる。各条件で同じ環境上限を使う。

主指標はタスクごとの成功率と5タスクの単純平均。試行数、seed別結果、成功時の操作数、計画回数、推論時間、候補数も保存する。K固定と、単位操作あたりの候補数を揃えた評価を分離する。実測計算量は別途記録。5操作後に旧目標を採点せず、発行から10操作後に診断する。公式成功と局所到達を混同しない。

外部比較候補はLeWAM、FoBA、WARP-JEPA、H-JEPA、LeWM、旧AntMaze WM。共通環境・データ・目標情報・成功条件・操作予算で再評価できたものを比較表に入れる。旧実験の62%はseed 0、各タスク10回の参考値。

## 実行前の引き継ぎチェック

- [ ] 下位の採用コード、依存、学習設定、重み、SHA、潜在次元、正規化と候補選択方式を確定する。
- [ ] 分岐データ収集と状態復元・再生検査を実装して単独評価する。
- [ ] キャッシュの全走行処理と索引作成、上位の学習・保存再開処理、4条件の一括集計を接続する。
- [ ] seed、分割、距離分布、予算、成功判定を確定し、設定とコード版を保存する。
- [ ] 開始指示後、training-watchを適用。実行先で15分ごとの永続監視を登録し、初回確認と次回時刻を確認する。監視では進捗・最終保存・終了理由・ログを記録し、明示停止と完了を尊重する。再開用にモデル、optimizer、乱数状態、データ順序、更新数を保存する。

本キットは設計・接続準備用。データ、重み、学習ランチャー、監視サービスは含めていない。学習やジョブ投入は自動で始まらない。

## 元実装の参照先

元ワークスペースの atomic-task/experiments/ 以下。別マシンの準備テストにこれらのパスは不要。

- ogbench_latent_action/vit_diff_joint/experiment.py — 旧7段WM、可変距離、時間特徴、画像複製
- ogbench_latent_action/evaluate.py — 公式5タスクとseed管理
- vizdoom_freedoom2_map01/gpt_goal_reverse_train.py — E1の9段再帰と履歴。時間入力の追加が必要
- vizdoom_freedoom2_map01/gpt_goal_play_policy.py — 履歴の位相と局所目標の受け渡し

## 接続コード例

[cache.py](cache.py) の encode_episode(lower, frames, actions, path, dim) は1走行を保存する。lower.encode は推論専用で、CPU上のNumPy配列を返す。既存ファイルの上書きは禁止している。全走行の分割と索引管理は呼び出し側で行う。

[upper.py](upper.py) は時間入力付き参照実装。E1と同一の重みを読み込む構造ではない。各トークン内の11状態を線形射影し、過去の予測全段を参照して次段を生成する。次の例では1走行のキャッシュから教師と予測を対応付ける。モデルは全バッチで共有する。

```python
import numpy as np
import torch
from protocol import targets
from upper import Upper, tokens

with np.load("ep.npz") as data:
    s, g = (torch.from_numpy(data[k]).float() for k in ("states", "goals"))
model = Upper(s.shape[1])
rng = np.random.default_rng(17)
t = torch.tensor([0, 5, 10, 30])
pairs = [targets(int(i), 1000, "random", rng) for i in t]
h = torch.tensor([p[0] for p in pairs])
idx = torch.from_numpy(np.stack([p[1] for p in pairs]))
with torch.inference_mode():
    predicted = model(*tokens(s, t), g[t], g[t+h], h)
    mse = (predicted - g[idx]).square().mean()
```

集約評価の際は protocol.episode の upper コールバックで、最新観測の操作マスク済み潜在も渡す必要がある。下位で現在の画像1枚を goal_input に通し、上位の current に使用する。states の末尾は実行操作を含むため代用しない。
