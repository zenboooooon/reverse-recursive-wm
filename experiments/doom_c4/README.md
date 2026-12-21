# Doom E1 逆方向WMの学習済みベースライン

2026年12月18日版。全UVでランダム初期値から20,000更新。モデルの構造、損失、推論、評価条件は [仕様書](BASELINE.md) を参照。

| load の引数 | 重み | 設定 | 順位統合 | UV Max 90地点での到達 |
|---|---|---|---|---|
| human（既定） | [human.pt](human.pt) | [人間プレイのみのA](human.json) | 時間・順逆Tの上位4本 | 20/90 |
| branch | [branch.pt](branch.pt) | [分岐あり](branch.json) | 時間・D遷移平均・順逆Tの上位32本 | 24/90 |

どちらも温度20で4,096候補を生成し、絞り込み後に順逆T中間MSEが最小の1本を選ぶ。評価地点と選択規則の決定に使った地点は共通。

## 読み込みと動作確認

リポジトリ全体をcloneし、Python 3.11以降とPyTorch 2.6以降を用意する。ルートの model/encoder.py を使用する。

```bash
cd experiments/doom_c4
sha256sum -c SHA256SUMS
OMP_NUM_THREADS=2 python baseline.py
```

このテストは両モデルを厳密に読み込み、ゼロ入力と32候補で推論を確認する。実際の推論には以下を使う。

```python
from baseline import load, plan

wm = load('human', 'cuda')
commands, index = plan(wm, frames, actions, seed=17)
```

- frames は開始、目標の順に並べた形状 (2,4,5,192,192) のRGB・深度・敵マスク画像。値域は0〜255。
- actions は対応する形状 (2,4,4,4) の整数テンソル。各操作の4 ticごとに前後、左右、旋回、ボタンを格納する。目標にも履歴が必要。どちらもモデルと同じデバイスに置く。
- commands は形状 (10,4,4) の一括実行用操作列。index は0始まり。元の評価には仕様書にある地点別seedを用いた。

各ptは元チェックポイントのencoder、bridge、tgru、local_headを精度を変えずに保存したもの。JSONのcheckpoint_sha256は元ファイルのハッシュで、配布版のハッシュは [SHA256SUMS](SHA256SUMS) に記録した。訓練再開用の状態、ゲーム資産、人間プレイ記録、訓練データ、収録・学習環境は同梱していない。
