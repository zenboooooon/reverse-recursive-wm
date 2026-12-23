# Doom E1　EncoderとWMを組にした性能比較

各手法の画像Encoder、WM、探索器を組にして比較した。逆方向WMの条件と最終成績は[比較実験のREADME](../../README.md)を参照。

## 照合結果

[初期の共通CNN](common.py#L86)は95万パラメータ、画像ごとに256次元の1ベクトルだった。InJepaの空間特徴とLeWAMの座標抽出を省略し、LeWMの予測器にも正則化の差があった。既定の [paper 構成](profiles.py) はこれらを復元した。以前の実装は明示的な `common` 構成として保存している。

| 手法 | 主比較用Encoder | 後段と探索 | 学習可能パラメータ数 |
|---|---|---|---:|
| ActSWM | ViT-Tiny、128角、パッチ16、CLS→192次元 | 操作感度を学習した予測器とCEM | 18,032,626 |
| LeWM | ViT-Tiny、224角、パッチ14、CLS→192次元 | 1ステップ予測の反復とCEM | 18,034,930 |
| LeWAM | ResNet-18、32組の期待座標→192次元 | 状態予測・Flow Matching・勾配改善 | 15,934,953 |
| InJepa | 凍結V-JEPA 2.1 ViT-B、384角、24×24×768 | 空間版Q・操作埋め込みA・G・F | 137,706,276 |

固定IDMと凍結済み視覚重みは学習可能数から除外した。4手法で元画像と操作の時間範囲は共通。リサイズとクロップは各モデルの内部で行う。InJepaだけが外部事前学習重みを利用する。解像度、実効視野、事前学習、モデル容量、計算量の差を含む順位になる。

### ActSWM

[原論文 §III・表I/II](https://arxiv.org/html/2607.26712v3) と [公開モデル](https://github.com/KeithBlackmore/ActSWM-/blob/3d2eab6dccd3034506f2cec0ee227415b291f75b/model/build.py)、[学習コード](https://github.com/KeithBlackmore/ActSWM-/blob/3d2eab6dccd3034506f2cec0ee227415b291f75b/train/train.py#L162-L248) を照合。

- [実装](lewm.py) は多段の記録操作予測、無操作との cosine 距離に対する hinge、観測・予測遷移の両方を読む固定ランダムIDM、時刻別SIGRegを維持。IDMは固定でも入力に勾配が流れる。ViTとWMは共同学習する。
- 公開コードは最初の予測で両分岐が同じ履歴末尾の操作を使い、dropoutの乱数を別々に引く。今回は論文の無操作条件を優先して最初の出発操作からゼロにした。記録操作と無操作に同じdropout乱数を使い、操作が同じときに乱数だけで差が生じることを防いだ。
- 原論文の履歴32・予測12を履歴4・予測10に変更。Minecraftの参照動画や課題固有の候補集合は使わず、Doomの静止画目標とCEMを使う。長期探索の原評価とは異なる。

### LeWM

[原論文のモデル節・付録B・表8/9](https://arxiv.org/html/2603.19312v3) と [公開設定](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/config/train/model/lewm.yaml)、[モジュール](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/module.py) を照合。

- [ViT](vit.py) は12層3ヘッド。画像と予測器に別々のBatchNorm付き射影。6層16ヘッドの因果的なAdaLN-Zero予測器と訓練時dropout 0.1を実装。各4枚窓の全出力に1時刻ずらした教師を与える。重複する窓で同じ遷移も繰り返し教師になる。
- 原論文のPush-TではViT 96.0%、ResNet-18 94.0%。別の比較で予測器のdropout 0.1は96.0%、0は78.0%。この差がDoomで生じるかは未測定。
- SIGReg係数は論文の0.1を採用。ActSWMは0.09。両者とも1,024射影・17点。時刻間で方向を共有し時刻別に正則化する。出発操作で条件付けるため、実行済み4操作のうち後ろ3つと次の候補操作を4枚に対応させる。
- CEMはDoomの3軸と6ビットの混合分布を使う。付録Bの最終分布平均に代えて、全反復で採点した合法な候補の最小コスト列を実行する。

### LeWAM

[原論文・付録A](https://arxiv.org/html/2610.12818v1) と [視覚Encoder](https://github.com/MinghaoFu/lewam/blob/e527ec18588402ba49efa5408c35c104d5251f39/lewam/models/encoders.py)、[MoT](https://github.com/MinghaoFu/lewam/blob/e527ec18588402ba49efa5408c35c104d5251f39/lewam/models/lewam.py)、[探索器](https://github.com/MinghaoFu/lewam/blob/e527ec18588402ba49efa5408c35c104d5251f39/lewam/eval/planners.py) を照合。

- [ResNet-18](spatial_softmax.py) はGroupNorm 16群、224→202角のクロップ、Spatial Softmax、64→384→192のBatchNorm付き射影を持つ。予測器と同時学習する。[MoT](lewam.py) は状態・行動の2系統、4層、4ヘッド。目標画像が状態予測に、正解操作が方策に直接漏れないようにマスクする。
- 原論文の履歴2・状態予測5・行動生成10を、履歴4・4 tic予測・8 tic生成に変更。既操作の埋め込みは初期値ゼロの残差で加える。訓練用走行の有効操作だけで標準化する。
- 時間射影は公開実装の幅192を採用。付録の時間埋め込み128・隠れ幅512と異なる。改善は8回のEuler積分後に操作列だけをAdamで5回更新し、近接罰則は論文の0.01を採用。各反復でDoomの実行値に戻して再採点し、初期列を含む最良列を保持する。

### InJepa

[原論文・付録B/C/F](https://arxiv.org/html/2610.23896v2) と [E12設定](https://github.com/zhuxun132/InJepa/blob/50e00404272b6044a50aa0c3e68cb71123ae9838/weights/injepa/e12_training_config.json)、[公式の特徴抽出](https://github.com/zhuxun132/InJepa/blob/50e00404272b6044a50aa0c3e68cb71123ae9838/injepa/j2j/encoding/vjepa2.py)、[意図生成器](https://github.com/zhuxun132/InJepa/blob/50e00404272b6044a50aa0c3e68cb71123ae9838/injepa/j2j/proposal/stochastic.py) を照合。

- [凍結Encoder](vjepa.py) は公式EMAの画像用経路だけを使う。各フレームを独立に438角へ補間し384角を中央切り出しする。時系列を動画としてまとめず、空間平均も行わない。
- [空間版Q・A・G・F](spatial_injepa.py) は幅768。Qの条件付き事前・事後分布、候補ごとに固定する128次元潜在、Gの位置別差分、Fの結果を次のQとGに戻す経路、終端距離と最大相対意図実現誤差の和を維持する。学習可能数は論文の135,235,064にDoomの操作入出力変更分を加えた値に一致する。
- 原評価は4操作を予測して先頭1操作ごとに再計画。Doomは10操作一括で、STOPを用いず4 ticの各軸分類とボタン予測を行う。履歴は常に4観測。各窓の終点を目標に各遷移を学習し、元論文の建物内の長距離目標サンプリングは使わない。特徴は実行時に計算する。

## 確認した範囲

- V-JEPA 2.1 ViT-BのSHA-256は `848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d`。InJepaの指定値と照合した。
- [Meta公式](https://github.com/facebookresearch/vjepa2/tree/204698b45b3712590f06245fbfba32d3be539812) の `vjepa2_1_vit_base_384` に同じEMA重みを厳密に読み込み、公式前処理と比較した。CPU float32で合成2画像、開発用E1M1の現在4画像と目標1画像の両方について、前処理・全576×768特徴の最大絶対差は0。ほかのWM全体やGPU結果の数値同一性は検証していない。
- 4手法とも実データの本線と分岐の損失、一時保存・再読込、開発1地点の2候補生成、教師列・候補列の40 tic再生を確認した。WMは未学習。到達性能の優劣は未判定。
- [実行手順](../../README.md) の最初の比較では、同じ静止画目標と初期状態から選んだ1本の成功率を優先する。マップ均等平均、開始時点ですでに成功圏内の地点を除いた成績、Encoder込みの推論時間も示す。原環境で報告された成功率をDoom成績表には入れない。
