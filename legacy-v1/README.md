# 寿司判定 🍣

料理の写真を1枚渡すと、寿司かどうかを答える小さな畳み込みニューラルネットワークです。学習済みの重み378個を含めて、推論用の Python は **396バイト**。写真は端末内で処理します。

## まず試す

同梱の `sushi.html` をブラウザで開きます。握り寿司、ラーメン、刺身のサンプルを押すか、自分で撮った写真を選びます。「48 × 48」を押すと、判定に使った画素が見えます。デモにはインストールもネット接続も要りません。

Python で試す場合は、展開したフォルダで次のコマンドを実行します。初回は依存パッケージをダウンロードします。

```sh
uv run judge.py Sushi_edokyo.jpg Ramen_fuku.jpg
```

uv を使わない場合は Python 3.10 以降で次のように実行できます。

```sh
python -m pip install -r requirements.txt
python judge.py Sushi_edokyo.jpg Ramen_fuku.jpg
```

ファイル名を自分の写真に置き換えれば、複数枚を一度に判定できます。ダウンロードした判定器での実行例です。

```text
🍣 寿司  0.77897  Sushi_edokyo.jpg
寿司じゃない  0.09662  Ramen_fuku.jpg
```

数値は最後の層の出力を平均したものです。0.656 を超えれば寿司と判定します。確率としては解釈できません。料理以外も二択で分類するため、風景や人物写真での精度は保証できません。

## 396バイトに入っているもの

`sushi.py` は既にテンソル `X` がある環境で動く短いコードです。画像ファイルから使うときは上記の `judge.py` を実行してください。推論コードの大きさには PyTorch の import 文、重み、復号、色の補正、畳み込み、判定を含めました。Python や PyTorch 本体、写真の読み込み・縮小・テンソル化、学習、デモ画面は含みません。ASCII、LF、末尾改行なしで数えています。

```sh
python -c "from pathlib import Path; print(len(Path('sushi.py').read_bytes()))"
```

1. 読み込み側で EXIF の向きを反映し、切り抜かず RGB 48×48 に縮めます。画素値を `画素値 / 255 × 8 − 4` に変換し、float32 の 3×48×48 を渡します。
2. ここからが396バイトの処理です。縦横を入れ替えた画像と元の画像を重ねて2枚のバッチにし、それぞれの色ごとに平均の75%を引きます。
3. 重みは −0.8 から 0.8 まで 0.2 刻みの9段階です。2個の値をそれぞれ0〜8の整数に対応させ、9進数の2桁として1バイトに詰めます。例えば文字 `7` は ASCII で55。55を9で割ると商6、余り1なので、重みは 0.4 と −0.6 です。印字できない値には81を足しても下2桁は変わりません。
4. 最初の層には 6×3×1×3 = 54 個、残りの3層には各 6×6×1×3 = 108 個の重みがあります。計378個を189バイトにしました。残り207バイトがコードです。
5. 各層で横3画素の畳み込み、2×2の最大プーリング、tanh、縦横の入れ替えを行います。これを4回繰り返すと、縦方向と横方向の両方の模様が見られます。最後は2枚分の出力をまとめて平均し、真偽値 `p` を返します。

## 学習と評価

[Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) の [再配布 ZIP](https://storage.googleapis.com/ztm_tf_course/food_vision/101_food_classes_all_data.zip) にある train と test を分けて使いました。写真のラベルは元データに従い、sushi のみを正例、sashimi を含む残り100カテゴリを負例としました。

| 用途 | 寿司 | その他 | 合計 |
| --- | ---: | ---: | ---: |
| 学習候補（fit） | 600 | 5,499 | 6,099 |
| モデルとしきい値の選択（dev） | 150 | 500 | 650 |
| 本評価（test） | 250 | 250 | 500 |
| 追加集計（extra） | 0 | 2,250 | 2,250 |

学習元の各負例カテゴリから60枚ずつを取り、そのうち5枚を検証用にしました。検証用と同一のファラフェルの写真1枚は学習候補から除外しています。各ミニバッチでは正例と負例を32枚ずつ復元抽出しました。学習・検証とテストの間に、向き補正後の RGB 画素列が完全に一致した写真はありませんでした。

本評価はテスト用の寿司全250枚と、ほかの100カテゴリから各2〜3枚を学習前に選んで固定しました。全件を同梱の396バイトで採点しています。

| 実際の料理 | 寿司と判定 | その他と判定 | 正解率 |
| --- | ---: | ---: | ---: |
| 寿司 | 216 | 34 | 86.4% |
| その他 | 79 | 171 | 68.4% |
| 合計 | 295 | 205 | **77.4%（387/500）** |

これは寿司とその他が半々のときの成績です。比較用に、ほかの100カテゴリを各25枚に増やすと、寿司は216/250枚、その他は1,724/2,500枚が正解です。この2,750枚には本評価の500枚も含まれます。刺身は25枚中21枚を寿司と誤判定しました。デモの3枚は別に用意したサンプルで、評価枚数には含めていません。

ブラウザ版では同じ重みを JavaScript で復号します。縮小済みの同じ RGB 配列を入れた検証では2,750件とも Python と同じ判定でした。ブラウザによる画像のデコードや縮小方法の違いで、しきい値に近い写真は結果が変わることがあります。長辺4,096ピクセルを超える写真はブラウザ版で先に縮小します。

## 再現する

以下は再評価・再学習をしたい場合の手順です。事前に `python -m pip install -r requirements.txt` を実行してください。準備スクリプトは、元の約5 GBのZIPから実験に必要な範囲だけを取得します。両方で約0.5 GBの通信と、展開後の写真と配列のために約0.6 GBの空き容量が必要です。

```sh
python prepare.py test
python evaluate.py
python prepare.py train
python train.py
python -c "from pathlib import Path; print(Path('rebuilt.py').read_bytes() == Path('sushi.py').read_bytes())"
```

- `manifest.csv` にファイル名、用途、取得位置、SHA-256 が入っています。配布元の ZIP が入れ替わった場合は一致確認で停止します。画像が手元にあれば `python prepare.py both --root data` で `data/train/sushi/...` 等の既存ファイルも使えます。
- `predictions.csv` にテスト用2,750枚のファイル名、グループ、正解、スコア、判定を記録しています。`evaluate.py` は保存済みの判定との違いも数えます。
- `train.py` は初期学習3,000ステップ、重みをまとめた後の追加学習1,700ステップを実行し、検証用写真でしきい値を選びます。`encode.py` が新しい `rebuilt.py` に重みを埋め込みます。配布版は書き換えません。
- 検証環境は Linux x86-64、Python 3.12.16、PyTorch 2.16.0+cpu、NumPy 2.3.5、Pillow 13.0.0。CPU 2スレッドで再学習して396バイトの完全一致を確認しました。演算環境やバージョンによっては重みとしきい値が変わります。

## 出典

- Lukas Bossard, Matthieu Guillaumin, Luc Van Gool, *Food-101 – Mining Discriminative Components with Random Forests*, ECCV 2014. [データの概要](https://www.tensorflow.org/datasets/catalog/food101)。学習用・テスト用の写真そのものは同梱していません。
- サンプル写真は Wikimedia Commons の [Sushi edokyo](https://commons.wikimedia.org/wiki/File:Sushi_edokyo.jpg)（Kykk wiki）、[Ramen fuku](https://commons.wikimedia.org/wiki/File:Ramen_fuku.jpg)（Kinaganizutto）、[Sashimi 002](https://commons.wikimedia.org/wiki/File:Sashimi_002.jpg)（Ocdp、ブラウザ版のみ）。いずれも [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)。
- 畳み込みの軸を交互に変える方法と9進数の重みの格納は、参考にした Divam Gupta のホットドッグ分類器と mattn のカレー分類器から着想を得ています。寿司判定用の重みは今回学習しました。
