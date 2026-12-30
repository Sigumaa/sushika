# 寿司か？

写真を1枚渡すと、寿司なら `True`、それ以外なら `False` を返す。🍣

**[学習済みの重み込みで392バイトのPython](sushi392.py)**。Food-101の固定500枚で420枚正解（84.0%）。初代の396バイト版から4バイト削り、33枚多く正解した。目標の85%まであと5枚。

[<img src="samples/sushi392.png" width="480" alt="握りを寿司と判定する例と、重みを含むPythonコード全文">](samples/sushi392.mp4)

[握り・ラーメン・刺身の動画（15秒）](samples/sushi392.mp4) · [学習方法と評価結果](ROUND04.md)

## 392バイト版を試す

リポジトリのルートで実行する。サンプルは順に「寿司」「寿司じゃない」「寿司じゃない」と判定する。

```sh
uv run --locked python - <<'PY'
import runpy
from pathlib import Path
import torch
from compact.sushi_cnn import read

for name in ("Sushi_edokyo.jpg", "Ramen_fuku.jpg", "sashimi.jpg"):
    rgb = torch.from_numpy(read(Path("samples") / name, 192))
    x = rgb[None].permute(0, 3, 1, 2).float() / 255 * 4 - 2
    p = runpy.run_path("sushi392.py", init_globals={"X": x})["p"]
    print(name, "寿司" if p.item() else "寿司じゃない")
PY
```

392バイトに含むのは重みと推論コード。画像の読み込み・縮小・テンソル化とPyTorch本体は含めない。評価画像は学習から除外し、同じ500枚を複数候補の比較に使用した。

## これまでの実験

重みを共有する[974バイト版](sushi974.py)は固定500枚で435枚正解（87.0%）、[6,290バイト版](sushi6290.py)は450枚正解（90.0%）。[使い方と刺身を含む比較](ROUND03.md)に実験条件を記載した。

**[重み込み29,892バイトのPython版](sushi.py)** はFood-101の固定500枚で451枚正解（90.2%）。[使い方と圧縮の記録](ROUND02.md)に再現手順を記載した。[前回の小型CNN](ROUND01.md)は446枚正解（89.2%）。

## 既存の配布モデル

**500枚のうち468枚を正しく判定しました（93.6%）。** 小さくする実験に使えるよう、初代396バイト版と中間の小型版も残しています。推論はすべて端末内で実行します。

## 精度優先版で写真を判定する

このディレクトリをカレントディレクトリにして実行します。最初のコマンドは Python 標準ライブラリだけでデモを組み立てます。生成される HTML をブラウザで開くと3モデルの答えを比較できます。配布済みのブラウザ版を使う場合はこの作業も不要です。

```sh
python web/build.py
```

Python で写真を判定する場合は uv が使えます。コマンドは初回に必要なライブラリを取得します。精度優先版の重みは `sushi.onnx` に入っています。

```sh
uv run judge.py samples/Sushi_edokyo.jpg samples/Ramen_fuku.jpg samples/sashimi.jpg
```

または Python 3.12 の仮想環境で実行してください。

```sh
python -m pip install -r requirements.txt
python judge.py samples/Sushi_edokyo.jpg samples/Ramen_fuku.jpg samples/sashimi.jpg
```

サンプルの判定は順に「寿司」「寿司じゃない」「寿司じゃない」です。好きな写真に差し替えてください。精度優先版は正のスコアを寿司と判定します。この数値は確率ではありません。対象は料理の写真です。寿司ネタの種類や皿数は判定しません。

## 結果

前回と同じ Food-101 の寿司250枚と、ほかの100種類の料理を各2〜3枚、計250枚使いました。刺身の追加テスト225枚はこの500枚と重なりません。

| モデル | 寿司の正解 | その他の正解 | 計 | 追加の刺身を寿司と誤判定 |
| --- | ---: | ---: | ---: | ---: |
| 初代 | 216/250 | 171/250 | 387/500（77.4%） | 163/225 |
| 小型CNN・初期学習後 | 223/250 | 200/250 | 423/500（84.6%） | 151/225 |
| 小型CNN・蒸留と追加学習後 | 217/250 | 214/250 | 431/500（86.2%） | 82/225 |
| 精度優先版 | 225/250 | 243/250 | 468/500（93.6%） | 54/225 |

精度優先版は初代が間違えた113枚のうち97枚を正解し、初代が正解した387枚のうち16枚を誤判定しました。改善の大部分は他の料理を正しく除外できたことによります。前回も集計した刺身25枚に対する誤判定は21枚から4枚に減りました。

同じ500枚を比較に使い、初代の苦手な料理が刺身だと分かった上で対策しています。そのため完全に新しいテストとして扱えるのは追加の刺身225枚です。この追加分には寿司が含まれないため、全体の正解率の推定には使っていません。

全100種類の負例を各25枚に広げた場合、精度優先版は寿司225/250枚、その他2,390/2,500枚を正解しました。どの写真に対しても必ず二択で答えます。日常のカメラロール全体や他のデータセットで同じ成績になるとは限りません。

## 中身

- **精度優先版**　RGB 224×224。ImageNetで学習済みの MobileNetV3-Large と EfficientNet-B0 を固定し、各3段階の特徴マップを空間方向に平均します。各モデルの特徴をL2正規化し、合わせた2,944次元のベクトルに対してロジスティック回帰を学習しました。分類層は寿司、刺身、残りの料理に対して、重みの合計をそれぞれ50%、6%、44%に設定しました。しきい値は検証用写真から選び、出力のバイアスに組み込みました。推論用の sushi.onnx は27,907,733バイトです。入力名は image、形状は [1,224,224,3]、型は uint8。出力名は margin です。
- **小型版**　RGB 64×64、学習可能なパラメーター27,825個。小型CNNをゼロから学習した後、別途学習した MobileNetV3-Large ベースの教師の予測と正解ラベルを用いて追加学習しました。各学習写真に対する教師スコアの生成には、その写真を分類層の学習に使わない5分割の交差検証を使いました。推論には教師を使いません。student.pt は124,209バイト、ブラウザ用 student.onnx は120,270バイトです。
- **初代**　RGB 48×48。first396.py は学習済みの重みを含む396バイトのPythonコードです。元のテンソル入力が必要です。上記2モデルのサイズは重みファイルまたはONNX単体で、初代とは計測範囲が違います。

サイズの違いに加え、入力解像度、外部の事前学習、刺身の追加、学習方法が変わりました。精度差を単一の要因だけに帰すことはできません。デモはこの3モデルを同じ写真に対して走らせます。ブラウザでのデコードや丸めによって、境界付近の判定がPythonと異なる場合があります。

## データと評価

`manifest.csv` にファイル名、用途、元の ZIP 内の位置、SHA-256 を記録しました。Food-101 の写真のうち実験に使う範囲だけを HTTP Range で取得します。写真は再配布していません。学習用と評価用を合わせて約0.5 GBの通信が必要です。配布元がファイルを更新し、取得した画像が一致しない場合は中断します。

```sh
python prepare.py test
python evaluate.py
python evaluate.py --small
```

`predictions.csv` はテスト計2,975枚の予測結果です。列は file、group、label（寿司=1）、first396、compact、distilled、v2。4モデルの値はそれぞれのしきい値を引いたスコアなので、すべて0より大きければ寿司です。異なるモデル同士でスコアの大きさは直接比較できません。

| 用途 | 内訳 |
| --- | --- |
| fit | 寿司600枚とその他5,499枚。その他に刺身55枚を含む |
| hardfit | 追加の刺身570枚 |
| dev | 寿司150枚とその他500枚 |
| harddev | 追加の刺身120枚 |
| duplicate | 検証用と重複していた1枚。学習対象外 |
| test | 前回と同じ本評価500枚 |
| extra | 以前の追加集計用の負例2,250枚 |
| fresh | 新たに評価した刺身225枚 |

## 再学習とローカルでの続き

GPU対応のPyTorchが既に入った環境では、次の手順で精度優先版を再学習できます。CUDAの有無は自動判定します。初回に Torchvision の学習済み重みも取得します。

```sh
python -m pip install -r requirements-train.txt
python prepare.py train
python train.py --device auto --teacher
python evaluate.py --model rebuilt/sushi.onnx
```

精度優先版でGPUを使うのは画像特徴の抽出です。分類層はCPUで学習します。小型版の再学習では畳み込み層自体をGPUで更新できます。次は元の配布ファイルを上書きしない実行例です。CPUの場合は cuda を cpu に置き換えてください。

```sh
python compact/prepare_cnn.py manifest.csv data --out train64.npz
python compact/train_cnn.py train64.npz --device cuda --out base-new.pt
python compact/distill.py train64.npz teacher.npz --initial base-new.pt --device cuda --out student-new.pt
python compact/compare_dev.py train64.npz base-new.pt student-new.pt
python compact/export_onnx.py student-new.pt student-new.onnx
python evaluate.py --small --model student-new.onnx
```

小型版だけを試す場合は、配布した teacher.npz が使えます。精度優先版の再学習を省いても動きます。小型版の実験では `compact/sushi_cnn.py` のチャンネル数と層数、入力変換、推論時の4方向の平均が変更候補です。モデルの比較には dev と harddev を使ってください。新しいモデルを何度も比較するなら、次回は別の寿司写真も最終評価用に確保するのがおすすめです。

検証環境は Linux、Python 3.12、PyTorch 2.16.0+cpu、Torchvision 0.29.2+cpu、ONNX Runtime 1.32.0、Pillow 13、NumPy 2.3.5 です。GPUでの実行は未検証です。乱数や浮動小数点演算の違いで再学習結果は変わることがあります。ブラウザ版は Chromium のPC幅とスマホ幅で動作確認しました。

## 出典

- [Food-101](https://www.tensorflow.org/datasets/catalog/food101)（Bossard ほか、ECCV 2014）の[再配布アーカイブ](https://storage.googleapis.com/ztm_tf_course/food_vision/101_food_classes_all_data.zip)
- Torchvision の [MobileNetV3-Large](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.mobilenet_v3_large.html)（IMAGENET1K_V2）、[EfficientNet-B0](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.efficientnet_b0.html)（IMAGENET1K_V1）
- [ONNX Runtime Web 1.22.0](https://www.npmjs.com/package/onnxruntime-web/v/1.22.0)。同梱の licenses ディレクトリにライセンスと通知を収録しています。
- サンプルは Wikimedia Commons の [Sushi edokyo](https://commons.wikimedia.org/wiki/File:Sushi_edokyo.jpg)（Kykk wiki）、[Ramen fuku](https://commons.wikimedia.org/wiki/File:Ramen_fuku.jpg)（Kinaganizutto）、[Sashimi 002](https://commons.wikimedia.org/wiki/File:Sashimi_002.jpg)（Ocdp）。いずれも CC0 1.0 です。
