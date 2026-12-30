# 寿司判定器を重み込みで29,892バイトにする

**[sushi.py](sushi.py) は固定500枚で451枚正解（90.2%）。** [前回](ROUND01.md)の小型CNNから5枚、1.0ポイント改善した。今回は192×192の8層版で先に454枚（90.8%）を達成し、そこから90%を超えたままPythonファイル全体を縮めた。

## 写真を判定する

Python 3.14、PyTorch 2.16、リトルエンディアンのCPUとGPUで確認した。リポジトリのルートで実行する。このWSLでは[前回の環境設定](ROUND01.md#環境とデータ)でWSL側のCUDAライブラリを優先した。

```sh
.venv/bin/python - <<'PY'
import torch
from compact.sushi_cnn import read
from sushi import sushi

x = torch.from_numpy(read("samples/sashimi.jpg", 192)).permute(2, 0, 1).float() / 255
s, p = sushi(x)
print("寿司" if p.item() else "寿司じゃない", s.item())
PY
```

入力はRGB、形状は3×192×192またはN×3×192×192、値は0〜1のfloat32。戻り値は判定の境目からのスコアと真偽値。正なら寿司。動画の[寿司詰め合わせ](https://commons.wikimedia.org/wiki/File:Mixed_sushi_box.jpg)（JaredMcKenzie、CC0）は +1.055、ラーメンは −3.299、上の刺身は −0.878。動画には正しく判定した3例を使い、いずれもベンチマークに含めない。

```sh
wc -c sushi.py
.venv/bin/python prepare.py test
.venv/bin/python evaluate.py --golf
```

計測対象はASCII、LF、末尾改行なしのPythonソース全体。学習済み重み、係数、しきい値、復号、正規化と4方向の推論を含む。画像の読込、EXIF補正、RGB変換、バイリニアリサイズ、テンソル化とライブラリ本体は含めない。入力テンソルがあれば標準ライブラリとPyTorchで実行でき、外部の重み取得は発生しない。

内訳は畳み込みの重み26,749 B、正規化係数と出力層2,243 B、残りのコード900 B。参考に [MNISTの993 B版](https://github.com/jphilleo/mnist-golf-1000/blob/main/EVALUATION.md) と同様にファイル全体をgzip圧縮すると、手元のPythonで24,635 B（圧縮レベル9、ファイル名なし）。

## 固定評価

Food-101の寿司250枚と、他100種類から各2〜3枚の計250枚。学習から除外した写真を前回から比較に使っている。試行ごとに候補と判定しきい値を検証側で決め、固定評価後に90%を超えた中から短い版を選んだ。新しい未知集合での正解率は未測定。追加の刺身225枚も今回までに複数回比較している。

| 条件 | 容量 B | 寿司 /250 | その他 /250 | 計 /500 | 追加刺身の誤り /225 |
|---|---:|---:|---:|---:|---:|
| 初代を短縮 | 383 | 216 | 171 | 387（77.4%） | 163 |
| 前回 W2、128角 | 448,456 ONNX | 220 | 226 | 446（89.2%） | 71 |
| 6層、幅1倍 | 123,649 pt | 222 | 227 | 449（89.8%） | 76 |
| 6層、幅2倍 | 452,417 pt | 217 | 233 | 450（90.0%） | 67 |
| 8層、幅2倍、圧縮前 | 746,290 ONNX | 221 | 233 | 454（90.8%） | 74 |
| 6層、幅1倍、3ビット学習 | 12,661 | 224 | 220 | 444（88.8%） | 74 |
| 6層、幅1倍、6ビット | 24,770 | 221 | 226 | 447（89.4%） | 77 |
| 6層、幅2倍、3ビット学習 | 43,210 | 214 | 236 | 450（90.0%） | 81 |
| 6層、幅2倍、4ビット | 58,130 | 213 | 236 | 449（89.8%） | 65 |
| 8層、3ビット学習 | 72,722 | 219 | 231 | 450（90.0%） | 76 |
| 8層、4ビット | 82,915 | 217 | 235 | 452（90.4%） | 81 |
| 8層、5ビット | 122,707 | 219 | 232 | 451（90.2%） | 70 |
| 8層、75%枝刈り、8ビット | 83,111 | 226 | 230 | 456（91.2%） | 83 |
| **8層、90%枝刈り、6ビット** | **29,892** | **222** | **229** | **451（90.2%）** | **70** |

容量に形式の記載がある行はモデルファイル単体。他は比較時のPython全体。初代は48角、新しい6層と8層の各条件は192角。初代は元の396バイトと2,975枚の判定が一致した。6層2種と8層の圧縮前の平均スコアでも比較し、214＋233＝447枚正解、追加刺身の誤り62枚だった。

公開版は配布小型版（86.2%）から34枚改善、14枚悪化。差は+4.0ポイント、同一写真での対応ありブートストラップ95%区間は+1.4〜+6.6ポイント。訓練や選択に伴う変動を含まない。全100種の負例2,500枚では2,246枚正解、既存の刺身25枚では19枚正解。CPUとGPUの判定は2,975枚で一致し、スコアの最大絶対差は0.000556。

## 学習と選択

[前回の分割](README.md#データと評価)を維持。初期学習はfit 6,099枚、蒸留と枝刈りはfitとhardfitの6,669枚。教師は前回の2モデルによる5分割の学習外予測を再利用した。検証はdevの寿司150枚とその他500枚、harddevの刺身120枚。BAは寿司の再現率とその他の正解率の平均。表のAUCはdevのROC-AUC。

| 検証条件 | パラメーター | 容量 B | BA % | 寿司 % | その他 % | 刺身誤り /120 | AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6層1倍 hi1 | 27,825 | 123,649 pt | 86.20 | 86.00 | 86.40 | 51 | .9259 |
| 6層1倍 q1 | 27,825 | 123,477 pt | 85.77 | 85.33 | 86.20 | 50 | .9244 |
| 8層1倍 deep1 | 46,385 | 201,693 pt | 85.57 | 81.33 | 89.80 | 45 | .9189 |
| 6層2倍 hi2 | 109,793 | 452,417 pt | 86.40 | 86.00 | 86.80 | 44 | .9390 |
| 6層2倍 q2 | 109,793 | 452,245 pt | 86.83 | 86.67 | 87.00 | 44 | .9382 |
| 8層2倍 deep2 | 183,777 | 752,669 pt | 86.90 | 86.00 | 87.80 | 37 | .9386 |
| 8層2倍 qdeep | 183,777 | 752,669 pt | 87.53 | 86.67 | 88.40 | 40 | .9396 |
| qdeep、4ビット | 183,777 | 82,915 | 88.17 | 87.33 | 89.00 | 43 | .9384 |
| 75%枝刈り、8ビット | 183,777 | 83,111 | 87.50 | 90.00 | 85.00 | 45 | .9469 |
| **90%枝刈り、6ビット** | **183,777** | **29,892** | **86.23** | **84.67** | **87.80** | **39** | **.9414** |
| 96%枝刈り、8ビット | 183,777 | 22,317 | 86.03 | 84.67 | 87.40 | 36 | .9252 |

- 128角の最初のstrideを1にした実験は3シード平均BA 84.61%。192角の6層は前回の128角の初期重みを使い、8層は192角で初期学習した。q1、q2、qdeepは蒸留時の4バッチに1回、幾何変換の再補間を省いた。8層2倍ではBAが0.63ポイント上がり、幅1倍の6層では下がった。
- 検証の選択指標は従来の 0.45×AUC＋0.28×BA＋0.20×寿司対刺身AUC＋0.07×刺身正解率。圧縮前はhi1、hi2、qdeepを選んだ。量子化では各構造の3ビット追加学習版と4〜6ビットでBAが最大の版、比較用のqdeep 5ビット版を固定した。4ビットは量子化後に検証側でしきい値を選び直した。
- 枝刈りは第2層以降で各層の絶対値が小さい重みをゼロにし、学習の60%までに指定割合へ増やした。75%、90%、96%に対して3、4、5、6、8ビットを比較。各条件で量子化後の検証スコアからしきい値を選び、指標0.878以上かつBA 86%以上のうち最短と最高指標の2本を固定した。
- 90%枝刈り版の畳み込み重み182,880個のうち、量子化後に非ゼロなのは19,046個。畳み込みの出力ごとの倍率を正規化係数にまとめ、最大プーリング後に適用した。係数と出力層は半精度。整数の重みは、3×3核の左と上の値を手がかりに出現頻度を更新するレンジ符号で格納した。初層の分布を分けるなどの変更で31,429 Bから29,892 Bに縮小し、復号後の全184,674 Bの一致を確認した。推論時は密なテンソルに戻す。

## 公開版の再現手順

WSL2 Ubuntu 24.04、RTX 5080、PyTorch 2.16.0+cu132、CUDA 13.2。プロジェクトの仮想環境を有効にして実行する。計測時は `runs/round02` に保存した。以下は別ディレクトリを使う再実行例。前回の教師がない場合は[教師の作成手順](ROUND01.md#環境とデータ)で `--teacher-v2` を実行し、生成先に合わせて `teacher` を変更する。

```sh
r=runs/repeat02
teacher=runs/round01/teacher-v2-oof.npz
mkdir -p "$r"
python prepare.py train
python compact/prepare_cnn.py manifest.csv data --size 192 --out "$r/train192.npz"
python compact/train_cnn.py "$r/train192.npz" --width 2 --depth 8 --seed 427 --steps 3600 --device cuda --out "$r/base8-2.pt"
python compact/distill.py "$r/train192.npz" "$teacher" --initial "$r/base8-2.pt" --seed 804 --steps 2800 --device cuda --keep-quarter --out "$r/qdeep.pt"
python compact/distill.py "$r/train192.npz" "$teacher" --initial "$r/qdeep.pt" --seed 804 --steps 2800 --device cuda --keep-quarter --prune 90 --out "$r/prune90.pt"
```

初期学習、蒸留、枝刈りの順に32.25秒、23.98秒、26.40秒。ピークVRAMは3,859.0、3,909.8、3,910.0 MiB。準備、教師の生成、Pythonの起動と変換時間は含めない。再学習時にはGPU演算の違いで重みが変わり得るため、次の方法で検証データからしきい値を求める。

```sh
python - "$r" <<'PY'
from pathlib import Path
import runpy, sys
import numpy as np
import torch
sys.path.insert(0, "compact")
from golf import encode
from sushi_cnn import load
from train_cnn import validate

torch.set_num_threads(2)
folder = Path(sys.argv[1])
model, cut = load(folder / "prune90.pt")
source = folder / "sushi.py"
source.write_bytes(encode(model, cut, 6))
predict = runpy.run_path(str(source))["sushi"]
data = np.load(folder / "train192.npz")
dev = data["fold"] == "dev"
hard = data["fold"] == "harddev"
y = data["y"][dev].astype(bool)
x = data["x"]
rgb = torch.from_numpy(np.concatenate([x[dev], x[hard]]))
images = rgb.permute(0, 3, 1, 2).cuda().float() / 255
z = torch.cat([predict(b)[0] for b in images.split(24)]).cpu().numpy()
cut += validate(z[:len(y)], y, z[len(y):])["threshold"]
source.write_bytes(encode(model, cut, 6))
print(cut, source.stat().st_size)
PY
```

保存した今回の重みがある場合は次のコマンドで再生成できる。検証しきい値を求め直す手順でも公開版とのバイト一致を確認した。

```sh
python compact/golf.py runs/round02/prune90.pt runs/round02/sushi.py --bits 6 --threshold -0.7504411935806274
cmp sushi.py runs/round02/sushi.py
sha256sum sushi.py
```

- 公開版 SHA-256　`203cc4f1aead69c04c2cecfcbad15430a215bc245267e9d8cf3cb4ba156aa643`
- 枝刈り後の重み SHA-256　`ce6c0bc1ae55a57c88e8664ef7e004fdca0015558ed7c604f591c34b420e8a09`
- ローカルの `runs/round02/` に各試行のログと重み、`frozen.json`、`golf-frozen.json`、`prune-frozen.json`、`prune-dev.log`、`prune-cpu.log`、`verified-golf.log` を保存した。前段の符号化時のハッシュとサイズは各候補の比較時点のもの。動画は `clip/sushi.mp4`、表示したデータは `clip/final.json`、初代の短縮版は `micro/sushi383.py`。これらの実験生成物はGitの管理対象外。
