# 寿司判定器の実験記録　2026-12-30

**128×128の小型CNNで446/500枚（89.2%）。** 配布小型版より15枚、3.0ポイント改善した。目安の90%まで4枚、精度優先版の93.6%まで22枚。教師だけを変更した比較では、明確な改善を確認できなかった。

## 1枚を判定する

展開先のプロジェクト直下で実行。検証時に選んだ W2-804 は128×128、109,793パラメーター、ONNX 448,456 B。写真を外部に送信せず、CPUで処理する。

```sh
.venv/bin/python judge.py --model runs/round01/W2-804.onnx samples/Sushi_edokyo.jpg
```

ONNXの出力は4方向の平均ロジットからしきい値を引いた値。正なら寿司。PyTorch版のCLIは引く前の値としきい値を表示する。配布重み、元のZIP、ブラウザデモは変更していない。

## 実測　固定テスト

4候補はテスト画像の取得前に固定した。64×64の教師比較は指定のseed 803。128×128の幅比較は各幅の検証スコアを平均し、最も高い共通seed 804を選択した。採用候補は検証BAとAUCが高いW2。しきい値、設定、重みのSHA-256は `runs/round01/selection.log`、ONNXを含む照合値は同じ場所の `SHA256SUMS` に記録した。

| モデル | 入力辺 | ONNXのB数 | 寿司正解 /250 | その他正解 /250 | 固定500枚 | 既存刺身の誤り /25 | 追加刺身の誤り /225 | 全100種の負例正解 /2,500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 配布小型版 | 64 | 120,270 | 217 | 214 | 431 (86.2%) | 6 | 82 | 2,167 |
| A-803 旧教師 | 64 | 120,270 | 217 | 215 | 432 (86.4%) | 9 | 89 | 2,171 |
| C-803 新教師 | 64 | 120,270 | 219 | 211 | 430 (86.0%) | 8 | 92 | 2,120 |
| W1-804 元の幅 | 128 | 120,272 | 220 | 226 | 446 (89.2%) | 8 | 79 | 2,161 |
| W2-804 幅2倍 | 128 | 448,456 | 220 | 226 | 446 (89.2%) | 6 | 71 | 2,214 |
| 配布v2 | 224 | 27,907,733 | 225 | 243 | 468 (93.6%) | 4 | 54 | 2,390 |

- **配布小型版 → W2**　正解に変わった写真26枚、誤りに変わった写真11枚。正解率差 +3.0ポイント、対応ありブートストラップ95%区間 +0.6〜+5.4ポイント。追加刺身の誤りは11枚減少。既存25枚は変化なし。
- **配布小型版 → W1**　30枚改善、15枚悪化。+3.0ポイント、95%区間 +0.4〜+5.6。ONNXは2 B増。広げた負例2,500枚では6枚悪化した。W1とW2の正解数は同じで、固定500枚の判定は20枚異なる。
- **A → C**　8枚改善、10枚悪化。−0.4ポイント、95%区間 −2.2〜+1.2。寿司が2枚増え、その他が4枚減った。検証での小差がこのテストで再現したとはいえない。
- 区間は同じ写真で正誤の差を取り、寿司・その他の層ごとに250件ずつ復元抽出して1万回集計したパーセンタイル区間（seed 803）。学習seedの変動や複数の比較による影響は含まない。過去に評価済みのFood-101に対する結果で、完全な未知集合での性能は未測定。
- 全候補でPyTorchとONNXの正負は2,975枚すべて一致した。マージンの最大絶対差はA、C、W1、W2の順に 5.53131e−5、7.1764e−5、8.96454e−5、8.03471e−5。配布小型版、配布v2、今回再学習したv2も各々の配布記録と全件一致した。
- 既存刺身25枚はtestの2枚とextraの23枚を含み、追加刺身225枚は別集合。負例2,500枚はtestの負例250枚とextraの2,250枚を含む。各列の合計には重複がある。

### 握りと巻き寿司の確認

配布小型版からW2に替え、寿司250枚のうち9枚を新たに正解し、6枚を新たに見逃した。評価後にこの15枚だけを目視した。改善した9枚はすべて巻き寿司やロールを含む。新たな見逃しは握りを含む3枚、巻き寿司の2枚、軍艦の1枚。盛り合わせを含み、Food-101の正解ラベルに寿司の種類の区別はない。種類別の再現率は算出していない。個々のテスト写真を使った再学習やしきい値調整は行っていない。

## 実測　モデル選択に使った検証

devは寿司150枚とその他500枚、harddevは刺身120枚。BAは寿司再現率とその他正解率の平均。4方向推論、保存済みのしきい値、CPUでの再採点に統一した。数値はA〜W2の各条件で追加学習seed 803・804・805の平均。配布版と初期学習の行は各1試行。BAの範囲は最小〜最大。学習時のGPUとCPUの丸めの差で一部の判定が1枚変わった。

| モデル | 入力辺 | パラメーター | .ptのB数 | BA % | BA範囲 % | 寿司 % | その他 % | 刺身誤り /120 | AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 配布の初期学習 | 64 | 27,825 | 124,745 | 82.20 | — | 84.00 | 80.40 | 94 | .8939 |
| 配布小型版 | 64 | 27,825 | 124,209 | 83.13 | — | 82.67 | 83.60 | 61 | .8989 |
| A 旧教師 | 64 | 27,825 | 123,673 | 82.67 | 82.43〜82.87 | 80.00 | 85.33 | 53.0 | .8996 |
| B 正解のみ | 64 | 27,825 | 123,673 | 82.03 | 81.30〜83.10 | 80.00 | 84.07 | 52.7 | .8930 |
| C 新教師 | 64 | 27,825 | 123,673 | 83.04 | 82.73〜83.37 | 79.56 | 86.53 | 50.3 | .8999 |
| C64-s1 最初の縮小を延期 | 64 | 27,825 | 125,429 | 84.47 | 84.17〜84.87 | 80.00 | 88.93 | 41.7 | .9045 |
| C96-s2 | 96 | 27,825 | 125,429 | 83.12 | 82.50〜83.50 | 75.78 | 90.47 | 37.0 | .9082 |
| C128-s2 | 128 | 27,825 | 125,473 | 84.24 | 84.10〜84.47 | 80.89 | 87.60 | 46.0 | .9149 |
| base128-w1 初期学習 | 128 | 27,825 | 125,365 | 85.03 | — | 84.67 | 85.40 | 87 | .9109 |
| base128-w2 初期学習 | 128 | 109,793 | 454,645 | 84.40 | — | 82.00 | 86.80 | 80 | .9140 |
| W1 元の幅で再学習後に蒸留 | 128 | 27,825 | 123,781 | 84.26 | 83.83〜84.63 | 83.78 | 84.73 | 47.7 | .9148 |
| W2 幅2倍で再学習後に蒸留 | 128 | 109,793 | 452,549 | 85.69 | 85.20〜86.20 | 85.78 | 85.60 | 46.3 | .9306 |

.ptは保存ファイル全体のバイト数。名前、付随情報、シリアライズの影響を含む。選択したW2-804単体の検証BAは86.20%、寿司129/150、その他432/500、刺身誤り44/120、AUC .9303。配布小型版の固定テスト86.2%とは別の集計。

### 教師の比較

各教師の検証時はfitとhardfitの全6,669枚で分類層を学習し、`train.py` で同じ基準によりしきい値を選択した。蒸留用は別途5分割のOOF予測を使用した。

| 教師 | 特徴次元 | C | 刺身の重み | しきい値 | dev BA | 寿司 | その他 | 刺身誤り /120 | AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MobileNetV3-Large 最終層 | 960 | 100 | .08 | −.45 | 91.37% | 87.33% | 95.40% | 25 | .9648 |
| v2 両モデルの各3段階 | 2,944 | 12 | .06 | −.25 | 93.00% | 90.00% | 96.00% | 24 | .9712 |

### 解釈と次の実験

- 教師のBAは+1.63ポイント。小型CNNではA→CのBAが3シードすべてで上がり、平均+0.38ポイント。AUCの差は約+.0003。B→Cは+1.01ポイント。新教師の特徴と分類層の設定は一緒に変更している。
- 配布の初期重みからC→C128-s2は平均+1.20ポイント、C→C64-s1は+1.42ポイント。C96-s2では刺身の誤判定が最も少なかった一方、寿司の再現率が75.78%に下がった。
- 128で初期学習したW1→W2は平均+1.43ポイント。幅ごとに初期学習は1回だけなので、初期値による差は残る。固定500枚で配布版から伸びた3ポイントには、教師、解像度、初期学習、seedなど複数の変更が含まれる。
- 次の実験はW1の幅と128入力を維持し、最初のstrideを2から1へ変更する。64で改善がみられた設定が128でも有効か、同じ初期重み・3シードで検証する。新しい評価用の寿司は握りと巻き寿司を分けて集計できる形で確保する。今回のテスト画像を選定に使わない。

## 学習条件と時間

WSL2 Ubuntu 24.04、Ryzen 9 9900X、RTX 5080 16,303 MiB（計算能力12.0）、NVIDIA 610.57.01、Python 3.14.0、PyTorch 2.16.0+cu132、Torchvision 0.29.2+cu132、CUDA 13.2。畳み込みと逆伝播、更新、検証、保存・再読込を確認した。混合精度は使用していない。

- SHA-256照合済みの学習側7,440枚、評価側2,975枚を使用。初期学習はfit 6,099枚。蒸留はfitとhardfitの寿司600、刺身625、その他5,444の計6,669枚。duplicateの1枚はマニフェストに従って除外。dev、harddev、test、extra、freshは学習対象外。
- 新教師は224×224で凍結したMobileNetV3-Large V2とEfficientNet-B0 V1の特徴から各40次元を除き、別々にL2正規化して連結。全7,440行を寿司・刺身・その他の3群で層化し、5分割（shuffle、seed 55）。各行の予測に使う分類層はその分割を除いた学習行だけで訓練。全行1回ずつ、パス順、分割、有限性、符号を検査。教師比較・書き出しを含め18.74秒、最大352.1 MiB。
- A、B、C、C64-s1、C96-s2、C128-s2は同じ配布初期重みから開始。C系は新教師を使用。最初の畳み込みのstrideはC64-s1だけ1、他は2。各入力は元写真から直接作成。W1、W2は128で各1回、seed 427、3,600ステップの初期学習を行った後、新教師で蒸留した。W2はチャネル数32、32、48、48、64、64。
- 追加学習8条件×3シードの24試行。各2,800ステップ、寿司20・通常負例22・刺身6枚。AdamW、最大学習率.0022、OneCycleLR、データ拡張、EMA、正解ラベル.01/.99は共通。AとC系、W1、W2の損失は `0.40 × 正解損失 + 0.60 × 1.6² × 教師損失`。Bは正解損失の係数を1にしたため正解項の係数は2.5倍。実際の更新量は勾配とAdamWの状態にも依存し、一定倍率にはならない。
- 保存前のしきい値は `BA − .125 × |TPR − TNR| + .065 × (hard_TNR − TNR)` が最大の境界。保存ステップは `.45 × AUC + .28 × BA + .20 × hard_AUC + .07 × hard_TNR` が最大の検証時点。hard_AUCはdevの寿司とharddevの刺身を比較。同点スコアの途中は選択せず、AUCは同点を0.5とした。

| 条件 | 平均学習秒 | 最大確保MiB | 1方向 BA % | 4方向 BA % |
|---|---:|---:|---:|---:|
| A | 10.38 | 442.7 | 81.76 | 82.67 |
| B | 8.91 | 442.7 | 79.47 | 82.03 |
| C | 10.08 | 442.7 | 81.83 | 83.04 |
| C64-s1 | 11.87 | 506.2 | 81.79 | 84.47 |
| C96-s2 | 10.81 | 955.4 | 81.91 | 83.12 |
| C128-s2 | 12.69 | 1,685.1 | 82.99 | 84.24 |
| W1 | 10.92 | 1,685.1 | 82.61 | 84.26 |
| W2 | 13.24 | 1,756.0 | 84.64 | 85.69 |

学習秒数は追加学習ループの検証・保存を含み、プロセス起動と画像準備を除く。最大確保量はPyTorchの `max_memory_allocated`。初期学習はW1が13.20秒・1,651.5 MiB、W2が17.60秒・1,733.7 MiB。

CPU推論は写真1枚ずつ、画像読込・変換を除き、2スレッドで10回予熱後100回の中央値を記録。W2-804は1方向0.738 ms、4方向4.847 ms。W1-804は0.464 ms、2.500 ms。1方向にも4方向のしきい値をそのまま適用した。並行負荷で時間が変わるため目安とする。

## 追試

実行結果は `runs/round01/` に保存した。各試行の.logと.pt、教師と各解像度の.npz、4候補の.onnx、`metrics.csv`、`bench*.log`、`final-*.log`、`pairs.log` を参照。生成物と画像はGit対象外。重みは選択時点のEMAを含み、オプティマイザーの途中状態は含まない。完了した試行はそのまま再利用し、未完了の試行は各初期重みから実行する。

### 環境とデータ

今回のWSLでは一般のLinux向け580系とWSL向け610系のライブラリが混在し、CUDA初期化時に異常終了した。システムの設定は変更していない。この端末でPyTorchを使う場合はテスト時も含め、以下のシェルでWSL側を優先する。ドライバー更新でパスが変わった場合は `/usr/lib/wsl/drivers/` 内の対応ディレクトリを確認する。

```sh
# リポジトリのルートで実行する
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:/usr/lib/wsl/drivers/nv_dispig.inf_amd64_cc526ccc3287f5cd
uv sync --locked
uv pip check
source .venv/bin/activate
nvidia-smi
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name()); m=torch.nn.Conv2d(3,16,3).cuda(); m(torch.randn(16,3,64,64,device="cuda")).square().mean().backward(); torch.cuda.synchronize(); assert torch.isfinite(m.weight.grad).all()'
r=runs/repeat01
mkdir -p "$r"
python prepare.py train
for size in 64 96 128; do
  python compact/prepare_cnn.py manifest.csv data --size $size --out "$r/train$size.npz"
done
python compact/compare_dev.py "$r/train64.npz" compact/sushi_cnn.pt compact/student.pt
python compact/train_cnn.py "$r/train64.npz" --device cuda --steps 20 --out "$r/smoke-base.pt"
python compact/distill.py "$r/train64.npz" teacher.npz --initial compact/sushi_cnn.pt --device cuda --steps 20 --out "$r/smoke-student.pt"
python -u train.py --device cuda --teacher-v2 --out "$r" > "$r/teacher.log" 2>&1
```

### 比較実験

同じシェルで実行。実測時はA〜C、解像度、幅の順にGPUを1試行ずつ使用した。演算の非決定性と保存形式の変更により、再実行時の値やバイト数が変わることがある。

```sh
for seed in 803 804 805; do
  for model in A B C; do
    case $model in
      A) teacher=teacher.npz ;;
      B) teacher='' ;;
      C) teacher=$r/teacher-v2-oof.npz ;;
    esac
    name=$r/$model-$seed
    python compact/distill.py $r/train64.npz $teacher --initial compact/sushi_cnn.pt --device cuda --seed $seed --out $name.pt >$name.log 2>&1
    echo $name
    grep ' \*$' $name.log | tail -1
    tail -1 $name.log
  done
done
for seed in 803 804 805; do
  for size in 96 128 64; do
    stride=2
    if [ "$size" = 64 ]; then stride=1; fi
    name=$r/C$size-s$stride-$seed
    python compact/distill.py $r/train$size.npz $r/teacher-v2-oof.npz --initial compact/sushi_cnn.pt --device cuda --seed $seed --first-stride $stride --out $name.pt >$name.log 2>&1
    echo $name
    grep ' \*$' $name.log | tail -1
    tail -1 $name.log
  done
done
for width in 1 2; do
  base=$r/base128-w$width
  python compact/train_cnn.py $r/train128.npz --width $width --device cuda --out $base.pt >$base.log 2>&1
  grep ' \*$' $base.log | tail -1
  tail -1 $base.log
done
for seed in 803 804 805; do
  for width in 1 2; do
    name=$r/W$width-$seed
    python compact/distill.py $r/train128.npz $r/teacher-v2-oof.npz --initial $r/base128-w$width.pt --device cuda --seed $seed --out $name.pt >$name.log 2>&1
    echo $name
    grep ' \*$' $name.log | tail -1
    tail -1 $name.log
  done
done

taskset -c 14,16 python compact/compare_dev.py $r/train64.npz --benchmark compact/sushi_cnn.pt compact/student.pt $r/[ABC]-*.pt $r/C64-s1-*.pt
taskset -c 14,16 python compact/compare_dev.py $r/train96.npz --benchmark $r/C96-s2-*.pt
taskset -c 14,16 python compact/compare_dev.py $r/train128.npz --benchmark $r/C128-s2-*.pt $r/base128-w*.pt $r/W*.pt
```

### 固定した4候補の評価

以下は今回の保存済み重みを照合し、再採点する手順。再学習した重みを使う場合は、テストを開く前に検証結果から候補としきい値を固定し、別の出力先に `python compact/export_onnx.py 重み.pt 出力.onnx` で書き出す。

```sh
r=runs/round01
sha256sum --check "$r/SHA256SUMS"
python prepare.py test
for name in A-803 C-803 W1-804 W2-804; do
  python evaluate.py --small --model "$r/$name.onnx" --weights "$r/$name.pt"
done
python evaluate.py --small --weights compact/student.pt
python evaluate.py
python evaluate.py --model "$r/sushi.onnx"
```

### 変更とチェック

- `train.py` にv2のOOF予測と教師比較を追加。`compact/train_cnn.py` と `compact/distill.py` で検証指標の計算を共有し、seed、正解ラベルのみの学習、幅、最初のstrideを指定可能にした。
- `compact/sushi_cnn.py`、`compact/prepare_cnn.py`、`compact/compare_dev.py`、`compact/export_onnx.py`、`judge.py` は入力サイズに対応。`evaluate.py` は全件の一致と対応ありブートストラップを検査する。
- `pyproject.toml`、`uv.lock`、`.python-version`、`.gitignore` と `tests/` を追加。以下の検査はすべて通過し、テスト16件が成功した。既存のscikit-learnのC指定とTorchScriptのONNX出力に非推奨警告、一部の写真にEXIFタグの警告が発生した。評価から除外した写真はない。

```sh
uv run ruff format --check train.py judge.py evaluate.py compact tests
uv run ruff check train.py judge.py evaluate.py compact tests
uv run mypy train.py judge.py evaluate.py tests/test_teacher.py tests/test_evaluate.py
uv run mypy compact tests/test_distill.py tests/test_resolution.py
uv run pytest -q
```
