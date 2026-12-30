"""ImageNet の特徴を固定し、料理写真で分類層を学習して ONNX に書き出す。"""

import argparse
import csv
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from torch import nn
from torchvision import models

HERE = Path(__file__).resolve().parent


class Encoder(nn.Module):
    def __init__(self, arch):
        super().__init__()
        if arch == "m":
            self.net = models.mobilenet_v3_large(
                weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2
            ).features
            self.stages = (6, 12, 15, 16)
        else:
            self.net = models.efficientnet_b0(
                weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1
            ).features
            self.stages = (3, 5, 7, 8)
        self.register_buffer("offset", torch.tensor([0.485, 0.456, 0.406]))
        self.register_buffer("scale", torch.tensor([0.229, 0.224, 0.225]))

    def forward(self, image):
        x = ((image.float() / 255 - self.offset) / self.scale).permute(0, 3, 1, 2)
        features = []
        for i, layer in enumerate(self.net):
            x = layer(x)
            if i in self.stages:
                features.append(x.mean((2, 3)))
        return torch.cat(features, dim=1)


def width(arch, mode):
    return -(960 if arch == "m" else 1280) if mode.endswith("last") else 40


class Judge(nn.Module):
    def __init__(self, encoders, mode, coef, bias):
        super().__init__()
        self.networks = nn.ModuleList([encoders[k] for k in "me" if k in mode])
        self.starts = [width(k, mode) for k in "me" if k in mode]
        self.register_buffer(
            "weight", torch.tensor(coef, dtype=torch.float32).view(-1, 1)
        )
        self.register_buffer("bias", torch.tensor([bias], dtype=torch.float32))

    def forward(self, image):
        vectors = [
            F.normalize(net(image)[:, i:], dim=1)
            for net, i in zip(self.networks, self.starts)
        ]
        return (torch.cat(vectors, dim=1) @ self.weight).flatten() + self.bias


def image_array(path):
    with Image.open(path) as image:
        return np.asarray(
            ImageOps.exif_transpose(image)
            .convert("RGB")
            .resize((224, 224), Image.Resampling.BILINEAR)
        )


@torch.inference_mode()
def extract(net, files, device, batch_size):
    net.eval().to(device, memory_format=torch.channels_last)
    vectors = []

    def get_batch(start):
        return np.stack([image_array(p) for p in files[start : start + batch_size]])

    with ThreadPoolExecutor(3) as pool:
        starts = range(0, len(files), batch_size)
        for i, batch in enumerate(pool.map(get_batch, starts)):
            vectors.append(net(torch.from_numpy(batch).to(device)).cpu().numpy())
            if i % 20 == 0:
                print(f"特徴を抽出中 {i + 1}/{len(starts)}", flush=True)
    return np.vstack(vectors)


def fit(x, y, sashimi, mask, penalty, C):
    # 画像枚数の多い「その他」が最適化を支配しないようクラス別に総重みを固定する。
    weights = np.zeros(len(y))
    for group, total in [(y, 0.5), (~y & ~sashimi, 0.5 - penalty), (sashimi, penalty)]:
        idx = mask & group
        weights[idx] = 1200 * total / idx.sum()
    reg = LogisticRegression(C=C, max_iter=600, tol=1e-6)
    reg.fit(x[mask], y[mask], sample_weight=weights[mask])
    return reg


def choose_threshold(scores, y, fold):
    cut = np.arange(-4, 4.01, 0.05)
    pos, neg = (fold == "dev") & y, (fold == "dev") & ~y
    tpr = (scores[pos, None] > cut).mean(0)
    tnr = (scores[neg, None] <= cut).mean(0)
    hard = (scores[fold == "harddev", None] <= cut).mean(0)
    obj = 0.5 * (tpr + tnr) - 0.05 * abs(tpr - tnr) + 0.04 * hard - 0.001 * abs(cut)
    i = np.argmax(obj)
    dev = fold == "dev"
    mistakes = (scores[fold == "harddev"] > cut[i]).sum()
    print(
        f"dev BA {(tpr[i] + tnr[i]) * 0.5:.4%}  TPR {tpr[i]:.4%}  TNR {tnr[i]:.4%}  "
        f"AUC {roc_auc_score(y[dev], scores[dev]):.6f}  harddev 誤判定 {mistakes}枚  "
        f"しきい値 {cut[i]:.2f}",
        flush=True,
    )
    return float(cut[i])


def teach(x, paths, fold, y, sashimi, train, out, penalty, C):
    # 各写真を学習に含めていない分類層から、蒸留用のスコアを受け取る。
    logits = np.empty(len(x))
    counts = np.zeros(len(x), dtype=int)
    splits = StratifiedKFold(5, shuffle=True, random_state=55)
    for _, val in splits.split(x, y.astype(int) + sashimi.astype(int) * 2):
        sel = train.copy()
        sel[val] = False
        reg = fit(x, y, sashimi, sel, penalty, C)
        logits[val] = reg.decision_function(x[val])
        np.add.at(counts, val, 1)
    if not (counts == 1).all() or not np.isfinite(logits).all():
        raise ValueError("全行について有限のOOF予測が1件ずつ必要です")
    if np.median(logits[train & y]) <= np.median(logits[train & ~y & ~sashimi]):
        raise ValueError("寿司側の教師スコアが低すぎます")
    np.savez(out, paths=paths, fold=fold, logits=logits)
    print(f"{out}  {x.shape}  C={C}  刺身の重み={penalty}", flush=True)


def export(nets, features, paths, fold, out, mode, C, penalty, teacher, teacher_v2):
    y = np.array(["/sushi/" in a for a in paths])
    sashimi = np.array(["/sashimi/" in a for a in paths])
    train = np.isin(fold, ["fit", "hardfit"])
    if teacher or teacher_v2:
        old = normalize(features["m"][:, -960:])
        if teacher:
            teach(old, paths, fold, y, sashimi, train, out / "teacher.npz", 0.08, 100)
        print("旧教師 960次元（学習全件で分類層を学習）")
        old_reg = fit(old, y, sashimi, train, 0.08, 100)
        choose_threshold(old_reg.decision_function(old), y, fold)
    x = np.concatenate(
        [normalize(features[k][:, width(k, mode) :]) for k in "me" if k in mode], axis=1
    )
    if teacher_v2:
        if x.shape != (len(paths), 2944):
            raise ValueError(f"v2特徴量の形状が不正です {x.shape}")
        teach(x, paths, fold, y, sashimi, train, out / "teacher-v2-oof.npz", penalty, C)
    print(f"v2 {x.shape[1]}次元（学習全件で分類層を学習）")
    reg = fit(x, y, sashimi, train, penalty, C)
    threshold = choose_threshold(reg.decision_function(x), y, fold)
    bias = float(reg.intercept_[0] - threshold)
    print(f"しきい値 {threshold:.3f} を分類層に反映します。出力が正なら寿司です。")
    model = Judge(nets, mode, reg.coef_[0], bias).eval().cpu()
    sample = torch.zeros((1, 224, 224, 3), dtype=torch.uint8)
    torch.onnx.export(
        model,
        (sample,),
        str(out / "sushi.onnx"),
        input_names=["image"],
        output_names=["margin"],
        opset_version=17,
        dynamo=False,
    )
    print(out / "sushi.onnx")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("rebuilt"))
    parser.add_argument("--device", choices=("cuda", "cpu", "auto"), default="auto")
    parser.add_argument(
        "--teacher", action="store_true", help="小型版の蒸留用データも生成"
    )
    parser.add_argument(
        "--teacher-v2", action="store_true", help="v2特徴量で蒸留用のOOF予測を生成"
    )
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    start = time.monotonic()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    device = (
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )
    with (HERE / "manifest.csv").open(encoding="ascii", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["file"].startswith("train/")]
    paths = np.array([r["file"] for r in rows])
    fold = np.array([r["fold"] for r in rows])
    if args.teacher_v2:
        with np.load(HERE / "teacher.npz") as reference:
            if not (
                np.array_equal(paths, reference["paths"])
                and np.array_equal(fold, reference["fold"])
            ):
                raise ValueError("旧教師と画像の順序または分割が異なります")
    files = [args.data / s for s in paths]
    mode, C, penalty = "meall", 12, 0.06
    nets, features = {}, {}
    for k in "me":
        if k in mode or (k == "m" and args.teacher):
            nets[k] = Encoder(k)
            features[k] = extract(nets[k], files, device, args.batch)
    with threadpool_limits(limits=1):
        export(
            nets,
            features,
            paths,
            fold,
            args.out,
            mode,
            C,
            penalty,
            args.teacher,
            args.teacher_v2,
        )
    peak = torch.cuda.max_memory_allocated() if device == "cuda" else 0
    print(
        f"実行時間 {time.monotonic() - start:.2f}秒  ピークVRAM {peak / 2**20:.1f} MiB"
    )


if __name__ == "__main__":
    main()
