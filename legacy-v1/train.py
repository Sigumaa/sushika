"""学習用データから寿司判定器を CPU で再学習する。

python train.py [train.npz] で実行。fit で重みを学習し、dev でしきい値を決める。
配布版の sushi.py を残すため、出力先は rebuilt.py とする。
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from encode import encode


def load_data(path):
    with np.load(path, allow_pickle=False) as data:
        x = torch.from_numpy(data["x"]).float().permute(0, 3, 1, 2) / 255
        labels = data["y"]
        y = torch.from_numpy(labels).float()
        # 検証用に残したファラフェルと同じ写真が学習用にもあるので除く。
        fit = (data["fold"] == "fit") & (data["names"] != "train/falafel/3882357.jpg")
        dev = data["fold"] == "dev"
    pos = np.flatnonzero(fit & (labels == 1))
    neg = np.flatnonzero(fit & (labels == 0))
    if not len(pos) or not len(neg) or set(labels[dev]) != {0, 1}:
        raise ValueError("fit と dev の両方に寿司と他の料理の画像が必要です。")
    return (x, y, pos, neg), (x[dev], y[dev])


def normalize(x):
    return (x - x.mean((2, 3), True) * .75 - .125) * 4


def batch(train, folded):
    x, y, pos, neg = train
    ids = np.r_[pos[torch.randint(len(pos), (32,)).numpy()],
                neg[torch.randint(len(neg), (32,)).numpy()]]
    images = x[ids]
    if torch.rand(1) < .5:
        images = images.flip(3)
    if torch.rand(1) < .5:
        images = images.flip(2)
    if torch.rand(1) < .5:
        images = images.mT if folded else images.transpose(2, 3)
    if not folded and torch.rand(1) < .4:
        i, j = torch.randint(0, 5, (2,)).tolist()
        images = images[:, :, i:i+44, j:j+44]
    gain, tint = (.085, .02) if folded else (.09, .022)
    images = images * (1 + torch.randn(len(images), 1, 1, 1) * gain)
    images = normalize(images + torch.randn(len(images), 3, 1, 1) * tint)
    return (images * 2 if folded else images), y[ids]


def quantize(w):
    # 重みを9段階に丸める。逆伝播では丸める前の重みにそのまま勾配を流す。
    return w + ((w * 5).round() / 5 - w).detach()


def warmup(train):
    torch.manual_seed(43)
    w = nn.Parameter(torch.randn(4, 6, 6, 1, 3) * .24)
    bias = nn.Parameter(torch.tensor([0.]))
    slope = nn.Parameter(torch.tensor([3.6]))
    optimizer = torch.optim.Adam([w, bias, slope], lr=.013)

    # 元の実験は全4300ステップ。選んだ3000ステップ目まで同じ学習率で再現する。
    for i in range(3000):
        q = i / 4300
        lr = .012 if q < .35 else (.006 if q < .62 else .0025)
        optimizer.param_groups[0]["lr"] = lr
        images, labels = batch(train, folded=False)
        with torch.no_grad():
            w.clamp_(-.8, .8)
        if q < .55:
            kernels = w + (torch.rand_like(w) - .5) * min(1, q * 2.5) / 5
        else:
            kernels = quantize(w)
        h = torch.cat([images, images], 1)
        for k in kernels:
            h = F.max_pool2d(F.conv2d(h, k, padding=(0, 0)), 2).transpose(2, 3)
            h = h.tanh()
        logits = h.mean((1, 2, 3)) * slope.exp() + bias
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (i + 1) % 500 == 0:
            print(f"学習 {i+1}/3000   損失={loss.item():.4f}", flush=True)
    return (w.detach() * 5).round().clamp(-4, 4) / 5


def predict(images, weights):
    for k in torch.split(weights, [3, 6, 6, 6], 1):
        images = F.max_pool2d(F.conv2d(images, k), 2).tanh().mT
    return images.mean((1, 2, 3))


def fine_tune(train, warm):
    torch.manual_seed(72)
    # 第1層には同じRGBを2組入力した。対応するフィルターを平均し、
    # 入力を2倍にすると、畳み込みの値を保ったまま重みを54個減らせる。
    first = (warm[0, :, :3] + warm[0, :, 3:]) * .5
    w = nn.Parameter(torch.cat([first, *warm[1:]], 1))
    bias = nn.Parameter(torch.tensor([-12.]))
    slope = nn.Parameter(torch.tensor([3.4]))
    optimizer = torch.optim.Adam([{"params": [w], "lr": .0015},
                                  {"params": [slope, bias], "lr": .004}])
    for i in range(1700):
        images, labels = batch(train, folded=True)
        with torch.no_grad():
            w.clamp_(-.8, .8)
        logits = predict(images, quantize(w)) * slope.exp() + bias
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (i + 1) % 500 == 0 or i == 1699:
            print(f"追加学習 {i+1}/1700   損失={loss.item():.4f}", flush=True)
    return quantize(w.detach().clamp(-.8, .8))


@torch.no_grad()
def choose_threshold(dev, weights):
    images, labels = dev
    images = normalize(images) * 2
    scores = (predict(images, weights) + predict(images.mT, weights)) / 2
    s = scores.double().numpy().ravel()
    y = labels.numpy().ravel()
    order = np.argsort(s)
    tpr = np.r_[1, 1 - y[order].cumsum() / sum(y)]
    tnr = np.r_[0, (1 - y[order]).cumsum() / sum(1 - y)]
    # 寿司と他の料理の正解率の平均を取り、両者の差が大きいほど少し減点する。
    metric = .5 * (tpr + tnr) - .075 * abs(tpr - tnr)
    cut = np.argmax(metric[1:-1]) + 1
    return float((s[order[cut]] + s[order[cut - 1]]) / 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="?", default=Path("train.npz"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    train, dev = load_data(args.data)
    weights = fine_tune(train, warmup(train))
    threshold = choose_threshold(dev, weights)
    source = encode(weights.numpy(), threshold)
    Path("rebuilt.py").write_bytes(source)
    print(f"検証用データでのしきい値 {threshold:.7f} → {threshold:.3f}   rebuilt.py（{len(source)}バイト）")


if __name__ == "__main__":
    main()
