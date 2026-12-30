"""料理写真を64×64のRGB画像に縮め、小型CNNで寿司かどうかを判定する。"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn

DEFAULT = Path(__file__).with_name('sushi_cnn.pt')


class SushiCNN(nn.Module):
    """空間サイズは64 → 32 → 16 → 8 → 8 → 4 → 4 → 1。"""
    def __init__(self):
        super().__init__()
        modules = []
        layers = [(3, 16, 2, False), (16, 16, 1, True), (16, 24, 1, True),
                  (24, 24, 1, False), (24, 32, 1, True), (32, 32, 1, False)]
        for a, b, stride, pool in layers:
            modules.append(nn.Conv2d(a, b, 3, stride, 1, bias=False))
            if pool:
                modules.append(nn.MaxPool2d(2))
            modules.extend([nn.BatchNorm2d(b), nn.SiLU()])
        modules.extend([nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(.15), nn.Linear(32, 1)])
        self.net = nn.Sequential(*modules)

    def forward(self, x):
        x = (x - x.mean((2, 3), keepdim=True) * .7 - .15) * 4
        return self.net(x).flatten()


def read(path):
    with Image.open(path) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        return np.array(rgb.resize((64, 64), Image.Resampling.BILINEAR))


def load(path=DEFAULT):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = SushiCNN()
    model.load_state_dict(ck["state"])
    return model.eval(), ck["threshold"]


@torch.inference_mode()
def scores(model, x):
    """x は 0〜1 の float32、N×3×64×64 の RGB。4方向の平均ロジットを返す。"""
    return (model(x) + model(x.flip(3)) + model(x.mT) + model(x.mT.flip(3))) * .25


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("photos", nargs="+")
    ap.add_argument("--weights", type=Path, default=DEFAULT)
    args = ap.parse_args()
    torch.set_num_threads(2)
    model, threshold = load(args.weights)
    print(f"しきい値 {threshold:.5f}")
    for path in args.photos:
        x = torch.from_numpy(read(path)).permute(2, 0, 1).float()[None] / 255
        s = scores(model, x).item()
        print(f"{'寿司' if s > threshold else '寿司じゃない'} {s:.5f} {path}")


if __name__ == '__main__':
    main()
