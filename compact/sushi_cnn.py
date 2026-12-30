"""料理写真を小型CNNの入力サイズに縮め、寿司かどうかを判定する。"""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn

DEFAULT = Path(__file__).with_name("sushi_cnn.pt")


class SushiCNN(nn.Module):
    """最初の縮小、幅、畳み込みの層数を指定する。"""

    def __init__(
        self,
        size: int = 64,
        first_stride: int = 2,
        width: int = 1,
        depth: int = 6,
        share_tail: bool = False,
    ) -> None:
        super().__init__()
        if depth not in (6, 8):
            raise ValueError("畳み込みの層数は6または8です")
        self.depth = depth
        self.size = size
        self.first_stride = first_stride
        self.width = width
        low, mid, high = 16 * width, 24 * width, 32 * width
        modules: list[nn.Module] = []
        layers = [
            (3, low, first_stride, False),
            (low, low, 1, True),
            (low, mid, 1, True),
            (mid, mid, 1, False),
            (mid, high, 1, True),
            (high, high, 1, False),
        ]
        if depth == 8:
            layers.extend([(high, high, 1, True), (high, high, 1, False)])
        for a, b, stride, pool in layers:
            modules.append(nn.Conv2d(a, b, 3, stride, 1, bias=False))
            if pool:
                modules.append(nn.MaxPool2d(2))
            modules.extend([nn.BatchNorm2d(b), nn.SiLU()])
        modules.extend(
            [
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Dropout(0.15),
                nn.Linear(high, 1),
            ]
        )
        self.net = nn.Sequential(*modules)
        self.share_tail = False
        if share_tail:
            self.tie_tail()

    def tie_tail(self) -> None:
        """後段3層のうち第6層の畳み込みだけを再利用し、各層のBNは残す。"""
        if self.depth != 8:
            raise ValueError("重みの共有には8層が必要です")
        conv = [i for i, layer in enumerate(self.net) if isinstance(layer, nn.Conv2d)]
        self.net[conv[6]] = self.net[conv[7]] = self.net[conv[5]]
        self.share_tail = True

    def forward(self, x):
        x = (x - x.mean((2, 3), keepdim=True) * 0.7 - 0.15) * 4
        return self.net(x).flatten()


def read(path: str | Path, size: int = 64) -> np.ndarray:
    with Image.open(path) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        return np.array(rgb.resize((size, size), Image.Resampling.BILINEAR))


def load(
    path: str | Path = DEFAULT,
    *,
    first_stride: int | None = None,
    share_tail: bool = False,
) -> tuple[SushiCNN, float]:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    # 配布版のチェックポイントは入力64、最初のstride 2で固定。
    model = SushiCNN(
        ck.get("size", 64),
        first_stride or ck.get("first_stride", 2),
        ck.get("width", 1),
        ck.get("depth", 6),
    )
    model.load_state_dict(ck["state"])
    if share_tail or ck.get("share_tail", False):
        model.tie_tail()
    return model.eval(), ck["threshold"]


@torch.inference_mode()
def scores(model, x):
    """x は 0〜1 の float32、NCHW の RGB。4方向の平均ロジットを返す。"""
    return (model(x) + model(x.flip(3)) + model(x.mT) + model(x.mT.flip(3))) * 0.25


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("photos", nargs="+")
    ap.add_argument("--weights", type=Path, default=DEFAULT)
    args = ap.parse_args()
    torch.set_num_threads(2)
    model, threshold = load(args.weights)
    print(f"しきい値 {threshold:.5f}")
    for path in args.photos:
        x = (
            torch.from_numpy(read(path, model.size)).permute(2, 0, 1).float()[None]
            / 255
        )
        s = scores(model, x).item()
        print(f"{'寿司' if s > threshold else '寿司じゃない'} {s:.5f} {path}")


if __name__ == "__main__":
    main()
