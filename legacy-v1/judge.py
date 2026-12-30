# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "Pillow>=10", "torch>=2.2"]
# ///
"""写真1枚ごとに同梱の396バイトを実行する。"""
import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps
import torch

CORE = Path(__file__).with_name("sushi.py")
PROGRAM = compile(CORE.read_bytes(), str(CORE), "exec")


def pixels(path):
    with Image.open(path) as photo:
        rgb = ImageOps.exif_transpose(photo).convert("RGB")
        return np.array(rgb.resize((48, 48), Image.Resampling.BILINEAR))


@torch.inference_mode()
def predict(rgb):
    """48×48×3, uint8 RGB -> (寿司かどうか, しきい値と比較するスコア)。"""
    if rgb.shape != (48, 48, 3) or rgb.dtype != np.uint8:
        raise ValueError("expected 48×48×3 uint8 RGB")
    x = torch.tensor(rgb, dtype=torch.float32).permute(2, 0, 1) / 255 * 8 - 4
    state = {"X": x}
    exec(PROGRAM, state)
    return bool(state["p"]), float(state["X"].mean())


def main():
    cli = argparse.ArgumentParser(description="料理の写真を寿司とそれ以外に分けます。")
    cli.add_argument("photos", nargs="+", type=Path, help="JPEG / PNG / WebP など")
    args = cli.parse_args()
    torch.set_num_threads(1)
    failed = False
    for photo in args.photos:
        try:
            yes, score = predict(pixels(photo))
        except (OSError, ValueError, Image.DecompressionBombError) as err:
            print(f"{photo} を読めませんでした ({err})", file=sys.stderr)
            failed = True
            continue
        print(f"{'🍣 寿司' if yes else '寿司じゃない'}  {score:.5f}  {photo}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
