# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "Pillow>=10", "onnxruntime>=1.20"]
# ///
"""実行例  uv run judge.py samples/Sushi_edokyo.jpg samples/sashimi.jpg"""

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

MODEL = Path(__file__).with_name("sushi.onnx")


def open_model(path=MODEL, threads=2):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def pixels(path, size=224):
    with Image.open(path) as im:
        return np.asarray(
            ImageOps.exif_transpose(im)
            .convert("RGB")
            .resize((size, size), Image.Resampling.BILINEAR)
        )


def margin(session, rgb):
    return float(session.run(["margin"], {"image": rgb[None]})[0][0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", nargs="+", type=Path)
    parser.add_argument("--model", type=Path, default=MODEL)
    args = parser.parse_args()
    sess = open_model(args.model)
    size = int(sess.get_inputs()[0].shape[1])
    errors = 0
    for photo in args.photos:
        try:
            value = margin(sess, pixels(photo, size))
        except (OSError, ValueError, Image.DecompressionBombError) as e:
            print(f"読み込めませんでした　{photo}　{e}")
            errors += 1
            continue
        print(f"{'寿司' if value > 0 else '寿司じゃない'}　{value:+.4f}　{photo}")
    return int(errors > 0)


if __name__ == "__main__":
    raise SystemExit(main())
