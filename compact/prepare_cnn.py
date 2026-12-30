"""展開済みの Food-101 の学習用写真を、マニフェストの順に64×64へ変換する。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from pathlib import Path

import numpy as np

from sushi_cnn import read


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path, help="プロジェクトの manifest.csv")
    ap.add_argument("root", type=Path, help="train/sushi/ 以下に写真があるディレクトリ")
    ap.add_argument("--out", type=Path, default=Path("train64.npz"))
    args = ap.parse_args()
    with args.manifest.open(encoding="ascii", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["file"].startswith("train/")]

    def process(r):
        path = args.root / r["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError(f"写真が一致しません {path}")
        return read(path)

    with ThreadPoolExecutor(2) as pool:
        x = np.stack(list(pool.map(process, rows)))
    names = [r["file"] for r in rows]
    y = np.array([int(f.startswith("train/sushi/")) for f in names])
    np.savez(args.out, x=x, names=names, y=y, fold=[r["fold"] for r in rows])
    print(args.out, x.shape)


if __name__ == '__main__':
    main()
