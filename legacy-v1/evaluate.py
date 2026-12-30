"""同梱の推論コードそのものを各写真に対して実行し、結果と照合する。"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from judge import CORE, predict


def run(path):
    torch.set_num_threads(1)
    with np.load(path, allow_pickle=False) as d:
        names, y, fold = d["names"], d["y"], d["fold"]
        results = [predict(im) for im in d["x"]]
    p, scores = map(np.asarray, zip(*results))
    both = fold == "test"
    pos = y == 1
    neg = (y == 0) & both
    sashimi = np.array([s.split("/")[1] == "sashimi" for s in names])
    print("Python", CORE.stat().st_size, "bytes")
    print(f"寿司 {p[pos].sum()}/{pos.sum()}　その他 {(~p[neg]).sum()}/{neg.sum()}")
    print(f"正解 {(p[both] == y[both]).sum()}/{both.sum()} ({(p[both] == y[both]).mean():.1%})")
    print(f"追加分を含む刺身の誤判定 {p[sashimi].sum()}/{sashimi.sum()}")
    with Path(__file__).with_name("predictions.csv").open(encoding="ascii", newline="") as f:
        rows = list(csv.DictReader(f))
    if [row["file"] for row in rows] != list(names):
        raise ValueError("写真の並びか枚数が違います")
    expected = np.array([int(r["prediction"]) for r in rows])
    print(f"保存済みの判定と違う写真 {(p != expected).sum()} 枚")
    if not np.array_equal(p, expected):
        raise SystemExit(1)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("test", type=Path, nargs="?", default=Path("test.npz"))
    run(cli.parse_args().test)
