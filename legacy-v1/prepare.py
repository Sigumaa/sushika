"""実験で使った Food-101 の一部を取得し、同じ順序で配列に変換する。"""
import argparse
import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from pathlib import Path
import time
import urllib.request
import zlib

import numpy as np
from judge import pixels

URL = "https://storage.googleapis.com/ztm_tf_course/food_vision/101_food_classes_all_data.zip"
MANIFEST = Path(__file__).with_name("manifest.csv")


def read_range(start, end):
    header = {"Range": f"bytes={start}-{end - 1}", "Accept-Encoding": "identity"}
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(URL, headers=header), timeout=90) as r:
                if r.status != 206 or not r.headers.get("Content-Range", "").startswith(
                    f"bytes {start}-{end-1}/"
                ):
                    raise ValueError("サーバーが指定した範囲を返しませんでした")
                data = r.read(end - start + 1)
                if len(data) != end - start:
                    raise OSError("受信データが途中で切れました")
                return data
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def ensure_group(rows, root):
    pending = []
    for row in rows:
        location = root / row["file"]
        if location.exists():
            if hashlib.sha256(location.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"別のファイルがあるため中断しました {location}")
            continue
        pending.append((row, location))
    if not pending:
        return
    start = min(int(r["offset"]) for r, _ in pending)
    end = max(int(r["offset"]) + int(r["length"]) for r, _ in pending)
    block = read_range(start, end)
    for r, path in pending:
        offset = int(r["offset"]) - start
        payload = block[offset:offset + int(r["length"])]
        data = zlib.decompress(payload, -15) if r["method"] == "8" else payload
        if hashlib.sha256(data).hexdigest() != r["sha256"]:
            raise ValueError(f"データの一致を確認できませんでした {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as output:
            output.write(data)


def prepare(part, root, out, workers):
    with MANIFEST.open(encoding="ascii", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["file"].startswith(part + "/")]
    groups = defaultdict(list)
    for r in rows:
        groups[Path(r["file"]).parent].append(r)
    with ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(lambda g: ensure_group(g, root), groups.values()), 1):
            if i % 10 == 0 or i == len(groups):
                print(f"{part}  {i}/{len(groups)}", flush=True)
        names = [r["file"] for r in rows]
        x = np.stack(list(pool.map(lambda n: pixels(root / n), names)))
    y = np.array([int(Path(n).parent.name == "sushi") for n in names])
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / (part + ".npz"), x=x, y=y, names=names, fold=[r["fold"] for r in rows])
    print(f"{len(names)} 枚を変換しました")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("part", choices=["train", "test", "both"])
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("."))
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    for part in (["train", "test"] if args.part == "both" else [args.part]):
        prepare(part, args.root, args.out, args.workers)
