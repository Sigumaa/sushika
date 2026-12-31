"""Food-101 の同じ写真で349バイト版と比較用の候補を採点する。"""

import argparse
import csv
import hashlib
import runpy
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from sushi_cnn import read


def comparison(source: bytes) -> bytes:
    """重み文字列の2文字だけ違う419枚正解の候補を復元する。"""
    a, b = b"1q:1&e]h:eor$eJ", b"1):1&e]h:eor$dJ"
    if source.count(a) != 1:
        raise ValueError("対象の重みが見つかりません")
    return source.replace(a, b)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", action="store_true", help="検証用の770枚も採点")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    source = Path("sushi349.py").read_bytes()
    if len(source) != 349:
        raise ValueError("sushi349.py の改行コードと末尾改行を確認してください")
    with TemporaryDirectory() as directory:
        prior = Path(directory) / "candidate.py"
        prior.write_bytes(comparison(source))
        evaluate(prior, args.dev)


def evaluate(prior: Path, dev: bool) -> None:
    models = {"349 B": "sushi349.py", "349 B (419)": str(prior), "378 B": "sushi378.py"}
    groups = {"test": 500, "fresh": 225, "extra": 2250}
    if dev:
        groups.update(dev=650, harddev=120)
    with Path("manifest.csv").open(encoding="ascii", newline="") as f:
        rows = list(csv.DictReader(f))
    for group, total in groups.items():
        selected = [row for row in rows if row["fold"] == group]
        if len(selected) != total:
            raise ValueError(f"{group} の枚数が一致しません")
        counts = {name: Counter() for name in models}
        changes: Counter[tuple[bool, bool]] = Counter()
        for row in selected:
            path = Path("data") / row["file"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"画像が一致しません {path}")
            sushi = path.parent.name == "sushi"
            rgb = torch.from_numpy(read(path, 192))
            x = rgb[None].permute(0, 3, 1, 2).float() / 255 * 4 - 2
            correct = {}
            for name, model in models.items():
                scope = runpy.run_path(model, init_globals={"X": x.clone()})
                correct[name] = bool(scope["p"].item()) == sushi
                if correct[name]:
                    counts[name][sushi] += 1
            changes[correct["349 B (419)"], correct["349 B"]] += 1
        for name, tally in counts.items():
            print(
                f"{group:8} {name:12} {tally.total():4}/{total}"
                f"  寿司 {tally[True]}  その他 {tally[False]}"
            )
        if group == "test":
            print(
                f"2文字の変更で正解に {changes[False, True]} 枚、誤りに {changes[True, False]} 枚"
            )


if __name__ == "__main__":
    main()
