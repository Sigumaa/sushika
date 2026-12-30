"""保存済みのしきい値でdevとharddevを採点する。"""

import argparse
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from sushi_cnn import load, scores
from train_cnn import validate


@torch.inference_mode()
def assess(path: Path, x: torch.Tensor, y: np.ndarray, benchmark: bool) -> None:
    model, threshold = load(path)
    if x.shape[-2:] != (model.size, model.size):
        raise ValueError(f"{path} の入力サイズは {model.size} です")
    print(
        f"{path.name}  入力 {model.size}  stride {model.first_stride}  "
        f"{sum(p.numel() for p in model.parameters())}個  {path.stat().st_size} B  "
        f"しきい値 {threshold:.6f}"
    )
    for views in [4, 1] if benchmark else [4]:
        predict = partial(scores, model) if views == 4 else model
        logits = torch.cat([predict(b) for b in x.split(64)]).numpy()
        m = validate(logits[: len(y)], y, logits[len(y) :], threshold)
        pos, neg, hard = int(y.sum()), int((~y).sum()), len(x) - len(y)
        print(
            f"{views}方向  寿司 {round(m['tpr'] * pos)}/{pos}  その他 {round(m['tnr'] * neg)}/{neg}  "
            f"BA {m['ba']:.4%}  ROC-AUC {m['auc']:.6f}  "
            f"刺身誤判定 {round((1 - m['hard_tnr']) * hard)}/{hard}"
        )
        if benchmark:
            durations = []
            for sample in x[:110].split(1):
                start = time.perf_counter_ns()
                predict(sample)
                durations.append(time.perf_counter_ns() - start)
            print(f"CPU 1枚の中央値 {np.median(durations[10:]) / 1e6:.3f} ms")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("weights", nargs="+", type=Path)
    ap.add_argument(
        "--benchmark", action="store_true", help="1方向と4方向を同じしきい値で計測"
    )
    args = ap.parse_args()
    torch.set_num_threads(2)
    d = np.load(args.dataset)
    dev = d["fold"] == "dev"
    hard = d["fold"] == "harddev"
    y = d["y"][dev].astype(bool)
    images = d["x"]
    x = (
        torch.from_numpy(np.concatenate([images[dev], images[hard]]))
        .permute(0, 3, 1, 2)
        .float()
        / 255
    )
    for path in args.weights:
        assess(path, x, y, args.benchmark)


if __name__ == "__main__":
    main()
