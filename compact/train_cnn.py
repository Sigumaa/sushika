"""学習用のRGB配列から小型CNNを学習する。"""

import argparse
import copy
import time

import numpy as np
import torch
from sushi_cnn import SushiCNN, scores
from torch.nn import functional as F


def validate(
    s: np.ndarray,
    y: np.ndarray,
    other: np.ndarray | None = None,
    threshold: float | None = None,
) -> dict[str, float]:
    if not np.isfinite(s).all() or (other is not None and not np.isfinite(other).all()):
        raise ValueError("検証スコアに非有限値があります")
    if threshold is None:
        levels = np.unique(s)
        # 隣り合うfloat32の中点が上端に丸められても、同点群は分割しない。
        mid = 0.5 * (levels[1:] + levels[:-1])
        thresholds = (
            np.where(mid < levels[1:], mid, levels[:-1]) if mid.size else levels
        )
    else:
        thresholds = np.array([threshold], dtype=s.dtype)
    pos, neg = s[y], s[~y]
    tpr = (pos[:, None] > thresholds).mean(axis=0)
    tnr = (neg[:, None] <= thresholds).mean(axis=0)
    accuracy = (tpr + tnr) / 2
    imbalance = np.abs(tpr - tnr)
    metrics = {}
    if other is None:
        best = np.argmax(accuracy - 0.12 * imbalance)
    else:
        hard_tnr = (other[:, None] <= thresholds).mean(axis=0)
        best = np.argmax(accuracy - 0.125 * imbalance + 0.065 * (hard_tnr - tnr))
        metrics["hard_tnr"] = float(hard_tnr[best])
        metrics["hard_auc"] = float(
            (pos[:, None] > other).mean() + 0.5 * (pos[:, None] == other).mean()
        )
    return {
        **metrics,
        "auc": float((pos[:, None] > neg).mean() + 0.5 * (pos[:, None] == neg).mean()),
        "ba": float(accuracy[best]),
        "tpr": float(tpr[best]),
        "tnr": float(tnr[best]),
        "threshold": float(thresholds[best]),
    }


def augment(x: torch.Tensor, *, resample: bool = True) -> torch.Tensor:
    if torch.rand(1) < 0.5:
        x = x.flip(3)
    if torch.rand(1) < 0.5:
        x = x.flip(2)
    if torch.rand(1) < 0.5:
        x = x.mT
    # 平行移動、回転、拡大縮小を1回の補間で適用する。
    n = len(x)
    angle = torch.randn(n) * 0.19
    zoom = torch.rand(n, 2) * 0.37 + 0.72
    c = angle.cos()
    s = angle.sin()
    a = torch.stack([c, -s, s, c], 1).reshape(n, 2, 2) * zoom[:, None, :]
    a = torch.cat([a, (torch.rand(n, 2, 1) - 0.5) * 0.30], 2)
    # 再補間を省く場合も乱数の消費を揃え、同じ写真・色変化で比較する。
    if resample:
        grid = F.affine_grid(a.to(x.device), list(x.shape), align_corners=False)
        x = F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)
    # 彩度、明るさ、色味を変える。
    gray = x.mean(1, True)
    x = x + (x - gray) * torch.randn(n, 1, 1, 1, device=x.device) * 0.14
    x = (
        x * (1 + torch.randn(n, 1, 1, 1, device=x.device) * 0.10)
        + torch.randn(n, 3, 1, 1, device=x.device) * 0.025
    )
    return x.clamp(0, 1).contiguous(memory_format=torch.channels_last)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset")
    ap.add_argument("--width", type=int, choices=(1, 2), default=1)
    ap.add_argument("--depth", type=int, choices=(6, 8), default=6)
    ap.add_argument(
        "--share-tail", action="store_true", help="8層版の第6〜8層で畳み込みを共有"
    )
    ap.add_argument("--seed", type=int, default=427)
    ap.add_argument("--steps", type=int, default=3600)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--out", default="sushi_cnn.pt")
    args = ap.parse_args()
    torch.set_num_threads(2)
    print(args, flush=True)
    torch.manual_seed(args.seed)
    data = np.load(args.dataset)
    x = torch.from_numpy(data["x"]).permute(0, 3, 1, 2).float() / 255
    y = torch.from_numpy(data["y"]).float()
    x, y = x.to(args.device), y.to(args.device)
    fit = data["fold"] == "fit"
    pos = torch.from_numpy(np.flatnonzero(fit & (data["y"] == 1)))
    neg = torch.from_numpy(np.flatnonzero(fit & (data["y"] == 0)))
    dev = data["fold"] == "dev"
    val_x = x[dev]
    val_y = data["y"][dev].astype(bool)
    m = (
        SushiCNN(
            size=x.shape[-1],
            width=args.width,
            depth=args.depth,
            share_tail=args.share_tail,
        )
        .to(args.device)
        .to(memory_format=torch.channels_last)
    )
    ema = copy.deepcopy(m).eval().requires_grad_(False)
    print("parameters", sum(t.numel() for t in m.parameters()), flush=True)
    optimizer = torch.optim.AdamW(m.parameters(), lr=0.003, weight_decay=0.035)
    lr = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, 0.004, total_steps=args.steps, pct_start=0.08, cycle_momentum=False
    )
    start = time.monotonic()
    best = -1.0
    for i in range(1, args.steps + 1):
        indices = torch.cat(
            (pos[torch.randint(len(pos), (20,))], neg[torch.randint(len(neg), (28,))])
        )
        b = augment(x[indices])
        loss = F.binary_cross_entropy_with_logits(m(b), y[indices] * 0.96 + 0.02)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        lr.step()
        # 直近の変動を抑えるため、重みと正規化用の統計を移動平均する。
        with torch.no_grad():
            torch._foreach_lerp_(
                list(ema.parameters()), list(m.parameters()), max(0.028, 1 / i)
            )
            for src, dst in zip(m.buffers(), ema.buffers()):
                if src.is_floating_point():
                    dst.lerp_(src, max(0.08, 1 / i))
        if i % 200 == 0 or i in (50, args.steps):
            if not torch.isfinite(loss):
                raise ValueError("損失が非有限値です")
            logits = torch.cat([scores(ema, b) for b in val_x.split(64)]).cpu().numpy()
            metrics = validate(logits, val_y)
            key = metrics["auc"] * 0.7 + metrics["ba"] * 0.3
            if key > best:
                best = key
                torch.save(
                    {
                        "state": ema.state_dict(),
                        "step": i,
                        "seed": args.seed,
                        "size": m.size,
                        "width": m.width,
                        "depth": m.depth,
                        "share_tail": m.share_tail,
                        **metrics,
                    },
                    args.out,
                )
            print(
                i,
                round(time.monotonic() - start, 2),
                round(float(loss.detach()), 4),
                {k: round(v, 4) for k, v in metrics.items()},
                "*" if key == best else "",
                flush=True,
            )
    peak = torch.cuda.max_memory_allocated() if args.device == "cuda" else 0
    print(
        f"学習時間 {time.monotonic() - start:.2f}秒  ピークVRAM {peak / 2**20:.1f} MiB"
    )


if __name__ == "__main__":
    main()
