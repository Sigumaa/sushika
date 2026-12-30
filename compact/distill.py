"""小型 CNN を初期値に、教師による予測と追加の刺身写真で学習を続ける。"""

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
from golf import quantize
from sushi_cnn import load, scores
from torch.nn import functional as F
from train_cnn import augment, validate


def load_examples(dataset: Path, teacher: Path | None, device: str):
    """学習用インデックス、検証用画像、パスと分割を照合した教師の予測を返す。"""
    d = np.load(dataset)
    x = torch.from_numpy(d["x"]).permute(0, 3, 1, 2).float() / 255
    y = torch.from_numpy(d["y"]).float()
    x, y = x.to(device), y.to(device)
    fold = d["fold"]
    use = (fold == "fit") | (fold == "hardfit")
    is_sushi = d["y"] == 1
    is_sashimi = np.array([s.startswith("train/sashimi/") for s in d["names"]])
    pos = np.flatnonzero(use & is_sushi)
    neg = np.flatnonzero(use & ~is_sushi & ~is_sashimi)
    sashimi = np.flatnonzero(use & is_sashimi)
    val = torch.cat((x[fold == "dev"], x[fold == "harddev"]))
    dev_y = is_sushi[fold == "dev"]
    print("train", len(pos), len(neg), len(sashimi), flush=True)
    target = None
    if teacher:
        labels = np.load(teacher)
        lookup = {s: i for i, s in enumerate(labels["paths"])}
        names = d["names"]
        if (
            len(lookup) != len(names)
            or len(lookup) != len(labels["paths"])
            or set(lookup) != set(names)
        ):
            raise ValueError("画像と教師のパスが一致しません")
        keys = np.array([lookup[s] for s in names])
        if not np.array_equal(fold, labels["fold"][keys]):
            raise ValueError("画像と教師の分割が異なります")
        raw = labels["logits"].reshape(-1)[keys]
        # 寿司と通常負例の中央値を +2.5 と -2.5 に合わせる。
        upper = float(np.median(raw[pos]))
        lower = float(np.median(raw[neg]))
        if not np.isfinite(raw[use]).all() or upper <= lower:
            raise ValueError("教師スコアの値または符号が不正です")
        t = torch.tensor(
            (raw - lower) * (5 / (upper - lower)) - 2.5, dtype=torch.float32
        )
        target = torch.sigmoid(t.clamp(-6, 6) / 1.6).to(device)
        print("teacher", lower, upper, flush=True)
    return x, y, pos, neg, sashimi, val, dev_y, target


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", type=Path, help="prepare_cnn.py の出力")
    cli.add_argument(
        "teacher", nargs="?", type=Path, help="省略時は正解ラベルだけで学習"
    )
    cli.add_argument("--seed", type=int, default=803)
    cli.add_argument(
        "--prune",
        type=int,
        choices=range(1, 100),
        metavar="PERCENT",
        help="第2層以降の畳み込み重みを指定割合まで段階的にゼロにする",
    )
    cli.add_argument(
        "--bits", type=int, choices=range(2, 9), help="量子化した畳み込みで追加学習"
    )
    cli.add_argument("--first-stride", type=int, choices=(1, 2))
    cli.add_argument(
        "--share-tail",
        action="store_true",
        help="8層版の第6層の畳み込みを第7、8層でも使用",
    )
    cli.add_argument(
        "--keep-quarter", action="store_true", help="4バッチに1回は再補間を省く"
    )
    cli.add_argument("--initial", type=Path, default=Path("sushi_cnn.pt"))
    cli.add_argument("--steps", type=int, default=2800)
    cli.add_argument("--out", type=Path, default=Path("student.pt"))
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = cli.parse_args()
    print(args, flush=True)
    torch.set_num_threads(2)
    model, _ = load(
        args.initial, first_stride=args.first_stride, share_tail=args.share_tail
    )
    model = model.train().to(args.device).to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    # 更新対象は丸める前の重み。訓練中の量子化幅を初期値から固定する。
    scales = {}
    if args.bits:
        limit = 2 ** (args.bits - 1) - 1
        for name, param in model.named_parameters():
            if param.ndim == 4:
                _, scale = quantize(param.detach(), args.bits)
                scales[name] = scale[:, None, None, None]
    torch.manual_seed(args.seed)
    x, y, pos, neg, sashimi, val, dev_y, target = load_examples(
        args.dataset, args.teacher, args.device
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.04)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.0022, total_steps=args.steps, pct_start=0.09, cycle_momentum=False
    )
    start = time.monotonic()
    best = -1.0
    masks = {}
    prune_end = max(1, args.steps * 3 // 5) if args.prune else 0
    for step in range(1, args.steps + 1):
        idx = np.r_[
            pos[torch.randint(len(pos), (20,)).numpy()],
            neg[torch.randint(len(neg), (22,)).numpy()],
            sashimi[torch.randint(len(sashimi), (6,)).numpy()],
        ]
        resample = not (args.keep_quarter and step % 4 == 0)
        batch = augment(x[idx], resample=resample)
        if scales:
            rounded = {}
            for name, weight in model.named_parameters():
                if name in scales:
                    scale = scales[name]
                    q = (weight.detach() / scale).round().clamp(-limit, limit) * scale
                    rounded[name] = weight + (q - weight).detach()
            output = torch.func.functional_call(model, rounded, batch)
        else:
            output = model(batch)
        loss = F.binary_cross_entropy_with_logits(output, y[idx] * 0.98 + 0.01)
        if target is not None:
            soft_loss = F.binary_cross_entropy_with_logits(output / 1.6, target[idx])
            loss = loss * 0.40 + soft_loss * (0.60 * 1.6**2)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        with torch.no_grad():
            if args.prune:
                if (step % 50 == 0 and step < prune_end) or step == prune_end:
                    ratio = args.prune / 100 * (1 - (1 - step / prune_end) ** 3)
                    for weight in model.parameters():
                        if weight.ndim == 4 and weight.shape[1] != 3:
                            k = max(1, round(weight.numel() * ratio))
                            cutoff = weight.abs().flatten().kthvalue(k).values
                            masks[weight] = weight.abs() <= cutoff
                for weight, mask in masks.items():
                    weight.masked_fill_(mask, 0)
            torch._foreach_lerp_(
                list(ema.parameters()), list(model.parameters()), 0.018
            )
            if masks:
                for param, avg in zip(model.parameters(), ema.parameters()):
                    if param in masks:
                        avg.masked_fill_(masks[param], 0)
            for src, dst in zip(model.buffers(), ema.buffers()):
                if src.is_floating_point():
                    dst.lerp_(src, 0.04)
        if step % 200 == 0 or step in (100, args.steps):
            if not torch.isfinite(loss):
                raise ValueError("損失が非有限値です")
            # しきい値を求めた重みをそのまま保存し、読み込み時にも再現する。
            candidate = ema
            if scales:
                candidate = copy.deepcopy(ema)
                for name, param in candidate.named_parameters():
                    if name in scales:
                        codes, factor = quantize(param, args.bits)
                        param.copy_(codes * factor[:, None, None, None])
            logits = (
                torch.cat([scores(candidate, b) for b in val.split(64)]).cpu().numpy()
            )
            values = validate(logits[: len(dev_y)], dev_y, logits[len(dev_y) :])
            key = (
                0.45 * values["auc"]
                + 0.28 * values["ba"]
                + 0.20 * values["hard_auc"]
                + 0.07 * values["hard_tnr"]
            )
            if step >= prune_end and key > best:
                best = key
                torch.save(
                    {
                        "state": candidate.state_dict(),
                        "step": step,
                        "seed": args.seed,
                        "size": x.shape[-1],
                        "first_stride": model.first_stride,
                        "width": model.width,
                        "depth": model.depth,
                        "share_tail": model.share_tail,
                        "bits": args.bits,
                        "prune": args.prune,
                        **values,
                    },
                    args.out,
                )
            print(
                step,
                round(time.monotonic() - start, 2),
                "loss",
                round(loss.item(), 5),
                {k: round(v, 4) for k, v in values.items()},
                "*" if key == best else "",
                flush=True,
            )
    peak = torch.cuda.max_memory_allocated() if args.device == "cuda" else 0
    print(
        f"学習時間 {time.monotonic() - start:.2f}秒  ピークVRAM {peak / 2**20:.1f} MiB"
    )


if __name__ == "__main__":
    main()
