"""同じ畳み込み核を巡回させる寿司判定器を蒸留する。"""

import argparse
import copy
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from distill import load_examples
from sushi_cnn import read
from torch import nn
from torch.nn import functional as F
from train_cnn import augment, validate

DIGITS = {3: 4, 4: 3, 9: 2}


class Shared(nn.Module):
    def __init__(
        self, width: int, blocks: int, depth: int, levels: int, height: int = 1
    ):
        super().__init__()
        if depth not in (7, 9, 11, 13) or blocks < 1 or (depth - 1) % blocks:
            raise ValueError("初層以外は共有する核を整数回繰り返してください")
        if width < 4:
            raise ValueError("幅は4以上です")
        if levels not in DIGITS or height not in (1, 3):
            raise ValueError("重みは3・4・9値、核の高さは1・3です")
        digits = DIGITS[levels]
        if blocks >= depth - 1 or (width * (3 + blocks * width) * height * 3) % digits:
            raise ValueError("共有回数と1文字に詰める重みの個数を確認してください")
        self.width, self.blocks, self.levels = width, blocks, levels
        self.weight = nn.Parameter(
            torch.randn(width, 3 + blocks * width, height, 3) * 0.39
        )
        self.norms = nn.ModuleList(nn.BatchNorm2d(width) for _ in range(depth))
        self.head = nn.Linear(width, 1)

    def rounded(self):
        r = (self.levels - 1) / 2
        return ((self.weight.clamp(-1, 1) * r + r).round() - r) / r

    def forward(self, x, amount=1.0):
        w = self.weight
        if amount:
            w = w + (self.rounded() - w).detach() * amount
        stem, *repeat = w.split([3] + [self.width] * self.blocks, 1)
        x = (x - x.mean((2, 3), True) * 0.7 - 0.15) * 4
        for i, norm in enumerate(self.norms):
            k = repeat[(i - 1) % self.blocks] if i else stem
            if i % 2:
                k = k.mT
            x = F.conv2d(x, k, padding="same")
            pool = i < 5 if len(self.norms) == 7 else i % 2 == 0
            if pool:
                x = F.max_pool2d(x, 2)
            x = F.silu(norm(x))
        return self.head(x.mean((2, 3))).flatten()


def views(x):
    return torch.cat((x, x.mT, x.flip(3), x.mT.flip(3)))


def literal(data: bytes) -> str:
    # raw文字列の末尾が奇数個のバックスラッシュの場合のみエスケープする。
    if (len(data) - len(data.rstrip(b"\\"))) % 2:
        return repr(data)
    return 'br"' + data.decode("ascii") + '"'


def packed_weights(w: torch.Tensor, levels: int) -> tuple[str, tuple[int, ...]]:
    digits = DIGITS[levels]
    places = tuple(levels**i for i in range(digits))
    codes = (w.cpu() + (levels - 1) / 2).round().long().reshape(
        -1, digits
    ) @ torch.tensor(places)
    # 復号は剰余を使うため、引用符や非表示文字を避けて下位桁を維持できる。
    codes[codes < 35] += levels**digits
    return literal(bytes(codes.tolist())), places


@torch.no_grad()
def coefficients(model: Shared):
    gains, shifts = [], []
    r = (model.levels - 1) / 2
    for norm in model.norms:
        assert isinstance(norm, nn.BatchNorm2d)
        assert norm.running_mean is not None and norm.running_var is not None
        gain = norm.weight / (norm.running_var + norm.eps).sqrt()
        gains.append(gain / r)
        shifts.append(norm.bias - norm.running_mean * gain)
    g, b = torch.stack(gains), torch.stack(shifts)
    # 倍率、切片、出力層をそれぞれ印字可能な91文字で表す。
    gs = max(1, int(45 / g.abs().max().clamp_min(1e-6)))
    bs = max(1, int(45 / b.abs().max().clamp_min(1e-6)))
    head = model.head.weight
    head = head * (45 / head.abs().max().clamp_min(1e-6))
    ab = torch.stack([g * gs, b * bs], 1).flatten(0, 1)
    return torch.cat([ab, head]).round().clamp(-45, 45), gs, bs


@torch.no_grad()
def export(
    model: Shared, val: torch.Tensor, labels: np.ndarray, *, eight: bool = False
):
    """量子化後のdev・harddevでしきい値を選び、1枚用の推論式にする。"""
    width, blocks = model.width, model.blocks
    h = model.weight.size(2)
    levels = model.levels
    r = (levels - 1) / 2
    a, gs, bs = coefficients(model)
    kernels = (model.rounded() * r + r).round() - r
    first, *cycle = kernels.split([3] + [width] * blocks, 1)
    # 入力3チャネルの初層だけ末尾に寄せると、同じ幅で分割できる。
    literal_w, places = packed_weights(torch.cat([*cycle, first], 1), levels)
    literal_a = literal(bytes((a + 80).flatten().long().tolist()))
    a = a.to(val.device).view(-1, width, 1, 1)
    seq = [first] + cycle * ((len(model.norms) - 1) // blocks)
    assert len(seq) == len(model.norms)
    z = []
    for block in val.split(16):
        x = views(block * 4 - 2)
        if eight:
            x = torch.cat([x, x.flip(2)])
        x -= x.mean((2, 3), True) * 0.7
        for i, k in enumerate(seq):
            side = 2 - i // 5 if len(seq) == 7 else 2 - i % 2
            x = F.max_pool2d(F.conv2d(x, k, padding=(h // 2, 1)), side).mT
            x = x * a[2 * i] / gs + a[2 * i + 1] / bs
            x *= x.sigmoid()
        z.append((x * a[-1]).sum((1, 2, 3)).view(-1, len(block)).sum(0))
    arr = torch.cat(z).cpu().numpy()
    n = len(labels)
    cut = round(validate(arr[:n], labels, arr[n:])["threshold"])
    metrics = validate(arr[:n], labels, arr[n:], cut)
    times = (len(model.norms) - 1) // blocks
    pad = "(0,1)" if h == 1 else "1"
    # 各段で倍率と切片を使い切るので、残りの行数は2×残り層数+1。
    pool = "1+(len(A)>5)" if len(seq) == 7 else "1+len(A)//2%2"
    flip = "X=cat([X,X.flip(2)])\n" if eight else ""
    source = f"""from torch import*
*W,k=Tensor([c//i%{levels} for c in {literal_w}for i in{str(places).replace(" ", "")}]).view({width},-1,{h},3).split({width},1)
A=Tensor([*{literal_a}]).view(-1,{width},1,1)-80
X=cat([X,X.mT])
X=cat([X,X.flip(3)])
{flip}X-=X.mean((2,3),0<1)*.7
for k in[k]+W*{times}:
 X=max_pool2d(conv2d(X,k-{r:g},None,1,{pad}),{pool}).mT*A[0]/{gs}+A[1]/{bs}
 X*=X.sigmoid()
 A=A[2:]
p=(X*A).sum()>{cut}"""
    return source.encode("ascii"), metrics, arr


def validation_pixels(dataset: Path, root: Path, size: int, device: str):
    """しきい値を選ぶ写真だけを元画像から推論時の大きさに縮小する。"""
    with np.load(dataset) as data:
        names, fold = data["names"], data["fold"]
    paths = [
        root / name for group in ("dev", "harddev") for name in names[fold == group]
    ]
    with ThreadPoolExecutor(6) as pool:
        rgb = np.stack(list(pool.map(lambda path: read(path, size), paths)))
    return torch.from_numpy(rgb).permute(0, 3, 1, 2).to(device).float() / 255


@torch.inference_mode()
def assess(model, val, labels, amount):
    z = (
        torch.cat([model(views(b), amount).view(4, -1).mean(0) for b in val.split(16)])
        .cpu()
        .numpy()
    )
    return validate(z[: len(labels)], labels, z[len(labels) :])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", type=Path)
    cli.add_argument("teacher", type=Path)
    cli.add_argument("--seed", type=int, default=804)
    cli.add_argument("--width", type=int, default=10)
    cli.add_argument("--height", type=int, default=1, choices=(1, 3))
    cli.add_argument("--blocks", type=int, default=3)
    cli.add_argument("--depth", type=int, default=7)
    cli.add_argument("--levels", type=int, default=9, choices=(3, 4, 9))
    cli.add_argument("--steps", type=int, default=6000)
    cli.add_argument(
        "--freeze", type=Path, help="指定モデルの核を固定し、正規化と出力層だけ追加学習"
    )
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument(
        "--export-size", type=int, help="推論時の入力辺。省略時は学習時と同じ"
    )
    cli.add_argument("--eight", action="store_true", help="出力時の推論を8方向に増やす")
    cli.add_argument(
        "--no-sashimi",
        action="store_true",
        help="対照実験用に刺身5枚を他の負例で置き換える",
    )
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.out.suffix != ".pt" or args.steps < 1:
        cli.error("--out に .pt ファイル、--steps に正の回数を指定してください")
    print(args, flush=True)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    x, y, pos, neg, sashimi, val, dev_y, target = load_examples(
        args.dataset, args.teacher, args.device
    )
    if args.no_sashimi:
        sashimi = neg
    config = {
        "width": args.width,
        "blocks": args.blocks,
        "depth": args.depth,
        "levels": args.levels,
        "height": args.height,
    }
    frozen = args.freeze is not None
    if frozen:
        initial = torch.load(args.freeze, map_location="cpu", weights_only=True)
        config = initial["config"]
        val = validation_pixels(args.dataset, args.data, 160, args.device)
    model = Shared(**config).to(args.device).to(memory_format=torch.channels_last)
    if frozen:
        model.load_state_dict(initial["state"])
        model.weight.requires_grad_(False)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), weight_decay=0.01 if frozen else 0.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        0.008 if frozen else 0.009,
        total_steps=args.steps,
        pct_start=0.08,
        cycle_momentum=False,
    )
    start = time.monotonic()
    best = -1.0
    for step in range(1, args.steps + 1):
        idx = np.r_[
            pos[torch.randint(len(pos), (20,)).numpy()],
            neg[torch.randint(len(neg), (23,)).numpy()],
            sashimi[torch.randint(len(sashimi), (5,)).numpy()],
        ]
        batch = augment(x[idx], resample=step % (2 if frozen else 4) != 0)
        # 前半で連続重みを学び、後半は丸めを順次強くして最終格子へ移す。
        amount = 1.0 if frozen else min(1.0, max(0.0, (step / args.steps - 0.35) / 0.3))
        z = model(batch, amount)
        hard = F.binary_cross_entropy_with_logits(z, y[idx] * 0.98 + 0.01)
        soft = F.binary_cross_entropy_with_logits(z / 1.6, target[idx])
        loss = 0.4 * hard + 0.6 * 1.6**2 * soft
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        if not frozen:
            with torch.no_grad():
                model.weight.clamp_(-1, 1)
                torch._foreach_lerp_(
                    list(ema.parameters()),
                    list(model.parameters()),
                    max(0.025, 1 / step),
                )
                for src, dst in zip(model.buffers(), ema.buffers()):
                    if src.is_floating_point():
                        dst.lerp_(src, max(0.06, 1 / step))
        if step % (350 if frozen else 400) == 0 or step in (100, args.steps):
            if frozen:
                _, m, _ = export(model, val, dev_y)
            else:
                m = assess(ema, val, dev_y, amount)
            key = (
                0.45 * m["auc"]
                + 0.28 * m["ba"]
                + 0.2 * m["hard_auc"]
                + 0.07 * m["hard_tnr"]
            )
            if amount == 1 and key > best:
                best = key
                torch.save(
                    dict(
                        config=config,
                        state=(model if frozen else ema).state_dict(),
                        step=step,
                        seed=args.seed,
                        no_sashimi=args.no_sashimi,
                        size=x.shape[-1],
                        **m,
                    ),
                    args.out,
                )
            print(
                step,
                round(time.monotonic() - start, 2),
                round(amount, 2),
                {k: round(v, 4) for k, v in m.items()},
                "*" if best == key else "",
                flush=True,
            )
    print(
        "peak MiB",
        torch.cuda.max_memory_allocated() / 2**20 if args.device == "cuda" else 0,
    )
    chosen = torch.load(args.out, map_location="cpu", weights_only=True)
    ema.load_state_dict(chosen["state"])
    size = args.export_size or x.shape[-1]
    if val.shape[-1] != size:
        val = validation_pixels(args.dataset, args.data, size, args.device)
    if args.export_size:
        # 解像度別に保存済みの重みを読み直したときと同じ配置でしきい値を求める。
        ema.to(memory_format=torch.contiguous_format)
    source, metrics, _ = export(ema, val, dev_y, eight=args.eight)
    dest = args.out.with_suffix(".py")
    dest.write_bytes(source)
    print(dest, len(source), "B", metrics)


if __name__ == "__main__":
    main()
