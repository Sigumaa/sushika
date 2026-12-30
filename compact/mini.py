"""270個の9値の重みを使い、396バイト以内の寿司判定器を書き出す。"""

import argparse
from pathlib import Path

import numpy as np
import torch
from distill import load_examples
from shared import literal, validation_pixels, views
from torch.nn import functional as F
from train_cnn import validate


def predict(x, weight, repeats, channels, center=0.7):
    """各段で画像の代わりに核を転置し、同じ入力をバッチで処理する。"""
    first, second, stem = weight.split(6, 1)
    x = x - x.mean((2, 3), True) * center
    for i, k in enumerate([stem] + [first, second] * repeats):
        x = F.conv2d(x, k.mT if i % 2 else k)
        if i < 4:
            x = F.max_pool2d(x, 2)
        x = F.silu(F.group_norm(x, 1))
    return x[:, :channels]


@torch.no_grad()
def scores(val, weight, repeats, channels, center, *, training=False):
    parts = []
    for b in val.split(32):
        x = views(b)
        x = (x - 0.5) * (5 if training else 4)
        out = predict(x, weight, repeats, channels, center)
        if training:
            parts.append(out.mean((1, 2, 3)).view(4, -1).mean(0))
        else:
            parts.append(out.sum((1, 2, 3)).view(4, -1).sum(0))
    return torch.cat(parts).cpu().numpy()


def encode(
    weight: torch.Tensor, cut: int, size: int, repeats: int, channels: int, center: int
) -> bytes:
    """重みの前半と後半を組にし、9進2桁ずつ印字可能なASCIIで保存する。"""
    if (
        size not in (160, 192, 224, 256)
        or repeats not in (3, 4)
        or channels not in (1, 2, 3)
        or center not in (6, 7, 8)
    ):
        raise ValueError("入力辺・反復回数・出力チャネル・中心化係数を確認してください")
    if weight.shape != (6, 15, 1, 3) or not torch.equal(
        weight, weight.round().clamp(-4, 4)
    ):
        raise ValueError("畳み込みには−4〜4の整数270個を指定してください")
    # 前半を上位桁にすると、配布版の重みにはバックスラッシュが現れない。
    hi, lo = (weight.flatten().long().cpu() + 4).chunk(2)
    codes = hi * 9 + lo
    codes[codes < 35] += 81
    packed = literal(bytes(codes.tolist()))
    if "\\" not in packed:
        packed = packed.replace('br"', 'b"', 1)
    # 有効畳み込みで辺も縮む。対応する入力サイズでは最初の4層だけ半分になる。
    limit = size // 16
    source = f"""from torch import*
X=cat([X:=cat([X,X.mT]),X.flip(3)])
X-=X.mean((2,3),0<1)*.{center}
W=X.new([*{packed}])
*W,k=(cat([W//9,W])%9-4).view(6,-1,1,3).split(6,1)
for k in[k]+W*{repeats}:X=group_norm(max_pool2d(conv2d(X,k),1+(X.size(3)>{limit})),1).mT;X*=sigmoid(X)
p=sum(X[:,:{channels}])>{cut}""".encode("ascii")
    if len(source) > 396:
        raise ValueError(f"396バイトを超えました（{len(source)}バイト）")
    return source


def train(dataset, teacher, steps, seed, sashimi_count, soft_weight, repeats, channels):
    """教師の学習外予測と正解ラベルを併用し、後半で9値に丸める。"""
    device = "cuda"
    torch.manual_seed(seed)
    x, y, pos, neg, sash, val, labels, target = load_examples(dataset, teacher, device)
    weight = torch.randn(6, 15, 1, 3).clamp(-2, 2) * 0.43
    weight = weight.to(device).to(memory_format=torch.channels_last).requires_grad_()
    ema = weight.detach().clone()
    # 試行時と乱数列をそろえるため、抽出表は5バッチ余分に生成する。
    idx = []
    for group, count in [(pos, 20), (neg, 28 - sashimi_count), (sash, sashimi_count)]:
        idx.append(
            torch.as_tensor(group, device=device)[
                torch.randint(len(group), (steps + 5, count), device=device)
            ]
        )
    batches = torch.cat(idx, 1)
    fraction = torch.arange(steps, device=device).float() / steps
    rate = 0.009 * (
        0.02
        + 0.98
        * torch.where(
            fraction < 0.08,
            fraction / 0.08,
            ((fraction - 0.08) * np.pi / 0.92).cos() * 0.5 + 0.5,
        )
    )
    amount = ((fraction - 0.4) / 0.35).clamp(0, 1)
    lr = x.new_tensor(0.0002)
    opt = torch.optim.AdamW(
        [weight], lr=lr, weight_decay=0.02, capturable=True, fused=True
    )
    grid = F.affine_grid(
        torch.eye(2, 3, device=device)[None], (1, *x.shape[1:]), align_corners=False
    )
    unit = F.pad(grid.reshape(-1, 2), (0, 1), value=1)
    norm = torch.nn.BatchNorm1d(1, affine=False, device=device)
    tick = torch.zeros(1, dtype=torch.int64, device=device)

    def advance(resample):
        ids = batches.index_select(0, tick).flatten()
        batch = x.index_select(0, ids)
        n = len(batch)
        # 4回に1回は幾何変換を省き、縮小済みの画像をそのまま使う。
        if resample:
            angle = torch.randn(n, 1, 1, device=device) * 0.19
            c, s = angle.cos(), angle.sin()
            zoom = torch.rand(n, 2, 1, device=device) * 0.37 + 0.72
            mirror = torch.randint(2, (n, 2, 1), device=device) * 2 - 1
            rot = torch.cat([c, -s, s, c], 1).reshape(n, 2, 2) * mirror * zoom
            rot = torch.where(
                torch.rand(n, 1, 1, device=device) < 0.5, rot, rot.flip(1)
            )
            affine = torch.cat(
                [rot, (torch.rand(n, 2, 1, device=device) - 0.5) * 0.30], 2
            )
            coords = (affine @ unit.T).mT.reshape(n, *batch.shape[2:], 2)
            batch = F.grid_sample(
                batch, coords, padding_mode="reflection", align_corners=False
            )
        gray = batch.mean(1, True)
        batch = batch + (batch - gray) * torch.randn(n, 1, 1, 1, device=device) * 0.14
        batch = (
            (
                batch * (1 + torch.randn(n, 1, 1, 1, device=device) * 0.10)
                + torch.randn(n, 3, 1, 1, device=device) * 0.025
            )
            .clamp_(0, 1)
            .contiguous(memory_format=torch.channels_last)
        )
        lr.copy_(rate.index_select(0, tick).squeeze())
        rounded = ((weight * 4 + 4).round() - 4) / 4
        kernel = (
            weight
            + (rounded - weight).detach() * amount.index_select(0, tick).squeeze()
        )
        z = predict((batch - 0.5) * 5, kernel, repeats, channels).mean((1, 2, 3))
        z = norm(z[:, None]).flatten() * 1.8 - 0.3
        hard = F.binary_cross_entropy_with_logits(z, y[ids] * 0.98 + 0.01)
        soft = F.binary_cross_entropy_with_logits(z / 1.6, target[ids])
        loss = (1 - soft_weight) * hard + soft_weight * 1.6**2 * soft
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            weight.clamp_(-1, 1)
            torch._foreach_lerp_([ema], [weight], 0.035)
            tick.add_(1)

    # 幾何変換の有無で2種類のグラフを保存する。最初の8回も学習に含める。
    jobs = [torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for step in range(1, 9):
            advance(step % 4 != 0)
    torch.cuda.current_stream().wait_stream(stream)
    for j, job in enumerate(jobs):
        with torch.cuda.graph(job):
            advance(bool(j))
    best = -1.0
    for step in range(9, steps + 1):
        jobs[step % 4 != 0].replay()
        if (step % 500 == 0 or step == steps) and step >= 0.75 * steps:
            w = (ema * 4).round() / 4
            a = scores(val, w, repeats, channels, 0.7, training=True)
            m = validate(a[: len(labels)], labels, a[len(labels) :])
            key = (
                0.49 * m["auc"]
                + 0.36 * m["ba"]
                + 0.1 * m["hard_auc"]
                + 0.05 * m["hard_tnr"]
            )
            if key > best:
                best = key
                chosen = (ema * 4).round()
            print(step, m, flush=True)
    return chosen, val, labels


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", type=Path)
    cli.add_argument("teacher", type=Path)
    cli.add_argument("--teacher-weight", type=float, default=0.6)
    cli.add_argument("--steps", type=int, default=6500)
    cli.add_argument("--seed", type=int, default=825)
    cli.add_argument("--sashimi", type=int, choices=range(29), default=3)
    cli.add_argument("--size", type=int, choices=(160, 192, 224, 256), default=192)
    cli.add_argument("--repeats", type=int, choices=(3, 4), default=4)
    cli.add_argument("--channels", type=int, choices=(1, 2, 3), default=2)
    cli.add_argument(
        "--center",
        type=int,
        choices=(6, 7, 8),
        default=6,
        help="入力から引くチャネル平均の割合（10分率）",
    )
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.steps < 9 or args.out.suffix != ".py":
        cli.error("9回以上の学習ステップと出力先の.pyファイルを指定してください")
    if not 0 <= args.teacher_weight <= 1:
        cli.error("--teacher-weightは0〜1の範囲です")
    if not torch.cuda.is_available():
        cli.error("学習にはCUDAが必要です。書き出した判定器はCPUで動きます")
    torch.set_num_threads(2)
    arch = args.repeats, args.channels
    w, val, y = train(
        args.dataset,
        args.teacher,
        args.steps,
        args.seed,
        args.sashimi,
        args.teacher_weight,
        *arch,
    )
    if val.shape[-1] != args.size:
        val = validation_pixels(args.dataset, Path("data"), args.size, "cuda")
    z = scores(val, w, *arch, args.center / 10)
    cut = round(validate(z[: len(y)], y, z[len(y) :])["threshold"])
    met = validate(z[: len(y)], y, z[len(y) :], cut)
    source = encode(w, cut, args.size, *arch, args.center)
    args.out.write_bytes(source)
    print(args.out, len(source), "B", met)


if __name__ == "__main__":
    main()
