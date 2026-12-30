"""学習用の64×64配列から小型CNNを学習する。"""
import argparse
import copy
import time

import numpy as np
import torch
from torch.nn import functional as F

from sushi_cnn import SushiCNN, scores


def validate(model, x, y):
    with torch.no_grad():
        s = torch.cat([scores(model, t) for t in x.split(64)]).cpu().numpy()
    y = y.cpu().numpy().astype(bool)
    idx = np.argsort(s)
    tpr = 1 - np.cumsum(y[idx])[:-1] / sum(y)
    tnr = np.cumsum(~y[idx])[:-1] / sum(~y)
    acc = (tpr + tnr) / 2
    # 片方のクラスだけが極端に高いしきい値は減点する。
    best = np.argmax(acc - .12 * np.abs(tpr - tnr))
    level = float((s[idx[best]] + s[idx[best + 1]]) / 2)
    auc = float((s[y][:, None] > s[~y][None, :]).mean())
    return {'auc': auc, 'ba': float(acc[best]), 'tpr': float(tpr[best]),
            'tnr': float(tnr[best]), 'threshold': level}


def augment(x):
    if torch.rand(1) < .5:
        x = x.flip(3)
    if torch.rand(1) < .5:
        x = x.flip(2)
    if torch.rand(1) < .5:
        x = x.mT
    # 平行移動、回転、拡大縮小を1回の補間で適用する。
    n = len(x)
    angle = torch.randn(n) * .19
    zoom = torch.rand(n, 2) * .37 + .72
    c = angle.cos()
    s = angle.sin()
    a = torch.stack([c, -s, s, c], 1).reshape(n, 2, 2) * zoom[:, None, :]
    a = torch.cat([a, (torch.rand(n, 2, 1) - .5) * .30], 2)
    grid = F.affine_grid(a.to(x.device), x.size(), align_corners=False)
    x = F.grid_sample(x, grid, padding_mode='reflection', align_corners=False)
    # 彩度、明るさ、色味を変える。
    gray = x.mean(1, True)
    x = x + (x - gray) * torch.randn(n, 1, 1, 1, device=x.device) * .14
    x = x * (1 + torch.randn(n, 1, 1, 1, device=x.device) * .10) + torch.randn(n, 3, 1, 1, device=x.device) * .025
    return x.clamp(0, 1).contiguous(memory_format=torch.channels_last)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset")
    ap.add_argument("--steps", type=int, default=3600)
    ap.add_argument("--device", choices=["cpu","cuda"], default="cpu")
    ap.add_argument("--out", default="sushi_cnn.pt")
    args = ap.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(427)
    data = np.load(args.dataset)
    x = torch.from_numpy(data["x"]).permute(0, 3, 1, 2).float() / 255
    y = torch.from_numpy(data["y"]).float()
    x, y = x.to(args.device), y.to(args.device)
    fit = (data['fold'] == 'fit') & (data['names'] != 'train/falafel/3882357.jpg')
    pos = torch.from_numpy(np.flatnonzero(fit & (data["y"] == 1)))
    neg = torch.from_numpy(np.flatnonzero(fit & (data["y"] == 0)))
    dev = data["fold"] == 'dev'
    val_x = x[dev]
    val_y = y[dev]
    m = SushiCNN().to(args.device, memory_format=torch.channels_last)
    ema = copy.deepcopy(m).eval().requires_grad_(False)
    print('parameters', sum(t.numel() for t in m.parameters()), flush=True)
    optimizer = torch.optim.AdamW(m.parameters(), lr=.003, weight_decay=.035)
    lr = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, .004, total_steps=args.steps, pct_start=.08, cycle_momentum=False)
    start = time.monotonic()
    best = -1
    for i in range(1, args.steps + 1):
        indices = torch.cat((pos[torch.randint(len(pos), (20,))],
                             neg[torch.randint(len(neg), (28,))]))
        b = augment(x[indices])
        loss = F.binary_cross_entropy_with_logits(m(b), y[indices] * .96 + .02)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        lr.step()
        # 直近の変動を抑えるため、重みと正規化用の統計を移動平均する。
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(m.parameters()), max(.028, 1 / i))
            for src, dst in zip(m.buffers(), ema.buffers()):
                if src.is_floating_point():
                    dst.lerp_(src, max(.08, 1 / i))
        if i % 200 == 0 or i in (50, args.steps):
            metrics = validate(ema, val_x, val_y)
            key = metrics['auc'] * .7 + metrics['ba'] * .3
            if key > best:
                best = key
                torch.save(dict(state=ema.state_dict(), step=i, **metrics), args.out)
            print(i, round(time.monotonic() - start, 2), round(float(loss.detach()), 4),
                  {k: round(v, 4) for k, v in metrics.items()}, '*' if key == best else '', flush=True)


if __name__ == '__main__':
    main()
