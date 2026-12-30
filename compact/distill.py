"""小型 CNN を初期値に、教師による予測と追加の刺身写真で学習を続ける。"""
import argparse
import copy
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from sushi_cnn import load, scores
from train_cnn import augment


@torch.inference_mode()
def validate(model, x, y, hard):
    n = len(x)
    pool = torch.cat((x, hard))
    logits = torch.cat([scores(model, batch) for batch in pool.split(64)]).cpu().numpy()
    s, other = logits[:n], logits[n:]
    y = y.cpu().numpy().astype(bool)
    order = np.argsort(s)
    thresholds = .5 * (s[order][1:] + s[order][:-1])
    tpr = 1 - np.cumsum(y[order])[:-1] / y.sum()
    tnr = np.cumsum(~y[order])[:-1] / (~y).sum()
    hard_tnr = (other[:, None] <= thresholds[None, :]).mean(axis=0)
    accuracy = (tpr + tnr) / 2
    objective = accuracy - .125 * np.abs(tpr - tnr) + .065 * (hard_tnr - tnr)
    best = np.argmax(objective)
    auc = (s[y][:, None] > s[~y][None, :]).mean()
    hard_auc = (s[y][:, None] > other[None, :]).mean()
    return dict(auc=float(auc), hard_auc=float(hard_auc), ba=float(accuracy[best]),
                tpr=float(tpr[best]), tnr=float(tnr[best]), hard_tnr=float(hard_tnr[best]),
                threshold=float(thresholds[best]))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('dataset', type=Path, help='prepare_cnn.py の出力')
    cli.add_argument('teacher', type=Path, help='学習用写真への教師の予測')
    cli.add_argument('--initial', type=Path, default=Path('sushi_cnn.pt'))
    cli.add_argument('--steps', type=int, default=2800)
    cli.add_argument('--out', type=Path, default=Path('student.pt'))
    cli.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    args = cli.parse_args()
    torch.set_num_threads(2)
    model, _ = load(args.initial)
    model = model.train().to(args.device, memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    torch.manual_seed(803)
    d = np.load(args.dataset)
    x = torch.from_numpy(d['x']).permute(0,3,1,2).float()/255
    y = torch.from_numpy(d['y']).float()
    x, y = x.to(args.device), y.to(args.device)
    labels = np.load(args.teacher)
    lookup = {s:i for i,s in enumerate(labels['paths'])}
    keys = np.array([lookup[s] for s in d['names']])
    fold = labels['fold'][keys]
    assert np.array_equal(d['fold'], fold), 'manifest と教師の分割が異なります'
    raw = labels['logits'].reshape(-1)[keys]
    use = (fold == 'fit') | (fold == 'hardfit')
    assert np.isfinite(raw[use]).all()
    is_sushi = d['y'] == 1
    is_sashimi = np.array([s.startswith('train/sashimi/') for s in d['names']])
    pos = np.flatnonzero(use & is_sushi)
    neg = np.flatnonzero(use & ~is_sushi & ~is_sashimi)
    sashimi = np.flatnonzero(use & is_sashimi)
    val = x[fold == 'dev'], y[fold == 'dev'], x[fold == 'harddev']
    # 教師の出力は2クラスの中央値がそれぞれ +2.5 と -2.5 になるよう変換する。
    upper = float(np.median(raw[pos]))
    lower = float(np.median(raw[neg]))
    assert upper > lower
    t = torch.tensor((raw - lower) * (5 / (upper-lower)) - 2.5, dtype=torch.float32)
    target = torch.sigmoid(t.clamp(-6, 6) / 1.6).to(args.device)
    print('train', len(pos), len(neg), len(sashimi), 'teacher',lower,upper,flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.04)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, .0022, total_steps=args.steps, pct_start=.09, cycle_momentum=False)
    start = time.monotonic()
    best = -1
    for step in range(1,args.steps + 1):
        idx = np.r_[pos[torch.randint(len(pos), (20,)).numpy()],
                    neg[torch.randint(len(neg), (22,)).numpy()],
                    sashimi[torch.randint(len(sashimi), (6,)).numpy()]]
        output = model(augment(x[idx]))
        true_loss = F.binary_cross_entropy_with_logits(output, y[idx] * .98 + .01)
        soft_loss = F.binary_cross_entropy_with_logits(output / 1.6, target[idx])
        loss = true_loss * .40 + soft_loss * (.60 * 1.6**2)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), .018)
            for src,dst in zip(model.buffers(), ema.buffers()):
                if src.is_floating_point():
                    dst.lerp_(src, .04)
        if step % 200 == 0 or step in (100, args.steps):
            values = validate(ema, *val)
            key = (.45*values['auc'] + .28*values['ba']
                   + .20*values['hard_auc'] + .07*values['hard_tnr'])
            if key > best:
                best = key
                torch.save(dict(state=ema.state_dict(), step=step, **values), args.out)
            print(step, round(time.monotonic()-start,2),
                  {k: round(v, 4) for k,v in values.items()},
                  '*' if key == best else '', flush=True)


if __name__ == '__main__':
    main()
