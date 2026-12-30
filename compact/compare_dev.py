"""学習時に確定したしきい値を使って2種類の検証用データを採点する。"""
import argparse
from pathlib import Path

import numpy as np
import torch

from sushi_cnn import load, scores


def assess(path, x, y, hard):
    model, threshold = load(path)
    label = x.shape[0]
    values = torch.cat([scores(model, batch) for batch in torch.cat((x, hard)).split(64)]).numpy()
    s, extra = values[:label], values[label:]
    pos, neg = s[y], s[~y]
    correct_pos = (pos > threshold).sum()
    correct_neg = (neg <= threshold).sum()
    ba = .5 * (correct_pos / len(pos) + correct_neg / len(neg))
    auc = (pos[:, None] > neg[None, :]).mean()
    print(f'{path.name}  しきい値 {threshold:.5f}')
    print(f'寿司 {correct_pos}/{len(pos)}  その他 {correct_neg}/{len(neg)}  '
          f'バランス正解率 {ba:.2%}  ROC-AUC {auc:.4f}')
    if len(extra):
        print(f'追加の刺身を正しく除外 {(extra <= threshold).sum()}/{len(extra)}')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("weights", nargs="+", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(2)
    d = np.load(args.dataset)
    dev = d['fold'] == 'dev'
    hard = d['fold'] == 'harddev'
    y = d['y'][dev].astype(bool)
    x = torch.from_numpy(d['x']).permute(0, 3, 1, 2).float() / 255
    for path in args.weights:
        assess(path, x[dev], y, x[hard])


if __name__ == '__main__':
    main()
