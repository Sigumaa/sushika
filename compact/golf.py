"""小型CNNの全重みと4方向推論を1本のPythonソースに書き出す。"""

import argparse
import base64
from pathlib import Path

import torch
from sushi_cnn import SushiCNN, load
from torch import Tensor, nn


def quantize(weight: Tensor, bits: int) -> tuple[Tensor, Tensor]:
    """出力チャネルごとに、整数核と倍率の二乗誤差を交互に最小化する。"""
    if not 2 <= bits <= 8:
        raise ValueError("2〜8ビットを指定してください")
    w = weight.flatten(1)
    limit = (1 << (bits - 1)) - 1
    scale = (w.abs().amax(1, True) / limit).clamp_min(1e-9)
    for _ in range(8):
        q = (w / scale).round().clamp(-limit, limit)
        scale = ((w * q).sum(1, True) / q.square().sum(1, True).clamp_min(1)).clamp_min(
            1e-9
        )
    return q.to(torch.int8).view_as(weight), scale.flatten()


def pack(kernels: Tensor, limit: int, first: int) -> str:
    """左と上の和の符号で分布を切り替える。初層は枝刈りしないので分ける。"""
    weights = kernels.tolist()
    counts: dict[tuple[bool, bool, bool], list[int]] = {}
    intervals = [(0, 5)]
    width = 92**5
    for i, value in enumerate(weights):
        j = i % 9
        left = weights[i - 1] if j % 3 else 0
        above = weights[i - 3] if j >= 3 else 0
        total = (left + above) % 256
        context = (total == 0, total > 127, i < first)
        row = counts.setdefault(context, [1] * (2 * limit + 1))
        step = width // sum(row)
        index = value + limit
        width = step * row[index]
        digits = 0
        while width < 92**4:
            width *= 92
            digits += 1
        intervals.append((step * sum(row[:index]), digits))
        row[index] += 4

    # 区間を逆順にたどり、桁上がりが確定した下位桁から書き出す。
    code = 0
    data = bytearray()
    # raw文字列でエスケープ不要な # から ~ までの92文字を使う。
    for offset, digits in reversed(intervals):
        for _ in range(digits):
            code, digit = divmod(code, 92)
            data.append(digit + 35)
        code += offset
    return data[::-1].decode("ascii")


@torch.no_grad()
def encode(model: SushiCNN, threshold: float, bits: int) -> bytes:
    """配布時に学習コード、重みファイル、ネットワーク接続を必要としない。"""
    kernels, params = [], []
    sizes: list[int] = []
    for layer in model.net:
        if isinstance(layer, nn.Conv2d):
            if not model.share_tail or len(sizes) < 6:
                q, scale = quantize(layer.weight, bits)
                kernels.append(q.flatten())
            sizes.append(layer.out_channels)
        elif isinstance(layer, nn.BatchNorm2d):
            # BNの符号が負でもよいように、倍率はmaxpoolの後で掛ける。
            assert layer.running_var is not None and layer.running_mean is not None
            gain = layer.weight / (layer.running_var + layer.eps).sqrt()
            params.extend([gain * scale, layer.bias - layer.running_mean * gain])
        elif isinstance(layer, nn.Linear):
            params.extend([layer.weight.flatten(), layer.bias - threshold])
    affine = torch.cat(params).half()
    if not affine.isfinite().all():
        raise ValueError("正規化係数が半精度の範囲外です")
    data = base64.b85encode(affine.numpy().tobytes()).decode("ascii")
    weights = torch.cat(kernels)
    limit = (1 << (bits - 1)) - 1
    packed = pack(weights, limit, kernels[0].numel())
    channels = ",".join(map(str, sizes))
    return f'''import base64
d=bytearray(base64.b85decode(b"{data}"))
t=iter(br"{packed}#")
C={{}}
x=0
r=92**5
for _ in range(5):x=x*92+next(t)-35
for i in range({weights.numel()}):
 j=i%9
 h=((d[-1]if j%3 else 0)+(d[-3]if j>2 else 0))%256
 c=C.setdefault((h==0,h>127,i<{kernels[0].numel()}),[1]*{2 * limit + 1})
 m=r//sum(c)
 for v,n in enumerate(c):
  r=m*n
  if x<r:break
  x-=r
 c[v]+=4
 d.append(v-{limit}&255)
 while r<92**4:r*=92;x=x*92+next(t)-35
from torch import*
def sushi(X):
 X=X.reshape(-1,3,{model.size},{model.size})
 X=(X-X.mean((2,3),0<1)*.7-.15)*4
 X=cat((X,X.flip(3),X.mT,X.mT.flip(3)))
 a=frombuffer(d,dtype=half,count={affine.numel()}).to(X)
 w=frombuffer(d,dtype=int8,offset={2 * affine.numel()}).to(X)
 for i,n in enumerate(({channels})):
  k=n*X.size(1)*9
  X=conv2d(X,w[:k].view(n,-1,3,3),None,{("1" if model.first_stride == 1 else "1+(i==0)")},1)
  if i in(1,2,4,6):X=max_pool2d(X,2)
  X=X*a[:n,None,None]+a[n:2*n,None,None]
  X*=X.sigmoid()
  w,a=w[{("k*(i<5)" if model.share_tail else "k")}:],a[2*n:]
 s=(X.mean((2,3))@a[:-1]).view(4,-1).mean(0)+a[-1]
 return s,s>0'''.encode("ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bits", type=int, required=True)
    parser.add_argument(
        "--threshold", type=float, help="量子化後に検証用画像で選んだしきい値"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    net, cut = load(args.weights)
    source = encode(net, cut if args.threshold is None else args.threshold, args.bits)
    args.output.write_bytes(source)
    print(args.output, len(source), "B")
