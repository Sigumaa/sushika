"""小型CNNの全重みと4方向推論を1本のPythonソースに書き出す。"""

import argparse
import base64
import lzma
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


@torch.no_grad()
def encode(model: SushiCNN, threshold: float, bits: int) -> bytes:
    """配布時に学習コード、重みファイル、ネットワーク接続を必要としない。"""
    kernels, params, sizes = [], [], []
    for layer in model.net:
        if isinstance(layer, nn.Conv2d):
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
    raw = affine.numpy().tobytes() + torch.cat(kernels).numpy().tobytes()
    data = base64.b85encode(lzma.compress(raw)).decode("ascii")
    channels = ",".join(map(str, sizes))
    return f'''from torch import*
import base64,lzma
d=bytearray(lzma.decompress(base64.b85decode(b"{data}")))
def sushi(X):
 X=X.reshape(-1,3,{model.size},{model.size})
 X=(X-X.mean((2,3),True)*.7-.15)*4
 X=cat((X,X.flip(3),X.mT,X.mT.flip(3)))
 a=frombuffer(d,dtype=half,count={affine.numel()}).to(X)
 w=frombuffer(d,dtype=int8,offset={2 * affine.numel()}).to(X)
 for i,n in enumerate(({channels})):
  k=n*X.size(1)*9
  X=conv2d(X,w[:k].view(n,-1,3,3),None,1 if i else {model.first_stride},1)
  if i==1 or i and i%2==0:X=max_pool2d(X,2)
  X=X*a[:n,None,None]+a[n:2*n,None,None]
  X*=X.sigmoid()
  w,a=w[k:],a[2*n:]
 s=(X.mean((2,3))@a[:-1]).view(4,-1).mean(0)+a[-1]
 return s,s>0'''.encode("ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bits", type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    net, cut = load(args.weights)
    source = encode(net, cut, args.bits)
    args.output.write_bytes(source)
    print(args.output, len(source), "B")
