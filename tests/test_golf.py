import runpy
from pathlib import Path

import numpy as np
import pytest
import torch
from golf import encode, quantize
from sushi_cnn import SushiCNN, load, read, scores


@pytest.mark.parametrize(
    "depth,stride,share_tail", [(6, 1, False), (8, 2, False), (8, 2, True)]
)
def test_export_preserves_pooling_and_threshold(
    depth: int, stride: int, share_tail: bool, tmp_path: Path
) -> None:
    torch.set_num_threads(2)
    torch.manual_seed(11)
    model = SushiCNN(first_stride=stride, depth=depth, share_tail=share_tail).eval()
    with torch.no_grad():
        for layer in model.net:
            if isinstance(layer, torch.nn.Conv2d):
                # 整数格子上の重みで量子化自体の誤差を除く。
                layer.weight.copy_(torch.randint(-7, 8, layer.weight.shape) / 64)
            if isinstance(layer, torch.nn.BatchNorm2d):
                layer.weight[::2].neg_()
        head = model.net[-1]
        assert isinstance(head, torch.nn.Linear)
        head.weight.fill_(0.125)
        head.bias.zero_()
    x = torch.rand(4, 3, 64, 64)
    ref = scores(model, x) - 0.25
    source = tmp_path / "sushi.py"
    source.write_bytes(encode(model, 0.25, 4))
    state = runpy.run_path(str(source))
    assert len(state["d"]) == sum(
        p.numel() * (1 if p.ndim == 4 else 2) for p in model.parameters()
    )
    s, p = state["sushi"](x)
    torch.testing.assert_close(s, ref, rtol=0.001, atol=1e-4)
    assert torch.equal(p, ref > 0)
    torch.testing.assert_close(state["sushi"](x[0])[0], s[:1])


def test_golf_includes_all_weights(tmp_path: Path) -> None:
    model, cut = load("compact/student.pt")
    src = encode(model, cut, 8)
    assert (
        len(encode(model, cut, 4))
        < len(src)
        < Path("compact/student.pt").stat().st_size
    )
    source = tmp_path / "sushi.py"
    source.write_bytes(src)
    scope = runpy.run_path(str(source))
    x = torch.from_numpy(
        np.random.default_rng(1).random((2, 3, 64, 64), dtype=np.float32)
    )
    result, _ = scope["sushi"](x)
    torch.testing.assert_close(result, scores(model, x) - cut, atol=0.1, rtol=0.1)


def test_zero_and_invalid_quantization() -> None:
    w = torch.zeros(2, 3, 3, 3)
    q, scale = quantize(w, 3)
    assert not q.any() and scale.isfinite().all()
    with pytest.raises(ValueError):
        quantize(w, 9)


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
def test_exact_kernel_bytes(tmp_path: Path, bits: int) -> None:
    model, cut = load("compact/student.pt")
    source = tmp_path / "packed.py"
    source.write_bytes(encode(model, cut, bits))
    raw = runpy.run_path(str(source))["d"]
    expected = b"".join(
        quantize(w.detach(), bits)[0].numpy().tobytes()
        for w in model.parameters()
        if w.ndim == 4
    )
    assert raw[-len(expected) :] == expected


def test_published_classifier() -> None:
    torch.set_num_threads(2)
    predict = runpy.run_path("sushi.py")["sushi"]
    images = [
        read(Path("samples") / name, 192)
        for name in ("Sushi_edokyo.jpg", "Ramen_fuku.jpg", "sashimi.jpg")
    ]
    x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255
    values, labels = predict(x)
    # 公開版は最初の握りをわずかに負と判定する。投稿用デモと一致させる。
    torch.testing.assert_close(
        values, torch.tensor([-0.0439, -3.2994, -0.8778]), atol=0.001, rtol=0
    )
    assert labels.tolist() == [False, False, False]
    assert torch.equal(labels, values > 0)
    torch.testing.assert_close(predict(x[0])[0], values[:1], atol=1e-4, rtol=1e-4)
