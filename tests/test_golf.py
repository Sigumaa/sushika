import runpy
import sys
from pathlib import Path

import mini
import numpy as np
import pytest
import torch
from golf import encode, quantize
from shared import Shared, export, literal, main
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
    # 公開版は最初の握りをわずかに負と判定する。
    torch.testing.assert_close(
        values, torch.tensor([-0.0439, -3.2994, -0.8778]), atol=0.001, rtol=0
    )
    assert labels.tolist() == [False, False, False]
    assert torch.equal(labels, values > 0)
    torch.testing.assert_close(predict(x[0])[0], values[:1], atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(
    "height,width,blocks,depth,levels",
    [(1, 10, 3, 7, 9), (1, 12, 2, 11, 4), (3, 12, 1, 7, 3)],
)
def test_shared_code(
    tmp_path: Path, height: int, width: int, blocks: int, depth: int, levels: int
) -> None:
    torch.set_num_threads(2)
    torch.manual_seed(16)
    model = Shared(width, blocks, depth, levels, height)
    assert len(model.norms) == depth
    assert model.weight.numel() == 3 * height * width * (3 + width * blocks)
    x = torch.rand(6, 3, 64, 64)
    model(x).sum().backward()
    assert model.weight.grad is not None
    assert model.weight.grad.abs().sum() > 0
    model.eval()
    labels = np.array([True, True, False, False])
    source, metrics, scores = export(model, x, labels, eight=levels == 9)
    assert len(source) <= 1000
    dest = tmp_path / "shared.py"
    dest.write_bytes(source)
    for rgb, score in zip(x, scores, strict=True):
        scope = runpy.run_path(str(dest), init_globals={"X": rgb[None] * 4 - 2})
        assert scope["p"].item() == (score > metrics["threshold"])
        torch.testing.assert_close(
            (scope["X"] * scope["A"]).sum().item(), float(score), atol=0.02, rtol=1e-4
        )


def test_shared_constraints() -> None:
    import ast

    for data in (b"\\", b"foo\\\\", b"\\T", b"ABC"):
        assert ast.literal_eval(literal(data)) == data
    with pytest.raises(ValueError):
        Shared(10, 4, 7, 4)
    with pytest.raises(ValueError):
        Shared(8, 6, 7, 3)
    with pytest.raises(ValueError):
        Shared(11, 2, 7, 9)


def test_shared_freeze(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    names = [
        "train/sushi/x",
        "train/rice/y",
        "train/sashimi/z",
        "samples/Sushi_edokyo.jpg",
        "samples/Ramen_fuku.jpg",
        "samples/sashimi.jpg",
    ]
    data = tmp_path / "train.npz"
    np.savez(
        data,
        names=names,
        paths=names,
        y=[1, 0, 0, 1, 0, 0],
        logits=[2, -2, -2, 2, -2, -2],
        fold=["fit", "fit", "hardfit", "dev", "dev", "harddev"],
        x=np.random.default_rng(2).integers(256, size=(6, 64, 64, 3), dtype=np.uint8),
    )
    args = ["shared.py", str(data), str(data), "--steps", "2", "--data", "."]
    base, tuned = tmp_path / "base.pt", tmp_path / "tuned.pt"
    monkeypatch.setattr(sys, "argv", [*args, "--no-sashimi", "--out", str(base)])
    main()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            *args,
            "--freeze",
            str(base),
            "--export-size",
            "224",
            "--out",
            str(tuned),
        ],
    )
    main()
    before = torch.load(base, weights_only=True)
    after = torch.load(tuned, weights_only=True)
    assert before["no_sashimi"] and not after["no_sashimi"]
    assert torch.equal(before["state"]["weight"], after["state"]["weight"])
    assert not torch.equal(
        before["state"]["head.weight"], after["state"]["head.weight"]
    )
    assert tuned.with_suffix(".py").stat().st_size <= 1000


@pytest.mark.parametrize(
    "length,size,detects_nigiri",
    [(386, 192, True), (387, 192, True), (974, 224, False), (995, 160, True), (6290, 192, True)],
)
def test_shared_files(length: int, size: int, detects_nigiri: bool) -> None:
    torch.set_num_threads(2)
    path = Path(f"sushi{length}.py")
    assert path.stat().st_size == length
    results = []
    for name in ("Sushi_edokyo.jpg", "Ramen_fuku.jpg", "sashimi.jpg"):
        image = torch.from_numpy(read(Path("samples") / name, size))
        x = image[None].permute(0, 3, 1, 2).float() / 255 * 4 - 2
        results.append(runpy.run_path(str(path), init_globals={"X": x})["p"].item())
    assert results == [detects_nigiri, False, False]


def decode_mini_weights(source: bytes, file: Path) -> torch.Tensor:
    # 推論ループに入る前の k が初層の重み。
    file.write_bytes(source.split(b"for k in")[0])
    weights = runpy.run_path(str(file), init_globals={"X": torch.zeros(1, 3, 192, 192)})
    return torch.cat([*weights["W"], weights["k"]], 1)


@pytest.mark.parametrize(
    "size,repeats,channels,center",
    [(160, 4, 3, 8), (192, 4, 2, 6), (224, 3, 1, 7), (256, 4, 2, 7)],
)
def test_mini_code(
    size: int, repeats: int, channels: int, center: int, tmp_path: Path
) -> None:
    torch.set_num_threads(2)
    # 9進2桁が取りうる81通りをすべて含める。
    codes = torch.arange(135) % 81
    weight = (torch.cat((codes // 9, codes % 9)) - 4).view(6, 15, 1, 3).float()
    x = torch.rand((3, 3, size, size), generator=torch.Generator().manual_seed(396))
    reference = mini.scores(x, weight, repeats, channels, center / 10)
    cut = round(float(np.median(reference)))
    source = mini.encode(weight, cut, size, repeats, channels, center)
    assert len(source) <= 396 and source.isascii()
    file = tmp_path / "micro.py"
    decoded = decode_mini_weights(source, file)
    torch.testing.assert_close(decoded, weight, atol=0, rtol=0)
    file.write_bytes(source)
    for rgb, expected in zip(x, reference, strict=True):
        scope = runpy.run_path(str(file), init_globals={"X": rgb[None] * 4 - 2})
        score = scope["X"][:, :channels].sum().item()
        assert score == pytest.approx(float(expected), abs=0.005, rel=0.0001)
        assert scope["p"].item() == (expected > cut)


def test_mini_matches_release(tmp_path: Path) -> None:
    source = Path("sushi387.py").read_bytes()
    weight = decode_mini_weights(source, tmp_path / "weights.py")
    assert mini.encode(weight, 1, 192, 4, 2, 6) == source
    golfed = Path("sushi386.py").read_bytes()
    assert golfed == source.replace(b"X.new([*b\"", b"X.new([b\"", 1)
    assert decode_mini_weights(golfed, tmp_path / "weights386.py").equal(weight)


def test_mini_preserves_trailing_br() -> None:
    packed = b"A" * 133 + b"br"
    codes = torch.tensor(list(packed)) % 81
    weight = (torch.cat((codes // 9, codes % 9)) - 4).view(6, 15, 1, 3).float()
    source = mini.encode(weight, 1, 192, 4, 2, 6)
    assert b'b"' + packed + b'"' in source


def test_mini_rejects_bad_weights_and_size() -> None:
    weight = torch.zeros(6, 15, 1, 3)
    with pytest.raises(ValueError, match="整数"):
        mini.encode(weight + 0.5, 5, 192, 4, 2, 6)
    with pytest.raises(ValueError, match="入力辺"):
        mini.encode(weight, 5, 32, 4, 2, 6)
    assert len(mini.encode(weight, 10**9, 192, 4, 2, 6)) == 396
    with pytest.raises(ValueError, match="396バイト"):
        mini.encode(weight, 10**10, 192, 4, 2, 6)
