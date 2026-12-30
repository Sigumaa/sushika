import sys
from pathlib import Path

import distill
import numpy as np
import prepare_cnn
import pytest
import torch
import train_cnn
from compare_dev import assess
from export_onnx import Wrapper
from sushi_cnn import SushiCNN, load, read, scores


def test_prepare_192(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib

    source = Path("samples/Sushi_edokyo.jpg")
    photo = tmp_path / "train/sushi/sample.jpg"
    photo.parent.mkdir(parents=True)
    photo.write_bytes(source.read_bytes())
    manifest = tmp_path / "manifest.csv"
    digest = hashlib.sha256(photo.read_bytes()).hexdigest()
    manifest.write_text(f"file,fold,sha256\ntrain/sushi/sample.jpg,fit,{digest}\n")
    out = tmp_path / "dataset.npz"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_cnn.py",
            str(manifest),
            str(tmp_path),
            "--size",
            "192",
            "--out",
            str(out),
        ],
    )
    prepare_cnn.main()
    with np.load(out) as d:
        assert d["x"].shape == (1, 192, 192, 3)
        np.testing.assert_array_equal(d["x"][0], read(source, 192))
    photo.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="一致"):
        prepare_cnn.main()


def test_resolution_and_stride(tmp_path: Path) -> None:
    torch.set_num_threads(2)
    initial, threshold = load("compact/student.pt")
    assert initial.size == 64 and initial.first_stride == 2
    weights = tmp_path / "model.pt"
    torch.save(
        {
            "state": initial.state_dict(),
            "threshold": threshold,
            "size": 128,
            "first_stride": 1,
        },
        weights,
    )
    model, cut = load(weights)
    rgb = torch.from_numpy(read("samples/sashimi.jpg", model.size))[None]
    assert rgb.shape == (1, 128, 128, 3)
    x = rgb.permute(0, 3, 1, 2).float() / 255
    assert model.net[0](x).shape == (1, 16, 128, 128)
    result = Wrapper(weights).eval()(rgb)
    torch.testing.assert_close(result, scores(model, x) - cut)
    with pytest.raises(ValueError, match="入力サイズ"):
        assess(weights, torch.zeros(3, 3, 64, 64), np.array([False, True]), False)


def test_benchmark_reports_both_views(capsys: pytest.CaptureFixture[str]) -> None:
    torch.set_num_threads(2)
    assess(
        Path("compact/student.pt"),
        torch.zeros(12, 3, 64, 64),
        np.array([True, False]),
        True,
    )
    output = capsys.readouterr().out
    assert "4方向" in output and "1方向" in output
    assert output.count("BA 50.0000%") == 2


@pytest.mark.parametrize("depth,share_tail", [(6, False), (8, False), (8, True)])
def test_wide_base_and_distillation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, depth: int, share_tail: bool
) -> None:
    rng = np.random.default_rng(2)
    train = tmp_path / "train.npz"
    base = tmp_path / "base.pt"
    out = tmp_path / "wide.pt"
    np.savez(
        train,
        x=rng.integers(256, size=(6, 64, 64, 3), dtype=np.uint8),
        y=[1, 0, 0, 1, 0, 0],
        names=[
            f"train/{kind}/{i}.jpg"
            for i, kind in enumerate(
                ["sushi", "rice", "sashimi", "sushi", "rice", "sashimi"]
            )
        ],
        fold=["fit", "fit", "hardfit", "dev", "dev", "harddev"],
    )
    args = [
        "train_cnn.py",
        str(train),
        "--steps",
        "2",
        "--out",
        str(base),
        "--depth",
        str(depth),
        "--width",
    ]
    monkeypatch.setattr(sys, "argv", [*args, "3"])
    with pytest.raises(SystemExit):
        train_cnn.main()
    monkeypatch.setattr(
        sys, "argv", [*args, "2", *(["--share-tail"] if share_tail else [])]
    )
    train_cnn.main()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "distill.py",
            str(train),
            "--initial",
            str(base),
            "--out",
            str(out),
            "--steps",
            "2",
            *(["--prune", "90", "--bits", "6"] if share_tail else []),
        ],
    )
    distill.main()
    for checkpoint in [base, out]:
        model, threshold = load(checkpoint)
        assert model.width == 2
        assert model.depth == depth
        assert model.share_tail == share_tail
        convs = [m for m in model.net if isinstance(m, torch.nn.Conv2d)]
        assert len(convs) == depth
        assert len(set(convs)) == depth - (2 if share_tail else 0)
        assert (
            len({m for m in model.net if isinstance(m, torch.nn.BatchNorm2d)}) == depth
        )
        if share_tail:
            assert convs[5] is convs[6] is convs[7]
            if checkpoint == out:
                w = convs[5].weight
                assert torch.count_nonzero(w) <= round(w.numel() * 0.1)
        elif depth == 8:
            shared, _ = load(checkpoint, share_tail=True)
            tail = [m for m in shared.net if isinstance(m, torch.nn.Conv2d)][5:]
            assert tail[0] is tail[1] is tail[2]
            torch.testing.assert_close(tail[0].weight, convs[5].weight)
        assert next(model.parameters()).shape == (32, 3, 3, 3)
        assert np.isfinite(threshold)


def test_unsupported_depth() -> None:
    with pytest.raises(ValueError, match="層数"):
        SushiCNN(depth=7)
    with pytest.raises(ValueError, match="8層"):
        SushiCNN(depth=6, share_tail=True)
