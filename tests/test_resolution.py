import sys
from pathlib import Path

import distill
import numpy as np
import pytest
import torch
import train_cnn
from compare_dev import assess
from export_onnx import Wrapper
from sushi_cnn import load, read, scores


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


def test_wide_base_and_distillation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
    args = ["train_cnn.py", str(train), "--steps", "2", "--out", str(base), "--width"]
    monkeypatch.setattr(sys, "argv", [*args, "3"])
    with pytest.raises(SystemExit):
        train_cnn.main()
    monkeypatch.setattr(sys, "argv", [*args, "2"])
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
        ],
    )
    distill.main()
    for checkpoint in [base, out]:
        model, threshold = load(checkpoint)
        assert model.width == 2
        assert next(model.parameters()).shape == (32, 3, 3, 3)
        assert np.isfinite(threshold)
