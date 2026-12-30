import sys
from pathlib import Path

import distill
import numpy as np
import pytest
import torch
from sushi_cnn import load
from train_cnn import augment, validate


def test_skip_resampling_preserves_grid_and_random_sequence() -> None:
    x = torch.zeros(2, 3, 32, 32)
    x[:, :, 16, 16] = 1
    torch.manual_seed(804)
    interpolated = augment(x)
    after = torch.rand(8)
    torch.manual_seed(804)
    original = augment(x, resample=False)
    torch.testing.assert_close(torch.rand(8), after)
    assert not torch.equal(interpolated, original)
    assert (original > 0.5).sum() == 6


def test_ties_have_half_credit_and_reachable_threshold() -> None:
    y = np.array([True, True, False, False])
    s = np.array([1, 1, 1, 0], dtype=np.float32)
    hard = np.array([1, 1], dtype=np.float32)
    metrics = validate(s, y, hard)
    assert metrics["auc"] == 0.75
    assert metrics["hard_auc"] == 0.5
    assert metrics["ba"] == 0.75
    assert metrics == validate(s, y, hard, metrics["threshold"])
    s.fill(1)
    assert validate(s, y, hard)["ba"] == 0.5
    s[0] = np.nan
    with pytest.raises(ValueError, match="非有限"):
        validate(s, y, hard)


@pytest.mark.parametrize(
    "teacher",
    ["true", "reversed", "wrong_fold", "duplicate", "nan", "quantized", "prune"],
)
def test_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, teacher: str
) -> None:
    names = np.array(
        [
            f"train/{c}/{i}.jpg"
            for i, c in enumerate(
                ["sushi", "rice", "sashimi", "sushi", "rice", "sashimi", "rice"]
            )
        ]
    )
    y = np.array([1, 0, 0, 1, 0, 0, 0])
    fold = np.array(["fit", "fit", "hardfit", "dev", "dev", "harddev", "duplicate"])
    size, stride = (96, 1) if teacher == "reversed" else (64, 2)
    x = np.random.default_rng(1).integers(256, size=(7, size, size, 3), dtype=np.uint8)
    dataset = tmp_path / "train.npz"
    np.savez(dataset, names=names, x=x, y=y, fold=fold)
    out = tmp_path / "model.pt"
    args = ["distill.py", str(dataset)]
    if teacher != "true":
        logits = 4.0 * y - 2
        if teacher == "wrong_fold":
            fold[0] = "dev"
        if teacher == "duplicate":
            names[1] = names[0]
        if teacher == "nan":
            logits[2] = np.nan
        archive = tmp_path / "teacher.npz"
        np.savez(archive, paths=names[::-1], fold=fold[::-1], logits=logits[::-1])
        args.append(str(archive))
    args.extend(
        [
            "--initial",
            "compact/sushi_cnn.pt",
            "--seed",
            "804",
            "--first-stride",
            str(stride),
            "--steps",
            "2",
            "--out",
            str(out),
        ]
    )
    if teacher == "quantized":
        args.extend(["--bits", "3"])
    if teacher == "prune":
        args.extend(["--prune", "90"])
    monkeypatch.setattr(sys, "argv", args)
    if teacher in ("wrong_fold", "duplicate", "nan"):
        with pytest.raises(ValueError, match="教師"):
            distill.main()
        assert not out.exists()
        return
    distill.main()
    ck = torch.load(out, map_location="cpu", weights_only=True)
    assert (ck["seed"], ck["step"]) == (804, 2)
    assert ck["bits"] == (3 if teacher == "quantized" else None)
    model, threshold = load(out)
    initial, _ = load("compact/sushi_cnn.pt")
    if teacher == "prune":
        for weight in model.parameters():
            if weight.ndim == 4 and weight.shape[1] != 3:
                assert (weight == 0).sum() == round(weight.numel() * 0.9)
    if teacher == "quantized":
        for weight in model.parameters():
            if weight.ndim == 4:
                for channel in weight:
                    assert channel.unique().numel() <= 7
    assert np.isfinite(threshold)
    assert (model.size, model.first_stride) == (size, stride)
    assert not torch.equal(next(model.parameters()), next(initial.parameters()))
    if stride == 1:
        continued = tmp_path / "continued.pt"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "distill.py",
                str(dataset),
                "--initial",
                str(out),
                "--steps",
                "2",
                "--out",
                str(continued),
            ],
        )
        distill.main()
        assert load(continued)[0].first_stride == stride
