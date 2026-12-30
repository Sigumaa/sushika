from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

import train


def test_oof_excludes_each_held_out_row_and_all_dev_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = np.array(
        [
            f"train/{kind}/{i}.jpg"
            for kind in ("sushi", "sashimi", "other")
            for i in range(10)
        ]
    )
    fold = np.array(
        ["fit"] * 9
        + ["dev"]
        + ["hardfit"] * 9
        + ["harddev"]
        + ["fit"] * 8
        + ["dev", "duplicate"]
    )
    y = np.arange(30) < 10
    sashimi = np.arange(30) // 10 == 1
    use = np.isin(fold, ["fit", "hardfit"])
    features = {}
    for arch, width in (("m", 1272), ("e", 1752)):
        x = np.zeros((len(y), width))
        x[:, :40] = 1
        x[np.arange(len(y)), -1 - (y + 2 * sashimi)] = width
        features[arch] = x
    output = tmp_path / "teacher-v2-oof.npz"
    fit = train.fit
    masks = []

    def record_fit(x, y, sashimi, mask, penalty, C):
        if x.shape[1] == 960:
            assert (penalty, C) == (0.08, 100)
        else:
            assert (penalty, C) == (0.06, 12)
            assert x.shape == (30, 2944)
            for block in (x[:, :1232], x[:, 1232:]):
                np.testing.assert_array_equal(block.sum(axis=1), np.ones(len(y)))
            if not np.array_equal(mask, use):
                masks.append(mask.copy())
        return fit(x, y, sashimi, mask, penalty, C)

    monkeypatch.setattr(train, "fit", record_fit)
    monkeypatch.setattr(torch.onnx, "export", lambda *args, **kwargs: None)
    nets = {k: torch.nn.Identity() for k in features}
    with threadpool_limits(limits=1):
        train.export(
            nets,
            features,
            paths,
            fold,
            tmp_path,
            "meall",
            12,
            0.06,
            teacher=False,
            teacher_v2=True,
        )
    assert not (tmp_path / "teacher.npz").exists()
    splits = StratifiedKFold(5, shuffle=True, random_state=55)
    for mask, (_, held_out) in zip(
        masks, splits.split(paths, y + 2 * sashimi), strict=True
    ):
        expected = use.copy()
        expected[held_out] = False
        np.testing.assert_array_equal(mask, expected)
    np.testing.assert_array_equal(np.sum(masks, axis=0), 4 * use)
    with np.load(output) as result:
        np.testing.assert_array_equal(result["paths"], paths)
        np.testing.assert_array_equal(result["fold"], fold)
        assert np.isfinite(result["logits"]).all()
        np.testing.assert_array_equal(result["logits"] > 0, y)


@pytest.mark.parametrize("field", ["paths", "fold"])
def test_teacher_rejects_misaligned_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    (tmp_path / "manifest.csv").write_text("file,fold\ntrain/sushi/1.jpg,fit\n")
    reference = {"paths": ["train/sushi/1.jpg"], "fold": ["fit"]}
    reference[field] = ["mismatch"]
    np.savez(tmp_path / "teacher.npz", paths=reference["paths"], fold=reference["fold"])
    monkeypatch.setattr(train, "HERE", tmp_path)
    monkeypatch.setattr(
        "sys.argv",
        ["train.py", "--device", "cpu", "--teacher-v2", "--out", str(tmp_path)],
    )
    with pytest.raises(ValueError, match="画像の順序または分割"):
        train.main()
