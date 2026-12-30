import shutil
import sys
from pathlib import Path

import pytest
import torch

import evaluate
import judge


@pytest.mark.parametrize("model", ["sushi.onnx", "compact/student.onnx"])
def test_judge_reads_onnx_size(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], model: str
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "judge.py",
            "--model",
            model,
            "samples/Sushi_edokyo.jpg",
            "samples/sashimi.jpg",
            "missing.jpg",
        ],
    )
    assert judge.main() == 1
    output = capsys.readouterr().out.splitlines()
    assert output[0].startswith("寿司　+")
    assert output[1].startswith("寿司じゃない")
    assert output[2].startswith("読み込めませんでした")


@pytest.mark.parametrize("mode", ["small", "wrong_threshold", "golf"])
def test_small_comparison(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mode: str,
) -> None:
    root = evaluate.ROOT
    (tmp_path / "predictions.csv").write_text(
        "file,group,label,distilled\n"
        "Sushi_edokyo.jpg,test,1,0\n"
        "Ramen_fuku.jpg,test,0,1\n"
        "test/sashimi/sashimi.jpg,extra,0,1\n"
        "test/sashimi/sashimi.jpg,fresh,0,1\n",
        encoding="ascii",
    )
    (tmp_path / "test/sashimi").mkdir(parents=True)
    shutil.copy(root / "samples/sashimi.jpg", tmp_path / "test/sashimi")
    for name in ("Sushi_edokyo.jpg", "Ramen_fuku.jpg"):
        shutil.copy(root / "samples" / name, tmp_path)
    monkeypatch.setattr(evaluate, "ROOT", tmp_path)
    if mode == "golf":
        monkeypatch.setattr(
            sys, "argv", ["evaluate.py", "--golf", "--data", str(tmp_path)]
        )
        evaluate.main()
        output = capsys.readouterr().out
        assert "寿司  0/1" in output
        assert "それ以外  1/1" in output
        assert "追加の刺身  1/1" in output
        assert "誤→正 1枚  正→誤 0枚" in output
        return

    weights = root / "compact/student.pt"
    if mode == "wrong_threshold":
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        checkpoint["threshold"] = 1000.0
        weights = tmp_path / "wrong.pt"
        torch.save(checkpoint, weights)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate.py",
            "--small",
            "--data",
            str(tmp_path),
            "--model",
            str(root / "compact/student.onnx"),
            "--weights",
            str(weights),
        ],
    )
    if mode == "wrong_threshold":
        with pytest.raises(SystemExit) as exc:
            evaluate.main()
        assert exc.value.code == 1
        assert "判定一致 3/4" in capsys.readouterr().out
    else:
        evaluate.main()
        output = capsys.readouterr().out
        assert "判定一致 4/4  最大絶対差" in output
        assert "誤→正 2枚  正→誤 0枚" in output
        assert "正解率差 +100.0ポイント" in output
        assert "95%区間 +100.0〜+100.0ポイント" in output


@pytest.mark.parametrize(
    "option", [["--small"], ["--model", "a.onnx"], ["--weights", "a.pt"]]
)
def test_golf_rejects_other_models(
    monkeypatch: pytest.MonkeyPatch, option: list[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--golf", *option])
    with pytest.raises(SystemExit) as exc:
        evaluate.main()
    assert exc.value.code == 2
