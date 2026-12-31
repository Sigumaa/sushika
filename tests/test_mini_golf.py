"""387バイト版と同じ重みと判定を保つ短縮版のテスト。"""

import runpy
from pathlib import Path

import pytest
import torch
from sushi_cnn import read


def weights(path: Path, tmp_path: Path) -> torch.Tensor:
    # ループに入ると初層の k が上書きされる。
    prefix = path.read_bytes().split(b"for k in")[0]
    file = tmp_path / "weights.py"
    file.write_bytes(prefix)
    scope = runpy.run_path(str(file), init_globals={"X": torch.zeros(1, 3, 192, 192)})
    return torch.cat([*scope["W"], scope["k"]], 1)


@pytest.mark.parametrize("size", [379, 378])
def test_mini_golf(size: int, tmp_path: Path) -> None:
    torch.set_num_threads(2)
    original = Path("sushi387.py")
    path = Path(f"sushi{size}.py")
    assert path.stat().st_size == size
    assert torch.equal(weights(path, tmp_path), weights(original, tmp_path))

    for name in ("Sushi_edokyo.jpg", "Ramen_fuku.jpg", "sashimi.jpg"):
        rgb = torch.from_numpy(read(Path("samples") / name, 192))
        x = rgb[None].permute(0, 3, 1, 2).float() / 255 * 4 - 2
        ref = runpy.run_path(str(original), init_globals={"X": x.clone()})
        out = runpy.run_path(str(path), init_globals={"X": x})
        assert out["p"].item() == ref["p"].item()
        if size == 379:
            assert torch.equal(out["X"], ref["X"])
        else:
            torch.testing.assert_close(out["X"], ref["X"], rtol=1e-5, atol=1e-5)
