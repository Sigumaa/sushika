"""ONNXまたは重み込みのsushi.pyを、前回と同じ写真で評価する。"""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from judge import MODEL, margin, open_model, pixels

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--model", type=Path, help="ONNX、入力は NHWC uint8、正の出力が寿司")
    p.add_argument("--small", action="store_true", help="小型CNNを配布版と比較")
    p.add_argument("--golf", action="store_true", help="sushi.pyをCPUで評価")
    p.add_argument(
        "--weights", type=Path, help="小型CNNのPyTorch重みでONNXの判定を照合"
    )
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.golf and (args.small or args.model or args.weights):
        p.error("--golf は --small、--model、--weights と併用できません")
    if args.weights and not args.small:
        p.error("--weights は --small と併用してください")
    with (ROOT / "predictions.csv").open(encoding="ascii", newline="") as f:
        rows = list(csv.DictReader(f))
    y = np.array([int(r["label"]) for r in rows], dtype=bool)
    fold = np.array([r["group"] for r in rows])
    main_set, old_set, fresh = fold == "test", fold != "fresh", fold == "fresh"
    sashimi = np.array(["/sashimi/" in r["file"] for r in rows])

    if args.golf:
        from importlib import import_module

        import torch

        sushi = import_module("sushi").sushi
        torch.set_num_threads(6)
        z = np.empty(len(rows), dtype=np.float32)
        with torch.inference_mode(), ThreadPoolExecutor(args.workers) as pool:
            for start in range(0, len(rows), 12):
                batch = rows[start : start + 12]
                rgb = list(
                    pool.map(lambda r: pixels(args.data / r["file"], 192), batch)
                )
                x = torch.from_numpy(np.stack(rgb)).permute(0, 3, 1, 2).float() / 255
                z[start : start + 12] = sushi(x)[0].numpy()
    else:
        model = args.model or (ROOT / "compact/student.onnx" if args.small else MODEL)
        session = open_model(model, threads=1)
        size = int(session.get_inputs()[0].shape[1])

        def predict(row):
            rgb = pixels(args.data / row["file"], size)
            return margin(session, rgb), rgb if args.weights else None

        with ThreadPoolExecutor(args.workers) as pool:
            margins, images = zip(*pool.map(predict, rows))
        z = np.array(margins, dtype=np.float32)
    if not np.isfinite(z).all():
        raise ValueError("モデルが無効な値を返しました")
    predicted = z > 0
    if args.weights:
        import torch

        from compact.sushi_cnn import load, scores

        torch.set_num_threads(2)
        net, threshold = load(args.weights)
        if net.size != size:
            raise ValueError("PyTorchとONNXの入力サイズが異なります")
        pt = np.empty_like(z)
        for start in range(0, len(images), 64):
            x = torch.from_numpy(np.stack(images[start : start + 64]))
            x = x.permute(0, 3, 1, 2).float() / 255
            pt[start : start + 64] = scores(net, x).numpy() - threshold
        if not np.isfinite(pt).all():
            raise ValueError("PyTorchモデルが無効な値を返しました")
        agree = ((pt > 0) == predicted).sum()
        print(
            f"PyTorch・ONNX 判定一致 {agree}/{len(z)}  最大絶対差 {np.abs(pt - z).max():.6g}"
        )
        if agree != len(z):
            raise SystemExit(1)
    for name, subset in (
        ("本評価", main_set),
        ("寿司", y),
        ("それ以外", ~y & main_set),
        ("既存の刺身", sashimi & old_set),
        ("追加の刺身", fresh),
        ("その他全体（前回と同じ2,500枚）", ~y & old_set),
    ):
        correct = (predicted[subset] == y[subset]).sum()
        print(f"{name}  {correct}/{subset.sum()}  {correct / subset.sum():.2%}")
    key = "distilled" if args.small or args.golf else "v2"
    saved = np.array([float(r[key]) > 0 for r in rows])
    print("配布版と判定が異なった写真", (saved != predicted).sum(), "枚")
    if key == "distilled":
        # 同じ写真での正誤差を、寿司・その他の枚数を保って復元抽出する。
        delta = ((predicted == y).astype(np.int8) - (saved == y))[main_set]
        rng = np.random.default_rng(803)
        totals = np.zeros(10_000)
        for label in (True, False):
            group = delta[y[main_set] == label]
            totals += rng.choice(group, size=(len(totals), len(group))).sum(axis=1)
        lo, hi = np.percentile(totals * 100 / len(delta), [2.5, 97.5])
        print(
            f"本評価の配布小型版比  誤→正 {(delta > 0).sum()}枚  正→誤 {(delta < 0).sum()}枚  "
            f"正解率差 {delta.mean() * 100:+.1f}ポイント（対応ありブートストラップ95%区間 "
            f"{lo:+.1f}〜{hi:+.1f}ポイント）"
        )
    if not args.golf and args.model is None and (saved != predicted).any():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
