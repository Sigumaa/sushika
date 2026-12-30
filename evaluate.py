"""配布したONNXか新しいONNXを、前回と同じ写真で評価する。"""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from judge import pixels, margin, open_model, MODEL

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--model",type=Path,help="ONNX、入力は NHWC uint8、正の出力が寿司")
    p.add_argument("--small",action="store_true",help="64×64の蒸留版を評価")
    p.add_argument("--workers",type=int,default=4)
    args = p.parse_args()
    model = args.model or (ROOT/"compact/student.onnx" if args.small else MODEL)
    session = open_model(model, threads=1)
    size = int(session.get_inputs()[0].shape[1])
    with (ROOT/"predictions.csv").open(encoding="ascii",newline="") as f:
        rows = list(csv.DictReader(f))
    y = np.array([int(r["label"]) for r in rows],dtype=bool)
    fold = np.array([r["group"] for r in rows])
    main_set,old_set,fresh = fold=="test", fold!="fresh", fold=="fresh"
    sashimi = np.array(["/sashimi/" in r["file"] for r in rows])
    def predict(row):
        return margin(session,pixels(args.data/row["file"],size))
    with ThreadPoolExecutor(args.workers) as pool:
        z = np.fromiter(pool.map(predict,rows),dtype=np.float32)
    if not np.isfinite(z).all():
        raise ValueError("モデルが無効な値を返しました")
    predicted = z > 0
    for name,subset in (("本評価",main_set), ("寿司",y), ("それ以外",~y&main_set),
                        ("既存の刺身",sashimi&old_set), ("追加の刺身",fresh),
                        ("その他全体（前回と同じ2,500枚）",~y&old_set)):
        correct = (predicted[subset]==y[subset]).sum()
        print(f"{name}  {correct}/{subset.sum()}  {correct/subset.sum():.2%}")
    key = "distilled" if args.small else "v2"
    saved = np.array([float(r[key])>0 for r in rows])
    print("配布版と判定が異なった写真", (saved!=predicted).sum(), "枚")
    if args.model is None and (saved!=predicted).any():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
