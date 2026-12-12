"""F1: label propagation thuần trên đồ thị token–token, theo thời gian (không đặc trưng, không học).

Điểm của token = lan nhãn từ các láng giềng tạo trước có kết cục đã biết trước đầu giờ tạo
(src/models/label_feats.py). Trả lời câu hỏi: riêng thông tin nhãn láng giềng đạt bao nhiêu PR-AUC.
λ (độ co về tỉ lệ dương của train) và số bước chọn trên val.

Ví dụ:
    python -m src.models.label_prop --tag pilot_v2 --train ... --val ... --test ...
"""
import argparse
import itertools
import json
import time

import numpy as np
from sklearn.metrics import average_precision_score

from src.config import CHECKPOINTS, EXPERIMENTS, SPLITS
from src.models.graph_common import finish, load_nodes
from src.models.label_feats import known_split, label_prop, rowsum, train_prior

GRID = {"lam": [0.5, 1.0, 4.0, 16.0, 64.0], "iters": [1, 2, 3]}  # pilot_v2 chọn λ=4 ở biên lưới cũ


def run_checkpoint(t: int, splits: dict, preds_name: str) -> dict:
    t0 = time.time()
    df, cols, P, A, parts = load_nodes(t, splits)
    mints = df.mint.to_numpy()
    Wg, Wb, Wu = known_split(A, mints)
    prior = train_prior(df, parts)
    tot = A.nnz
    print(f"[F1 {t}s] cạnh {tot:,}: láng giềng tốt đã biết {Wg.nnz / tot:.1%}, xấu đã biết {Wb.nnz / tot:.1%}, "
          f"chưa biết {Wu.nnz / tot:.1%}; nút chấm có ≥1 láng giềng đã biết: "
          f"{np.mean((rowsum(Wg) + rowsum(Wb))[np.concatenate(list(parts.values()))] > 0):.1%}", flush=True)
    y = df.label.fillna(0).astype(int).to_numpy()
    best = None
    for lam, iters in itertools.product(*GRID.values()):
        s = label_prop(Wg, Wb, Wu, prior, lam, iters)
        ap = average_precision_score(y[parts["val"]], s[parts["val"]])
        if best is None or ap > best[0]:
            best = (ap, {"lam": lam, "iters": iters}, s)
    ap, params, s = best
    print(f"[F1 {t}s] chọn {params} (val PR-AUC {ap:.3f}), test PR-AUC "
          f"{average_precision_score(y[parts['test']], s[parts['test']]):.3f} ({time.time() - t0:.0f}s)", flush=True)
    return finish(df, parts, {0: s}, t, preds_name, params, ["label_prop"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", type=int, nargs="+", default=CHECKPOINTS)
    for k in ("train", "val", "test"):
        ap.add_argument(f"--{k}", nargs=2, metavar=("START", "END"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0], help="bỏ qua: mô hình tất định")
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    splits = {k: tuple(getattr(a, k)) if getattr(a, k) else SPLITS[k] for k in ("train", "val", "test")}
    name = "label_prop"
    results = [run_checkpoint(t, splits, f"{name}_{a.tag}") for t in a.checkpoints]
    out = EXPERIMENTS / f"{name}_{a.tag}.json"
    out.write_text(json.dumps({"splits": splits, "results": results}, indent=2, ensure_ascii=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
