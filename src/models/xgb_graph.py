"""Baseline XGB-Graph (theo GADBench): GBT trên đặc trưng của chính token + đặc trưng gộp từ láng giềng.

Láng giềng lấy từ đồ thị token–token có hướng, không rò rỉ (src/graph/token_graph.py). Gộp các đặc
trưng đã biến đổi log và chuẩn hóa: trung bình 1 bước, trung bình 2 bước, max 1 bước, cùng bậc vào.
Không dùng nhãn của láng giềng: đây là điểm khác với phương pháp lan điểm của bài.
Bộ học giống hệt GBT baseline (sklearn HistGradientBoosting, cùng lưới tham số), để so sánh công bằng.

Ví dụ:
    python -m src.models.xgb_graph --tag pilot_v2 --train ... --val ... --test ...
"""
import argparse
import json

import numpy as np
import pandas as pd

from src.config import CHECKPOINTS, EXPERIMENTS, SPLITS
from src.features.baseline_features import ID_COLS
from src.models.gbt import fit_report
from src.models.graph_common import load_nodes, transform
from src.models.label_feats import label_features, train_prior


def max_agg(A, X: np.ndarray, chunk_edges: int = 2_000_000) -> np.ndarray:
    """max theo hàng trên các láng giềng vào; nút không có láng giềng = 0. Chia khối để đỡ RAM."""
    n, f = X.shape
    out = np.zeros((n, f), dtype=np.float32)
    ptr, idx = A.indptr, A.indices
    start = 0
    while start < n:
        end = int(np.searchsorted(ptr, ptr[start] + chunk_edges, side="right")) - 1
        end = max(end, start + 1)
        end = min(end, n)
        lo, hi = ptr[start], ptr[end]
        if hi > lo:
            rows = np.arange(start, end)
            has = ptr[rows + 1] > ptr[rows]
            vals = X[idx[lo:hi]]
            red = np.maximum.reduceat(vals, (ptr[rows[has]] - lo), axis=0)
            out[rows[has]] = red
        start = end
    return out


def run_checkpoint(t: int, splits: dict, seeds, preds_name: str, use_labels: bool = False) -> dict:
    df, cols, P, A, parts = load_nodes(t, splits)
    X = df[cols].to_numpy(dtype=np.float64, na_value=np.nan)
    Xt = transform(X, parts["train"])
    mean1 = P @ Xt
    mean2 = P @ mean1
    mx1 = max_agg(A, Xt)
    indeg = np.diff(A.indptr)
    agg = pd.DataFrame(np.hstack([mean1, mean2, mx1]).astype(np.float32),
                       columns=[f"nb1_mean_{c}" for c in cols] + [f"nb2_mean_{c}" for c in cols]
                       + [f"nb1_max_{c}" for c in cols])
    agg["nb_indeg"] = indeg
    agg["nb_wdeg"] = np.asarray(A.sum(axis=1)).ravel()
    if use_labels:
        # F2b cho XGB-Graph: thêm nhãn láng giềng đã biết trước đầu giờ tạo
        L = label_features(A, df.mint.to_numpy(), train_prior(df, parts))
        agg = pd.concat([agg, L], axis=1)
    full = pd.concat([df[ID_COLS + cols + ["in_eval"]], agg], axis=1)
    full = full[full.in_eval].drop(columns="in_eval").reset_index(drop=True)
    full["exclude"] = full["exclude"].astype(bool)
    full["label"] = full["label"].astype(int)
    print(f"[{t}s] {len(full):,} token chấm, {len(cols)} đặc trưng gốc + {agg.shape[1]} đặc trưng láng giềng, "
          f"{np.mean(indeg > 0):.1%} nút có láng giềng", flush=True)
    return fit_report(full, t, splits, seeds, preds_name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", type=int, nargs="+", default=CHECKPOINTS)
    for k in ("train", "val", "test"):
        ap.add_argument(f"--{k}", nargs=2, metavar=("START", "END"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--tag", default="main")
    ap.add_argument("--label-feats", action="store_true", help="thêm nhãn láng giềng đã biết; tên thêm _lbl")
    a = ap.parse_args()
    splits = {k: tuple(getattr(a, k)) if getattr(a, k) else SPLITS[k] for k in ("train", "val", "test")}
    name = "xgb_graph" + ("_lbl" if a.label_feats else "")
    results = [run_checkpoint(t, splits, a.seeds, f"{name}_{a.tag}", a.label_feats) for t in a.checkpoints]
    out = EXPERIMENTS / f"{name}_{a.tag}.json"
    out.write_text(json.dumps({"splits": splits, "results": results}, indent=2, ensure_ascii=False))
    for r in results:
        s = r["test_summary"]
        print(f"{r['checkpoint_s']:>4}s PR-AUC {s['all']['pr_auc'][0]:.3f}  cold {s['cold_start']['pr_auc'][0]:.3f}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
