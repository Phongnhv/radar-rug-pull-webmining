"""Phần dùng chung cho các baseline đồ thị (XGB-Graph, GNN): nạp nút, đặc trưng, đồ thị token–token."""
import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.config import PROC
from src.models.gbt import feature_cols, split


def load_nodes(t: int, splits: dict, restrict_k: int = 1):
    """Trả về (df theo thứ tự nút, ma trận cột đặc trưng, tên cột, A_in chuẩn hóa hàng, chỉ số train/val/test).

    df chứa mọi token (cả token ngoài khoảng chấm, làm ngữ cảnh). Tập chấm giống GBT baseline:
    không bị loại, và có đặc trưng lan điểm k=restrict_k (cùng tập token cho mọi mô hình).
    """
    g = np.load(PROC / f"token_graph_{t}s.npz", allow_pickle=True)
    mints = g["mint"]
    df = pd.read_parquet(PROC / f"features_{t}s.parquet")
    df = df.set_index("mint").reindex(mints).reset_index().rename(columns={"index": "mint"})
    cols = feature_cols(df)
    keep = set(pd.read_parquet(PROC / f"graph_feats_{t}s_k{restrict_k}.parquet", columns=["mint"]).mint)
    df["in_eval"] = df.mint.isin(keep) & (df.exclude == False) & df.label.notna()  # noqa: E712
    df["node"] = np.arange(len(df))
    parts = {k: v[v.in_eval].node.to_numpy() for k, v in split(df, splits).items()}
    n = len(df)
    A = sp.csr_matrix((g["w"], (g["dst"], g["src"])), shape=(n, n))  # hàng = nút nhận
    deg = np.asarray(A.sum(axis=1)).ravel()
    P = sp.diags(1.0 / np.maximum(deg, 1e-12)) @ A
    return df, cols, P.tocsr(), A, parts


def transform(X: np.ndarray, train_idx: np.ndarray) -> np.ndarray:
    """sign·log1p|x| rồi chuẩn hóa theo train; NaN -> 0 (bằng trung bình train)."""
    X = np.sign(X) * np.log1p(np.abs(X))
    mu = np.nanmean(X[train_idx], axis=0)
    sd = np.nanstd(X[train_idx], axis=0)
    X = (X - mu) / np.where(sd > 0, sd, 1.0)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def finish(df: pd.DataFrame, parts: dict, scores: dict, t: int, preds_name: str, params: dict,
           features: list[str]) -> dict:
    """Báo cáo chung cho các mô hình cho điểm trực tiếp trên nút (không qua fit_report).

    scores: {seed: mảng điểm theo thứ tự nút}. Ngưỡng MCC chọn trên val; lưu điểm val/test vào
    experiments/preds/ giống GBT để evaluate.py dùng được.
    """
    from src.config import EXPERIMENTS
    from src.eval import best_threshold, report
    sub = {k: df.iloc[v][["mint", "created_ts", "label", "is_new_creator"]].reset_index(drop=True)
           for k, v in parts.items()}
    for k in sub:
        sub[k]["label"] = sub[k]["label"].astype(int)
    runs = []
    for seed, score in scores.items():
        for k in ("val", "test"):
            sub[k]["score"] = score[parts[k]]
            sub[k][f"score_s{seed}"] = sub[k]["score"]
        thr = best_threshold(sub["val"].label.values, sub["val"].score.values)
        runs.append({"seed": seed, "params": params, "thr": thr,
                     "val": report(sub["val"], "score", thr), "test": report(sub["test"], "score", thr)})

    def agg(g, k):
        v = [r["test"][g][k] for r in runs]
        return float(np.mean(v)), float(np.std(v))
    summary = {g: {k: agg(g, k) for k in ("pr_auc", "mcc")} for g in ("all", "cold_start")}
    keep = ["mint", "created_ts", "label", "is_new_creator"] + [f"score_s{x}" for x in scores]
    d = EXPERIMENTS / "preds"
    d.mkdir(parents=True, exist_ok=True)
    pd.concat([sub[k][keep].assign(split=k) for k in ("val", "test")], ignore_index=True) \
        .to_parquet(d / f"{preds_name}_{t}s.parquet", index=False)
    sizes = {k: {"n": len(v), "pos_rate": float(v.label.mean()) if len(v) else None,
                 "new_creator_share": float(v.is_new_creator.mean()) if len(v) else None} for k, v in sub.items()}
    return {"checkpoint_s": t, "features": features, "sizes": sizes, "test_summary": summary, "runs": runs}
