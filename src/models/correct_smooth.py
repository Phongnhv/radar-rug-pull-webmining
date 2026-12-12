"""F2a: Correct & Smooth (Huang et al. 2021) trên GBT baseline, theo thời gian.

1. Mô hình gốc: GBT baseline (cùng đặc trưng, cùng tham số đã chọn trong experiments/gbt_baseline_<tag>.json).
   Điểm của nút train lấy ngoài mẫu (out-of-fold, 4 khối thời gian) để phần dư không bị co về 0.
   Mọi nút khác (val, test, token ngữ cảnh) dùng mô hình học trên toàn bộ train.
2. Correct: cộng phần dư y_j − p_j của các láng giềng có kết cục đã biết trước đầu giờ tạo:
   p'_i = p_i + α · Σ w_ij (y_j − p_j) / (Σ w_ij + 1).
3. Smooth: p''_i = (1 − β) p'_i + β · trung bình có trọng số của (nhãn đã biết, hoặc p'_j nếu chưa biết).
α, β chọn trên val. Nhãn láng giềng "đã biết" theo đúng quy ước hạt giống của lan điểm (label_feats.py).

Ví dụ:
    python -m src.models.correct_smooth --tag pilot_v2 --train ... --val ... --test ...
"""
import argparse
import itertools
import json
import time

import numpy as np
from sklearn.metrics import average_precision_score

from src.config import CHECKPOINTS, EXPERIMENTS, SPLITS
from src.models.gbt import _fit, fit_select
from src.models.graph_common import finish, load_nodes
from src.models.label_feats import known_split, rowsum

ALPHA = [0.0, 0.5, 1.0, 2.0]
BETA = [0.0, 0.2, 0.4, 0.6, 0.8]
N_FOLDS = 4


def base_params(tag: str, t: int):
    f = EXPERIMENTS / f"gbt_baseline_{tag}.json"
    if f.exists():
        for r in json.loads(f.read_text(encoding="utf-8"))["results"]:
            if r["checkpoint_s"] == t:
                return r["runs"][0]["params"]
    return None


def base_scores(df, cols, parts, params, seed) -> np.ndarray:
    """Điểm GBT cho mọi nút; nút train lấy out-of-fold theo khối thời gian."""
    tr = parts["train"]
    X = df[cols]
    y = df.label.fillna(0).astype(int)
    full = _fit(df.iloc[tr].assign(label=y.iloc[tr]), cols, params, seed)
    p = full.predict_proba(X)[:, 1]
    order = tr[np.argsort(df.created_ts.to_numpy()[tr], kind="stable")]
    for fold in np.array_split(order, N_FOLDS):
        rest = np.setdiff1d(tr, fold)
        m = _fit(df.iloc[rest].assign(label=y.iloc[rest]), cols, params, seed)
        p[fold] = m.predict_proba(X.iloc[fold])[:, 1]
    return p


def correct_smooth(p, Wg, Wb, Wu, alpha, beta):
    g, b, u = rowsum(Wg), rowsum(Wb), rowsum(Wu)
    err = (Wg @ (1.0 - p) - Wb @ p) / (g + b + 1.0)
    pc = np.clip(p + alpha * err, 0.0, 1.0)
    tot = g + b + u
    with np.errstate(invalid="ignore", divide="ignore"):
        nb = np.where(tot > 0, (g + Wu @ pc) / tot, pc)
    return (1 - beta) * pc + beta * nb


def run_checkpoint(t: int, splits: dict, seeds, tag: str, preds_name: str) -> dict:
    t0 = time.time()
    df, cols, P, A, parts = load_nodes(t, splits)
    Wg, Wb, Wu = known_split(A, df.mint.to_numpy())
    y = df.label.fillna(0).astype(int).to_numpy()
    params = base_params(tag, t)
    if params is None:
        tr, va = df.iloc[parts["train"]].copy(), df.iloc[parts["val"]].copy()
        tr["label"], va["label"] = y[parts["train"]], y[parts["val"]]
        params = fit_select(tr, va, cols, seeds[0])[1]
    print(f"[C&S {t}s] tham số GBT gốc {params}", flush=True)
    bases = {s: base_scores(df, cols, parts, params, s) for s in seeds}
    v = parts["val"]
    best = None
    for a_, b_ in itertools.product(ALPHA, BETA):
        ap = average_precision_score(y[v], correct_smooth(bases[seeds[0]], Wg, Wb, Wu, a_, b_)[v])
        if best is None or ap > best[0]:
            best = (ap, a_, b_)
    ap, alpha, beta = best
    print(f"[C&S {t}s] gốc val PR-AUC {average_precision_score(y[v], bases[seeds[0]][v]):.3f} -> "
          f"α={alpha}, β={beta}: {ap:.3f} ({time.time() - t0:.0f}s)", flush=True)
    scores = {s: correct_smooth(p, Wg, Wb, Wu, alpha, beta) for s, p in bases.items()}
    return finish(df, parts, scores, t, preds_name, {**params, "alpha": alpha, "beta": beta}, cols)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", type=int, nargs="+", default=CHECKPOINTS)
    for k in ("train", "val", "test"):
        ap.add_argument(f"--{k}", nargs=2, metavar=("START", "END"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    splits = {k: tuple(getattr(a, k)) if getattr(a, k) else SPLITS[k] for k in ("train", "val", "test")}
    name = "correct_smooth"
    results = [run_checkpoint(t, splits, a.seeds, a.tag, f"{name}_{a.tag}") for t in a.checkpoints]
    out = EXPERIMENTS / f"{name}_{a.tag}.json"
    out.write_text(json.dumps({"splits": splits, "results": results}, indent=2, ensure_ascii=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
