"""Baseline GBT không dùng đồ thị (sklearn HistGradientBoosting).

Chọn tham số và ngưỡng MCC trên val, báo cáo trên test. Kết quả lưu ở experiments/.

Ví dụ:
    python -m src.models.gbt                         # dùng SPLITS trong config
    python -m src.models.gbt --train 2026-08-13 2026-08-16 --val 2026-08-16 2026-08-17 \
        --test 2026-08-17 2026-08-18 --tag smoke
"""
import argparse
import itertools
import json
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

from src.config import CHECKPOINTS, EXPERIMENTS, PROC, SPLITS
from src.data.hf_files import parse_day
from src.eval import best_threshold, report
from src.features.baseline_features import ID_COLS

EXTRA = {"group": "_grp", "name": "_name"}  # đặc trưng bổ sung (file <tên>_feats_<t>s.parquet) -> hậu tố tên kết quả
GRID = {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31], "l2_regularization": [0.0, 1.0]}


def split(df: pd.DataFrame, splits: dict) -> dict:
    out = {}
    for name, (a, b) in splits.items():
        lo, hi = parse_day(a).timestamp(), parse_day(b).timestamp()
        out[name] = df[(df.created_ts >= lo) & (df.created_ts < hi)].reset_index(drop=True)
    return out


def feature_cols(df: pd.DataFrame, extra_drop=()) -> list[str]:
    return [c for c in df.columns if c not in set(ID_COLS) | set(extra_drop)]


def _fit(tr, cols, params, seed):
    m = HistGradientBoostingClassifier(max_iter=400, early_stopping=True, validation_fraction=0.1,
                                       n_iter_no_change=30, random_state=seed, **params)
    return m.fit(tr[cols], tr.label)


def fit_select(tr, va, cols, seed=0, params=None):
    """Chọn tham số trên val (chỉ làm một lần, với seed đầu); các seed sau dùng lại tham số đó."""
    grid = [params] if params else [dict(zip(GRID.keys(), v)) for v in itertools.product(*GRID.values())]
    best = None
    for pr in grid:
        m = _fit(tr, cols, pr, seed)
        ap = average_precision_score(va.label, m.predict_proba(va[cols])[:, 1])
        if best is None or ap > best[0]:
            best = (ap, pr, m)
    return best


def run_checkpoint(t: int, splits: dict, seeds=(0, 1, 2), graph_k: int | None = None,
                   restrict_k: int | None = None, preds_name: str | None = None,
                   graph_suffix: str = "", extra=(), drop: str | None = None) -> dict:
    df = pd.read_parquet(PROC / f"features_{t}s.parquet")
    for e in extra:  # A5...: token không có dòng trong file bổ sung = 0 (không có ví chung)
        x = pd.read_parquet(PROC / f"{e}_feats_{t}s.parquet")
        df = df.merge(x, on="mint", how="left", indicator=True)
        # chỉ điền 0 cho token không có dòng trong file (giữ NaN có nghĩa trong file, vd tỉ lệ không xác định)
        cnt = [c for c in x.columns if c != "mint" and not c.endswith("rate2") and not c.endswith("_rate")]
        miss = df.pop("_merge") == "left_only"
        df.loc[miss, cnt] = 0
    df = df[~df.exclude].copy()
    # restrict_k: chỉ giữ token có đặc trưng đồ thị (để baseline và bản có đồ thị chấm trên cùng tập)
    k_rows = graph_k or restrict_k
    if k_rows:
        g = pd.read_parquet(PROC / f"graph_feats_{t}s_k{k_rows}{graph_suffix if graph_k else ''}.parquet")
        df = df.merge(g if graph_k else g[["mint"]], on="mint", how="inner")
    # Ablation: bỏ các cột khớp biểu thức chính quy drop
    drop_cols = [c for c in df.columns if drop and re.search(drop, c)]
    if drop:
        print(f"[{t}s] bỏ {len(drop_cols)} cột: {drop_cols}", flush=True)
    return fit_report(df, t, splits, seeds, preds_name, drop_cols)


def fit_report(df: pd.DataFrame, t: int, splits: dict, seeds=(0, 1, 2), preds_name: str | None = None,
               drop_cols=()) -> dict:
    """Chọn tham số trên val, chạy các seed, báo cáo test; dùng chung cho GBT và XGB-Graph."""
    parts = split(df, splits)
    cols = feature_cols(df, drop_cols)
    runs, params = [], None
    for seed in seeds:
        ap_val, params, m = fit_select(parts["train"], parts["val"], cols, seed, params)
        for k in ("val", "test"):
            parts[k]["score"] = m.predict_proba(parts[k][cols])[:, 1]
        for k in ("val", "test"):
            parts[k][f"score_s{seed}"] = parts[k]["score"]
        thr = best_threshold(parts["val"].label.values, parts["val"].score.values)
        runs.append({"seed": seed, "params": params, "thr": thr,
                     "val": report(parts["val"], "score", thr), "test": report(parts["test"], "score", thr)})
    def agg(path):
        v = [r["test"][path[0]][path[1]] for r in runs]
        return float(np.mean(v)), float(np.std(v))
    summary = {g: {k: agg((g, k)) for k in ("pr_auc", "mcc")} for g in ("all", "cold_start")}
    sizes = {k: {"n": len(v), "pos_rate": float(v.label.mean()) if len(v) else None,
                 "new_creator_share": float(v.is_new_creator.mean()) if len(v) else None}
             for k, v in parts.items()}
    if preds_name:
        # Điểm dự đoán của từng token (val + test) để tính khoảng tin cậy bootstrap, kết quả theo ngày
        keep = ["mint", "created_ts", "label", "is_new_creator"] + [f"score_s{x}" for x in seeds]
        out = pd.concat([parts[k][keep].assign(split=k) for k in ("val", "test")], ignore_index=True)
        d = EXPERIMENTS / "preds"
        d.mkdir(parents=True, exist_ok=True)
        out.to_parquet(d / f"{preds_name}_{t}s.parquet", index=False)
    return {"checkpoint_s": t, "features": cols, "sizes": sizes, "test_summary": summary, "runs": runs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", type=int, nargs="+", default=CHECKPOINTS)
    for k in ("train", "val", "test"):
        ap.add_argument(f"--{k}", nargs=2, metavar=("START", "END"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--tag", default="main")
    ap.add_argument("--graph", type=int, metavar="K", help="thêm đặc trưng lan điểm k bước")
    ap.add_argument("--restrict", type=int, metavar="K",
                    help="không thêm đặc trưng đồ thị, nhưng chỉ dùng các token có graph_feats_k{K}")
    ap.add_argument("--graph-suffix", default="", help="hậu tố file đặc trưng đồ thị, vd _shuf (kiểm tra rò rỉ)")
    ap.add_argument("--drop", help="ablation: bỏ các cột khớp biểu thức chính quy này")
    ap.add_argument("--name", help="đặt tên kết quả (mặc định suy từ --graph/--extra)")
    ap.add_argument("--extra", nargs="+", default=[], choices=list(EXTRA), help="đặc trưng bổ sung, vd group (A5)")
    a = ap.parse_args()
    splits = {k: tuple(getattr(a, k)) if getattr(a, k) else SPLITS[k] for k in ("train", "val", "test")}
    EXPERIMENTS.mkdir(exist_ok=True)
    name = a.name or ((f"gbt_graph_k{a.graph}{a.graph_suffix}" if a.graph else "gbt_baseline")
                      + "".join(EXTRA[e] for e in a.extra))
    results = [run_checkpoint(t, splits, a.seeds, a.graph, a.restrict, f"{name}_{a.tag}", a.graph_suffix, a.extra,
                              a.drop)
               for t in a.checkpoints]
    out = EXPERIMENTS / f"{name}_{a.tag}.json"
    out.write_text(json.dumps({"splits": splits, "results": results}, indent=2, ensure_ascii=False))
    print(f"\n{name} ({a.tag}) — test, trung bình ± độ lệch qua {len(a.seeds)} seed")
    print(f"{'mốc':>5} | {'PR-AUC all':>15} | {'MCC all':>15} | {'PR-AUC cold':>15} | {'MCC cold':>15} | base rate")
    for r in results:
        s = r["test_summary"]
        f = lambda x: f"{x[0]:.3f} ± {x[1]:.3f}"
        print(f"{r['checkpoint_s']:>4}s | {f(s['all']['pr_auc']):>15} | {f(s['all']['mcc']):>15} | "
              f"{f(s['cold_start']['pr_auc']):>15} | {f(s['cold_start']['mcc']):>15} | "
              f"{r['sizes']['test']['pos_rate']:.3f}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
