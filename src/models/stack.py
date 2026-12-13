"""C3: stacking. Meta-learner hồi quy logistic trên logit điểm (trung bình seed) của các mô hình nền.

Học trên val (các mô hình nền chưa thấy nhãn val khi học trọng số, chỉ dùng val để dừng sớm / chọn tham số),
áp lên test. Ngưỡng MCC chọn trên điểm val dự đoán chéo 5 phần (cross_val_predict), để ngưỡng không lạc quan.
Chỉ dùng token có mặt trong mọi mô hình nền.

    python -m src.models.stack --tag pilot_v3 --base gbt_graph_k1_v3 gru_seq xgb_graph_lbl --name stack
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import CHECKPOINTS, EXPERIMENTS
from src.eval import best_threshold, report


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def run(t: int, tag: str, base: list[str], name: str) -> dict:
    df = None
    for b in base:
        x = pd.read_parquet(EXPERIMENTS / "preds" / f"{b}_{tag}_{t}s.parquet")
        x[b] = logit(x.filter(like="score_s").mean(axis=1).to_numpy())
        x = x[["mint", "split", "created_ts", "label", "is_new_creator", b]]
        df = x if df is None else df.merge(x[["mint", b]], on="mint", how="inner")
    va, te = df[df.split == "val"].copy(), df[df.split == "test"].copy()
    m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    va["score"] = cross_val_predict(m, va[base], va.label, cv=5, method="predict_proba")[:, 1]
    m.fit(va[base], va.label)
    te["score"] = m.predict_proba(te[base])[:, 1]
    thr = best_threshold(va.label.values, va.score.values)
    va["score_s0"], te["score_s0"] = va.score, te.score
    keep = ["mint", "created_ts", "label", "is_new_creator", "score_s0"]
    pd.concat([va[keep].assign(split="val"), te[keep].assign(split="test")], ignore_index=True) \
        .to_parquet(EXPERIMENTS / "preds" / f"{name}_{tag}_{t}s.parquet", index=False)
    run = {"seed": 0, "params": {"base": base, "coef": m[-1].coef_.ravel().round(4).tolist()}, "thr": thr,
           "val": report(va, "score", thr), "test": report(te, "score", thr)}
    summary = {g: {k: (run["test"][g][k], 0.0) for k in ("pr_auc", "mcc")} for g in ("all", "cold_start")}
    sizes = {k: {"n": len(v), "pos_rate": float(v.label.mean()), "new_creator_share": float(v.is_new_creator.mean())}
             for k, v in (("val", va), ("test", te))}
    print(f"[{name} {t}s] hệ số {dict(zip(base, run['params']['coef']))}, test PR-AUC {run['test']['all']['pr_auc']:.3f}",
          flush=True)
    return {"checkpoint_s": t, "features": base, "sizes": sizes, "test_summary": summary, "runs": [run]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--base", nargs="+", required=True)
    ap.add_argument("--name", default="stack")
    ap.add_argument("--checkpoints", type=int, nargs="+", default=CHECKPOINTS)
    a = ap.parse_args()
    results = [run(t, a.tag, a.base, a.name) for t in a.checkpoints]
    out = EXPERIMENTS / f"{a.name}_{a.tag}.json"
    ref = EXPERIMENTS / f"{a.base[0]}_{a.tag}.json"
    splits = json.loads(ref.read_text(encoding="utf-8")).get("splits") if ref.exists() else None
    out.write_text(json.dumps({"splits": splits, "base": a.base, "results": results}, indent=2, ensure_ascii=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
