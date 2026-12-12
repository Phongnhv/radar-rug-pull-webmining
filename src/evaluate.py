"""Đánh giá kỹ kết quả GBT từ điểm dự đoán từng token (experiments/preds/).

1. Mức tăng PR-AUC của bản có đồ thị so với baseline, kèm khoảng tin cậy 95%:
   bootstrap theo khối 1 giờ trên tập test (các token cùng giờ tương quan với nhau),
   ghép cặp (cùng mẫu cho hai mô hình). Báo cả tỉ lệ mẫu có mức tăng <= 0.
2. PR-AUC theo từng ngày test (xem mức tăng có ổn định qua thời gian không).
3. Độ vững với nhãn:
   - bỏ token không có lệnh nào trong 24h (ca dễ, có thể làm số liệu đẹp hơn thực tế);
   - bỏ token lên sàn mà ví tạo bỏ >= 50% SOL mua trước lúc lên sàn (nghi bot tự đẩy lên sàn).

Ví dụ:
    python -m src.evaluate --tag pilot
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.config import CHECKPOINTS, EXPERIMENTS, PROC

SELF_GRAD_SHARE = 0.5


def load(name: str, tag: str, t: int) -> pd.DataFrame | None:
    f = EXPERIMENTS / "preds" / f"{name}_{tag}_{t}s.parquet"
    if not f.exists():
        return None
    df = pd.read_parquet(f)
    df = df[df.split == "test"].copy()
    df["score"] = df.filter(like="score_s").mean(axis=1)  # trung bình các seed
    return df[["mint", "created_ts", "label", "is_new_creator", "score"]]


def ap(y, s) -> float:
    return float(average_precision_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def paired_bootstrap(y, s_base, s_new, block, B: int, rng) -> dict:
    """Bootstrap theo khối: rút có hoàn lại các khối (giờ), giữ nguyên mọi token trong khối."""
    blocks = np.unique(block)
    idx_by_block = {b: np.where(block == b)[0] for b in blocks}
    d0 = ap(y, s_new) - ap(y, s_base)
    deltas = []
    for _ in range(B):
        pick = rng.choice(blocks, size=len(blocks), replace=True)
        idx = np.concatenate([idx_by_block[b] for b in pick])
        yy = y[idx]
        if yy.sum() == 0:
            continue
        deltas.append(ap(yy, s_new[idx]) - ap(yy, s_base[idx]))
    deltas = np.array(deltas)
    return {"delta": d0, "ci_low": float(np.percentile(deltas, 2.5)),
            "ci_high": float(np.percentile(deltas, 97.5)), "p_le_0": float((deltas <= 0).mean()),
            "B": int(len(deltas))}


def evaluate(tag: str, pairs: list[tuple[str, str]], B: int, checkpoints: list[int], suffix: str = "") -> None:
    rng = np.random.default_rng(0)
    tok = pd.read_parquet(PROC / "tokens.parquet",
                          columns=["mint", "n_trades_24h", "grad_24h", "creator_buy_share_pre_grad"])
    tok["self_grad"] = tok.grad_24h & (tok.creator_buy_share_pre_grad.fillna(0) >= SELF_GRAD_SHARE)
    res, lines = {}, [f"# Đánh giá kỹ ({tag})", "",
                      f"Bootstrap ghép cặp theo khối 1 giờ, B = {B}. Δ = PR-AUC(mô hình) − PR-AUC(mô hình so sánh), "
                      "điểm = trung bình các seed. p(Δ≤0) = tỉ lệ mẫu bootstrap có Δ ≤ 0.", ""]
    for new_name, base_name in pairs:
        k = f"{new_name}~{base_name}"
        lines += [f"## {new_name} so với {base_name}", "",
                  "| Mốc | Tập con | n | tỉ lệ dương | PR-AUC so sánh | PR-AUC mô hình | Δ | KTC 95% | p(Δ≤0) |",
                  "|---|---|---|---|---|---|---|---|---|"]
        per_day = []
        for t in checkpoints:
            base, new = load(base_name, tag, t), load(new_name, tag, t)
            if base is None or new is None:
                continue
            df = base.merge(new[["mint", "score"]], on="mint", suffixes=("_base", "_new"))
            df = df.merge(tok, on="mint", how="left")
            df["block"] = df.created_ts // 3600
            subsets = {
                "toàn bộ": df,
                "ví tạo mới": df[df.is_new_creator == 1],
                "bỏ token 0 lệnh": df[df.n_trades_24h > 0],
                "bỏ nghi tự lên sàn": df[~df.self_grad.fillna(False)],
                "ví mới, bỏ 0 lệnh": df[(df.is_new_creator == 1) & (df.n_trades_24h > 0)],
            }
            for name, d in subsets.items():
                y = d.label.to_numpy()
                bs = paired_bootstrap(y, d.score_base.to_numpy(), d.score_new.to_numpy(),
                                      d.block.to_numpy(), B, rng)
                row = {"n": len(d), "pos_rate": float(y.mean()), "ap_base": ap(y, d.score_base.to_numpy()),
                       "ap_new": ap(y, d.score_new.to_numpy()), **bs}
                res[f"{k}|{t}|{name}"] = row
                lines.append(f"| {t} s | {name} | {row['n']:,} | {row['pos_rate']:.3f} | {row['ap_base']:.3f} | "
                             f"{row['ap_new']:.3f} | {row['delta']:+.4f} | [{row['ci_low']:+.4f}, {row['ci_high']:+.4f}] | "
                             f"{row['p_le_0']:.3f} |")
            df["day"] = pd.to_datetime(df.created_ts, unit="s").dt.strftime("%d/%m")
            for day, d in df.groupby("day"):
                y = d.label.to_numpy()
                per_day.append((t, day, len(d), ap(y, d.score_base.to_numpy()), ap(y, d.score_new.to_numpy())))
        lines += ["", f"PR-AUC theo ngày test ({new_name} so với {base_name}):", "",
                  "| Mốc | Ngày | n | so sánh | mô hình | Δ |",
                  "|---|---|---|---|---|---|"]
        for t, day, n, a0, a1 in per_day:
            lines.append(f"| {t} s | {day} | {n:,} | {a0:.3f} | {a1:.3f} | {a1 - a0:+.4f} |")
        lines.append("")
    (EXPERIMENTS / f"eval_{tag}{suffix}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    out = EXPERIMENTS / f"eval_{tag}{suffix}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out.read_text(encoding="utf-8"))


def main() -> None:
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--tag", default="pilot")
    ap_.add_argument("--pairs", nargs="+", default=["gbt_graph_k1:gbt_baseline", "gbt_graph_k2:gbt_baseline"],
                     help="các cặp mô hình:mô hình_so_sánh (tên file trong experiments/preds/)")
    ap_.add_argument("--suffix", default="", help="hậu tố tên file kết quả, vd _sota")
    ap_.add_argument("--B", type=int, default=500)
    ap_.add_argument("--checkpoints", type=int, nargs="+", default=CHECKPOINTS)
    a = ap_.parse_args()
    pairs = [tuple(p.split(":")) for p in a.pairs]
    evaluate(a.tag, pairs, a.B, a.checkpoints, a.suffix)


if __name__ == "__main__":
    main()
