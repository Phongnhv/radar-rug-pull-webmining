"""Đánh giá chung cho mọi mô hình: PR-AUC (lớp sống sót) và MCC, tách nhóm toàn bộ / ví tạo mới."""
import numpy as np
from sklearn.metrics import average_precision_score, matthews_corrcoef


def best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Ngưỡng tối đa MCC, chọn trên tập validation rồi dùng lại cho test."""
    qs = np.unique(np.quantile(p, np.linspace(0.5, 0.999, 200)))
    scores = [matthews_corrcoef(y, p >= q) for q in qs]
    return float(qs[int(np.argmax(scores))])


def metrics(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    y = np.asarray(y).astype(int)
    out = {"n": int(len(y)), "n_pos": int(y.sum()), "base_rate": float(y.mean()) if len(y) else float("nan")}
    if len(y) and 0 < y.sum() < len(y):
        out["pr_auc"] = float(average_precision_score(y, p))
        out["mcc"] = float(matthews_corrcoef(y, p >= thr))
    else:
        out["pr_auc"] = out["mcc"] = float("nan")
    return out


def report(df, score_col: str, thr: float) -> dict:
    """df cần cột label, is_new_creator và cột điểm."""
    res = {"all": metrics(df["label"].values, df[score_col].values, thr)}
    cs = df[df["is_new_creator"] == 1]
    res["cold_start"] = metrics(cs["label"].values, cs[score_col].values, thr)
    return res
