"""Nhãn láng giềng đã biết theo thời gian, dùng chung cho các baseline biết dùng nhãn (F1, F2a, F2b).

Đồ thị là đồ thị token–token có hướng của baseline SOTA (src/graph/token_graph.py): cạnh j -> i chỉ đi
từ token tạo trước sang token tạo sau. Kết cục của láng giềng j được coi là "đã biết" khi chấm token i nếu
nó xảy ra trước h_i = đầu giờ tạo của i, đúng quy ước hạt giống của lan điểm (src/graph/propagate.py):
  xấu = rug_ts < h_i
  tốt = graduated_ts < h_i (bỏ token lên sàn trong 5 giây đầu) hoặc (label = 1, không bị loại, outcome_ts < h_i)
Vì vậy các baseline này nhận đúng lượng thông tin nhãn mà phương pháp của bài nhận. Token i không bao giờ
thấy nhãn của chính nó (không có cạnh i -> i, và kết cục của i xảy ra sau h_i).
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.config import PROC


def outcome_times(mints: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(good_ts, bad_ts, created_ts) theo thứ tự `mints`; inf khi chưa có kết cục tương ứng."""
    tk = pd.read_parquet(PROC / "tokens.parquet",
                         columns=["mint", "created_ts", "rug_ts", "graduated_ts", "grad_5s", "label",
                                  "exclude", "outcome_ts"]).set_index("mint").reindex(mints)
    fl = lambda s: s.astype("float64").fillna(np.inf).to_numpy()
    grad = fl(tk.graduated_ts.where(~tk.grad_5s.fillna(False).astype(bool)))
    surv = fl(tk.outcome_ts.where((tk.label == 1) & ~tk.exclude.fillna(False).astype(bool)))
    return np.minimum(grad, surv), fl(tk.rug_ts), tk.created_ts.astype("float64").to_numpy()


def known_split(A: sp.csr_matrix, mints: np.ndarray, step: int = 3600):
    """Tách A (hàng = nút nhận i, cột = láng giềng j) thành Wg (j tốt đã biết), Wb (j xấu đã biết), Wu (chưa biết)."""
    good_ts, bad_ts, created = outcome_times(mints)
    A = A.tocsr()
    rows = np.repeat(np.arange(A.shape[0]), np.diff(A.indptr))
    h = created[rows] - np.mod(created[rows], step)
    j = A.indices
    kb = bad_ts[j] < h
    kg = (good_ts[j] < h) & ~kb  # cả hai (hiếm): tính là xấu, giống cách lan điểm ưu tiên kết cục xấu đã xảy ra
    def mask(m):
        # chép indices/indptr: eliminate_zeros sửa tại chỗ, không được làm hỏng A và các ma trận kia
        return sp.csr_matrix((A.data * m, A.indices.copy(), A.indptr.copy()), shape=A.shape)
    Wg, Wb = mask(kg), mask(kb)
    Wu = mask(~(kg | kb))
    for W in (Wg, Wb, Wu):
        W.eliminate_zeros()
    return Wg, Wb, Wu


def rowsum(W) -> np.ndarray:
    return np.asarray(W.sum(axis=1)).ravel()


def label_prop(Wg, Wb, Wu, prior: float, lam: float = 1.0, iters: int = 2) -> np.ndarray:
    """Lan nhãn theo thời gian: s_i = (Σ_tốt w + Σ_chưa biết w·s_j + λ·prior) / (Σ w + λ).

    Láng giềng đã biết đóng góp nhãn thật (1 tốt, 0 xấu), láng giềng chưa biết đóng góp ước lượng s_j của
    chính nó (tính từ thông tin trước h_j <= h_i, nên vẫn không rò rỉ). Đồ thị không có chu trình, iters
    bước cho kết quả đúng tới độ sâu iters.
    """
    g, tot = rowsum(Wg), rowsum(Wg) + rowsum(Wb) + rowsum(Wu)
    s = np.full(Wg.shape[0], prior)
    for _ in range(iters):
        s = (g + Wu @ s + lam * prior) / (tot + lam)
    return s


def label_features(A: sp.csr_matrix, mints: np.ndarray, prior: float) -> pd.DataFrame:
    """Đặc trưng nhãn láng giềng cho GNN/XGB-Graph (label trick, F2b): theo thứ tự nút."""
    Wg, Wb, Wu = known_split(A, mints)
    g, b, u = rowsum(Wg), rowsum(Wb), rowsum(Wu)
    k = g + b
    with np.errstate(invalid="ignore", divide="ignore"):
        out = pd.DataFrame({
            "nbl_good_w": g, "nbl_bad_w": b, "nbl_known_frac": np.where(g + b + u > 0, k / (g + b + u), np.nan),
            "nbl_good_rate": np.where(k > 0, g / k, np.nan),
            "nbl_lp1": label_prop(Wg, Wb, Wu, prior, iters=1),
            "nbl_lp3": label_prop(Wg, Wb, Wu, prior, iters=3),
        })
    return out.astype(np.float32)


def train_prior(df: pd.DataFrame, parts: dict) -> float:
    return float(df.label.iloc[parts["train"]].mean())
