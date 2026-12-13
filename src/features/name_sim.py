"""C1: độ giống tên/ký hiệu token với các token tạo trong 24 giờ trước có kết cục đã biết.

Tên + ký hiệu được chuẩn hóa (chữ thường, bỏ ký tự lạ), biểu diễn bằng n-gram ký tự 2–4 qua
HashingVectorizer (không cần học từ dữ liệu, không tải mô hình), chuẩn hóa L2, độ giống = cosine.
Với token tạo trong giờ [h, h+1): so với các token tạo trong [h − 24h, h); kết cục chỉ tính khi đã xảy ra
trước h (cùng quy ước hạt giống của lan điểm), nên không rò rỉ. Tên có ngay lúc tạo, nên mọi mốc dùng chung
một bộ đặc trưng; ghi ra name_feats_{t}s.parquet để `gbt --extra name` ghép vào.

    python -m src.features.name_sim --start 2026-08-15 --end 2026-08-28
"""
import argparse
import re
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer

from src.config import CHECKPOINTS, PROC
from src.data.hf_files import parse_day

WIN_S, STEP_S, CHUNK, TOPK, KNN_MIN = 86400, 3600, 256, 10, 0.3


def norm(s: pd.Series) -> pd.Series:
    return s.fillna("").str.lower().map(lambda x: re.sub(r"[^0-9a-zÀ-￿]+", " ", x).strip())


def build(start: str, end: str) -> pd.DataFrame:
    s, e = int(parse_day(start).timestamp()), int(parse_day(end).timestamp())
    tok = pd.read_parquet(PROC / "tokens.parquet",
                          columns=["mint", "token_name", "symbol", "created_ts", "slot", "tx_index", "rug_ts",
                                   "graduated_ts", "grad_5s", "label", "exclude", "outcome_ts"])
    tok = tok[(tok.created_ts >= s - WIN_S) & (tok.created_ts < e)]
    tok = tok.sort_values(["created_ts", "slot", "tx_index"]).reset_index(drop=True)
    fl = lambda c: tok[c].astype("float64").fillna(np.inf).to_numpy()
    rug = fl("rug_ts")
    grad = np.where(tok.grad_5s.fillna(False).to_numpy(), np.inf, fl("graduated_ts"))
    good = np.minimum(grad, np.where((tok.label == 1) & ~tok.exclude.astype(bool), fl("outcome_ts"), np.inf))
    created = tok.created_ts.to_numpy()
    text = (norm(tok.token_name) + " " + norm(tok.symbol)).to_numpy()
    X = HashingVectorizer(analyzer="char_wb", ngram_range=(2, 4), n_features=2**18, norm="l2",
                          alternate_sign=False).transform(text).tocsr()
    empty = np.asarray(X.getnnz(axis=1) == 0)

    out = []
    t0 = time.time()
    for h in range(s - s % STEP_S, e, STEP_S):
        a, b = np.searchsorted(created, [max(h, s), min(h + STEP_S, e)])
        if a >= b:
            continue
        r0 = np.searchsorted(created, h - WIN_S)
        R = X[r0:a]
        kb = rug[r0:a] < h
        kg = (good[r0:a] < h) & ~kb
        known = kb | kg
        for c0 in range(a, b, CHUNK):
            c1 = min(c0 + CHUNK, b)
            S = (X[c0:c1] @ R.T).toarray() if R.shape[0] else np.zeros((c1 - c0, 0))
            f = pd.DataFrame({"mint": tok.mint.to_numpy()[c0:c1]})
            mx = lambda m: S[:, m].max(axis=1) if m.any() else np.zeros(c1 - c0)
            f["nm_sim_any_max"], f["nm_sim_bad_max"], f["nm_sim_good_max"] = mx(np.ones(len(kb), bool)), mx(kb), mx(kg)
            f["nm_n_sim50"] = (S >= 0.5).sum(axis=1)
            # top-k token có kết cục đã biết, giống ít nhất KNN_MIN: tỉ lệ tốt
            Sk = np.where(known[None, :], S, -1.0)
            k = min(TOPK, Sk.shape[1])
            if k:
                idx = np.argpartition(-Sk, k - 1, axis=1)[:, :k]
                sims = np.take_along_axis(Sk, idx, axis=1)
                ok = sims >= KNN_MIN
                g = kg[idx] & ok
                n = ok.sum(axis=1)
                f["nm_knn_n"] = n
                f["nm_knn_good_rate"] = np.where(n > 0, g.sum(axis=1) / np.maximum(n, 1), np.nan)
            else:
                f["nm_knn_n"], f["nm_knn_good_rate"] = 0, np.nan
            f.loc[empty[c0:c1], [c for c in f.columns if c != "mint"]] = np.nan
            out.append(f)
        if (h // STEP_S) % 24 == 0:
            print(f"  {pd.to_datetime(h, unit='s')}: {b - a} token, so với {a - r0}, {time.time() - t0:.0f}s", flush=True)
    return pd.concat(out, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    a = ap.parse_args()
    df = build(a.start, a.end)
    for t in CHECKPOINTS:
        df.to_parquet(PROC / f"name_feats_{t}s.parquet", index=False)
    print(f"-> name_feats_*s.parquet: {len(df):,} token; độ giống tên với token rug >= 0.5: "
          f"{(df.nm_sim_bad_max >= 0.5).mean():.1%}; tỉ lệ có láng giềng tên: {(df.nm_knn_n > 0).mean():.1%}")


if __name__ == "__main__":
    main()
