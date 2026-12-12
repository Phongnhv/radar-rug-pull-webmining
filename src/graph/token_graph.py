"""Đồ thị token–token có hướng, không rò rỉ thời gian, cho các baseline GNN / XGB-Graph.

Cạnh j -> i (j tạo trước i) khi có một ví đã giao dịch với cả hai token, mỗi token trong t giây
đầu của nó (ví tạo cũng tính là đã giao dịch ở giây 0). Với mỗi ví, token i chỉ nối từ M token
gần nhất trước đó mà ví đã chạm (trong cửa sổ 7 ngày). Ví đã chạm quá HUB_MAX token TRƯỚC đó
thì bỏ, chỉ dùng thông tin quá khứ.

Vì sao không rò rỉ: đặc trưng của j ở mốc t có tại created_j + t <= created_i + t, còn cả hai
cạnh ví–token đều xảy ra trước mốc chấm của token tương ứng. Tin nhắn chỉ đi từ quá khứ đến
hiện tại, nên nút train không bao giờ nhận thông tin từ nút val/test. Nhãn không được dùng.

Đầu ra: data/processed/token_graph_<t>s.npz gồm mint (thứ tự nút), src, dst, w (số ví chung).

Ví dụ:
    python -m src.graph.token_graph --checkpoints 0 30 60 300
"""
import argparse
import time

import duckdb
import numpy as np
import pandas as pd

from src.config import duck, CHECKPOINTS, PROC, TRADES_DIR

M_PREV = 5
WINDOW_S = 7 * 86_400
HUB_MAX = 2000


def load_edges(t_max: int) -> tuple[np.ndarray, pd.DataFrame]:
    con = duck(duckdb.connect())
    tokens = (PROC / "tokens.parquet").as_posix()
    trades = (TRADES_DIR / "*.parquet").as_posix()
    con.execute(f"""
        CREATE TEMP TABLE tk AS
        SELECT (row_number() OVER (ORDER BY created_ts, slot, tx_index) - 1)::INT AS m,
               mint, creator, created_ts
        FROM '{tokens}'
    """)
    # GROUP BY với min(): lệnh trùng giữa các file không làm đổi kết quả
    e = con.execute(f"""
        WITH x AS (
            SELECT t.wallet, t.mint, min(t.offset_s) AS off
            FROM read_parquet('{trades}') t SEMI JOIN tk USING (mint)
            WHERE t.offset_s <= {t_max} GROUP BY 1, 2
            UNION ALL SELECT creator, mint, 0 FROM tk
        ), y AS (SELECT wallet, mint, min(off) AS off FROM x GROUP BY 1, 2)
        SELECT dense_rank() OVER (ORDER BY y.wallet)::INT - 1 AS w, tk.m, tk.created_ts, y.off::INT AS off
        FROM y JOIN tk USING (mint)
    """).df()
    mints = con.execute("SELECT mint FROM tk ORDER BY m").df().mint.to_numpy()
    return mints, e


def build(e: pd.DataFrame, t: int) -> pd.DataFrame:
    d = e[e.off <= t].sort_values(["w", "m"], kind="stable").reset_index(drop=True)
    prior = d.groupby("w").cumcount().to_numpy()
    w, m, ts = d.w.to_numpy(), d.m.to_numpy(), d.created_ts.to_numpy()
    out = []
    for lag in range(1, M_PREV + 1):
        ok = np.zeros(len(d), dtype=bool)
        ok[lag:] = (w[lag:] == w[:-lag]) & (ts[lag:] - ts[:-lag] <= WINDOW_S) & (prior[lag:] <= HUB_MAX)
        idx = np.where(ok)[0]
        out.append(pd.DataFrame({"src": m[idx - lag], "dst": m[idx]}))
    g = pd.concat(out, ignore_index=True)
    g = g[g.src != g.dst]
    return g.groupby(["src", "dst"], as_index=False).size().rename(columns={"size": "w"})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", type=int, nargs="+", default=CHECKPOINTS)
    a = ap.parse_args()
    t0 = time.time()
    mints, e = load_edges(max(a.checkpoints))
    print(f"đã nạp {len(mints):,} token, {len(e):,} cạnh ví–token ({time.time() - t0:.0f}s)", flush=True)
    for t in a.checkpoints:
        g = build(e, t)
        out = PROC / f"token_graph_{t}s.npz"
        np.savez_compressed(out, mint=mints, src=g.src.to_numpy(np.int32), dst=g.dst.to_numpy(np.int32),
                            w=g.w.to_numpy(np.float32))
        indeg = np.bincount(g.dst.to_numpy(), minlength=len(mints))
        print(f"-> {out.name}: {len(g):,} cạnh, {np.mean(indeg > 0):.1%} token có láng giềng ({time.time() - t0:.0f}s)",
              flush=True)


if __name__ == "__main__":
    main()
