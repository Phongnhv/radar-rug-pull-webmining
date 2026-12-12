"""A5: đặc trưng nhóm người mua sớm lặp lại giữa các token (theo E4 trong experiments/explore_pilot_v2.md).

Với token i ở mốc t: lấy tối đa 5 người mua đầu tiên khác ví tạo đã giao dịch đến giây t. So với các token j
tạo trong 24 giờ trước đó, chỉ tính người mua của j đã giao dịch trước thời điểm chấm (c_i + t):
  grp_max_shared  số ví chung lớn nhất với một token trước
  grp_n2          số token trước có ≥ 2 ví chung
  grp_good2/bad2  trong số đó, số token đã sống sót / đã bị rút cạn trước đầu giờ tạo của i (cùng quy ước
                  hạt giống với lan điểm), và tỉ lệ tốt grp_good_rate2
Bỏ ví đã xuất hiện ở hơn HUB_24H token trong 24 giờ trước (đếm nhân quả), tránh ví bot nối mọi token.

Ví dụ:
    python -m src.features.group_feats --start 2026-08-15 --end 2026-08-28
"""
import argparse
import time

import duckdb

from src.config import CHECKPOINTS, PROC, TRADES_DIR, duck
from src.data.hf_files import parse_day

TOP_K, MAX_OFF, WINDOW_S, HUB_24H = 5, 300, 86_400, 100


def build(start: str, end: str, checkpoints: list[int]) -> None:
    lo, hi = int(parse_day(start).timestamp()), int(parse_day(end).timestamp())
    db = PROC.parent / "group_work.duckdb"
    db.unlink(missing_ok=True)
    con = duck(duckdb.connect(str(db)))
    t0 = time.time()
    con.execute(f"""CREATE TABLE tk AS
        SELECT mint, creator, created_ts AS c, created_ts - created_ts % 3600 AS h,
               rug_ts, nullif(least(coalesce(CASE WHEN grad_5s THEN NULL ELSE graduated_ts END, 9e18::BIGINT),
                                    coalesce(CASE WHEN label = 1 AND NOT exclude THEN outcome_ts END, 9e18::BIGINT)),
                              9e18::BIGINT) AS good_ts
        FROM '{(PROC / "tokens.parquet").as_posix()}'
        WHERE created_ts >= {lo - WINDOW_S} AND created_ts < {hi}""")
    # Đọc thẳng file: DISTINCT theo (ví, token) bên dưới loại lệnh trùng
    con.execute(f"""CREATE TABLE b AS
        WITH x AS (SELECT t.wallet, tk.mint, tk.c, min(t.ts) AS ts, min(t.offset_s) AS off,
                          min(t.slot * 100000 + t.tx_index) AS ord
                   FROM read_parquet('{(TRADES_DIR / "*.parquet").as_posix()}') t JOIN tk USING (mint)
                   WHERE t.is_buy AND t.wallet <> tk.creator AND t.offset_s <= {MAX_OFF}
                   GROUP BY 1, 2, 3),
        r AS (SELECT *, row_number() OVER (PARTITION BY mint ORDER BY ord) AS rk FROM x)
        SELECT wallet, mint, c, ts, off,
               count(*) OVER (PARTITION BY wallet ORDER BY c RANGE BETWEEN {WINDOW_S} PRECEDING AND CURRENT ROW) AS n24
        FROM r WHERE rk <= {TOP_K}""")
    print(f"{con.execute('SELECT count(*) FROM b').fetchone()[0]:,} cạnh người mua đầu ({time.time() - t0:.0f}s)",
          flush=True)
    for t in checkpoints:
        out = PROC / f"group_feats_{t}s.parquet"
        con.execute(f"""COPY (
            WITH pr AS (
                SELECT i.mint AS mi, j.mint AS mj, count(*) AS shared
                FROM b i JOIN b j ON i.wallet = j.wallet AND j.c < i.c AND i.c - j.c <= {WINDOW_S}
                                 AND j.ts <= i.c + {t}
                WHERE i.off <= {t} AND i.c >= {lo} AND i.n24 <= {HUB_24H}
                GROUP BY 1, 2)
            SELECT pr.mi AS mint, max(shared) AS grp_max_shared,
                   count(*) FILTER (WHERE shared >= 2) AS grp_n2,
                   count(*) FILTER (WHERE shared >= 2 AND tj.good_ts < ti.h AND NOT coalesce(tj.rug_ts < ti.h, false)) AS grp_good2,
                   count(*) FILTER (WHERE shared >= 2 AND tj.rug_ts < ti.h) AS grp_bad2,
                   grp_good2 / nullif(grp_good2 + grp_bad2, 0) AS grp_good_rate2
            FROM pr JOIN tk ti ON ti.mint = pr.mi JOIN tk tj ON tj.mint = pr.mj
            GROUP BY 1
        ) TO '{out.as_posix()}' (FORMAT parquet)""")
        n = con.execute(f"SELECT count(*), avg(grp_max_shared) FROM '{out.as_posix()}'").fetchone()
        print(f"[{t}s] {n[0]:,} token có ≥1 ví chung, tb max chung {n[1]:.2f} -> {out.name} "
              f"({time.time() - t0:.0f}s)", flush=True)
    con.close()
    db.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--checkpoints", type=int, nargs="+", default=CHECKPOINTS)
    a = ap.parse_args()
    build(a.start, a.end, a.checkpoints)


if __name__ == "__main__":
    main()
