"""Gán nhãn và thời điểm kết cục cho mỗi token -> data/processed/tokens.parquet.

Nhãn (đề xuất, mục 5), xét trong 24h sau khi tạo:
  sống sót (label=1) = lên sàn trong 24h, HOẶC
                       (không bị rút cạn trong giờ đầu VÀ từ giờ 1 đến giờ 24 có
                        >= 5 lệnh từ >= 3 ví khác ví tạo)
  còn lại           -> rug (label=0)
  bỏ ra (exclude)   = lên sàn trong 5 giây đầu (ví tạo tự mua hết quỹ)

Các cột thời điểm dùng cho lan điểm, tránh dùng thông tin tương lai:
  rug_ts          : lệnh bán đầu tiên làm quỹ còn < DRAIN_SOL (sự kiện quan sát được)
  graduated_ts    : lúc lên sàn
  outcome_ts      : lúc nhãn đã chắc chắn (lên sàn -> graduated_ts; rút cạn giờ đầu -> rug_ts;
                    còn lại -> created_ts + 24h)

Ví dụ:
    python -m src.data.labels --start 2026-08-10 --end 2026-08-19
"""
import argparse

import duckdb

from src.config import (duck, DRAIN_SOL, DRAIN_WINDOW_S, LABEL_HORIZON_S, LATE_MIN_TRADES,
                        LATE_MIN_WALLETS, PROC, SELF_GRAD_S, TRADES_DIR)
from src.data.hf_files import parse_day


def build_tokens(start: str, end: str) -> None:
    s, e = int(parse_day(start).timestamp()), int(parse_day(end).timestamp())
    con = duck(duckdb.connect())
    creates = (PROC / "creates.parquet").as_posix()
    grads = (PROC / "graduates.parquet").as_posix()
    trades = (TRADES_DIR / "*.parquet").as_posix()

    con.execute(f"CREATE TEMP TABLE tok AS SELECT * FROM '{creates}' "
                f"WHERE created_ts >= {s} AND created_ts < {e}")
    con.execute(f"CREATE TEMP TABLE tr AS SELECT t.* FROM read_parquet('{trades}') t "
                f"SEMI JOIN tok USING (mint)")
    cover_end = con.execute("SELECT max(ts) FROM tr").fetchone()[0]

    con.execute(f"""
        CREATE TEMP TABLE agg AS
        SELECT t.mint,
               count(*) AS n_trades_24h,
               count(DISTINCT t.wallet) AS n_wallets_24h,
               min(t.ts) FILTER (WHERE NOT t.is_buy AND t.real_sol < {DRAIN_SOL}) AS rug_ts,
               count(*) FILTER (WHERE t.offset_s > {DRAIN_WINDOW_S} AND t.wallet <> k.creator) AS n_late_trades,
               count(DISTINCT t.wallet) FILTER (WHERE t.offset_s > {DRAIN_WINDOW_S} AND t.wallet <> k.creator) AS n_late_wallets,
               max(t.real_sol) AS max_real_sol_24h
        FROM tr t JOIN tok k USING (mint)
        GROUP BY t.mint
    """)
    # Tỉ lệ SOL mua do chính ví tạo bỏ vào trước lúc lên sàn: dùng để soi nhiễu nhãn (bot tự đẩy lên sàn)
    con.execute(f"""
        CREATE TEMP TABLE selfbuy AS
        SELECT t.mint,
               sum(t.sol) FILTER (WHERE t.wallet = k.creator) / nullif(sum(t.sol), 0) AS creator_buy_share_pre_grad
        FROM tr t JOIN tok k USING (mint) JOIN '{grads}' g USING (mint)
        WHERE t.is_buy AND t.ts <= g.graduated_ts
        GROUP BY t.mint
    """)

    out = PROC / "tokens.parquet"
    con.execute(f"""
        COPY (
        WITH b AS (
            SELECT k.mint, k.creator, k.tx_signer, k.token_name, k.symbol, k.uri, k.is_mayhem_mode,
                   k.created_ts, k.slot, k.tx_index,
                   g.graduated_ts, a.rug_ts,
                   coalesce(a.n_trades_24h, 0) AS n_trades_24h,
                   coalesce(a.n_wallets_24h, 0) AS n_wallets_24h,
                   coalesce(a.n_late_trades, 0) AS n_late_trades,
                   coalesce(a.n_late_wallets, 0) AS n_late_wallets,
                   coalesce(a.max_real_sol_24h, 0) AS max_real_sol_24h,
                   sb.creator_buy_share_pre_grad,
                   coalesce(g.graduated_ts - k.created_ts <= {LABEL_HORIZON_S}, false) AS grad_24h,
                   coalesce(g.graduated_ts - k.created_ts <= {SELF_GRAD_S}, false) AS grad_5s,
                   coalesce(a.rug_ts - k.created_ts <= {DRAIN_WINDOW_S}, false) AS drained_1h
            FROM tok k
            LEFT JOIN '{grads}' g USING (mint)
            LEFT JOIN agg a USING (mint)
            LEFT JOIN selfbuy sb USING (mint)
        )
        SELECT *,
               (grad_24h OR (NOT drained_1h AND n_late_trades >= {LATE_MIN_TRADES}
                             AND n_late_wallets >= {LATE_MIN_WALLETS}))::INT AS label,
               grad_5s OR created_ts + {LABEL_HORIZON_S} > {cover_end} AS exclude,
               CASE WHEN grad_24h THEN graduated_ts
                    WHEN drained_1h AND NOT grad_24h THEN rug_ts
                    ELSE created_ts + {LABEL_HORIZON_S} END AS outcome_ts
        FROM b
        ) TO '{out.as_posix()}' (FORMAT parquet)
    """)
    r = con.execute(f"""
        SELECT count(*), sum(exclude::INT), avg(label) FILTER (WHERE NOT exclude),
               avg(grad_24h::INT) FILTER (WHERE NOT exclude), avg(drained_1h::INT) FILTER (WHERE NOT exclude),
               avg((n_trades_24h = 0)::INT) FILTER (WHERE NOT exclude)
        FROM '{out.as_posix()}'
    """).fetchone()
    print(f"tokens: {r[0]:,} | bỏ ra: {r[1]:,} | sống sót: {r[2]:.2%} | lên sàn 24h: {r[3]:.2%} "
          f"| rút cạn giờ đầu: {r[4]:.2%} | không có lệnh nào: {r[5]:.2%}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    a = ap.parse_args()
    build_tokens(a.start, a.end)


if __name__ == "__main__":
    main()
