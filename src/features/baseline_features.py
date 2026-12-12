"""Đặc trưng baseline (không dùng đồ thị) tại từng mốc chấm -> data/processed/features_<t>s.parquet.

Chỉ dùng thông tin có trước thời điểm created_ts + t:
- Người tạo: số token đã tạo (5 ngày, 24h, 1h), khoảng cách tới token trước,
  số token đã lên sàn / bị rút cạn / sống sót trong 5 ngày trước lúc tạo token này.
  Cửa sổ cố định 5 ngày (LOOKBACK_S) để train đầu kỳ và test có cùng định nghĩa.
- Nội dung: số token cùng tên / cùng ký hiệu trong 24h trước, lịch sử rút cạn của cùng tên,
  độ dài tên, uri trên IPFS, mayhem mode, giờ trong ngày.
- Hành vi đến mốc t: số lệnh, số ví, SOL mua/bán, ví tạo đã bán chưa, quỹ hiện tại...
  Ở mốc 0 chỉ có lệnh mua đầu tiên của chính ví tạo (dev buy) trong giây tạo token.

is_new_creator = ví tạo không tạo token nào trong 5 ngày trước đó (nhóm cold-start).

Ví dụ:
    python -m src.features.baseline_features --checkpoints 0 30 60 300
"""
import argparse

import duckdb

from src.config import duck, trades_src, CHECKPOINTS, DRAIN_SOL, LOOKBACK_S, PROC

ID_COLS = ["mint", "creator", "created_ts", "label", "exclude", "is_new_creator", "outcome_ts"]


def _history_tables(con) -> None:
    creates = (PROC / "creates.parquet").as_posix()
    tokens = (PROC / "tokens.parquet").as_posix()
    con.execute(f"CREATE TEMP TABLE tok AS SELECT * FROM '{tokens}'")

    # Lịch sử tạo token của ví tạo: dùng toàn bộ creates (có cả ngày trước khoảng gán nhãn)
    con.execute(f"""
        CREATE TEMP TABLE cr AS
        SELECT mint,
               count(*) OVER (PARTITION BY creator ORDER BY created_ts
                              RANGE BETWEEN {LOOKBACK_S} PRECEDING AND CURRENT ROW) - 1 AS cr_prev_5d,
               count(*) OVER (PARTITION BY creator ORDER BY created_ts
                              RANGE BETWEEN 86400 PRECEDING AND CURRENT ROW) - 1 AS cr_prev_24h,
               count(*) OVER (PARTITION BY creator ORDER BY created_ts
                              RANGE BETWEEN 3600 PRECEDING AND CURRENT ROW) - 1 AS cr_prev_1h,
               CASE WHEN created_ts - lag(created_ts) OVER w <= {LOOKBACK_S}
                    THEN created_ts - lag(created_ts) OVER w END AS cr_gap_s,
               count(*) OVER (PARTITION BY lower(trim(token_name)) ORDER BY created_ts
                              RANGE BETWEEN 86400 PRECEDING AND CURRENT ROW) - 1 AS name_dup_24h,
               count(*) OVER (PARTITION BY lower(trim(symbol)) ORDER BY created_ts
                              RANGE BETWEEN 86400 PRECEDING AND CURRENT ROW) - 1 AS sym_dup_24h
        FROM '{creates}'
        WINDOW w AS (PARTITION BY creator ORDER BY created_ts, slot, tx_index)
    """)

    # Kết cục của các token khác, chỉ đếm sự kiện xảy ra trong 5 ngày TRƯỚC lúc tạo token đang xét.
    # Khóa sắp xếp ts*2+ord: dòng truy vấn (ord=0) đứng trước sự kiện cùng giây (ord=1),
    # nên sự kiện cùng giây không được đếm; cửa sổ RANGE 2*LOOKBACK_S trên khóa này = 5 ngày.
    for key, alias in [("creator", "cr"), ("lower(trim(token_name))", "nm")]:
        con.execute(f"""
            CREATE TEMP TABLE ev_{alias} AS
            SELECT {key} AS k, created_ts AS ts, 0 AS ord, mint, 0 AS g, 0 AS d, 0 AS s FROM tok
            UNION ALL SELECT {key}, graduated_ts, 1, NULL, 1, 0, 0 FROM tok
                      WHERE graduated_ts IS NOT NULL AND NOT grad_5s
            UNION ALL SELECT {key}, rug_ts, 1, NULL, 0, 1, 0 FROM tok WHERE rug_ts IS NOT NULL
            UNION ALL SELECT {key}, outcome_ts, 1, NULL, 0, 0, 1 FROM tok WHERE label = 1 AND NOT exclude
        """)
        con.execute(f"""
            CREATE TEMP TABLE h_{alias} AS
            SELECT mint,
                   sum(g) OVER w AS {alias}_prev_grad,
                   sum(d) OVER w AS {alias}_prev_drain,
                   sum(s) OVER w AS {alias}_prev_surv
            FROM ev_{alias}
            WINDOW w AS (PARTITION BY k ORDER BY ts * 2 + ord
                         RANGE BETWEEN {2 * LOOKBACK_S} PRECEDING AND CURRENT ROW)
            QUALIFY mint IS NOT NULL
        """)


def build_features(checkpoints: list[int], t0: str = "creator", bundle: bool = False) -> None:
    """t0: 'creator' (pilot_v2: mốc 0 chỉ có lệnh của ví tạo) hoặc 'second' (pilot_v3: mọi lệnh trong giây tạo,
    giống đồ thị token–token của baseline SOTA). bundle: thêm đặc trưng ví khác ví tạo mua trong slot tạo (A4)."""
    con = duck(duckdb.connect())
    _history_tables(con)
    con.execute(f"CREATE TEMP TABLE tr AS SELECT t.* FROM {trades_src()} t "
                f"SEMI JOIN tok USING (mint) WHERE t.offset_s <= {max(checkpoints)}")

    for t in checkpoints:
        only_creator = "AND t.wallet = k.creator" if t == 0 and t0 == "creator" else ""
        bun_sel = ("""count(DISTINCT t.wallet) FILTER (WHERE t.is_buy AND t.wallet <> k.creator AND t.slot = k.slot) AS n_slot_other,
                   coalesce(sum(t.sol) FILTER (WHERE t.is_buy AND t.wallet <> k.creator AND t.slot = k.slot), 0) AS slot_other_sol,
                   (count(*) FILTER (WHERE t.is_buy AND t.wallet = k.creator AND t.slot = k.slot) > 0)::INT AS dev_buy_slot,
                   """ if bundle else "")
        bun_out = (", coalesce(b.n_slot_other, 0) AS n_slot_other, coalesce(b.slot_other_sol, 0) AS slot_other_sol, "
                   "coalesce(b.dev_buy_slot, 0) AS dev_buy_slot" if bundle else "")
        con.execute("DROP TABLE IF EXISTS beh")
        con.execute(f"""
            CREATE TEMP TABLE beh AS
            SELECT t.mint,
                   count(*) AS n_trades,
                   count(*) FILTER (WHERE t.is_buy) AS n_buys,
                   count(*) FILTER (WHERE NOT t.is_buy) AS n_sells,
                   count(DISTINCT t.wallet) AS n_wallets,
                   count(DISTINCT t.wallet) FILTER (WHERE t.wallet <> k.creator) AS n_wallets_other,
                   coalesce(sum(t.sol) FILTER (WHERE t.is_buy), 0) AS buy_sol,
                   coalesce(sum(t.sol) FILTER (WHERE NOT t.is_buy), 0) AS sell_sol,
                   coalesce(sum(t.sol) FILTER (WHERE t.is_buy AND t.wallet = k.creator), 0) AS cr_buy_sol,
                   coalesce(sum(t.sol) FILTER (WHERE NOT t.is_buy AND t.wallet = k.creator), 0) AS cr_sell_sol,
                   (count(*) FILTER (WHERE NOT t.is_buy AND t.wallet = k.creator) > 0)::INT AS cr_sold,
                   arg_max(t.real_sol, t.slot * 100000 + t.tx_index) AS real_sol_now,
                   max(t.real_sol) AS real_sol_max,
                   (count(*) FILTER (WHERE NOT t.is_buy AND t.real_sol < {DRAIN_SOL}) > 0)::INT AS drained_now,
                   min(t.offset_s) FILTER (WHERE t.wallet <> k.creator) AS first_other_offset,
                   {bun_sel}max(t.sol) FILTER (WHERE t.is_buy) AS max_buy_sol
            FROM tr t JOIN tok k USING (mint)
            WHERE t.offset_s <= {t} {only_creator}
            GROUP BY t.mint
        """)
        out = PROC / f"features_{t}s.parquet"
        con.execute(f"""
            COPY (
            SELECT k.mint, k.creator, k.created_ts, k.label, k.exclude, k.outcome_ts,
                   (cr.cr_prev_5d = 0)::INT AS is_new_creator,
                   cr.cr_prev_5d, cr.cr_prev_24h, cr.cr_prev_1h, cr.cr_gap_s,
                   hc.cr_prev_grad, hc.cr_prev_drain, hc.cr_prev_surv,
                   hc.cr_prev_drain / nullif(cr.cr_prev_5d, 0) AS cr_prev_drain_rate,
                   cr.name_dup_24h, cr.sym_dup_24h,
                   hn.nm_prev_grad, hn.nm_prev_drain, hn.nm_prev_surv,
                   length(k.token_name) AS name_len, length(k.symbol) AS sym_len,
                   (k.uri ILIKE '%ipfs%')::INT AS uri_ipfs,
                   coalesce(k.is_mayhem_mode, false)::INT AS mayhem,
                   (k.creator <> k.tx_signer)::INT AS creator_ne_signer,
                   hour(to_timestamp(k.created_ts)) AS hour_utc,
                   coalesce(b.n_trades, 0) AS n_trades, coalesce(b.n_buys, 0) AS n_buys,
                   coalesce(b.n_sells, 0) AS n_sells, coalesce(b.n_wallets, 0) AS n_wallets,
                   coalesce(b.n_wallets_other, 0) AS n_wallets_other,
                   coalesce(b.buy_sol, 0) AS buy_sol, coalesce(b.sell_sol, 0) AS sell_sol,
                   coalesce(b.cr_buy_sol, 0) AS cr_buy_sol, coalesce(b.cr_sell_sol, 0) AS cr_sell_sol,
                   coalesce(b.cr_sold, 0) AS cr_sold,
                   coalesce(b.real_sol_now, 0) AS real_sol_now, coalesce(b.real_sol_max, 0) AS real_sol_max,
                   coalesce(b.drained_now, 0) AS drained_now,
                   b.first_other_offset, b.max_buy_sol{bun_out}
            FROM tok k
            JOIN cr USING (mint)
            LEFT JOIN h_cr hc USING (mint)
            LEFT JOIN h_nm hn USING (mint)
            LEFT JOIN beh b USING (mint)
            ) TO '{out.as_posix()}' (FORMAT parquet)
        """)
        n = con.execute(f"SELECT count(*) FROM '{out.as_posix()}'").fetchone()[0]
        print(f"features t={t}s: {n:,} dòng -> {out.name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", type=int, nargs="+", default=CHECKPOINTS)
    ap.add_argument("--t0", choices=["creator", "second"], default="creator",
                    help="mốc 0: chỉ lệnh ví tạo (pilot_v2) hay mọi lệnh trong giây tạo (pilot_v3)")
    ap.add_argument("--bundle", action="store_true", help="thêm đặc trưng bundle trong slot tạo (A4)")
    a = ap.parse_args()
    build_features(a.checkpoints, a.t0, a.bundle)


if __name__ == "__main__":
    main()
