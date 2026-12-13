"""B1: bảng chuyển (other/transfer_*.parquet trên HF) cho cạnh dòng tiền.

build:   tải các file transfer phủ [start, end) về data/processed/transfers/ (mỗi file một parquet, chạy lại thì
         bỏ qua file đã có), chỉ giữ cột cần: ts, from_w, to_w, amount, token_address, is_pump.
profile: experiments/b1_profile_{tag}.md: loại tài sản (token_address), độ phủ liên kết chuyển của ví tạo
         trước lúc tạo token, số liên kết mỗi token, tỉ lệ sống sót theo có/không liên kết,
         và ví mua sớm có chuyển trực tiếp với ví tạo hay không.
Bảng transfer chỉ có từ 15/8: token tạo trước 15/8 + lookback không có lịch sử chuyển đầy đủ.

    python -m src.data.transfers --start 2026-08-15 --end 2026-08-28 --tag pilot_v3
"""
import argparse
import time
from datetime import timedelta
from pathlib import Path

import pandas as pd

from src.config import EXPERIMENTS, HF_BASE, PROC, TRADES_DIR
from src.data.build_tables import PAUSE_S, connect, with_retry
from src.data.hf_files import files_covering, parse_day

XF_DIR = PROC / "transfers"
XF_GLOB = (XF_DIR / "*.parquet").as_posix()


def build(con, start: str, end: str) -> None:
    XF_DIR.mkdir(parents=True, exist_ok=True)
    paths = [p for p in files_covering("other", parse_day(start), parse_day(end) + timedelta(days=1))
             if Path(p).name.startswith("transfer_")]
    print(f"transfer: {len(paths)} file cho {start} -> {end}", flush=True)
    for i, p in enumerate(paths, 1):
        out = XF_DIR / Path(p).name
        if out.exists():
            continue
        tmp = out.with_suffix(".tmp")
        t0 = time.time()
        with_retry(lambda: con.execute(f"""
            COPY (
                SELECT epoch(block_time)::BIGINT AS ts, from_wallet AS from_w, to_wallet AS to_w, amount,
                       token_address, is_pump_style_mint AS is_pump
                FROM read_parquet('{HF_BASE}{p}')
                WHERE from_wallet IS NOT NULL AND to_wallet IS NOT NULL AND from_wallet <> to_wallet
            ) TO '{tmp.as_posix()}' (FORMAT parquet)
        """), out.name)
        tmp.replace(out)
        n = con.execute(f"SELECT count(*) FROM '{out.as_posix()}'").fetchone()[0]
        print(f"  [{i}/{len(paths)}] {out.name}: {n:,} dòng, {time.time() - t0:.0f}s", flush=True)
        time.sleep(PAUSE_S)


def _md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    fmt = lambda v: f"{v:,.4f}" if isinstance(v, float) else (f"{v:,}" if isinstance(v, int) else str(v))
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] +
                     ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)])


def profile(con, start: str, end: str, tag: str) -> None:
    tokens = (PROC / "tokens.parquet").as_posix()
    feats = PROC / "features_0s.parquet"
    lines = [f"# B1: hồ sơ bảng chuyển ({tag})", ""]
    con.execute(f"CREATE TEMP VIEW xf AS SELECT * FROM read_parquet('{XF_GLOB}')")
    g = con.execute("""SELECT count(*) n, min(ts) lo, max(ts) hi, avg((token_address IS NULL)::INT) null_asset,
                              avg(is_pump::INT) pump, count(DISTINCT from_w) n_from, count(DISTINCT to_w) n_to FROM xf""").df()
    lines += [f"Tổng {int(g.n[0]):,} dòng, {pd.to_datetime(g.lo[0], unit='s')} → {pd.to_datetime(g.hi[0], unit='s')}; "
              f"token_address rỗng {g.null_asset[0]:.1%}; is_pump {g.pump[0]:.1%}; "
              f"{int(g.n_from[0]):,} ví gửi, {int(g.n_to[0]):,} ví nhận.", "",
              "Tài sản chuyển nhiều nhất:", "",
              _md(con.execute("""SELECT coalesce(token_address, '(rỗng)') AS token_address, count(*) AS n,
                                        round(count(*) / sum(count(*)) OVER (), 4) AS share,
                                        avg(is_pump::INT) AS is_pump, median(amount) AS median_amount
                                 FROM xf GROUP BY 1 ORDER BY n DESC LIMIT 10""").df()), ""]

    s, e = int(parse_day(start).timestamp()), int(parse_day(end).timestamp())
    lo = int(con.execute("SELECT min(ts) FROM xf").fetchone()[0])
    s3 = max(s, lo + 3 * 86400)  # token có đủ 3 ngày lịch sử chuyển
    has_new = feats.exists()
    con.execute(f"""CREATE TEMP TABLE tk AS SELECT t.mint, t.creator, t.created_ts, t.label
                    {', f.is_new_creator' if has_new else ', NULL AS is_new_creator'}
                    FROM '{tokens}' t {f"LEFT JOIN '{feats.as_posix()}' f USING (mint)" if has_new else ''}
                    WHERE t.created_ts >= {s3} AND t.created_ts < {e} AND NOT t.exclude""")
    # Liên kết chuyển của ví tạo (hai chiều) quanh lúc tạo token
    con.execute(f"""CREATE TEMP TABLE lk AS
        SELECT tk.mint, x.other, x.ts - tk.created_ts AS dt, x.sol
        FROM tk JOIN (SELECT to_w AS cr, from_w AS other, ts, token_address IS NULL AS sol FROM xf
                      UNION ALL SELECT from_w, to_w, ts, token_address IS NULL FROM xf) x ON x.cr = tk.creator
        WHERE x.ts >= tk.created_ts - 3 * 86400 AND x.ts <= tk.created_ts + 300""")
    cov = con.execute("""
        WITH per AS (
            SELECT tk.mint, any_value(tk.label) label, any_value(tk.is_new_creator) is_new,
                   count(DISTINCT lk.other) FILTER (WHERE lk.dt < 0 AND lk.dt >= -86400) n1d,
                   count(DISTINCT lk.other) FILTER (WHERE lk.dt < 0) n3d,
                   count(DISTINCT lk.other) FILTER (WHERE lk.dt < 0 AND lk.sol) n3d_sol,
                   count(DISTINCT lk.other) n300
            FROM tk LEFT JOIN lk USING (mint) GROUP BY tk.mint)
        SELECT count(*) n_token,
               avg((n1d > 0)::INT) co_lk_1d_truoc, avg((n3d > 0)::INT) co_lk_3d_truoc,
               avg((n3d_sol > 0)::INT) co_lk_3d_truoc_asset_rong, avg((n300 > 0)::INT) co_lk_den_300s,
               avg((n3d > 0)::INT) FILTER (WHERE is_new = 1) co_lk_3d_vi_moi,
               quantile_cont(n3d, [0.5, 0.9, 0.99]) FILTER (WHERE n3d > 0) so_lk_p50_p90_p99,
               avg(label) FILTER (WHERE n3d > 0) song_co_lk, avg(label) FILTER (WHERE n3d = 0) song_khong_lk
        FROM per""").df()
    lines += [f"## Độ phủ (token tạo từ {pd.to_datetime(s3, unit='s'):%d/%m} đến hết {end}, đủ 3 ngày lịch sử)", "",
              "lk = ví tạo có nhận hoặc gửi ít nhất một lệnh chuyển với ví khác trong khoảng đó.", "",
              _md(cov.astype({c: str for c in ["so_lk_p50_p90_p99"]})), ""]
    trades = (TRADES_DIR / "*.parquet").as_posix()
    buy = con.execute(f"""
        WITH b AS (SELECT DISTINCT t.mint, t.wallet FROM read_parquet('{trades}') t
                   JOIN tk USING (mint) WHERE t.offset_s <= 60 AND t.wallet <> tk.creator),
        per AS (SELECT tk.mint, any_value(tk.label) label,
                       count(DISTINCT b.wallet) FILTER (WHERE lk.other IS NOT NULL) n_buy_lk
                FROM tk LEFT JOIN b USING (mint)
                LEFT JOIN (SELECT DISTINCT mint, other FROM lk WHERE dt <= 60) lk
                  ON lk.mint = b.mint AND lk.other = b.wallet
                GROUP BY tk.mint)
        SELECT avg((n_buy_lk > 0)::INT) co_nguoi_mua_60s_chuyen_voi_vi_tao,
               avg(label) FILTER (WHERE n_buy_lk > 0) song_co, avg(label) FILTER (WHERE n_buy_lk = 0) song_khong
        FROM per""").df()
    lines += ["## Ví mua trong 60 giây đầu có chuyển trực tiếp với ví tạo (3 ngày trước đến +60 s)", "", _md(buy), ""]
    out = EXPERIMENTS / f"b1_profile_{tag}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--skip-build", action="store_true")
    a = ap.parse_args()
    con = connect()
    if not a.skip_build:
        build(con, a.start, a.end)
    profile(con, a.start, a.end, a.tag)


if __name__ == "__main__":
    main()
