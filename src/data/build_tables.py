"""Đọc dữ liệu thô từ Hugging Face, lọc, và lưu bảng nhỏ vào data/processed/.

- creates.parquet   : toàn bộ token được tạo (cả 60 ngày, ~1-2 triệu dòng, nhỏ)
- graduates.parquet : toàn bộ sự kiện lên sàn
- trades/<file>.parquet : lệnh mua bán trong 24h đầu của mỗi token, chỉ các cột cần

Không tải cả bảng trade (36 GB): DuckDB đọc thẳng từ HF và chỉ kéo các cột cần.
Chạy lại an toàn: file trades nào đã xử lý thì bỏ qua.

Ví dụ:
    python -m src.data.build_tables --start 2026-08-10 --end 2026-08-19
(--start/--end là khoảng ngày TẠO token; trade được lấy đến end + 24h.)
"""
import argparse
import os
import time
from datetime import timedelta
from pathlib import Path

import duckdb

from src.config import duck, HF_BASE, LABEL_HORIZON_S, PROC, TRADES_DIR
from src.data.hf_files import files_covering, list_files, parse_day


PAUSE_S = float(os.environ.get("HF_PAUSE_S", "2"))   # nghỉ giữa các file để tránh bị HF giới hạn
MAX_TRIES = 8


def _hf_token() -> str | None:
    """Token HF nếu máy đã đăng nhập (hf auth login) hoặc có biến HF_TOKEN; không bắt buộc."""
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        try:
            from huggingface_hub import get_token
            tok = get_token()
        except Exception:
            tok = None
    return tok


def connect() -> duckdb.DuckDBPyConnection:
    con = duck(duckdb.connect())
    con.execute("INSTALL httpfs; LOAD httpfs;")
    con.execute("SET http_retries=8; SET http_timeout=120000;")
    if tok := _hf_token():
        # Có token thì HF cho hạn mức cao hơn; chỉ gửi kèm khi gọi huggingface.co
        con.execute(f"""CREATE SECRET hf_auth (TYPE http, SCOPE 'https://huggingface.co',
                        EXTRA_HTTP_HEADERS MAP {{'Authorization': 'Bearer {tok}'}})""")
        print("dùng token Hugging Face")
    return con


def _is_rate_limit(err: Exception) -> bool:
    m = str(err).lower()
    return "429" in m or "rate limit" in m or "too many requests" in m


def _is_transient(err: Exception) -> bool:
    """Lỗi mạng/HTTP tạm thời. Tùy phiên bản DuckDB, lỗi 429 có thể là HTTPException, IOException,
    hoặc SerializationException bọc JSON {"exception_type":"HTTP",...}, nên xét theo nội dung."""
    if isinstance(err, (duckdb.HTTPException, duckdb.IOException)):
        return True
    m = str(err).lower()
    return _is_rate_limit(err) or "http" in m or "timeout" in m or "connection" in m


def with_retry(fn, what: str):
    """Chạy fn; nếu HF giới hạn tốc độ (429) hoặc lỗi mạng tạm thời thì nghỉ rồi thử lại."""
    for attempt in range(1, MAX_TRIES + 1):
        try:
            return fn()
        except duckdb.Error as err:
            if attempt == MAX_TRIES or not _is_transient(err):
                raise
            wait = min(60 * 2 ** (attempt - 1), 900) if _is_rate_limit(err) else 15 * attempt
            kind = "HF giới hạn tốc độ" if _is_rate_limit(err) else "lỗi mạng"
            print(f"  {what}: {kind} (lần {attempt}/{MAX_TRIES}), nghỉ {wait}s rồi thử lại", flush=True)
            time.sleep(wait)


def _url_list(paths: list[str]) -> str:
    return "[" + ",".join(f"'{HF_BASE}{p}'" for p in paths) + "]"


def build_creates(con, refresh: bool = False) -> Path:
    out = PROC / "creates.parquet"
    if out.exists() and not refresh:
        return out
    urls = _url_list([p for _, p in list_files("create")])
    t0 = time.time()
    with_retry(lambda: con.execute(f"""
        COPY (
            SELECT mint, creator, tx_signer, token_name, symbol, uri, is_mayhem_mode,
                   epoch(block_time)::BIGINT AS created_ts, slot, tx_index
            FROM read_parquet({urls})
            QUALIFY row_number() OVER (PARTITION BY mint ORDER BY slot, tx_index) = 1
        ) TO '{out.as_posix()}' (FORMAT parquet)
    """), "creates")
    n = con.execute(f"SELECT count(*) FROM '{out.as_posix()}'").fetchone()[0]
    print(f"creates: {n:,} token, {time.time() - t0:.0f}s")
    return out


def build_graduates(con, refresh: bool = False) -> Path:
    out = PROC / "graduates.parquet"
    if out.exists() and not refresh:
        return out
    urls = _url_list([p for _, p in list_files("graduate")])
    with_retry(lambda: con.execute(f"""
        COPY (
            SELECT mint, epoch(block_time)::BIGINT AS graduated_ts, triggered_by
            FROM read_parquet({urls})
            QUALIFY row_number() OVER (PARTITION BY mint ORDER BY slot, tx_index) = 1
        ) TO '{out.as_posix()}' (FORMAT parquet)
    """), "graduates")
    n = con.execute(f"SELECT count(*) FROM '{out.as_posix()}'").fetchone()[0]
    print(f"graduates: {n:,}")
    return out


def build_trades(con, start: str, end: str) -> None:
    TRADES_DIR.mkdir(parents=True, exist_ok=True)
    creates = (PROC / "creates.parquet").as_posix()
    s = parse_day(start)
    e = parse_day(end) + timedelta(seconds=LABEL_HORIZON_S)
    paths = files_covering("trade", s, e)
    print(f"trade: {len(paths)} file cho {start} -> {end} (+24h)")
    for i, p in enumerate(paths, 1):
        out = TRADES_DIR / (Path(p).stem + ".parquet")
        if out.exists():
            continue
        tmp = out.with_suffix(".tmp")
        t0 = time.time()
        with_retry(lambda: con.execute(f"""
            COPY (
                SELECT t.mint, t.trade_user AS wallet,
                       epoch(t.block_time)::BIGINT AS ts, t.slot, t.tx_index,
                       epoch(t.block_time)::BIGINT - c.created_ts AS offset_s,
                       coalesce(t.is_buy, false) AS is_buy,
                       t.sol_amount / 1e9 AS sol,
                       t.real_sol_reserves / 1e9 AS real_sol
                FROM read_parquet('{HF_BASE}{p}') t
                JOIN read_parquet('{creates}') c USING (mint)
                WHERE epoch(t.block_time)::BIGINT - c.created_ts BETWEEN 0 AND {LABEL_HORIZON_S}
            ) TO '{tmp.as_posix()}' (FORMAT parquet)
        """), out.name)
        tmp.replace(out)
        n = con.execute(f"SELECT count(*) FROM '{out.as_posix()}'").fetchone()[0]
        print(f"  [{i}/{len(paths)}] {out.name}: {n:,} lệnh, {time.time() - t0:.0f}s", flush=True)
        time.sleep(PAUSE_S)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, help="ngày tạo token bắt đầu, YYYY-MM-DD (UTC)")
    ap.add_argument("--end", required=True, help="ngày tạo token kết thúc (không gồm), YYYY-MM-DD")
    ap.add_argument("--refresh", action="store_true", help="tạo lại creates/graduates")
    a = ap.parse_args()
    PROC.mkdir(parents=True, exist_ok=True)
    con = connect()
    build_creates(con, a.refresh)
    build_graduates(con, a.refresh)
    build_trades(con, a.start, a.end)


if __name__ == "__main__":
    main()
