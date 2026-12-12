"""Khám phá dữ liệu E1–E9 (docs/ROADMAP.md), ghi experiments/explore_<tag>.md.

Mỗi mục in bảng số; dòng kết luận do người đọc viết sau khi xem (RUN_PLAN: tự kiểm tra).
  E1 bảng other/transfer của HF: có chuyển SOL không, phủ ngày nào, phủ bao nhiêu ví tạo (quyết định B1)
  E2 bundle: ví khác ví tạo mua ngay trong slot tạo token (A4)
  E3 sniper có lịch sử xấu (A1)
  E4 nhóm người mua sớm lặp lại giữa các token (A5)
  E5 token trùng tên/ký hiệu (C1)
  E6 trôi theo ngày (A2)
  E7 phân tích lỗi của GBT + lan điểm k=1 ở mốc 60 giây
  E8 thống kê đồ thị: bậc ví, ví hub, thành phần liên thông, bậc vào của đồ thị token–token
  E9 thời gian từ lúc tạo đến khi bị rút cạn / lên sàn
Các bảng chỉ dùng để mô tả: một số (E4) có dùng nhãn của token trước, không đưa vào mô hình.

Ví dụ:
    python -m src.explore --tag pilot_v2
    python -m src.explore --tag pilot_v2 --only E2 E9
"""
import argparse
import json
import time
import traceback

import duckdb
import numpy as np
import pandas as pd

from src.config import EXPERIMENTS, HF_BASE, LOOKBACK_S, PILOT, PROC, TRADES_DIR, duck
from src.data.hf_files import parse_day

LINES: list[str] = []


def out(s: str = "") -> None:
    print(s, flush=True)
    LINES.append(s)


def table(df: pd.DataFrame, floatfmt: str = "{:.4g}") -> None:
    def f(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else floatfmt.format(v)
        if isinstance(v, (int, np.integer)):
            return f"{v:,}"
        return str(v)
    out("| " + " | ".join(map(str, df.columns)) + " |")
    out("|" + "---|" * len(df.columns))
    for row in df.itertuples(index=False):
        out("| " + " | ".join(f(v) for v in row) + " |")
    out()


def setup(con, lo: int, hi: int) -> None:
    tokens = (PROC / "tokens.parquet").as_posix()
    feats = (PROC / "features_0s.parquet").as_posix()
    con.execute(f"""CREATE TEMP VIEW tk AS
        SELECT t.*, f.is_new_creator,
               (t.rug_ts IS NOT NULL AND t.rug_ts - t.created_ts < 3600) AS rug1h
        FROM '{tokens}' t LEFT JOIN (SELECT mint, is_new_creator FROM '{feats}') f USING (mint)
        WHERE t.created_ts >= {lo} AND t.created_ts < {hi} AND NOT t.exclude""")
    # Đọc thẳng file (không DISTINCT): trên 15–28/8 lệnh trùng chỉ 0,01%, các truy vấn dưới đây dùng
    # count(DISTINCT ...) hoặc DISTINCT theo (ví, token); DISTINCT trên toàn bộ trades làm hết RAM trên Acer.
    con.execute(f"CREATE TEMP VIEW tr AS SELECT * FROM read_parquet('{(TRADES_DIR / '*.parquet').as_posix()}')")


# ---------------------------------------------------------------- E1
def e1(con, lo, hi) -> None:
    out("## E1. Bảng other/transfer trên HF (chuyển SOL)")
    tree = json.loads((PROC.parent / "raw" / "hf_tree.json").read_text())
    files = sorted(p for p in tree if "/other/" in p)
    days = sorted({p.split("_")[-1][:8] for p in files})
    out(f"{len(files)} file transfer, ngày {days[0]} → {days[-1]} ({len(days)} ngày có file).")
    pilot_days = pd.date_range(parse_day(PILOT['data_start']), parse_day(PILOT['splits']['test'][1]),
                               freq="D", inclusive="left").strftime("%Y%m%d")
    missing = [d for d in pilot_days if d not in days]
    out(f"Ngày của pilot (data_start → hết test) không có file transfer: {', '.join(missing) or 'không'}.")
    out()
    from src.data.build_tables import connect
    rc = connect()
    sample = next((p for p in files if "20260824" in p), files[len(files) // 2])
    url = HF_BASE + sample
    meta = rc.execute(f"SELECT sum(num_rows) AS n FROM (SELECT DISTINCT row_group_id, row_group_num_rows AS num_rows "
                      f"FROM parquet_metadata('{url}'))").fetchone()[0]
    schema = rc.execute(f"DESCRIBE SELECT * FROM read_parquet('{url}')").df()[["column_name", "column_type"]]
    out(f"File mẫu `{sample.split('/')[-1]}`: {int(meta):,} dòng. Schema:")
    table(schema)
    cols = list(schema.column_name)
    pick = lambda keys: next((c for c in cols if any(k in c.lower() for k in keys)), None)
    c_to = pick(["to", "dest", "receiver", "recipient"])
    c_from = pick(["from", "source", "sender"])
    c_ts = pick(["ts", "time", "block_time"])
    c_amt = pick(["lamports", "amount", "sol", "value"])
    out(f"Cột đoán: nhận = `{c_to}`, gửi = `{c_from}`, thời gian = `{c_ts}`, lượng = `{c_amt}`.")
    if not (c_to and c_ts):
        out("Không đoán được cột nhận/thời gian: dừng E1 ở schema, xem tay.")
        return
    rc.execute(f"CREATE TEMP TABLE xf AS SELECT {c_to} AS dst, {c_from} AS src, {c_ts} AS ts"
               + (f", {c_amt} AS amt" if c_amt else "") + f" FROM read_parquet('{url}')")
    rng = rc.execute("SELECT min(ts), max(ts), count(*), count(DISTINCT dst) FROM xf").fetchone()
    out(f"Khoảng thời gian trong file: {rng[0]} → {rng[1]}; {rng[2]:,} lệnh chuyển, {rng[3]:,} ví nhận.")
    if c_amt:
        q = rc.execute("SELECT quantile_cont(amt, [0.1, 0.5, 0.9, 0.99]) FROM xf").fetchone()[0]
        out(f"Phân vị lượng chuyển 10/50/90/99%: {q}")
    tokens = (PROC / "tokens.parquet").as_posix()
    try:
        ts_lo, ts_hi = int(pd.Timestamp(rng[0]).timestamp()) if not isinstance(rng[0], (int, float)) else int(rng[0]), \
            int(pd.Timestamp(rng[1]).timestamp()) if not isinstance(rng[1], (int, float)) else int(rng[1])
        if ts_lo > 10**11:  # mili giây
            ts_lo, ts_hi = ts_lo // 1000, ts_hi // 1000
        cov = rc.execute(f"""
            SELECT count(*) AS n_token, avg((creator IN (SELECT dst FROM xf))::INT) AS creator_nhan_sol,
                   avg((creator IN (SELECT src FROM xf))::INT) AS creator_gui_sol
            FROM '{tokens}' WHERE created_ts BETWEEN {ts_lo} AND {ts_hi}""").df()
        out("Ví tạo của các token tạo trong khoảng của file có xuất hiện trong bảng transfer không:")
        table(cov)
    except Exception as err:  # noqa: BLE001
        out(f"Không tính được độ phủ ví tạo: {err}")


# ---------------------------------------------------------------- E2
def e2(con, lo, hi) -> None:
    out("## E2. Bundle: ví khác ví tạo mua ngay trong slot tạo token")
    con.execute("""CREATE TEMP TABLE bun AS
        SELECT tk.mint, tk.label, tk.rug1h, tk.is_new_creator,
               count(DISTINCT tr.wallet) FILTER (WHERE tr.slot = tk.slot AND tr.wallet <> tk.creator AND tr.is_buy) AS n_bundle,
               coalesce(sum(tr.sol) FILTER (WHERE tr.slot = tk.slot AND tr.wallet <> tk.creator AND tr.is_buy), 0) AS bundle_sol,
               count(DISTINCT tr.wallet) FILTER (WHERE tr.offset_s = 0 AND tr.wallet <> tk.creator AND tr.is_buy) AS n_sec0,
               bool_or(tr.slot = tk.slot AND tr.wallet = tk.creator AND tr.is_buy) AS dev_buy
        FROM tk LEFT JOIN tr ON tr.mint = tk.mint AND tr.offset_s <= 1
        GROUP BY ALL""")
    for col, bins in [("n_bundle", [0, 1, 2, 4, 8]), ("n_sec0", [0, 1, 2, 4, 8])]:
        cases = " ".join(f"WHEN {col} < {b} THEN '<{b}'" for b in bins[1:])
        out(f"Theo `{col}` (số ví khác ví tạo mua {'trong slot tạo' if col == 'n_bundle' else 'trong giây 0'}):")
        table(con.execute(f"""SELECT CASE {cases} ELSE '>={bins[-1]}' END AS nhom, count(*) AS n,
                 round(count(*) / sum(count(*)) OVER (), 4) AS ti_le, round(avg(label), 4) AS song_sot,
                 round(avg(rug1h::INT), 4) AS rut_can_1h,
                 round(avg(label) FILTER (WHERE is_new_creator = 1), 4) AS song_sot_vi_moi
                 FROM bun GROUP BY 1 ORDER BY min({col})""").df())
    out("Theo việc ví tạo có tự mua trong slot tạo (dev buy):")
    table(con.execute("""SELECT coalesce(dev_buy, false) AS dev_buy, count(*) AS n, round(avg(label), 4) AS song_sot,
                         round(avg(rug1h::INT), 4) AS rut_can_1h FROM bun GROUP BY 1 ORDER BY 1""").df())


# ---------------------------------------------------------------- E3
def e3(con, lo, hi) -> None:
    out("## E3. Sniper (mua trong 2 giây đầu) có lịch sử xấu")
    out("Lịch sử của ví = các token ví đó từng snipe trong 5 ngày trước, chỉ tính token tạo trước ít nhất 1 giờ "
        "(kết cục rút cạn trong giờ đầu đã biết).")
    con.execute(f"""CREATE TEMP TABLE sn AS
        WITH tka AS (SELECT t.mint, t.creator, t.created_ts, t.label, t.is_new_creator,
                            (t.rug_ts IS NOT NULL AND t.rug_ts - t.created_ts < 3600) AS rug1h
                     FROM '{(PROC / 'tokens.parquet').as_posix()}' t LEFT JOIN
                          (SELECT mint, is_new_creator FROM '{(PROC / 'features_0s.parquet').as_posix()}') f USING (mint)
                     WHERE t.created_ts >= {lo - LOOKBACK_S} AND t.created_ts < {hi} AND NOT t.exclude),
        e AS (SELECT DISTINCT tr.wallet, tka.mint, tka.created_ts AS c, tka.rug1h::INT AS r
              FROM tr JOIN tka USING (mint)
              WHERE tr.offset_s <= 2 AND tr.is_buy AND tr.wallet <> tka.creator),
        h AS (SELECT wallet, mint, c,
                     sum(r) OVER w AS prev_rug, count(*) OVER w AS prev_n
              FROM e WINDOW w AS (PARTITION BY wallet ORDER BY c
                                  RANGE BETWEEN {LOOKBACK_S} PRECEDING AND 3600 PRECEDING))
        SELECT tka.mint, any_value(tka.label) AS label, any_value(tka.is_new_creator) AS is_new_creator,
               count(h.wallet) AS n_sniper,
               count(h.wallet) FILTER (WHERE h.prev_n >= 3) AS n_sniper_ls,
               max(h.prev_rug / h.prev_n) FILTER (WHERE h.prev_n >= 3) AS max_bad,
               avg(h.prev_rug / h.prev_n) FILTER (WHERE h.prev_n >= 3) AS mean_bad
        FROM tka LEFT JOIN h USING (mint)
        WHERE tka.created_ts >= {lo}
        GROUP BY tka.mint""")
    table(con.execute("""SELECT CASE WHEN n_sniper = 0 THEN '0 sniper'
                                     WHEN n_sniper_ls = 0 THEN 'sniper chưa có lịch sử'
                                     WHEN max_bad < 0.5 THEN 'max tỉ lệ xấu < 0,5'
                                     WHEN max_bad < 0.9 THEN '0,5–0,9'
                                     ELSE '>= 0,9' END AS nhom,
                         count(*) AS n, round(avg(label), 4) AS song_sot,
                         round(avg(label) FILTER (WHERE is_new_creator = 1), 4) AS song_sot_vi_moi
                  FROM sn GROUP BY 1 ORDER BY min(coalesce(max_bad, -1 + (n_sniper > 0)::INT))""").df())
    table(con.execute("""SELECT round(corr(mean_bad, label), 4) AS corr_mean_bad_label,
                                round(avg(n_sniper), 2) AS tb_sniper, round(avg((n_sniper_ls > 0)::INT), 4) AS co_sniper_ls
                         FROM sn""").df())


# ---------------------------------------------------------------- E4
def e4(con, lo, hi) -> None:
    out("## E4. Nhóm người mua sớm lặp lại giữa các token")
    test_lo = int(parse_day(PILOT["splits"]["test"][0]).timestamp())
    out("5 người mua đầu tiên (khác ví tạo, trong 60 giây), bỏ ví xuất hiện ở > 200 token. Token đích: tập test; "
        "token trước: tạo trong 24 giờ trước đó. Bảng mô tả, có dùng nhãn token trước.")
    con.execute(f"""CREATE TEMP TABLE fb AS
        WITH b AS (SELECT tr.wallet, tk.mint, tk.created_ts AS c, tk.label,
                          row_number() OVER (PARTITION BY tk.mint ORDER BY tr.ts, tr.slot, tr.tx_index) AS rk
                   FROM tr JOIN tk USING (mint)
                   WHERE tr.offset_s <= 60 AND tr.is_buy AND tr.wallet <> tk.creator AND tk.created_ts >= {test_lo - 86400}),
        b5 AS (SELECT DISTINCT wallet, mint, c, label FROM b WHERE rk <= 5)
        SELECT * FROM b5 WHERE wallet IN (SELECT wallet FROM b5 GROUP BY wallet HAVING count(*) <= 200)""")
    con.execute(f"""CREATE TEMP TABLE pr AS
        SELECT i.mint AS mi, j.mint AS mj, any_value(i.label) AS li, any_value(j.label) AS lj, count(*) AS shared
        FROM fb i JOIN fb j ON i.wallet = j.wallet AND j.c < i.c AND i.c - j.c <= 86400
        WHERE i.c >= {test_lo}
        GROUP BY 1, 2""")
    con.execute(f"""CREATE TEMP TABLE mx AS
        SELECT t.mint, t.label, coalesce(max(p.shared), 0) AS max_shared,
               avg(p.lj) FILTER (WHERE p.shared >= 2) AS tb_nhan_token_truoc
        FROM tk t LEFT JOIN pr p ON p.mi = t.mint WHERE t.created_ts >= {test_lo} GROUP BY 1, 2""")
    table(con.execute("""SELECT CASE WHEN max_shared >= 4 THEN '>=4' ELSE max_shared::VARCHAR END AS max_chung,
                         count(*) AS n, round(count(*) / sum(count(*)) OVER (), 4) AS ti_le,
                         round(avg(label), 4) AS song_sot FROM mx GROUP BY 1 ORDER BY 1""").df())
    out("Cặp token chung ≥ 2 người mua sớm: kết cục token sau theo kết cục token trước")
    table(con.execute("""SELECT lj AS nhan_token_truoc, count(*) AS n_cap, round(avg(li), 4) AS song_sot_token_sau
                         FROM pr WHERE shared >= 2 GROUP BY 1 ORDER BY 1""").df())


# ---------------------------------------------------------------- E5
def e5(con, lo, hi) -> None:
    out("## E5. Token trùng tên/ký hiệu (đặc trưng name_dup_24h, sym_dup_24h, nm_prev_* trong đặc trưng nền)")
    f = (PROC / "features_0s.parquet").as_posix()
    for col in ("sym_dup_24h", "name_dup_24h"):
        table(con.execute(f"""SELECT CASE WHEN {col} = 0 THEN '0' WHEN {col} < 3 THEN '1–2' WHEN {col} < 10 THEN '3–9'
                                          ELSE '>=10' END AS {col}, count(*) AS n, round(avg(label), 4) AS song_sot
                              FROM '{f}' WHERE created_ts >= {lo} AND created_ts < {hi} AND NOT exclude
                              GROUP BY 1 ORDER BY min({col})""").df())
    table(con.execute(f"""SELECT (nm_prev_grad > 0) AS ten_truoc_da_len_san, (nm_prev_drain > 0) AS ten_truoc_bi_rut,
                                 count(*) AS n, round(avg(label), 4) AS song_sot
                          FROM '{f}' WHERE created_ts >= {lo} AND created_ts < {hi} AND NOT exclude
                          GROUP BY 1, 2 ORDER BY 1, 2""").df())


# ---------------------------------------------------------------- E6
def e6(con, lo, hi) -> None:
    out("## E6. Trôi theo ngày")
    table(con.execute("""SELECT strftime(to_timestamp(created_ts), '%d/%m') AS ngay, count(*) AS n,
                                round(avg(label), 4) AS song_sot, round(avg((graduated_ts IS NOT NULL)::INT), 4) AS len_san,
                                round(avg(rug1h::INT), 4) AS rut_can_1h, round(avg(is_new_creator), 4) AS vi_moi,
                                round(avg((n_trades_24h = 0)::INT), 4) AS khong_lenh,
                                median(n_trades_24h) AS trung_vi_lenh
                         FROM tk GROUP BY 1 ORDER BY min(created_ts)""").df())
    out("PR-AUC theo ngày test của từng mô hình: xem experiments/eval_<tag>*.md.")


# ---------------------------------------------------------------- E7
def e7(con, lo, hi, tag) -> None:
    out("## E7. Phân tích lỗi: GBT + lan điểm k=1, mốc 60 giây, tập test")
    p = EXPERIMENTS / "preds" / f"gbt_graph_k1_{tag}_60s.parquet"
    js = EXPERIMENTS / f"gbt_graph_k1_{tag}.json"
    if not p.exists() or not js.exists():
        out(f"Thiếu {p.name} hoặc {js.name}: bỏ qua.")
        return
    thr = np.mean([r["thr"] for r in next(r for r in json.loads(js.read_text(encoding="utf-8"))["results"]
                                         if r["checkpoint_s"] == 60)["runs"]])
    d = pd.read_parquet(p)
    d = d[d.split == "test"].copy()
    d["score"] = d.filter(like="score_s").mean(axis=1)
    d["pred"] = d.score >= thr
    con.register("pred", d[["mint", "score", "pred"]])
    f60 = (PROC / "features_60s.parquet").as_posix()
    has_bun = con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = 'bun'").fetchone()[0]
    con.execute(f"""CREATE TEMP TABLE err AS
        SELECT p.*, t.label, t.is_new_creator, (t.graduated_ts IS NOT NULL) AS len_san, f.n_trades AS lenh_60s,
               {'coalesce(b.n_bundle, 0) > 0' if has_bun else 'NULL'} AS co_bundle,
               (t.creator_buy_share_pre_grad >= 0.5) AS nghi_tu_day
        FROM pred p JOIN tk t USING (mint) JOIN (SELECT mint, n_trades FROM '{f60}') f USING (mint)
        {'LEFT JOIN bun b USING (mint)' if has_bun else ''}""")
    out(f"Ngưỡng MCC (trung bình các seed, chọn trên val): {thr:.4f}.")
    for g, expr in [("ví tạo mới", "is_new_creator = 1"), ("có lệnh trong 60 giây", "lenh_60s > 0"),
                    ("có bundle", "co_bundle"), ("lên sàn (nhãn dương)", "len_san")]:
        table(con.execute(f"""SELECT '{g}' AS nhom, coalesce({expr}, false) AS gia_tri, count(*) AS n,
                 round(avg(label), 4) AS ti_le_duong,
                 round(sum((pred AND label = 1)::INT) / nullif(sum(label), 0), 4) AS recall,
                 round(sum((pred AND label = 1)::INT) / nullif(sum(pred::INT), 0), 4) AS precision,
                 sum((pred AND label = 0)::INT) AS fp, sum((NOT pred AND label = 1)::INT) AS fn
                 FROM err GROUP BY 1, 2 ORDER BY 2""").df())
    out("Nhãn dương bị bỏ sót (FN): còn hoạt động hay lên sàn")
    table(con.execute("""SELECT len_san, count(*) AS n, round(avg(score), 4) AS diem_tb
                         FROM err WHERE label = 1 AND NOT pred GROUP BY 1""").df())


# ---------------------------------------------------------------- E8
def e8(con, lo, hi) -> None:
    out("## E8. Thống kê đồ thị")
    con.execute("""CREATE TEMP TABLE wd AS
        SELECT wallet, count(DISTINCT mint) AS deg FROM tr
        WHERE offset_s <= 300 AND mint IN (SELECT mint FROM tk) GROUP BY 1""")
    q = con.execute("SELECT count(*), quantile_cont(deg, [0.5, 0.9, 0.99, 0.999]), max(deg), sum(deg) FROM wd").fetchone()
    out(f"Ví–token (lệnh trong 300 giây đầu, cả kỳ): {q[0]:,} ví; bậc phân vị 50/90/99/99,9%: {q[1]}; max {q[2]:,}.")
    table(con.execute(f"""SELECT th AS nguong_hub, count(*) FILTER (WHERE deg > th) AS so_vi_hub,
                                 round(sum(deg) FILTER (WHERE deg > th) / {q[3]}, 4) AS ti_le_canh
                          FROM wd, (VALUES (200), (500), (1000), (2000), (5000)) v(th) GROUP BY th ORDER BY th""").df())
    out("Lưu ý: lan điểm bỏ hub theo bậc trong cửa sổ 7 ngày trước mỗi giờ, nên con số trên (cả kỳ) là cận trên.")
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    day_lo = int(parse_day(PILOT["splits"]["test"][0]).timestamp())
    e = con.execute(f"""SELECT tr.wallet, tr.mint FROM tr JOIN tk USING (mint)
                        WHERE tr.offset_s <= 60 AND tk.created_ts >= {day_lo} AND tk.created_ts < {day_lo + 86400}
                          AND tr.wallet NOT IN (SELECT wallet FROM wd WHERE deg > 2000)
                        UNION SELECT creator, mint FROM tk WHERE created_ts >= {day_lo} AND created_ts < {day_lo + 86400}""").df()
    wi, mi = pd.factorize(e.wallet)[0], pd.factorize(e.mint)[0]
    nw, nm = wi.max() + 1, mi.max() + 1
    B = sp.coo_matrix((np.ones(len(e)), (wi, nw + mi)), shape=(nw + nm, nw + nm))
    nc, lab = connected_components(B, directed=False)
    tok_comp = pd.Series(lab[nw:]).value_counts()
    out(f"Đồ thị hai phía ví–token một ngày test ({PILOT['splits']['test'][0]}, lệnh ≤ 60 giây, bỏ hub > 2000): "
        f"{nm:,} token, {nw:,} ví, {len(e):,} cạnh; thành phần lớn nhất chứa {tok_comp.iloc[0] / nm:.1%} token; "
        f"{(tok_comp == 1).sum() / nm:.1%} token đứng riêng.")
    out()
    rows = []
    for t in (0, 30, 60, 300):
        f = PROC / f"token_graph_{t}s.npz"
        if not f.exists():
            continue
        g = np.load(f, allow_pickle=True)
        indeg = np.bincount(g["dst"], minlength=len(g["mint"]))
        rows.append({"moc": f"{t} s", "so_canh": int(len(g["dst"])), "nut_co_lang_gieng": float(np.mean(indeg > 0)),
                     "bac_vao_tb": float(indeg.mean()), "bac_vao_p99": float(np.quantile(indeg, 0.99))})
    if rows:
        out("Đồ thị token–token của baseline SOTA (mọi token):")
        table(pd.DataFrame(rows))


# ---------------------------------------------------------------- E9
def e9(con, lo, hi) -> None:
    out("## E9. Thời gian từ lúc tạo đến khi bị rút cạn / lên sàn")
    table(con.execute("""SELECT count(*) AS n, round(avg((rug_ts IS NOT NULL)::INT), 4) AS co_rut_can,
        round(avg(coalesce(rug_ts - created_ts <= 0, false)::INT), 4) AS rut_trong_giay_0,
        round(avg(coalesce(rug_ts - created_ts <= 5, false)::INT), 4) AS le_5s,
        round(avg(coalesce(rug_ts - created_ts <= 30, false)::INT), 4) AS le_30s,
        round(avg(coalesce(rug_ts - created_ts <= 60, false)::INT), 4) AS le_60s,
        round(avg(coalesce(rug_ts - created_ts <= 300, false)::INT), 4) AS le_300s,
        round(avg(coalesce(rug_ts - created_ts <= 3600, false)::INT), 4) AS le_1h
        FROM tk""").df())
    out("Tỉ lệ trên tính trên mọi token (token chưa bị rút cạn tính là 0). Phân vị thời gian (giây) với token bị rút cạn và token lên sàn:")
    table(con.execute("""SELECT 'rút cạn' AS loai, count(*) AS n, quantile_cont(rug_ts - created_ts, [0.1, 0.25, 0.5, 0.75, 0.9])::VARCHAR AS p10_25_50_75_90
                         FROM tk WHERE rug_ts IS NOT NULL
                         UNION ALL
                         SELECT 'lên sàn', count(*), quantile_cont(graduated_ts - created_ts, [0.1, 0.25, 0.5, 0.75, 0.9])::VARCHAR
                         FROM tk WHERE graduated_ts IS NOT NULL""").df())
    out("Token còn ‘sống’ (chưa rút cạn) tại mỗi mốc chấm, và tỉ lệ sống sót trong số đó:")
    table(con.execute("""SELECT m AS moc_s, count(*) FILTER (WHERE rug_ts IS NULL OR rug_ts - created_ts > m) AS con_song,
                                round(avg(label) FILTER (WHERE rug_ts IS NULL OR rug_ts - created_ts > m), 4) AS song_sot
                         FROM tk, (VALUES (0), (30), (60), (300)) v(m) GROUP BY m ORDER BY m""").df())


SECTIONS = ["E1", "E2", "E3", "E4", "E5", "E6", "E8", "E9", "E7"]  # E7 dùng bảng bun của E2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="pilot_v2")
    ap.add_argument("--only", nargs="+", choices=SECTIONS)
    a = ap.parse_args()
    lo = int(parse_day(PILOT["splits"]["train"][0]).timestamp())
    hi = int(parse_day(PILOT["splits"]["test"][1]).timestamp())
    db = PROC.parent / "explore_work.duckdb"
    db.unlink(missing_ok=True)
    con = duck(duckdb.connect(str(db)))
    setup(con, lo, hi)
    out(f"# Khám phá dữ liệu ({a.tag})")
    out()
    out(f"Token tạo {PILOT['splits']['train'][0]} → {PILOT['splits']['test'][1]} (không tính token bị loại).")
    out()
    fns = {"E1": e1, "E2": e2, "E3": e3, "E4": e4, "E5": e5, "E6": e6, "E8": e8, "E9": e9,
           "E7": lambda c, l, h: e7(c, l, h, a.tag)}
    for s in SECTIONS:
        if a.only and s not in a.only:
            continue
        t0 = time.time()
        try:
            fns[s](con, lo, hi)
        except Exception:  # noqa: BLE001 — một mục lỗi không chặn các mục khác
            out(f"**{s} LỖI:**")
            out("```")
            out(traceback.format_exc()[-2000:])
            out("```")
        out(f"*({s}: {time.time() - t0:.0f} giây)*")
        out()
    con.close()
    db.unlink(missing_ok=True)
    suffix = "" if not a.only else "_" + "_".join(a.only)
    f = EXPERIMENTS / f"explore_{a.tag}{suffix}.md"
    f.write_text("\n".join(LINES) + "\n", encoding="utf-8")
    print(f"-> {f}")


if __name__ == "__main__":
    main()
