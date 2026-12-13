"""Lan điểm kiểu BadRank/TrustRank trên đồ thị hai phía ví–token, tôn trọng thời gian.

Đồ thị tại snapshot h (cửa sổ [h - window, h)):
  cạnh ví -> token nếu ví là ví tạo token, hoặc mua/bán token trong EARLY_S giây đầu,
  và lệnh đó xảy ra trước h. Ví có độ > hub_max bị bỏ (bot sniper, ví sàn).
Seed tại h (chỉ dùng sự kiện đã xảy ra trước h):
  xấu = token đã bị rút cạn (rug_ts < h)
  tốt = token đã lên sàn (graduated_ts < h) hoặc đã chắc chắn sống sót (label=1, outcome_ts < h)
Lan k bước có restart (giống personalized PageRank cắt ở k bước):
  ví <- trung bình điểm các token của ví; token <- alpha*seed + (1-alpha)*trung bình điểm các ví.
Chấm token tạo trong [h, h + step) ở mốc t: gộp điểm của ví tạo và các ví giao dịch đến t
(ở mốc 0 chỉ có ví tạo). Snapshot chỉ chứa thông tin trước h nên không rò rỉ tương lai.

Kiểm tra rò rỉ (--shuffle-seeds): xáo trộn kết cục giữa các token tạo cùng ngày. Mỗi token nhận
(rug, lên sàn, sống sót) cùng độ trễ so với lúc tạo của một token khác cùng ngày. Số hạt giống và
phân bố thời gian giữ nguyên, nhưng gắn sai token. Nếu không rò rỉ, đặc trưng lan điểm phải mất tác dụng.

Ví dụ:
    python -m src.graph.propagate --k 2 --start 2026-08-13 --end 2026-08-18
"""
import argparse
import time

import duckdb
import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.config import duck, CHECKPOINTS, PROC, TRADES_DIR
from src.data.hf_files import parse_day

SNIPE_S = 2  # A1: sniper = ví giao dịch trong 2 giây đầu
EARLY_S = 300  # cạnh mua sớm: lệnh trong 5 phút đầu, khớp mốc chấm lớn nhất
FUND_MAX = 30  # B1: số ví liên kết chuyển tối đa mỗi token
REP_A = 5.0  # B2: độ mạnh tiên nghiệm khi làm trơn tỉ lệ xấu của ví


def load(t_lo: int, t_hi: int, fund_days: float = 0, no_creator: bool = False):
    """Mã hóa ví và token thành số nguyên ngay trong DuckDB để tiết kiệm RAM.

    Token được đánh số m theo thứ tự thời gian tạo; cạnh được sắp theo thời gian.
    """
    # Bảng trung gian ghi vào file DuckDB trên đĩa (bảng TEMP nằm trong RAM, dễ hết bộ nhớ ở máy ít RAM)
    db = PROC.parent / "propagate_work.duckdb"
    db.unlink(missing_ok=True)
    con = duck(duckdb.connect(str(db)))
    tokens = (PROC / "tokens.parquet").as_posix()
    trades = (TRADES_DIR / "*.parquet").as_posix()
    con.execute(f"""
        CREATE TABLE tk AS
        SELECT (row_number() OVER (ORDER BY created_ts, slot, tx_index) - 1)::INT AS m,
               mint, creator, created_ts, rug_ts, label, exclude, outcome_ts, grad_5s, graduated_ts
        FROM '{tokens}' WHERE created_ts < {t_hi}
    """)
    con.execute(f"""
        CREATE TABLE e AS
        SELECT wallet, mint, min(ts) AS ts, min(offset_s) AS offset_s
        FROM (
            -- Đọc thẳng file (không khử trùng): GROUP BY wallet, mint với min() cho cùng kết quả
            -- dù có lệnh trùng, và tránh DISTINCT trên toàn bộ trades (hết RAM trên máy 16 GB)
            SELECT t.wallet, t.mint, t.ts, t.offset_s FROM read_parquet('{trades}') t
            WHERE t.offset_s <= {EARLY_S} AND t.ts < {t_hi} AND t.ts >= {t_lo}
            UNION ALL
            SELECT creator, mint, created_ts, 0 FROM tk WHERE created_ts >= {t_lo} AND NOT {no_creator}
        ) GROUP BY wallet, mint
    """)
    if fund_days:
        # B1: cạnh dòng tiền. Ví có lệnh chuyển (hai chiều, mọi tài sản) với ví tạo của token j, từ fund_days ngày
        # trước lúc tạo đến EARLY_S giây sau, nối với token j. Cạnh quan sát được từ max(lúc chuyển, lúc tạo j).
        # Mỗi token giữ tối đa FUND_MAX ví gần lúc tạo nhất (ví tạo là bot có hàng nghìn lệnh chuyển).
        lb = int(fund_days * 86400)
        xf = (PROC / "transfers" / "*.parquet").as_posix()
        con.execute(f"""
            CREATE TABLE ef AS
            SELECT wallet, mint, min(greatest(x_ts, created_ts)) AS ts, min(greatest(x_ts - created_ts, 0)) AS offset_s
            FROM (
                SELECT x.other AS wallet, tk.mint, tk.created_ts, x.ts AS x_ts,
                       row_number() OVER (PARTITION BY tk.mint ORDER BY abs(x.ts - tk.created_ts)) AS r
                FROM tk JOIN (SELECT to_w AS cr, from_w AS other, ts FROM read_parquet('{xf}')
                              WHERE ts >= {t_lo - lb} AND ts < {t_hi}
                              UNION ALL
                              SELECT from_w, to_w, ts FROM read_parquet('{xf}')
                              WHERE ts >= {t_lo - lb} AND ts < {t_hi}) x ON x.cr = tk.creator
                WHERE tk.created_ts >= {t_lo} AND x.ts >= tk.created_ts - {lb} AND x.ts <= tk.created_ts + {EARLY_S}
                  AND x.other <> tk.creator
            ) WHERE r <= {FUND_MAX} GROUP BY wallet, mint
        """)
    else:
        con.execute("CREATE TABLE ef (wallet VARCHAR, mint VARCHAR, ts BIGINT, offset_s BIGINT)")
    con.execute("""
        CREATE TABLE wl AS
        SELECT wallet, (row_number() OVER () - 1)::INT AS w
        FROM (SELECT wallet FROM e UNION SELECT creator FROM tk UNION SELECT wallet FROM ef)
    """)
    edges = con.execute("""
        SELECT * FROM (
            SELECT wl.w, tk.m, e.ts, e.offset_s::INT AS offset_s, 0::TINYINT AS kind
            FROM e JOIN tk USING (mint) JOIN wl USING (wallet)
            UNION ALL
            SELECT wl.w, tk.m, ef.ts, ef.offset_s::INT, 1::TINYINT
            FROM ef JOIN tk USING (mint) JOIN wl USING (wallet)
        ) ORDER BY ts
    """).fetchnumpy()
    tok = con.execute("""
        SELECT tk.m, tk.mint, tk.created_ts, tk.rug_ts, tk.label, tk.exclude, tk.outcome_ts,
               CASE WHEN tk.grad_5s THEN NULL ELSE tk.graduated_ts END AS graduated_ts,
               wl.w AS creator_w
        FROM tk JOIN wl ON wl.wallet = tk.creator ORDER BY tk.m
    """).df()
    n_wallets = con.execute("SELECT count(*) FROM wl").fetchone()[0]
    con.close()
    db.unlink(missing_ok=True)
    return tok, edges, n_wallets


def propagate(B: sp.csr_matrix, seed: np.ndarray, k: int, alpha: float) -> np.ndarray:
    """B: ví x token (nhị phân). Trả về điểm của ví."""
    dw = np.asarray(B.sum(1)).ravel()
    Pw = sp.diags(1.0 / np.maximum(dw, 1)) @ B
    tok = seed.astype(float)
    if k > 1:
        dt = np.asarray(B.sum(0)).ravel()
        Pt = sp.diags(1.0 / np.maximum(dt, 1)) @ B.T.tocsr()
        for _ in range(k - 1):
            tok = alpha * seed + (1 - alpha) * (Pt @ (Pw @ tok))
    return Pw @ tok


def run(start: str, end: str, k: int, alpha: float, window_days: float, step_h: float,
        hub_max: int, checkpoints: list[int], suffix: str = "", shuffle_seed: int | None = None,
        t0_mode: str = "creator", roles: bool = False, half_days: float | None = None,
        fund_days: float = 0, rep: bool = False, no_creator: bool = False) -> None:
    s, e = int(parse_day(start).timestamp()), int(parse_day(end).timestamp())
    window, step = int(window_days * 86400), int(step_h * 3600)
    t0 = time.time()
    tok, ed, nW = load(s - window, e, fund_days, no_creator)
    nM = len(tok)
    print(f"đã nạp {nM:,} token, {len(ed['w']):,} cạnh, {nW:,} ví ({time.time() - t0:.0f}s)", flush=True)

    e_w, e_m, e_ts, e_off = ed["w"], ed["m"], ed["ts"], ed["offset_s"]
    e_kind = ed["kind"]
    if fund_days:
        print(f"  B1: {(e_kind == 1).sum():,} cạnh dòng tiền", flush=True)
    fl = lambda c: tok[c].astype("float64").fillna(np.inf).to_numpy()
    rug_ts = fl("rug_ts")
    good_ts = np.minimum(fl("graduated_ts"),
                         np.where((tok.label == 1) & ~tok.exclude.astype(bool), fl("outcome_ts"), np.inf))
    created = tok.created_ts.astype("int64").to_numpy()
    if shuffle_seed is not None:
        # Hoán vị kết cục (dưới dạng độ trễ so với lúc tạo) trong từng ngày tạo
        rng = np.random.default_rng(shuffle_seed)
        day = created // 86400
        perm = np.arange(nM)
        for d in np.unique(day):
            idx = np.where(day == d)[0]
            perm[idx] = rng.permutation(idx)
        rug_ts = created + (rug_ts - created)[perm]
        good_ts = created + (good_ts - created)[perm]
        print(f"KIỂM TRA RÒ RỈ: đã xáo trộn kết cục trong từng ngày (seed {shuffle_seed})", flush=True)
    creator_w = tok.creator_w.to_numpy()
    mints = tok.mint.to_numpy()

    # Cạnh của các token được chấm, sắp theo m để cắt nhanh bằng searchsorted
    sel = (created[e_m] >= s) & (created[e_m] < e) & (e_kind == 0)
    order = np.argsort(e_m[sel], kind="stable")
    p_m, p_w, p_off = e_m[sel][order], e_w[sel][order], e_off[sel][order]
    fsel = (created[e_m] >= s) & (created[e_m] < e) & (e_kind == 1)
    order = np.argsort(e_m[fsel], kind="stable")
    f_m, f_w, f_off = e_m[fsel][order], e_w[fsel][order], e_off[fsel][order]

    outs = {t: [] for t in checkpoints}
    for h in range(s - s % step, e, step):
        a, b = np.searchsorted(created, [max(h, s), min(h + step, e)])
        if a >= b:
            continue
        lo, hi = np.searchsorted(e_ts, [h - window, h])
        w, m = e_w[lo:hi], e_m[lo:hi]
        deg = np.bincount(w, minlength=nW)
        keep = deg[w] <= hub_max
        w, m = w[keep], m[keep]
        if half_days:  # A3: cạnh cũ nhẹ dần, nửa đời half_days ngày (mỗi cặp ví–token chỉ có một cạnh)
            val = 0.5 ** ((h - e_ts[lo:hi][keep]) / (half_days * 86400))
        else:
            val = np.ones(len(w))
        B = sp.csr_matrix((val, (w, m)), shape=(nW, nM))
        if not half_days:
            B.data[:] = 1.0  # cạnh trùng -> 1
        bad = propagate(B, (rug_ts < h).astype(float), k, alpha)
        good = propagate(B, (good_ts < h).astype(float), k, alpha)
        wdeg = np.asarray(B.sum(1)).ravel()
        if rep:
            # B2: lịch sử ví dạng đếm thay cho một điểm trung bình cố định, để GBT tự học cách kết hợp.
            # Chỉ dùng token trong cửa sổ có kết cục trước h (cùng quy ước hạt giống).
            Bc = B.copy()
            Bc.data[:] = 1.0
            kb = rug_ts < h
            kg = (good_ts < h) & ~kb
            nb, ng = Bc @ kb.astype(float), Bc @ kg.astype(float)
            pb = kb.sum() / max(kb.sum() + kg.sum(), 1)
            bads = (nb + REP_A * pb) / (nb + ng + REP_A)
            last = lambda msk, ts: np.asarray(Bc.multiply(np.where(msk, ts, 0)[None, :]).max(axis=1).todense()).ravel()
            lb, lg = last(kb, rug_ts), last(kg, good_ts)
            age_b = np.where(lb > 0, (h - lb) / 3600, np.nan)
            age_g = np.where(lg > 0, (h - lg) / 3600, np.nan)

        in_win = np.arange(a, b)
        pa, pb = np.searchsorted(p_m, [a, b])
        fa, fb = np.searchsorted(f_m, [a, b])
        for t in checkpoints:
            pm, pw, po = p_m[pa:pb], p_w[pa:pb], p_off[pa:pb]
            if t > 0 or t0_mode == "second":  # pilot_v3: mốc 0 gồm mọi ví giao dịch trong giây tạo
                msk = po <= t
                pm, pw, po = pm[msk], pw[msk], po[msk]
            else:
                pm, pw, po = pm[:0], pw[:0], po[:0]
            # ví tạo luôn có mặt; ví giao dịch đến t (ví tạo nếu có giao dịch thì bị gộp trùng)
            df = pd.DataFrame({"m": np.concatenate([in_win, pm]),
                               "w": np.concatenate([creator_w[in_win], pw]),
                               "is_cr": np.r_[np.ones(len(in_win), dtype=np.int8), np.zeros(len(pm), dtype=np.int8)],
                               "off": np.r_[np.zeros(len(in_win), dtype=np.int64), po]})
            df = df.drop_duplicates(["m", "w"])
            if no_creator:  # ablation: không có cạnh ví tạo, cũng không chấm qua ví tạo
                df = df[df.is_cr == 0]
            df["bad"], df["good"], df["deg"] = bad[df.w], good[df.w], wdeg[df.w]
            df["known"] = (df.deg > 0).astype(np.int8)
            g = df.groupby("m")
            buy = df[df.is_cr == 0].groupby("m")
            cr = df[df.is_cr == 1].set_index("m")
            f = pd.DataFrame(index=pd.Index(in_win, name="m"))
            f["g_cr_bad"], f["g_cr_good"], f["g_cr_deg"] = cr.bad, cr.good, cr.deg
            f["g_bad_mean"], f["g_good_mean"] = g.bad.mean(), g.good.mean()
            f["g_bad_max"], f["g_good_max"] = g.bad.max(), g.good.max()
            f["g_n_known"] = g.known.sum()
            f["g_buy_bad_mean"], f["g_buy_good_mean"] = buy.bad.mean(), buy.good.mean()
            f["g_buy_known_share"] = buy.known.mean()
            if roles:
                # A1: tách vai ví giao dịch: sniper (≤ SNIPE_S giây) và người mua/bán muộn hơn
                for name, sel in (("snp", df.off <= SNIPE_S), ("late", df.off > SNIPE_S)):
                    r = df[(df.is_cr == 0) & sel].groupby("m")
                    f[f"g_{name}_bad_mean"], f[f"g_{name}_good_mean"] = r.bad.mean(), r.good.mean()
                    f[f"g_{name}_bad_max"], f[f"g_{name}_known_share"] = r.bad.max(), r.known.mean()
                    f[f"g_{name}_n"] = r.size()
            if fund_days:
                # B1: ví có liên kết chuyển với ví tạo, quan sát được đến mốc t (gồm mọi lệnh chuyển trước lúc tạo)
                fm, fw, fo = f_m[fa:fb], f_w[fa:fb], f_off[fa:fb]
                vis = fo <= t
                d = pd.DataFrame({"m": fm[vis], "w": fw[vis]}).drop_duplicates()
                d["bad"], d["good"] = bad[d.w], good[d.w]
                d["known"] = (wdeg[d.w] > 0).astype(np.int8)
                r = d.groupby("m")
                f["g_fund_bad_mean"], f["g_fund_good_mean"] = r.bad.mean(), r.good.mean()
                f["g_fund_bad_max"], f["g_fund_good_max"] = r.bad.max(), r.good.max()
                f["g_fund_known_share"], f["g_fund_n"] = r.known.mean(), r.size()
            if rep:
                d = df[["m", "w", "is_cr"]].copy()
                d["nb"], d["ng"], d["bads"] = nb[d.w], ng[d.w], bads[d.w]
                d["ab"], d["ag"] = age_b[d.w], age_g[d.w]
                d["b1"], d["b3"] = (d.nb >= 1).astype(np.int8), (d.nb >= 3).astype(np.int8)
                r = d.groupby("m")
                f["g_rep_nb_sum"], f["g_rep_ng_sum"] = r.nb.sum(), r.ng.sum()
                f["g_rep_bads_max"], f["g_rep_bads_mean"], f["g_rep_bads_min"] = r.bads.max(), r.bads.mean(), r.bads.min()
                f["g_rep_nw_bad1"], f["g_rep_nw_bad3"] = r.b1.sum(), r.b3.sum()
                f["g_rep_bad_age_min"], f["g_rep_good_age_min"] = r.ab.min(), r.ag.min()
                c = d[d.is_cr == 1].set_index("m")
                f["g_rep_cr_nb"], f["g_rep_cr_ng"], f["g_rep_cr_bads"] = c.nb, c.ng, c.bads
                f["g_rep_cr_bad_age"], f["g_rep_cr_good_age"] = c.ab, c.ag
            f["mint"] = mints[f.index]
            outs[t].append(f.reset_index(drop=True))
        if (h // step) % 24 == 0:
            print(f"  snapshot {pd.to_datetime(h, unit='s')}: {len(w):,} cạnh, "
                  f"{time.time() - t0:.0f}s", flush=True)

    for t in checkpoints:
        out = PROC / f"graph_feats_{t}s_k{k}{suffix}.parquet"
        pd.concat(outs[t], ignore_index=True).to_parquet(out, index=False)
        print(f"-> {out.name}")
    print(f"xong trong {time.time() - t0:.0f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, help="ngày tạo token được chấm, bắt đầu")
    ap.add_argument("--end", required=True)
    ap.add_argument("--k", type=int, default=2, help="số bước lan (1 = gộp tay kết cục của ví)")
    ap.add_argument("--alpha", type=float, default=0.5, help="hệ số restart về seed")
    ap.add_argument("--window-days", type=float, default=7)
    ap.add_argument("--step-hours", type=float, default=1)
    ap.add_argument("--hub-max", type=int, default=2000, help="bỏ ví có độ lớn hơn ngưỡng này")
    ap.add_argument("--checkpoints", type=int, nargs="+", default=CHECKPOINTS)
    ap.add_argument("--suffix", default="", help="hậu tố tên file, dùng khi thử nhiều tham số")
    ap.add_argument("--shuffle-seeds", type=int, metavar="SEED",
                    help="kiểm tra rò rỉ: xáo trộn kết cục hạt giống giữa các token cùng ngày")
    ap.add_argument("--t0", choices=["creator", "second"], default="creator",
                    help="mốc 0: chỉ ví tạo (pilot_v2) hay mọi ví giao dịch trong giây tạo (pilot_v3)")
    ap.add_argument("--half-days", type=float, help="A3: nửa đời trọng số cạnh theo tuổi (ngày); bỏ trống = không suy giảm")
    ap.add_argument("--fund-days", type=float, default=0,
                    help="B1: thêm cạnh dòng tiền (lệnh chuyển với ví tạo trong N ngày trước lúc tạo); 0 = tắt")
    ap.add_argument("--no-creator", action="store_true", help="ablation: bỏ cạnh ví tạo (chỉ cạnh người mua/bán)")
    ap.add_argument("--rep", action="store_true", help="B2: thêm đặc trưng lịch sử ví dạng đếm, tuổi, tỉ lệ làm trơn")
    ap.add_argument("--roles", action="store_true", help="A1: thêm điểm gộp riêng cho sniper và người mua muộn")
    a = ap.parse_args()
    run(a.start, a.end, a.k, a.alpha, a.window_days, a.step_hours, a.hub_max, a.checkpoints, a.suffix,
        a.shuffle_seeds, a.t0, a.roles, a.half_days, a.fund_days, a.rep, a.no_creator)


if __name__ == "__main__":
    main()
