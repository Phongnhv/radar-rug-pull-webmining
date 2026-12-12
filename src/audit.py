"""Kiểm tra chất lượng dữ liệu và nhãn trên khoảng ngày của preset -> experiments/audit_<tag>.md.

- Tỉ lệ lệnh trùng giữa các file trade (trước khi khử trùng).
- Giờ thiếu dữ liệu: giờ có số token tạo mới hoặc số lệnh < 30% trung vị.
- Thành phần nhãn: sống sót nhờ lên sàn / nhờ còn hoạt động; token không có lệnh nào;
  lên sàn mà ví tạo bỏ >= 50% SOL mua (nghi tự đẩy lên sàn).
- Tỉ lệ ví tạo mới (cold-start) và tỉ lệ sống sót theo từng ngày.

Ví dụ:
    python -m src.audit --start 2026-08-10 --end 2026-08-28 --tag pilot
"""
import argparse
from datetime import datetime, timezone

import duckdb

from src.config import duck, trades_src, EXPERIMENTS, LABEL_HORIZON_S, PROC, TRADES_DIR
from src.data.hf_files import parse_day


def audit(start: str, end: str, tag: str) -> None:
    s, e = int(parse_day(start).timestamp()), int(parse_day(end).timestamp())
    con = duck(duckdb.connect())
    raw = f"read_parquet('{(TRADES_DIR / '*.parquet').as_posix()}')"
    win = f"ts >= {s} AND ts < {e + LABEL_HORIZON_S}"
    L = [f"# Kiểm tra dữ liệu ({tag}): token tạo {start} → {end}", ""]

    n_raw = con.execute(f"SELECT count(*) FROM {raw} WHERE {win}").fetchone()[0]
    n_dd = con.execute(f"SELECT count(*) FROM {trades_src()} WHERE {win}").fetchone()[0]
    L += ["## Lệnh trùng", "",
          f"Lệnh thô: {n_raw:,}. Sau khử trùng: {n_dd:,}. Trùng: {n_raw - n_dd:,} ({(n_raw - n_dd) / max(n_raw, 1):.2%}). "
          "Các bước nhãn, đặc trưng, lan điểm đều đọc bản đã khử trùng.", ""]

    hc = con.execute(f"""
        SELECT created_ts // 3600 AS h, count(*) AS n FROM '{(PROC / "creates.parquet").as_posix()}'
        WHERE created_ts >= {s} AND created_ts < {e} GROUP BY 1""").df()
    ht = con.execute(f"SELECT ts // 3600 AS h, count(*) AS n FROM {trades_src()} WHERE {win} GROUP BY 1").df()
    n_hours = (e - s) // 3600
    L += ["## Giờ thiếu dữ liệu", ""]
    for name, df, total in [("token tạo mới", hc, n_hours), ("lệnh", ht, n_hours + LABEL_HORIZON_S // 3600)]:
        med = df.n.median() if len(df) else 0
        low = df[df.n < 0.3 * med]
        L.append(f"- {name}: có dữ liệu {len(df)}/{total} giờ, trung vị {int(med):,}/giờ, "
                 f"{len(low)} giờ dưới 30% trung vị, {total - len(df)} giờ trống.")
        if len(low):
            L.append("  Giờ thấp: " + ", ".join(
                f"{datetime.fromtimestamp(int(h) * 3600, timezone.utc):%Y-%m-%d %H}h ({int(n)})"
                for h, n in low.sort_values("h").head(15).itertuples(index=False)))
    L.append("")

    tk = (PROC / "tokens.parquet").as_posix()
    r = con.execute(f"""
        SELECT count(*) n, sum(exclude::INT) excl,
               avg(label) FILTER (WHERE NOT exclude) surv,
               avg(grad_24h::INT) FILTER (WHERE NOT exclude) grad,
               avg((label = 1 AND NOT grad_24h)::INT) FILTER (WHERE NOT exclude) surv_active,
               avg((n_trades_24h = 0)::INT) FILTER (WHERE NOT exclude) zero,
               avg(drained_1h::INT) FILTER (WHERE NOT exclude) drained,
               sum((grad_24h AND creator_buy_share_pre_grad >= 0.5)::INT) FILTER (WHERE NOT exclude) self_grad,
               sum(grad_24h::INT) FILTER (WHERE NOT exclude) n_grad
        FROM '{tk}' WHERE created_ts >= {s} AND created_ts < {e}""").fetchone()
    L += ["## Thành phần nhãn", "",
          "| Chỉ số | Giá trị |", "|---|---|",
          f"| Token | {r[0]:,} (bỏ ra {r[1]:,}) |",
          f"| Sống sót | {r[2]:.2%} |",
          f"| — nhờ lên sàn trong 24h | {r[3]:.2%} |",
          f"| — nhờ còn hoạt động giờ 1–24 | {r[4]:.2%} |",
          f"| Rút cạn trong giờ đầu | {r[6]:.2%} |",
          f"| Không có lệnh nào trong 24h (đang tính là rug) | {r[5]:.2%} |",
          f"| Lên sàn mà ví tạo bỏ ≥ 50% SOL mua (nghi tự lên sàn) | {r[7]:,} / {r[8]:,} token lên sàn |", ""]

    fz = (PROC / "features_0s.parquet").as_posix()
    d = con.execute(f"""
        SELECT strftime(to_timestamp(created_ts), '%d/%m') AS day, count(*) n,
               avg(is_new_creator) new_share, avg(label) surv,
               avg(label) FILTER (WHERE is_new_creator = 1) surv_new,
               avg(label) FILTER (WHERE is_new_creator = 0) surv_old
        FROM '{fz}' WHERE NOT exclude AND created_ts >= {s} AND created_ts < {e}
        GROUP BY 1 ORDER BY min(created_ts)""").df()
    L += ["## Theo ngày (ví tạo mới = không tạo token nào trong 5 ngày trước)", "",
          "| Ngày | Token | Ví tạo mới | Sống sót | Sống sót (ví mới) | Sống sót (ví cũ) |",
          "|---|---|---|---|---|---|"]
    for x in d.itertuples(index=False):
        L.append(f"| {x.day} | {x.n:,} | {x.new_share:.1%} | {x.surv:.1%} | {x.surv_new:.1%} | {x.surv_old:.1%} |")
    out = EXPERIMENTS / f"audit_{tag}.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(out.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--tag", default="pilot")
    a = ap.parse_args()
    audit(a.start, a.end, a.tag)


if __name__ == "__main__":
    main()
