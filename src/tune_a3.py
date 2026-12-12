"""A3: chọn tham số lan điểm trên val (cửa sổ, ngưỡng hub, suy giảm theo tuổi cạnh, số bước/alpha).

Thiết kế từng trục quanh cấu hình v3 (w7, hub 2000, k=1, không suy giảm), mỗi cấu hình:
  propagate (t0 second, roles) -> GBT seed 0 với tham số GBT cố định lấy từ gbt_graph_k1_v3 -> PR-AUC val.
Lưới chia phần để chạy song song trên hai máy; mỗi phần ghi experiments/a3_grid_{tag}_p{i}.csv
(chạy lại thì bỏ qua cấu hình đã có). Bước --final gộp các phần, thử thêm cấu hình ghép
(tốt nhất của từng trục), chọn cấu hình tốt nhất trên val cho từng mốc, dựng lại đặc trưng của nó
thành graph_feats_{t}s_k1_a3.parquet để chạy `gbt --graph 1 --graph-suffix _a3` với đủ seed.
Tập test không được dùng ở bước nào của file này.

    python -m src.tune_a3 --tag pilot_v3 --part 0 --nparts 2 --start 2026-08-15 --end 2026-08-28 --train ... --val ...
    python -m src.tune_a3 --tag pilot_v3 --final ...
"""
import argparse
import json
import shutil
import time

import pandas as pd

from src.config import CHECKPOINTS, EXPERIMENTS, PROC
from src.graph import propagate
from src.models.gbt import _fit, feature_cols, split
from sklearn.metrics import average_precision_score

BASE = {"window": 7.0, "hub": 2000, "half": 0.0, "k": 1, "alpha": 0.5}
AXES = {"window": [1.0, 2.0, 3.0, 5.0], "hub": [200, 500, 10**9], "half": [0.5, 1.0, 2.0, 4.0],
        "alpha": [0.2, 0.5, 0.8]}  # alpha chỉ có nghĩa khi k=2
MIN_GAIN = 0.002  # chỉ rời cấu hình gốc khi val hơn ít nhất chừng này (1 seed, chênh nhỏ hơn coi là nhiễu)


def name_of(c: dict) -> str:
    return f"w{c['window']:g}_h{c['hub']}_d{c['half']:g}_k{c['k']}_a{c['alpha']:g}"


def grid() -> list[dict]:
    out = [dict(BASE)]
    for ax, vals in AXES.items():
        for v in vals:
            c = dict(BASE, **({"k": 2, "alpha": v} if ax == "alpha" else {ax: v}))
            if c not in out:
                out.append(c)
    return out


def conf(r) -> dict:
    return {k: (int(r[k]) if k in ("hub", "k") else float(r[k])) for k in BASE}


def gbt_params(tag: str) -> dict:
    d = json.loads((EXPERIMENTS / f"gbt_graph_k1_v3_{tag}.json").read_text(encoding="utf-8"))
    return {r["checkpoint_s"]: r["runs"][0]["params"] for r in d["results"]}


def run_config(c: dict, a, params: dict, suffix: str, checkpoints=CHECKPOINTS, keep=False) -> list[dict]:
    t0 = time.time()
    propagate.run(a.start, a.end, c["k"], c["alpha"], c["window"], 1, c["hub"], checkpoints, suffix,
                  t0_mode="second", roles=True, half_days=c["half"] or None)
    rows = []
    for t in checkpoints:
        f = PROC / f"graph_feats_{t}s_k{c['k']}{suffix}.parquet"
        df = pd.read_parquet(PROC / f"features_{t}s.parquet")
        df = df[~df.exclude].merge(pd.read_parquet(f), on="mint", how="inner")
        parts = split(df, {"train": a.train, "val": a.val})
        cols = feature_cols(df)
        m = _fit(parts["train"], cols, params[t], 0)
        ap = average_precision_score(parts["val"].label, m.predict_proba(parts["val"][cols])[:, 1])
        rows.append({**c, "config": name_of(c), "checkpoint_s": t, "val_pr_auc": ap, "n_val": len(parts["val"])})
        print(f"[a3 {name_of(c)} {t}s] val PR-AUC {ap:.4f}", flush=True)
        if not keep:
            f.unlink(missing_ok=True)
    print(f"[a3 {name_of(c)}] xong sau {(time.time() - t0) / 60:.1f} phút", flush=True)
    return rows


def run_part(a) -> None:
    params = gbt_params(a.tag)
    out = EXPERIMENTS / f"a3_grid_{a.tag}_p{a.part}.csv"
    done = set(pd.read_csv(out).config) if out.exists() else set()
    mine = grid()[a.part::a.nparts]
    print(f"phần {a.part}/{a.nparts}: {len(mine)} cấu hình, đã có {len(done & {name_of(c) for c in mine})}", flush=True)
    for c in mine:
        if name_of(c) in done:
            continue
        rows = pd.DataFrame(run_config(c, a, params, f"_a3tmp{a.part}"))
        rows.to_csv(out, mode="a", header=not out.exists(), index=False)


def final(a) -> None:
    params = gbt_params(a.tag)
    files = sorted(EXPERIMENTS.glob(f"a3_grid_{a.tag}_p*.csv"))
    res = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    missing = {name_of(c) for c in grid()} - set(res.config)
    if missing:
        raise SystemExit(f"thiếu kết quả lưới: {sorted(missing)} (đã kéo phần của máy kia về chưa?)")
    # Cấu hình ghép: giá trị tốt nhất của từng trục (trung bình val qua các mốc)
    mean = res.groupby("config").val_pr_auc.mean()
    cfg = {r.config: conf(r) for _, r in res.drop_duplicates("config").iterrows()}
    base_v = mean[name_of(BASE)]
    comb = dict(BASE)
    for ax in ("window", "hub", "half"):
        cands = [n for n, c in cfg.items() if all(c[k] == BASE[k] for k in BASE if k != ax)]
        best = max(cands, key=lambda n: mean[n])
        if mean[best] >= base_v + MIN_GAIN:
            comb[ax] = cfg[best][ax]
    k2 = [n for n, c in cfg.items() if c["k"] == 2]
    if max(mean[n] for n in k2) >= base_v + MIN_GAIN:
        b = max(k2, key=lambda n: mean[n])
        comb["k"], comb["alpha"] = 2, cfg[b]["alpha"]
    out = EXPERIMENTS / f"a3_grid_{a.tag}_p{a.part}.csv"
    if name_of(comb) not in set(res.config):
        rows = pd.DataFrame(run_config(comb, a, params, "_a3tmpc"))
        rows.to_csv(out, mode="a", header=not out.exists(), index=False)
        res = pd.concat([res, rows], ignore_index=True)

    # Chọn theo từng mốc trên val, dựng lại đặc trưng của cấu hình được chọn
    best = res.loc[res.groupby("checkpoint_s").val_pr_auc.idxmax()].set_index("checkpoint_s")
    base_rows = res[res.config == name_of(BASE)].set_index("checkpoint_s")
    keep_base = best.val_pr_auc < base_rows.val_pr_auc.reindex(best.index) + MIN_GAIN
    best = pd.concat([best[~keep_base], base_rows.loc[best.index[keep_base]]]).reset_index()
    for _, g in best.groupby("config"):
        c = conf(g.iloc[0])
        ts = sorted(int(t) for t in g.checkpoint_s)
        propagate.run(a.start, a.end, c["k"], c["alpha"], c["window"], 1, c["hub"], ts, "_a3sel",
                      t0_mode="second", roles=True, half_days=c["half"] or None)
        for t in ts:
            shutil.move(PROC / f"graph_feats_{t}s_k{c['k']}_a3sel.parquet", PROC / f"graph_feats_{t}s_k1_a3.parquet")

    piv = res.pivot_table(index="config", columns="checkpoint_s", values="val_pr_auc")
    piv["trung bình"] = piv.mean(axis=1)
    piv = piv.sort_values("trung bình", ascending=False)
    lines = [f"# A3: chọn tham số lan điểm trên val ({a.tag})", "",
             f"Gốc (v3): `{name_of(BASE)}`. Cấu hình ghép: `{name_of(comb)}`. GBT seed 0, tham số GBT cố định theo "
             "gbt_graph_k1_v3. Tên: w = cửa sổ (ngày), h = ngưỡng hub, d = nửa đời suy giảm (ngày, 0 = không), "
             "k = số bước, a = alpha.", "",
             "| Cấu hình | " + " | ".join(f"{c} s" if c != "trung bình" else c for c in piv.columns) + " |",
             "|---|" + "---|" * len(piv.columns)]
    for n, r in piv.iterrows():
        mark = " (gốc)" if n == name_of(BASE) else (" (ghép)" if n == name_of(comb) else "")
        lines.append(f"| `{n}`{mark} | " + " | ".join(f"{v:.4f}" for v in r.values) + " |")
    lines += ["", f"Chỉ rời cấu hình gốc khi val hơn ≥ {MIN_GAIN} (một seed, chênh nhỏ hơn coi là nhiễu).", "",
              "**Chọn theo từng mốc (val):** " +
              ", ".join(f"{int(r.checkpoint_s)} s → `{r.config}` ({r.val_pr_auc:.4f}, gốc "
                        f"{res[(res.config == name_of(BASE)) & (res.checkpoint_s == r.checkpoint_s)].val_pr_auc.iloc[0]:.4f})"
                        for _, r in best.sort_values("checkpoint_s").iterrows())]
    (EXPERIMENTS / f"a3_grid_{a.tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--train", nargs=2, required=True)
    ap.add_argument("--val", nargs=2, required=True)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--list", action="store_true", help="chỉ in lưới")
    a = ap.parse_args()
    a.train, a.val = tuple(a.train), tuple(a.val)
    if a.list:
        for i, c in enumerate(grid()):
            print(i % a.nparts, name_of(c))
        return
    final(a) if a.final else run_part(a)


if __name__ == "__main__":
    main()
