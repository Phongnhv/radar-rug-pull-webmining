"""Chạy toàn bộ thí nghiệm liên tục, tự chạy tiếp từ bước dở dang nếu bị ngắt.

Các bước (mỗi bước chạy trong một tiến trình riêng để giải phóng RAM sau khi xong):
  1. data      : lấy dữ liệu từ HF (file trade nào đã có thì bỏ qua)
  2. labels    : nhãn và thời điểm kết cục
  3. features  : đặc trưng baseline ở 4 mốc
  4. graph_k1  : lan điểm 1 bước
  5. graph_k2  : lan điểm 2 bước
  6. gbt_base  : GBT không đồ thị (cùng tập token với bản có đồ thị)
  7. gbt_k1    : GBT + lan điểm k=1
  8. gbt_k2    : GBT + lan điểm k=2
  (audit, evaluate: kiểm tra dữ liệu; khoảng tin cậy bootstrap của mức tăng)
  token_graph, xgb_graph, gnn_sage, gnn_bwgnn, evaluate_sota: baseline SOTA trên đồ thị
     token–token không rò rỉ (GNN cần torch, có GPU thì nhanh hơn)
  explore   : khám phá dữ liệu E1–E9 (experiments/explore_<tag>.md)
  f1_labelprop, f2a_cs, f2b_xgb, evaluate_fair: baseline biết dùng nhãn láng giềng (CPU)
  f2b_sage, f2b_bwgnn, evaluate_f2b_gnn: GNN có nhãn láng giềng làm đầu vào (GPU)
  summary   : bảng kết quả experiments/summary_<tag>.md
  push      : commit kết quả (experiments/) và đẩy lên GitHub

Bước đã xong được đánh dấu trong data/run_state/. Chạy lại cùng lệnh để tiếp tục.

Ví dụ:
    python -m src.run_all                    # tập pilot (mặc định)
    python -m src.run_all --preset full      # cả 60 ngày
    python -m src.run_all --from graph_k1    # chạy lại từ bước lan điểm
    python -m src.run_all --only summary push
"""
import argparse
import json
import subprocess
import sys
import time

from src.config import DATA, EXPERIMENTS, PILOT, ROOT, SPLITS

# data_start: lấy thêm vài ngày trước train để có lịch sử ví tạo
PRESETS = {"pilot": PILOT, "full": {"data_start": "2026-08-10", "splits": SPLITS}}
STATE = DATA / "run_state"


SOTA = ["xgb_graph", "gnn_sage", "gnn_bwgnn"]
FAIR_CPU = ["label_prop", "correct_smooth", "xgb_graph_lbl"]
FAIR_GPU = ["gnn_sage_lbl", "gnn_bwgnn_lbl"]


def steps(preset: str, tag: str, seeds: list[str]) -> list[tuple[str, list[str]]]:
    cfg = PRESETS[preset]
    sp = cfg["splits"]
    data_start, data_end, score_start = cfg["data_start"], sp["test"][1], sp["train"][0]
    py = [sys.executable, "-u", "-m"]
    g = ["--start", score_start, "--end", data_end, "--window-days", "7"]
    s = ["--seeds", *seeds, "--tag", tag,
         "--train", *sp["train"], "--val", *sp["val"], "--test", *sp["test"]]
    a3 = ["--start", score_start, "--end", data_end, "--train", *sp["train"], "--val", *sp["val"]]
    return [
        ("data", py + ["src.data.build_tables", "--start", data_start, "--end", data_end]),
        ("labels", py + ["src.data.labels", "--start", data_start, "--end", data_end]),
        ("features", py + ["src.features.baseline_features"]),
        ("audit", py + ["src.audit", "--start", score_start, "--end", data_end, "--tag", tag]),
        ("graph_k1", py + ["src.graph.propagate", "--k", "1", *g]),
        ("graph_k2", py + ["src.graph.propagate", "--k", "2", *g]),
        ("gbt_base", py + ["src.models.gbt", "--restrict", "1", *s]),
        ("gbt_k1", py + ["src.models.gbt", "--graph", "1", *s]),
        ("gbt_k2", py + ["src.models.gbt", "--graph", "2", *s]),
        ("evaluate", py + ["src.evaluate", "--tag", tag]),
        # Baseline SOTA (đồ thị token–token không rò rỉ)
        ("token_graph", py + ["src.graph.token_graph"]),
        ("xgb_graph", py + ["src.models.xgb_graph", *s]),
        ("gnn_sage", py + ["src.models.gnn", "--model", "sage", *s]),
        ("gnn_bwgnn", py + ["src.models.gnn", "--model", "bwgnn", *s]),
        ("evaluate_sota", py + ["src.evaluate", "--tag", tag, "--suffix", "_sota", "--B", "300", "--pairs",
                                *[f"{m}:gbt_baseline" for m in SOTA],
                                *[f"gbt_graph_k1:{m}" for m in SOTA]]),
        # F3: kiểm tra rò rỉ bằng kết cục hạt giống bị xáo trộn
        ("f3_graph", py + ["src.graph.propagate", "--k", "1", *g, "--shuffle-seeds", "0", "--suffix", "_shuf"]),
        ("f3_gbt", py + ["src.models.gbt", "--graph", "1", "--graph-suffix", "_shuf", *s]),
        ("f3_eval", py + ["src.evaluate", "--tag", tag, "--suffix", "_f3", "--pairs",
                          "gbt_graph_k1_shuf:gbt_baseline", "gbt_graph_k1:gbt_graph_k1_shuf"]),
        # Khám phá dữ liệu và baseline biết dùng nhãn láng giềng (F1, F2a, F2b)
        ("explore", py + ["src.explore", "--tag", tag]),
        ("f1_labelprop", py + ["src.models.label_prop", *s]),
        ("f2a_cs", py + ["src.models.correct_smooth", *s]),
        ("f2b_xgb", py + ["src.models.xgb_graph", "--label-feats", *s]),
        ("evaluate_fair", py + ["src.evaluate", "--tag", tag, "--suffix", "_fair", "--B", "300", "--pairs",
                                *[f"gbt_graph_k1:{m}" for m in FAIR_CPU],
                                "correct_smooth:gbt_baseline", "xgb_graph_lbl:xgb_graph"]),
        ("f2b_sage", py + ["src.models.gnn", "--model", "sage", "--label-feats", *s]),
        ("f2b_bwgnn", py + ["src.models.gnn", "--model", "bwgnn", "--label-feats", *s]),
        ("evaluate_f2b_gnn", py + ["src.evaluate", "--tag", tag, "--suffix", "_f2b_gnn", "--B", "300", "--pairs",
                                   *[f"gbt_graph_k1:{m}" for m in FAIR_GPU],
                                   "gnn_sage_lbl:gnn_sage", "gnn_bwgnn_lbl:gnn_bwgnn"]),
        # pilot_v3 (đợt 3): mốc 0 gồm mọi lệnh trong giây tạo (khớp đồ thị token–token), A4 bundle, A1 phân vai
        # sniper, A5 nhóm người mua lặp lại. Chạy với --tag pilot_v3; ghi đè features_*.parquet bằng bản v3.
        ("features_v3", py + ["src.features.baseline_features", "--t0", "second", "--bundle"]),
        ("graph_k1_v3", py + ["src.graph.propagate", "--k", "1", *g, "--t0", "second", "--roles", "--suffix", "_v3"]),
        ("group_feats", py + ["src.features.group_feats", "--start", score_start, "--end", data_end]),
        ("gbt_k1_v3", py + ["src.models.gbt", "--graph", "1", "--graph-suffix", "_v3", *s]),
        ("gbt_k1_v3_grp", py + ["src.models.gbt", "--graph", "1", "--graph-suffix", "_v3", "--extra", "group", *s]),
        ("gbt_base_grp", py + ["src.models.gbt", "--restrict", "1", "--extra", "group", *s]),
        ("evaluate_v3", py + ["src.evaluate", "--tag", tag, "--suffix", "_v3", "--B", "300", "--pairs",
                              "gbt_graph_k1_v3:gbt_baseline", "gbt_graph_k1_v3_grp:gbt_graph_k1_v3",
                              "gbt_graph_k1_v3_grp:gbt_baseline_grp", "gbt_baseline_grp:gbt_baseline",
                              *[f"gbt_graph_k1_v3_grp:{m}" for m in ["xgb_graph", "xgb_graph_lbl", "correct_smooth"]]]),
        # Đợt 4: A3 chọn tham số lan điểm trên val (chạy với --tag pilot_v3, cần features_v3).
        # a3_p0 trên Acer, a3_p1 trên Lenovo song song; a3_final sau khi đã kéo cả hai CSV về.
        *[(f"a3_p{i}", py + ["src.tune_a3", "--tag", tag, "--part", str(i), "--nparts", "2", *a3]) for i in (0, 1)],
        ("a3_final", py + ["src.tune_a3", "--tag", tag, "--final", *a3]),
        ("gbt_k1_a3", py + ["src.models.gbt", "--graph", "1", "--graph-suffix", "_a3", *s]),
        ("evaluate_a3", py + ["src.evaluate", "--tag", tag, "--suffix", "_a3", "--B", "300", "--pairs",
                              "gbt_graph_k1_a3:gbt_graph_k1_v3", "gbt_graph_k1_a3:gbt_baseline",
                              *[f"gbt_graph_k1_a3:{m}" for m in ["xgb_graph", "xgb_graph_lbl", "correct_smooth"]]]),
        # B1: cạnh dòng tiền từ bảng transfer của HF (có từ 15/8). Chạy với --tag pilot_v3 (cần features_v3).
        ("b1_transfers", py + ["src.data.transfers", "--start", score_start, "--end", data_end, "--tag", tag]),
        ("graph_k1_b1", py + ["src.graph.propagate", "--k", "1", *g, "--t0", "second", "--roles",
                              "--fund-days", "3", "--suffix", "_b1"]),
        ("gbt_k1_b1", py + ["src.models.gbt", "--graph", "1", "--graph-suffix", "_b1", *s]),
        ("evaluate_b1", py + ["src.evaluate", "--tag", tag, "--suffix", "_b1", "--B", "300", "--pairs",
                              "gbt_graph_k1_b1:gbt_graph_k1_v3", "gbt_graph_k1_b1:gbt_baseline",
                              "gbt_graph_k1_b1:xgb_graph_lbl"]),
        # B2: lịch sử ví dạng đếm/tuổi/tỉ lệ làm trơn (GBT tự học kết hợp), kèm kiểm tra rò rỉ kết cục xáo trộn.
        ("graph_k1_b2", py + ["src.graph.propagate", "--k", "1", *g, "--t0", "second", "--roles", "--rep",
                              "--suffix", "_b2"]),
        ("gbt_k1_b2", py + ["src.models.gbt", "--graph", "1", "--graph-suffix", "_b2", *s]),
        ("graph_k1_b2_shuf", py + ["src.graph.propagate", "--k", "1", *g, "--t0", "second", "--roles", "--rep",
                                   "--shuffle-seeds", "0", "--suffix", "_b2shuf"]),
        ("gbt_k1_b2_shuf", py + ["src.models.gbt", "--graph", "1", "--graph-suffix", "_b2shuf", *s]),
        ("evaluate_b2", py + ["src.evaluate", "--tag", tag, "--suffix", "_b2", "--B", "300", "--pairs",
                              "gbt_graph_k1_b2:gbt_graph_k1_v3", "gbt_graph_k1_b2:gbt_baseline",
                              "gbt_graph_k1_b2:xgb_graph_lbl", "gbt_graph_k1_b2shuf:gbt_baseline",
                              "gbt_graph_k1_b2:gbt_graph_k1_b2shuf"]),
        # Đợt 8 (ablation, mục 4 ROADMAP), so với bản đầy đủ gbt_graph_k1_v3. Chạy với --tag pilot_v3.
        *[(f"abl_{n}", py + ["src.models.gbt", "--graph", "1", "--graph-suffix", "_v3", "--drop", rx,
                              "--name", f"abl_{n}", *s])
          for n, rx in [("nogood", "good"), ("nobad", "bad"), ("noroles", "^g_(snp|late)_"),
                        ("nobundle", "^(n_slot_other|slot_other_sol|dev_buy_slot)$")]],
        ("graph_k1_v3hub", py + ["src.graph.propagate", "--k", "1", *g, "--t0", "second", "--roles",
                                 "--hub-max", "1000000000", "--suffix", "_v3hub"]),
        ("gbt_k1_v3hub", py + ["src.models.gbt", "--graph", "1", "--graph-suffix", "_v3hub", *s]),
        ("graph_k1_v3nocr", py + ["src.graph.propagate", "--k", "1", *g, "--t0", "second", "--roles",
                                  "--no-creator", "--suffix", "_v3nocr"]),
        ("gbt_k1_v3nocr", py + ["src.models.gbt", "--graph", "1", "--graph-suffix", "_v3nocr", *s]),
        *[step for k in (2, 3) for step in [
            (f"graph_k{k}_v3", py + ["src.graph.propagate", "--k", str(k), *g, "--t0", "second", "--roles",
                                     "--suffix", "_v3"]),
            (f"gbt_k{k}_v3", py + ["src.models.gbt", "--graph", str(k), "--graph-suffix", "_v3", *s])]],
        ("evaluate_abl", py + ["src.evaluate", "--tag", tag, "--suffix", "_abl", "--B", "300", "--pairs",
                               *[f"gbt_graph_k1_v3:{m}" for m in
                                 ["gbt_baseline", "abl_nogood", "abl_nobad", "abl_noroles", "abl_nobundle",
                                  "gbt_graph_k1_v3hub", "gbt_graph_k1_v3nocr", "gbt_graph_k2_v3", "gbt_graph_k3_v3"]]]),
        # Đợt 9 (C1): độ giống tên token với token đã biết kết cục trong 24 giờ trước
        ("name_sim", py + ["src.features.name_sim", "--start", score_start, "--end", data_end]),
        ("gbt_k1_v3_name", py + ["src.models.gbt", "--graph", "1", "--graph-suffix", "_v3", "--extra", "name", *s]),
        ("gbt_base_name", py + ["src.models.gbt", "--restrict", "1", "--extra", "name", *s]),
        ("evaluate_c1", py + ["src.evaluate", "--tag", tag, "--suffix", "_c1", "--B", "300", "--pairs",
                              "gbt_graph_k1_v3_name:gbt_graph_k1_v3", "gbt_baseline_name:gbt_baseline",
                              "gbt_graph_k1_v3_name:gbt_baseline_name"]),
        # Đợt 10 (C2, C3): GRU trên chuỗi lệnh sớm; stacking học trên val
        ("gru_seq", py + ["src.models.seq_gru", *s]),
        ("stack", py + ["src.models.stack", "--tag", tag, "--name", "stack", "--base", "gbt_graph_k1_v3", "gru_seq"]),
        ("stack_all", py + ["src.models.stack", "--tag", tag, "--name", "stack_all", "--base",
                            "gbt_graph_k1_v3_name", "gru_seq", "xgb_graph_lbl"]),
        ("evaluate_c23", py + ["src.evaluate", "--tag", tag, "--suffix", "_c23", "--B", "300", "--pairs",
                               "gbt_graph_k1_v3:gru_seq", "stack:gbt_graph_k1_v3", "stack_all:gbt_graph_k1_v3",
                               "stack_all:xgb_graph_lbl"]),
        # Đợt 11 (F4): dò nhẹ tham số GNN có nhãn láng giềng trên val (mốc 60 s), rồi chạy đủ seed
        *[(f"f4_{m}", py + ["src.models.gnn", "--model", m, "--label-feats", "--tune", "60", *s])
          for m in ("sage", "bwgnn")],
        ("evaluate_f4", py + ["src.evaluate", "--tag", tag, "--suffix", "_f4", "--B", "300", "--pairs",
                              "gbt_graph_k1_v3:gnn_sage_lbl_tuned", "gbt_graph_k1_v3:gnn_bwgnn_lbl_tuned"]),
        ("summary", py + ["src.run_all", "--write-summary", "--tag", tag]),
        ("push", ["git", "-C", str(ROOT), "status", "--short"]),  # thay bằng push() bên dưới
    ]


def push(tag: str, paths: list[str] | None = None) -> None:
    """paths: chỉ commit các đường dẫn/glob này (máy phụ chỉ đẩy kết quả của mình); mặc định experiments/."""
    def git(*a):
        return subprocess.run(["git", "-C", str(ROOT), *a], check=True)
    git("pull", "--rebase", "--autostash")
    if paths:
        for pat in paths:
            for f in sorted(ROOT.glob(pat)):
                git("add", str(f.relative_to(ROOT)))
    else:
        git("add", "experiments")
    if subprocess.run(["git", "-C", str(ROOT), "diff", "--cached", "--quiet"]).returncode == 0:
        print("không có kết quả mới để commit")
        return
    git("commit", "-m", f"Kết quả thí nghiệm ({tag})",
        "-m", "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>")
    git("push")


def write_summary(tag: str) -> None:
    rows, splits = [], SPLITS
    for name, label in [("gbt_baseline", "GBT (không đồ thị)"), ("gbt_graph_k1", "GBT + lan điểm k=1 (bài)"),
                        ("gbt_graph_k2", "GBT + lan điểm k=2 (bài)"), ("xgb_graph", "XGB-Graph"),
                        ("gnn_sage", "GraphSAGE"), ("gnn_bwgnn", "BWGNN"),
                        ("gbt_graph_k1_shuf", "Kiểm tra rò rỉ: lan điểm k=1 với kết cục xáo trộn"),
                        ("label_prop", "F1: label propagation"), ("correct_smooth", "F2a: Correct & Smooth trên GBT"),
                        ("xgb_graph_lbl", "F2b: XGB-Graph + nhãn láng giềng"),
                        ("gnn_sage_lbl", "F2b: GraphSAGE + nhãn láng giềng"),
                        ("gnn_bwgnn_lbl", "F2b: BWGNN + nhãn láng giềng"),
                        ("gbt_graph_k1_v3", "v3: lan điểm k=1 + mốc 0 đủ giây tạo + phân vai sniper (A1) + bundle (A4)"),
                        ("gbt_graph_k1_v3_grp", "v3 + nhóm người mua lặp lại (A5)"),
                        ("gbt_baseline_grp", "GBT + nhóm người mua lặp lại (A5), không lan điểm"),
                        ("gbt_graph_k1_a3", "v3 + tham số lan điểm chọn trên val (A3)"),
                        ("gbt_graph_k1_b1", "v3 + cạnh dòng tiền (B1)"),
                        ("gbt_graph_k1_b2", "v3 + lịch sử ví học được (B2)"),
                        ("gbt_graph_k1_b2shuf", "Kiểm tra rò rỉ: B2 với kết cục xáo trộn"),
                        ("abl_nogood", "Ablation: bỏ điểm tốt (chỉ BadRank)"),
                        ("abl_nobad", "Ablation: bỏ điểm xấu (chỉ TrustRank)"),
                        ("abl_noroles", "Ablation: bỏ phân vai sniper (A1)"),
                        ("abl_nobundle", "Ablation: bỏ đặc trưng bundle (A4)"),
                        ("gbt_graph_k1_v3hub", "Ablation: giữ ví hub"),
                        ("gbt_graph_k1_v3nocr", "Ablation: bỏ cạnh ví tạo"),
                        ("gbt_graph_k2_v3", "Ablation: lan 2 bước"), ("gbt_graph_k3_v3", "Ablation: lan 3 bước"),
                        ("gbt_graph_k1_v3_name", "v3 + độ giống tên (C1)"),
                        ("gbt_baseline_name", "GBT + độ giống tên (C1), không lan điểm"),
                        ("gru_seq", "C2: GRU trên chuỗi lệnh sớm"),
                        ("stack", "C3: stacking lan điểm + GRU"),
                        ("stack_all", "C3: stacking lan điểm + tên + GRU + XGB-Graph có nhãn"),
                        ("gnn_sage_lbl_tuned", "F4: GraphSAGE + nhãn láng giềng, tham số dò trên val"),
                        ("gnn_bwgnn_lbl_tuned", "F4: BWGNN + nhãn láng giềng, tham số dò trên val")]:
        f = EXPERIMENTS / f"{name}_{tag}.json"
        if not f.exists():
            continue
        js = json.loads(f.read_text(encoding="utf-8"))
        splits = js["splits"]
        for r in js["results"]:
            s = r["test_summary"]
            rows.append((r["checkpoint_s"], label, s, r["sizes"]["test"]))
    rows.sort(key=lambda x: (x[0], x[1]))
    fm = lambda v: f"{v[0]:.3f} ± {v[1]:.3f}"
    lines = [f"# Kết quả ({tag})", "",
             f"Chia dữ liệu: train {splits['train']}, val {splits['val']}, test {splits['test']}. "
             "Trung bình ± độ lệch qua các seed. Cold = ví tạo không tạo token nào trong 5 ngày trước đó.", "",
             "| Mốc | Mô hình | PR-AUC | MCC | PR-AUC (cold) | MCC (cold) | n test | tỉ lệ dương |",
             "|---|---|---|---|---|---|---|---|"]
    for t, label, s, sz in rows:
        lines.append(f"| {t} s | {label} | {fm(s['all']['pr_auc'])} | {fm(s['all']['mcc'])} | "
                     f"{fm(s['cold_start']['pr_auc'])} | {fm(s['cold_start']['mcc'])} | {sz['n']:,} | "
                     f"{sz['pos_rate']:.3f} |")
    out = EXPERIMENTS / f"summary_{tag}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=list(PRESETS), default="pilot",
                    help="pilot (mặc định, 18 ngày) hoặc full (60 ngày)")
    ap.add_argument("--tag", help="tên kết quả, mặc định = preset")
    ap.add_argument("--seeds", nargs="+", default=["0", "1", "2"])
    ap.add_argument("--from", dest="start_from", help="chạy lại từ bước này (bỏ dấu đã xong của các bước sau)")
    ap.add_argument("--only", nargs="+", help="chỉ chạy các bước này")
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--push-paths", nargs="+", help="bước push chỉ commit các glob này (vd trên Lenovo)")
    ap.add_argument("--write-summary", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    a.tag = a.tag or a.preset
    if a.write_summary:
        write_summary(a.tag)
        return

    STATE.mkdir(parents=True, exist_ok=True)
    plan = steps(a.preset, a.tag, a.seeds)
    names = [n for n, _ in plan]
    if a.start_from:
        for n in names[names.index(a.start_from):]:
            (STATE / f"{n}_{a.tag}.done").unlink(missing_ok=True)

    if a.only:  # chạy đúng thứ tự gõ trong --only (trước đây theo thứ tự khai báo, dễ chạy sai thứ tự)
        unknown = set(a.only) - set(names)
        if unknown:
            sys.exit(f"bước không tồn tại: {sorted(unknown)}")
        plan = [next(p for p in plan if p[0] == n) for n in a.only]
    t_all = time.time()
    for name, cmd in plan:
        done = STATE / f"{name}_{a.tag}.done"
        if a.only and name not in a.only:
            continue
        if done.exists() and not a.only:
            print(f"[{name}] đã xong, bỏ qua", flush=True)
            continue
        print(f"\n===== [{name}] bắt đầu {time.strftime('%H:%M:%S')} =====", flush=True)
        t0 = time.time()
        for attempt in range(1, a.retries + 1):
            try:
                if name == "push":
                    push(a.tag, a.push_paths)
                else:
                    subprocess.run(cmd, cwd=ROOT, check=True)
                break
            except subprocess.CalledProcessError as err:
                print(f"[{name}] lỗi (lần {attempt}/{a.retries}): {err}", flush=True)
                if attempt == a.retries:
                    print(f"[{name}] DỪNG. Sửa lỗi rồi chạy lại cùng lệnh để tiếp tục.", flush=True)
                    sys.exit(1)
                time.sleep(30 * attempt)
        done.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
        print(f"===== [{name}] xong sau {(time.time() - t0) / 60:.1f} phút =====", flush=True)
    print(f"\nTOÀN BỘ XONG sau {(time.time() - t_all) / 60:.1f} phút", flush=True)


if __name__ == "__main__":
    main()
