"""Baseline GNN trên đồ thị token–token có hướng, không rò rỉ (src/graph/token_graph.py): GraphSAGE và BWGNN.

Viết bằng torch thuần (phép nhân ma trận thưa), không cần PyG/DGL. Huấn luyện toàn đồ thị (full-batch)
trên GPU nếu có (GTX 1650 4 GB là đủ), không thì CPU.
- GraphSAGE (Hamilton 2017): h' = ReLU(W_self h + W_nb · mean_{j->i} h_j), 2 lớp.
- BWGNN (Tang 2022): bộ lọc wavelet Beta bậc d=2 trên L = I − P (P = ma trận kề vào, chuẩn hóa hàng).
  Bản gốc dùng Laplacian đối xứng; ở đây dùng bản có hướng để không lấy thông tin từ token tạo sau.
Mặc định cả hai chỉ dùng đặc trưng (không dùng nhãn) của láng giềng; --label-feats (F2b) thêm nhãn
láng giềng đã biết theo thời gian làm đầu vào (src/models/label_feats.py). Loss BCE có trọng số lớp dương;
dừng sớm theo PR-AUC trên val; ngưỡng MCC chọn trên val như GBT.

Ví dụ:
    python -m src.models.gnn --model sage --tag pilot_v2 --train ... --val ... --test ...
"""
import argparse
import copy
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.special import beta as beta_fn
from sklearn.metrics import average_precision_score

from src.config import CHECKPOINTS, EXPERIMENTS, SPLITS
from src.eval import best_threshold, report
from src.models.graph_common import load_nodes, transform
from src.models.label_feats import label_features, train_prior

HIDDEN, DROPOUT, LR, WD = 64, 0.2, 0.01, 5e-4
MAX_EPOCHS, EVAL_EVERY, PATIENCE = 400, 5, 60


def to_torch_sparse(P, device):
    P = P.tocoo()
    idx = torch.tensor(np.vstack([P.row, P.col]), dtype=torch.long)
    return torch.sparse_coo_tensor(idx, torch.tensor(P.data, dtype=torch.float32), P.shape).coalesce().to(device)


class SAGE(nn.Module):
    def __init__(self, f_in, hidden=HIDDEN, layers=2, dropout=DROPOUT):
        super().__init__()
        dims = [f_in] + [hidden] * layers
        self.self_lin = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.nb_lin = nn.ModuleList(nn.Linear(a, b, bias=False) for a, b in zip(dims[:-1], dims[1:]))
        self.out = nn.Linear(hidden, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, P):
        h = x
        for ls, ln in zip(self.self_lin, self.nb_lin):
            h = self.drop(torch.relu(ls(h) + ln(torch.sparse.mm(P, h))))
        return self.out(h).squeeze(-1)


def beta_thetas(d: int) -> list[list[float]]:
    """Hệ số đa thức (theo lũy thừa của L) của các wavelet Beta (x/2)^i (1 − x/2)^(d−i) / B(i+1, d+1−i)."""
    out = []
    for i in range(d + 1):
        p = np.polynomial.Polynomial([0, 0.5]) ** i * np.polynomial.Polynomial([1, -0.5]) ** (d - i)
        c = p.coef / beta_fn(i + 1, d + 1 - i)
        out.append(list(np.pad(c, (0, d + 1 - len(c)))))
    return out


class BWGNN(nn.Module):
    def __init__(self, f_in, hidden=HIDDEN, d=2, dropout=DROPOUT):
        super().__init__()
        self.thetas = beta_thetas(d)
        self.d = d
        self.enc = nn.Sequential(nn.Linear(f_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.dec = nn.Sequential(nn.Linear(hidden * (d + 1), hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, 1))

    def forward(self, x, P):
        h = self.enc(x)
        powers = [h]
        for _ in range(self.d):  # L^k h, với L h = h − P h
            prev = powers[-1]
            powers.append(prev - torch.sparse.mm(P, prev))
        zs = [sum(th[k] * powers[k] for k in range(self.d + 1)) for th in self.thetas]
        return self.dec(torch.cat(zs, dim=1)).squeeze(-1)


MODELS = {"sage": SAGE, "bwgnn": BWGNN}
DEFAULT = {"hidden": HIDDEN, "lr": LR, "dropout": DROPOUT}
# F4: lưới dò nhẹ trên val (seed 0, một mốc), rồi chạy đủ seed với tham số tốt nhất.
# Bỏ hidden=128: tràn VRAM GTX 1650 4 GB (chậm ~17 lần), và trên val 60 s không hơn 64 (0,5614 so với 0,5626).
TUNE_GRID = [{"hidden": h, "lr": lr, "dropout": d} for h in (64,) for lr in (0.003, 0.01) for d in (0.2, 0.5)]


def train_one(model_name, X, P, y, parts, seed, device, params=DEFAULT):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MODELS[model_name](X.shape[1], hidden=params["hidden"], dropout=params["dropout"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=params["lr"], weight_decay=WD)
    tr = torch.tensor(parts["train"], device=device)
    y_t = torch.tensor(y, dtype=torch.float32, device=device)
    pos = float(y[parts["train"]].mean())
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos, device=device))
    best, best_state, since = -1.0, None, 0
    for ep in range(1, MAX_EPOCHS + 1):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model(X, P)[tr], y_t[tr])
        loss.backward()
        opt.step()
        if ep % EVAL_EVERY == 0:
            model.eval()
            with torch.no_grad():
                s = model(X, P)[parts["val"]].float().cpu().numpy()
            ap = average_precision_score(y[parts["val"]], s)
            if ap > best:
                best, best_state, since = ap, copy.deepcopy(model.state_dict()), 0
            else:
                since += EVAL_EVERY
            if since >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        score = torch.sigmoid(model(X, P)).float().cpu().numpy()
    return score, best, ep


def prepare(t, splits, device, use_labels):
    df, cols, P_sp, A, parts = load_nodes(t, splits)
    X_raw = df[cols].to_numpy(dtype=np.float64, na_value=np.nan)
    if use_labels:
        L = label_features(A, df.mint.to_numpy(), train_prior(df, parts))
        X_raw = np.hstack([X_raw, L.to_numpy(dtype=np.float64)])
        cols = cols + list(L.columns)
    X = torch.tensor(transform(X_raw, parts["train"]), device=device)
    return df, cols, X, to_torch_sparse(P_sp, device), parts


def tune(model_name, t, splits, device, use_labels) -> tuple[dict, list]:
    """F4: chọn tham số trên val với seed 0 ở mốc t."""
    df, _, X, P, parts = prepare(t, splits, device, use_labels)
    y = df.label.fillna(0).astype(int).to_numpy()
    rows = []
    for pr in TUNE_GRID:
        t0 = time.time()
        _, ap_val, ep = train_one(model_name, X, P, y, parts, 0, device, pr)
        rows.append({**pr, "val_pr_auc": float(ap_val), "epochs": ep})
        print(f"[tune {model_name} {t}s] {pr} val PR-AUC {ap_val:.4f} ({ep} epoch, {time.time() - t0:.0f}s)", flush=True)
    best = max(rows, key=lambda r: r["val_pr_auc"])
    return {k: best[k] for k in DEFAULT}, rows


def run_checkpoint(model_name, t, splits, seeds, preds_name, device, use_labels=False, params=DEFAULT) -> dict:
    t0 = time.time()
    # F2b (label trick, use_labels): thêm nhãn láng giềng đã biết trước đầu giờ tạo làm đầu vào
    df, cols, X, P, parts = prepare(t, splits, device, use_labels)
    y = df.label.fillna(0).astype(int).to_numpy()
    sub = {k: df.iloc[v][["mint", "created_ts", "label", "is_new_creator"]].reset_index(drop=True)
           for k, v in parts.items()}
    for k in sub:
        sub[k]["label"] = sub[k]["label"].astype(int)
    runs = []
    for seed in seeds:
        score, ap_val, ep = train_one(model_name, X, P, y, parts, seed, device, params)
        for k in ("val", "test"):
            sub[k]["score"] = score[parts[k]]
            sub[k][f"score_s{seed}"] = sub[k]["score"]
        thr = best_threshold(sub["val"].label.values, sub["val"].score.values)
        runs.append({"seed": seed, "params": {**params, "epochs": ep}, "thr": thr,
                     "val": report(sub["val"], "score", thr), "test": report(sub["test"], "score", thr)})
        print(f"[{model_name} {t}s seed {seed}] val PR-AUC {ap_val:.3f}, test PR-AUC "
              f"{runs[-1]['test']['all']['pr_auc']:.3f}, {ep} epoch ({time.time() - t0:.0f}s)", flush=True)

    def agg(g, k):
        v = [r["test"][g][k] for r in runs]
        return float(np.mean(v)), float(np.std(v))
    summary = {g: {k: agg(g, k) for k in ("pr_auc", "mcc")} for g in ("all", "cold_start")}
    keep = ["mint", "created_ts", "label", "is_new_creator"] + [f"score_s{x}" for x in seeds]
    d = EXPERIMENTS / "preds"
    d.mkdir(parents=True, exist_ok=True)
    pd.concat([sub[k][keep].assign(split=k) for k in ("val", "test")], ignore_index=True) \
        .to_parquet(d / f"{preds_name}_{t}s.parquet", index=False)
    sizes = {k: {"n": len(v), "pos_rate": float(v.label.mean()) if len(v) else None,
                 "new_creator_share": float(v.is_new_creator.mean()) if len(v) else None} for k, v in sub.items()}
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"checkpoint_s": t, "features": cols, "sizes": sizes, "test_summary": summary, "runs": runs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--checkpoints", type=int, nargs="+", default=CHECKPOINTS)
    for k in ("train", "val", "test"):
        ap.add_argument(f"--{k}", nargs=2, metavar=("START", "END"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--tag", default="main")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--label-feats", action="store_true",
                    help="F2b: thêm nhãn láng giềng đã biết làm đầu vào (label trick); tên kết quả thêm _lbl")
    ap.add_argument("--tune", type=int, metavar="T", help="F4: dò tham số trên val ở mốc T (seed 0) rồi chạy đủ seed; tên thêm _tuned")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    print(f"thiết bị: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""),
          flush=True)
    splits = {k: tuple(getattr(a, k)) if getattr(a, k) else SPLITS[k] for k in ("train", "val", "test")}
    name = f"gnn_{a.model}" + ("_lbl" if a.label_feats else "") + ("_tuned" if a.tune is not None else "")
    params, grid = DEFAULT, None
    if a.tune is not None:
        params, grid = tune(a.model, a.tune, splits, device, a.label_feats)
        print(f"F4: chọn {params}", flush=True)
    results = [run_checkpoint(a.model, t, splits, a.seeds, f"{name}_{a.tag}", device, a.label_feats, params)
               for t in a.checkpoints]
    out = EXPERIMENTS / f"{name}_{a.tag}.json"
    out.write_text(json.dumps({"splits": splits, "params": params, "tune_grid": grid, "results": results},
                              indent=2, ensure_ascii=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
