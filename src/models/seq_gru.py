"""C2: GRU trên chuỗi lệnh sớm của token (đến mốc t), chấm trực tiếp xác suất sống sót.

Mỗi token: tối đa SEQ_L lệnh đầu tiên có offset ≤ t, mỗi lệnh gồm [offset/(t+1), mua?, log(1+SOL),
log(1+SOL trong curve), ví tạo?, log(1+khoảng cách tới lệnh trước)], cộng đặc trưng tĩnh
[log(1+số lệnh đến t), log(1+số ví đến t), có lệnh?] để mô hình biết chuỗi bị cắt. Huấn luyện trên train,
dừng sớm theo PR-AUC val, ngưỡng MCC chọn trên val, 3 seed. Cùng tập token với GBT (bỏ token exclude).
Điểm lưu ở experiments/preds/gru_seq_{tag}_{t}s.parquet để evaluate/stacking (C3) dùng.

    python -m src.models.seq_gru --tag pilot_v3 --train ... --val ... --test ...
"""
import argparse
import json
import time

import duckdb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score

from src.config import CHECKPOINTS, EXPERIMENTS, PROC, SPLITS, TRADES_DIR, duck
from src.models.gbt import split
from src.models.graph_common import finish

SEQ_L, N_F, N_S = 48, 6, 3
HIDDEN, LR, BATCH, MAX_EP, PATIENCE = 64, 1e-3, 2048, 20, 3


def load_seq(t: int, splits: dict):
    df = pd.read_parquet(PROC / f"features_{t}s.parquet", columns=["mint", "created_ts", "label", "is_new_creator",
                                                                   "exclude"])
    df = df[~df.exclude].drop(columns="exclude")
    parts_df = split(df, splits)
    df = pd.concat([parts_df[k].assign(_split=k) for k in ("train", "val", "test")], ignore_index=True)
    con = duck(duckdb.connect())
    con.register("tk", df[["mint"]])
    trades = (TRADES_DIR / "*.parquet").as_posix()
    tokens = (PROC / "tokens.parquet").as_posix()
    tr = con.execute(f"""
        SELECT t.mint, t.offset_s, t.is_buy::INT AS is_buy, t.sol, t.real_sol, (t.wallet = k.creator)::INT AS is_cr,
               t.ts, row_number() OVER (PARTITION BY t.mint ORDER BY t.ts, t.slot, t.tx_index) AS r,
               count(*) OVER (PARTITION BY t.mint) AS n_tr
        FROM read_parquet('{trades}') t JOIN tk USING (mint) JOIN read_parquet('{tokens}') k USING (mint)
        WHERE t.offset_s <= {t}
        QUALIFY r <= {SEQ_L}
    """).df()
    nw = con.execute(f"""SELECT t.mint, count(DISTINCT t.wallet) AS n_w FROM read_parquet('{trades}') t
                         JOIN tk USING (mint) WHERE t.offset_s <= {t} GROUP BY 1""").df()
    con.close()
    idx = pd.Series(np.arange(len(df)), index=df.mint)
    tr = tr.sort_values(["mint", "r"])
    i, j = idx[tr.mint].to_numpy(), tr.r.to_numpy() - 1
    gap = tr.groupby("mint").offset_s.diff().fillna(0).clip(lower=0).to_numpy()
    X = np.zeros((len(df), SEQ_L, N_F), dtype=np.float32)
    X[i, j] = np.stack([tr.offset_s / (t + 1), tr.is_buy, np.log1p(tr.sol.fillna(0).clip(lower=0)),
                        np.log1p(tr.real_sol.fillna(0).clip(lower=0)), tr.is_cr, np.log1p(gap)], axis=1)
    lengths = np.ones(len(df), dtype=np.int64)
    lengths[i] = np.maximum(lengths[i], j + 1)
    S = np.zeros((len(df), N_S), dtype=np.float32)
    first = tr.drop_duplicates("mint")
    S[idx[first.mint].to_numpy(), 0] = np.log1p(first.n_tr.to_numpy())
    S[idx[nw.mint].to_numpy(), 1] = np.log1p(nw.n_w.to_numpy())
    S[idx[first.mint].to_numpy(), 2] = 1
    parts = {k: np.where(df._split.to_numpy() == k)[0] for k in ("train", "val", "test")}
    return df.drop(columns="_split"), X, lengths, S, parts


class GRUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(N_F, HIDDEN, batch_first=True)
        self.head = nn.Sequential(nn.Linear(HIDDEN + N_S, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 1))

    def forward(self, x, lengths, s):
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.gru(packed)
        return self.head(torch.cat([h[-1], s], dim=1)).squeeze(-1)


def predict(model, X, L, S, idx, device):
    model.eval()
    out = []
    with torch.no_grad():
        for b in range(0, len(idx), BATCH * 4):
            k = idx[b:b + BATCH * 4]
            out.append(torch.sigmoid(model(torch.tensor(X[k], device=device), torch.tensor(L[k]),
                                           torch.tensor(S[k], device=device))).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def train_seed(X, L, S, y, parts, seed, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = GRUNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    pos = float(y[parts["train"]].mean())
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos, device=device))
    best, best_state, since, ep = -1.0, None, 0, 0
    for ep in range(1, MAX_EP + 1):
        model.train()
        order = rng.permutation(parts["train"])
        for b in range(0, len(order), BATCH):
            k = order[b:b + BATCH]
            opt.zero_grad()
            loss = loss_fn(model(torch.tensor(X[k], device=device), torch.tensor(L[k]),
                                 torch.tensor(S[k], device=device)),
                           torch.tensor(y[k], dtype=torch.float32, device=device))
            loss.backward()
            opt.step()
        ap = average_precision_score(y[parts["val"]], predict(model, X, L, S, parts["val"], device))
        if ap > best:
            best, best_state, since = ap, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
        else:
            since += 1
            if since >= PATIENCE:
                break
    model.load_state_dict(best_state)
    score = np.zeros(len(y), dtype=np.float32)
    for k in ("val", "test"):
        score[parts[k]] = predict(model, X, L, S, parts[k], device)
    return score, best, ep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", type=int, nargs="+", default=CHECKPOINTS)
    for k in ("train", "val", "test"):
        ap.add_argument(f"--{k}", nargs=2, metavar=("START", "END"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--tag", default="main")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    print(f"thiết bị: {device}", flush=True)
    splits = {k: tuple(getattr(a, k)) if getattr(a, k) else SPLITS[k] for k in ("train", "val", "test")}
    results = []
    for t in a.checkpoints:
        t0 = time.time()
        df, X, L, S, parts = load_seq(t, splits)
        y = df.label.fillna(0).astype(int).to_numpy()
        print(f"[gru {t}s] {len(df):,} token, độ dài chuỗi trung vị {int(np.median(L))} ({time.time() - t0:.0f}s)",
              flush=True)
        scores = {}
        for seed in a.seeds:
            scores[seed], ap_val, ep = train_seed(X, L, S, y, parts, seed, device)
            print(f"[gru {t}s seed {seed}] val PR-AUC {ap_val:.3f}, {ep} epoch ({time.time() - t0:.0f}s)", flush=True)
        results.append(finish(df, parts, scores, t, f"gru_seq_{a.tag}", {"hidden": HIDDEN, "seq_l": SEQ_L},
                              ["seq"] + [f"s{i}" for i in range(N_S)]))
    out = EXPERIMENTS / f"gru_seq_{a.tag}.json"
    out.write_text(json.dumps({"splits": splits, "results": results}, indent=2, ensure_ascii=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
