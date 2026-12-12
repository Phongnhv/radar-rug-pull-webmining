"""Lay mau token tao tren chain (khong phu thuoc websocket) qua tai khoan mint authority cua Pump.fun.
Cach dung: python build_sample.py out.jsonl <so_trang_lui> <lay_moi_k> [so_trang_bo_qua]
Moi trang = 1000 giao dich (~35 phut). Ghi cung dinh dang voi collect_new_tokens.py.
"""
import json, sys, time
from rpc import Rpc

MINT_AUTH = "TSLvdd1pWpHVjahSpsvCXUbgwsL3JAcvokwaKt1eokM"
PUMP = "6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P"

def main(out, pages, k, skip):
    rpc = Rpc(rps=3)
    before, sigs = None, []
    for p in range(skip + pages):
        prm = {"limit": 1000}
        if before: prm["before"] = before
        res = rpc.call("getSignaturesForAddress", [MINT_AUTH, prm]) or []
        if not res: break
        before = res[-1]["signature"]
        if p >= skip:
            sigs.extend(x for x in res if not x.get("err"))
    sigs = sigs[::k]
    print("tx can doc:", len(sigs), flush=True)
    t0, n = time.time(), 0
    with open(out, "w", encoding="utf-8") as f:
        for i, s in enumerate(sigs, 1):
            t = rpc.tx(s["signature"])
            if not t: continue
            logs = t["meta"].get("logMessages") or []
            if not any(("Instruction: Create" in l) for l in logs): continue
            keys = [a["pubkey"] for a in t["transaction"]["message"]["accountKeys"]]
            cix = [ix for ix in t["transaction"]["message"]["instructions"]
                   if ix.get("programId") == PUMP and len(ix.get("accounts", [])) > 6 and ix["accounts"][1] == MINT_AUTH]
            if not cix: continue
            acc = cix[0]["accounts"]
            mint, curve, creator = acc[0], acc[2], acc[5]
            j = 0
            pre, postb = t["meta"]["preBalances"], t["meta"]["postBalances"]
            rec = {"signature": s["signature"], "mint": mint, "traderPublicKey": creator, "txType": "create",
                   "bondingCurveKey": curve, "pool": "pump", "_recv_ts": t["blockTime"],
                   "fee_payer_is_creator": keys[0] == creator, "v1": "CreateV2" in " ".join(logs)}
            f.write(json.dumps(rec) + "\n"); n += 1
            if i % 50 == 0:
                print(f"{i}/{len(sigs)} ok={n} {time.time()-t0:.0f}s calls={rpc.stats['calls']} 429={rpc.stats['errors_429']}", flush=True)
    print("xong", n, "token", rpc.stats, f"{time.time()-t0:.0f}s")

if __name__ == "__main__":
    a = sys.argv
    main(a[1], int(a[2]), int(a[3]), int(a[4]) if len(a) > 4 else 0)
