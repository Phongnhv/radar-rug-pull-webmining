"""Do 'nha may': moi funder (khong phai hub) da cap SOL cho bao nhieu vi khac,
va trong so vi duoc cap (lay mau), bao nhieu vi tung tao token Pump.fun.
Cach dung: python factory_probe.py funding.json factory.json [tx_moi_funder] [vi_mau_moi_funder]
"""
import json, sys, time
from rpc import Rpc

PUMP = "6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P"

def outgoing(rpc, funder, max_tx):
    res = rpc.call("getSignaturesForAddress", [funder, {"limit": max_tx}]) or []
    rec = {}
    for s in res:
        if s.get("err"): continue
        t = rpc.tx(s["signature"])
        if not t: continue
        for ix in t["transaction"]["message"]["instructions"]:
            p = ix.get("parsed")
            if ix.get("program") == "system" and isinstance(p, dict) and p.get("type") == "transfer":
                i = p["info"]
                if i.get("source") == funder and i.get("destination") != funder:
                    rec[i["destination"]] = i["lamports"] / 1e9
    return rec, len(res)

def created_pump(rpc, wallet, max_tx=25):
    res = rpc.call("getSignaturesForAddress", [wallet, {"limit": max_tx}]) or []
    for s in res:
        if s.get("err"): continue
        t = rpc.tx(s["signature"])
        if not t: continue
        logs = (t.get("meta") or {}).get("logMessages") or []
        keys = [k["pubkey"] for k in t["transaction"]["message"]["accountKeys"]]
        if keys and keys[0] == wallet and any(f"Program {PUMP} invoke" in l for l in logs) \
                and any("Instruction: Create" in l for l in logs):
            return True
    return False

def main(inp, out, max_tx, n_sample):
    d = json.load(open(inp))
    rpc = Rpc()
    t0 = time.time()
    funders = sorted({c["funder"] for c in d["creators"].values() if c.get("funder")
                      and (d["funders"].get(c["funder"], {}).get("degree") or 10**9) < 1000})
    out_d = {}
    for f in funders:
        rec, ntx = outgoing(rpc, f, max_tx)
        sample = list(rec)[:n_sample]
        hits = [w for w in sample if created_pump(rpc, w)]
        out_d[f] = {"txs_read": ntx, "n_recipients": len(rec), "sampled": len(sample), "sample_pump_creators": len(hits)}
        print(f, out_d[f], flush=True)
    json.dump({"funders": out_d, "stats": dict(rpc.stats, seconds=time.time() - t0)}, open(out, "w"), indent=1)
    print(json.dumps(rpc.stats), f"{time.time()-t0:.0f}s")

if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], int(a[3]) if len(a) > 3 else 40, int(a[4]) if len(a) > 4 else 6)
