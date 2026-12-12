"""Crawl nguon tien (first funder) cua vi tao token, toi da 2 buoc.
Cach dung: python crawl_funding.py tokens.jsonl funding.json [so_vi_toi_da]

Voi moi vi: lay toan bo chu ky (toi da 3000), tx cu nhat -> ai chuyen SOL dau tien.
Vi co >1000 tx: danh dau 'old' (khong lan nguoc duoc re). Funder co >=1000 tx: danh dau
'hub' (san giao dich / bot / dich vu), khong dung de noi cum.
"""
import json, sys, time
from rpc import Rpc

def first_funder(rpc, addr):
    sigs, complete = rpc.signatures(addr, max_pages=1)
    info = {"n_sigs": len(sigs), "complete": complete}
    if not sigs:
        return info
    info["first_ts"] = sigs[-1].get("blockTime")
    if not complete:
        info["old"] = True
        return info
    # thu toi da 10 tx cu nhat (bo qua tx rac/dust khong doi so du) de tim lan nhan SOL dau tien
    for s in list(reversed(sigs))[:10]:
        if s.get("err"):
            continue
        t = rpc.tx(s["signature"])
        if not t:
            continue
        keys = [k["pubkey"] if isinstance(k, dict) else k for k in t["transaction"]["message"]["accountKeys"]]
        info["txs_scanned"] = info.get("txs_scanned", 0) + 1
        ixs = list(t["transaction"]["message"]["instructions"])
        for inner in (t.get("meta") or {}).get("innerInstructions") or []:
            ixs.extend(inner["instructions"])
        for ix in ixs:
            p = ix.get("parsed")
            if isinstance(p, dict) and p.get("type") in ("transfer", "transferWithSeed", "createAccount") and ix.get("program") == "system":
                i = p["info"]
                dst = i.get("destination") or i.get("newAccount")
                if dst == addr:
                    info.update(funder=i.get("source"), fund_sol=i.get("lamports", 0) / 1e9, fund_ts=t.get("blockTime"))
                    return info
        # du phong: theo thay doi so du
        meta = t.get("meta") or {}
        pre, post = meta.get("preBalances", []), meta.get("postBalances", [])
        if addr in keys:
            j = keys.index(addr)
            if post[j] > pre[j]:
                deltas = [(post[k] - pre[k], keys[k]) for k in range(len(keys)) if k != j]
                d, src = min(deltas)
                if d < 0:
                    info.update(funder=src, fund_sol=(post[j] - pre[j]) / 1e9, fund_ts=t.get("blockTime"), by_balance=True)
                    return info
    return info

def degree(rpc, addr):
    res = rpc.call("getSignaturesForAddress", [addr, {"limit": 1000}])
    return len(res) if res is not None else None

def main(inp, out, limit):
    toks = [json.loads(l) for l in open(inp, encoding="utf-8")]
    creators = []
    for t in toks:
        if t["traderPublicKey"] not in creators:
            creators.append(t["traderPublicKey"])
    creators = creators[:limit]
    rpc = Rpc()
    res = {"creators": {}, "funders": {}}
    t0 = time.time()
    for n, c in enumerate(creators, 1):
        res["creators"][c] = first_funder(rpc, c)
        if n % 20 == 0:
            print(f"hop1 {n}/{len(creators)}  calls={rpc.stats['calls']}  {time.time()-t0:.0f}s", flush=True)
    t1 = time.time()
    funders = {v["funder"] for v in res["creators"].values() if v.get("funder")}
    for n, f in enumerate(sorted(funders), 1):
        deg = degree(rpc, f)
        rec = {"degree": deg}
        if deg is not None and deg < 1000:
            rec.update(first_funder(rpc, f))  # buoc 2
        res["funders"][f] = rec
        if n % 20 == 0:
            print(f"hop2 {n}/{len(funders)}  calls={rpc.stats['calls']}  {time.time()-t1:.0f}s", flush=True)
    res["stats"] = dict(rpc.stats, n_creators=len(creators), n_funders=len(funders),
                        hop1_seconds=t1 - t0, hop2_seconds=time.time() - t1)
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res["stats"], indent=1))

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 10**9)
