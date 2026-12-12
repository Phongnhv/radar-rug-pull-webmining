"""Doc trang thai quy (bonding curve) cua tung token de biet ket cuc tam thoi.
Cach dung: python check_outcome.py tokens.jsonl outcome.json
Layout: disc(8) vTok vSol rTok rSol supply (u64 x5) complete(bool) creator(32)
"""
import base64, json, struct, sys, time
from rpc import Rpc

def main(inp, out):
    toks = [json.loads(l) for l in open(inp, encoding="utf-8")]
    rpc = Rpc(rps=4)
    res = {}
    keys = [t["bondingCurveKey"] for t in toks if t.get("pool") == "pump" and t.get("bondingCurveKey")]
    for i in range(0, len(keys), 100):
        batch = keys[i:i + 100]
        r = rpc.call("getMultipleAccounts", [batch, {"encoding": "base64"}])
        for k, acc in zip(batch, (r or {}).get("value", [None] * len(batch))):
            if not acc:
                res[k] = None; continue
            b = base64.b64decode(acc["data"][0])
            vtok, vsol, rtok, rsol, sup = struct.unpack_from("<5Q", b, 8)
            res[k] = {"vSol": vsol / 1e9, "realSol": rsol / 1e9, "complete": bool(b[48]), "checked_at": time.time()}
    json.dump(res, open(out, "w"), indent=1)
    print("checked", len(res), "calls", rpc.stats["calls"])

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
