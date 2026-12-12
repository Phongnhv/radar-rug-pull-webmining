"""Phan tich mau: vi tao moi, cum chung nguon tien, lien he voi ket cuc, chi phi crawl.
Cach dung: python analyze.py tokens.jsonl funding.json outcome.json
"""
import json, sys, statistics as st
from collections import defaultdict, Counter

toks = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
fund = json.load(open(sys.argv[2]))
outc = json.load(open(sys.argv[3]))
C, F, S = fund["creators"], fund["funders"], fund["stats"]

HUB = 1000
def pct(a, b): return f"{a}/{b} ({100*a/b:.0f}%)" if b else "0/0"

print("== Mau ==")
pump = [t for t in toks if t.get("pool") == "pump"]
span = (toks[-1]["_recv_ts"] - toks[0]["_recv_ts"]) / 60
print(f"token: {len(toks)} trong {span:.1f} phut (~{len(toks)/span*1440:.0f}/ngay), pool pump: {len(pump)}")
creators_tok = defaultdict(list)
for t in toks:
    creators_tok[t["traderPublicKey"]].append(t)
print(f"vi tao khac nhau: {len(creators_tok)}; vi tao >1 token trong mau: {sum(len(v)>1 for v in creators_tok.values())}")

print("\n== Hop 1: nguon tien cua vi tao ==")
n = len(C)
res = [c for c in C.values() if c.get("funder")]
old = [c for c in C.values() if c.get("old")]
print("tim duoc funder:", pct(len(res), n), "| vi cu >1000 tx (bo qua):", pct(len(old), n))
ages = []
for addr, c in C.items():
    if c.get("first_ts") and not c.get("old"):
        t_create = min(t["_recv_ts"] for t in creators_tok[addr])
        ages.append((t_create - c["first_ts"]) / 3600)
if ages:
    print(f"tuoi vi luc tao token (gio): trung vi {st.median(ages):.1f}; <1h: {pct(sum(a<1 for a in ages), len(ages))}; <24h: {pct(sum(a<24 for a in ages), len(ages))}")
print("so tx cua vi tao: trung vi", st.median([c["n_sigs"] for c in C.values()]))

print("\n== Funder ==")
degs = [f["degree"] for f in F.values() if f.get("degree") is not None]
hubs = {k for k, f in F.items() if (f.get("degree") or 0) >= HUB}
print(f"funder: {len(F)}, hub (>= {HUB} tx, san/bot/dich vu): {pct(len(hubs), len(F))}")
if degs: print("bac funder: trung vi", st.median(degs))

def root(addr, hops):
    """Nguon tien sau 'hops' buoc, dung lai o hub."""
    c = C[addr]
    f1 = c.get("funder")
    if not f1 or f1 in hubs: return None
    if hops == 1: return f1
    f2 = F.get(f1, {}).get("funder")
    return f2 if f2 and f2 not in hubs and (F.get(f2) is None or (F[f2].get("degree") or 0) < HUB) else f1

for hops in (1, 2):
    groups = defaultdict(list)
    for a in C:
        r = root(a, hops)
        if r: groups[r].append(a)
    multi = {k: v for k, v in groups.items() if len(v) > 1}
    in_multi = sum(len(v) for v in multi.values())
    sizes = sorted((len(v) for v in multi.values()), reverse=True)
    print(f"\n-- cum theo nguon tien {hops} buoc (bo hub) --")
    print(f"cum >=2 vi tao: {len(multi)}, kich thuoc lon nhat: {sizes[:8]}, so vi tao nam trong cum: {pct(in_multi, n)}")
    toks_in_multi = sum(len(creators_tok[a]) for v in multi.values() for a in v)
    print(f"token do cac cum nay tao: {pct(toks_in_multi, len(toks))}")
    if hops == 2:
        GROUP = {a: k for k, v in multi.items() for a in v}

print("\n== Ket cuc tam thoi (doc quy sau khi thu) ==")
def drained(t):
    o = outc.get(t.get("bondingCurveKey") or "")
    if not o or o["vSol"] < 1: return None  # khong doc duoc / layout khac
    if o["complete"]: return False
    return o["realSol"] < 0.01
rows = [(t, drained(t)) for t in pump]
rows = [(t, d) for t, d in rows if d is not None]
print("token doc duoc quy:", len(rows), "| bi rut can (<0.01 SOL):", pct(sum(d for _, d in rows), len(rows)))
print("len san (complete):", sum(1 for t in pump if (outc.get(t.get('bondingCurveKey') or '') or {}).get('complete')))

def rate(sel, name):
    s = [d for t, d in rows if sel(t)]
    print(f"  {name:45s} rut can {pct(sum(s), len(s))}")
age_of = {}
for addr, c in C.items():
    if c.get("first_ts") and not c.get("old"):
        age_of[addr] = (min(t["_recv_ts"] for t in creators_tok[addr]) - c["first_ts"]) / 3600
rate(lambda t: True, "tat ca")
rate(lambda t: age_of.get(t["traderPublicKey"], 1e9) < 1, "vi tao moi < 1h")
rate(lambda t: age_of.get(t["traderPublicKey"], -1) >= 24 or C.get(t["traderPublicKey"], {}).get("old"), "vi tao >= 24h hoac vi cu")
rate(lambda t: t["traderPublicKey"] in GROUP, "vi tao nam trong cum chung nguon (2 buoc)")
rate(lambda t: t["traderPublicKey"] in C and t["traderPublicKey"] not in GROUP, "vi tao khong thuoc cum nao")
rate(lambda t: len(creators_tok[t["traderPublicKey"]]) > 1, "vi tao >1 token trong mau")

print("\n== Chi phi crawl (RPC cong khai, ~4 req/s) ==")
nw = S["n_creators"] + S["n_funders"]
print(f"tong request: {S['calls']}, loi 429: {S['errors_429']}, loi khac: {S['errors_other']}")
print(f"hop1: {S['hop1_seconds']:.0f}s cho {S['n_creators']} vi -> {S['hop1_seconds']/max(1,S['n_creators']):.2f}s/vi")
print(f"hop2: {S['hop2_seconds']:.0f}s cho {S['n_funders']} funder -> {S['hop2_seconds']/max(1,S['n_funders']):.2f}s/funder")
print(f"request/vi tao (ca 2 buoc): {S['calls']/max(1,S['n_creators']):.1f}")
