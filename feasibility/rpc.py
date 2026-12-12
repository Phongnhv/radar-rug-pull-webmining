"""Client Solana RPC toi gian, co gioi han toc do, retry va dem so request."""
import time, json, threading, requests

RPC = "https://api.mainnet-beta.solana.com"

class Rpc:
    def __init__(self, url=RPC, rps=4.0):
        self.url, self.min_gap = url, 1.0 / rps
        self.last = 0.0
        self.lock = threading.Lock()
        self.stats = {"calls": 0, "errors_429": 0, "errors_other": 0, "time": 0.0}
        self.s = requests.Session()

    def call(self, method, params, tries=6):
        for i in range(tries):
            with self.lock:
                wait = self.last + self.min_gap - time.time()
                if wait > 0:
                    time.sleep(wait)
                self.last = time.time()
            t0 = time.time()
            try:
                r = self.s.post(self.url, json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params}, timeout=30)
                self.stats["calls"] += 1
                self.stats["time"] += time.time() - t0
                if r.status_code == 429:
                    self.stats["errors_429"] += 1
                    time.sleep(2 * (i + 1))
                    continue
                d = r.json()
                if "error" in d:
                    self.stats["errors_other"] += 1
                    if d["error"].get("code") in (-32429, 429, -32005):
                        time.sleep(2 * (i + 1)); continue
                    return None
                return d["result"]
            except Exception:
                self.stats["errors_other"] += 1
                time.sleep(2 * (i + 1))
        return None

    def signatures(self, addr, max_pages=3):
        """Tra ve (danh sach chu ky cu nhat cuoi, da_het_lich_su)."""
        out, before = [], None
        for _ in range(max_pages):
            p = {"limit": 1000}
            if before:
                p["before"] = before
            res = self.call("getSignaturesForAddress", [addr, p])
            if res is None:
                return out, False
            out.extend(res)
            if len(res) < 1000:
                return out, True
            before = res[-1]["signature"]
        return out, False

    def tx(self, sig):
        return self.call("getTransaction", [sig, {"encoding": "jsonParsed", "maxSupportedTransactionVersion": 1}])
