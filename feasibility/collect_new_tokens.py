"""Thu token moi tao tren Pump.fun qua websocket cong khai PumpPortal.
Cach dung: python collect_new_tokens.py <so_giay> <file_out.jsonl>
"""
import asyncio, json, sys, time
import websockets

URL = "wss://pumpportal.fun/api/data"

async def main(duration, out_path):
    t_end = time.time() + duration
    n = 0
    with open(out_path, "a", encoding="utf-8") as f:
        while time.time() < t_end:
            try:
                async with websockets.connect(URL, ping_interval=20) as ws:
                    await ws.send(json.dumps({"method": "subscribeNewToken"}))
                    while time.time() < t_end:
                        try:
                            msg = await asyncio.wait_for(ws.recv(), timeout=30)
                        except asyncio.TimeoutError:
                            continue
                        d = json.loads(msg)
                        if "mint" not in d:
                            print("non-token msg:", str(d)[:200], flush=True)
                            continue
                        d["_recv_ts"] = time.time()
                        f.write(json.dumps(d) + "\n"); f.flush()
                        n += 1
                        if n % 50 == 0:
                            print(f"{n} tokens", flush=True)
            except Exception as e:
                print("reconnect after error:", repr(e), flush=True)
                await asyncio.sleep(3)
    print(f"done: {n} tokens", flush=True)

if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]), sys.argv[2]))
