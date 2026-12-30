"""An engine swapped under load on one machine: sessions run through a router while
`tools/swap.sh` puts a second engine in the first one's place, `--swaps` times.

    python tools/swap_check.py --bin target/release/insystem --model DIR [--new-bin BIN]

It fails when a request is not answered, or no moved session resumes from the old engine's KV.
"""

import argparse
import json
import os
import socket
import subprocess
import tempfile
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))


def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--new-bin", help="the binary swapped in; by default --bin")
    ap.add_argument("--model", required=True)
    ap.add_argument("--sessions", type=int, default=8)
    ap.add_argument("--swaps", type=int, default=2)
    ap.add_argument("--seconds", type=float, default=8.0, help="load before, between and after swaps")
    a = ap.parse_args()
    work = tempfile.mkdtemp(prefix="insystem-swap-")
    pa, pb, pr = port(), port(), port()
    serve = [str(pa), str(pb), "--model", a.model, "--device", "cpu", "--kv-store-gb", "0.25", "--drain-grace-s", "20"]

    def swap(binary):
        subprocess.run([os.path.join(HERE, "swap.sh"), *serve], cwd=work, env={**os.environ, "INSYSTEM_BIN": os.path.abspath(binary)}, check=True)

    swap(a.bin)
    router = subprocess.Popen([a.bin, "router", "--addr", f"127.0.0.1:{pr}", "--engine", f"http://127.0.0.1:{pa}", "--engine", f"http://127.0.0.1:{pb}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.0)
    rows, stop, lock = [], threading.Event(), threading.Lock()

    def session(i):
        ids = [1000 + i] * 200
        while not stop.is_set():
            body = json.dumps({"prompt": ids, "max_tokens": 16, "temperature": 0}).encode()
            req = urllib.request.Request(f"http://127.0.0.1:{pr}/v1/completions", body, {"content-type": "application/json", "x-session-id": f"s{i}"})
            t = time.time()
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    out = json.load(r)
                row = (t, 200, len(ids), out["usage"]["prompt_tokens_details"]["cached_tokens"])
                ids = ids + [2000 + i] * 24
            except Exception as e:
                row = (t, getattr(e, "code", str(e)), len(ids), 0)
            with lock:
                rows.append(row)
            if len(ids) > 1500:
                ids = ids[:200]

    threads = [threading.Thread(target=session, args=(i,)) for i in range(a.sessions)]
    for t in threads:
        t.start()
    swapped = []
    try:
        for _ in range(a.swaps):
            time.sleep(a.seconds)
            t = time.time()
            swap(a.new_bin or a.bin)
            swapped.append((t, time.time()))
        time.sleep(a.seconds)
    finally:
        stop.set()
        for t in threads:
            t.join()
        router.terminate()
        for p in (pa, pb):
            f = os.path.join(work, f"engine-{p}.pid")
            if os.path.exists(f):
                subprocess.run(["kill", open(f).read().strip()])
    failed = [r for r in rows if r[1] != 200]
    # A moved session's first request after a swap: its prompt but for the last turn is cached.
    resumed = 0
    for _, done in swapped:
        after = [r for r in rows if r[1] == 200 and done <= r[0] < done + 2.0 and r[2] > 200]
        resumed += sum(r[3] >= r[2] - 64 for r in after)
    report = {"requests": len(rows), "failed": len(failed), "swaps": len(swapped), "swap_seconds": [round(e - s, 1) for s, e in swapped], "resumed_from_old_kv": resumed, "failures": failed[:5], "logs": work}
    print(json.dumps(report))
    raise SystemExit(1 if failed or resumed == 0 else 0)


if __name__ == "__main__":
    main()
