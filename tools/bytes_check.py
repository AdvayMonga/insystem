"""The distributed paths with real KV bytes and no GPU: engines on `--device bytes` (no forward
pass, KV of the model's real sizes, every reused block checked against its sequence's tokens)
behind the real router, on one machine. Needs the model's `config.json` only.

    python tools/bytes_check.py --bin target/release/insystem --shape llama-3.1-8b [--out report.json]
    python tools/bytes_check.py --bin target/release/insystem --model DIR

What it runs:

- curve: a prefill engine, a decode engine and a router; prompts of each `--lengths` size, the
  decode engine's KV fetch timed (`kv fetched ... ms=`) store to store and as bytes, alone and
  `--concurrency` at once. With `--link-gbit` the bytes also cross a link of that speed.
- prefill-dies: the prefill engine is killed while a decode engine fetches from it over a slow
  link; the request and the ones after it are still answered.
- handoff: two engines; the one holding a session drains (SIGTERM), the session's next turn
  resumes on the other from fetched KV; killed hard, a moved session is computed.

It fails when a request is not answered, a fetch takes another path than asked, or any engine
reports a block that does not hold its prefix (`kv_mismatches` in `/stats`).
"""

import argparse
import json
import os
import random
import re
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

FAILED = []
# KV shapes of models to run without their files: what `config.json` needs for the KV sizes.
SHAPES = {
    "llama-3.1-8b": dict(vocab_size=128256, hidden_size=4096, intermediate_size=14336, num_hidden_layers=32, num_attention_heads=32, num_key_value_heads=8, eos_token_id=128009),
    "llama-3.1-70b": dict(vocab_size=128256, hidden_size=8192, intermediate_size=28672, num_hidden_layers=80, num_attention_heads=64, num_key_value_heads=8, eos_token_id=128009),
}
FETCHED = re.compile(r"kv fetched .*path=(\w+) blocks=(\d+) wanted=(\d+) ms=(\d+)")
LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f": {detail}" if detail and not ok else ""))
    if not ok:
        FAILED.append(name)


def port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def call(url, body=None, headers=None, timeout=600):
    """(status, parsed JSON or text); status 0 when the server could not be reached."""
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data, {"content-type": "application/json", **(headers or {})})
    try:
        with LOCAL.open(req, timeout=timeout) as r:
            status, raw = r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        status, raw = e.code, e.read().decode()
    except OSError as e:
        return 0, str(e)
    try:
        return status, json.loads(raw)
    except json.JSONDecodeError:
        return status, raw


class Link:
    """A TCP relay to `target` whose bytes back to the caller share `gbit` of bandwidth; each
    chunk sent to the target waits `ms` first."""

    def __init__(self, target, gbit, ms=0.0):
        self.target, self.rate, self.delay = target, gbit * 1e9 / 8, ms / 1e3
        self.lock, self.free_at = threading.Lock(), 0.0
        self.sock = socket.socket()
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(64)
        self.url = f"http://127.0.0.1:{self.sock.getsockname()[1]}"
        threading.Thread(target=self.accept, daemon=True).start()

    def accept(self):
        while True:
            try:
                c, _ = self.sock.accept()
            except OSError:
                return
            try:
                u = socket.create_connection(self.target, timeout=5)
                u.settimeout(None)
            except OSError:
                c.close()
                continue
            threading.Thread(target=self.pump, args=(c, u, False), daemon=True).start()
            threading.Thread(target=self.pump, args=(u, c, True), daemon=True).start()

    def pump(self, src, dst, limited):
        try:
            while True:
                data = src.recv(1 << 16)
                if not data:
                    break
                if limited:
                    with self.lock:
                        start = max(self.free_at, time.monotonic())
                        self.free_at = start + len(data) / self.rate
                        wait = self.free_at - time.monotonic()
                    if wait > 0:
                        time.sleep(wait)
                elif self.delay:
                    time.sleep(self.delay)
                dst.sendall(data)
        except OSError:
            pass
        finally:
            for s in (src, dst):
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                s.close()

    def close(self):
        self.sock.close()


class Cluster:
    """Engines and a router started for one scenario, each with its own log."""

    def __init__(self, a, work):
        self.a, self.work, self.procs, self.logs, self.links = a, work, {}, {}, []

    def start(self, name, args):
        self.logs[name] = os.path.join(self.work, f"{name}.log")
        p = port()
        url = f"http://127.0.0.1:{p}"
        out = open(self.logs[name], "w")
        self.procs[name] = subprocess.Popen([self.a.bin, *args, "--addr", f"127.0.0.1:{p}"], stdout=out, stderr=out)
        for _ in range(600):
            if self.procs[name].poll() is not None:
                sys.exit(f"{name} exited:\n" + open(self.logs[name]).read()[-3000:])
            if call(url + ("/ready" if args[0] == "serve" else "/health"), timeout=2)[0] == 200:
                return url
            time.sleep(0.1)
        sys.exit(f"{name} not ready")

    def engine(self, name, *extra):
        a = self.a
        return self.start(name, ["serve", "--model", a.model, "--device", "bytes", "--kv-cache-gb", str(a.kv_cache_gb), "--kv-store-gb", str(a.kv_store_gb), *a.engine_args, *extra])

    def router(self, *args):
        return self.start("router", ["router", *args])

    def link(self, url, gbit, ms=0.0):
        host, p = url.removeprefix("http://").split(":")
        self.links.append(Link((host, int(p)), gbit, ms))
        return self.links[-1].url

    def log(self, name):
        return open(self.logs[name]).read()

    def fetches(self, name):
        return [(m[1], int(m[2]), int(m[3]), int(m[4])) for m in FETCHED.finditer(self.log(name))]

    def checks(self, name, url):
        """(blocks checked, mismatches) of an engine; (-1, -1) when it does not answer."""
        status, r = call(url + "/stats")
        if status != 200:
            return -1, -1
        return r["kernels"]["kv_blocks_checked"], r["kernels"]["kv_mismatches"]

    def stop(self):
        for p in self.procs.values():
            if p.poll() is None:
                p.kill()
            p.wait()
        for l in self.links:
            l.close()


def prompt(rng, n, vocab):
    return [rng.randrange(2, vocab) for _ in range(n)]


def generate(url, ids, max_tokens=2, session=None):
    """(status, cached prompt tokens, output token ids, seconds) of one completion."""
    t0 = time.time()
    status, r = call(url + "/v1/completions", {"prompt": ids, "max_tokens": max_tokens, "ignore_eos": True, "temperature": 0}, headers={"x-session-id": session} if session else None)
    if status != 200:
        return status, 0, [], time.time() - t0
    return status, r["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0), r["choices"][0]["token_ids"], time.time() - t0


def curve(a, work, path, gbit):
    """Rows of fetch times for `path` (`store`, or `bytes` over a link of `gbit`, 0 for loopback)."""
    name = path + (f"@{gbit:g}gbit" if gbit else "")
    c = Cluster(a, os.path.join(work, f"curve-{name}"))
    os.makedirs(c.work)
    rng = random.Random(1)
    rows = []
    try:
        pre = c.engine("prefill", "--role", "prefill")
        peer = c.link(pre, gbit, a.link_ms) if gbit else pre
        dec = c.engine("decode", "--kv-peer", peer, *(["--kv-fetch-bytes"] if path == "bytes" else []))
        rtr = c.router("--engine", dec, "--prefill", peer)
        seen = 0
        for n in a.lengths:
            for conc in dict.fromkeys([1, a.concurrency]):
                rounds = a.repeat if conc == 1 else 1
                out = []
                for _ in range(rounds):
                    ids = [prompt(rng, n, a.vocab) for _ in range(conc)]
                    got = [None] * conc

                    def one(i):
                        got[i] = generate(rtr, ids[i])

                    threads = [threading.Thread(target=one, args=(i,)) for i in range(conc)]
                    [t.start() for t in threads]
                    [t.join() for t in threads]
                    out += got
                fetched = c.fetches("decode")[seen:]
                seen += len(fetched)
                # The prompt's last token is computed where it is sampled, so its block is not fetched.
                want = (n - 1) // a.block_size
                answered = all(s == 200 and cached >= n - a.block_size for s, cached, _, _ in out)
                check(f"{name}: {n} tokens x{conc} answered from the prefill engine's KV", answered, [(s, cached) for s, cached, _, _ in out])
                moved = len(fetched) == len(out) and all(p == path and blocks == want for p, blocks, _, _ in fetched)
                check(f"{name}: {n} tokens x{conc} fetched {want} blocks as {path}", moved, fetched)
                if fetched:
                    ms = [f[3] for f in fetched]
                    mb = want * a.block_size * a.kv_bytes_per_token / 1e6
                    rows.append({"path": name, "tokens": n, "concurrent": conc, "kv_mb": round(mb, 1), "fetch_ms_median": statistics.median(ms), "fetch_ms_max": max(ms),
                                 "gb_per_s": round(conc * mb / 1e3 / (max(ms) / 1e3), 2) if max(ms) else None, "request_s_median": round(statistics.median(o[3] for o in out), 3)})
        for eng, url in (("prefill", pre), ("decode", dec)):
            blocks, bad = c.checks(eng, url)
            check(f"{name}: {eng} engine's blocks hold their prefixes", bad == 0 and (eng == "prefill" or blocks > 0), (blocks, bad))
    finally:
        c.stop()
    return rows


def prefill_dies(a, work):
    c = Cluster(a, os.path.join(work, "prefill-dies"))
    os.makedirs(c.work)
    rng = random.Random(2)
    n = a.lengths[0]
    try:
        pre = c.engine("prefill", "--role", "prefill")
        # A link the prompt's KV takes about 8 seconds to cross.
        peer = c.link(pre, n * a.kv_bytes_per_token * 8 / 8 / 1e9)
        dec = c.engine("decode", "--kv-peer", peer, "--kv-fetch-bytes")
        rtr = c.router("--engine", dec, "--prefill", peer)
        got = []
        t = threading.Thread(target=lambda: got.append(generate(rtr, prompt(rng, n, a.vocab), max_tokens=4)))
        t.start()
        # The prefill engine has answered once its log has the request; the fetch follows.
        for _ in range(600):
            if "\nrequest " in c.log("prefill"):
                break
            time.sleep(0.05)
        time.sleep(1.5)
        c.procs["prefill"].kill()
        t.join()
        status, cached, tokens, _ = got[0]
        check("prefill-dies: the request cut off mid-fetch is computed and answered", status == 200 and len(tokens) == 4 and cached < n - a.block_size, got[0])
        check("prefill-dies: the decode engine logged the failed fetch", "kv fetch failed" in c.log("decode") or "kv import failed" in c.log("decode"), c.log("decode")[-600:])
        status, cached, tokens, _ = generate(rtr, prompt(rng, n, a.vocab), max_tokens=4)
        check("prefill-dies: later requests are computed and answered", status == 200 and len(tokens) == 4 and cached == 0, (status, cached))
        blocks, bad = c.checks("decode", dec)
        check("prefill-dies: no block of a cut-off fetch was used", bad == 0, (blocks, bad))
    finally:
        c.stop()


def handoff(a, work):
    c = Cluster(a, os.path.join(work, "handoff"))
    os.makedirs(c.work)
    rng = random.Random(3)
    n = a.lengths[0]
    try:
        pa, pb = port(), port()
        ua, ub = f"http://127.0.0.1:{pa}", f"http://127.0.0.1:{pb}"
        # Each engine is told its own port, so the other can be named as its peer first.
        urls = {}
        for name, p, other in (("a", pa, ub), ("b", pb, ua)):
            c.logs[name] = os.path.join(c.work, f"{name}.log")
            out = open(c.logs[name], "w")
            c.procs[name] = subprocess.Popen([a.bin, "serve", "--model", a.model, "--device", "bytes", "--kv-cache-gb", str(a.kv_cache_gb), "--kv-store-gb", str(a.kv_store_gb), *a.engine_args,
                                              "--addr", f"127.0.0.1:{p}", "--kv-peer", other, "--drain-grace-s", "60"], stdout=out, stderr=out)
            urls[name] = f"http://127.0.0.1:{p}"
        for name, url in urls.items():
            for _ in range(600):
                if c.procs[name].poll() is not None:
                    sys.exit(f"{name} exited:\n" + c.log(name)[-3000:])
                if call(url + "/ready", timeout=2)[0] == 200:
                    break
                time.sleep(0.1)
        rtr = c.router("--engine", ua, "--engine", ub)
        turns = {}
        for s in ("s1", "s2", "s3", "s4"):
            ids = prompt(rng, n, a.vocab)
            status, _, tokens, _ = generate(rtr, ids, max_tokens=4, session=s)
            turns[s] = (status, ids + tokens + prompt(rng, 2 * a.block_size, a.vocab))
        check("handoff: sessions placed", all(t[0] == 200 for t in turns.values()), [t[0] for t in turns.values()])
        held = {s: next((e for e in ("a", "b") if f"session={s} " in c.log(e)), None) for s in turns}
        old = held["s1"]
        new = "b" if old == "a" else "a"
        moved = [s for s in turns if held[s] == old]
        check("handoff: the draining engine holds two sessions", len(moved) >= 2, held)
        c.procs[old].send_signal(signal.SIGTERM)
        time.sleep(1.0)
        status, cached, tokens, _ = generate(rtr, turns[moved[0]][1], max_tokens=4, session=moved[0])
        first = n + 4
        check("handoff: the moved session resumes from the drained engine's KV", status == 200 and len(tokens) == 4 and cached >= first - a.block_size, (status, cached, first))
        fetched = c.fetches(new)
        check("handoff: its KV was fetched from the drained engine", any(blocks > 0 for _, blocks, _, _ in fetched), fetched)
        check("handoff: the drained engine serves KV while not ready", call(urls[old] + "/ready")[0] == 503 and call(urls[old] + "/kv/info")[0] == 200)
        blocks, bad = c.checks(new, urls[new])
        check("handoff: the fetched blocks hold the session's prefix", bad == 0 and blocks > 0, (blocks, bad))
        c.procs[old].kill()
        c.procs[old].wait()
        status, cached, tokens, _ = generate(rtr, turns[moved[1]][1], max_tokens=4, session=moved[1])
        check("handoff: with the drained engine gone the moved session is computed", status == 200 and len(tokens) == 4, (status, cached))
        blocks, bad = c.checks(new, urls[new])
        check("handoff: no mismatch after the engine is gone", bad == 0, (blocks, bad))
    finally:
        c.stop()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", help="directory with the model's config.json")
    ap.add_argument("--shape", choices=sorted(SHAPES), help="in place of --model: a model's KV shape")
    ap.add_argument("--lengths", default="256,1024", help="prompt lengths, tokens")
    ap.add_argument("--repeat", type=int, default=3, help="prompts per length")
    ap.add_argument("--concurrency", type=int, default=2, help="fetches at once in the concurrent rows")
    ap.add_argument("--link-gbit", type=float, default=0.0, help="also fetch as bytes over a link of this speed")
    ap.add_argument("--link-ms", type=float, default=0.0, help="delay of each request crossing that link")
    ap.add_argument("--kv-cache-gb", type=float, help="each engine's KV cache; by default what the longest prompts take")
    ap.add_argument("--kv-store-gb", type=float, help="each engine's block store; by default as the cache")
    ap.add_argument("--only", default="curve,prefill-dies,handoff", help="scenarios to run")
    ap.add_argument("--out", help="write the fetch rows here as JSON")
    ap.add_argument("engine_args", nargs="*", help="after --: arguments for every engine")
    a = ap.parse_args()
    a.lengths = [int(x) for x in a.lengths.split(",")]
    work = tempfile.mkdtemp(prefix="insystem-bytes-")
    if (a.model is None) == (a.shape is None):
        ap.error("give --model or --shape")
    if a.shape:
        a.model = os.path.join(work, a.shape)
        os.makedirs(a.model)
        json.dump({"architectures": ["LlamaForCausalLM"], "model_type": "llama", "max_position_embeddings": 131072, "rms_norm_eps": 1e-5, "rope_theta": 500000.0, "_name_or_path": a.shape, **SHAPES[a.shape]},
                  open(os.path.join(a.model, "config.json"), "w"))
    cfg = json.load(open(os.path.join(a.model, "config.json")))
    head_dim = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    a.kv_bytes_per_token = 2 * 2 * cfg.get("num_key_value_heads", cfg["num_attention_heads"]) * head_dim * cfg["num_hidden_layers"]
    a.vocab = cfg["vocab_size"]
    a.block_size = 16
    # Room for the concurrent prompts of the longest length and their outputs' reserve, and a quarter more.
    need = 1.25 * a.concurrency * (max(a.lengths) + 1024) * a.kv_bytes_per_token / 2**30
    a.kv_cache_gb = a.kv_cache_gb or round(need, 2)
    # The store keeps every prompt a scenario fetches: an engine short of store drops fetched
    # blocks before their request is admitted, and the prompt is computed instead.
    fetched = 1.5 * sum((a.repeat + a.concurrency) * (n + 64) for n in a.lengths) * a.kv_bytes_per_token / 2**30
    a.kv_store_gb = a.kv_store_gb or round(max(a.kv_cache_gb, fetched), 2)
    # Two engines at a time, each filling its cache and its store with real bytes.
    total = 2 * (a.kv_cache_gb + a.kv_store_gb)
    print(f"KV: {a.kv_bytes_per_token / 1e3:.0f} kB per token; engines: {a.kv_cache_gb} GB cache, {a.kv_store_gb} GB store; up to {total:.1f} GB of memory in use")
    free = next((int(l.split()[1]) / 2**20 for l in open("/proc/meminfo") if l.startswith("MemAvailable:")), None) if os.path.exists("/proc/meminfo") else None
    if free is not None and total > free:
        sys.exit(f"this machine has {free:.1f} GB available: lower --lengths or --concurrency, or set --kv-cache-gb and --kv-store-gb")
    rows = []
    only = a.only.split(",")
    if "curve" in only:
        rows += curve(a, work, "store", 0)
        rows += curve(a, work, "bytes", 0)
        if a.link_gbit:
            rows += curve(a, work, "bytes", a.link_gbit)
    if "prefill-dies" in only:
        prefill_dies(a, work)
    if "handoff" in only:
        handoff(a, work)
    if rows:
        cols = list(rows[0])
        print("\n" + "  ".join(f"{c:>16}" for c in cols))
        for r in rows:
            print("  ".join(f"{str(r[c]):>16}" for c in cols))
    if a.out:
        json.dump({"model": cfg.get("_name_or_path") or os.path.basename(a.model.rstrip("/")), "kv_bytes_per_token": a.kv_bytes_per_token, "rows": rows}, open(a.out, "w"), indent=1)
    print(f"\nlogs: {work}")
    print("all passed" if not FAILED else f"{len(FAILED)} failed: " + "; ".join(FAILED))
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
