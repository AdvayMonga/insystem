"""Soak and chaos test: mixed agent-like traffic through the router to two engines for a while,
with one engine killed and restarted on a schedule. Checks that the router keeps serving, that
nothing but requests on the killed engine fails, and that afterwards the engines hold no
requests and the survivor's memory has stopped growing.

    python tools/soak.py --bin target/release/insystem --tokenizer DIR [--minutes 2] [--clients 8]

DIR is as for tools/e2e.py, whose random model this uses.
"""

import argparse
import collections
import json
import os
import random
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e2e import TOOLS, call, free_port, make_model, wait_ready  # noqa: E402

PROSE = "the quick brown fox jumps over the lazy dog while agents call tools and read files ".split()


def words(rng, n):
    return " ".join(rng.choice(PROSE) for _ in range(n))


def one(rng, v1, session):
    """Sends one random request; returns its outcome label."""
    kind = rng.choice(["completion", "chat", "stream", "abort", "n", "tools", "stop", "long", "bad"])
    h = {"x-session-id": session}
    msgs = [{"role": "user", "content": words(rng, rng.randint(3, 60))}]
    think = {"enable_thinking": False}
    if kind == "completion":
        s, _ = call(v1 + "/completions", {"prompt": words(rng, 20), "max_tokens": rng.randint(1, 24)}, headers=h)
    elif kind == "chat":
        s, _ = call(v1 + "/chat/completions", {"messages": msgs, "max_tokens": rng.randint(1, 24), "chat_template_kwargs": think}, headers=h)
    elif kind in ("stream", "abort"):
        body = {"messages": msgs, "max_tokens": 64, "stream": True, "ignore_eos": True, "chat_template_kwargs": think}
        req = urllib.request.Request(v1 + "/chat/completions", json.dumps(body).encode(), {"content-type": "application/json", **h})
        with urllib.request.urlopen(req, timeout=60) as r:
            s = r.status
            last = b""
            for i, line in enumerate(r):
                # A client that goes away mid-answer.
                if kind == "abort" and i == 6:
                    return "ok"
                last = line.strip() or last
            if last != b"data: [DONE]":
                return "stream cut"
    elif kind == "n":
        s, _ = call(v1 + "/chat/completions", {"messages": msgs, "max_tokens": 8, "n": 3, "temperature": 1.0, "chat_template_kwargs": think}, headers=h)
    elif kind == "tools":
        s, _ = call(v1 + "/chat/completions", {"messages": msgs, "tools": TOOLS, "tool_choice": "required", "max_tokens": 64, "temperature": 0,
                                                "chat_template_kwargs": think}, headers=h)
    elif kind == "stop":
        s, _ = call(v1 + "/completions", {"prompt": words(rng, 10), "max_tokens": 32, "stop": ["fox", "\n"]}, headers=h)
    elif kind == "long":
        s, _ = call(v1 + "/completions", {"prompt": words(rng, 900), "max_tokens": 4}, headers=h)
    else:
        s, _ = call(v1 + "/chat/completions", {"messages": "not a list"}, headers=h)
        return "bad ok" if s == 400 else f"bad {s}"
    return "ok" if s == 200 else f"{kind} {s}"


def stats(url):
    try:
        return call(url + "/stats")[1]
    except OSError:
        return None


def rss_mb(pid):
    with open(f"/proc/{pid}/status") as f:
        return next(int(l.split()[1]) for l in f if l.startswith("VmRSS")) / 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="target/release/insystem")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--minutes", type=float, default=2)
    ap.add_argument("--clients", type=int, default=8)
    ap.add_argument("--kill-every-s", type=float, default=20)
    a = ap.parse_args()
    work = tempfile.mkdtemp()
    model = os.path.join(work, "tiny-chat")
    make_model(a.tokenizer, model)
    log = open(os.path.join(work, "soak.log"), "w")
    ports = [free_port(), free_port()]
    urls = [f"http://127.0.0.1:{p}" for p in ports]

    def serve(i):
        return subprocess.Popen([a.bin, "serve", "--model", model, "--addr", f"127.0.0.1:{ports[i]}", "--max-model-len", "2048",
                                 "--kv-cache-gb", "0.25", "--max-num-seqs", "16"], stdout=log, stderr=log)

    engines = [serve(0), serve(1)]
    rp = free_port()
    router = f"http://127.0.0.1:{rp}"
    rtr = subprocess.Popen([a.bin, "router", "--addr", f"127.0.0.1:{rp}", "--engine", urls[0], "--engine", urls[1]], stdout=log, stderr=log)
    failed = []

    def check(name, ok, detail=""):
        print(("ok   " if ok else "FAIL ") + name + ("" if ok else f": {detail}"), flush=True)
        if not ok:
            failed.append(name)

    try:
        for u, p in zip(urls, engines):
            wait_ready(u, p)
        for _ in range(100):
            try:
                if call(router + "/health")[0] == 200:
                    break
            except OSError:
                time.sleep(0.1)
        end = time.time() + a.minutes * 60
        outcomes = collections.Counter()
        # Failures while engine 1 is down or restarting are expected for requests it held.
        chaos = collections.Counter()
        down = threading.Event()
        lock = threading.Lock()

        def client(c):
            rng = random.Random(c)
            n = 0
            while time.time() < end:
                session = f"c{c}-s{n // 5}"
                n += 1
                was_down = down.is_set()
                try:
                    r = one(rng, router + "/v1", session)
                except (OSError, urllib.error.URLError) as e:
                    r = f"error {type(e).__name__}"
                with lock:
                    (chaos if (was_down or down.is_set()) and r not in ("ok", "bad ok") else outcomes)[r] += 1

        threads = [threading.Thread(target=client, args=(c,)) for c in range(a.clients)]
        for t in threads:
            t.start()
        rss = []
        kills = 0
        next_kill = time.time() + a.kill_every_s
        while time.time() < end:
            time.sleep(1)
            rss.append(rss_mb(engines[0].pid))
            if time.time() >= next_kill and time.time() < end - a.kill_every_s / 2:
                down.set()
                engines[1].kill()
                engines[1].wait()
                kills += 1
                time.sleep(2)
                engines[1] = serve(1)
                wait_ready(urls[1], engines[1])
                # The router retries a down engine after a while; give it that long.
                time.sleep(6)
                down.clear()
                next_kill = time.time() + a.kill_every_s
        for t in threads:
            t.join(120)
        total = sum(outcomes.values())
        print(f"{total} requests, {kills} kills; outcomes {dict(outcomes)}; during chaos {dict(chaos)}")
        good = outcomes["ok"] + outcomes["bad ok"]
        check("requests succeed outside chaos", total > 0 and good == total, dict(outcomes))
        check("engine killed and replaced", kills >= 1 or a.minutes * 60 < 1.5 * a.kill_every_s, kills)
        time.sleep(1)
        for u in urls:
            s = stats(u)
            check(f"{u} idle after load", s is not None and s["running"] == 0 and s["waiting"] == 0 and s["inflight_steps"] == 0, s)
            m = str(call(u + "/metrics")[1])
            check(f"{u} holds no requests", "insystem_requests_in_flight 0" in m, [l for l in m.splitlines() if "in_flight" in l])
        # Memory: the second half of the run grows by less than a tenth of the first half's level.
        half = rss[len(rss) // 2:]
        if len(half) >= 4:
            check("survivor memory flat", max(half) - half[0] < 0.1 * half[0] + 16, (rss[0], half[0], max(half)))
        s = call(router + "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2})[0]
        check("router serves after the run", s == 200, s)
    finally:
        for p in (*engines, rtr):
            if p.poll() is None:
                p.kill()
        log.close()
        if failed:
            print(open(os.path.join(work, "soak.log")).read()[-3000:])
    print(f"{len(failed)} failed" if failed else "all passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
