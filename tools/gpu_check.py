"""GPU checks of startup timing, the disk tier and the drain handoff, on one GPU with a real model.
Answers are greedy and compared with the same engine computing them.

    python tools/gpu_check.py --bin target/release/insystem --model openai/gpt-oss-20b -- ENGINE_ARGS...

ENGINE_ARGS go to every engine (e.g. --device cuda --kernels DIR). Two engines share the GPU in
the handoff check, each with --gpu-memory-utilization 0.45: gpt-oss-20b needs an H200 for that.
"""

import argparse
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

FAILED = []


def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def call(url, body=None, headers=None):
    """(status, parsed JSON or text) for a request."""
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data, {"content-type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            status, raw = r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        status, raw = e.code, e.read().decode()
    try:
        return status, json.loads(raw)
    except json.JSONDecodeError:
        return status, raw


def wait_ready(url, proc, log):
    for _ in range(1800):
        if proc.poll() is not None:
            sys.exit(f"{url} exited:\n" + open(log).read()[-3000:])
        try:
            if call(url + "/ready")[0] == 200:
                return
        except OSError:
            pass
        time.sleep(1)
    sys.exit(f"{url} not ready after 30 minutes")


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else f": {detail}"), flush=True)
    if not ok:
        FAILED.append(name)


def metric(url, name):
    """Sum of a Prometheus series' samples whose name and labels start with `name`."""
    text = call(url + "/metrics")[1]
    return sum(float(l.rsplit(" ", 1)[1]) for l in text.splitlines() if l.startswith(name))


def chat(url, text, headers=None, **extra):
    body = {"messages": [{"role": "user", "content": text}], "max_tokens": 16, "temperature": 0, "ignore_eos": True,
            "logprobs": True, "top_logprobs": 2, **extra}
    return call(url + "/v1/chat/completions", body, headers)


def cached(r):
    return r["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)


def same(want, got):
    """The same message, or one that first differs where `want`'s top two were within bf16 noise."""
    if want["choices"][0]["message"] == got["choices"][0]["message"]:
        return True
    for w, g in zip(want["choices"][0]["logprobs"]["content"], got["choices"][0]["logprobs"]["content"]):
        if w["token"] != g["token"]:
            top = w["top_logprobs"]
            margin = top[0]["logprob"] - top[1]["logprob"] if len(top) > 1 else float("inf")
            print(f"  first difference {w['token']!r} vs {g['token']!r}, margin {margin:.3f}")
            return margin < 0.1
    return False


def prompt(i, steps):
    return " ".join(f"step {j} of task {i}: read the file, run the tests, fix the failure." for j in range(steps))


def startup(log):
    lines = [l.strip() for l in open(log) if l.startswith("startup ")]
    for l in lines:
        print("  " + l)
    check("startup stages logged", lines and "ready_s=" in lines[-1], lines)


def disk_tier(url, prompts):
    """Prompts past the store's memory spill to disk; asked again, they load back with the same answer."""
    first = [chat(url, prompt(i, 200)) for i in range(prompts)]
    check("first pass answered", all(s == 200 for s, _ in first), [r for s, r in first if s != 200][:1])
    time.sleep(2)  # the disk writer runs off the step loop
    spilled = metric(url, "insystem_kv_disk_blocks")
    check("blocks spilled to disk", spilled > 0, spilled)
    again = [chat(url, prompt(i, 200)) for i in range(prompts)]
    loaded = metric(url, 'insystem_kv_store_loaded_blocks_total{medium="disk"}')
    check("blocks loaded back from disk", loaded > 0, loaded)
    hits = sum(cached(r) > 0 for _, r in again)
    check("second pass hits the cache", hits == prompts, hits)
    matched = sum(same(a, b) for (_, a), (_, b) in zip(first, again))
    check("same answers from disk", matched == prompts, f"{matched} of {prompts}")


def handoff(a, b, router, procs, router_log):
    """SIGTERM the engine holding a session: its next turn runs on the other engine from the KV
    fetched there, with the answer computing gives."""
    text = prompt(0, 60)
    status, r = chat(router, text, {"x-session-id": "s1"})
    check("session placed", status == 200, r)
    routed = [l for l in open(router_log) if l.startswith("routed ") and "session=s1" in l]
    holder = re.search(r"engine=(\S+)", routed[-1]).group(1) if routed else a
    old, new, old_proc = (a, b, procs[0]) if holder == a else (b, a, procs[1])
    first = r["usage"]["prompt_tokens"]
    old_proc.send_signal(signal.SIGTERM)
    time.sleep(1.0)
    status, got = chat(router, text + " Now run them again.", {"x-session-id": "s1"})
    check("moved session resumes from the drained engine's KV", status == 200 and cached(got) >= first - 64, (status, got))
    status, want = chat(new, text + " Now run them again.", cache_salt="fresh")
    check("same answer as computing", status == 200 and same(want, got), (got, want))
    check("drained engine still serves kv", call(old + "/kv/info")[0] == 200)


def attention(url):
    """Attention probes ran in both layer kinds, and each probe's mass on blocks and sinks sums to 1."""
    a = call(url + "/stats")[1].get("attention") or {}
    for kind in ("full", "window"):
        k = a.get(kind, {})
        n, total = k.get("probes", 0), sum(k.get("mass_by_distance", [])) + k.get("sink_logit_mass", 0)
        check(f"attention probes ({kind})", n > 0 and abs(total - n) < 1e-2 * n, k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", type=int, default=8)
    ap.add_argument("engine_args", nargs="*")
    a = ap.parse_args()
    work = tempfile.mkdtemp()
    log, router_log = os.path.join(work, "engines.log"), os.path.join(work, "router.log")
    out, rout = open(log, "w"), open(router_log, "w")
    common = [a.bin, "serve", "--model", a.model, "--max-model-len", "16384", *a.engine_args]
    procs = []

    def engine(*extra):
        p = port()
        procs.append(subprocess.Popen([*common, "--addr", f"127.0.0.1:{p}", *extra], stdout=out, stderr=out))
        return f"http://127.0.0.1:{p}", procs[-1]

    try:
        print("== startup and disk tier", flush=True)
        # A store too small for the prompts and a GPU cache too small to keep them: the second
        # pass can only find them on disk.
        url, proc = engine("--kv-cache-gb", "1", "--kv-store-gb", "0.25", "--kv-disk-gb", "8", "--kv-disk-dir", os.path.join(work, "disk"))
        wait_ready(url, proc, log)
        startup(log)
        disk_tier(url, a.prompts)
        attention(url)
        proc.kill()
        proc.wait()

        print("== drain handoff", flush=True)
        pa, pb = port(), port()
        shared = ["--gpu-memory-utilization", "0.45", "--kv-store-gb", "1", "--drain-grace-s", "60"]
        # One at a time: an engine sizes its KV cache from the drop in free GPU memory while it
        # loads, which would also count the other engine's load.
        for mine, peer in ((pa, pb), (pb, pa)):
            procs.append(subprocess.Popen([*common, "--addr", f"127.0.0.1:{mine}", "--kv-peer-dns", f"localhost:{peer}", *shared], stdout=out, stderr=out))
            wait_ready(f"http://127.0.0.1:{mine}", procs[-1], log)
        ea, eb = f"http://127.0.0.1:{pa}", f"http://127.0.0.1:{pb}"
        rp = port()
        procs.append(subprocess.Popen([a.bin, "router", "--addr", f"127.0.0.1:{rp}", "--engine", ea, "--engine", eb], stdout=rout, stderr=rout))
        router = f"http://127.0.0.1:{rp}"
        for _ in range(100):
            try:
                if call(router + "/health")[0] == 200:
                    break
            except OSError:
                time.sleep(0.1)
        handoff(ea, eb, router, (procs[-3], procs[-2]), router_log)
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
        out.close()
        rout.close()
        if FAILED:
            print(open(log).read()[-4000:])
    print(f"{len(FAILED)} failed" if FAILED else "all passed")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
