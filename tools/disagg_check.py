"""Disaggregated serving on one machine: a prefill engine, a decode engine and a router, each
answer compared with the prefill engine's own, and the decode engine's KV reads checked to be
in place (`path=shared`, or `path=device` between GPUs).

    python tools/disagg_check.py --bin target/release/insystem --model DIR -- ENGINE_ARGS...
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request


def port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def call(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def wait(url, proc, log):
    for _ in range(1800):
        if proc.poll() is not None:
            sys.exit(f"{url} exited:\n" + open(log).read()[-3000:])
        try:
            if urllib.request.urlopen(url + "/ready", timeout=2).status == 200:
                return
        except OSError:
            time.sleep(1)
    sys.exit(f"{url} not ready")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", type=int, default=8)
    ap.add_argument("engine_args", nargs="*")
    a = ap.parse_args()
    work = tempfile.mkdtemp()
    log = os.path.join(work, "engines.log")
    out = open(log, "w")
    pp, dp, rp = port(), port(), port()
    pre, dec, rtr = (f"http://127.0.0.1:{p}" for p in (pp, dp, rp))
    common = ["serve", "--model", a.model, *a.engine_args]
    procs = [subprocess.Popen([a.bin, *common, "--addr", f"127.0.0.1:{pp}", "--role", "prefill"], stdout=out, stderr=out)]
    wait(pre, procs[0], log)
    procs.append(subprocess.Popen([a.bin, *common, "--addr", f"127.0.0.1:{dp}", "--kv-peer", pre], stdout=out, stderr=out))
    wait(dec, procs[1], log)
    procs.append(subprocess.Popen([a.bin, "router", "--addr", f"127.0.0.1:{rp}", "--engine", dec, "--prefill", pre], stdout=out, stderr=out))
    time.sleep(2)
    failed = 0
    try:
        for i in range(a.prompts):
            text = " ".join(f"step {j} of task {i}: read the file, run the tests, fix the failure." for j in range(40 * (i + 1)))
            body = {"messages": [{"role": "user", "content": text}], "max_tokens": 16, "temperature": 0, "ignore_eos": True, "logprobs": True, "top_logprobs": 2}
            want = call(pre + "/v1/chat/completions", body)
            t0 = time.time()
            got = call(rtr + "/v1/chat/completions", body)
            same = got["choices"][0]["message"] == want["choices"][0]["message"]
            if not same:
                # A divergence where the reference's top two were within bf16 noise is a near-tie.
                for w, g in zip(want["choices"][0]["logprobs"]["content"], got["choices"][0]["logprobs"]["content"]):
                    if w["token"] != g["token"]:
                        top = w["top_logprobs"]
                        margin = top[0]["logprob"] - top[1]["logprob"] if len(top) > 1 else float("inf")
                        print(f"  first difference {w['token']!r} vs {g['token']!r}, margin {margin:.3f}")
                        same = margin < 0.1
                        break
            cached = got["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
            print(f"{'ok  ' if same else 'FAIL'} prompt {i}: {got['usage']['prompt_tokens']} tokens, {cached} from the prefill engine, {time.time() - t0:.2f}s")
            if not same:
                print("  prefill engine:", json.dumps(want["choices"][0]["message"].get("content")))
                print("  router:        ", json.dumps(got["choices"][0]["message"].get("content")))
            failed += not same
        out.flush()
        fetched = [l.strip() for l in open(log) if l.startswith("kv fetched")]
        shared = [l for l in fetched if " path=shared " in l or " path=device " in l]
        print("\n".join(fetched[-3:]))
        if len(shared) < a.prompts:
            print(f"FAIL only {len(shared)} of {a.prompts} fetches read in place")
            failed += 1
    finally:
        for p in procs:
            p.kill()
        out.close()
    print("all passed" if not failed else f"{failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
