#!/usr/bin/env python3
"""One OpenAI-compatible server measured on the bench's workload: the corpus's first requests, rendered once with the
model's chat template, sent to /v1/completions at a fixed number in flight, greedy, streamed.

  tools/baseline.py --url http://127.0.0.1:8000 --served NAME --model MODEL_DIR --requests FILE
                    [--limit 4] [--concurrency 4] [--max-tokens 200]

The workload runs twice and the second pass is reported: output tokens per second, and the median time between a
sequence's tokens while every sequence is decoding."""
import argparse
import json
import statistics
import threading
import time
import urllib.request


def stream(url, served, prompt, max_tokens):
    """(the arrival time of each streamed chunk that carries text, the completion tokens the server counted)."""
    body = {"model": served, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}}
    req = urllib.request.Request(url + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    times, tokens = [], 0
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                tokens = d["usage"]["completion_tokens"]
            if any(c.get("text") for c in d.get("choices") or []):
                times.append(time.perf_counter())
    return times, tokens


def run(a, prompts):
    out, lock, todo = [], threading.Lock(), list(enumerate(prompts))

    def work():
        while True:
            with lock:
                if not todo:
                    return
                i, p = todo.pop(0)
            t0 = time.perf_counter()
            times, tokens = stream(a.url, a.served, p, a.max_tokens)
            with lock:
                out.append((t0, times, tokens))
    t0 = time.perf_counter()
    threads = [threading.Thread(target=work) for _ in range(a.concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    start = max(times[0] for _, times, _ in out)          # every sequence is decoding from here ...
    end = min(times[-1] for _, times, _ in out)           # ... to here
    gaps = [b - x for _, times, _ in out for x, b in zip(times, times[1:]) if start <= x and b <= end]
    total = sum(n for _, _, n in out)
    return {"requests": len(out), "output_tokens": total, "seconds": round(wall, 3),
            "output_tokens_per_s": round(total / wall, 1),
            "ttft_ms_median": round(1e3 * statistics.median(times[0] - t for t, times, _ in out), 1),
            "token_gap_ms_median": round(1e3 * statistics.median(gaps), 3) if gaps else None,
            "decode_tokens_per_s": round(len(gaps) / (end - start), 1) if gaps and end > start else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--served", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--requests", required=True)
    ap.add_argument("--limit", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=200)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    rows = [r for r in map(json.loads, open(a.requests)) if r.get("messages")][:a.limit]
    prompts = [tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True) for r in rows]
    run(a, prompts)
    print(json.dumps(run(a, prompts)))


if __name__ == "__main__":
    main()
