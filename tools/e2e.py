"""End-to-end test of a running server: builds a small random Qwen3 with a real tokenizer, serves
it behind the router, and checks every API the server offers, then a graceful drain.

    python tools/e2e.py --bin target/release/insystem --tokenizer DIR

DIR holds a Qwen3 tokenizer (tokenizer.json, tokenizer_config.json, config.json,
generation_config.json). The weights are random, so replies are noise: any JSON or tool call
in them is there because the grammar put it there.
"""

import argparse
import http.server
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

import numpy as np


def bf16(a):
    """float32 array → bf16 bytes (round to nearest even)."""
    u = a.astype(np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16).tobytes()


def write_safetensors(path, tensors):
    header, offset, blobs = {}, 0, []
    for name, arr in tensors.items():
        b = bf16(arr)
        header[name] = {"dtype": "BF16", "shape": list(arr.shape), "data_offsets": [offset, offset + len(b)]}
        offset += len(b)
        blobs.append(b)
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(len(h).to_bytes(8, "little") + h)
        for b in blobs:
            f.write(b)


def make_model(tok_dir, out):
    """A 2-layer Qwen3 with the vocabulary of the tokenizer in `tok_dir`."""
    src = json.load(open(os.path.join(tok_dir, "config.json")))
    h, inter, layers, heads, kv, hd = 64, 128, 2, 4, 2, 16
    cfg = {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "vocab_size": src["vocab_size"], "hidden_size": h,
           "intermediate_size": inter, "num_hidden_layers": layers, "num_attention_heads": heads, "num_key_value_heads": kv,
           "head_dim": hd, "max_position_embeddings": 16384, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
           "tie_word_embeddings": True, "torch_dtype": "bfloat16", "bos_token_id": src.get("bos_token_id"),
           "eos_token_id": src.get("eos_token_id")}
    os.makedirs(out, exist_ok=True)
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"))
    for f in ["tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja"]:
        if os.path.exists(os.path.join(tok_dir, f)):
            shutil.copy(os.path.join(tok_dir, f), out)
    rng = np.random.default_rng(0)
    w = lambda *s: rng.normal(0, 0.08, s).astype(np.float32)
    ones = lambda n: np.ones(n, np.float32)
    t = {"model.embed_tokens.weight": w(cfg["vocab_size"], h), "model.norm.weight": ones(h)}
    for i in range(layers):
        p = f"model.layers.{i}."
        t.update({p + "input_layernorm.weight": ones(h), p + "post_attention_layernorm.weight": ones(h),
                  p + "self_attn.q_proj.weight": w(heads * hd, h), p + "self_attn.k_proj.weight": w(kv * hd, h),
                  p + "self_attn.v_proj.weight": w(kv * hd, h), p + "self_attn.o_proj.weight": w(h, heads * hd),
                  p + "self_attn.q_norm.weight": ones(hd), p + "self_attn.k_norm.weight": ones(hd),
                  p + "mlp.gate_proj.weight": w(inter, h), p + "mlp.up_proj.weight": w(inter, h),
                  p + "mlp.down_proj.weight": w(h, inter)})
    write_safetensors(os.path.join(out, "model.safetensors"), t)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def call(url, body=None, method=None, headers=None):
    """(status, parsed JSON or text) for a request."""
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data, {"content-type": "application/json", **(headers or {})}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            status, raw = r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        status, raw = e.code, e.read().decode()
    try:
        return status, json.loads(raw)
    except json.JSONDecodeError:
        return status, raw


def stream(url, body):
    """The `data:` payloads of a streamed response, `[DONE]` included."""
    req = urllib.request.Request(url, json.dumps({**body, "stream": True}).encode(), {"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return [line[6:] for line in (l.decode().strip() for l in r) if line.startswith("data: ")]


def wait_ready(url, proc, secs=120):
    for _ in range(secs * 10):
        if proc.poll() is not None:
            sys.exit(f"{url}: server exited with {proc.returncode}")
        try:
            if call(url + "/ready")[0] == 200:
                return
        except OSError:
            pass
        time.sleep(0.1)
    sys.exit(f"{url}: not ready after {secs}s")


FAILED = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else f": {detail}"))
    if not ok:
        FAILED.append(name)


SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}, "color": {"enum": ["red", "green", "blue"]}},
          "required": ["ok", "color"], "additionalProperties": False}
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather in a city",
          "parameters": {"type": "object", "properties": {"unit": {"enum": ["c", "f"]}}, "required": ["unit"], "additionalProperties": False}}},
         {"type": "function", "function": {"name": "noop", "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}}]


def run_checks(engine, router):
    v1 = router + "/v1"
    status, models = call(v1 + "/models")
    check("models", status == 200 and models["data"], models)

    # Completions: text and token-id prompts, length and usage.
    status, r = call(v1 + "/completions", {"prompt": "Hello", "max_tokens": 5, "ignore_eos": True})
    check("completion", status == 200 and r["usage"]["completion_tokens"] == 5 and r["choices"][0]["finish_reason"] == "length", r)
    status, r = call(v1 + "/completions", {"prompt": [1, 2, 3], "max_tokens": 3, "ignore_eos": True})
    check("completion token ids", status == 200 and r["usage"]["prompt_tokens"] == 3, r)
    events = stream(v1 + "/completions", {"prompt": "Hi", "max_tokens": 4, "ignore_eos": True})
    check("completion stream", events[-1] == "[DONE]" and len(events) >= 3, events)

    # Chat: plain, streamed, seeded sampling repeatable.
    msgs = [{"role": "user", "content": "Say hi"}]
    status, r = call(v1 + "/chat/completions", {"messages": msgs, "max_tokens": 8})
    check("chat", status == 200 and r["choices"][0]["message"]["role"] == "assistant", r)
    events = stream(v1 + "/chat/completions", {"messages": msgs, "max_tokens": 8, "ignore_eos": True})
    deltas = [json.loads(e) for e in events if e != "[DONE]"]
    check("chat stream", events[-1] == "[DONE]" and deltas[-1]["choices"][0]["finish_reason"] == "length", events[-3:])
    a = call(v1 + "/chat/completions", {"messages": msgs, "max_tokens": 8, "temperature": 1.0, "seed": 7})[1]
    b = call(v1 + "/chat/completions", {"messages": msgs, "max_tokens": 8, "temperature": 1.0, "seed": 7})[1]
    check("seeded sampling repeats", a["choices"][0]["message"] == b["choices"][0]["message"], (a, b))

    # Log-probabilities: greedy picks the most likely token, so it heads its own alternatives.
    status, r = call(v1 + "/chat/completions", {"messages": msgs, "max_tokens": 6, "temperature": 0, "ignore_eos": True, "logprobs": True, "top_logprobs": 3})
    lp = r["choices"][0].get("logprobs", {}).get("content", []) if status == 200 else []
    check("chat logprobs", len(lp) == 6 and all(len(e["top_logprobs"]) == 3 and abs(e["top_logprobs"][0]["logprob"] - e["logprob"]) < 1e-4 for e in lp), r)
    status, r = call(v1 + "/completions", {"prompt": "Hello", "max_tokens": 4, "temperature": 0, "ignore_eos": True, "logprobs": 2})
    lp = r["choices"][0].get("logprobs") if status == 200 else None
    check("completion logprobs", lp and len(lp["tokens"]) == 4 and len(lp["token_logprobs"]) == 4 and all(len(t) == 2 for t in lp["top_logprobs"]), r)
    status, r = call(v1 + "/chat/completions", {"messages": msgs, "logprobs": True, "top_logprobs": 50})
    check("400 on too many top_logprobs", status == 400, (status, r))

    # Stop strings: cut at the first one, also when streamed.
    base = {"prompt": "Hello", "max_tokens": 40, "temperature": 0, "ignore_eos": True}
    full = call(v1 + "/completions", base)[1]["choices"][0]["text"]
    stop = full[10:13]
    status, r = call(v1 + "/completions", {**base, "stop": [stop]})
    c = r["choices"][0]
    check("stop string", c["text"] == full[:full.index(stop)] and c["finish_reason"] == "stop", (stop, full, c))
    events = stream(v1 + "/completions", {**base, "stop": stop})
    text = "".join(json.loads(e)["choices"][0]["text"] for e in events if e != "[DONE]")
    check("stop string stream", text == full[:full.index(stop)], (text, full))

    # Several choices: each its own draw, streamed with their indexes.
    status, r = call(v1 + "/chat/completions", {"messages": msgs, "max_tokens": 8, "n": 3, "seed": 1})
    ch = r.get("choices", []) if status == 200 else []
    check("n choices", [c["index"] for c in ch] == [0, 1, 2] and len({c["message"]["content"] for c in ch}) > 1, r)
    events = stream(v1 + "/completions", {"prompt": "Hi", "max_tokens": 5, "ignore_eos": True, "n": 2})
    idx = {json.loads(e)["choices"][0]["index"] for e in events if e != "[DONE]"}
    check("n choices stream", idx == {0, 1} and events[-1] == "[DONE]", events[-3:])

    # Structured output: the random model can only produce these through the grammar.
    for rf in [{"type": "json_object"}, {"type": "json_schema", "json_schema": {"name": "s", "schema": SCHEMA}}]:
        body = {"messages": msgs, "max_tokens": 200, "temperature": 0, "response_format": rf, "chat_template_kwargs": {"enable_thinking": False}}
        status, r = call(v1 + "/chat/completions", body)
        content = r["choices"][0]["message"].get("content") if status == 200 else None
        try:
            parsed = json.loads(content)
        except (TypeError, json.JSONDecodeError):
            parsed = None
        if rf["type"] == "json_object":
            # Any string may be endless here, so a cut-off reply only has to have started an object.
            ok = isinstance(parsed, dict) or (r["choices"][0]["finish_reason"] == "length" and (content or "").lstrip().startswith("{"))
        else:
            ok = isinstance(parsed, dict) and set(parsed) == {"ok", "color"} and isinstance(parsed["ok"], bool) and parsed["color"] in ("red", "green", "blue")
        check(f"response_format {rf['type']}", ok, r)
        text = "".join((json.loads(e)["choices"][0]["delta"].get("content") or "") for e in stream(v1 + "/chat/completions", body) if e != "[DONE]")
        check(f"response_format {rf['type']} stream", text == content, (text, content))

    for tc, names in [("required", {"get_weather", "noop"}), ({"type": "function", "function": {"name": "get_weather"}}, {"get_weather"})]:
        body = {"messages": msgs, "tools": TOOLS, "tool_choice": tc, "parallel_tool_calls": False, "max_tokens": 200, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
        status, r = call(v1 + "/chat/completions", body)
        c = r["choices"][0] if status == 200 else {}
        calls = c.get("message", {}).get("tool_calls") or []
        ok = c.get("finish_reason") == "tool_calls" and len(calls) == 1 and all(x["function"]["name"] in names and isinstance(json.loads(x["function"]["arguments"]), dict) for x in calls)
        check(f"tool_choice {tc if isinstance(tc, str) else 'named'}", bool(ok), r)

    # Responses API: items in and out, streamed as typed events.
    rbody = {"instructions": "Be brief.", "input": [{"role": "user", "content": [{"type": "input_text", "text": "Weather?"}]}],
             "tools": [{"type": "function", **t["function"]} for t in TOOLS], "tool_choice": "required", "parallel_tool_calls": False,
             "max_output_tokens": 200, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    status, r = call(v1 + "/responses", rbody)
    calls = [o for o in r.get("output", []) if o["type"] == "function_call"] if status == 200 else []
    check("responses tool call", r.get("status") == "completed" and len(calls) == 1 and isinstance(json.loads(calls[0]["arguments"]), dict), r)
    follow = {**rbody, "tool_choice": "auto", "max_output_tokens": 6,
              "input": rbody["input"] + calls + [{"type": "function_call_output", "call_id": c["call_id"], "output": "sunny"} for c in calls]}
    follow.pop("tools")
    status, r = call(v1 + "/responses", follow)
    check("responses with history", status == 200 and r["status"] in ("completed", "incomplete") and r["usage"]["total_tokens"] > 0, r)
    req = urllib.request.Request(v1 + "/responses", json.dumps({**follow, "stream": True}).encode(), {"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        evs = [json.loads(l.decode()[6:]) for l in resp if l.decode().startswith("data: ")]
    kinds = [e["type"] for e in evs]
    strip = lambda items: [{k: v for k, v in o.items() if k != "id"} for o in items]
    done = evs[-1].get("response", {}) if evs else {}
    ok = kinds[:2] == ["response.created", "response.in_progress"] and kinds[-1] in ("response.completed", "response.incomplete") \
        and [e["sequence_number"] for e in evs] == list(range(len(evs))) and strip(done.get("output", [])) == strip(r["output"])
    check("responses stream", ok, kinds)
    status, r = call(v1 + "/responses", {"input": "hi", "previous_response_id": "resp_1"})
    check("400 on previous_response_id", status == 400, r)

    for name, body in [("unknown response_format", {"messages": msgs, "response_format": {"type": "xml"}}),
                       ("unknown tool_choice", {"messages": msgs, "tools": TOOLS, "tool_choice": {"type": "function", "function": {"name": "nope"}}}),
                       ("missing messages", {})]:
        status, r = call(v1 + "/chat/completions", body)
        check(f"400 on {name}", status == 400 and "error" in r, (status, r))

    # Sessions stick to an engine through the router.
    for _ in range(2):
        call(v1 + "/completions", {"prompt": "x", "max_tokens": 1}, headers={"x-session-id": "s1"})
    status, r = call(router + "/router/stats")
    check("router sessions", status == 200 and r["sessions"] >= 1, r)

    # Operations on the engine itself.
    status, r = call(engine + "/admin/plan", {"num_speculative_tokens": 2}, method="POST")
    check("set plan", status == 200 and r["num_speculative_tokens"] == 2 and r["version"] == 1, r)
    status, r = call(engine + "/admin/plan")
    check("get plan", status == 200 and r["plan"]["version"] == 1, r)
    status, r = call(engine + "/stats")
    check("stats", status == 200 and r["steps"] > 0, str(r)[:200])
    status, r = call(engine + "/metrics")
    series = {line.split(" ")[0]: float(line.split(" ")[1]) for line in str(r).splitlines() if line and not line.startswith("#")}
    ok = status == 200 and series.get("insystem_time_to_first_token_seconds_count", 0) > 0 and series.get("insystem_generation_tokens_total", 0) > 0 \
        and series.get('insystem_http_responses_total{path="/v1/chat/completions",code="400"}', 0) >= 3 and "insystem_kv_cache_usage_ratio" in series
    check("prometheus metrics", ok, str(r)[:500])
    status, r = call(engine + "/kv/info")
    check("kv info", status == 200 and r["block_size"] > 0, r)


def drain(engine, proc):
    """SIGTERM while a request runs: the request finishes, readiness drops, the process exits 0."""
    out = {}
    t = threading.Thread(target=lambda: out.update(r=call(engine + "/v1/completions", {"prompt": "x", "max_tokens": 1500, "ignore_eos": True})))
    t.start()
    time.sleep(1.0)
    proc.send_signal(signal.SIGTERM)
    time.sleep(0.5)
    try:
        ready = call(engine + "/ready")[0]
    except OSError:
        ready = None
    check("not ready while draining", ready == 503, ready)
    t.join(120)
    status, r = out.get("r", (None, None))
    check("in-flight request finishes", status == 200 and r["usage"]["completion_tokens"] == 1500, (status, str(r)[:200]))
    try:
        code = proc.wait(60)
    except subprocess.TimeoutExpired:
        code = "timeout"
    check("exits 0 after drain", code == 0, code)


def overload(engine, router):
    """One slot, no queue, a 1 s timeout: a second request is refused 429 (also through the
    router), and the long one is cut off by the timeout."""
    out = {}

    def long():
        try:
            out["events"] = stream(engine + "/v1/completions", {"prompt": "x", "max_tokens": 8000, "ignore_eos": True})
        except OSError as e:
            out["events"] = [str(e)]
    t = threading.Thread(target=long)
    t.start()
    time.sleep(0.3)
    req = urllib.request.Request(engine + "/v1/completions", json.dumps({"prompt": "y", "max_tokens": 1}).encode(), {"content-type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=30)
        status, retry = 200, None
    except urllib.error.HTTPError as e:
        status, retry = e.code, e.headers.get("retry-after")
    check("429 when full", status == 429 and retry == "1", (status, retry))
    status, r = call(router + "/v1/completions", {"prompt": "y", "max_tokens": 1})
    check("429 through the router", status == 429, (status, r))
    t.join(60)
    events = out.get("events", [])
    check("timeout ends the stream", len(events) >= 2 and "timed out" in events[-2] and events[-1] == "[DONE]", events[-2:])
    status, r = call(engine + "/v1/completions", {"prompt": "y", "max_tokens": 8000, "ignore_eos": True})
    check("504 on timeout", status == 504, (status, str(r)[:200]))
    status, r = call(engine + "/v1/completions", {"prompt": "y", "max_tokens": 2})
    check("serves again after timeouts", status == 200, (status, r))
    status, m = call(engine + "/metrics")
    check("timeouts counted", 'insystem_requests_finished_total{reason="timeout"} 2' in str(m), str(m)[:300])


SPANS = []


class Collector(http.server.BaseHTTPRequestHandler):
    """An OpenTelemetry collector that keeps the spans posted to it."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        for rs in body["resourceSpans"]:
            service = next(a["value"]["stringValue"] for a in rs["resource"]["attributes"] if a["key"] == "service.name")
            for ss in rs["scopeSpans"]:
                SPANS.extend({**sp, "service": service} for sp in ss["spans"])
        self.send_response(200)
        self.end_headers()

    def log_message(self, *a):
        pass


def traces(router):
    """A request through the router joins the caller's trace: the router's span is the caller's
    child and the engine's span the router's."""
    trace, parent = "4bf92f3577b34da6a3ce929d0e0e4736", "00f067aa0ba902b7"
    call(router + "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 3, "ignore_eos": True},
         headers={"traceparent": f"00-{trace}-{parent}-01"})
    for _ in range(50):
        mine = [sp for sp in SPANS if sp["traceId"] == trace]
        if len(mine) >= 2:
            break
        time.sleep(0.1)
    by = {sp["service"]: sp for sp in mine}
    r, e = by.get("insystem-router", {}), by.get("insystem-engine", {})
    attrs = {a["key"]: a["value"] for a in e.get("attributes", [])}
    ok = r.get("parentSpanId") == parent and e.get("parentSpanId") == r.get("spanId") and attrs.get("gen_ai.usage.output_tokens") == {"intValue": "3"} \
        and any(ev["name"] == "first_token" for ev in e.get("events", []))
    check("trace spans", ok, mine)
    n = len(SPANS)
    call(router + "/v1/completions", {"prompt": "x", "max_tokens": 1}, headers={"traceparent": f"00-{trace}-{parent}-00"})
    time.sleep(1.5)
    check("unsampled traces are not exported", len(SPANS) == n, SPANS[n:])


KEYS = """
[tenants.ops]
keys = ["sk-ops-000001"]
admin = true
[tenants.slow]
keys = ["sk-slow-00001"]
priority = 1
requests_per_minute = 2
"""


def tenants(engine):
    """API keys: open health routes, 401 without a key, 403 on /admin for a non-admin tenant, a
    tenant's requests per minute, and per-tenant metrics."""
    auth = lambda k: {"authorization": f"Bearer {k}"}
    body = {"prompt": "x", "max_tokens": 1}
    check("health needs no key", call(engine + "/health")[0] == 200)
    status, r = call(engine + "/v1/completions", body)
    check("401 without a key", status == 401, (status, r))
    check("401 with a wrong key", call(engine + "/v1/completions", body, headers=auth("sk-nope-00000"))[0] == 401)
    check("403 on admin for a tenant", call(engine + "/admin/plan", headers=auth("sk-slow-00001"))[0] == 403)
    check("admin tenant reaches admin", call(engine + "/admin/plan", headers=auth("sk-ops-000001"))[0] == 200)
    codes = [call(engine + "/v1/completions", body, headers=auth("sk-slow-00001"))[0] for _ in range(3)]
    check("requests per minute", codes == [200, 200, 429], codes)
    req = urllib.request.Request(engine + "/v1/completions", json.dumps(body).encode(), {"content-type": "application/json", **auth("sk-slow-00001")})
    try:
        urllib.request.urlopen(req, timeout=30)
        retry = None
    except urllib.error.HTTPError as e:
        retry = e.headers.get("retry-after")
    check("retry-after is the wait", retry is not None and 1 <= int(retry) <= 30, retry)
    check("other tenants unaffected", call(engine + "/v1/completions", body, headers=auth("sk-ops-000001"))[0] == 200)
    m = str(call(engine + "/metrics")[1])
    ok = 'insystem_tenant_requests_total{tenant="slow"} 2' in m and 'insystem_tenant_rejected_total{tenant="slow",limit="requests_per_minute"} 2' in m
    check("tenant metrics", ok, [l for l in m.splitlines() if "tenant" in l])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="target/release/insystem")
    ap.add_argument("--tokenizer", required=True)
    a = ap.parse_args()
    work = tempfile.mkdtemp()
    model = os.path.join(work, "tiny-chat")
    make_model(a.tokenizer, model)
    ep, rp, sp, srp, tp = free_port(), free_port(), free_port(), free_port(), free_port()
    engine, router = f"http://127.0.0.1:{ep}", f"http://127.0.0.1:{rp}"
    log = open(os.path.join(work, "engine.log"), "w")
    collector = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Collector)
    threading.Thread(target=collector.serve_forever, daemon=True).start()
    otlp = ["--otlp-endpoint", f"http://127.0.0.1:{collector.server_address[1]}"]
    eng = subprocess.Popen([a.bin, "serve", "--model", model, "--addr", f"127.0.0.1:{ep}", "--max-model-len", "2048", "--kv-cache-gb", "0.5", *otlp], stdout=log, stderr=log)
    rtr = subprocess.Popen([a.bin, "router", "--addr", f"127.0.0.1:{rp}", "--engine", engine, *otlp], stdout=log, stderr=log)
    small, small_router = f"http://127.0.0.1:{sp}", f"http://127.0.0.1:{srp}"
    sml = subprocess.Popen([a.bin, "serve", "--model", model, "--addr", f"127.0.0.1:{sp}", "--max-model-len", "8192", "--kv-cache-gb", "0.5",
                            "--max-num-seqs", "1", "--max-queued-requests", "0", "--request-timeout-s", "1"], stdout=log, stderr=log)
    srtr = subprocess.Popen([a.bin, "router", "--addr", f"127.0.0.1:{srp}", "--engine", small], stdout=log, stderr=log)
    keys = os.path.join(work, "keys.toml")
    open(keys, "w").write(KEYS)
    keyed = f"http://127.0.0.1:{tp}"
    ten = subprocess.Popen([a.bin, "serve", "--model", model, "--addr", f"127.0.0.1:{tp}", "--max-model-len", "2048", "--kv-cache-gb", "0.5", "--api-keys", keys], stdout=log, stderr=log)
    try:
        wait_ready(engine, eng)
        for _ in range(100):
            try:
                if call(router + "/health")[0] == 200:
                    break
            except OSError:
                time.sleep(0.1)
        run_checks(engine, router)
        traces(router)
        drain(engine, eng)
        wait_ready(small, sml)
        overload(small, small_router)
        wait_ready(keyed, ten)
        tenants(keyed)
    finally:
        for p in (eng, rtr, sml, srtr, ten):
            if p.poll() is None:
                p.kill()
        log.close()
        if FAILED:
            print(open(os.path.join(work, "engine.log")).read()[-3000:])
    print(f"{len(FAILED)} failed" if FAILED else "all passed")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
