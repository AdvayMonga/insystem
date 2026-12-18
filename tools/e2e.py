"""End-to-end test of a running server: builds a small random Qwen3 with a real tokenizer, serves
it behind the router, and checks every API the server offers, then a graceful drain.

    python tools/e2e.py --bin target/release/insystem --tokenizer DIR

DIR holds a Qwen3 tokenizer (tokenizer.json, tokenizer_config.json, config.json,
generation_config.json). The weights are random, so replies are noise: any JSON or tool call
in them is there because the grammar put it there.
"""

import argparse
import json
import os
import re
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
TRACEPARENT = re.compile(r"^00-[0-9a-f]{32}-[0-9a-f]{16}-[0-9a-f]{2}$")


def traceparent_of(url, body, headers=None):
    """The `traceparent` a POST's response carries."""
    req = urllib.request.Request(url, json.dumps(body).encode(), {"content-type": "application/json", **(headers or {})})
    with urllib.request.urlopen(req, timeout=120) as r:
        r.read()
        return r.headers.get("traceparent")


def lines_with(log_path, needle):
    time.sleep(0.2)
    return [l.strip() for l in open(log_path) if needle in l]


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else f": {detail}"))
    if not ok:
        FAILED.append(name)


SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}, "color": {"enum": ["red", "green", "blue"]}},
          "required": ["ok", "color"], "additionalProperties": False}
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather in a city",
          "parameters": {"type": "object", "properties": {"unit": {"enum": ["c", "f"]}}, "required": ["unit"], "additionalProperties": False}}},
         {"type": "function", "function": {"name": "noop", "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}}]


def tracing(engine, router, log_path):
    """A caller's traceparent goes through the router to the engine and back, and both log its
    trace id; a malformed or missing one is replaced by a new one."""
    tid = "4bf92f3577b34da6a3ce929d0e0e4736"
    tp = f"00-{tid}-00f067aa0ba902b7-01"
    got = traceparent_of(router + "/v1/completions", {"prompt": "Hi", "max_tokens": 2}, {"traceparent": tp})
    check("traceparent echoed", got == tp, got)
    lines = lines_with(log_path, f"trace_id={tid}")
    check("trace id in router and engine logs", any(l.startswith("routed ") for l in lines) and any(l.startswith("request ") for l in lines), lines)
    got = traceparent_of(router + "/v1/completions", {"prompt": "Hi", "max_tokens": 1}, {"traceparent": "00-bad-01"})
    check("malformed traceparent replaced", bool(got and TRACEPARENT.match(got)), got)
    got = traceparent_of(engine + "/v1/completions", {"prompt": "Hi", "max_tokens": 1})
    check("engine called directly starts a trace", bool(got and TRACEPARENT.match(got)) and lines_with(log_path, f"trace_id={got[3:35]}"), got)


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
    # Agent hints: speculative_prefill warms the next turn's prompt during the tool call; invalid hints are ignored.
    hints = {"speculative_prefill": True, "priority": 1, "osl": 64}
    body = {"messages": [{"role": "user", "content": " ".join(f"step {i}: read the file, run the tests." for i in range(20))}], "tools": TOOLS,
            "tool_choice": "required", "parallel_tool_calls": False, "max_tokens": 200, "temperature": 0, "cache_salt": "agent-hints",
            "chat_template_kwargs": {"enable_thinking": False}, "nvext": {"agent_hints": hints}}
    status, r = call(v1 + "/chat/completions", body)
    msg = r["choices"][0]["message"] if status == 200 else {}
    first = r.get("usage", {}).get("prompt_tokens", 0)
    time.sleep(1.0)
    results = [{"role": "tool", "tool_call_id": c["id"], "content": "sunny"} for c in msg.get("tool_calls") or []]
    status, r = call(v1 + "/chat/completions", {**body, "messages": body["messages"] + [msg] + results, "max_tokens": 1, "nvext": {"agent_hints": {"priority": "high", "osl": -1}}})
    usage = r.get("usage", {}) if status == 200 else {}
    cached = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
    # Unwarmed, the cache stops inside turn 1's prompt: its generation prompt is not how the template renders a past reply.
    check("speculative prefill warms the next turn", bool(results) and cached > first and cached >= usage.get("prompt_tokens", 0) - 48, (first, usage, msg))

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
    full = r.get("attention", {}).get("full", {})
    probes, mass = full.get("probes", 0), sum(full.get("mass_by_distance", []))
    check("attention probes", probes > 0 and abs(mass - probes) < 1e-3 * probes and len(full["cover"]) == 3, str(r.get("attention"))[:300])
    status, r = call(engine + "/metrics")
    series = {line.split(" ")[0]: float(line.split(" ")[1]) for line in str(r).splitlines() if line and not line.startswith("#")}
    ok = status == 200 and series.get("insystem_time_to_first_token_seconds_count", 0) > 0 and series.get("insystem_generation_tokens_total", 0) > 0 \
        and series.get('insystem_http_responses_total{path="/v1/chat/completions",code="400"}', 0) >= 3 and "insystem_kv_cache_usage_ratio" in series \
        and series.get('insystem_attention_probes_total{kind="full"}', 0) > 0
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


def stored_hashes(engine):
    """Block hashes `engine` published as saved to its store, oldest first."""
    out = []
    for e in call(engine + "/kv/events")[1].get("events", []):
        ev = e["event"]
        body = next(iter(ev.values())) if isinstance(ev, dict) and len(ev) == 1 else ev
        if isinstance(body, dict) and body.get("medium") == "store" and "parent_block_hash" in body:
            out.extend(body["block_hashes"])
    return out


def disagg(prefill, decode, router, prefill_proc, log_path):
    """Disaggregated serving: the router runs each prompt on the prefill engine, the decode
    engine fetches its KV and answers exactly as a single engine would, streamed or not; with
    the prefill engine gone the decode engine computes prompts itself."""
    prompt = " ".join(f"step {i}: read the file, run the tests, fix the failure." for i in range(12))
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": 12, "temperature": 0, "ignore_eos": True,
            "chat_template_kwargs": {"enable_thinking": False}}
    status, want = call(prefill + "/v1/chat/completions", body)
    status, got = call(router + "/v1/chat/completions", body, headers={"x-session-id": "d1"})
    cached = got.get("usage", {}).get("prompt_tokens_details", {}).get("cached_tokens", 0) if status == 200 else 0
    ok = status == 200 and got["choices"][0]["message"] == want["choices"][0]["message"] and cached >= got["usage"]["prompt_tokens"] - 16
    check("decode from prefilled KV", ok, (status, cached, got, want))
    text = "".join((json.loads(e)["choices"][0]["delta"].get("content") or "") for e in stream(router + "/v1/chat/completions", {**body, "max_tokens": 12}) if e != "[DONE]")
    check("decode from prefilled KV, streamed", text == want["choices"][0]["message"]["content"], (text, want))
    info = call(prefill + "/kv/info")[1]
    check("prefill role", info.get("role") == "prefill", info)
    fetched = [l.strip() for l in open(log_path) if l.startswith("kv fetched")]
    check("same-machine peer copied store to store", any(" path=store " in l and " blocks=0 " not in l for l in fetched), fetched)
    hashes = stored_hashes(prefill)[:4]
    status, located = call(prefill + "/kv/locate", {"hashes": hashes})
    req = urllib.request.Request(prefill + "/kv/blocks", data=json.dumps({"hashes": hashes}).encode(), headers={"content-type": "application/json"})
    raw = urllib.request.urlopen(req, timeout=30).read()
    entries = len(located.get("located", [])) if status == 200 else -1
    check("store located and served as bytes", entries > 0 and len(raw) > 24 * entries, (status, entries, len(raw), hashes))
    # One trace across router (JSON log), prefill engine, and decode engine with its KV fetch.
    tid = "0af7651916cd43dd8448eb211c80319c"
    traced = {**body, "messages": [{"role": "user", "content": "traced " + prompt}]}
    got = traceparent_of(router + "/v1/chat/completions", traced, {"traceparent": f"00-{tid}-b7ad6b7169203331-01"})
    lines = lines_with(log_path, tid)
    routed = [json.loads(l) for l in lines if l.startswith("{") and json.loads(l)["msg"] == "routed"]
    ok = got and got[3:35] == tid and len(routed) == 1 and routed[0]["prefill"] == prefill and routed[0]["engine"] == decode \
        and sum(l.startswith("request ") for l in lines) == 2 and any(l.startswith("kv fetched ") for l in lines)
    check("one trace across router, prefill and decode", bool(ok), lines)
    status, r = call(decode + "/v1/completions", {"prompt": "x", "max_tokens": 1}, headers={"x-kv-source": "http://127.0.0.1:1"})
    check("unlisted kv source ignored", status == 200, (status, r))
    prefill_proc.kill()
    prefill_proc.wait()
    body2 = {**body, "messages": [{"role": "user", "content": prompt + " again"}]}
    status, r = call(router + "/v1/chat/completions", body2)
    check("decode computes when prefill is down", status == 200 and r["usage"]["completion_tokens"] == 12, (status, r))


def handoff(a, b, router, a_proc, log_path):
    """Scale-down: SIGTERM the engine holding a session, whose next turn then runs on the other
    engine from the KV it fetched there, with the answer computing gives; with the old engine
    killed hard, a moved session's prompt is computed."""
    def turn1(session, topic):
        msgs = [{"role": "user", "content": " ".join(f"{topic} step {i}: read the file, run the tests, fix the failure." for i in range(12))}]
        body = {"messages": msgs, "max_tokens": 8, "temperature": 0, "ignore_eos": True, "chat_template_kwargs": {"enable_thinking": False}}
        status, r = call(router + "/v1/chat/completions", body, headers={"x-session-id": session})
        if status != 200:
            return status, 0, body
        msgs = msgs + [r["choices"][0]["message"], {"role": "user", "content": "now run them again"}]
        return status, r["usage"]["prompt_tokens"], {**body, "messages": msgs}

    # Least-loaded placement: s1 and s3 on the first engine, s2 on the second.
    turns = {s: turn1(s, s) for s in ("s1", "s2", "s3")}
    check("sessions placed", all(t[0] == 200 for t in turns.values()), turns)
    a_proc.send_signal(signal.SIGTERM)
    time.sleep(1.0)
    _, first, body = turns["s1"]
    status, got = call(router + "/v1/chat/completions", body, headers={"x-session-id": "s1"})
    cached = got.get("usage", {}).get("prompt_tokens_details", {}).get("cached_tokens", 0) if status == 200 else 0
    check("moved session resumes from the drained engine's KV", status == 200 and cached >= first - 16, (status, cached, first, got))
    fetched = [l.strip() for l in open(log_path) if l.startswith("kv fetched") and a in l]
    check("kv fetched from the drained engine", fetched, fetched)
    status, ready = call(a + "/ready")
    check("drained engine serves kv while not ready", status == 503 and call(a + "/kv/info")[0] == 200, (status, ready))
    status, want = call(b + "/v1/chat/completions", {**body, "cache_salt": "fresh"})
    computed = status == 200 and want["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
    check("same answer as computing", computed and got["choices"][0]["message"] == want["choices"][0]["message"], (got, want))
    a_proc.kill()
    a_proc.wait()
    _, _, body = turns["s3"]
    status, r = call(router + "/v1/chat/completions", body, headers={"x-session-id": "s3"})
    check("drained engine gone: the moved session computes", status == 200 and r["usage"]["completion_tokens"] == 8, (status, r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="target/release/insystem")
    ap.add_argument("--tokenizer", required=True)
    a = ap.parse_args()
    work = tempfile.mkdtemp()
    model = os.path.join(work, "tiny-chat")
    make_model(a.tokenizer, model)
    ep, rp, sp, srp = free_port(), free_port(), free_port(), free_port()
    engine, router = f"http://127.0.0.1:{ep}", f"http://127.0.0.1:{rp}"
    log = open(os.path.join(work, "engine.log"), "w")
    eng = subprocess.Popen([a.bin, "serve", "--model", model, "--addr", f"127.0.0.1:{ep}", "--max-model-len", "2048", "--kv-cache-gb", "0.5"], stdout=log, stderr=log)
    rtr = subprocess.Popen([a.bin, "router", "--addr", f"127.0.0.1:{rp}", "--engine", engine], stdout=log, stderr=log)
    small, small_router = f"http://127.0.0.1:{sp}", f"http://127.0.0.1:{srp}"
    sml = subprocess.Popen([a.bin, "serve", "--model", model, "--addr", f"127.0.0.1:{sp}", "--max-model-len", "8192", "--kv-cache-gb", "0.5",
                            "--max-num-seqs", "1", "--max-queued-requests", "0", "--request-timeout-s", "1"], stdout=log, stderr=log)
    srtr = subprocess.Popen([a.bin, "router", "--addr", f"127.0.0.1:{srp}", "--engine", small], stdout=log, stderr=log)
    pp, dp, drp = free_port(), free_port(), free_port()
    pre, dec, drouter = f"http://127.0.0.1:{pp}", f"http://127.0.0.1:{dp}", f"http://127.0.0.1:{drp}"
    common = ["--model", model, "--max-model-len", "2048", "--kv-cache-gb", "0.25", "--kv-store-gb", "0.1"]
    prep = subprocess.Popen([a.bin, "serve", *common, "--addr", f"127.0.0.1:{pp}", "--role", "prefill"], stdout=log, stderr=log)
    decp = subprocess.Popen([a.bin, "serve", *common, "--addr", f"127.0.0.1:{dp}", "--kv-peer", pre], stdout=log, stderr=log)
    drtr = subprocess.Popen([a.bin, "router", "--log-json", "--addr", f"127.0.0.1:{drp}", "--engine", dec, "--prefill", pre], stdout=log, stderr=log)
    hap, hbp, hrp = free_port(), free_port(), free_port()
    ha, hb, hrouter = f"http://127.0.0.1:{hap}", f"http://127.0.0.1:{hbp}", f"http://127.0.0.1:{hrp}"
    # Each trusts the other through DNS (localhost), as the chart's peers service does.
    hap_proc = subprocess.Popen([a.bin, "serve", *common, "--addr", f"127.0.0.1:{hap}", "--kv-peer-dns", f"localhost:{hbp}", "--drain-grace-s", "60"], stdout=log, stderr=log)
    hbp_proc = subprocess.Popen([a.bin, "serve", *common, "--addr", f"127.0.0.1:{hbp}", "--kv-peer-dns", f"localhost:{hap}", "--drain-grace-s", "60"], stdout=log, stderr=log)
    hrtr = subprocess.Popen([a.bin, "router", "--addr", f"127.0.0.1:{hrp}", "--engine", ha, "--engine", hb], stdout=log, stderr=log)
    try:
        wait_ready(engine, eng)
        for _ in range(100):
            try:
                if call(router + "/health")[0] == 200:
                    break
            except OSError:
                time.sleep(0.1)
        run_checks(engine, router)
        tracing(engine, router, os.path.join(work, "engine.log"))
        drain(engine, eng)
        wait_ready(small, sml)
        overload(small, small_router)
        wait_ready(pre, prep)
        wait_ready(dec, decp)
        log.flush()
        disagg(pre, dec, drouter, prep, os.path.join(work, "engine.log"))
        wait_ready(ha, hap_proc)
        wait_ready(hb, hbp_proc)
        handoff(ha, hb, hrouter, hap_proc, os.path.join(work, "engine.log"))
    finally:
        for p in (eng, rtr, sml, srtr, prep, decp, drtr, hap_proc, hbp_proc, hrtr):
            if p.poll() is None:
                p.kill()
        log.close()
        if FAILED:
            print(open(os.path.join(work, "engine.log")).read()[-3000:])
    print(f"{len(FAILED)} failed" if FAILED else "all passed")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
