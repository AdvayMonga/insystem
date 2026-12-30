#!/usr/bin/env python3
"""The one way to run a benchmark: an engine, suites and a tier; loads and server settings come from bench/grid.json.

    bench/run.py ENGINE [--suite agentx shapes grammar elastic traffic profile cold] [--tier quick|full] [--out DIR] [--dry-run]

ENGINE is insystem, vllm or sglang, or any label with --serve CMD (a command that serves the model on port 8000).
Suites: agentx (the default; AgentX through AIPerf, a fresh server per point), shapes (bench/serve_bench.py's
regimes, a fresh server per repeat), grammar (one shape with and without a JSON schema on every answer), elastic (open loop: Poisson arrivals whose
rate and shape change phase by phase, a fresh server per rate scale), traffic (open loop: --traffic FILE, the
requests.jsonl of Whetstone's `lab traffic import`, at its recorded times), profile (`insystem bench --profile` per batch size and per context length) and
cold (launch with the engine's caches deleted to the first correct answer). Each point appends one row to
OUT/results.jsonl; a served point's row has the requests in flight and, under `metrics`, the change of every metric
on the server's /metrics over it. insystem also writes its step log beside the server log. A rerun skips the
points already there, matched by engine, model, tier and point: give each variant of an engine's flags its own OUT. Needs a machine set up by tools/gpu-setup.sh and a python with aiohttp (~/venvs/aiperf/bin/python).
INSYSTEM_ARGS replaces insystem's device arguments (default: --device cuda --kernels ~/kernels/sm_90a).
"""

import argparse
import http.client
import json
import os
import random
import re
import resource
import shlex
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOME = Path.home()
PORT = 8000
URL = f"http://127.0.0.1:{PORT}"
BIN = ROOT / "target" / "release" / "insystem"
INSYSTEM_ARGS = os.environ.get("INSYSTEM_ARGS", f"--device cuda --kernels {HOME}/kernels/sm_90a")
RUNNING = ("vllm:num_requests_running", "sglang:num_running_reqs", "llamacpp:requests_processing")
SAMPLE = re.compile(r"^([A-Za-z_:][\w:]*)(?:\{[^}]*\})?\s+(\S+)", re.M)
CACHES = (".cache/vllm", ".cache/torch", ".triton", ".cache/flashinfer", ".nv/ComputeCache")   # compiled at startup
QUESTION = "What is 17 + 25? Reply with the number only."
KEY = ("engine", "model", "tier", "suite", "name", "load", "rep")


def serve_cmd(engine, model, grid):
    """The engine's launch on `model` with the grid's shared limits and the model's recipe for it."""
    s, d = grid["serve"], HOME / "models" / model.split("/")[-1]
    cmd = {
        "insystem": f"{BIN} serve --model {d} {INSYSTEM_ARGS} --addr 127.0.0.1:{PORT} --served-model-name {model} "
                    f"--vllm-metrics --max-model-len {s['max_model_len']} --max-num-seqs {s['max_num_seqs']} "
                    f"--max-queued-requests {s['max_queued_requests']} "
                    f"--gpu-memory-utilization {s['gpu_memory_utilization']}",
        "vllm": f"{HOME}/venvs/vllm/bin/vllm serve {d} --served-model-name {model} --host 127.0.0.1 --port {PORT} "
                f"--max-model-len {s['max_model_len']} --max-num-seqs {s['max_num_seqs']} "
                f"--gpu-memory-utilization {s['gpu_memory_utilization']} --enable-prompt-tokens-details",
        "sglang": f"{HOME}/venvs/sglang/bin/python -m sglang.launch_server --model-path {d} --served-model-name {model} "
                  f"--host 127.0.0.1 --port {PORT} --context-length {s['max_model_len']} "
                  f"--max-running-requests {s['max_num_seqs']} --mem-fraction-static {s['gpu_memory_utilization']} "
                  f"--enable-metrics --enable-cache-report",
    }[engine]
    return f"{cmd} {grid['recipes'].get(model, {}).get(engine, '')}".strip()


def rows(path):
    """The rows of a results file; a line cut short by a killed run is skipped."""
    out = []
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def pins(off):
    """(server, client) `taskset` prefixes giving each half of the cores, or empty when off or it cannot be done."""
    n = os.cpu_count() or 1
    if off or n < 4 or not shutil.which("taskset"):
        return "", ""
    return f"taskset -c 0-{n // 2 - 1} ", f"taskset -c {n // 2}-{n - 1} "


class Run:
    def __init__(self, a):
        self.a, self.grid = a, json.loads(Path(a.grid).read_text())
        self.out = Path(a.out).expanduser()
        self.dir = self.out / f"{a.engine}-{a.tier}"
        self.results = self.out / "results.jsonl"
        self.server_pin, self.client_pin = pins(a.no_pin)
        self.serve = " ".join(x for x in (a.serve or serve_cmd(a.engine, a.model, self.grid), a.extra) if x)
        self.step_log = a.engine == "insystem" and not a.serve
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        self.base = {"engine": a.engine, "tier": a.tier, "model": a.model, "commit": commit.stdout.strip()}
        self.finished = {tuple(r.get(k) for k in KEY) for r in rows(self.results) if "error" not in r}
        if not a.dry_run:
            self.dir.mkdir(parents=True, exist_ok=True)

    def done(self, suite, name, load, rep=0):
        return (self.a.engine, self.a.model, self.a.tier, suite, name, load, rep) in self.finished

    def add(self, suite, name, load, rep, row):
        row = {**self.base, "suite": suite, "name": name, "load": load, "rep": rep, **row}
        with open(self.results, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({k: row.get(k) for k in (*KEY, "in_flight_mean", "output_tok_s", "first_correct_answer_s", "error")}), flush=True)

    def sh(self, cmd, log):
        """`cmd` run to its end with its output in `log`; its stdout, or None when it failed."""
        if self.a.dry_run:
            print(cmd)
            return ""
        with open(log, "a") as f:
            r = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=f, text=True)
            f.write(r.stdout)
        return None if r.returncode else r.stdout

    @contextmanager
    def server(self, log):
        """The engine serving until the block ends; yields its process (None on a dry run)."""
        cmd = self.server_pin + self.serve + (f" --step-log {str(log)[:-len('server.log')]}steps.csv" if self.step_log else "")
        if self.a.dry_run:
            print(f"# server: {cmd}")
            yield None
            return
        for _ in range(1200):             # the last point's server may still be draining: it would answer the probe below
            with socket.socket() as probe:
                if probe.connect_ex(("127.0.0.1", PORT)) != 0:
                    break
            time.sleep(0.25)
        else:
            raise SystemExit(f"port {PORT} is still taken after 5 minutes")
        env = {**os.environ, "PATH": f"{HOME}/venvs/{self.a.engine}/bin:{os.environ['PATH']}"}   # engines compile at startup
        with open(log, "a") as f:
            p = subprocess.Popen(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT, start_new_session=True, env=env)
        try:
            for _ in range(7200):
                if p.poll() is not None:
                    raise SystemExit(f"the server exited with {p.returncode}; see {log}")
                try:
                    urllib.request.urlopen(URL + "/v1/models", timeout=2)
                    break
                except OSError:
                    time.sleep(0.25)
            else:
                raise SystemExit(f"the server did not come up in 30 minutes; see {log}")
            yield p
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(120)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()

    def agentx(self):
        g, a = self.grid["agentx"], self.a
        for c in g["users"].get(a.tier, []):
            if self.done("agentx", "agentx", c):
                continue
            art = self.dir / f"agentx-c{c}"
            if not a.dry_run:
                shutil.rmtree(art, ignore_errors=True)
            cmd = (f"{self.client_pin}{HOME}/venvs/aiperf/bin/aiperf profile --scenario {g['scenario']} "
                   f"--url localhost:{PORT} --model {a.model} --tokenizer {a.model} --endpoint-type chat --streaming "
                   f"--use-server-token-count --public-dataset {g['dataset']} "
                   f"--max-context-length {self.grid['serve']['max_model_len']} --concurrency {c} "
                   f"--benchmark-duration {g['duration_s']} --random-seed {g['seed']} --ui simple "
                   f"--output-artifact-dir {art}")
            with self.server(self.dir / f"agentx-c{c}.server.log"), Watch() as flight:
                ok = self.sh(cmd, self.dir / f"agentx-c{c}.log") is not None
            if a.dry_run:
                continue
            export = art / "profile_export_aiperf.json"
            row = agentx_row(json.loads(export.read_text())) if ok and export.exists() else {"error": "aiperf failed"}
            self.add("agentx", "agentx", c, 0, {**flight.row(), **row})

    def serve_bench(self, spec, conc, prompts_per_conc, log):
        """One serve_bench.py run of a grid shape at one concurrency: its result row, or None when it failed."""
        args = {**spec, "concurrency": conc, "prompts_per_conc": spec.get("prompts_per_conc", prompts_per_conc)}
        flags = " ".join(f"--{k.replace('_', '-')} {shlex.quote(str(v))}" for k, v in args.items())
        out = self.sh(f"{self.client_pin}{sys.executable} {ROOT}/bench/serve_bench.py --base-url {URL} "
                      f"--model {self.a.model} --label {self.a.engine} --seed {self.grid['seed']} {flags}", log)
        return json.loads(out.splitlines()[-1]) if out else None

    def shapes(self):
        tier = self.grid["tiers"][self.a.tier]
        for rep in range(tier["repeats"]):
            todo = [(n, s, c) for n, s in self.grid["shapes"].items() for c in s["concurrency"].get(self.a.tier, [])
                    if not self.done("shapes", n, c, rep)]
            if not todo:
                continue
            log = self.dir / f"shapes-rep{rep}.log"
            with self.server(self.dir / f"shapes-rep{rep}.server.log"):
                self.serve_bench(self.grid["warmup"], self.grid["warmup"]["concurrency"], None, log)
                for name, spec, c in todo:
                    with Watch() as flight:
                        row = self.serve_bench(spec, c, tier["prompts_per_conc"], log)
                    if not self.a.dry_run:
                        self.add("shapes", name, c, rep, {**flight.row(), **(row or {"error": "serve_bench failed"})})

    def grammar(self):
        """The grid's grammar shape at each concurrency, free ("plain") and held to bench/schema.json ("schema")."""
        tier, g = self.grid["tiers"][self.a.tier], self.grid["grammar"]
        specs = {"plain": g["shape"], "schema": {**g["shape"], "schema": ROOT / "bench" / "schema.json"}}
        for rep in range(tier["repeats"]):
            todo = [(n, c) for c in g["concurrency"][self.a.tier] for n in specs if not self.done("grammar", n, c, rep)]
            if not todo:
                continue
            log = self.dir / f"grammar-rep{rep}.log"
            with self.server(self.dir / f"grammar-rep{rep}.server.log"):
                self.serve_bench(self.grid["warmup"], self.grid["warmup"]["concurrency"], None, log)
                for name, c in todo:
                    with Watch() as flight:
                        row = self.serve_bench(specs[name], c, tier["prompts_per_conc"], log)
                    if not self.a.dry_run:
                        self.add("grammar", name, c, rep, {**flight.row(), **(row or {"error": "serve_bench failed"})})

    def open_loop(self, suite, name, load, rep, spec):
        """One open-loop serve_bench.py run under its own server."""
        log = self.dir / f"{suite}-x{load}-rep{rep}.log"
        with self.server(log.with_suffix(".server.log")):
            self.serve_bench(self.grid["warmup"], self.grid["warmup"]["concurrency"], None, log)
            with Watch() as flight:
                row = self.serve_bench({"workload": "open", **spec}, 1, 1, log)
            if row and not row["requests"]:
                row["error"] = f"no request answered: {row['first_error']}"
            elif row and row["errors"]:
                row["invalid"] = f"{row['errors']} of {row['sent']} requests failed: {row['first_error']}"
            if not self.a.dry_run:
                self.add(suite, name, load, rep, {**flight.row(), **(row or {"error": "serve_bench failed"})})

    def elastic(self):
        """The grid's phases, one after another, at each rate scale: the load is the scale."""
        g = self.grid["elastic"]
        for rep in range(self.grid["tiers"][self.a.tier]["repeats"]):
            for scale in g["scale"][self.a.tier]:
                if self.done("elastic", "elastic", scale, rep):
                    continue
                rng, start, lines = random.Random(self.grid["seed"]), 0.0, []
                for p in g["phases"]:
                    t = start + rng.expovariate(p["rate"] * scale)
                    while t < start + p["duration_s"]:
                        lines.append({"t": round(t, 4), "isl": p["isl"], "osl": p["osl"], "phase": p["name"]})
                        t += rng.expovariate(p["rate"] * scale)
                    start += p["duration_s"]
                path = self.dir / f"elastic-x{scale}.jsonl"
                if not self.a.dry_run:
                    path.write_text("".join(json.dumps(x) + "\n" for x in lines))
                self.open_loop("elastic", "elastic", scale, rep, {"schedule": path})

    def traffic(self):
        """--traffic FILE replayed at its own times, its first `max_s` seconds."""
        if not self.a.traffic:
            raise SystemExit("the traffic suite needs --traffic FILE: the requests.jsonl of Whetstone's `lab traffic import`")
        path = Path(self.a.traffic).expanduser().resolve()
        for rep in range(self.grid["tiers"][self.a.tier]["repeats"]):
            name = f"{path.parent.name}/{path.name}"
            if not self.done("traffic", name, 1, rep):
                self.open_loop("traffic", name, 1, rep, {"schedule": path, "max_s": self.grid["traffic"]["max_s"]})

    def profile(self):
        if self.a.engine != "insystem":
            raise SystemExit("the profile suite is insystem's own bench; run it with ENGINE insystem")
        p, tier = self.grid["profile"], self.a.tier
        mixed = [("profile", b, p["max_model_len"], b, 2 * b, p["input_len"], p["output_len"]) for b in p["batch"].get(tier, [])]
        c = p["context"]
        long = [(f"context-n{n}", ln, c["max_model_len"], c["max_num_seqs"], n, ln, c["output_len"])
                for n in c["prompts"].get(tier, []) for ln in c["input_len"].get(tier, [])]
        d = HOME / "models" / self.a.model.split("/")[-1]
        for name, load, max_len, seqs, prompts, isl, osl in mixed + long:
            if self.done("profile", name, load):
                continue
            rows = self.dir / f"{name}-{load}.jsonl"
            ok = self.sh(f"{BIN} bench --model {d} {INSYSTEM_ARGS} --max-model-len {max_len} --max-num-seqs {seqs} "
                         f"--profile --num-prompts {prompts} --input-len {isl} --output-len {osl} "
                         f"{self.a.extra} --out {rows}", self.dir / f"{name}-{load}.txt") is not None
            if not self.a.dry_run:
                row = json.loads(rows.read_text().splitlines()[-1]) if ok else {"error": "insystem bench failed"}
                self.add("profile", name, load, 0, row)

    def cold(self):
        body = json.dumps({"model": self.a.model, "messages": [{"role": "user", "content": QUESTION}],
                           "max_tokens": 256, "temperature": 0}).encode()
        for rep in range(self.grid["tiers"][self.a.tier]["repeats"]):
            if self.done("cold", "cold", 0, rep):
                continue
            wipe = "rm -rf " + " ".join(str(HOME / c) for c in CACHES) + "; sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches"
            if self.sh(wipe, self.dir / f"cold-rep{rep}.log") is None:
                raise SystemExit("cold start needs sudo without a password, to drop the page cache")
            t0, row = time.monotonic(), None
            with self.server(self.dir / f"cold-rep{rep}.server.log") as p:
                while not self.a.dry_run and row is None:
                    req = urllib.request.Request(URL + "/v1/chat/completions", body, {"Content-Type": "application/json"})
                    try:
                        if "42" in urllib.request.urlopen(req, timeout=600).read().decode():
                            row = {"first_correct_answer_s": time.monotonic() - t0}
                    except (OSError, http.client.HTTPException):
                        pass
                    if row is None and p.poll() is not None:
                        row = {"error": f"the server exited with {p.returncode}"}
                    time.sleep(0.25)
            if row:
                self.add("cold", "cold", 0, rep, row)


def metrics():
    """{name: (type, value)} of the server's /metrics, summed over labels, without histogram buckets."""
    text = urllib.request.urlopen(URL + "/metrics", timeout=5).read().decode()
    kinds = dict(x.split()[2:4] for x in text.splitlines() if x.startswith("# TYPE "))
    out = {}
    for name, v in SAMPLE.findall(text):
        if name.endswith("_bucket"):
            continue
        kind = kinds.get(name) or kinds.get(re.sub(r"_(total|sum|count)$", "", name))
        try:
            out[name] = ("gauge" if kind == "gauge" else "counter", out.get(name, ("", 0.0))[1] + float(v))
        except ValueError:
            pass
    return out


class Watch:
    """The server's metrics over a `with` block: requests running each second, every counter's change, gauges' last value."""

    def __enter__(self):
        self.samples, self.stop, self.after = [], threading.Event(), {}
        self.before = self.read()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()
        return self

    def read(self):
        try:
            return metrics()
        except Exception:   # no /metrics, a page cut short, a line that is not a sample
            return {}

    def loop(self):
        while not self.stop.wait(1):
            got = [v for k, (_, v) in self.read().items() if k in RUNNING]
            if got:
                self.samples.append(sum(got))

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        self.after = self.read()

    def row(self):
        s = self.samples
        change = {k: v if kind == "gauge" else v - self.before.get(k, (kind, 0.0))[1] for k, (kind, v) in sorted(self.after.items())}
        return {"in_flight_mean": statistics.mean(s) if s else None, "in_flight_max": max(s) if s else None, "metrics": change}


def agentx_row(d):
    """AIPerf's export under serve_bench.py's names (seconds, tokens/s)."""
    def get(key, stat="avg", scale=1.0):
        v = (d.get(key) or {}).get(stat)
        return None if v is None else v * scale
    itl90, cache = get("inter_token_latency", "p90", 1e-3), get("overall_usage_prompt_cache_read_pct", scale=0.01)
    return {"requests": get("request_count"), "errors": get("error_request_count") or 0,
            "total_tok_s": get("total_token_throughput"), "output_tok_s": get("output_token_throughput"),
            "interactivity_tok_s_user": get("output_token_throughput_per_user", "p50"),
            "interactivity_p90": 1 / itl90 if itl90 else None,
            "ttft_p50": get("time_to_first_token", "p50", 1e-3), "ttft_p90": get("time_to_first_token", "p90", 1e-3),
            "itl_p50": get("inter_token_latency", "p50", 1e-3), "cache_hit_rate": cache,
            "effective_concurrency": get("effective_concurrency"),
            "invalid": d.get("runtime_submission_invalid_reasons") or []}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("engine")
    ap.add_argument("--suite", nargs="+", choices=["agentx", "shapes", "grammar", "elastic", "traffic", "profile", "cold"], default=["agentx"])
    ap.add_argument("--tier", choices=["quick", "full"], default="quick")
    ap.add_argument("--model", default="openai/gpt-oss-20b")
    ap.add_argument("--out", default="~/results/bench")
    ap.add_argument("--grid", default=str(ROOT / "bench" / "grid.json"))
    ap.add_argument("--traffic", help="the traffic suite's file: the requests.jsonl of Whetstone's `lab traffic import`")
    ap.add_argument("--serve", help="a command serving the model on port 8000, in place of the engine's own launch")
    ap.add_argument("--extra", default="", help="arguments added to the engine's launch (and to insystem bench)")
    ap.add_argument("--no-pin", action="store_true", help="leave the server and the client on every core")
    ap.add_argument("--dry-run", action="store_true", help="print the commands of every point and run nothing")
    a = ap.parse_args()
    if not a.serve and a.engine not in ("insystem", "vllm", "sglang"):
        ap.error("ENGINE is insystem, vllm or sglang unless --serve gives its launch")
    hard = resource.getrlimit(resource.RLIMIT_NOFILE)[1]
    resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))   # 4,096 in flight needs more than 1,024 sockets
    run = Run(a)
    for suite in a.suite:
        getattr(run, suite)()


if __name__ == "__main__":
    main()
