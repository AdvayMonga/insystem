#!/usr/bin/env python3
"""The one way to run a benchmark: an engine, suites and a tier; loads and server settings come from bench/grid.json.

    bench/run.py ENGINE [--suite agentx shapes profile] [--tier quick|full] [--out DIR] [--dry-run]

ENGINE is insystem, vllm or sglang, or any label with --serve CMD (a command that serves the model on port 8000).
Suites: agentx (the default; AgentX through AIPerf, a fresh server per point), shapes (bench/serve_bench.py's
regimes, a fresh server per repeat) and profile (`insystem bench --profile` per batch size). Each point appends one
row to OUT/results.jsonl with the requests in flight sampled from the server's /metrics; a rerun skips the points
already there. Needs a machine set up by tools/gpu-setup.sh and a python with aiohttp (~/venvs/aiperf/bin/python).
INSYSTEM_ARGS replaces insystem's device arguments (default: --device cuda --kernels ~/kernels/sm_90a).
"""

import argparse
import json
import os
import re
import resource
import shutil
import signal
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
RUNNING = re.compile(r"^(?:vllm:num_requests_running|sglang:num_running_reqs|llamacpp:requests_processing)\S*\s+(\S+)", re.M)
KEY = ("engine", "tier", "suite", "name", "load", "rep")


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


def pins():
    """(server, client) `taskset` prefixes giving each half of the cores, or empty where that cannot be done."""
    n = os.cpu_count() or 1
    if n < 4 or not shutil.which("taskset"):
        return "", ""
    return f"taskset -c 0-{n // 2 - 1} ", f"taskset -c {n // 2}-{n - 1} "


class Run:
    def __init__(self, a):
        self.a, self.grid = a, json.loads(Path(a.grid).read_text())
        self.out = Path(a.out).expanduser()
        self.dir = self.out / f"{a.engine}-{a.tier}"
        self.results = self.out / "results.jsonl"
        self.server_pin, self.client_pin = pins()
        self.serve = " ".join(x for x in (a.serve or serve_cmd(a.engine, a.model, self.grid), a.extra) if x)
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        self.base = {"engine": a.engine, "tier": a.tier, "model": a.model, "commit": commit.stdout.strip()}
        rows = [json.loads(x) for x in self.results.read_text().splitlines()] if self.results.exists() else []
        self.finished = {tuple(r[k] for k in KEY) for r in rows if "error" not in r}
        if not a.dry_run:
            self.dir.mkdir(parents=True, exist_ok=True)

    def done(self, suite, name, load, rep=0):
        return (self.a.engine, self.a.tier, suite, name, load, rep) in self.finished

    def add(self, suite, name, load, rep, row):
        row = {**self.base, "suite": suite, "name": name, "load": load, "rep": rep, **row}
        with open(self.results, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({k: row.get(k) for k in (*KEY, "in_flight_mean", "output_tok_s", "error")}), flush=True)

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
        """The engine serving until the block ends."""
        cmd = self.server_pin + self.serve
        if self.a.dry_run:
            print(f"# server: {cmd}")
            yield
            return
        env = {**os.environ, "PATH": f"{HOME}/venvs/{self.a.engine}/bin:{os.environ['PATH']}"}   # engines compile at startup
        with open(log, "a") as f:
            p = subprocess.Popen(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT, start_new_session=True, env=env)
        try:
            for _ in range(1800):
                if p.poll() is not None:
                    raise SystemExit(f"the server exited with {p.returncode}; see {log}")
                try:
                    urllib.request.urlopen(URL + "/v1/models", timeout=2)
                    break
                except OSError:
                    time.sleep(1)
            else:
                raise SystemExit(f"the server did not come up in 30 minutes; see {log}")
            yield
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
            with self.server(self.dir / f"agentx-c{c}.server.log"), InFlight() as flight:
                ok = self.sh(cmd, self.dir / f"agentx-c{c}.log") is not None
            if a.dry_run:
                continue
            export = art / "profile_export_aiperf.json"
            row = agentx_row(json.loads(export.read_text())) if ok and export.exists() else {"error": "aiperf failed"}
            self.add("agentx", "agentx", c, 0, {**flight.row(), **row})

    def serve_bench(self, spec, conc, prompts_per_conc, log):
        """One serve_bench.py run of a grid shape at one concurrency: its result row, or None when it failed."""
        args = {**spec, "concurrency": conc, "prompts_per_conc": spec.get("prompts_per_conc", prompts_per_conc)}
        flags = " ".join(f"--{k.replace('_', '-')} {v}" for k, v in args.items())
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
                    with InFlight() as flight:
                        row = self.serve_bench(spec, c, tier["prompts_per_conc"], log)
                    if not self.a.dry_run:
                        self.add("shapes", name, c, rep, {**flight.row(), **(row or {"error": "serve_bench failed"})})

    def profile(self):
        if self.a.engine != "insystem":
            raise SystemExit("the profile suite is insystem's own bench; run it with ENGINE insystem")
        p, d = self.grid["profile"], HOME / "models" / self.a.model.split("/")[-1]
        for b in p["batch"].get(self.a.tier, []):
            if self.done("profile", "profile", b):
                continue
            rows = self.dir / f"profile-b{b}.jsonl"
            ok = self.sh(f"{BIN} bench --model {d} {INSYSTEM_ARGS} --max-model-len {p['max_model_len']} "
                         f"--max-num-seqs {b} --adapt-every-s 0 --profile --num-prompts {2 * b} "
                         f"--input-len {p['input_len']} --output-len {p['output_len']} {self.a.extra} --out {rows}",
                         self.dir / f"profile-b{b}.txt") is not None
            if not self.a.dry_run:
                row = json.loads(rows.read_text().splitlines()[-1]) if ok else {"error": "insystem bench failed"}
                self.add("profile", "profile", b, 0, row)


class InFlight:
    """Requests running on the server, sampled each second from its /metrics over a `with` block."""

    def __enter__(self):
        self.samples, self.stop = [], threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()
        return self

    def loop(self):
        while not self.stop.wait(1):
            try:
                text = urllib.request.urlopen(URL + "/metrics", timeout=5).read().decode()
            except OSError:
                continue
            got = RUNNING.findall(text)
            if got:
                self.samples.append(sum(map(float, got)))

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()

    def row(self):
        s = self.samples
        return {"in_flight_mean": statistics.mean(s) if s else None, "in_flight_max": max(s) if s else None}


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
            "invalid": d.get("runtime_submission_invalid_reasons") or []}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("engine")
    ap.add_argument("--suite", nargs="+", choices=["agentx", "shapes", "profile"], default=["agentx"])
    ap.add_argument("--tier", choices=["quick", "full"], default="quick")
    ap.add_argument("--model", default="openai/gpt-oss-20b")
    ap.add_argument("--out", default="~/results/bench")
    ap.add_argument("--grid", default=str(ROOT / "bench" / "grid.json"))
    ap.add_argument("--serve", help="a command serving the model on port 8000, in place of the engine's own launch")
    ap.add_argument("--extra", default="", help="arguments added to the engine's launch (and to insystem bench)")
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
