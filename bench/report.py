#!/usr/bin/env python3
"""Tables from bench/run.py's rows: each engine's curve per suite, then the engines at matched interactivity.

    bench/report.py OUT_DIR [--interactivity 20 50 100 200]

Repeats of a point are averaged. The matched table gives each engine's highest output tok/s among the points whose
p90 interactivity (tok/s per user) is at least the level, with the load that reached it; failed and invalid points
are listed, not dropped. Profile rows print the slowest decode ops per batch.
"""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

COLS = [("output_tok_s", "out tok/s", 0), ("total_tok_s", "total tok/s", 0), ("in_flight_mean", "in flight", 1),
        ("interactivity_p90", "tok/s/user p90", 1), ("ttft_p50", "TTFT p50 s", 3), ("cache_hit_rate", "cache hit", 2)]


def fmt(v, nd):
    return "-" if v is None else f"{v:,.{nd}f}"


def points(rows):
    """{(suite, name): {engine: {load: the mean of each number over the point's repeats}}} for the good rows."""
    reps = defaultdict(list)
    for r in rows:
        reps[r["suite"], r["name"], r["engine"], r["load"]].append(r)
    out = defaultdict(lambda: defaultdict(dict))
    for (suite, name, engine, load), rs in reps.items():
        mean = {k: statistics.mean(r[k] for r in rs if r.get(k) is not None) for k in rs[0]
                if any(isinstance(r.get(k), (int, float)) and not isinstance(r.get(k), bool) for r in rs)}
        out[suite, name][engine][load] = {**rs[0], **mean, "reps": len(rs)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--interactivity", type=float, nargs="+", default=[20, 50, 100, 200])
    a = ap.parse_args()
    rows = [json.loads(x) for x in (Path(a.out).expanduser() / "results.jsonl").read_text().splitlines()]
    bad = [r for r in rows if r.get("error") or r.get("invalid")]
    pts = points([r for r in rows if not r.get("error")])
    for (suite, name), engines in sorted(pts.items()):
        if suite == "profile":
            print(f"\n## profile\n\n| batch | out tok/s | tokens/step | slowest decode ops, ms/step |\n|---|---|---|---|")
            for load, p in sorted(engines["insystem"].items()):
                ops = ((p.get("profile") or {}).get("decode") or {}).get("ops") or {}
                top = sorted(ops.items(), key=lambda kv: -kv[1]["ms_per_step"])[:4]
                print(f"| {load} | {fmt(p.get('output_tok_s'), 0)} | {fmt(p.get('mean_tokens_per_step'), 0)} | "
                      + ", ".join(f"{k} {v['ms_per_step']:.2f}" for k, v in top) + " |")
            continue
        print(f"\n## {name}\n\n| engine | load | reps | " + " | ".join(c[1] for c in COLS) + " |")
        print("|---|---|---|" + "---|" * len(COLS))
        for engine, loads in sorted(engines.items()):
            for load, p in sorted(loads.items()):
                print(f"| {engine} | {load} | {p['reps']} | " + " | ".join(fmt(p.get(k), nd) for k, _, nd in COLS) + " |")
        if len(engines) > 1:
            names = sorted(engines)
            print(f"\nBest out tok/s (load) at matched p90 interactivity:\n\n| tok/s/user ≥ | " + " | ".join(names) + " |")
            print("|---|" + "---|" * len(names))
            for level in a.interactivity:
                cells = []
                for e in names:
                    ok = [(p["output_tok_s"], load) for load, p in engines[e].items()
                          if (p.get("interactivity_p90") or 0) >= level and p.get("output_tok_s") is not None]
                    cells.append("-" if not ok else f"{max(ok)[0]:,.0f} ({max(ok)[1]})")
                print(f"| {level:g} | " + " | ".join(cells) + " |")
    if bad:
        print("\n## failed or invalid points\n\n| engine | suite | name | load | rep | why |\n|---|---|---|---|---|---|")
        for r in bad:
            print(f"| {r['engine']} | {r['suite']} | {r['name']} | {r['load']} | {r['rep']} | {r.get('error') or r['invalid']} |")


if __name__ == "__main__":
    main()
