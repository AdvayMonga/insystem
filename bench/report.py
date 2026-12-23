#!/usr/bin/env python3
"""Tables from bench/run.py's rows: each engine's curve per suite, then the engines at matched interactivity.

    bench/report.py OUT_DIR [--interactivity 20 50 100 200]

Repeats of a point are averaged. The matched table gives each engine's highest output tok/s among the points whose
p90 interactivity (tok/s per user) is at least the level, with the load that reached it; failed and invalid points
are listed, not dropped. Profile rows print the slowest ops per batch (decode steps) and per context length (steps that
prefill); cold rows print the launch time; open-loop rows (elastic, traffic) add each phase's latencies; grammar rows add what share of the free throughput the schema keeps.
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
    reps, tiers = defaultdict(list), {r["tier"] for r in rows}
    for r in rows:
        engine = r["engine"] if len(tiers) < 2 else f"{r['engine']} ({r['tier']})"   # tiers differ in prompts per point
        reps[r["suite"], r["name"], engine, r["load"]].append(r)
    out = defaultdict(lambda: defaultdict(dict))
    for (suite, name, engine, load), rs in reps.items():
        mean = {k: statistics.mean(r[k] for r in rs if r.get(k) is not None) for k in rs[0]
                if any(isinstance(r.get(k), (int, float)) and not isinstance(r.get(k), bool) for r in rs)}
        phases = {ph: {k: statistics.mean(xs) if (xs := [r["phases"][ph][k] for r in rs if r["phases"][ph][k] is not None]) else None
                       for k in v} for ph, v in (rs[0].get("phases") or {}).items()}
        out[suite, name][engine][load] = {**rs[0], **mean, "reps": len(rs), **({"phases": phases} if phases else {})}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--interactivity", type=float, nargs="+", default=[20, 50, 100, 200])
    a = ap.parse_args()
    rows = []
    for line in (Path(a.out).expanduser() / "results.jsonl").read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:   # a line cut short by a killed run
            pass
    bad = [r for r in rows if r.get("error") or r.get("invalid")]
    pts = points([r for r in rows if not r.get("error")])
    for (suite, name), engines in sorted(pts.items()):
        if suite == "profile":
            axis, phase = ("batch", "decode") if name == "profile" else ("input tokens", "mixed")   # mixed: steps that prefill
            print(f"\n## {name}\n\n| {axis} | out tok/s | tokens/step | slowest {phase} ops, ms/step |\n|---|---|---|---|")
            for load, p in sorted(next(iter(engines.values())).items()):
                ops = ((p.get("profile") or {}).get(phase) or {}).get("ops") or {}
                top = sorted(ops.items(), key=lambda kv: -kv[1]["ms_per_step"])[:4]
                print(f"| {load} | {fmt(p.get('output_tok_s'), 0)} | {fmt(p.get('mean_tokens_per_step'), 0)} | "
                      + ", ".join(f"{k} {v['ms_per_step']:.2f}" for k, v in top) + " |")
            continue
        if suite == "cold":
            print("\n## cold start\n\n| engine | reps | launch to first correct answer, s |\n|---|---|---|")
            for engine, loads in sorted(engines.items()):
                print(f"| {engine} | {loads[0]['reps']} | {fmt(loads[0].get('first_correct_answer_s'), 1)} |")
            continue
        print(f"\n## {suite + ': ' if suite in ('grammar', 'traffic') else ''}{name}\n\n| engine | load | reps | " + " | ".join(c[1] for c in COLS) + " |")
        print("|---|---|---|" + "---|" * len(COLS))
        for engine, loads in sorted(engines.items()):
            for load, p in sorted(loads.items()):
                print(f"| {engine} | {load} | {p['reps']} | " + " | ".join(fmt(p.get(k), nd) for k, _, nd in COLS) + " |")
        if any("phases" in p for loads in engines.values() for p in loads.values()):
            print("\n| engine | load | phase | sent | answered | TTFT p50 s | TTFT p90 s | tok/s/user p90 |\n|---|---|---|---|---|---|---|---|")
            for engine, loads in sorted(engines.items()):
                for load, p in sorted(loads.items()):
                    for ph, v in (p.get("phases") or {}).items():
                        print(f"| {engine} | {load} | {ph} | {fmt(v['sent'], 0)} | {fmt(v['requests'], 0)} | {fmt(v['ttft_p50'], 3)} | "
                              f"{fmt(v['ttft_p90'], 3)} | {fmt(v['interactivity_p90'], 1)} |")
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
    free, held = pts.get(("grammar", "plain"), {}), pts.get(("grammar", "schema"), {})
    if free and held:
        print("\n## grammar: out tok/s with the schema / without\n\n| engine | load | plain | schema | kept |\n|---|---|---|---|---|")
        for engine in sorted(set(free) & set(held)):
            for load in sorted(set(free[engine]) & set(held[engine])):
                p, s = free[engine][load].get("output_tok_s"), held[engine][load].get("output_tok_s")
                print(f"| {engine} | {load} | {fmt(p, 0)} | {fmt(s, 0)} | {'-' if not p or s is None else f'{s / p:.0%}'} |")
    if bad:
        print("\n## failed or invalid points\n\n| engine | suite | name | load | rep | why |\n|---|---|---|---|---|---|")
        for r in bad:
            print(f"| {r['engine']} | {r['suite']} | {r['name']} | {r['load']} | {r['rep']} | {r.get('error') or r['invalid']} |")


if __name__ == "__main__":
    main()
