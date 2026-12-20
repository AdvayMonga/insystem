"""Per-regime table of insystem against vLLM from the serve_bench rows in DIR/regimes-ENGINE-REP/*.jsonl.

    python report.py DIR [A] [B]      columns A (insystem) and B (vllm), e.g. insystem-nospec vllm

One row per regime and concurrency: means over repeats, ratio A / B of output tok/s, spread (max - min) / mean.
Rep 0 ran before serve_bench's connection fix (at most 100 in flight), so it is its own column, e.g. vllm-0.
"""
import glob
import json
import os
import statistics
import sys

ORDER = ["single_stream", "saturated", "long_prompt_short_output", "short_prompt_long_output",
         "shared_prefix_multi_turn", "offline", "overload"]


def rows(d):
    out = {}
    for f in glob.glob(f"{d}/regimes-*-*/*.jsonl"):
        _, engine, rep = os.path.basename(os.path.dirname(f)).split("-")
        if not rep.isdigit() or rep == "0":        # a variant, or the capped rep 0, is its own column
            engine = f"{engine}-{rep}"
        regime = os.path.basename(f)[:-6]
        for line in open(f):
            r = json.loads(line)
            out.setdefault((regime, r["concurrency"]), {}).setdefault(engine, []).append(r)
    return out


def cell(rs, k):
    xs = [r[k] for r in rs if r.get(k) is not None]
    if not xs:
        return None, None
    m = statistics.mean(xs)
    return m, (max(xs) - min(xs)) / m if m else 0.0


def fmt(m, k):
    if m is None:
        return "-"
    return f"{m * 1e3:.2f}" if k == "tpot_p50" else f"{m:.2f}" if k in ("ttft_p50", "ttft_p90", "cache_hit_rate") else f"{m:,.0f}"


def main():
    data = rows(sys.argv[1])
    one, other = (sys.argv[2:4] + ["insystem", "vllm"][len(sys.argv[2:4]):])[:2]
    print(f"| regime | c | out tok/s {one} | {other} | ratio | spread | TTFT p50 s | TPOT p50 ms | reps |")
    print("|---|---|---|---|---|---|---|---|---|")
    for regime in ORDER:
        for (rg, c) in sorted(k for k in data if k[0] == regime):
            e = data[(rg, c)]
            A, B = e.get(one, []), e.get(other, [])
            if not A and not B:
                continue
            (a, sa), (b, sb) = cell(A, "output_tok_s"), cell(B, "output_tok_s")
            pair = lambda k: " / ".join(fmt(cell(x, k)[0], k) for x in (A, B))
            ratio = f"{a / b:.2f}" if a is not None and b else "-"
            sp = " / ".join("-" if x is None else f"{x:.0%}" for x in (sa, sb))
            print(f"| {regime} | {c} | {fmt(a, 'output_tok_s')} | {fmt(b, 'output_tok_s')} | {ratio} | {sp} | "
                  f"{pair('ttft_p50')} | {pair('tpot_p50')} | {len(A)}/{len(B)} |")


if __name__ == "__main__":
    main()
