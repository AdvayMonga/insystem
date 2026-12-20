"""Where insystem's time went over a slice of its step log: step kinds, decode batch, prefill rate, busy share.

    python tally.py STEPS.csv [FROM_LINE] [TO_LINE] [--wall SECONDS]

Each line is `decode,prefill_seqs,prefill_tokens,drafts,seconds`; with --wall, busy = sum of step seconds / wall.
"""
import argparse
import gzip
import statistics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log"); ap.add_argument("start", nargs="?", type=int, default=0)
    ap.add_argument("end", nargs="?", type=int, default=None); ap.add_argument("--wall", type=float)
    a = ap.parse_args()
    rows = [tuple(map(float, l.split(","))) for l in (gzip.open(a.log, "rt") if a.log.endswith(".gz") else open(a.log)).read().split("\n")[a.start:a.end] if l]
    total = sum(r[4] for r in rows)
    kinds = {}
    for d, ps, pt, dr, s in rows:
        k = "decode" if pt == 0 else "prefill" if d == 0 else "mixed"
        n, t = kinds.get(k, (0, 0.0)); kinds[k] = (n + 1, t + s)
    dec = [r for r in rows if r[2] == 0]
    out = {"steps": len(rows), "step_s": round(total, 1),
           "share": {k: round(t / total, 3) for k, (n, t) in kinds.items()},
           "decode_rows_mean": round(statistics.mean(r[0] for r in rows), 1) if rows else None,
           "decode_only_ms_p50": round(1e3 * statistics.median(r[4] for r in dec), 2) if dec else None,
           "decode_only_rows_p50": statistics.median(r[0] for r in dec) if dec else None,
           "prefill_tokens": int(sum(r[2] for r in rows)), "decode_rows": int(sum(r[0] for r in rows)),
           "drafts": int(sum(r[3] for r in rows)),
           "prefill_tokens_per_step_mean": round(statistics.mean(r[2] for r in rows if r[2]), 1) if any(r[2] for r in rows) else 0}
    if a.wall:
        out["busy"] = round(total / a.wall, 3)
    print(out)


if __name__ == "__main__":
    main()
