"""Where an engine's time goes by step shape, from `insystem serve --step-log FILE`, and what a
menu of decode batch sizes would cost in padding.

    python tools/step_shapes.py STEPS.csv [--skip 50] [--menus 6]

Each line of the log is `decode,prefill_seqs,prefill_tokens,drafts,seconds`. A menu of k sizes
runs every decode-only step at the smallest menu size that holds it; `padding` is the time that
takes over the time measured, which is also the speedup kernels written for the menu sizes need
before the menu breaks even.
"""

import argparse
import collections
import statistics


def load(path, skip):
    rows = [line.strip().split(",") for line in open(path) if line.strip()]
    return [(int(d), int(ps), int(pt), int(dr), float(s)) for d, ps, pt, dr, s in rows[skip:]]


def menus(count, cost, most):
    """For k = 1..most: (padded time, sizes) of the cheapest k sizes, the largest always in."""
    sizes = sorted(count)
    m = len(sizes)
    held = [0] * (m + 1)
    for i, n in enumerate(sizes):
        held[i + 1] = held[i] + count[n]
    # best[k][j]: least time for sizes[..=j] with k menu sizes, the last being sizes[j].
    best = [[(float("inf"), [])] * m for _ in range(most + 1)]
    for j in range(m):
        best[1][j] = (held[j + 1] * cost[sizes[j]], [sizes[j]])
    for k in range(2, most + 1):
        for j in range(k - 1, m):
            best[k][j] = min((best[k - 1][i][0] + (held[j + 1] - held[i + 1]) * cost[sizes[j]], best[k - 1][i][1] + [sizes[j]])
                             for i in range(k - 2, j))
    return [best[k][m - 1] for k in range(1, min(most, m) + 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--skip", type=int, default=50, help="steps left out at the start (warm-up)")
    ap.add_argument("--menus", type=int, default=6, help="largest menu tried")
    a = ap.parse_args()
    steps = load(a.log, a.skip)
    total = sum(s[4] for s in steps)
    kinds = collections.defaultdict(lambda: [0, 0.0])
    for d, ps, pt, dr, s in steps:
        kind = "idle" if d + pt == 0 else "decode" if pt == 0 else "prefill" if d == 0 else "mixed"
        kinds[kind][0] += 1
        kinds[kind][1] += s
    print(f"{len(steps)} steps, {total:.1f} s")
    print("\nkind      steps  time%")
    for kind, (n, t) in sorted(kinds.items(), key=lambda kv: -kv[1][1]):
        print(f"{kind:8} {n:6} {100 * t / total:6.1f}")

    by = collections.defaultdict(list)
    for d, ps, pt, dr, s in steps:
        if pt == 0 and d > 0:
            by[d].append(s)
    if by:
        cost, top = {}, 0.0
        for n in sorted(by):                             # a larger step never costs less
            top = cost[n] = max(top, statistics.median(by[n]))
        count = {n: len(v) for n, v in by.items()}
        measured = sum(count[n] * cost[n] for n in count)
        print("\ndecode-only steps\n rows  steps  time%  median ms  ms/row")
        for n in sorted(by):
            print(f"{n:5} {count[n]:6} {100 * sum(by[n]) / total:6.1f} {1e3 * cost[n]:10.3f} {1e3 * cost[n] / n:7.3f}")
        print("\nmenu of decode sizes (padding = break-even speedup)\n k  padding  sizes")
        for k, (t, sizes) in enumerate(menus(count, cost, a.menus), 1):
            print(f"{k:2} {t / measured:8.3f}  {sizes}")

    pre = collections.defaultdict(lambda: [0, 0, 0.0])
    for d, ps, pt, dr, s in steps:
        if pt:
            b = pre[1 << (pt - 1).bit_length()]
            b[0], b[1], b[2] = b[0] + 1, b[1] + pt, b[2] + s
    if pre:
        print("\nsteps that prefill, by tokens (up to)\ntokens  steps  time%  prefill tok/s")
        for b in sorted(pre):
            n, tok, t = pre[b]
            print(f"{b:6} {n:6} {100 * t / total:6.1f} {tok / t:10.0f}")


if __name__ == "__main__":
    main()
