"""Plots a replay concurrency sweep as AgentX does: throughput per GPU against interactivity.

    python tools/plot_replay.py SWEEP.jsonl OUT.png
"""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    rows = [json.loads(l) for l in open(sys.argv[1]) if l.startswith("{")]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for store, color, label in [(0, "#c07a35", "no block store"), (None, "#3b5bdb", "with block store")]:
        pts = sorted((r for r in rows if (r["store_tokens"] == 0) == (store == 0)), key=lambda r: r["concurrency"])
        x = [r["interactivity_p50_tok_s"] for r in pts]
        y = [(r["prompt_tokens"] + r["output_tokens"]) / r["sim_seconds"] for r in pts]
        ax.plot(x, y, "o-", color=color, label=label)
        for r, xi, yi in zip(pts, x, y):
            ax.annotate(f"{r['concurrency']}", (xi, yi), xytext=(4, 4), textcoords="offset points", fontsize=8, color=color)
    ax.set_xlabel("interactivity (output tok/s per user, median)")
    ax.set_ylabel("throughput per GPU (input + output tok/s)")
    ax.set_title("AgentX trace replay, one simulated H100, 840K-token KV cache\nlabels: concurrent sessions", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(sys.argv[2], dpi=150)
    print("wrote", sys.argv[2])


if __name__ == "__main__":
    main()
