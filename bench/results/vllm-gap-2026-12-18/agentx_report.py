"""AgentX table from AIPerf's exports in DIR/agentx-ENGINE-cC/ENGINE-cC/profile_export_aiperf.json.

    python agentx_report.py DIR
"""
import glob
import json
import os
import sys

COLS = [("total_token_throughput", "avg", "total tok/s", 0), ("output_token_throughput", "avg", "output tok/s", 0),
        ("output_token_throughput_per_user", "p50", "tok/s/user p50", 0), ("inter_token_latency", "p50", "ITL p50 ms", 1),
        ("time_to_first_token", "p50", "TTFT p50 s", 3), ("time_to_first_token", "p90", "TTFT p90 s", 3),
        ("effective_concurrency", "avg", "in flight", 2), ("overall_usage_prompt_cache_read_pct", "avg", "cache read %", 1),
        ("request_count", "avg", "requests", 0), ("error_request_count", "avg", "errors", 0)]


def main():
    print("| engine | c | " + " | ".join(c[2] for c in COLS) + " | valid |")
    print("|---|---|" + "---|" * len(COLS) + "---|")
    for f in sorted(glob.glob(f"{sys.argv[1]}/agentx-*-c*/*-c*/profile_export_aiperf.json"),
                    key=lambda f: (f.split("agentx-")[1].split("-c")[0], int(f.split("-c")[-1].split("/")[0]))):
        d = json.load(open(f))
        engine, c = os.path.basename(os.path.dirname(f)).rsplit("-c", 1)
        cells = []
        for key, stat, name, nd in COLS:
            v = (d.get(key) or {}).get(stat)
            if v is not None and name.endswith(" s"):
                v /= 1000
            cells.append("-" if v is None else f"{v:,.{nd}f}")
        bad = d.get("runtime_submission_invalid_reasons") or []
        print(f"| {engine} | {c} | " + " | ".join(cells) + f" | {'yes' if not bad and d.get('is_complete', True) else bad} |")


if __name__ == "__main__":
    main()
