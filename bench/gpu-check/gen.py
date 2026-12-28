"""Writes the traces and seed setups of the engine check: gen.py [BLOCK_SIZE]."""
import json
import sys

B = int(sys.argv[1]) if len(sys.argv) > 1 else 64


def chat(n):
    # Four turns a session, each adding two blocks to a history that starts 16 blocks long.
    for s in range(n):
        reqs, ids = [], [s * 1000 + k for k in range(16)]
        for turn in range(4):
            ids = ids + [s * 1000 + 100 + turn * 2, s * 1000 + 101 + turn * 2]
            reqs.append({"t": turn * 2.0, "api_time": 1.5, "hash_ids": list(ids), "tail": 20, "out": 96})
        yield {"block_size": B, "requests": reqs}


def batch(n):
    # One long prompt and a long answer.
    for s in range(n):
        yield {"block_size": B, "requests": [{"t": 0.0, "api_time": 1.0, "hash_ids": [s * 1000 + k for k in range(40)], "tail": 7, "out": 300}]}


for name, lines in [("chat", chat(96)), ("batch", batch(96))]:
    with open(f"{name}.jsonl", "w") as f:
        for line in lines:
            f.write(json.dumps(line) + "\n")

values = lambda **v: {"admit_every": 1, "prompt_tokens": None, "drafts": 0, "step_tokens": None, "reserve_tokens": None, **v}
seeds = {
    "no-reserve": {"values": values(reserve_tokens=0)},
    "small-prompts": {"values": values(prompt_tokens=512)},
    "rare-admit": {"values": values(admit_every=8, prompt_tokens=2048)},
    "small-steps": {"values": values(admit_every=2, step_tokens=1024)},
    "short-first": {"values": values(), "script": "fn rank(f, r) { r.prompt_tokens - r.cached_tokens } fn victim(f, r) { r.kv_tokens }"},
    "plan-decodes-first": {
        "values": values(),
        "script": "fn plan(f, running, waiting) { let run = []; for r in running { if r.ready > 0 && r.tokens_left <= 1 { run.push(#{id: r.id}); } } for r in running { if r.ready > 0 && r.tokens_left > 1 { run.push(#{id: r.id}); } } let admit = []; for w in waiting { admit.push(#{id: w.id}); } #{run: run, admit: admit} }",
    },
}
for name, s in seeds.items():
    json.dump({"name": name, **s}, open(f"seed-{name}.json", "w"))
open("target.toml", "w").write('maximize = "tokens_per_second"\n')
