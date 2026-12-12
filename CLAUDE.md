# insystem

## PR titles

`[Type][Area] short imperative summary`, about 70 characters at most; detail goes in the body.
Exactly one type and one area. `[CI]`, `[Docs]` and `[Release]` take no area.
Example: `[Perf][Engine] prefill: resumable prefix cache`.

| Type | Use |
|---|---|
| `[Perf]` | Faster or cheaper, same answers |
| `[Feat]` | New capability or flag |
| `[Fix]` | Wrong behaviour corrected |
| `[Refactor]` | Restructure, no behaviour change |
| `[Test]` | Tests only |
| `[CI]` | Workflows, image builds |
| `[Docs]` | README, DECISIONS |
| `[Release]` | Version bumps |

| Area | Covers |
|---|---|
| `[Server]` | HTTP API, endpoints, config, metrics |
| `[Scheduler]` | Batching, admission, routing |
| `[KV]` | KV cache, prefix reuse, block store |
| `[Engine]` | Step loop, plan, executor, sampling, grammar, tensor-parallel, GPU host |
| `[Kernels]` | Matmul, attention, GEMM on CPU and GPU |
| `[Model]` | Graph, weights, tokenizer, templates, quantization |
| `[Bench]` | Benchmarks, replay, autoresearch, tools |
| `[Deploy]` | Dockerfile, Helm |
