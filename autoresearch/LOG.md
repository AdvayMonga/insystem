# Autoresearch log

Benchmark (fixed): `insystem bench`, Qwen3-1.7B, 16 prompts, ISL 128 / OSL 64, range ratio 0.8, all at once,
total tok/s. Every run must pass `insystem check` (greedy tokens vs transformers fp32). Reference point:
llama.cpp (bf16 GGUF, 4 threads, flash-attn) on the same shape = 82.4 tok/s (`llama-batched-bench -npp 115 -ntg 58 -npl 16`).

| # | hypothesis | outcome |
|---|---|---|
| 0 | baseline: row-major matmul (`rowdot`), naive attention | 21.1 tok/s; matmuls 96% of op time (gate/up 43%, down 25%, qkv 15%) |
| 1 | AVX-512 register-tiled matmul | crash: raw pointers captured by the parallel closure did not compile; fixed |
| 2 | AVX-512 register-tiled matmul: 6×32 f32 tile, bf16 widened once per k step, should raise FLOP/s several-fold | **83.7 tok/s (4.0×), kept**; check passes; matmuls now 83%, attention 8%, kv write 4% |
| 3 | AMX bf16 tiles: tdpbf16ps does 16× the MACs of AVX-512 FMA; bf16 activations should stay inside the check tolerance | **174.8 tok/s (2.1×), kept**; max log-prob diff 0.023 (was 0.0015). `rowdot` removed. Now: matmuls 63%, attention 16%, kv write 11% |
| 4 | prefault the KV cache: its pages are first touched by the KV write, so each step page-faults | 177.8, within noise of 174.8; the kv-write op disappeared from the profile but matmul time rose |
| 5 | control: rerun of 4 | 169.3 |
| 6 | control: rerun of 3 | 147.0, so single runs vary by ±15% on this shared VM. **Method change**: best of 3 runs, 3% margin. Also added `insystem peaks`: 51.7 GB/s read, 12.2 TFLOP/s AMX bf16, so the weight-bandwidth floor puts the ceiling for this benchmark near 600 tok/s |
| 7 | control: AMX alone, best of 3 | 168.5 (168, 147, 140) |
| 8 | prefault KV cache, best of 3 | **183.2 (+8.7% over its control), kept** |
| 9 | reuse scratch buffers (AMX activation buffer, attention q) to cut the 6-8% sys time | 179.2, no gain, reverted |
| 10 | flash attention: K/V rows shared across the GQA group and a 16-token query chunk, online softmax per block, q read in place | **195.5 (+6.7%), kept**; attention 2.5s → 2.1s, less than expected |
| 11 | attention scratch sized to rows used (each task zero-filled ~160 KB) | 193.8, no gain (attention 2.1 → 1.9s); reverted. Recount: prefill attention is ~48 GFLOP of q·k dots, each a 128-wide dot with a horizontal sum, so it is compute-bound |
| 12 | K cache transposed per block so 16 scores come from 128 vector FMAs with no horizontal sums | 192.0, no gain; attention unchanged at 2.1s, so scoring is not where its time goes. Reverted; profiler now splits labels by step type to find out |
| 13 | AMX: tile-contiguous activations (no 4 KB-stride loads) and 2×2 tile blocking for m>16 | **209.0 (+6.9%), kept**; prefill matmuls still ~1.55 TFLOP/s, now limited by every core re-streaming the 1.8 MB activation buffer from L3 for each weight panel pair |
| 14 | bf16 KV cache: decode attention reads ~20 MB of f32 K/V per layer call, so halve it | 206.5, no gain; attention.decode unchanged (1.55s), so it is not KV-bandwidth-bound either; log-prob drift 0.035. Reverted. Next: a kernel microbenchmark instead of more guesses |
| — | **Diagnosis tool**: `insystem kbench` times one kernel on synthetic data. Decode attention took 650 µs/call (16 seqs × ctx 160), about 1.3 MAC/cycle/core with ~9 µs fixed cost per task; layout and exp changes alone made no difference | — |
| 15 | AVX-512 attention: q and output rows in registers per KV block, scratch sized to rows, KV blocks laid out [block][kv head][slot][d] | kbench 714 → 440 µs (now at ~48 GB/s, the bandwidth limit); full run 213.8 vs best 209.0, inside the noise margin; the profile shows attention 2.0 → 1.3s |
| — | **Method change**: interleaved A/B. The candidate and a saved champion binary run alternately 3× each in the same session; win = best candidate > best champion by 2% | — |
| 16 | 15 again, by A/B | **candidate 208.4 vs champion 196.8 (+5.9%), kept** |
| — | prefill AMX matmul: tasks over (row block that fits L2 × panel range) so activations are not re-streamed from L3 per panel | kbench 23.8 → 18.9 ms then 17.8 / 15.5 on reruns: within kbench noise; not taken further |
| — | k-blocking with C tiles reloaded per 16-chunk block (weights kept in L1) | kbench single-thread 15.5 → 31.8 ms, worse; dropped |
| — | **New peak measured** (`insystem peaks`): the 2×2 tile loop with all four tile loads from L1 reaches only 3.5 TFLOP/s on 4 threads (vs 12.2 register-only), so prefill matmuls at 1.2-1.6 TFLOP/s are at 35-45% of the achievable ceiling. Re-ranked: decode matmuls 6.0s (floor 4.25s), prefill 3.7s, misc ops 1.5s (serial or scalar), attention 1.3s | — |
| 17 | parallel qk-norm+RoPE per token (was single-threaded) and a vectorizable polynomial exp in SiLU (was scalar libm) | **213.3 vs champion 186.4 (+14%), kept** |
| 18 | bf16 KV cache, now that attention is bandwidth-bound (kbench 440 → 330 µs) | A/B: 183.7 vs champion 209.3, worse, but every matmul in the candidate runs was ~20% slower with no matmul change |
| 19 | repeat of 18's A/B | 214.5 vs 202.8 (+5.8%). Pooled over both sessions: best 214.5 vs 209.3 (+2.5%). **Kept**: a small real effect (attention is ~8% of time) at this machine's noise floor, and it doubles KV capacity per GB. Reps raised to 4 |
| 20 | group-interleaved weight tiles (one sequential stream per thread); kbench +6-25% on every shape | A/B 212.5 vs champion 215.1 (whose first run hit 233), no gain. **Found why kbench misled**: the host has a 260 MB L3, so kbench reused cache-resident weights. kbench now rotates ~1 GiB of weight copies, and with DRAM-streamed weights the change shows nothing; reverted. Decode matmuls actually run at 22-33 GB/s from DRAM vs 51.7 for a plain read loop |
| — | software prefetch of weight tiles 4 chunks ahead in the decode (m ≤ 16) path, with DRAM-streaming kbench | ±15%, no clear difference; reverted |
| 21 | persistent spinning thread pool instead of rayon in the kernels: a decode step is ~360 short fork/join regions and rayon workers sleep between them (vmstat showed ~20% idle cores) | **277.9 vs champion 232.0 (+20%), kept**; all four candidate runs beat all four champion runs |
| 22 | n-gram speculative decoding (k=2 drafts per greedy sequence; output identical to plain greedy, unit-tested) | 262.0 vs champion 277.5, no gain here: ~85% of drafts are accepted, but all 16 requests decode in lockstep, so the step count is set by the least predictable sequence (64 → 61) while every step carries more rows. Kept as an off-by-default feature for serving and agentic traffic, where finished requests are replaced |

## Serving comparison (end of loop)

`bench/compare.sh`: each server alone on this machine, same client (`bench/serve_bench.py`), Qwen3-1.7B bf16. llama.cpp runs `llama-server -np 32 -t 4 -b 512 -ub 512 -fa on --cache-prompt`. Chart: `serving.png`.

Fixed ISL 128 / OSL 64, ratio 0.8, 4 prompts per concurrency, total tok/s (interactivity tok/s/user):

| c | insystem | insystem + n-gram spec | llama.cpp |
|---|---|---|---|
| 1 | 33.1 (12.0) | 38.0 (13.8) | 23.3 (9.5) |
| 4 | 108.8 (10.5) | 137.1 (13.4) | 54.2 (6.3) |
| 16 | 258.0 (6.2) | 272.1 (6.9) | 70.0 (1.7) |
| 32 | 312.3 (3.7) | 321.8 (3.9) | 12.5 (0.2) |

Agentic (1024-token shared prefix, 4 turns of 128 new tokens, OSL 32), total tok/s / TTFT p50:

| sessions | insystem | insystem + n-gram spec | llama.cpp |
|---|---|---|---|
| 4 | 559.6 / 0.8 s | 662.1 / 1.0 s | 15.7 / 19.4 s |
| 8 | 669.6 / 0.8 s | 736.2 / 1.3 s | 17.6 / 34.5 s |

llama.cpp completed every request without errors; its inter-token time grows to 1.4 s at c=32 and 10–18 s on the agentic load. In the agentic runs n-gram speculation adds 10–18% throughput: agent turns re-send their own context, so drafts are accepted.

## Trace replay (AgentX corpus)

`insystem replay --traces cc-traces-weka-062126-256k/traces.jsonl --sessions 100 --concurrency C --kv-tokens K --store-tokens S`: real Claude Code sessions through the scheduler and KV cache, simulated executor with a rough gpt-oss-120b on H100 cost model, gaps capped at 600 s. Rows: `replay_sweep.jsonl`.

| sessions | KV tokens | store tokens | hit rate | preemptions | tok/s of GPU time | TTFT p50 / p90 |
|---|---|---|---|---|---|---|
| 2 | 420K | 0 | 93.4% | 86 | 13.2K | 0.2 / 1.4 s |
| 4 | 420K | 0 | 80.0% | 1,333 | 12.0K | 0.3 / 33 s |
| 4 | 420K | 4M | 91.9% | 993 | 14.4K | 0.2 / 8.5 s |
| 4 | 840K | 0 | 94.7% | 6 | 16.5K | 0.2 / 1.0 s |
| 8 | 420K | 0 | 54.7% | 8,124 | 8.7K | 55 / 142 s |
| 8 | 840K | 0 | 78.1% | 2,054 | 15.3K | 0.4 / 45 s |
| 8 | 840K | 4M | 87.7% | 1,823 | 18.8K | 0.3 / 23 s |
| 16 | 840K | 4M | 45.2% | 12,951 | 11.1K | 101 / 191 s |

KV capacity moves hit rate and latency most; past capacity, preemption by recompute discards 100K-token contexts and throughput halves; the store adds ~10 points of hit rate when the cache is tight but not overloaded.

### Footprint admission (512-token decode reserve), same sweep

Rows: `replay_sweep_admission.jsonl`. Preemptions fall to near zero everywhere. Without a store, hit rate drops (waiting sessions lose their context to running ones) and throughput is unchanged; with the store, waiting sessions' blocks survive in host memory:

| sessions | KV tokens | store | hit rate | tok/s of GPU time | TTFT p50 / p90 |
|---|---|---|---|---|---|
| 4 | 420K | 4M | 91.9% → 95.7% | 14.4K → 15.8K | 0.2 / 8.5 s → 0.2 / 7.0 s |
| 8 | 420K | 4M | 56.0% → 95.7% | 10.1K → 18.8K | 33 / 130 s → 3.8 / 42 s |
| 8 | 840K | 4M | 87.7% → 95.8% | 18.8K → 23.3K | 0.3 / 23 s → 0.2 / 3.0 s |
| 16 | 420K | 4M | 40.9% → 95.6% | 9.0K → 19.7K | 170 / 293 s → 48 / 124 s |
| 16 | 840K | 4M | 45.2% → 95.6% | 11.1K → 29.4K | 101 / 191 s → 11.5 / 48 s |

### Routing across engines

4 engines (840K KV tokens each), 32 concurrent sessions of 200, footprint admission. Rows: `replay_sweep_routing.jsonl`.

| router | store | hit rate | tok/s per GPU | busiest GPU vs mean | TTFT p50 / p90 |
|---|---|---|---|---|---|
| round-robin | none | 31.8% | 10.1K | 1.01 | 10.1 / 121 s |
| round-robin | 4M per engine | 78.7% | 16.1K | 1.01 | 1.2 / 30 s |
| round-robin | 16M shared | 91.7% | 19.1K | 1.01 | 0.5 / 9.0 s |
| least-loaded | 16M shared | 91.8% | 19.6K | 1.36 | 0.4 / 2.3 s |
| prefix (Dynamo-style score) | 4M per engine | 85.5% | 18.2K | 1.21 | 0.4 / 9.9 s |
| prefix (Dynamo-style score) | 16M shared | 92.7% | 20.0K | 1.21 | 0.3 / 2.5 s |
| session-sticky | none | 74.5% | 16.0K | 1.13 | 0.3 / 36 s |
| session-sticky | 4M per engine | 95.5% | 21.9K | 1.20 | 0.2 / 2.2 s |
| session-sticky | 16M shared | 95.5% | 21.9K | 1.17 | 0.2 / 1.8 s |

Session-sticky routing reaches the corpus's hit-rate ceiling (~96%) and the most throughput per GPU; with it, per-engine and shared stores perform the same. A shared store recovers most of the loss when routing ignores sessions.

### Failures and moving sessions

Session routing, 4 engines, 32 sessions of 200. Rows: `replay_sweep_elastic.jsonl`.

| scenario | store | hit rate | tok/s per GPU | busiest vs mean | TTFT p50 / p90 |
|---|---|---|---|---|---|
| engine 0 fails at 30,000 s | 4M per engine | 95.5% | 22.0K | 1.24 | 0.20 / 2.2 s |
| engine 0 fails at 30,000 s | 16M shared | 95.5% | 21.9K | 1.34 | 0.19 / 1.8 s |
| move sessions above 1.5x lightest load | 4M per engine | 87.9% | 19.3K | 1.05 | 0.30 / 5.9 s |
| move sessions above 1.5x lightest load | 16M shared | 93.0% | 20.4K | 1.08 | 0.26 / 2.3 s |
| move sessions above 2x lightest load | 16M shared | 93.7% | 20.8K | 1.13 | 0.22 / 2.1 s |

One failure loses a handful of live contexts, recomputed once: invisible against 3.6B prompt tokens. Moving sessions evens the load but costs more hit rate than it gains; a shared store halves that cost.

### Throughput against interactivity (one GPU)

840K KV tokens, footprint admission, 100 sessions, concurrency 1–32, with and without a 4M-token store. Rows: `replay_sweep_curve.jsonl`; chart: `replay_curve.png`. Throughput is wall-clock tokens/s per GPU.

| sessions | no store: tok/s, tok/s per user, TTFT p50 | 4M store: tok/s, tok/s per user, TTFT p50 |
|---|---|---|
| 4 | 12.0K, 84, 0.19 s | 12.1K, 84, 0.19 s |
| 8 | 14.9K, 58, 0.35 s | 21.8K, 65, 0.25 s |
| 12 | 10.4K, 25, 63 s | 27.2K, 53, 0.95 s |
| 16 | 9.8K, 21, 129 s | 28.7K, 51, 11.5 s |
| 32 | 9.7K, 20, 312 s | 22.6K, 49, 81 s |

Without a store the curve collapses past 8 sessions (hit rate 69% → 12%); with it, throughput keeps rising to ~29K at 16 sessions. Past 24 sessions the 4M-token store is full and hit rate falls.

With a 16M-token store the hit rate holds at 96% at 24 and 32 sessions (27.8K and 26.9K tok/s, 50 tok/s per user): past ~16 sessions the GPU is saturated, so the next limit is step time (decode reading long contexts), not memory.

## AgentX on one H200 (real runs)

AIPerf's AgentX MVP scenario (`bench/agentx.sh`): gpt-oss-120b, the `semianalysis_cc_traces_weka_062126` corpus filtered to 131,072-token contexts, 900 s per point, seed 20260707, Nebius H200. All runs stamped valid by AIPerf.

| engine | concurrency | total tok/s | output tok/s per user (p50) | TTFT p50 / p90 | requests in flight (mean) |
|---|---|---|---|---|---|
| vLLM 0.34.0 | 8 | 13.6K | 193 | 0.31 / 1.76 s | 0.85 |
| vLLM 0.34.0 | 16 | 19.2K | 136 | 0.35 / 2.46 s | 2.2 |
| vLLM 0.34.0 | 32 | 37.0K | 35 | 0.39 / 2.56 s | 12.5 |
