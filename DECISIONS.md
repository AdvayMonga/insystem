# Decisions

Each entry: what was decided, and why. Newest decisions are appended at the end of their section.

## Goal and scope

**D1. Build the engine from scratch in Rust.**
The engine is a fresh codebase, not a fork of Resin, vLLM or SGLang, so every core decision is
ours to understand and change. Rust gives a host side with no interpreter, no GIL and predictable
latency, and still allows `unsafe`, inline assembly and SIMD intrinsics where kernels need them.

**D2. The win condition is saturated throughput on the InferenceX method, with equivalence.**
InferenceX (SemiAnalysis) measures total token throughput (input + output) per GPU against
interactivity (1 / inter-token latency) over a concurrency sweep with random prompts of fixed
lengths (range ratio 0.8, 10 × concurrency requests, `ignore_eos`). AgentX adds multi-turn
agent traces where prefix caching dominates. Our benchmark client (`bench/serve_bench.py`) runs
both shapes against any OpenAI-compatible server, so the same numbers come out for insystem and
for llama.cpp / vLLM / SGLang. A speedup counts only if `insystem check` still passes.

**D3. This build targets CPU (Intel Sapphire Rapids, 4 cores, 16 GB, no GPU).**
That is the hardware this environment has. The architecture is device-independent (the core never
sees tensors), so a CUDA executor is a second implementation of the same `Executor` trait, not a
rewrite. CPU also makes a good test bed for the autoresearch loop: the same bottlenecks appear
(weight bandwidth at small batch, compute at large batch, attention at long context, host
overhead) on a machine where every experiment is cheap.

**D4. First model: Qwen3-1.7B (1.72B parameters), real weights from Hugging Face.**
Dense, well known, the same architecture family as the Qwen3-30B-A3B target (which adds MoE,
already supported). It is large enough that kernels, not overheads, dominate.

## Architecture

**D5. Core and executor meet at one read-only `BatchPlan` per step; the executor returns one
sampled token and its log-probability per sampling row** (the Resin split, decision 1 of the
design walk-through, option A). The core owns requests, the scheduler and the KV block
allocator; the executor owns weights, the KV memory, kernels and sampling. The plan is flat
struct-of-arrays: token ids, positions, the KV slot of every new token, one `SeqSlice` per
sequence (query range, context length, block-table range, sampler settings), block tables in CSR
form. The executor keeps no request→cache map: everything it needs to read or write the cache is
in the plan, which is what makes the executor replaceable (CPU now, CUDA later) and testable
alone. Sampling inside the executor means only token ids and log-probs cross the boundary, never
logits; on a GPU that keeps the vocab-sized tensor on the device.

**D6. One token budget for prefill and decode (vLLM V1), not separate prefill/decode batches
(Resin).** Each sequence just wants `len(tokens) - num_computed` more tokens; decodes are served
first, then prefills fill the remaining budget, chunked if needed. Mixing them keeps decode
latency steady while long prompts are processed and gives the matmuls more rows, which on CPU
(and GPU) raises arithmetic intensity. The attention kernel handles ragged mixed batches, so
nothing else needs to know which kind of token it is.

**D7. Paged KV cache with hash-chained prefix caching and ranked eviction of free blocks.**
Blocks of 16 tokens; a full block's id is a hash of its parent's hash and its tokens; freed
blocks keep their hash and can be taken back by a later request with the same prefix.
Allocation takes free blocks with no hash first, then free cached blocks lowest rank first,
the earliest freed among equals; the rank is the setup's (D71), 0 by default, which is LRU.
The hashing is vLLM V1's design and needs no tree. AgentX-style
traffic (a long context re-sent every turn) is mostly prefix hits, so this is the first-order
feature for that benchmark.

**D8. Preemption by recompute.** When the cache cannot grow a running sequence, the most recently
admitted one is released and re-queued at the front with its tokens; its prefix blocks are often
still cached, so the recompute is mostly a prefix hit. No swap space to manage.

**D9. Sampling is deterministic per request.** A request's random stream depends only on its seed
and output position, so the tokens it samples do not depend on what it was batched with. That
makes batch-invariance testable and reruns reproducible.

**D10. Models are data: a `ModelSpec` (JSON-serializable) built from Hugging Face `config.json`
by small adapters, or written by hand.** Supported today: Llama, Mistral, Qwen2, Qwen3,
Qwen3-MoE (per-layer dense or MoE FFN, GQA, q/k norm, QKV bias, sliding window, Llama-3 RoPE
scaling). Customizing a model (different depth, MoE layers, windows) is writing an
`insystem.json` next to the weights, with no code change.

**D11. The forward pass is generated: `compile(spec)` emits a flat `Program` of ops over named
scratch buffers.** Per layer: norm, fused QKV projection, q/k norm + RoPE, KV write, attention,
output projection, residual add fused into the next norm, fused gate/up projection, SiLU-mul,
down projection (or a routed MoE op). After the last layer only the sampled rows are gathered
and projected to the vocabulary, so prefill tokens that are not sampled never touch the LM head.
The program is printable (`insystem inspect`) and every op is timed by label when profiling is
on, which is what the autoresearch loop reads to find bottlenecks. Fusion decisions live in
`compile` and in weight loading (QKV and gate/up weights are row-concatenated at load).

**D12. Kernels are named variants in a registry; weights are packed by the chosen matmul
variant.** A matmul variant is `pack` (row-major bf16 → its layout) plus `run`. Variants are
selected at load (`--matmul`, `--attention`) and can be switched on a running engine
(`POST /admin/kernels`): weights are repacked, a fixed probe batch is run under the old and new
kernels in reserved KV blocks, and the switch is undone if logits differ by more than the
tolerance. That is the Together-Compiler idea (agents try kernels in a live engine and only
verified ones stay) on this hardware: an experiment costs a repack, not an engine restart.

**D13. Weights stay bf16 in memory; activations, accumulation and KV are f32 at first.**
bf16 is the checkpoint's own precision, so storing it is lossless and halves weight bandwidth
against f32. f32 activations make the first version match the fp32 reference to ~1e-3 in
log-probability, which gives a clean equivalence baseline that later numeric changes (bf16 KV,
bf16 activations into AMX) are measured against.

**D14. Built with `target-cpu=native`.** The engine is built on the machine it serves from (as
llama.cpp's GGML_NATIVE does), so the compiler may use AVX-512, AVX512-BF16 and FMA everywhere.

**D15. Threads: rayon's global pool, one thread per core, parallel-for over output columns
(matmul), (token, head) pairs (attention) and rows (norms).** Simple and correct first; the
synchronization cost per op is a measured question for the autoresearch loop.

**D16. The engine runs on its own OS thread; the HTTP front end (axum/tokio, two worker threads)
talks to it over channels and detokenizes per request.** Tokenization and SSE formatting never
block a forward step. No overlap scheduling (SGLang's CPU-schedules-N+1-while-GPU-runs-N): on
CPU the forward pass uses every core, so there is nothing idle to overlap with; scheduling costs
are measured in `EngineStats::sched_time`.

**D17. OpenAI-compatible API including token-id prompts and `ignore_eos`.** The benchmark sends
random token ids (as InferenceX does), so no tokenizer differences enter the comparison. Chat
uses the model's own Jinja chat template (minijinja) with Qwen3's thinking turned off.

## Measurement

**D18. Equivalence reference = Hugging Face transformers in fp32, greedy, with log-probs and the
top-2 margin at every step** (`tools/reference.py`). `insystem check` runs all prompts in one
batch (so batching, chunking and prefix caching are exercised), requires every greedy token to
match except after a near-tie in the reference (margin < 0.02), and log-probs to match within
0.05. Tiny random-weight models of each architecture (`tools/make_tiny.py`) cover the adapters
and the MoE path. A divergence counts as a near-tie when the reference's top-2 margin is below
twice the log-probability tolerance: two candidates that may each be off by the tolerance, in
opposite directions, can swap when they are that close.

**D19. The autoresearch metric is offline saturated throughput** (`insystem bench`, as
`vllm bench throughput`): 16 prompts, input 128, output 64, range ratio 0.8, all submitted at
once, total (input + output) tokens per second. It is fixed for the whole loop so every point on
the chart is comparable, and short enough to run each iteration. The serving sweep (InferenceX
shape) and the agentic workload are run at the start and the end against llama.cpp.

## Decisions made by the autoresearch loop

Each of these replaced what it beat in a measured comparison (autoresearch/LOG.md has the
numbers); the loser was removed, except the naive kernels kept as test references.

**D20. Matmuls run on Intel AMX in bf16; activations are rounded to bf16 at each matmul input,
accumulation stays f32** (replaces D13's f32 activations for matmuls). AMX does 16× the
multiply-adds per instruction of AVX-512 FMA (12.2 TFLOP/s measured on 4 cores). The rounding
moves log-probabilities by ~0.03 against the fp32 reference, inside the check's 0.05 tolerance,
and greedy tokens still match. Weights are packed into 1 KiB VNNI tiles at load; activations are
packed tile-contiguous per call (a 4 KiB row stride made tile loads alias in L1). m ≤ 16 uses one
row tile against four weight panels; larger m uses 2×2 tile blocking (4 tile loads per 4 tile
multiplies). Measured ceilings on this machine: 51.7 GB/s DRAM read, 3.5 TFLOP/s for the 2×2
loop with loads from L1. Decode matmuls run near the first, prefill near half the second. The random-weight tiny MoE is the exception
to the check: it is so sensitive to bf16 that transformers' own bf16 run moves its
log-probabilities by 0.41 against its fp32 run (0.05 for the dense tiny model); ours moves them
by 0.09. Its equivalence is checked with f32 matmuls (`--matmul tile_f32`, 0.012).

**D21. KV cache is bf16, laid out `[block][kv head][slot][head dim]`** (replaces f32
`[block][slot][kv head][dim]`). One kv head's keys in a block are one contiguous run, so the
attention task for (sequence, kv head) streams memory the prefetcher can follow; the old layout
put consecutive keys 4 KiB apart and made decode attention latency-bound. bf16 halves the bytes
once attention is bandwidth-bound and doubles the tokens a given cache size holds.

**D22. Attention is an AVX-512 kernel, one task per (sequence, kv head, 16 query tokens):** each
K/V row is loaded once for every query head of its GQA group and every query token of the chunk;
the query row and the output accumulator live in registers per KV block; softmax is online per
block; scratch is per thread. The portable `flash` kernel remains for head dims that are not
64/128/256, and `naive` is the test reference.

**D23. Kernels run on a persistent spinning thread pool, not rayon** (replaces D15). A decode
step is ~360 short parallel regions; rayon's workers sleep between them and every region paid a
wake-up. The pool's workers spin on an epoch counter between jobs (the calling thread takes tasks
too) and fall back to 100 µs sleeps after 2 ms idle. +20% end to end. Rayon remains only for
weight loading.

**D24. Elementwise transcendentals use a polynomial `exp`** (degree 6 after range reduction,
relative error < 1e-6) that inlines and vectorizes; libm's `expf` is a scalar call. Used by SiLU
and attention softmax.

**D25. Speculative decoding by n-gram lookup lives in the core, off by default
(`--num-speculative-tokens K`).** Drafts are what followed the most recent earlier occurrence of a
sequence's last 3 (else 2) tokens, so no draft model is needed; the executor samples every draft
row and the core accepts the longest matching prefix plus one corrected token, so greedy output is
unchanged. It does not raise this offline benchmark (requests decode in lockstep, so the least
predictable one sets the step count), but agent traffic re-sends and re-quotes its own context,
where drafts are cheap and accepted often. Greedy requests only; sampled requests would need
rejection sampling.

## Measurement method

**D26. An experiment is judged by interleaved A/B against the current champion binary:** the
candidate and the saved champion run alternately (4 runs each) in the same session; the candidate
wins if its best run beats the champion's best run by 2%. Single runs on this shared VM vary by
±15%, and slow periods last minutes, so comparing against a number recorded earlier made wins and
losses up. Every candidate must pass `insystem check` first.

**D27. Kernel microbenchmarks stream weights from DRAM.** The host's last-level cache is 260 MB,
so a microbenchmark that reuses one weight matrix measures cache bandwidth and misled one
experiment; `insystem kbench` rotates ~1 GiB of weight copies. `insystem peaks` measures the
machine's own ceilings (DRAM read, AMX in registers, AMX with tile loads) so each kernel's number
has a roof to be read against.

## Phase 0: interfaces for a distributed, agent-first engine

**D28. A KV block is named by a 128-bit xxh3 hash chained over fixed little-endian bytes,
rooted at a fingerprint of the model and its KV layout** (`crates/kvkey`; replaces the
process-local `DefaultHasher`). A cache-aware router and a tiered or remote KV store only work
if the engine, router and store compute the same key from the same tokens, in different
processes and languages; Rust's `DefaultHasher` promises neither. vLLM hit the same problem with
its pickle-based sha256 and added reproducible `sha256_cbor`/`xxhash_cbor`. xxh3 is fast enough
to hash every block on the scheduler thread; 128 bits keeps collisions negligible in a
cluster-wide store with billions of blocks. The root is the model name, a content id of the
weights (sampled bytes, so fine-tunes of one architecture never share keys), KV dtype, layout,
block size and sharding. A request's `cache_salt` (as in vLLM's API) starts its chain from a
salted root, which isolates tenants' prefix caches. The key crate has no dependencies on the
engine so the router and stores can import it.

**D29. The core sends the executor only what changed each step, the executor owns sequence
state, and steps can be pipelined** (replaces D5's full `BatchPlan` per step as the boundary).
A `StepDelta` carries sequences to drop, new sequences (tokens, cached prefix, blocks, sampler)
and, per scheduled sequence, how many input tokens to compute, the most drafts allowed and the
blocks appended. Decode steps carry no token ids: the executor feeds each sequence the token it
sampled last. That lets the core schedule step N+1 before step N's tokens reach it, which is
what keeps a GPU busy while the CPU schedules (vLLM's async scheduling, SGLang's overlap
scheduler, both default now, +3–15% throughput). The same delta is what a multi-GPU executor
broadcasts to its ranks (vLLM sends exactly this through a shared-memory ring).
- `Rows` in the core is the executor-side state every executor shares (CPU, CUDA, test fakes):
  it turns a delta into the flat `BatchPlan` kernels read and the sampled rows into results.
- `Executor` is `submit(delta)` / `wait() -> StepResult`; `pipeline_depth` steps may be in
  flight. Depth 1 is the synchronous reference; pipelined and speculative runs are tested to
  produce exactly its tokens. The CPU executor runs a step inside `submit`, so it uses depth 1.
- The bugs vLLM and SGLang hit in this design have rules of their own: the scheduler reserves
  blocks and length for the most in-flight steps can produce; a sequence's blocks are released
  only after the last submitted step that may write them returns; preemption is finishing plus
  re-adding (vLLM's Model Runner V2 design), and an epoch per sequence drops results of steps
  scheduled before it; a sequence that stops mid-pipeline wastes at most the step already
  submitted.
- N-gram drafting moved into the executor. In the core it would need step N's tokens to draft
  for step N+1; in the executor the history is always current (vLLM V2 does the same on GPU).
- Not decided yet, because they depend on the CUDA executor: building inputs on the GPU, the
  two-phase forward/sample split for grammar-constrained sampling, and the broadcast transport.

**D30. Layers that keep the same kind of KV state form a group with its own block pool; one
block hash keys every group's prefix cache** (`KvCache`; replaces one pool for all layers).
Models now mix layer kinds: gpt-oss and Gemma 3 alternate full and sliding-window attention,
Qwen3-Next and Nemotron-H mix attention with recurrent state, DeepSeek keeps an MLA latent. A
window layer needs only its window, so one pool sized for full attention wastes most of its
memory on them; and prefix hits must stay correct across kinds, which agent traffic depends on.
- Kinds today: `Full` and `Window(w)` (MLA is `Full` with a smaller block). A recurrent kind
  will add a state snapshot per resume point; the interfaces below already take it.
- Every sequence has one table per group, all the same length. Window groups give back blocks
  wholly behind the window as the sequence moves on (`NULL_BLOCK` in the table; kernels start
  at the window). Freed blocks keep their hash in the LRU list, so they still serve hits.
- A hit is the longest cached prefix every group can resume from: full groups need all its
  blocks, window groups only the blocks under the window before the resume point (vLLM's rule).
- Separate pools per group, as TensorRT-LLM does, not vLLM's single pool with one page size:
  vLLM had to pad pages to the largest kind (1568-token blocks on Falcon-H1, fp8 saving
  nothing) and is now moving to per-group page sizes. The executor sizes each window group for
  its window and a step's tokens for every sequence, twice over so recent blocks stay cached,
  and gives the rest to full groups in equal block counts.
- Full blocks are registered in the prefix cache when they are scheduled, not when the step
  returns (as vLLM does): steps run in order, so any later reader runs after the writer, and a
  window block can leave the window before its step returns.

**D31. KV moves between tiers as typed lists in the step delta, a block store behind the cache
keeps what the cache gives up, and the engine publishes its prefix changes for routers.**
Agent traffic re-sends a growing context every turn, so throughput hinges on whether that
context is still somewhere when the next turn arrives: in this engine's cache, in a slower tier
behind it, or on another engine a router can send the turn to. SGLang's hierarchical cache
reports up to 6x throughput on such traffic, LMCache up to 15x on multi-round QA, and Dynamo
and llm-d cut time to first token 20x and more with cache-aware routing on production traces.
- The delta carries `evicts`, `saves` and `loads` (`BlockCopy`: hash, group, block), applied
  in that order before the step computes. Not vLLM's opaque per-connector metadata blob, which
  made connectors re-derive state the scheduler already had.
- A cached block is saved when the cache reuses it (write-back, SGLang HiCache's mode): the
  store holds exactly what the cache gave up, nothing is written twice, and every group is
  covered, including window blocks trimmed mid-sequence. Saving finished sequences instead
  missed those and gave no hits on a re-sent prompt with a window model.
- The core owns the store's index and LRU eviction; the executor moves bytes. A sequence whose
  prefix the store extends waits one step in `loading` while its blocks load, then runs from
  the end of the prefix (vLLM's `WAITING_FOR_REMOTE_KVS`). A failed load drops those entries
  and readmits the sequence without the store (vLLM's recompute policy).
- Today the store is host memory beside the CPU cache (`--kv-store-gb`); on a GPU it is the
  host-DRAM tier, and remote stores and other engines are more sources for the same loads.
- Events: `BlockStored` / `BlockRemoved` / `AllBlocksCleared` with a `medium` (device or
  store), the shapes vLLM publishes, so our router and Dynamo or llm-d can read them.
  `GET /kv/events?after=N` returns numbered events with a reset flag when the reader fell
  behind; `GET /kv/info` gives the hash root and block size a router needs to hash requests
  itself; `/metrics` gives load. Events cover the primary group (the first full-attention
  group), which decides how far a prefix reaches.

**D32. A model is built as a graph of unfused operations; passes fuse it; it lowers to the
flat program the executor runs** (`graph.rs`; replaces fusions written by hand in `compile`).
vLLM, TensorRT-LLM and Modular MAX all moved fusion out of model code into rewrite passes,
because hand-fused model code is what makes each new model expensive. SGLang dropped
torch.compile for CUDA-graph capture and got faster with a quarter of the code, so the graph
stays small and specific to us, not a general tensor compiler, and the executor keeps
interpreting a flat instruction list, which is what CUDA graphs capture.
- Builders write ops at the meaning level: norm, residual add, projection, q/k norm + RoPE,
  KV write, attention, SwiGLU, MoE, gather of sampled rows, sample. Projections that every
  model computes together (QKV, gate/up) are one op, as vLLM's merged linear layers are.
- Passes today: move the gather of sampled rows above the final norm (non-sampled rows skip
  it), fuse each residual add into the next norm, fuse the last add into the gather. Each finds
  one pattern; lowering refuses ops the executor has no instruction for, so a missing fusion
  fails at load, not silently.
- Not yet: sharding annotations on values (with tensor parallelism), per-shape kernel choice
  from a tuned table, and the GPU fusions (activation into the matmul epilogue). Each is a new
  pass or a new lowering of the same graph.

**D62. Every KV group gets the same block count** (replaces D30's sizing of window groups for
running sequences only). A prefix resumes at a depth only where every group still holds its
blocks, so the smallest group's history bounds what the whole cache can serve. On an H200 with
gpt-oss-20b the window group held about 1,300 blocks beside 300,000 full-attention ones: with 16 in
flight a prompt sent again was prefilled again (64 of ~800 tokens cached), where vLLM answered
in 20 ms. Equal counts halve the tokens the cache holds for a model whose layers alternate, and
every one of them can be resumed.
Measured again 2026-12-31 (H200, gpt-oss-20b, AgentX, one run each): a window group sized for
its running sequences (11,520 blocks at 1,024 sequences) let full attention hold 4.62M tokens
instead of 2.40M, but cache read fell from 92.6% to 6.2% at 32 users (39.2K to 11.6K tokens/s)
and from 36.3% to 3.8% at 64. AgentX resumes at the end of the previous prompt, where the window
blocks were given back early in that request's life and were evicted long before the next turn
arrived. To get both, size and retention, window and full groups need to share one pool.

**D67. The step's token budget is 2,048 on a GPU and belongs to the setup.** At 512 every
admission stall under load was the budget: on an H200 with gpt-oss-20b, 1,024 clients of 1K
prompts waited 54 s for a first token. A sweep without speculation (512 / 2,048 / 4,096 / 8,192):
output at 1,024 clients 6.9K / 9.7K / 10.0K / 10.1K tokens/s with time per token 36 / 74 / 81 /
83 ms; 8K prompts at 32 clients reached their first token in 13.1 / 6.5 / 1.3 / 1.1 s; 64 clients
and fewer did not change. 2,048 takes most of the short-prompt gain; long prompts want more and
pay for it in time per token, so a setup chooses each step's tokens (`step_tokens`, D71),
bounded by the launch value because step buffers are sized for it (8,192 costs 6.6% of the KV
cache). The CPU keeps 512: a chunk there holds decode rows far longer.

## Agentic traffic, measured

**D33. Levers are ranked by replaying real agent traces through the real scheduler and KV cache
with a simulated GPU** (`insystem replay`). The AgentX corpus (SemiAnalysis's Claude Code
sessions, public on Hugging Face) records every request's timing, lengths and 64-token prefix
blocks; replaying it through our own core, with a cost model in place of the model, measures
hit rate, recompute, preemptions, throughput per GPU and time to first token for any cache,
store, admission or routing design before a GPU exists. Published numbers agree with it: one
session alone hits ~96% of its prompt tokens in the cache, the corpus's ceiling.

**D34. A request is admitted only when its whole uncached prompt plus a decode reserve fits
beside what running requests were promised** (replaces admitting whenever the next chunk fits).
Agent prompts are 100K–250K tokens. Admitting one because its first 8K-token chunk fit let it
outgrow the cache, and every preemption threw away a long context that was then recomputed:
with 16 sessions on one GPU, 13,000 preemptions and half the throughput. With footprint
admission preemptions fall to near zero; with the block store beside it, the hit rate goes from
45% to 96% and throughput per GPU 2.7x (11.1K to 29.4K tokens/s). The reserve (512 output
tokens) does not look at a request's `max_tokens`; agents' replies are a few hundred tokens and a
reply that outgrows it still falls back to preemption. This is SGLang's conservative admission;
vLLM admits greedily and preempts.

**D35. The router places by session: a session's requests go to the engine it started on.**
Across 4 GPUs and 32 concurrent sessions, session-sticky routing reaches the hit-rate ceiling
(95.5%) and 21.9K tokens/s per GPU; scoring engines by cached prefix and load (Dynamo's KV
router) reached 85.5–92.7% and 18.2–20.0K, because its load term moves sessions and splits
their contexts; round-robin reached 32% without a store. The session id is the benchmark's own
affinity header (`X-Session-ID` / `X-Correlation-ID`). The cost is imbalance: the busiest GPU
does ~20% more work than the mean.

**D36. The block store index is a handle an engine owns or shares with others.** Whether state
lives with each engine or in a cluster-wide store is now a deployment choice, not a code path.
With session routing the two perform the same, since affinity keeps state local; with routing
that ignores sessions a shared store recovers most of the loss (round-robin 32% to 92%). The
shared store's remaining case is when affinity breaks: failures, scaling, moving hot sessions.

**D37. Sessions stay where they started, and each engine's block store is its own; the shared
store waits for a measured need.** With session routing, one engine failing in a 28-hour replay
changed nothing measurable (a few live contexts recomputed once), and moving sessions off busy
engines to even the load cost more hit rate than it bought (95.5% to 88–94%, throughput per GPU
down 5–12%, p90 time to first token no better). A shared store halved the cost of moving but did
not make it worth doing. The shared store stays possible (D36) for when failures, scale-in or
long-lived imbalance are frequent enough to measure.

## GPU execution

**D38. The GPU executor is native Rust and runs kernels from kernel packages; Python is only in
the offline toolchain.** A kernel package holds compiled kernels (cubin) and a manifest (op,
GPU architecture, shape range, arguments); kernels are written, generated, adopted (FlashInfer
through its C ABI, Triton compiled ahead of time, cuBLAS) and tuned offline, then loaded by name.
Chosen over a PyTorch executor process behind the Rust core:
- Per-customer kernel packages: generated and tuned kernels ship as artifacts, with no Python
  stack in production.
- One language across core, executor and router: no process hop or serialization in between.
- Full control of memory, graphs and step preparation, so the optimization loop can tune
  anything, not just what a library exposes.
- Lean, reproducible deployments: no PyTorch/CUDA version juggling per customer, and no
  compiling kernels at startup.
The cost is writing the host-side preparation each kernel family needs (what PyTorch-based
libraries ship in Python) and keeping it current; most of the industry runs PyTorch executors
for that reason. With the same kernels the speed difference is the CPU time per step that
async scheduling and CUDA graphs do not hide: a modest edge, not the reason for the choice.

**D39. The CUDA executor interprets the same Program as the CPU executor; it starts from plain
reference kernels and cuBLAS, and keeps f32 everywhere but weights, the KV cache and matmul
inputs.** One program for every executor keeps a new model a new graph builder (D32), not a new
forward pass per device. Each op gets a deliberately simple kernel first (one block per token
and head for attention, one thread per output for MXFP4 experts): it is the correctness
reference the equivalence check holds against transformers, and the baseline every tuned,
adopted or generated kernel in a package must match and beat. Dense bf16 matmuls use cuBLAS from
the start, since it is already near the hardware's peak. The residual stream, projection outputs,
routing and softmax stay f32 at a negligible cost in memory, so differences from the fp32
reference come from bf16 weights and KV alone. The block store is host memory behind the GPU's
KV cache, with the same saves, loads and evictions as the CPU executor's.

**D40. A bf16 engine is held to transformers' own bf16 drift: its mean log-prob difference from
the fp32 reference must not exceed transformers-in-bf16's, and no token may exceed twice
transformers' largest.** On gpt-oss-20b, transformers in bf16 drifts 0.017 on average and 0.132
at most from its fp32 run. The CUDA executor drifts 0.010 to 0.013 on average in every batching,
chunking and prefix-cache layout tried, but its largest single difference ranges 0.08 to 0.20,
landing on a different token in each layout: the largest of one sample is a noisy tail statistic,
so it cannot be a tight gate, while the mean is stable and measures precision. A fixed 0.05
remains the tolerance for references without a bf16 measurement (the f32 CPU executor).

**D68. Decode rows attend on tensor cores, and a step's decode rows never go through the
prefill kernel.** Measured on an H200 with gpt-oss-20b against vLLM (AgentX, 32 clients: time
between tokens 171 ms against 10.6 ms):
- The split-K decode kernel did scalar multiply-adds, 16 partitions at most: 16 rows at 100K
  context took 48 ms a step. `attention_decode_tc` gives one warp to each (row, kv head,
  partition): its 16 mma rows are the kv head's 8 query heads in bf16 and their rounding
  remainders (the softmax weights likewise), keys come 16 at a time straight from the paged
  cache, and a row takes one partition per 80 keys up to what the partial buffers hold.
  `attention_decode_merge` combines the partitions (a merge inside the last warp cost more than
  the launch). Step times, old to new: 16 rows at 100K 47.7 to 21.1 ms, 16 at 33K 18.8 to 10.2,
  128 at 1K 14.5 to 12.2, 1 row at 1K to 100K unchanged within 0.2 ms.
  At 16 rows and 100K it reads the cache at about 2.8 TB/s, so memory now bounds it.
- A step of 64 tokens or more ran every token through the prefill kernel, which makes one pass
  over a sequence's keys per distinct sequence in a 16-token tile: a decode row cost a whole
  tile's pass, and decode-only steps of 64 rows cost more than 48. The executor now lists a
  step's tokens as those of sequences with under 8 tokens, then the rest (`StepIo::sel`); the
  decode kernel takes the first list and the prefill kernel tiles the second.
- The prefill kernel divided by the block size for every 16 bytes it fetched; with a shift for
  power-of-two block sizes its attention is 13% faster (64K prompt: 15.0K to 16.2K tokens/s).
  Trying it showed what does not bound that kernel: fetching chunks further ahead, sharing a
  chunk among more warps, and fewer instructions around the mma each changed nothing.
- AgentX with this, D67 and D69, total tokens/s before, after and vLLM's: 8 clients 8.2K, 13.2K,
  13.8K; 16 clients 14.2K, 19.3K, 19.3K; 32 clients 10.9K, 39.2K, 47.7K (first token 7.7 to
  0.40 s, time between tokens 171 to 23.8 ms; vLLM 0.42 s, 10.6 ms); 64 clients 2.7K, 14.4K,
  72.3K, where cold prefill of ~80K-token prompts at about 16K tokens/s is what is left.
- The two decode kernels agree to one bf16 unit of the output (relative RMS 1e-4). The
  equivalence check passes in every layout, but its largest-difference gate (D40) turns on one
  token of the reference (prompt 5, token 11) whose log-probability moves by 0.05 to 0.26 with
  the order of summation in either kernel: partitions of 80 or 96 keys pass, 48, 64 and 128
  exceed the 0.238 limit by up to 0.02 in one to four layouts, at the same mean (0.012 to 0.016).

**D70. A drafting row is charged the drafts rows have been feeding, not the most it may feed.**
The step budget charged every row that may draft its token plus the setup's draft depth,
so at depth 6 a 512-token step admitted 73 rows whether or not any of them had a draft to
offer, and 256 clients of 1K prompts waited 34 s for a first token (2 s without speculation).
The scheduler now charges the mean drafts per drafting row over recent steps, rounded up, once
it has seen 64 such rows; since that is an estimate, the executor cuts a step's drafts to what
its buffers hold (`Rows::max_step_tokens`). On an H200 with gpt-oss-20b at a 512-token budget
and depth 6: 256 clients 5.5K to 7.8K output tokens/s, first token 34 to 11.8 s (measured on a
build that also had D68, so part of the throughput is the decode kernel's).

## Serving as a product

**D41. Chat replies are parsed in the model's own format, and structured output is a grammar
over that whole reply.** Reasoning and tool calls come back as `reasoning_content` and
`tool_calls`, read token by token by a parser chosen from the chat template (Harmony for
gpt-oss, Hermes `<think>`/`<tool_call>` for Qwen3 and others). `response_format` and a forced
`tool_choice` become one llguidance Lark grammar for the full reply, with the reasoning left
free text and only the answer or the calls held to the schema; constraining only the answer
would need the engine to know where reasoning ends, which the grammar already does. The mask is
a bitset over the vocabulary, applied in the sampler (CPU and CUDA) while log-probabilities
stay those of the unmodified model. A constrained sequence takes no draft tokens and is not
scheduled ahead of its last sample, since its next mask depends on that token; unconstrained
sequences in the same batch keep both.

**D69. A request ends in the engine when its client is gone, at any point.** A stream noticed
a closed connection only when an event failed to send, and none is sent before the first token;
a non-streamed request never noticed. On AgentX at 64 clients, 19 requests whose client had left
were still prefilled one after another (first token after ~690 s, read by nobody). Each request
now holds a guard that aborts it when its handler or stream task ends, and a stream waits on the
connection as well as on the engine. On an H200: one prefilling and two queued 60K-token
requests were gone within a second of their clients hanging up.

**D42. Builds are portable and kernels are chosen at run time.** Binaries and images target
x86-64-v3; AVX-512 and AMX kernels are registered with a support check and `auto` picks the
best one the CPU has. A build for the build machine's CPU crashed on CI runners without
AVX-512, and an image must run on any node it is scheduled to.

**D43. An engine drains before it exits.** On SIGTERM it answers `/ready` and new requests
with 503, finishes what it holds, then closes; the router treats a 503 as an engine that is
down and retries the request on another. A panic on any thread ends the process, so the
supervisor restarts an engine rather than leaving a server without a working engine thread.

**D44. Replaced by D71.** The engine still measures step times by rows and, in the shadow, how
often the n-gram drafter would have been right; what it does with them is D71.

**D45. Grammars bound whitespace, and the server is tested end to end on a random model.** A
JSON grammar that allows any whitespace lets a model fill its output with it; a random-weight
model in the end-to-end test did exactly that. JSON now allows one space, or a line break and
up to 24 indentation characters, between tokens, which still admits pretty-printed output. A
prompt whose reasoning is already closed (thinking turned off) gets no second `<think>` block.
`tools/e2e.py` serves a two-layer random Qwen3 with the real Qwen3 tokenizer behind the router
and checks every endpoint, structured output, sessions, plans and a drain under load; with
random weights, every JSON value and tool call in a reply comes from the grammar.

**D46. Metrics are Prometheus text, written by hand; logs are lines on stderr.** `/metrics`
serves request histograms the HTTP layer keeps (time to first token, inter-token latency,
request latency) beside the engine's counters and gauges, read from the same snapshot as
`/stats`, the JSON a router or a person reads. A metrics library would add a registry and
global state for what is a few counters and three fixed-bucket histograms. Every finished
request writes one log line (id, session, finish reason, tokens, cached tokens, latency);
`--log-json` makes every line a JSON object for a log pipeline, and the chart turns it on and
annotates engine pods for scraping.

**D47. An engine bounds what it holds and refuses the rest with 429.** It answers a new
request 429 with `Retry-After: 1` once it holds `max_num_seqs + max_queued_requests` (1024)
requests, so overload shows up as a fast, retryable refusal instead of a growing queue whose
latency no client asked for. The count is of requests the server is answering, kept by the
HTTP layer, so it needs no round trip to the engine thread. The router tries another engine
on a 429 without marking the first down (it is busy, not broken) and passes the 429 on when
none can take it; a 503 (draining) still marks an engine down. `--request-timeout-s` (off by
default: agent turns can be long) aborts a request in the engine and answers 504, or ends a
stream with an error event.

**D48. `n` choices are separate engine requests; stop strings are cut in the server;
alternatives come from the sampler.** Each of `n` choices is its own request on the same
prompt, so the prefix cache computes the prompt once and the scheduler batches the choices like
any other requests; with a seed, choice `i` uses `seed + i`. Stop strings are matched on the
decoded text as it streams, holding back any tail that could begin one, and the request is
aborted at the match; for chat they apply to the answer, not to reasoning or tool calls. Top
log-probabilities are computed by the sampler from the unmodified logits, on the CUDA executor
by copying back only the rows that ask for them.

**D49. `/v1/responses` is a translation onto chat, with nothing stored.** Input items become
chat messages (reasoning attaches to the assistant turn that follows it, consecutive calls are
one turn) and the reply's reasoning, text and tool calls become output items, so the Responses
API shares the chat path's template, grammars, parsers and metrics. The server keeps no
responses: `previous_response_id` is refused and clients send the whole conversation, which the
prefix cache makes cheap. Only function tools are accepted.

**D50. Chat's default `max_tokens` is the rest of the context.** An agent turn has no natural
length, so a chat request without `max_tokens` may run to `--max-model-len`; completions keep
the OpenAI default of 16. A prompt that already fills the context is a 400, not a request that
ends at once.

**D51. A sick engine exits; the orchestrator restarts it.** The engine thread is the one place
work happens, so its failures end the process: a failed step (already), a panic on that thread,
and a stall, where it has been busy for `--stall-timeout-s` (300) without finishing a step or
command, as with a hung device or a deadlock. Exiting (code 70) loses the requests in flight,
which a stuck engine had lost anyway, and lets Kubernetes or systemd restart it and the router
send its sessions elsewhere; an engine that kept answering HTTP while its thread was dead would
hold requests forever.

**D52. Soak and chaos run in CI, a minute long.** `tools/soak.py` sends mixed agent-like
traffic (streams, clients leaving mid-answer, `n`, forced tool calls, stop strings, long and bad
prompts) through the router to two engines and kills one every 20 s. Only streams the killed
engine was answering may fail; afterwards both engines must hold nothing and the survivor's
memory must be flat. A minute in CI catches leaks and recovery bugs on every change; longer
runs use `--minutes`.

**D53. Disaggregation reuses the block store: a prefill engine's store is the decode engine's
source.** `serve --role prefill` saves every finished request's full blocks to its store; a
decode engine sent a request with `x-kv-source` (a `--kv-peer` it trusts) fetches the prompt's
blocks it lacks from that store (`POST /kv/blocks`) into its own, and the request is admitted
as an ordinary store hit (D31). The router (`--prefill URL`) runs each request on a prefill
engine cut to one token, then sends it to the decode engine naming that prefill engine. No new
admission path, no new executor path beyond reading and writing store entries, and every
failure (prefill down, fetch failed, blocks evicted) falls back to computing the prompt.
- The decode engine still computes the last prompt token, as with any prefix hit, so the
  prefill's own sampled token is discarded: one wasted decode step per request, in exchange for
  a single admission path.
- Blocks travel as bytes over HTTP through host memory: enough to prove the protocol and the
  scheduling on one machine; GPU-to-GPU transfer (NIXL/RDMA) is a faster transport for the same
  `ExportedBlock`s.
- Every request is prefilled remotely. For agent traffic most of a turn's prompt is already on
  the session's decode engine, so routing only requests whose uncached suffix is long (the
  router can learn what each engine holds from `/kv/events`) is the next lever, measured once
  there are two GPUs to split.

**D54. A model splits over ranks by a graph pass and per-rank weight slices; the scheduler never
knows.** `ModelSpec::sharded(n)` gives one rank's shapes: attention heads, KV heads and dense
intermediate columns divided by `n` (tensor parallel, Megatron's column/row split), experts in
contiguous ranges of `n_experts / n` (expert parallel), with embeddings, norms, router and LM
head on every rank. The `shard` pass puts an `AllReduce` after each op whose output is a
partial sum (output projection, down projection, MoE block); the other passes and the lowering
are unchanged. Each rank keeps its own KV heads under the same block tables, so the core,
prefix cache, store and disaggregation see one engine; a store entry is every rank's bytes for
that block, and the fingerprint names the split so differently split engines never share blocks.
- Communication is a trait (`Comm::all_reduce_sum`); ranks that are threads of one process use
  `LocalComm`, which sums in rank order so every rank holds the same bits and samples the same
  token. NCCL on GPUs is another implementation of the same call.
- On the CPU, `--tensor-parallel-size 2` exists to prove the split against transformers in CI
  (every tiny model, the MoE one expert-parallel): the CPU kernel pool serves one rank at a
  time, so it is not faster.
- Expert parallelism here reduces with an all-reduce, each rank routing every token: simple and
  right at small batch. All-to-all dispatch, which sends each token only to the ranks holding
  its experts, is the next step for large batches, behind the same pass and `Comm`.

**D55. On CUDA a step is queued, not run: the host plans step N+1 while the GPU runs step N,
and decode steps replay CUDA graphs.** `submit` stages the step's inputs in one of two
page-locked slots, queues the copies, the forward pass and the copy of its samples back, and
returns; `wait` blocks on that step's event (vLLM's async scheduling, SGLang's overlap
scheduler). Pageable copies would synchronize the stream, so every per-step copy goes through
the slots.
- The core already scheduled ahead of known tokens (D29); the executor's `Rows` now does too. A
  row sampled without drafts holds a placeholder, and the next step lists it in `fills`: a
  kernel copies the previous step's sampled token into the input on the device. A sequence with
  drafts in flight, or asking for drafts, waits for the step before it (`Rows::ready`), since
  its next input depends on how many were accepted.
- Steps where every sequence feeds one token and samples one replay a graph captured at load
  for the next larger batch size (1, 2, 4, 8, then multiples of 16). Padding rows read KV slot
  -1, which the KV write skips, and their samples are discarded.
- The KV cache takes `--gpu-memory-utilization` (0.9) of the GPU, counting only this process's
  memory, less the weights, scratch, the shared store and 1 GiB for cuBLAS and the graphs.
- `tools/gpu-golden.sh` holds every mode (eager or graphs, depth 1 or 2, chunked, preempted,
  store hits, drafts) to the transformers equivalence check of D40; on an H200 with gpt-oss-20b
  every mode drifts 0.009 to 0.010 on average, as eager does.
- Measured there, graphs and overlap together add ~3% (50.2 to 51.8 tok/s for one stream, none at
  16): today's reference kernels keep the GPU busy long enough to hide launches and host work.
  The plumbing is there for when the kernels are fast.
- Sampling buffers hold every row of a step: verifying drafts samples each of them.

**D56. A decode engine reads a prefill engine on its machine in place.** Moving a prompt's KV
as HTTP bytes costs more than computing it for long prompts (gpt-oss-120b holds ~74 KB per
token). A prefill engine's store is therefore memory other processes map: on a GPU an IPC
allocation the KV cache is saved into by device copies queued on the stream, on the CPU a
`/dev/shm` file. `/kv/info` publishes it (with the machine's boot id); the decode engine maps
it once, locates the prompt's entries (`POST /kv/locate`: slot and generation), copies them out,
and locates them again, keeping only the leading blocks whose slots were not rewritten
meanwhile. No pins, leases or cleanup across processes: a slot's generation changes on every
write and free. Peers on other machines, or of another device kind, get bytes (D53). A peer
whose KV layout fingerprint differs is not used.
- A GPU decode engine copies a GPU peer's entries device to device into its own store (the
  CUDA store is device memory) and indexes them only once they are found still in place, so the
  store stays the one admission path. Measured on one H200 with gpt-oss-20b: 160 MB of KV (6.5K
  tokens) in 6 ms, against 255 ms through host memory; the router's whole request fell from 0.95
  to 0.61 s. A CPU store copies a CPU peer's entries the same way, out of its mapping.
- The CPU file is unlinked at creation and read through `/proc/<pid>/fd`, so it goes away with
  the process however it ends.
- Every store has an id, returned with each locate: a peer that restarted (same URL, perhaps
  the same pid and fd) is seen as a new store, never read through a stale mapping.

**D57. Each part is reached through one typed interface, so a call can be followed without
comments.** The block store is its own trait (`BlockStore`: describe, locate, read, write,
copy_from, forget), which an executor exposes or not; there are no executor methods that
silently do nothing. The engine owns the KV moves (`export`, `locate`, `import`, then
`copy_from` and `commit` for store to store). The server holds `Box<dyn Device>` and calls the
engine thread only through `EngineHandle`'s async methods, so the order of a fetch, its commit
and the request is explicit. `/kv/info` is a struct both ends share. Two transports: store to
store on one machine (same memory kind), bytes otherwise. The dynamic dispatch costs one
indirect call per step.
- A finished request's saves wait for the next step, while its blocks are already in the store
  index. `locate` and `export` submit pending store traffic first, so a decode engine asking
  right after the prefill answer finds the whole prefix instead of computing it.

**D58. A GPU forward pass is separate kernels under CUDA graphs and PDL, fused by hand in each
model's source; no megakernel and no fusion compiler.** Together AI ("Road to Together
Compiler") measured CUDA graphs plus programmatic dependent launch on ordinary kernels at 98% of
their hand-written megakernel, while a megakernel forces one launch shape on every op (5–19%
slower matmuls there); their rule-based fusion compiler was too rigid to find what agents found by
editing the forward-pass source, and they deleted both. So:
- Each kernel has its own launch configuration, tuned for its shapes.
- Kernels are launched with PDL, so the next one's prologue overlaps the previous one's tail.
- Fusion is written in a model's forward-pass source, by a person or an agent, and kept only when
  the in-situ bench (D59) shows it faster. This replaces D32's fusion passes and D39's one
  Program for every device on the GPU path; the CPU executor keeps them.

**D59. A kernel is judged in situ: inside the real forward pass, on real traffic.** Timing a
kernel alone, or on random inputs, misstates its cost because the cache state and MoE routing
differ: Together found 39–58% errors. `insystem bench --requests` replays real requests through the real
engine and reports step time and tokens/s, with the time of each op measured inside real steps.
Correctness is `insystem check` (D40), unchanged. Whetstone supplies the traffic and judges the
result; the bench lives here because it must run this engine's own forward pass. It replaces
`kbench` (D27).
- Whetstone measured the same on its own engine (H200, Qwen3 MoE, ten kernel variants): timing a
  region alone on captured inputs ranked variants as serving did (r = 0.99) but overstated the
  gain (serving gain ≈ 0.41 × isolated, ≈ 0.58 × in-step), and one search winner scored 1.196×
  alone and −0.02% in serving because the engine's code path had moved under it. Timing in the
  engine cannot drift from it.

**D60. A model on the GPU is one directory: its forward pass and its kernels; a change to either
is judged by replaying real decode steps under the old and the new.** `models/gpt_oss` holds
`forward.rs` (the whole forward pass as straight-line launches, each with its own grid and block
size, so a kernel's launch shape is tuned where it is called) and `kernels/` (its CUDA sources).
That directory is what a person or an agent edits. The executor runs a plan: a forward function,
a kernel package and the decode graphs captured from them.
- `bench --requests FILE --ab` loads a base plan beside the current one and replays every decode
  step base, current, current, base on the same staged inputs, each replay timed by events. It
  reports the base's time over the current's (ratio of sums after a warm-up), a 95% bootstrap
  interval over steps, and medians per batch-size bucket; the base plan answers the requests.
  The method is Whetstone's step A/B, which matched its live in-engine A/B to 0.11 points and
  costs no engine start per measurement.
- The base forward pass is compiled into the same binary (`INSYSTEM_AB_BASE=DIR` at build,
  `tools/ab-base.sh REF ARCH` exports a commit's model directory and builds both kernel
  packages). Unset, the base is this checkout's own, which makes the run an A/A.
- The directory also holds `weights.rs` (the layouts the kernels read, and their loading) and
  the forward pass's own working buffers, so a candidate can change either. The executor keeps
  what is the engine's: the staged inputs, the logits and samples, and the KV cache. A base
  whose `weights.rs` differs loads its own weights; otherwise both plans share one copy.
- Launches go through `insystem_gpu::kernel`, which takes arguments by value and a shape per
  launch, including programmatic dependent launch (D58). Every kernel begins with `pdl_wait()`
  and is launched as a dependent.
- Op times come from a second set of decode graphs that record an event before each op, replayed
  for one step in eight; whole-step times come from the plain graphs on the other steps.
- The bench refuses to run while another process computes on the GPU: Whetstone saw a serving
  result move from +0.72% to +1.84% beside another job.
- The result names the engine commit and a content hash of each plan's forward source and kernel
  package.

- Measured on one H200 with gpt-oss-20b at 4 requests in flight: an A/A run (the same plan on
  both sides) reads 1.000005 with a 95% interval of 0.9999 to 1.0001 over 135 steps; op times
  from the event graphs sum to 43.9 ms against 42.2 ms for the plain graph step. The expert
  kernels are 84% of a decode step (gate/up 50%, down 33%), attention 9%. Every golden mode
  passes with the forward pass written as the model file.
- Programmatic dependent launch on every kernel of the model against the same plan without it,
  same H200: 1.0007 (95% interval 1.0004 to 1.0009) at 4 in flight, 1.0000 at 1. The step is
  two expert kernels wide, so launch gaps are a negligible share of it; PDL stays on, and
  the gain to find is inside gate/up and down. Every golden mode passes with weights, scratch
  and launches in the model directory.

**D61. A vLLM deployment adopts insystem by changing its image.** Teams that serve vLLM on
Modal, Baseten or Kubernetes have a `vllm serve` command, a mounted Hugging Face cache, an API
key and dashboards on `vllm:` metrics; each thing they must change is a reason not to try
another engine. So the compatibility is in the binary, not in a wrapper script:
- Run under the name `vllm`, the binary rewrites `vllm serve MODEL [flags]` to its own flags.
  A flag insystem has is mapped. A flag whose loss would change results or safety (LoRA,
  quantization, a KV dtype, TLS, another chat template or tokenizer, a tool parser it lacks)
  stops the server with the reason: a server that starts and quietly behaves differently is
  worse than one that does not start. Every other flag is ignored with one warning.
- A model named `org/name` is read from the Hugging Face hub cache in the hub's own layout,
  so a cache vLLM filled is used as it is; missing files are downloaded (top-level configs
  and safetensors only), and with no network the cached snapshot is served.
- `--api-key` guards every route but `/health`, `/ready` and `/metrics`, which probes and
  scrapers call without one. The KV routes hold other requests' state, so they are guarded
  too: an engine sends its own key to its peers, and the router passes the client's on.
- `--vllm-metrics` repeats the metrics vLLM also has under its names with its `model_name`
  label; the `insystem_` names remain the source.
- The `vllm` image is the cuda image with vLLM's entrypoint (`vllm serve`), user (root) and
  cache path (`/root/.cache/huggingface`). The `cuda` image keeps its unprivileged user.
What does not carry over is stated, not hidden: one GPU, the model families of D39, no vision
input, no LoRA.

**D71. The engine's choices are a setup, loaded live, judged against a stated target, and found
by search; no rule in the engine picks them.** What serves one kind of traffic best (how
requests are gathered before admission, how many prompt tokens ride beside decode rows, draft
depth) changes with the traffic, and a formula written for it is right for the cases its author
measured.
- **Decision points.** The scheduler asks a policy at four points (`core/setup.rs`). Each
  step: how many waiting requests to admit, how many prompt tokens the step computes, how many
  tokens it holds (up to `--max-num-batched-tokens`), how many drafts per row, and how much
  cache room an admitted request is promised. When a request arrives: where it stands among
  the waiting. When the cache has no room: which running request goes back to wait. When a
  request finishes, for each part of what it leaves cached (a run of blocks alike in hits,
  holders and whether the store has them): the rank its blocks are evicted at, and whether it
  is saved to the block store now, on eviction, or not at all. A setup answers with values,
  or with a script (`step`, `rank`, `victim`, `keep`) over the facts of the engine and of the
  request, run in a box (no files, clock or state; a bound on work). The facts are one table
  per kind (`STEP_FACTS`, `REQUEST_FACTS`, `PART_FACTS`): a field added there reaches scripts
  and the agents' brief together.
  The scheduler keeps every guarantee itself: a waiting request is admitted within 256 steps
  at the front or 256 requests admitted past it, a prompt under way always advances, a
  request with work in the step being planned is not preempted in it, the running request
  that arrived first is never preempted (so two requests that cannot fit together do not
  send each other back forever), and a failing script falls back to the values. A setup changes when things run and what stays cached, never an
  answer. New decision points are added the same way: facts in, a choice out, a bound in the
  engine.
- **Layout.** A setup may name sizes of the engine (`Layout`: most sequences, a step's
  tokens, steps in flight, tokens the cache and the store hold). An engine started with a
  setup takes its layout in place of its flags. A running engine takes the first three from a
  setup it loads, up to the ones it started with (its buffers are that large); the cache and
  the store are allocated at start, and it refuses a setup that names other sizes for them.
  The simulator replays a setup on an engine of its layout; the search starts the gate's
  engine again for each layout the running one does not take (`--gate-command`), so a layout
  is saved only after an engine really served with it. The cache and the store of a layout together stay within what the engine's own
  take. A layout goes live by an engine started in the running one's place: when a saved
  setup of another layout beats everything the engine can switch to, the adapt loop writes it
  to `swap-wanted.json` and runs `--swap-command`.
- **Target.** A TOML file names the metric to maximize and the limits (`server/target.rs`).
  A stretch of serving is scored: limits kept first, then the metric. `tokens_per_dollar`
  counts GPU time spent running steps, so setups differ under traffic that leaves the GPU idle.
- **Recording and replay.** The engine keeps the requests it serves as a trace (arrival, output
  length, block hashes) and its step times by size. `replay` runs a recording through the real
  scheduler under any setup with those step times. Drafts are not simulated.
- **Two clocks** (`server/adapt.rs`, with `--library DIR`). Each window: replay it under every
  saved setup and switch when one beats the current in the same replay; the next window is
  compared with the one before the change and the change is undone if the score fell. A replay
  is acted on only when it puts the current setup on the same side of the limits as the window
  just served did. A setup that was undone stays out until its replay scores apart from the
  replay it was switched to on: it is rejected on that traffic, not on any other. When the
  score stays below what the setup had when accepted, the recent traffic is kept and a search
  is asked for, at most once per `--search-min-gap-s`. No agent runs otherwise.
- **Search** (`insystem search`). Agents get the interface, the target, the engine's sizes and
  step times, the traffic's counts, and every setup tried with its replayed result; nothing
  else. Proposals are compiled and replayed; the best are served on a real engine beside the
  setup it runs, and the traffic's winner there is saved: a proposal that beat that setup by `--gate-margin`, else that setup itself. A saved setup replaces every saved setup it
  beats in a replay of that setup's own recording: one setup per kind of traffic, and nothing
  kept of what lost.
- **Deployment.** The library is a directory on a volume shared by the replicas; each replica
  runs its own loop. A new binary is the only thing that restarts a container.

**D63. The router finds engines through DNS, so engines scale without restarting it.** The
router's session table lives in its memory (D35), so a restart to change `--engine` flags
places every session anew. With `--engines-dns NAME:PORT` it re-resolves NAME every 5 s; the
chart points it at the engines' headless service, which lists only ready pods. A new address
joins the pool and takes new sessions; an address no longer listed is treated as an engine
that is down, so its sessions move on their next request, and it is used again if it returns.
A failed lookup keeps the pool as it was, since one DNS error should not empty it. DNS rather
than the Kubernetes API keeps the router free of a client library and RBAC, and works outside
Kubernetes; the price is a delay of up to the poll plus the record TTL (CoreDNS: 5 s).

**D64. A draining engine hands its sessions' KV to the engines they move to, over the
disaggregation path** (extends D43, D53 and D63). Scale-down used to throw away every moved
session's context, which for agent sessions is the whole prompt again on the next turn. Now:
- On SIGTERM the engine saves every block its cache holds to its store, and from then on each
  finished request's blocks (as a prefill engine does), before it answers the first 503. It then
  drains as before, and keeps serving `/kv/*` for `--drain-grace-s` after its last request.
- The first request of a session the router moves off an engine carries `x-kv-source` naming
  it, unless that engine was found unreachable; a prefill engine's KV wins, holding the whole
  prompt. A draining engine usually leaves DNS (D63) before a request sees its 503, so leaving
  counts as well as a 503 or 429. The new engine fetches the prefix as in D53 and admits it as a
  store hit.
- Trust: an engine fetches only from its `--kv-peer`s, or from `http://IP:PORT` when
  `--kv-peer-dns NAME:PORT` resolves to that address, looked up once per handoff. The router
  knows DNS engines by IP, so names would not match. The chart points it at a second headless
  service, `NAME-engine-peers`, that publishes not-ready pods, so a draining engine stays
  trusted while the router's service lists ready pods only.
- Every failure (no store, the old engine gone, blocks evicted, a layout mismatch) computes the
  prompt, as before. A pod that died without draining also leaves DNS and is named; the fetch
  costs at most the 2 s connect timeout, once per moved session.
- Needs `--kv-store-gb` (with a disk tier, D65, plus `--kv-disk-gb`) large enough for the
  cache; a smaller store keeps the most recently used blocks (saved least recent first).
  Without a store the engine skips the grace period. The grace period is bounded by the pod's
  termination grace period less the longest request; the chart defaults it to 30 s.

**D65. The block store has a local-disk tier behind its memory** (`--kv-disk-gb`,
`--kv-disk-dir`). Agent sessions pause for minutes between turns, longer than host memory can
keep every session's context; LMCache and SGLang's HiCache put local disk (or NVMe) behind host
memory for the same reason. The tier extends D31 rather than adding a path beside it:
- The core's index has two LRU tiers. Memory's least recently used entry moves to disk (the
  delta's `spills`, applied after `evicts` and before `saves` so the slots are free; an entry
  spilled in the step that saves it goes from the cache straight to disk, so a prefill engine
  saving a prompt larger than memory keeps all of it); disk's least recently used entry is
  dropped. A prefix hit on a disk entry is an ordinary `loads`
  entry: the executor reads memory, else disk. A save or import to an entry on disk brings the
  whole entry back to memory, so a window group saved before its full-attention group is kept.
- One file per entry (block hash, group) with a checksum, written by a background thread, so
  the step loop never waits for the disk; entries still queued are read from memory, and past
  1 GiB queued new spills are dropped. A missing or corrupt file reads as absent: the load fails
  and the sequence recomputes, as any failed load does. The directory's entries are deleted at
  start: no persistence across restarts, so each engine needs its own directory.
- Entries on disk cannot be mapped by a peer, so a store-to-store fetch (D53) stops at the first
  of them, or past what this engine's store memory holds, and takes the rest of the prefix as
  bytes (`POST /kv/blocks`), which reads disk. A copy first frees the memory it writes to. An
  import is indexed and written a memory-sized chunk at a time, so a prefix longer than the
  decode engine's memory spills to its own disk instead of being dropped. A drain (D64) saves
  through the same index, so a cache larger than memory spills to disk too, up to the 1 GiB
  queue: the cache is saved in one step, faster than a disk writes.
- Events carry `medium: disk`; a spill is a `BlockRemoved` from the store and a `BlockStored` on
  disk. `/metrics` has entries per tier, disk usage, and blocks loaded per tier (successful
  loads). Disk write failures are not counted yet: they show only as lost hits.
- On a GPU the store is device memory, so a spill copies to the host and a disk load
  copies host to device; both synchronize the stream, and are unmeasured on a GPU so far.
- Replay of 64 synthetic 12-turn sessions (16 at once, 40k-token cache, 20k-token store): hit
  rate 0.38 without the disk tier, 0.89 with 200k tokens of disk. The simulator charges disk
  loads as host loads, so its time to first token is optimistic.

**D66. The live kernel check (D12) assumes the candidate kernel is adversarial.** YAKK (HUD's
kernel grading research) found that kernel checks are fooled by candidates that leave stale
results in a reused buffer, return constants, read only part of the input, or are right only on
the probe they were tried on. The CPU check closes each:
- Before every probe pass the working buffers in `Bufs` (activations, logits) are filled with
  NaN, so a kernel that does not write its output yields NaN, and a NaN anywhere in the logits
  fails the check (before, `f32::max` skipped NaN, so an all-NaN result passed). The current
  kernels' pass sizes the buffers first, so the candidate's passes see NaN throughout; MoE
  scratch outside `Bufs` is not poisoned.
- The probe batch is three sequences of different lengths and token ids (48, 29, 11 tokens, in
  their own reserved KV blocks), and every sequence's last-row logits are compared, so a kernel
  that ignores part of its input or returns a constant differs on some row.
- The candidate runs the probe twice and each run must match the current kernels', so a kernel
  right only on its first call fails.
The metric and tolerance are unchanged: max abs difference over all rows relative to the
largest logit, default 1e-2. Unit tests swap in a matmul that writes nothing, attention that
reads only the first sequence, and attention right only on its first pass, and check each is
rejected. Not covered: the probes are shorter than any sliding window, so a kernel that
mishandles the window passes; probing past a 4096-token window on the CPU costs too much for
a check that runs on every swap.

**D72. A setup is proved before an engine takes it, by trial on an executor that knows what
every KV slot holds.** Opening the scheduler to agents needs a check that costs less than a
GPU and does not depend on how the scheduler is written.
- **The oracle** (`core/oracle.rs`) is an executor that computes nothing. Each KV slot holds a
  digest of every token up to its position; each step, every position a sequence reads must
  hold that sequence's own digest. A prefix hit on another context's block, a block given to
  two sequences, a load that was never made, a block outside the cache, a store over its size
  and more sequences than `max_num_seqs` are errors that name the step, sequence and position.
- **The proof** (`core/proof.rs`, `insystem prove`) draws engines and traffic from seeds:
  caches small enough to force preemption and eviction, window groups, a store with and
  without disk, up to three steps in flight, shared prefixes, sampling, grammars, aborts, and
  one store load in four failing. Every request must finish within a bound of steps with the
  tokens it gets served alone, and the cache must end with every block free. 200 cases take a
  third of a second.
- **Where it runs.** The search proves each proposal before replaying it; `POST /admin/setup`
  and `--setup` prove before loading, and the adapt loop proves a saved setup before it
  switches to it.
- **What it found in the engine itself.** A row dropped with drafts in flight made the result
  code index past its drafts. With three steps in flight, a sequence left out of one step was
  next scheduled reading a sample the executor no longer holds, which the GPU executor
  refuses. With no prefix cache, two requests that cannot fit a small cache together sent
  each other back to wait forever. All three are fixed; tests swap in steps that would answer
  wrongly (`Tampered`) and check each kind is caught.
- **Not covered.** The oracle's model is a function of the last token, so it says nothing of
  kernels or numerics (D12, D40 do). Imports from peers, the drain's save of the whole cache,
  and layouts are not drawn. A proof is trial, not a proof for all inputs.

**D73. A script may plan the whole step; the engine follows it within its own bounds.** The
four decision points (D71) leave the shape of the pass to the engine: every ready decode row,
then prompts, then admission in rank order. `fn plan(f, running, waiting)` is told every
running request and the first 1024 waiting ones and answers who is sent back to wait, who
runs with how many tokens and drafts and in what order, and who is admitted.
- **One pass, two drivers.** The pass is split into `row` (what a sequence may be given),
  `run` (give it, preempting for room) and `admit_front`. The engine's own pass and a plan
  both call these, so a plan cannot produce a step the engine's pass could not: block
  allocation, the prefix cache, the footprint check at admission and the rule that a sequence
  runs ahead only on the step before's sample stay in the engine.
- **Bounds.** An entry the engine cannot follow is skipped. `preempt` sends one request back
  at most 8 times; a running request left out of 64 passes runs first; an overdue waiting
  request is admitted first; nothing is admitted ahead of a request at the front; a step a
  plan gives no work, with none in flight, and a step whose call fails are planned by the
  engine's own pass.
- **Cost.** With 512 sequences decoding, the engine's pass takes 0.13 ms a step, the four
  decision points add 0.05 ms, and a plan that lists every row takes 3.7 ms (development
  build), most of it the interpreter. The pass runs while earlier steps compute.
- **Checked by the proof (D72):** plans that serve, and plans that give no work, send everyone
  back every step, name requests that are not there, never admit, or never advance a prompt.

**D74. A script may rank the free cached blocks again, not only as a request finishes.** `keep`
(D71) decides a block's rank once, when its request finishes; what the cache should hold
changes after that as traffic does. `fn cache(f, blocks)` is called before a step is planned
when cached blocks have lost their room since its last call, with the 256 free cached blocks
next to lose theirs (prefix depth, hits, age, whether the store holds it, rank), and answers
a new rank or `discard` for any of them.
- **Only free blocks, only rank and discard.** The pool moves the block in its order
  (`BlockPool::refate`); a block a sequence holds is not touched, and no block is freed or
  moved by the call, so no answer can change what a sequence reads. The proof (D72) runs
  scripts that rank at random and by depth.
- **Called under pressure only,** so a cache with room pays nothing.
- **Not built:** saving a free block to the store from `cache`, and ranking blocks of groups
  other than the primary apart from it.

**D75. A source edit is judged against what a setup can already do.** Setups, plans and cache
ranking (D71, D73, D74) are what an engine can change while it serves; an edit to the source is
for what they cannot express. `insystem candidate` takes a checkout with an edit and stops it
at the first stage it fails.
- **Scope.** The edit may differ only in the scheduler, cache and policy files (`ALLOWED`). The
  oracle, the proof, the simulator and the target are outside it, so an edit cannot change how
  it is judged. Kernels and executors are outside it too: they need a GPU to judge.
- **Build**, then **proof** (D72) under the engine's own setup, four fixed ones (drafts, the
  decision points, a plan, cache ranking) and every saved one. Each proof's digest of answers
  must equal the unedited engine's, so an edit wrong alone and under load alike is stopped.
  The candidate runs with an empty environment.
- **Simulator.** `insystem score` replays each saved workload under the engine's own setup and
  every saved setup and keeps the best. The running engine and the candidate both do this; the
  candidate is stopped when it is worse on any workload by more than `--margin`, or better on
  none. So an edit passes only by beating the best saved setup, not the default.
- **Agents** (`--agents`) are given the allowed files, the interface setups have, the workloads,
  the saved setups' scores and every earlier verdict, and answer with replacements of exact
  text, each judged in its own copy of the source.
- **Measured on three hand-made edits:** one that lets a sequence run ahead on an old sample was
  stopped by the proof in half a second; a comment was stopped as better on no workload; one
  that holds admission back was stopped as worse on both workloads. A first build of a copy took
  6.6 minutes and a rebuild 3; proof and simulator together took 13 seconds.
- **Trial** (`--trial-command`). An edit that passes the simulator is measured: for each
  workload an engine is started from the unedited binary, then from the candidate's
  (`INSYSTEM_BIN`), with the setup the simulator found best for that binary there, and serves
  the workload's recording. The candidate is stopped when it is worse on any workload by more
  than `--margin`, or better on none.
- **Swap** (`--swap-command`). Run for an edit that passes its trial, with `INSYSTEM_BIN` and
  `INSYSTEM_SOURCE`. Putting that engine in the running one's place is the deployment's: a
  new engine beside the old one, which drains and hands its sessions' KV over (D64).
  `tools/swap.sh` does it on one host, between two ports a router lists. `tools/swap_check.py`
  swaps twice under 8 sessions on CPU: of 19,795 requests none failed, and 15 of the 16
  session moves resumed from the old engine's KV.
- **Not built:** "best a setup can do" is the best saved setup, not the result of a new setup
  search. The agent path has not been run.

**D76. The distributed paths run with real KV bytes and no forward pass** (`serve --device
bytes`, `server/bytes.rs`). The simulator (D33) keeps no KV bytes and charges store traffic as
bytes over one link speed, and its router is its own; the paths between engines (KV fetch store
to store and as bytes, the prefill engine failing, a draining engine handing a session over)
ran only with a model small enough for the CPU, whose KV is a few kilobytes per token. This
executor is the other cut: everything but the forward pass is the serving engine.
- **What is real:** the engine thread, the scheduler, the HTTP server, the router, the block
  store (`ShmStore`, its disk tier), the fetch protocol and the bytes themselves, at the sizes
  the model's `config.json` gives (131 kB per token for an 8B Llama). **What is not:** a step
  waits its modelled time (`CostModel`, without its link term, since the traffic is really
  spent), counted from when the modelled GPU is free, so steps in flight overlap host work as
  on CUDA; every sampled token is one fixed token that does not end the sequence.
- **Blocks say which prefix they hold.** A block a step completes is filled with a pattern
  seeded by the tokens before its end. When a sequence starts with tokens already computed (a
  prefix hit, a load, a fetch), each of their blocks is checked: its first four values, its
  last, and one in 1024 between. A mismatch is logged and counted (`/stats` `kernels`). So a
  fetch that delivers another prefix's bytes, or bytes cut short, is caught without a model to
  give a wrong answer. Drafts are off: they would be judged against made-up tokens.
- **The fingerprint names the executor,** so an engine with real KV never takes these blocks.
- **`--kv-fetch-bytes`** makes an engine fetch a same-machine peer's KV as bytes, which is the
  path between machines; `tools/bytes_check.py` puts a relay of a set bandwidth in front of the
  peer for a link's speed.
- **Measured** on a 2-core cloud VM, 8B Llama shape, one 1,024-token prompt (132 MB of KV): the
  fetch took 228 ms store to store (0.57 GB/s), 452 ms as bytes over loopback and 1,190 ms as
  bytes over 2 Gbit/s; two at once took 452 ms each store to store. The simulator's default
  link term (25 GB/s) gives 5 ms. Every check passed: 4 fetch shapes on each path, the prefill
  engine killed mid-fetch (the request is computed and answered), and a drained engine's
  session resumed on another engine from fetched KV.
- **Found:** an engine short of store drops fetched blocks before their request is admitted.
  With a 0.62 GB store, one of two 1,024-token prompts fetched at once had all 63 of its blocks
  fetched and none cached when it ran, every time; with 1.5 GB both were cached. Nothing holds
  a fetched prefix for the request that asked for it. `bytes_check.py` sizes the store for what
  a run fetches, so its times are of fetches that are used.
- **Not covered:** anything on the GPU (the forward pass, CUDA IPC, copies between host and
  device, a fetch competing with a forward pass for memory bandwidth), RDMA, tensor-parallel
  ranks, and stores larger than the machine's memory: two engines at a time each fill a cache
  and a store. The store's pages are first touched during a fetch, as on any engine that has
  not filled its store yet.
- **Not built:** replay taking the measured fetch times in place of its link term.

**D77. Prefill attention shares each key tile across the kv group and splits long key ranges.**
Measured on an H200 with gpt-oss-20b: a 512-token chunk over a 100K prefix spent 49.4 of a 64.2 ms
step in attention, about 165 TF/s timed alone; vLLM's logged prompt throughput on AgentX implies about 400.
- `attention_prefill_tc` ran a block per 4 query heads over 16 tokens, so each key tile fed 64
  rows and every kv head's keys crossed L2 twice per tile. A block now covers the kv group's 8
  heads (128 rows per tile), and K fragments load with `ldmatrix` instead of 32-bit reads.
- A key range is split into runs, one per 32 chunks of 64 keys and at most 4 (`blockIdx.z`);
  `attention_prefill_merge` combines them. Runs follow each sequence's own length, so a tile of a
  long sequence splits and a short context stays one run: that run writes `out` itself and marks
  the row for the merge to skip, and blocks of runs no range of the tile uses leave before
  reading Q. Window layers are never split (3–4× slower split). The partial buffers grow to 4 runs
  per row of the largest step (134 MB at 2,048 tokens).
- Kernel alone against the old one on a paged cache (ms, 100K prefix): 128 tokens 2.18 to 1.00,
  512 5.38 to 3.91, 2,048 17.97 to 15.69; 4 sequences at 50K over 448 tokens 4.45 to 2.42;
  8 sequences at 8K–90K over 2,044 tokens 11.08 to 8.85; a 1K prefix 0.098 to 0.077 at 512
  tokens and within 0.005 ms at 1,024 and 2,048.
- `bench --profile`, attention per 2,048-token step: 100K 125.4 to 108.3 ms, 32K 53.0 to 46.7,
  8 prompts of 32K 41.0 to 35.5. `bench --ab` over 16 long prompts (4K–45K words): prefill steps
  1.073 (95% interval 1.068 to 1.077) at 2 in flight, 1.077 (1.073 to 1.081) at 8.
- What bounds it now is the mma.sync issue rate with Q's rounding remainders, which double the
  Q K^T multiplies: a Q in bf16 alone measured 1.2–1.3× faster again, and wgmma is the rest.

