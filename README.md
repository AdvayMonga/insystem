# insystem

An LLM inference engine, written from scratch in Rust.

- **Core/executor split:** a model-independent core (continuous batching, one token budget for chunked prefill and decode, preemption by recompute) sends the executor only what changed each step; steps can be pipelined so scheduling overlaps the forward pass.
- **KV cache for mixed layer kinds:** full-attention and sliding-window layers get their own block pools; prefix caching keys every pool by one stable 128-bit block hash (`crates/kvkey`) that routers and stores can compute too.
- **Block store tier:** `--kv-store-gb` keeps blocks the cache evicts and loads them back on later prefix hits.
- **Prefill/decode disaggregation:** `serve --role prefill` engines compute prompts; decode engines fetch their KV (`--kv-peer`), copying a same-machine peer's store into their own (CUDA IPC or shared memory) and others' as bytes; `router --prefill URL` runs each request through both, falling back to plain serving when a prefill fails.
- **Session router:** `insystem router --engine URL ...` keeps each agent session on the engine it started on (by `X-Session-ID` / `X-Correlation-ID`), spreads new sessions, and moves sessions off an engine that stops answering.
- **Router interface on each engine:** `GET /kv/events` (vLLM-shaped prefix events), `GET /kv/info` (hash root, block size), `/stats` (load).
- **Trace replay:** `insystem replay` runs AgentX traces through the real scheduler and KV cache on simulated GPUs, one or many behind a simulated router.
- **CPU forward pass generated from a model spec:** Hugging Face configs (Llama, Mistral, Qwen2, Qwen3, Qwen3-MoE) or a hand-written `insystem.json` build a graph of unfused ops; fusion passes rewrite it and it lowers to an inspectable, per-op-profiled program.
- **Tensor and expert parallelism:** `--tensor-parallel-size N` splits heads, dense layers (tensor parallel) and experts (expert parallel) over ranks linked by a communicator; checked against transformers in CI on the CPU.
- **GPU executor:** `--device cuda --kernels DIR` runs gpt-oss-style models (sinks, sliding windows, YaRN, MXFP4 experts) on one NVIDIA GPU with cuBLAS and the model's own directory (`models/gpt_oss`: `weights.rs`, `forward.rs` and `kernels/`, built offline by `tools/build-kernels.sh`), kernels launched as programmatic dependents; steps overlap with host scheduling, decode steps replay CUDA graphs, and the KV cache fills `--gpu-memory-utilization`.
- **Kernel registry with live swapping (CPU):** kernels are named variants. `POST /admin/kernels` repacks the weights, checks the new kernels against the current ones on a probe batch, and keeps them only if they match.
- **OpenAI-compatible server:** completions, chat and responses (`/v1/responses`, stateless), streaming, token-id prompts, `n` choices, `stop` strings, `logprobs`/`top_logprobs`, `ignore_eos`; tools, `tool_calls` and `reasoning_content` in each model's own format (Harmony, Hermes); `response_format` JSON schemas and forced `tool_choice` as grammars (llguidance).
- **Stands in for vLLM:** run as `vllm`, the binary takes `vllm serve MODEL [vLLM flags]`: flags it has are mapped, flags it cannot honor (quantization other than MXFP4, more than one LoRA adapter) stop it, the rest are ignored with a warning. Models may be Hugging Face ids, found in or downloaded to the hub cache (`HF_HOME`, `HF_TOKEN`); `--api-key` guards everything but `/health`, `/ready` and `/metrics`; `--vllm-metrics` repeats metrics under vLLM's names. The `vllm` image has vLLM's entrypoint and cache path; `deploy/modal` and `deploy/baseten` are the recipes.
- **N-gram speculative decoding:** `--num-speculative-tokens K`, greedy requests, output unchanged.
- **Overload protection:** a request beyond `--max-num-seqs` + `--max-queued-requests` is answered 429 with `Retry-After` (the router tries another engine first); `--request-timeout-s` aborts and answers 504. An engine whose thread panics or stalls (`--stall-timeout-s`) exits so it is restarted.
- **Observability:** `/metrics` in the Prometheus format (time to first token, inter-token latency, request latency, tokens, KV usage, queue, speculation, setup, responses by route and status), one log line per request, `--log-json`.
- **Setups:** what the scheduler chooses (each step's admission, prompt tokens, size, drafts and cache reserve; the order of waiting requests; which request is preempted; the order cached prefixes are evicted in and which are saved) is a setup, values or a sandboxed script, loaded into the running engine with `POST /admin/setup`. A setup may also name a layout (sequences, step tokens, steps in flight, cache and store sizes), which an engine takes when it starts. `--target FILE` states the metric and limits; `--library DIR` makes the engine score each window, switch among saved setups, undo a change that scored worse, and ask for a search when the score stays low. `insystem search` has agents propose setups, screens them in the simulator on recorded traffic, and saves each traffic's winner on a real engine, which `--gate-command` lets it start again for each layout; a saved setup of another layout that would serve better is asked for with `--swap-command`.
- **Soak and chaos test:** `tools/soak.py` runs mixed traffic through the router while killing an engine, then checks nothing leaked.
- **Measurement built in:** `insystem bench` (offline throughput on random prompts, or with `--requests` real requests with GPU time per step and per op inside those steps; `--ab` replays each decode step under a base model file and the current one and reports the speedup with its interval), `bench/serve_bench.py` (InferenceX fixed-length sweep and an AgentX-like multi-turn load against any OpenAI server), `insystem check` (greedy equivalence against transformers fp32, `--repeat` to rerun through the prefix cache and store).
- **Autoresearch loop:** `tools/autoresearch.py` runs one experiment, `autoresearch/LOG.md` has one line per hypothesis and outcome, and `autoresearch/progress.png` charts the results.

```
cargo build --release
./target/release/insystem serve --model /path/to/Qwen3-1.7B
./target/release/insystem bench --model /path/to/Qwen3-1.7B --num-prompts 16 --input-len 128 --output-len 64
python tools/reference.py --model /path/to/Qwen3-1.7B --out ref.json && ./target/release/insystem check --model /path/to/Qwen3-1.7B --reference ref.json
```

Design decisions and their reasons: [DECISIONS.md](DECISIONS.md).
