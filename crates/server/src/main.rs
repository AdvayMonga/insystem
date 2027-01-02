mod bench;
mod bytes;
mod candidate;
mod bench_requests;
mod check;
mod config;
mod device;
mod engine_thread;
mod http;
mod hub;
mod replay;
mod responses;
mod search;
mod adapt;
mod gate;
mod library;
mod record;
mod target;
mod answer;
mod grammar;
mod log;
mod metrics;
mod reply;
mod router;
mod text;
mod trace;
mod transfer;
mod vllm;

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand};
use insystem_core::{Engine, EngineConfig};
use device::Device;
use insystem_cuda::{CudaConfig, CudaExecutor};
use insystem_runtime::{CpuExecutor, ExecutorConfig};

#[derive(Parser)]
#[command(name = "insystem", about = "An LLM inference engine. Any subcommand takes --config FILE.toml.", args_override_self = true)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
    /// Log one JSON object per line.
    #[arg(long, global = true)]
    log_json: bool,
}

/// Cases a setup is proved on before an engine takes it.
pub const PROOF_CASES: u64 = 200;

/// `setup`, once the engine answers rightly under it on `PROOF_CASES` drawn cases.
pub fn proved(setup: insystem_core::Setup) -> Result<insystem_core::Setup, String> {
    insystem_core::proof::prove(&setup, 0..PROOF_CASES).map(|_| setup).map_err(|e| format!("proof: {e}"))
}

#[derive(Subcommand)]
enum Cmd {
    /// Serve an OpenAI-compatible HTTP API.
    Serve {
        #[command(flatten)]
        engine: EngineArgs,
        #[command(flatten)]
        serve: http::ServeArgs,
    },
    /// Generate from one prompt and print the text.
    Generate {
        #[command(flatten)]
        engine: EngineArgs,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 64)]
        max_tokens: u32,
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        /// Wrap the prompt in the model's chat template as one user message.
        #[arg(long)]
        chat: bool,
    },
    /// Print the prompt a chat completion request (JSON, from a file or `-` for stdin) renders to.
    ChatPrompt {
        #[arg(long)]
        model: std::path::PathBuf,
        request: std::path::PathBuf,
    },
    /// Offline throughput, run in-process: random prompts, or real requests with step and op times.
    Bench(bench::BenchArgs),
    /// Compare greedy outputs against a reference file written by tools/reference.py.
    Check(check::CheckArgs),
    /// Replay agentic traces through the scheduler and KV cache with a simulated executor
    Replay(replay::ReplayArgs),
    /// Prove a setup: run it on engines and traffic drawn from seeds and check every answer
    Prove {
        /// The setup's JSON file; none for the engine's own.
        #[arg(long)]
        setup: Option<PathBuf>,
        #[arg(long, default_value_t = PROOF_CASES)]
        cases: u64,
    },
    /// Score every saved workload in the simulator under the engine's own setup and the saved ones
    Score(candidate::ScoreArgs),
    /// Judge an edited copy of the engine's source: build it, prove it, and score it against the saved setups
    Candidate(candidate::CandidateArgs),
    /// Find a setup for a stretch of traffic: agents propose, the simulator screens, a real engine decides
    Search(search::SearchArgs),
    /// Route requests to engines, keeping each session on the engine it started on
    Router(router::RouterArgs),
    /// Print the model spec and the compiled forward program.
    Inspect {
        #[arg(long)]
        model: PathBuf,
    },
    /// List kernel variants.
    Kernels,
    /// Measure memory read bandwidth and AMX peak throughput on this machine.
    Peaks,
}

#[derive(Args, Clone, Debug)]
pub struct EngineArgs {
    /// Model directory (config.json or insystem.json, safetensors, tokenizer.json); `serve` also
    /// takes a Hugging Face `org/name`.
    #[arg(long)]
    pub model: PathBuf,
    /// A PEFT LoRA adapter (directory; `serve` also takes a Hugging Face id) merged into the
    /// weights at load.
    #[arg(long)]
    pub lora: Option<PathBuf>,
    #[arg(long, default_value_t = 64)]
    pub max_num_seqs: usize,
    /// The setup the engine starts with (JSON: `name`, `values`, `script`, `layout`); without it
    /// `serve` takes the library's current setup, and otherwise the default values answer. The
    /// sizes its layout names take the place of this command's.
    #[arg(long, env = "INSYSTEM_SETUP")]
    pub setup: Option<PathBuf>,
    /// The library's current setup, when `--setup` names none.
    #[arg(skip)]
    pub start: Option<insystem_core::Setup>,
    /// Requests the server holds beyond `max_num_seqs` (serve only); more are answered 429.
    #[arg(long, default_value_t = 1024)]
    pub max_queued_requests: usize,
    /// Seconds a request may take before it is aborted and answered 504 (serve only; 0 = none).
    #[arg(long, default_value_t = 0)]
    pub request_timeout_s: u64,
    /// Seconds the engine may stay busy without finishing a step before the process exits
    /// (serve only; 0 = never).
    #[arg(long, default_value_t = 300)]
    pub stall_timeout_s: u64,
    /// Tokens one step computes, prefill and decode together (2048 on CUDA, 512 on the CPU). The
    /// plan may lower it and raise it back; buffers are sized for this value.
    #[arg(long)]
    pub max_num_batched_tokens: Option<usize>,
    /// Write one line per step to FILE: `decode,prefill_seqs,prefill_tokens,drafts,seconds`.
    #[arg(long)]
    pub step_log: Option<PathBuf>,
    /// Longest sequence, prompt and output; defaults to the model's own limit, which it may not exceed.
    #[arg(long)]
    pub max_model_len: Option<usize>,
    /// KV cache size. Defaults to 3 on the CPU; on CUDA, to what `--gpu-memory-utilization`
    /// leaves after the weights and scratch.
    #[arg(long)]
    pub kv_cache_gb: Option<f64>,
    /// Share of the GPU's memory this engine may use, KV cache included (CUDA). Engines sharing
    /// a GPU each take their own share.
    #[arg(long, default_value_t = 0.9)]
    pub gpu_memory_utilization: f64,
    /// Run every step eagerly instead of replaying decode steps from CUDA graphs.
    #[arg(long)]
    pub no_cuda_graphs: bool,
    /// Memory for the block store, which keeps KV blocks after the cache reuses them.
    #[arg(long, default_value_t = 0.0)]
    pub kv_store_gb: f64,
    /// Disk for the block store's disk tier, which keeps the blocks its memory gives up;
    /// needs `--kv-store-gb` and `--kv-disk-dir`.
    #[arg(long, default_value_t = 0.0)]
    pub kv_disk_gb: f64,
    /// Directory of the disk tier, one per engine: entries already there are deleted at start.
    #[arg(long)]
    pub kv_disk_dir: Option<std::path::PathBuf>,
    /// `prefill`: keep each finished request's KV in the block store for decode engines to
    /// fetch (`GET /kv/blocks`); needs `--kv-store-gb`.
    #[arg(long, value_enum, default_value_t = Role::Both)]
    pub role: Role,
    /// An engine this engine may fetch KV from when a request names it in `x-kv-source` (serve
    /// only): a prefill engine, or another engine behind the same router, whose moved sessions
    /// resume from its KV while it drains. Repeat for each.
    #[arg(long = "kv-peer")]
    pub kv_peers: Vec<String>,
    /// NAME:PORT whose resolved addresses are KV peers too, e.g. a headless service listing every
    /// engine pod, draining ones included (serve only). Repeat for each.
    #[arg(long = "kv-peer-dns", value_parser = router::name_port)]
    pub kv_peer_dns: Vec<String>,
    /// Fetch peers' KV as bytes even from a store on this machine, as an engine on another
    /// machine does (serve only): the cross-machine path, run on one machine.
    #[arg(long)]
    pub kv_fetch_bytes: bool,
    /// Ranks the model is split over: attention heads and dense layers by tensor parallelism,
    /// experts by expert parallelism. Each rank gets `--kv-cache-gb` for its KV heads.
    #[arg(long, default_value_t = 1)]
    pub tensor_parallel_size: usize,
    #[arg(long, default_value_t = 16)]
    pub block_size: usize,
    #[arg(long)]
    pub no_prefix_caching: bool,
    #[arg(long, default_value = insystem_kernels::registry::DEFAULT_MATMUL)]
    pub matmul: String,
    #[arg(long, default_value = insystem_kernels::registry::DEFAULT_ATTENTION)]
    pub attention: String,
    /// Worker threads (0 = one per core).
    #[arg(long, default_value_t = 0)]
    pub threads: usize,
    /// Time every op of the forward pass.
    #[arg(long)]
    pub profile: bool,
    /// Draft tokens per greedy sequence per step, proposed by n-gram lookup (0 = off). A setup's
    /// own `drafts` takes its place.
    #[arg(long, default_value_t = 0)]
    pub num_speculative_tokens: usize,
    /// Steps in flight: 2 schedules the next step while one runs. Defaults to 2 on CUDA and 1 on
    /// the CPU, whose executor runs a step inside submit.
    #[arg(long)]
    pub pipeline_depth: Option<usize>,
    /// Output tokens each request is promised KV room for when admitted.
    #[arg(long, default_value_t = 512)]
    pub decode_reserve_tokens: usize,
    /// Run on the CPU, or on CUDA device 0 with the kernel package at `--kernels`. `bytes` runs
    /// no forward pass: steps take their modelled time and the KV cache and block store hold
    /// real bytes of the model's sizes, checked against each sequence's tokens (see `bytes.rs`).
    /// It needs the model's `config.json` only.
    #[arg(long, value_enum, default_value_t = DeviceKind::Cpu, env = "INSYSTEM_DEVICE")]
    pub device: DeviceKind,
    /// Kernel package directory (built by tools/build-kernels.sh) for `--device cuda`.
    #[arg(long, env = "INSYSTEM_KERNELS")]
    pub kernels: Option<PathBuf>,
    /// The base plan's kernel package, set by `bench --ab`.
    #[arg(skip)]
    pub ab_base_kernels: Option<PathBuf>,
    #[command(flatten)]
    pub bytes: bytes::BytesArgs,
}

#[derive(Clone, Copy, Debug, PartialEq, clap::ValueEnum)]
pub enum DeviceKind {
    Cpu,
    Cuda,
    Bytes,
}

/// Bytes of KV one token of context takes in the cache or the store.
pub fn kv_bytes_per_token(spec: &insystem_model::ModelSpec) -> usize {
    spec.layers.iter().map(|l| 2 * 2 * l.attn.n_kv_heads * l.attn.head_dim).sum()
}

/// The setup `a`'s engine starts with: `--setup`'s, else the one given it.
pub fn start_setup(a: &EngineArgs) -> anyhow::Result<Option<insystem_core::Setup>> {
    match &a.setup {
        Some(f) => Ok(Some(serde_json::from_str(&anyhow::Context::with_context(std::fs::read_to_string(f), || format!("--setup {}", f.display()))?)?)),
        None => Ok(a.start.clone()),
    }
}

/// The most tokens `a`'s engine takes in a step.
fn step_tokens(a: &EngineArgs) -> usize {
    a.max_num_batched_tokens.unwrap_or(if a.device == DeviceKind::Cpu { 512 } else { 2048 })
}

/// `a` with the sizes `layout` names, for a model of `spec`.
fn laid_out(a: &EngineArgs, layout: &insystem_core::Layout, spec: &insystem_model::ModelSpec) -> EngineArgs {
    let gb = |bytes: usize| bytes as f64 / (1u64 << 30) as f64;
    let mut a = a.clone();
    a.max_num_seqs = layout.max_num_seqs.unwrap_or(a.max_num_seqs);
    a.max_num_batched_tokens = layout.max_num_batched_tokens.or(a.max_num_batched_tokens);
    a.pipeline_depth = layout.pipeline_depth.or(a.pipeline_depth);
    // A window group takes a fixed share, so the cache's bytes follow the planner, not tokens alone.
    let layers: Vec<_> = spec.layers.iter().map(|l| (l.attn.sliding_window.map_or(insystem_core::KvKind::Full, insystem_core::KvKind::Window), 2 * 2 * l.attn.n_kv_heads * l.attn.head_dim)).collect();
    let budget = insystem_core::kvcache::KvBudget { bytes: 0, block_size: a.block_size, probe_blocks: 0, max_num_seqs: a.max_num_seqs, max_num_batched_tokens: step_tokens(&a) };
    a.kv_cache_gb = layout.kv_tokens.map(|t| gb(insystem_core::kvcache::kv_bytes(&layers, t, &budget))).or(a.kv_cache_gb);
    a.kv_store_gb = layout.store_tokens.map(|t| gb(t * kv_bytes_per_token(spec))).unwrap_or(a.kv_store_gb);
    a
}

/// The engine `a` describes, with the sizes its starting setup's layout names; with
/// `publish_kv_events` it records prefix changes for routers.
pub fn build_engine(a: &EngineArgs, publish_kv_events: bool) -> anyhow::Result<engine_thread::ServerEngine> {
    let start = start_setup(a)?;
    let a = &match &start {
        Some(s) => laid_out(a, &s.layout, &insystem_model::hf::load_spec(&a.model)?),
        None => a.clone(),
    };
    anyhow::ensure!(a.role != Role::Prefill || a.kv_store_gb > 0.0, "--role prefill keeps KV in the block store: set --kv-store-gb");
    anyhow::ensure!(a.kv_disk_gb <= 0.0 || (a.kv_store_gb > 0.0 && a.kv_disk_dir.is_some()), "--kv-disk-gb needs --kv-store-gb and --kv-disk-dir");
    let kv_disk_bytes = (a.kv_disk_gb * (1u64 << 30) as f64) as usize;
    if a.threads > 0 {
        let _ = rayon::ThreadPoolBuilder::new().num_threads(a.threads).build_global();
        insystem_kernels::par::set_threads(a.threads);
    }
    let t0 = std::time::Instant::now();
    let limit = insystem_model::hf::load_spec(&a.model)?.max_position;
    let max_model_len = a.max_model_len.unwrap_or(limit);
    anyhow::ensure!(max_model_len <= limit, "--max-model-len {max_model_len} exceeds the model's limit of {limit} positions");
    let kv_cache_bytes = a.kv_cache_gb.map(|g| (g * (1u64 << 30) as f64) as usize);
    let max_num_batched_tokens = step_tokens(a);
    let exec: Box<dyn Device> = match a.device {
        DeviceKind::Cpu => {
            let cfg = ExecutorConfig {
                kv_cache_bytes: kv_cache_bytes.unwrap_or(3 << 30),
                kv_store_bytes: (a.kv_store_gb * (1u64 << 30) as f64) as usize,
                kv_disk_bytes,
                kv_disk_dir: a.kv_disk_dir.clone(),
                block_size: a.block_size,
                max_num_batched_tokens,
                max_num_seqs: a.max_num_seqs,
                max_model_len,
                matmul: a.matmul.clone(),
                attention: a.attention.clone(),
                profile: a.profile,
                lora: a.lora.clone(),
            };
            match a.tensor_parallel_size {
                1 => Box::new(CpuExecutor::load(&a.model, cfg)?),
                n => Box::new(insystem_runtime::TpExecutor::load(&a.model, cfg, n)?),
            }
        }
        DeviceKind::Cuda => {
            anyhow::ensure!(a.tensor_parallel_size == 1, "--tensor-parallel-size above 1 runs on the CPU executor only so far");
            let kernels = a.kernels.clone().ok_or_else(|| anyhow::anyhow!("--device cuda needs --kernels DIR"))?;
            Box::new(CudaExecutor::load(
                &a.model,
                CudaConfig {
                    kernels,
                    kv_cache_bytes,
                    gpu_memory_utilization: a.gpu_memory_utilization,
                    cuda_graphs: !a.no_cuda_graphs,
                    kv_store_bytes: (a.kv_store_gb * (1u64 << 30) as f64) as usize,
                    kv_disk_bytes,
                    kv_disk_dir: a.kv_disk_dir.clone(),
                    block_size: a.block_size, max_num_batched_tokens, max_num_seqs: a.max_num_seqs,
                    max_model_len,
                    profile: a.profile,
                    lora: a.lora.clone(),
                    base_kernels: a.ab_base_kernels.clone(),
                },
            )?)
        }
        DeviceKind::Bytes => {
            anyhow::ensure!(a.tensor_parallel_size == 1, "--device bytes models one rank");
            let spec = insystem_model::hf::load_spec(&a.model)?;
            let cost = a.bytes.cost(&spec);
            Box::new(bytes::ByteExecutor::new(
                spec,
                bytes::BytesConfig {
                    kv_cache_bytes: kv_cache_bytes.unwrap_or(3 << 30),
                    kv_store_bytes: (a.kv_store_gb * (1u64 << 30) as f64) as usize,
                    kv_disk_bytes,
                    kv_disk_dir: a.kv_disk_dir.clone(),
                    block_size: a.block_size,
                    max_num_batched_tokens,
                    max_num_seqs: a.max_num_seqs,
                    cost,
                },
            )?)
        }
    };
    let spec = exec.spec();
    log::info(
        "loaded",
        serde_json::json!({
            "model": spec.name,
            "params_b": (spec.num_params() as f64 / 1e9 * 100.0).round() / 100.0,
            "layers": spec.layers.len(),
            "seconds": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
            "kernels": exec.kernels(),
            "kv_groups": format!("{:?}", exec.cache_spec().groups.iter().map(|g| (g.kind, g.num_blocks)).collect::<Vec<_>>()),
            "block_size": a.block_size,
        }),
    );
    // Unless set, the longest sequence is the model's limit or what the KV cache holds, if less.
    let cache = exec.cache_spec();
    let held = cache.groups.iter().filter(|g| g.kind == insystem_core::KvKind::Full).map(|g| g.num_blocks * cache.block_size).min().unwrap_or(usize::MAX);
    let max_model_len = match a.max_model_len {
        None if held < max_model_len => {
            log::info("max_model_len set to what the KV cache holds; raise --kv-cache-gb for more", serde_json::json!({"max_model_len": held, "model_allows": max_model_len}));
            held
        }
        _ => max_model_len,
    };
    let eos = exec.spec().eos_token_ids.clone();
    let step_log = a.step_log.as_ref().map(std::fs::File::create).transpose()?;
    let mut engine = Engine::new(
        EngineConfig {
            max_num_seqs: a.max_num_seqs,
            max_num_batched_tokens,
            max_model_len,
            enable_prefix_caching: !a.no_prefix_caching,
            eos_token_ids: eos,
            num_speculative_tokens: a.num_speculative_tokens,
            pipeline_depth: a.pipeline_depth.unwrap_or(if a.device == DeviceKind::Cpu { 1 } else { 2 }),
            publish_kv_events,
            decode_reserve_tokens: a.decode_reserve_tokens,
            save_finished: a.role == Role::Prefill,
        },
        exec,
    )?;
    if let Some(setup) = start {
        log::info("setup", serde_json::json!({"setup": setup}));
        engine.sched.set_policy(insystem_core::Policy::new(proved(setup).map_err(anyhow::Error::msg)?).map_err(anyhow::Error::msg)?);
    }
    engine.step_log = step_log.map(|f| Box::new(std::io::LineWriter::new(f)) as _);
    Ok(engine)
}

/// What an engine computes for the requests it is sent.
#[derive(Clone, Copy, Debug, PartialEq, clap::ValueEnum)]
pub enum Role {
    /// Prefill and decode.
    Both,
    /// Prefill for decode engines, which fetch the KV.
    Prefill,
}

fn main() -> anyhow::Result<()> {
    // A panic on any thread (the engine's included) ends the process, so a supervisor restarts it
    // rather than leaving a server without an engine.
    let report = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        report(info);
        std::process::exit(101);
    }));
    let cli = Cli::parse_from(config::expand(vllm::translate(std::env::args_os().collect())?)?);
    log::set_json(cli.log_json);
    match cli.cmd {
        Cmd::Serve { engine, serve } => http::serve(engine, serve),
        Cmd::ChatPrompt { model, request } => {
            let body = if request.as_os_str() == "-" { std::io::read_to_string(std::io::stdin())? } else { std::fs::read_to_string(&request)? };
            let text = http::render_chat(&text::TextCodec::load(&model)?, &serde_json::from_str(&body)?).map_err(anyhow::Error::msg)?;
            print!("{text}");
            Ok(())
        }
        Cmd::Generate { engine, prompt, max_tokens, temperature, chat } => {
            let tok = text::TextCodec::load(&engine.model)?;
            let mut eng = build_engine(&engine, false)?;
            let prompt_text = if chat { tok.chat_prompt(&[serde_json::json!({"role": "user", "content": prompt})], None, &Default::default())? } else { prompt };
            let ids = tok.encode(&prompt_text)?;
            let params = insystem_core::SamplingParams { temperature, max_tokens, ..Default::default() };
            eng.add_request(insystem_core::Request { id: 1, prompt: ids, params, cache_salt: None, constraint: None })?;
            let t0 = std::time::Instant::now();
            let mut out = Vec::new();
            while eng.has_work() {
                for o in eng.step()? {
                    out.extend(o.new_tokens);
                }
            }
            println!("{}", tok.decode(&out)?);
            eprintln!("{} tokens in {:.2}s", out.len(), t0.elapsed().as_secs_f64());
            Ok(())
        }
        Cmd::Bench(a) => bench::run(a),
        Cmd::Check(a) => check::run(a),
        Cmd::Replay(a) => replay::run(a),
        Cmd::Search(a) => search::run(a),
        Cmd::Prove { setup, cases } => {
            let setup = match setup {
                Some(f) => serde_json::from_str(&std::fs::read_to_string(f)?)?,
                None => insystem_core::Setup::default(),
            };
            let proved = insystem_core::proof::prove(&setup, 0..cases).map_err(anyhow::Error::msg)?;
            println!("{}", serde_json::to_string(&proved)?);
            Ok(())
        }
        Cmd::Score(a) => candidate::run_score(a),
        Cmd::Candidate(a) => candidate::run_candidate(a),
        Cmd::Router(a) => router::run(a),
        Cmd::Inspect { model } => {
            let spec = insystem_model::hf::load_spec(&model)?;
            println!("{}", serde_json::to_string_pretty(&spec)?);
            println!("params: {}", spec.num_params());
            let mut g = insystem_model::graph::build(&spec);
            println!("graph:\n{g}");
            insystem_model::graph::optimize(&mut g);
            println!("after passes:\n{g}");
            print!("program:\n{}", insystem_model::graph::lower(&g)?);
            Ok(())
        }
        Cmd::Peaks => {
            let bw = insystem_kernels::peaks::read_bandwidth(2 << 30, 5);
            let amx = insystem_kernels::peaks::amx_tflops(2_000_000);
            let amx_l1 = insystem_kernels::peaks::amx_l1_tflops(1_000_000);
            println!("{}", serde_json::json!({"threads": rayon::current_num_threads(), "read_gb_s": bw, "amx_bf16_tflops": amx, "amx_bf16_l1_loads_tflops": amx_l1}));
            Ok(())
        }
        Cmd::Kernels => {
            for k in insystem_kernels::registry::MATMUL_KERNELS {
                println!("matmul    {:<14} {}", k.name, k.about);
            }
            for k in insystem_kernels::registry::ATTENTION_KERNELS {
                println!("attention {:<14} {}", k.name, k.about);
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_line_flags_override_the_config_file() {
        let f = std::env::temp_dir().join(format!("insystem-cli-{}.toml", std::process::id()));
        std::fs::write(&f, "model = \"/m\"\nmax-model-len = 256\nmax-num-seqs = 8\n").unwrap();
        let args = config::expand(["insystem", "serve", "--config", f.to_str().unwrap(), "--max-model-len", "128"].map(Into::into).to_vec()).unwrap();
        let Cmd::Serve { engine, .. } = Cli::try_parse_from(args).unwrap().cmd else { panic!("not serve") };
        assert_eq!((engine.max_model_len, engine.max_num_seqs, engine.model.to_str()), (Some(128), 8, Some("/m")));
    }
}
