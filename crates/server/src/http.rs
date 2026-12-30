//! OpenAI-compatible HTTP API: `/v1/completions`, `/v1/chat/completions` (streaming and not),
//! `/v1/models`, `/health` (alive), `/ready` (taking requests), `/metrics` (Prometheus), `/stats` (JSON), `/admin/kernels` to
//! switch kernels on the live engine, and `/kv/events` and `/kv/info` for cache-aware routers.
//!
//! On SIGTERM or Ctrl-C the server drains: it saves its cached KV to the block store, `/ready`
//! and new generation requests answer 503 (a router sends them elsewhere, naming this engine in
//! `x-kv-source`), requests in flight finish, the KV routes keep answering for
//! `--drain-grace-s`, then it exits.

use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use insystem_core::{Constraint, Request, RequestOutput, SamplingParams, Setup};
use insystem_model::startup;
use serde_json::{json, Value};
use tokio::sync::mpsc as amp;
use tokio_stream::wrappers::UnboundedReceiverStream;
use tokio_stream::StreamExt;

use crate::engine_thread::{self, EngineHandle, Stopped};
use crate::transfer::Transfer;
use crate::answer::{self, Choice, Piece};
use crate::grammar::{self, Grammars};
use crate::reply::{Delta, Format, Parser};
use crate::log;
use crate::metrics::{Metrics, Tracker};
use crate::text::TextCodec;
use crate::EngineArgs;

pub(crate) struct App {
    pub(crate) engine: EngineHandle,
    pub(crate) codec: Option<TextCodec>,
    pub(crate) grammars: Option<Grammars>,
    pub(crate) metrics: Arc<Metrics>,
    /// Longest sequence, prompt and output, the engine runs.
    pub(crate) max_model_len: usize,
    vocab_size: usize,
    /// Requests held at once before new ones are answered 429.
    pub(crate) max_in_flight: usize,
    pub(crate) timeout: Option<std::time::Duration>,
    pub(crate) next_id: AtomicU64,
    pub(crate) model: String,
    /// Every name the model is listed under; `model` is the first.
    pub(crate) names: Vec<String>,
    pub(crate) api_key: Option<String>,
    pub(crate) vllm_metrics: bool,
    pub(crate) draining: AtomicBool,
    pub(crate) transfer: Transfer,
    pub(crate) target: crate::target::Target,
    /// What the adapt loop last saw and did; none when it does not run.
    pub(crate) adapt: Option<crate::adapt::Status>,
    pub(crate) library: Option<crate::library::Library>,
}

pub(crate) type Shared = Arc<App>;

pub(crate) fn err(code: StatusCode, msg: impl ToString) -> Response {
    (code, Json(json!({"error": {"message": msg.to_string()}}))).into_response()
}

/// What `serve` takes beside the engine's settings.
#[derive(clap::Args)]
pub struct ServeArgs {
    #[arg(long, default_value = "127.0.0.1:8000")]
    addr: String,
    /// Name the model is listed and answered under (repeat for more); defaults to the model's
    /// Hugging Face id or directory name.
    #[arg(long)]
    served_model_name: Vec<String>,
    /// Require `Authorization: Bearer KEY` on every route but `/health`, `/ready` and
    /// `/metrics`; peer engines are sent the same key.
    #[arg(long, env = "INSYSTEM_API_KEY", hide_env_values = true)]
    api_key: Option<String>,
    /// Also report metrics under vLLM's names (`vllm:...`), for dashboards built on them.
    #[arg(long)]
    vllm_metrics: bool,
    /// Where a Hugging Face model is cached; defaults to the Hugging Face hub cache.
    #[arg(long)]
    download_dir: Option<std::path::PathBuf>,
    /// Revision of a Hugging Face model.
    #[arg(long, default_value = "main")]
    revision: String,
    /// Chat template to use instead of the model's: a Jinja file, or the template itself.
    #[arg(long)]
    chat_template: Option<String>,
    /// Directory or Hugging Face id of the tokenizer and chat template, when not the model's.
    #[arg(long)]
    tokenizer: Option<std::path::PathBuf>,
    /// Serve HTTPS with this PEM private key and `--ssl-certfile`.
    #[arg(long, requires = "ssl_certfile")]
    ssl_keyfile: Option<std::path::PathBuf>,
    #[arg(long, requires = "ssl_keyfile")]
    ssl_certfile: Option<std::path::PathBuf>,
    /// What the deployment is for (TOML: `maximize`, `price_per_gpu_hour`, `[limits]`).
    #[arg(long)]
    target: Option<std::path::PathBuf>,
    /// Directory of saved setups. With it the engine scores each window of serving against the
    /// target, switches among the saved setups, and asks for a search when the score stays low.
    #[arg(long)]
    library: Option<std::path::PathBuf>,
    /// Keep served requests for `/admin/window` (`--library` keeps them itself).
    #[arg(long)]
    record: bool,
    /// Seconds in a window of the adapt loop.
    #[arg(long, default_value_t = 60)]
    adapt_every_s: u64,
    /// Share by which a saved setup must beat the current one in replay to be switched to.
    #[arg(long, default_value_t = 0.05)]
    switch_margin: f64,
    /// Share the score falls below its reference for a window to count as low.
    #[arg(long, default_value_t = 0.2)]
    search_drop: f64,
    /// Low windows in a row that ask for a search.
    #[arg(long, default_value_t = 5)]
    search_after: u32,
    /// Least seconds between two searches asked for.
    #[arg(long, default_value_t = 3600)]
    search_min_gap_s: u64,
    /// Shell command run when a search is asked for; `INSYSTEM_RECORDING` and
    /// `INSYSTEM_LIBRARY` name the recording and the library.
    #[arg(long)]
    search_command: Option<String>,
    /// Shell command run when a saved setup with another layout would serve the traffic better:
    /// `INSYSTEM_SETUP` names its file, for an engine started in this one's place to take.
    #[arg(long)]
    swap_command: Option<String>,
    /// Seconds a draining engine keeps serving its KV to peers after its last request, so moved
    /// sessions resume from it; keep below the pod's termination grace period.
    #[arg(long, default_value_t = 0)]
    drain_grace_s: u64,
}

pub fn serve(mut args: EngineArgs, opts: ServeArgs) -> anyhow::Result<()> {
    let started = std::time::Instant::now();
    let addr = opts.addr;
    let grace = opts.drain_grace_s;
    let dir = startup::time("resolve", || crate::hub::resolve(&args.model, opts.download_dir.clone(), &opts.revision, true))?;
    // A Hugging Face id is the model's name; a directory is named by its last part.
    let name = if dir == args.model { dir.file_name().map_or("model".into(), |s| s.to_string_lossy().to_string()) } else { args.model.to_string_lossy().to_string() };
    args.model = dir;
    if let Some(l) = &args.lora {
        args.lora = Some(startup::time("resolve", || crate::hub::resolve(l, opts.download_dir.clone(), "main", true))?);
    }
    let names = if opts.served_model_name.is_empty() { vec![name] } else { opts.served_model_name };
    let chat_template = match opts.chat_template {
        Some(t) if std::path::Path::new(&t).is_file() => Some(std::fs::read_to_string(&t)?),
        Some(t) => {
            anyhow::ensure!(t.contains('{'), "--chat-template {t}: no such file");
            Some(t)
        }
        None => None,
    };
    let text_dir = match &opts.tokenizer {
        Some(t) => startup::time("resolve", || crate::hub::resolve(t, opts.download_dir.clone(), "main", false))?,
        None => args.model.clone(),
    };
    let codec = match startup::time("tokenizer", || TextCodec::load(&text_dir)) {
        Ok(c) => Some(c.with_chat_template(chat_template)),
        Err(e) => {
            log::warn("no tokenizer; prompts must be token id arrays", json!({"error": e.to_string()}));
            None
        }
    };
    let library = opts.library.as_deref().map(crate::library::Library::open).transpose()?;
    // Without `--setup`, the library's current setup.
    if args.setup.is_none() {
        args.start = library.as_ref().and_then(|lib| lib.current().and_then(|name| lib.entries().ok()?.into_iter().find(|e| e.setup.name == name)).map(|e| e.setup));
    }
    let asked = crate::start_setup(&args)?.map(|s| s.layout).unwrap_or_default();
    // The server publishes prefix changes at /kv/events.
    let engine = crate::build_engine(&args, true)?;
    let max_model_len = engine.sched.cfg.max_model_len;
    let vocab_size = engine.exec.spec().vocab_size;
    let spec = engine.exec.spec();
    let grammars = match startup::time("grammars", || codec.as_ref().map(|_| Grammars::new(&text_dir.join("tokenizer.json"), spec.vocab_size, &spec.eos_token_ids))) {
        Some(Ok(g)) => Some(g),
        Some(Err(e)) => {
            log::warn("no structured output", json!({"error": e.to_string()}));
            None
        }
        None => None,
    };
    let target = opts.target.as_deref().map(crate::target::Target::load).transpose()?.unwrap_or_default();
    let adapt = library.as_ref().filter(|_| opts.adapt_every_s > 0).map(|library| crate::adapt::AdaptConfig {
        every: std::time::Duration::from_secs(opts.adapt_every_s),
        target,
        library: library.clone(),
        switch_margin: opts.switch_margin,
        search_drop: opts.search_drop,
        search_after: opts.search_after,
        search_min_gap: std::time::Duration::from_secs(opts.search_min_gap_s),
        search_command: opts.search_command.clone(),
        swap_command: opts.swap_command.clone(),
        keep: std::time::Duration::from_secs(opts.adapt_every_s * 10),
    });
    let status = adapt.as_ref().map(|_| crate::adapt::Status::default());
    let stall = (args.stall_timeout_s > 0).then(|| std::time::Duration::from_secs(args.stall_timeout_s));
    let max_num_seqs = engine.sched.cfg.max_num_seqs;
    let engine = engine_thread::spawn(engine, opts.record || adapt.is_some(), stall, asked);
    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build()?;
    let api_key = opts.api_key.filter(|k| !k.is_empty());
    let info = rt.block_on(engine.kv_info())?;
    // Without a store there is no KV to serve peers.
    let grace = if info.store_blocks > 0 { grace } else { 0 };
    let transfer = Transfer::new(&args.kv_peers, &args.kv_peer_dns, &info, api_key.as_deref(), args.kv_fetch_bytes)?;
    let app = Arc::new(App { engine, codec, grammars, metrics: Arc::new(Metrics::default()), max_model_len, vocab_size, max_in_flight: max_num_seqs + args.max_queued_requests, timeout: (args.request_timeout_s > 0).then(|| std::time::Duration::from_secs(args.request_timeout_s)), next_id: AtomicU64::new(1), model: names[0].clone(), names, api_key, vllm_metrics: opts.vllm_metrics, draining: AtomicBool::new(false), transfer, target, adapt: status.clone(), library });
    rt.block_on(async move {
        if let Some((cfg, status)) = adapt.zip(status) {
            tokio::spawn(crate::adapt::run(app.engine.clone(), cfg, status));
        }
        let keyed = Router::new()
            .route("/v1/models", get(models))
            .route("/v1/completions", post(completions))
            .route("/v1/chat/completions", post(chat))
            .route("/v1/responses", post(crate::responses::responses))
            .route("/admin/kernels", post(swap_kernels))
            .route("/admin/setup", get(get_setup).post(set_setup))
            .route("/admin/window", post(take_window))
            .route("/admin/adapt", get(adapt_status))
            .route("/stats", get(stats))
            .route("/kv/events", get(kv_events))
            .route("/kv/info", get(kv_info))
            .route("/kv/blocks", post(crate::transfer::kv_blocks))
            .route("/kv/locate", post(crate::transfer::kv_locate))
            .route_layer(axum::middleware::from_fn_with_state(app.clone(), check_key));
        let router = Router::new()
            .route("/health", get(|| async { "ok" }))
            .route("/ready", get(ready))
            .route("/metrics", get(metrics))
            .merge(keyed)
            .layer(axum::middleware::from_fn_with_state(app.clone(), count_responses))
            .layer(axum::middleware::from_fn(crate::trace::layer))
            .with_state(app.clone());
        let listener = tokio::net::TcpListener::bind(&addr).await?;
        log::info("serving", json!({"addr": addr}));
        // From here /ready answers: each stage's seconds (weights and kv_cache overlap), then the total since serve began.
        let mut stages: serde_json::Map<String, Value> = startup::take().into_iter().map(|(n, s)| (format!("{n}_s"), json!((s * 1000.0).round() / 1000.0))).collect();
        stages.insert("ready_s".into(), json!((started.elapsed().as_secs_f64() * 1000.0).round() / 1000.0));
        log::info("startup", Value::Object(stages));
        let drained = async move {
                shutdown_signal().await;
                log::info("draining", Value::Null);
                // Saved before the first 503, so a peer that request moves to finds the KV.
                if let Ok(Err(e)) = app.engine.save_cached().await {
                    log::warn("could not save the cache for peers", json!({"error": format!("{e:#}")}));
                }
                app.draining.store(true, Ordering::Relaxed);
                // Keep answering (503 to new work) until the engine has finished what it holds;
                // then the server stops accepting and waits for responses still being written.
                loop {
                    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
                    let idle = app.engine.stats().await.map_or(true, |s| s["running"] == 0 && s["waiting"] == 0);
                    if idle {
                        break;
                    }
                }
                if grace > 0 {
                    log::info("serving kv to peers before exiting", json!({"seconds": grace}));
                    // A second signal ends it early.
                    tokio::select! {
                        _ = tokio::time::sleep(std::time::Duration::from_secs(grace)) => {}
                        _ = shutdown_signal() => {}
                    }
                }
            };
        match opts.ssl_keyfile.zip(opts.ssl_certfile) {
            None => axum::serve(listener, router).with_graceful_shutdown(drained).await?,
            Some((key, cert)) => {
                #[allow(deprecated)] // ring: no post-quantum key exchange, no C build
                let _ = rustls::crypto::ring::default_provider().install_default();
                let tls = axum_server::tls_rustls::RustlsConfig::from_pem_file(cert, key).await?;
                let handle = axum_server::Handle::new();
                let stop = handle.clone();
                tokio::spawn(async move {
                    drained.await;
                    stop.graceful_shutdown(None);
                });
                axum_server::from_tcp_rustls(listener.into_std()?, tls)?.handle(handle).serve(router.into_make_service()).await?
            }
        }
        Ok(())
    })
}

/// Resolves on SIGTERM or Ctrl-C.
pub async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let term = async {
        if let Ok(mut s) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            s.recv().await;
        }
    };
    #[cfg(not(unix))]
    let term = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {}
        _ = term => {}
    }
}

fn draining(app: &App) -> Option<Response> {
    app.draining.load(Ordering::Relaxed).then(|| err(StatusCode::SERVICE_UNAVAILABLE, "draining"))
}

/// The answer to a new generation request this server will not take: 503 while draining, 429
/// with `Retry-After` when it already holds as many requests as it may.
pub(crate) fn refuse(app: &App) -> Option<Response> {
    draining(app).or_else(|| {
        (app.metrics.in_flight() >= app.max_in_flight)
            .then(|| (StatusCode::TOO_MANY_REQUESTS, [(axum::http::header::RETRY_AFTER, "1")], Json(json!({"error": {"message": "overloaded"}}))).into_response())
    })
}

async fn ready(State(app): State<Shared>) -> Response {
    draining(&app).unwrap_or_else(|| "ready".into_response())
}

async fn models(State(app): State<Shared>) -> Json<Value> {
    Json(json!({"object": "list", "data": app.names.iter().map(|id| json!({"id": id, "object": "model", "owned_by": "insystem"})).collect::<Vec<_>>()}))
}

/// The engine's counters and gauges as JSON.
async fn stats(State(app): State<Shared>) -> Response {
    reply(app.engine.stats().await)
}

/// Request and engine metrics in the Prometheus text format.
async fn metrics(State(app): State<Shared>) -> Response {
    let stats = app.engine.stats().await.unwrap_or(Value::Null);
    ([(axum::http::header::CONTENT_TYPE, "text/plain; version=0.0.4")], app.metrics.render(&stats, app.vllm_metrics.then_some(app.model.as_str()))).into_response()
}

/// Answers 401 unless the request carries the server's API key, when it has one.
async fn check_key(State(app): State<Shared>, req: axum::extract::Request, next: axum::middleware::Next) -> Response {
    if let Some(key) = &app.api_key {
        let given = req.headers().get(axum::http::header::AUTHORIZATION).and_then(|v| v.as_bytes().strip_prefix(b"Bearer ")).unwrap_or_default();
        // Compared without stopping at the first difference.
        let same = given.len() == key.len() && given.iter().zip(key.as_bytes()).fold(0, |d, (a, b)| d | (a ^ b)) == 0;
        if !same {
            return err(StatusCode::UNAUTHORIZED, "invalid or missing API key");
        }
    }
    next.run(req).await
}

/// Counts every response by its route and status.
async fn count_responses(State(app): State<Shared>, req: axum::extract::Request, next: axum::middleware::Next) -> Response {
    let path = req.extensions().get::<axum::extract::MatchedPath>().map_or("unmatched", |p| p.as_str()).to_string();
    let r = next.run(req).await;
    app.metrics.http(&path, r.status().as_u16());
    r
}

/// `GET /kv/events?after=N`: prefix changes numbered above N (vLLM's event shapes), for routers.
async fn kv_events(State(app): State<Shared>, axum::extract::Query(q): axum::extract::Query<HashMap<String, u64>>) -> Response {
    let after = q.get("after").copied().unwrap_or(0);
    reply(app.engine.kv_events(after).await)
}

/// `GET /kv/info`: what a router needs to compute this engine's block hashes.
async fn kv_info(State(app): State<Shared>) -> Response {
    reply(app.engine.kv_info().await)
}

/// An engine call's answer as JSON.
fn reply<T: serde::Serialize>(r: Result<T, Stopped>) -> Response {
    match r {
        Ok(v) => Json(v).into_response(),
        Err(stopped) => stopped.into_response(),
    }
}

async fn swap_kernels(State(app): State<Shared>, Json(body): Json<Value>) -> Response {
    let get = |k: &str| body.get(k).and_then(Value::as_str).map(String::from);
    let (Some(matmul), Some(attention)) = (get("matmul"), get("attention")) else {
        return err(StatusCode::BAD_REQUEST, "need `matmul` and `attention`");
    };
    let tol = body.get("tolerance").and_then(Value::as_f64).unwrap_or(1e-2) as f32;
    match app.engine.swap_kernels(matmul, attention, tol).await {
        Ok(Ok(e)) => Json(json!({"ok": true, "probe_rel_error": e})).into_response(),
        Ok(Err(e)) => err(StatusCode::UNPROCESSABLE_ENTITY, e),
        Err(stopped) => stopped.into_response(),
    }
}

/// The setup the engine runs, its sizes and the workload profile of the window so far.
async fn get_setup(State(app): State<Shared>) -> Response {
    reply(app.engine.setup().await)
}

/// Puts a setup into effect; a script that does not compile or fails on an idle engine's facts
/// is refused and nothing changes.
async fn set_setup(State(app): State<Shared>, Json(body): Json<Value>) -> Response {
    let setup: Setup = match serde_json::from_value(body) {
        Ok(s) => s,
        Err(e) => return err(StatusCode::BAD_REQUEST, e),
    };
    let setup = match tokio::task::spawn_blocking(|| crate::proved(setup)).await {
        Ok(Ok(s)) => s,
        Ok(Err(e)) => return err(StatusCode::UNPROCESSABLE_ENTITY, e),
        Err(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, e),
    };
    match app.engine.set_setup(setup).await {
        Ok(Ok(version)) => Json(json!({"version": version})).into_response(),
        Ok(Err(e)) => err(StatusCode::UNPROCESSABLE_ENTITY, e),
        Err(stopped) => stopped.into_response(),
    }
}

/// Ends the window of serving being measured and starts the next: its score against the
/// target (the body's `target`, or the server's), its step times, and with `"requests": true` the requests it served as trace lines.
/// Needs `--record`; the adapt loop, when it runs, takes the windows itself.
async fn take_window(State(app): State<Shared>, Json(body): Json<Value>) -> Response {
    if app.adapt.is_some() {
        return err(StatusCode::CONFLICT, "the adapt loop takes the windows; see /admin/adapt");
    }
    let w = match app.engine.window().await {
        Ok(w) => w,
        Err(stopped) => return stopped.into_response(),
    };
    let target = match body.get("target").map(|t| serde_json::from_value::<crate::target::Target>(t.clone())) {
        Some(Ok(t)) => t,
        Some(Err(e)) => return err(StatusCode::BAD_REQUEST, e),
        None => app.target,
    };
    let score = (w.measured.requests > 0).then(|| target.score(&w.measured));
    let cost = crate::library::Cost::learned(&w.profile, &w.profile);
    let mut out = json!({"seconds": w.measured.seconds, "busy_seconds": w.measured.busy_seconds, "output_tokens": w.measured.output_tokens, "requests": w.measured.requests, "score": score, "target": target, "setup": w.setup, "version": w.version, "facts": w.facts, "cost": cost});
    if body.get("requests").and_then(Value::as_bool).unwrap_or(false) {
        let t0 = w.requests.iter().map(|r| r.t).fold(f64::INFINITY, f64::min);
        out["recording"] = w.requests.iter().map(|r| json!({"block_size": w.facts.block_size, "start": r.t - t0, "requests": [{"t": 0.0, "out": r.out, "hash_ids": r.hash_ids, "tail": r.tail, "greedy": r.greedy}]})).collect();
    }
    Json(out).into_response()
}

/// What the adapt loop last saw and did, the target, and the saved setups.
async fn adapt_status(State(app): State<Shared>) -> Response {
    let last = app.adapt.as_ref().map(|s| s.lock().expect("status lock").clone());
    let saved = app.library.as_ref().and_then(|l| l.entries().ok()).map(|es| es.into_iter().map(|e| json!({"name": e.setup.name, "score": e.score})).collect::<Vec<_>>());
    Json(json!({"running": app.adapt.is_some(), "target": app.target, "last": last, "saved": saved, "current": app.library.as_ref().and_then(|l| l.current())})).into_response()
}

/// The sampling settings of a request. Chat asks for alternatives with `logprobs: true` and
/// `top_logprobs: N`; a completion with `logprobs: N`.
/// Chat output, unless limited, runs to the end of the context; a completion's to 16 tokens,
/// as OpenAI's do.
pub(crate) fn sampling_params(b: &Value, chat: bool, max_model_len: usize) -> Result<SamplingParams, String> {
    let f = |k: &str, d: f64| b.get(k).and_then(Value::as_f64).unwrap_or(d) as f32;
    let top_logprobs = if chat {
        let on = b.get("logprobs").and_then(Value::as_bool).unwrap_or(false);
        let k = b.get("top_logprobs").and_then(Value::as_u64).unwrap_or(0);
        if k > 0 && !on {
            return Err("top_logprobs needs logprobs: true".into());
        }
        k
    } else {
        b.get("logprobs").and_then(Value::as_u64).unwrap_or(0)
    };
    if top_logprobs > MAX_TOP_LOGPROBS {
        return Err(format!("at most {MAX_TOP_LOGPROBS} top logprobs"));
    }
    Ok(SamplingParams {
        temperature: f("temperature", 1.0),
        top_p: f("top_p", 1.0),
        top_k: b.get("top_k").and_then(Value::as_i64).filter(|&k| k > 0).unwrap_or(0) as u32,
        seed: b.get("seed").and_then(Value::as_u64),
        max_tokens: b.get("max_tokens").or_else(|| b.get("max_completion_tokens")).and_then(Value::as_u64).unwrap_or(if chat { max_model_len as u64 } else { 16 }).min(u32::MAX as u64) as u32,
        stop_token_ids: b.get("stop_token_ids").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_u64).map(|x| x as u32).collect()).unwrap_or_default(),
        ignore_eos: b.get("ignore_eos").and_then(Value::as_bool).unwrap_or(false),
        top_logprobs: top_logprobs as u32,
    })
}

const MAX_TOP_LOGPROBS: u64 = 20;

/// The request's `stop`: one string or a list of up to four.
fn stop_strings(b: &Value) -> Result<Vec<String>, String> {
    match b.get("stop") {
        None | Some(Value::Null) => Ok(vec![]),
        Some(Value::String(s)) => Ok(vec![s.clone()]),
        Some(Value::Array(a)) if a.len() <= 4 => a.iter().map(|v| v.as_str().map(String::from).ok_or_else(|| "stop must hold strings".to_string())).collect(),
        Some(_) => Err("stop must be a string or a list of up to 4 strings".into()),
    }
}

/// Turns streamed token ids into text deltas, holding back incomplete UTF-8.
async fn completions(State(app): State<Shared>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if let Some(r) = refuse(&app) {
        return r;
    }
    let prompt = match body.get("prompt") {
        Some(Value::String(s)) => match &app.codec {
            Some(c) => match c.encode(s) {
                Ok(ids) => ids,
                Err(e) => return err(StatusCode::BAD_REQUEST, e),
            },
            None => return err(StatusCode::BAD_REQUEST, "no tokenizer loaded; send token ids"),
        },
        Some(Value::Array(a)) if a.iter().all(Value::is_u64) => a.iter().map(|x| x.as_u64().unwrap() as u32).collect(),
        Some(Value::Array(a)) if a.len() == 1 => match (&a[0], &app.codec) {
            (Value::String(s), Some(c)) => c.encode(s).unwrap_or_default(),
            (Value::Array(ids), _) => ids.iter().filter_map(Value::as_u64).map(|x| x as u32).collect(),
            _ => return err(StatusCode::BAD_REQUEST, "unsupported prompt"),
        },
        _ => return err(StatusCode::BAD_REQUEST, "missing prompt"),
    };
    let setups = match num_choices(&body).and_then(|n| (0..n).map(|_| Ok(ChoiceSetup { parser: None, constraint: constraint(&app, &body, Format::Plain, grammar::Think::Allowed)? })).collect()) {
        Ok(s) => s,
        Err(e) => return err(StatusCode::BAD_REQUEST, e),
    };
    run(app, body, prompt, setups, headers).await
}

/// A message's text: a string, or the concatenation of a list of `{"type": "text"}` parts.
fn message_text(content: Option<&Value>) -> Result<String, String> {
    match content {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(parts)) => parts
            .iter()
            .map(|p| match (p.get("type").and_then(Value::as_str), p.get("text").and_then(Value::as_str)) {
                (Some("text"), Some(t)) => Ok(t),
                (kind, _) => Err(format!("unsupported content part {kind:?}; only text is accepted")),
            })
            .collect::<Result<Vec<_>, _>>()
            .map(|t| t.concat()),
        Some(other) => Err(format!("unsupported message content {other}")),
    }
}

/// A request message as the chat template takes it: content as text, tool-call arguments as
/// objects, and reasoning under both names templates use (`reasoning_content`, `thinking`).
fn template_message(m: &Value) -> Result<Value, String> {
    let mut out = m.as_object().cloned().ok_or("a message must be an object")?;
    out.insert("content".into(), message_text(m.get("content"))?.into());
    if let Some(r) = m.get("reasoning_content").or_else(|| m.get("reasoning")).and_then(Value::as_str) {
        out.insert("reasoning_content".into(), r.into());
        out.insert("thinking".into(), r.into());
    }
    if let Some(Value::Array(calls)) = out.get_mut("tool_calls") {
        for c in calls {
            if let Some(args) = c.pointer_mut("/function/arguments") {
                if let Some(parsed) = args.as_str().and_then(|a| serde_json::from_str::<Value>(a).ok()) {
                    *args = parsed;
                }
            }
        }
    }
    Ok(Value::Object(out))
}

/// The prompt text for a chat completion request: its messages, its tools unless `tool_choice`
/// is `none`, and `reasoning_effort` and `chat_template_kwargs` as template variables.
pub fn render_chat(codec: &TextCodec, body: &Value) -> Result<String, String> {
    let msgs = body.get("messages").and_then(Value::as_array).ok_or("missing messages")?;
    let msgs: Vec<Value> = msgs.iter().map(template_message).collect::<Result<_, String>>()?;
    let tools = match body.get("tool_choice") {
        Some(Value::String(c)) if c == "none" => None,
        _ => body.get("tools"),
    };
    let mut kwargs = body.get("chat_template_kwargs").and_then(Value::as_object).cloned().unwrap_or_default();
    if let Some(e) = body.get("reasoning_effort") {
        kwargs.insert("reasoning_effort".into(), e.clone());
    }
    codec.chat_prompt(&msgs, tools, &kwargs).map_err(|e| e.to_string())
}

async fn chat(State(app): State<Shared>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if let Some(r) = refuse(&app) {
        return r;
    }
    let Some(codec) = &app.codec else { return err(StatusCode::BAD_REQUEST, "no tokenizer loaded") };
    let text = match render_chat(codec, &body) {
        Ok(t) => t,
        Err(e) => return err(StatusCode::BAD_REQUEST, e),
    };
    let prompt = match codec.encode(&text) {
        Ok(p) => p,
        Err(e) => return err(StatusCode::BAD_REQUEST, e),
    };
    let format = codec.reply_format();
    let think = grammar::Think::of_prompt(&text);
    let setups = match num_choices(&body).and_then(|n| {
        (0..n).map(|_| Ok(ChoiceSetup { parser: Some(Parser::new(format, &text, codec.harmony_tokens())), constraint: constraint(&app, &body, format, think)? })).collect()
    }) {
        Ok(s) => s,
        Err(e) => return err(StatusCode::BAD_REQUEST, e),
    };
    run(app, body, prompt, setups, headers).await
}

/// The grammar a request's `response_format` or `tool_choice` holds its reply to, for a reply
/// in `format`.
pub(crate) fn constraint(app: &App, body: &Value, format: Format, think: grammar::Think) -> Result<Option<Constraint>, String> {
    let Some(t) = grammar::target(body)? else { return Ok(None) };
    let g = app.grammars.as_ref().ok_or("structured output needs the model's tokenizer")?;
    let lark = grammar::lark(format, think, &t)?;
    g.constraint(&lark).map(Some).map_err(|e| format!("grammar: {e}"))
}

/// The next output of a request, or `Err` once `deadline` has passed.
pub(crate) async fn recv_until(rx: &mut amp::UnboundedReceiver<RequestOutput>, deadline: Option<tokio::time::Instant>) -> Result<Option<RequestOutput>, ()> {
    match deadline {
        Some(d) => tokio::time::timeout_at(d, rx.recv()).await.map_err(|_| ()),
        None => Ok(rx.recv().await),
    }
}

/// `recv_until` for a stream: also ends, with `Ok(None)`, when the client has gone.
pub(crate) async fn recv_or_gone(rx: &mut amp::UnboundedReceiver<RequestOutput>, deadline: Option<tokio::time::Instant>, client: &amp::UnboundedSender<Event>) -> Result<Option<RequestOutput>, ()> {
    tokio::select! {
        next = recv_until(rx, deadline) => next,
        _ = client.closed() => Ok(None),
    }
}

/// Aborts its requests when dropped: a handler or stream task ending early means the client left.
pub(crate) struct AbortOnDrop(pub EngineHandle, pub std::ops::Range<u64>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        for id in self.1.clone() {
            self.0.abort(id);
        }
    }
}

/// A chat message (`message` or a stream's `delta`) for some of a reply.
fn chat_delta(deltas: &[Delta], calls: &mut usize, rid: &str) -> Value {
    let (mut reasoning, mut content, mut tool_calls) = (String::new(), String::new(), Vec::new());
    for d in deltas {
        match d {
            Delta::Reasoning(t) => reasoning += t,
            Delta::Content(t) => content += t,
            Delta::ToolCall { name, arguments } => {
                tool_calls.push(json!({"index": *calls, "id": format!("call_{rid}_{calls}"), "type": "function", "function": {"name": name, "arguments": arguments}}));
                *calls += 1;
            }
        }
    }
    let mut m = serde_json::Map::new();
    if !reasoning.is_empty() {
        m.insert("reasoning_content".into(), reasoning.into());
    }
    if !content.is_empty() {
        m.insert("content".into(), content.into());
    }
    if !tool_calls.is_empty() {
        m.insert("tool_calls".into(), tool_calls.into());
    }
    Value::Object(m)
}

/// The choices a request asks for (`n`).
fn num_choices(body: &Value) -> Result<usize, String> {
    match body.get("n").and_then(Value::as_u64).unwrap_or(1) {
        n @ 1..=MAX_CHOICES => Ok(n as usize),
        n => Err(format!("n must be between 1 and {MAX_CHOICES}, not {n}")),
    }
}

const MAX_CHOICES: u64 = 16;

/// What one choice of a request is answered with: a reply parser (chat) and a grammar.
pub struct ChoiceSetup {
    parser: Option<Parser>,
    constraint: Option<Constraint>,
}

/// Runs a request's choices and answers them: as a completion, or as a chat completion when
/// they have parsers.
async fn run(app: Shared, body: Value, prompt: Vec<u32>, setups: Vec<ChoiceSetup>, headers: HeaderMap) -> Response {
    let session = crate::router::session_of(&headers);
    let is_chat = setups[0].parser.is_some();
    let n = setups.len();
    let id0 = app.next_id.fetch_add(n as u64, Ordering::Relaxed);
    if prompt.len() >= app.max_model_len {
        return err(StatusCode::BAD_REQUEST, format!("the prompt has {} tokens; this server's context is {}", prompt.len(), app.max_model_len));
    }
    if let Some(t) = prompt.iter().find(|&&t| t as usize >= app.vocab_size) {
        return err(StatusCode::BAD_REQUEST, format!("token {t} is not in this model's vocabulary of {}", app.vocab_size));
    }
    let params = match sampling_params(&body, is_chat, app.max_model_len) {
        Ok(p) => p,
        Err(e) => return err(StatusCode::BAD_REQUEST, e),
    };
    let stops = match stop_strings(&body) {
        Ok(s) => s,
        Err(e) => return err(StatusCode::BAD_REQUEST, e),
    };
    let want_logprobs = params.top_logprobs > 0 || body.get("logprobs").is_some_and(|v| v.as_bool() == Some(true) || v.as_u64().is_some());
    let n_prompt = prompt.len();
    let cache_salt = body.get("cache_salt").and_then(Value::as_str).map(String::from);
    app.transfer.fetch_prefix(&app.engine, &headers, &prompt, cache_salt.as_deref()).await;
    let (tx, mut rx) = amp::unbounded_channel::<RequestOutput>();
    let mut choices = Vec::with_capacity(n);
    let gone = AbortOnDrop(app.engine.clone(), id0..id0 + n as u64);
    for (i, setup) in setups.into_iter().enumerate() {
        let id = id0 + i as u64;
        let mut params = params.clone();
        // Each choice draws its own tokens; with a seed, choice i uses seed + i.
        params.seed = params.seed.map(|s| s.wrapping_add(i as u64));
        let req = Request { id, prompt: prompt.clone(), params, cache_salt: cache_salt.clone(), constraint: setup.constraint };
        if app.engine.add(req, tx.clone()).is_err() {
            return err(StatusCode::SERVICE_UNAVAILABLE, "engine stopped");
        }
        choices.push(Choice::new(i, id, setup.parser, stops.clone(), want_logprobs));
    }
    drop(tx);
    let abort_all = |app: &App, choices: &[Choice]| {
        for c in choices.iter().filter(|c| c.finish.is_none()) {
            app.engine.abort(c.id);
        }
    };
    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let rid = format!("{}-{id0}", if is_chat { "chatcmpl" } else { "cmpl" });
    let call_ids: Vec<String> = (0..n).map(|i| if i == 0 { rid.clone() } else { format!("{rid}-{i}") }).collect();
    let model = app.model.clone();
    let mut track = Tracker::new(app.metrics.clone(), rid.clone(), crate::trace::id(&headers), session, &prompt);
    let deadline = app.timeout.map(|t| tokio::time::Instant::now() + t);
    let timeout_msg = format!("request timed out after {}s", app.timeout.map_or(0, |t| t.as_secs()));
    let usage = move |choices: &[Choice]| {
        let n_out: usize = choices.iter().map(|c| c.n_out).sum();
        let cached = choices.iter().map(|c| c.cached).max().unwrap_or(0);
        json!({"prompt_tokens": n_prompt, "completion_tokens": n_out, "total_tokens": n_prompt + n_out, "prompt_tokens_details": {"cached_tokens": cached}})
    };
    if !stream {
        let decode = |ids: &[u32], keep: bool| app.codec.as_ref().map(|c| c.decode_with(ids, keep)).unwrap_or_default();
        let mut pieces: Vec<Vec<Piece>> = (0..n).map(|_| Vec::new()).collect();
        while choices.iter().any(|c| c.finish.is_none()) {
            let Ok(next) = recv_until(&mut rx, deadline).await else {
                abort_all(&app, &choices);
                track.finish("timeout");
                return err(StatusCode::GATEWAY_TIMEOUT, timeout_msg);
            };
            let Some(o) = next else { break };
            let Some(c) = choices.iter_mut().find(|c| c.id == o.id) else { continue };
            track.tokens(o.new_tokens.len(), o.num_cached_tokens);
            let p = c.push(&o, &decode);
            if p.finish.is_some() && o.finished.is_none() {
                app.engine.abort(c.id);
            }
            pieces[c.index].push(p);
        }
        track.finish(choices.iter().find_map(|c| c.finish).unwrap_or("abort"));
        let out: Vec<Value> = pieces
            .into_iter()
            .enumerate()
            .map(|(i, ps)| {
                let p = answer::join(ps, is_chat);
                let mut choice = if is_chat {
                    let mut message = chat_delta(&p.deltas, &mut 0, &call_ids[i]);
                    message["role"] = "assistant".into();
                    if message.get("content").is_none() {
                        message["content"] = Value::Null;
                    }
                    json!({"index": i, "message": message, "finish_reason": p.finish})
                } else {
                    json!({"index": i, "text": p.text, "token_ids": p.token_ids, "finish_reason": p.finish})
                };
                if let Some(lp) = p.logprobs {
                    choice["logprobs"] = if is_chat { json!({"content": lp}) } else { lp };
                }
                choice
            })
            .collect();
        let object = if is_chat { "chat.completion" } else { "text_completion" };
        return Json(json!({"id": rid, "object": object, "model": model, "choices": out, "usage": usage(&choices)})).into_response();
    }
    let include_usage = body.pointer("/stream_options/include_usage").and_then(Value::as_bool).unwrap_or(false);
    let (etx, erx) = amp::unbounded_channel::<Event>();
    let chunk_obj = if is_chat { "chat.completion.chunk" } else { "text_completion" };
    let app2 = app.clone();
    tokio::spawn(async move {
        let _gone = gone;
        let decode = |ids: &[u32], keep: bool| app2.codec.as_ref().map(|c| c.decode_with(ids, keep)).unwrap_or_default();
        let mut numbered = vec![0usize; n];
        let mut first = vec![true; n];
        while choices.iter().any(|c| c.finish.is_none()) {
            let Ok(next) = recv_or_gone(&mut rx, deadline, &etx).await else {
                abort_all(&app2, &choices);
                track.finish("timeout");
                let _ = etx.send(Event::default().data(json!({"error": {"message": timeout_msg, "type": "timeout"}}).to_string()));
                let _ = etx.send(Event::default().data("[DONE]"));
                return;
            };
            let Some(o) = next else { return };
            let Some(c) = choices.iter_mut().find(|c| c.id == o.id) else { continue };
            track.tokens(o.new_tokens.len(), o.num_cached_tokens);
            let p = c.push(&o, &decode);
            if p.finish.is_some() && o.finished.is_none() {
                app2.engine.abort(c.id);
            }
            let i = c.index;
            let mut choice = if is_chat {
                let mut delta = chat_delta(&p.deltas, &mut numbered[i], &call_ids[i]);
                if std::mem::take(&mut first[i]) {
                    delta["role"] = "assistant".into();
                }
                json!({"index": i, "delta": delta, "finish_reason": p.finish})
            } else {
                json!({"index": i, "text": p.text, "token_ids": p.token_ids, "finish_reason": p.finish})
            };
            if let Some(lp) = p.logprobs {
                choice["logprobs"] = if is_chat { json!({"content": lp}) } else { lp };
            }
            let ev = json!({"id": rid, "object": chunk_obj, "model": model, "choices": [choice]});
            if etx.send(Event::default().data(ev.to_string())).is_err() {
                abort_all(&app2, &choices);
                return;
            }
        }
        track.finish(choices.iter().find_map(|c| c.finish).unwrap_or("abort"));
        if include_usage {
            let u = json!({"id": rid, "object": chunk_obj, "model": model, "choices": [], "usage": usage(&choices)});
            let _ = etx.send(Event::default().data(u.to_string()));
        }
        let _ = etx.send(Event::default().data("[DONE]"));
    });
    Sse::new(UnboundedReceiverStream::new(erx).map(Ok::<Event, Infallible>)).into_response()
}
