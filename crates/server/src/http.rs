//! OpenAI-compatible HTTP API: `/v1/completions`, `/v1/chat/completions` (streaming and not),
//! `/v1/models`, `/health` (alive), `/ready` (taking requests), `/metrics` (Prometheus), `/stats` (JSON), `/admin/kernels` to
//! switch kernels on the live engine, and `/kv/events` and `/kv/info` for cache-aware routers.
//!
//! On SIGTERM or Ctrl-C the server drains: `/ready` and new generation requests answer 503 (a
//! router sends them elsewhere), requests in flight finish, then it exits.

use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc};

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Extension, Json, Router};
use insystem_core::{Constraint, Plan, Request, RequestOutput, SamplingParams};
use serde_json::{json, Value};
use tokio::sync::{mpsc as amp, oneshot};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tokio_stream::StreamExt;

use crate::engine_thread::{self, Cmd};
use crate::answer::{self, Choice, Piece};
use crate::grammar::{self, Grammars};
use crate::reply::{Delta, Format, Parser};
use crate::log;
use crate::metrics::{Metrics, Origin, Tracker};
use crate::tenants::{Grant, Tenants};
use crate::text::TextCodec;
use crate::EngineArgs;

pub(crate) struct App {
    pub(crate) tx: mpsc::Sender<Cmd>,
    pub(crate) codec: Option<TextCodec>,
    pub(crate) grammars: Option<Grammars>,
    pub(crate) metrics: Arc<Metrics>,
    /// Longest sequence, prompt and output, the engine runs.
    pub(crate) max_model_len: usize,
    /// Requests held at once before new ones are answered 429.
    pub(crate) max_in_flight: usize,
    pub(crate) timeout: Option<std::time::Duration>,
    pub(crate) next_id: AtomicU64,
    pub(crate) model: String,
    pub(crate) draining: AtomicBool,
    pub(crate) tenants: Option<Tenants>,
}

pub(crate) type Shared = Arc<App>;

pub(crate) fn err(code: StatusCode, msg: impl ToString) -> Response {
    (code, Json(json!({"error": {"message": msg.to_string()}}))).into_response()
}

pub fn serve(args: EngineArgs, addr: String) -> anyhow::Result<()> {
    let codec = match TextCodec::load(&args.model) {
        Ok(c) => Some(c),
        Err(e) => {
            log::warn("no tokenizer; prompts must be token id arrays", json!({"error": e.to_string()}));
            None
        }
    };
    let tenants = args.api_keys.as_deref().map(Tenants::load).transpose()?;
    let model = args.model.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "model".into());
    let mut engine = crate::build_engine(&args)?;
    let max_model_len = engine.sched.cfg.max_model_len;
    let spec = engine.exec.spec();
    let grammars = match codec.as_ref().map(|_| Grammars::new(&args.model.join("tokenizer.json"), spec.vocab_size, &spec.eos_token_ids)) {
        Some(Ok(g)) => Some(g),
        Some(Err(e)) => {
            log::warn("no structured output", json!({"error": e.to_string()}));
            None
        }
        None => None,
    };
    // The server publishes prefix changes at /kv/events.
    engine.sched.kv.publish_events = true;
    let adapt = (args.adapt_every_s > 0).then(|| std::time::Duration::from_secs(args.adapt_every_s));
    let stall = (args.stall_timeout_s > 0).then(|| std::time::Duration::from_secs(args.stall_timeout_s));
    let tx = engine_thread::spawn(engine, adapt, stall);
    let app = Arc::new(App { tx, codec, grammars, metrics: Arc::new(Metrics::default()), max_model_len, max_in_flight: args.max_num_seqs + args.max_queued_requests, timeout: (args.request_timeout_s > 0).then(|| std::time::Duration::from_secs(args.request_timeout_s)), next_id: AtomicU64::new(1), model, draining: AtomicBool::new(false), tenants });
    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build()?;
    rt.block_on(async move {
        let router = Router::new()
            .route("/health", get(|| async { "ok" }))
            .route("/ready", get(ready))
            .route("/v1/models", get(models))
            .route("/v1/completions", post(completions))
            .route("/v1/chat/completions", post(chat))
            .route("/v1/responses", post(crate::responses::responses))
            .route("/metrics", get(metrics))
            .route("/stats", get(stats))
            .route("/admin/kernels", post(swap_kernels))
            .route("/admin/plan", get(get_plan).post(set_plan))
            .route("/kv/events", get(kv_events))
            .route("/kv/info", get(kv_info))
            .layer(axum::middleware::from_fn_with_state(app.clone(), auth))
            .layer(axum::middleware::from_fn_with_state(app.clone(), count_responses))
            .with_state(app.clone());
        let listener = tokio::net::TcpListener::bind(&addr).await?;
        log::info("serving", json!({"addr": addr}));
        axum::serve(listener, router)
            .with_graceful_shutdown(async move {
                shutdown_signal().await;
                log::info("draining", Value::Null);
                app.draining.store(true, Ordering::Relaxed);
                // Keep answering (503 to new work) until the engine has finished what it holds;
                // then the server stops accepting and waits for responses still being written.
                loop {
                    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
                    let (reply, rx) = oneshot::channel();
                    let idle = app.tx.send(Cmd::Stats(reply)).is_err() || rx.await.map_or(true, |s| s["running"] == 0 && s["waiting"] == 0);
                    if idle {
                        break;
                    }
                }
            })
            .await?;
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
    Json(json!({"object": "list", "data": [{"id": app.model, "object": "model", "owned_by": "insystem"}]}))
}

/// The engine's counters and gauges as JSON.
async fn stats(State(app): State<Shared>) -> Response {
    ask(&app, Cmd::Stats).await
}

/// Request and engine metrics in the Prometheus text format.
async fn metrics(State(app): State<Shared>) -> Response {
    let (reply, rx) = oneshot::channel();
    let stats = if app.tx.send(Cmd::Stats(reply)).is_ok() { rx.await.unwrap_or(Value::Null) } else { Value::Null };
    ([(axum::http::header::CONTENT_TYPE, "text/plain; version=0.0.4")], app.metrics.render(&stats)).into_response()
}

/// Counts every response by its route and status.
async fn count_responses(State(app): State<Shared>, req: axum::extract::Request, next: axum::middleware::Next) -> Response {
    let path = req.extensions().get::<axum::extract::MatchedPath>().map_or("unmatched", |p| p.as_str()).to_string();
    let r = next.run(req).await;
    app.metrics.http(&path, r.status().as_u16());
    r
}

/// With `--api-keys`: every route but health, readiness, metrics, stats and the router
/// interface needs a tenant's key, `/admin/*` an admin tenant's, and generation requests are
/// admitted against the tenant's limits; the grant rides on the request to its handler.
async fn auth(State(app): State<Shared>, mut req: axum::extract::Request, next: axum::middleware::Next) -> Response {
    let Some(tenants) = &app.tenants else { return next.run(req).await };
    let path = req.uri().path();
    if matches!(path, "/health" | "/ready" | "/metrics" | "/stats") || path.starts_with("/kv/") {
        return next.run(req).await;
    }
    let header = req.headers().get(axum::http::header::AUTHORIZATION).and_then(|v| v.to_str().ok());
    let Some(t) = tenants.of_header(header) else {
        return (StatusCode::UNAUTHORIZED, [(axum::http::header::WWW_AUTHENTICATE, "Bearer")], Json(json!({"error": {"message": "a valid API key is required"}}))).into_response();
    };
    if path.starts_with("/admin/") && !t.admin {
        return err(StatusCode::FORBIDDEN, "this key may not call /admin");
    }
    if req.method() == axum::http::Method::POST && path.starts_with("/v1/") {
        match t.admit(std::time::Instant::now()) {
            Ok(g) => {
                req.extensions_mut().insert(Arc::new(g));
            }
            Err(r) => {
                app.metrics.rejected(&t.name, r.reason);
                let msg = format!("rate limit: {}", r.reason);
                return (StatusCode::TOO_MANY_REQUESTS, [(axum::http::header::RETRY_AFTER, r.retry_after_s.to_string())], Json(json!({"error": {"message": msg}}))).into_response();
            }
        }
    }
    next.run(req).await
}

/// `GET /kv/events?after=N`: prefix changes numbered above N (vLLM's event shapes), for routers.
async fn kv_events(State(app): State<Shared>, axum::extract::Query(q): axum::extract::Query<HashMap<String, u64>>) -> Response {
    let after = q.get("after").copied().unwrap_or(0);
    ask(&app, |reply| Cmd::KvEvents { after, reply }).await
}

/// `GET /kv/info`: what a router needs to compute this engine's block hashes.
async fn kv_info(State(app): State<Shared>) -> Response {
    ask(&app, Cmd::KvInfo).await
}

async fn ask(app: &Shared, cmd: impl FnOnce(oneshot::Sender<Value>) -> Cmd) -> Response {
    let (tx, rx) = oneshot::channel();
    if app.tx.send(cmd(tx)).is_err() {
        return err(StatusCode::SERVICE_UNAVAILABLE, "engine stopped");
    }
    match rx.await {
        Ok(v) => Json(v).into_response(),
        Err(_) => err(StatusCode::SERVICE_UNAVAILABLE, "engine stopped"),
    }
}

async fn swap_kernels(State(app): State<Shared>, Json(body): Json<Value>) -> Response {
    let get = |k: &str| body.get(k).and_then(Value::as_str).map(String::from);
    let (Some(matmul), Some(attention)) = (get("matmul"), get("attention")) else {
        return err(StatusCode::BAD_REQUEST, "need `matmul` and `attention`");
    };
    let tol = body.get("tolerance").and_then(Value::as_f64).unwrap_or(1e-2) as f32;
    let (tx, rx) = oneshot::channel();
    if app.tx.send(Cmd::SwapKernels { matmul, attention, tol, reply: tx }).is_err() {
        return err(StatusCode::SERVICE_UNAVAILABLE, "engine stopped");
    }
    match rx.await {
        Ok(Ok(e)) => Json(json!({"ok": true, "probe_rel_error": e})).into_response(),
        Ok(Err(e)) => err(StatusCode::UNPROCESSABLE_ENTITY, e),
        Err(_) => err(StatusCode::SERVICE_UNAVAILABLE, "engine stopped"),
    }
}

/// The plan the engine runs and the workload profile the next plan will be made from.
async fn get_plan(State(app): State<Shared>) -> Response {
    let (tx, rx) = oneshot::channel();
    if app.tx.send(Cmd::GetPlan(tx)).is_err() {
        return err(StatusCode::SERVICE_UNAVAILABLE, "engine stopped");
    }
    match rx.await {
        Ok(v) => Json(v).into_response(),
        Err(_) => err(StatusCode::SERVICE_UNAVAILABLE, "engine stopped"),
    }
}

/// Applies a plan; kernels in it are checked on a probe batch first.
async fn set_plan(State(app): State<Shared>, Json(body): Json<Value>) -> Response {
    let plan: Plan = match serde_json::from_value(body) {
        Ok(p) => p,
        Err(e) => return err(StatusCode::BAD_REQUEST, e),
    };
    let (tx, rx) = oneshot::channel();
    if app.tx.send(Cmd::SetPlan { plan, reply: tx }).is_err() {
        return err(StatusCode::SERVICE_UNAVAILABLE, "engine stopped");
    }
    match rx.await {
        Ok(Ok(p)) => Json(p).into_response(),
        Ok(Err(e)) => err(StatusCode::UNPROCESSABLE_ENTITY, e),
        Err(_) => err(StatusCode::SERVICE_UNAVAILABLE, "engine stopped"),
    }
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
async fn completions(State(app): State<Shared>, headers: HeaderMap, grant: Option<Extension<Arc<Grant>>>, Json(body): Json<Value>) -> Response {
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
    run(app, body, prompt, setups, Origin::of(&headers, grant.map(|g| g.0))).await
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

async fn chat(State(app): State<Shared>, headers: HeaderMap, grant: Option<Extension<Arc<Grant>>>, Json(body): Json<Value>) -> Response {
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
    run(app, body, prompt, setups, Origin::of(&headers, grant.map(|g| g.0))).await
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
async fn run(app: Shared, body: Value, prompt: Vec<u32>, setups: Vec<ChoiceSetup>, mut origin: Origin) -> Response {
    let is_chat = setups[0].parser.is_some();
    let n = setups.len();
    let id0 = app.next_id.fetch_add(n as u64, Ordering::Relaxed);
    if prompt.len() >= app.max_model_len {
        return err(StatusCode::BAD_REQUEST, format!("the prompt has {} tokens; this server's context is {}", prompt.len(), app.max_model_len));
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
    let (tx, mut rx) = amp::unbounded_channel::<RequestOutput>();
    let mut choices = Vec::with_capacity(n);
    for (i, setup) in setups.into_iter().enumerate() {
        let id = id0 + i as u64;
        let mut params = params.clone();
        // Each choice draws its own tokens; with a seed, choice i uses seed + i.
        params.seed = params.seed.map(|s| s.wrapping_add(i as u64));
        let req = Request { id, prompt: prompt.clone(), params, cache_salt: cache_salt.clone(), constraint: setup.constraint, priority: origin.priority() };
        if app.tx.send(Cmd::Add { req, tx: tx.clone() }).is_err() {
            return err(StatusCode::SERVICE_UNAVAILABLE, "engine stopped");
        }
        choices.push(Choice::new(i, id, setup.parser, stops.clone(), want_logprobs));
    }
    drop(tx);
    let abort_all = |app: &App, choices: &[Choice]| {
        for c in choices.iter().filter(|c| c.finish.is_none()) {
            let _ = app.tx.send(Cmd::Abort(c.id));
        }
    };
    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let rid = format!("{}-{id0}", if is_chat { "chatcmpl" } else { "cmpl" });
    let call_ids: Vec<String> = (0..n).map(|i| if i == 0 { rid.clone() } else { format!("{rid}-{i}") }).collect();
    let model = app.model.clone();
    if let Some(s) = &mut origin.span {
        s.set("gen_ai.request.model", app.model.as_str());
        s.set("insystem.choices", n);
    }
    let mut track = Tracker::new(app.metrics.clone(), rid.clone(), n_prompt, origin);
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
                let _ = app.tx.send(Cmd::Abort(c.id));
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
        let decode = |ids: &[u32], keep: bool| app2.codec.as_ref().map(|c| c.decode_with(ids, keep)).unwrap_or_default();
        let mut numbered = vec![0usize; n];
        let mut first = vec![true; n];
        while choices.iter().any(|c| c.finish.is_none()) {
            let Ok(next) = recv_until(&mut rx, deadline).await else {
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
                let _ = app2.tx.send(Cmd::Abort(c.id));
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
