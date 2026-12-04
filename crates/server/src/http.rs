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
use axum::{Json, Router};
use insystem_core::{Constraint, Plan, Request, RequestOutput, SamplingParams};
use serde_json::{json, Value};
use tokio::sync::{mpsc as amp, oneshot};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tokio_stream::StreamExt;

use crate::engine_thread::{self, Cmd};
use crate::grammar::{self, Grammars};
use crate::reply::{Delta, Detok, Format, Parser};
use crate::log;
use crate::metrics::{Metrics, Tracker};
use crate::text::TextCodec;
use crate::EngineArgs;

struct App {
    tx: mpsc::Sender<Cmd>,
    codec: Option<TextCodec>,
    grammars: Option<Grammars>,
    metrics: Arc<Metrics>,
    /// Requests held at once before new ones are answered 429.
    max_in_flight: usize,
    timeout: Option<std::time::Duration>,
    next_id: AtomicU64,
    model: String,
    draining: AtomicBool,
}

type Shared = Arc<App>;

fn err(code: StatusCode, msg: impl ToString) -> Response {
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
    let model = args.model.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "model".into());
    let mut engine = crate::build_engine(&args)?;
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
    let tx = engine_thread::spawn(engine, adapt);
    let app = Arc::new(App { tx, codec, grammars, metrics: Arc::new(Metrics::default()), max_in_flight: args.max_num_seqs + args.max_queued_requests, timeout: (args.request_timeout_s > 0).then(|| std::time::Duration::from_secs(args.request_timeout_s)), next_id: AtomicU64::new(1), model, draining: AtomicBool::new(false) });
    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build()?;
    rt.block_on(async move {
        let router = Router::new()
            .route("/health", get(|| async { "ok" }))
            .route("/ready", get(ready))
            .route("/v1/models", get(models))
            .route("/v1/completions", post(completions))
            .route("/v1/chat/completions", post(chat))
            .route("/metrics", get(metrics))
            .route("/stats", get(stats))
            .route("/admin/kernels", post(swap_kernels))
            .route("/admin/plan", get(get_plan).post(set_plan))
            .route("/kv/events", get(kv_events))
            .route("/kv/info", get(kv_info))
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
fn refuse(app: &App) -> Option<Response> {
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

fn sampling_params(b: &Value) -> SamplingParams {
    let f = |k: &str, d: f64| b.get(k).and_then(Value::as_f64).unwrap_or(d) as f32;
    SamplingParams {
        temperature: f("temperature", 1.0),
        top_p: f("top_p", 1.0),
        top_k: b.get("top_k").and_then(Value::as_i64).filter(|&k| k > 0).unwrap_or(0) as u32,
        seed: b.get("seed").and_then(Value::as_u64),
        max_tokens: b.get("max_tokens").or_else(|| b.get("max_completion_tokens")).and_then(Value::as_u64).unwrap_or(16) as u32,
        stop_token_ids: b.get("stop_token_ids").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_u64).map(|x| x as u32).collect()).unwrap_or_default(),
        ignore_eos: b.get("ignore_eos").and_then(Value::as_bool).unwrap_or(false),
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
    let constraint = match constraint(&app, &body, Format::Plain, grammar::Think::Allowed) {
        Ok(c) => c,
        Err(e) => return err(StatusCode::BAD_REQUEST, e),
    };
    run(app, body, prompt, None, constraint, crate::router::session_of(&headers)).await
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
    let constraint = match constraint(&app, &body, format, grammar::Think::of_prompt(&text)) {
        Ok(c) => c,
        Err(e) => return err(StatusCode::BAD_REQUEST, e),
    };
    let parser = Parser::new(format, &text, codec.harmony_tokens());
    run(app, body, prompt, Some(parser), constraint, crate::router::session_of(&headers)).await
}

/// The grammar a request's `response_format` or `tool_choice` holds its reply to, for a reply
/// in `format`.
fn constraint(app: &App, body: &Value, format: Format, think: grammar::Think) -> Result<Option<Constraint>, String> {
    let Some(t) = grammar::target(body)? else { return Ok(None) };
    let g = app.grammars.as_ref().ok_or("structured output needs the model's tokenizer")?;
    let lark = grammar::lark(format, think, &t)?;
    g.constraint(&lark).map(Some).map_err(|e| format!("grammar: {e}"))
}

/// The next output of a request, or `Err` once `deadline` has passed.
async fn recv_until(rx: &mut amp::UnboundedReceiver<RequestOutput>, deadline: Option<tokio::time::Instant>) -> Result<Option<RequestOutput>, ()> {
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

/// Runs a request and answers it: as a completion, or with `parser` as a chat completion; its
/// output held to `constraint` when given.
async fn run(app: Shared, body: Value, prompt: Vec<u32>, mut parser: Option<Parser>, constraint: Option<Constraint>, session: Option<String>) -> Response {
    let is_chat = parser.is_some();
    let id = app.next_id.fetch_add(1, Ordering::Relaxed);
    let params = sampling_params(&body);
    let n_prompt = prompt.len();
    let cache_salt = body.get("cache_salt").and_then(Value::as_str).map(String::from);
    let (tx, mut rx) = amp::unbounded_channel::<RequestOutput>();
    if app.tx.send(Cmd::Add { req: Request { id, prompt, params, cache_salt, constraint }, tx }).is_err() {
        return err(StatusCode::SERVICE_UNAVAILABLE, "engine stopped");
    }
    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let rid = format!("{}-{id}", if is_chat { "chatcmpl" } else { "cmpl" });
    let model = app.model.clone();
    let object = if is_chat { "chat.completion" } else { "text_completion" };
    let mut track = Tracker::new(app.metrics.clone(), rid.clone(), session, n_prompt);
    let deadline = app.timeout.map(|t| tokio::time::Instant::now() + t);
    let timed_out = || format!("request timed out after {}s", app.timeout.map_or(0, |t| t.as_secs()));
    if !stream {
        let decode = |ids: &[u32], keep: bool| app.codec.as_ref().map(|c| c.decode_with(ids, keep)).unwrap_or_default();
        let mut det = Detok::default();
        let (mut text, mut deltas, mut n_out) = (String::new(), Vec::new(), 0);
        let mut finish = None;
        let mut cached = 0;
        loop {
            let Ok(next) = recv_until(&mut rx, deadline).await else {
                let _ = app.tx.send(Cmd::Abort(id));
                track.finish("timeout");
                return err(StatusCode::GATEWAY_TIMEOUT, timed_out());
            };
            let Some(o) = next else { break };
            n_out += o.new_tokens.len();
            track.tokens(o.new_tokens.len(), o.num_cached_tokens);
            match &mut parser {
                Some(p) => deltas.extend(p.push(&decode, &o.new_tokens)),
                None => text += &det.push(&decode, &o.new_tokens),
            }
            cached += o.num_cached_tokens;
            if o.finished.is_some() {
                finish = o.finished.map(|f| f.as_str());
                break;
            }
        }
        track.finish(finish.unwrap_or("abort"));
        let choice = match &mut parser {
            Some(p) => {
                deltas.extend(p.finish(&decode));
                let mut calls = 0;
                let mut message = chat_delta(&deltas, &mut calls, &rid);
                message["role"] = "assistant".into();
                if message.get("content").is_none() {
                    message["content"] = Value::Null;
                }
                let finish = if calls > 0 && finish == Some("stop") { Some("tool_calls") } else { finish };
                json!({"index": 0, "message": message, "finish_reason": finish})
            }
            None => json!({"index": 0, "text": text, "token_ids": det.ids, "finish_reason": finish}),
        };
        return Json(json!({
            "id": rid, "object": object, "model": model, "choices": [choice],
            "usage": {"prompt_tokens": n_prompt, "completion_tokens": n_out, "total_tokens": n_prompt + n_out,
                      "prompt_tokens_details": {"cached_tokens": cached}},
        }))
        .into_response();
    }
    let include_usage = body.pointer("/stream_options/include_usage").and_then(Value::as_bool).unwrap_or(false);
    let (etx, erx) = amp::unbounded_channel::<Event>();
    let chunk_obj = if is_chat { "chat.completion.chunk" } else { "text_completion" };
    let codec_app = app.clone();
    let timeout_msg = timed_out();
    tokio::spawn(async move {
        let decode = |ids: &[u32], keep: bool| codec_app.codec.as_ref().map(|c| c.decode_with(ids, keep)).unwrap_or_default();
        let mut det = Detok::default();
        let (mut cached, mut n_out, mut calls, mut first) = (0, 0, 0, true);
        loop {
            let Ok(next) = recv_until(&mut rx, deadline).await else {
                let _ = codec_app.tx.send(Cmd::Abort(id));
                track.finish("timeout");
                let _ = etx.send(Event::default().data(json!({"error": {"message": timeout_msg, "type": "timeout"}}).to_string()));
                let _ = etx.send(Event::default().data("[DONE]"));
                return;
            };
            let Some(o) = next else { return };
            track.tokens(o.new_tokens.len(), o.num_cached_tokens);
            cached += o.num_cached_tokens;
            n_out += o.new_tokens.len();
            let fin = o.finished.map(|f| f.as_str());
            let choice = match &mut parser {
                Some(p) => {
                    let mut deltas = p.push(&decode, &o.new_tokens);
                    if fin.is_some() {
                        deltas.extend(p.finish(&decode));
                    }
                    let mut delta = chat_delta(&deltas, &mut calls, &rid);
                    if std::mem::take(&mut first) {
                        delta["role"] = "assistant".into();
                    }
                    let fin = if calls > 0 && fin == Some("stop") { Some("tool_calls") } else { fin };
                    json!({"index": 0, "delta": delta, "finish_reason": fin})
                }
                None => json!({"index": 0, "text": det.push(&decode, &o.new_tokens), "token_ids": o.new_tokens, "finish_reason": fin}),
            };
            let ev = json!({"id": rid, "object": chunk_obj, "model": model, "choices": [choice]});
            if etx.send(Event::default().data(ev.to_string())).is_err() {
                let _ = codec_app.tx.send(Cmd::Abort(id));
                return;
            }
            if let Some(f) = o.finished {
                track.finish(f.as_str());
                if include_usage {
                    let u = json!({"id": rid, "object": chunk_obj, "model": model, "choices": [],
                        "usage": {"prompt_tokens": n_prompt, "completion_tokens": n_out, "total_tokens": n_prompt + n_out,
                                  "prompt_tokens_details": {"cached_tokens": cached}}});
                    let _ = etx.send(Event::default().data(u.to_string()));
                }
                let _ = etx.send(Event::default().data("[DONE]"));
                return;
            }
        }
    });
    Sse::new(UnboundedReceiverStream::new(erx).map(Ok::<Event, Infallible>)).into_response()
}
