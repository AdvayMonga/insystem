//! OpenAI-compatible HTTP API: `/v1/completions`, `/v1/chat/completions` (streaming and not),
//! `/v1/models`, `/health` (alive), `/ready` (taking requests), `/metrics`, `/admin/kernels` to
//! switch kernels on the live engine, and `/kv/events` and `/kv/info` for cache-aware routers.
//!
//! On SIGTERM or Ctrl-C the server drains: `/ready` and new generation requests answer 503 (a
//! router sends them elsewhere), requests in flight finish, then it exits.

use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc};

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use insystem_core::{Request, RequestOutput, SamplingParams};
use serde_json::{json, Value};
use tokio::sync::{mpsc as amp, oneshot};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tokio_stream::StreamExt;

use crate::engine_thread::{self, Cmd};
use crate::text::TextCodec;
use crate::EngineArgs;

struct App {
    tx: mpsc::Sender<Cmd>,
    codec: Option<TextCodec>,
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
            eprintln!("no tokenizer ({e}); prompts must be token id arrays");
            None
        }
    };
    let model = args.model.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "model".into());
    let mut engine = crate::build_engine(&args)?;
    // The server publishes prefix changes at /kv/events.
    engine.sched.kv.publish_events = true;
    let tx = engine_thread::spawn(engine);
    let app = Arc::new(App { tx, codec, next_id: AtomicU64::new(1), model, draining: AtomicBool::new(false) });
    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build()?;
    rt.block_on(async move {
        let router = Router::new()
            .route("/health", get(|| async { "ok" }))
            .route("/ready", get(ready))
            .route("/v1/models", get(models))
            .route("/v1/completions", post(completions))
            .route("/v1/chat/completions", post(chat))
            .route("/metrics", get(metrics))
            .route("/admin/kernels", post(swap_kernels))
            .route("/kv/events", get(kv_events))
            .route("/kv/info", get(kv_info))
            .with_state(app.clone());
        let listener = tokio::net::TcpListener::bind(&addr).await?;
        eprintln!("serving on http://{addr}");
        axum::serve(listener, router)
            .with_graceful_shutdown(async move {
                shutdown_signal().await;
                eprintln!("draining");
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

async fn ready(State(app): State<Shared>) -> Response {
    draining(&app).unwrap_or_else(|| "ready".into_response())
}

async fn models(State(app): State<Shared>) -> Json<Value> {
    Json(json!({"object": "list", "data": [{"id": app.model, "object": "model", "owned_by": "insystem"}]}))
}

async fn metrics(State(app): State<Shared>) -> Response {
    ask(&app, Cmd::Stats).await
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
struct Detok {
    ids: Vec<u32>,
    sent: usize,
}

impl Detok {
    fn push(&mut self, codec: Option<&TextCodec>, toks: &[u32]) -> String {
        self.ids.extend_from_slice(toks);
        let Some(c) = codec else { return String::new() };
        let full = c.decode(&self.ids).unwrap_or_default();
        if full.ends_with('\u{FFFD}') || full.len() < self.sent || !full.is_char_boundary(self.sent) {
            return String::new();
        }
        let d = full[self.sent..].to_string();
        self.sent = full.len();
        d
    }
}

async fn completions(State(app): State<Shared>, Json(body): Json<Value>) -> Response {
    if let Some(r) = draining(&app) {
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
    run(app, body, prompt, false).await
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

async fn chat(State(app): State<Shared>, Json(body): Json<Value>) -> Response {
    if let Some(r) = draining(&app) {
        return r;
    }
    let Some(codec) = &app.codec else { return err(StatusCode::BAD_REQUEST, "no tokenizer loaded") };
    let Some(msgs) = body.get("messages").and_then(Value::as_array) else { return err(StatusCode::BAD_REQUEST, "missing messages") };
    let msgs: Vec<(String, String)> = match msgs.iter().map(|m| Ok((m.get("role").and_then(Value::as_str).unwrap_or("user").to_string(), message_text(m.get("content"))?))).collect::<Result<_, String>>() {
        Ok(m) => m,
        Err(e) => return err(StatusCode::BAD_REQUEST, e),
    };
    let prompt = match codec.chat_prompt(&msgs).and_then(|p| codec.encode(&p)) {
        Ok(p) => p,
        Err(e) => return err(StatusCode::BAD_REQUEST, e),
    };
    run(app, body, prompt, true).await
}

async fn run(app: Shared, body: Value, prompt: Vec<u32>, is_chat: bool) -> Response {
    let id = app.next_id.fetch_add(1, Ordering::Relaxed);
    let params = sampling_params(&body);
    let n_prompt = prompt.len();
    let cache_salt = body.get("cache_salt").and_then(Value::as_str).map(String::from);
    let (tx, mut rx) = amp::unbounded_channel::<RequestOutput>();
    if app.tx.send(Cmd::Add { req: Request { id, prompt, params, cache_salt }, tx }).is_err() {
        return err(StatusCode::SERVICE_UNAVAILABLE, "engine stopped");
    }
    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let rid = format!("{}-{id}", if is_chat { "chatcmpl" } else { "cmpl" });
    let model = app.model.clone();
    let object = if is_chat { "chat.completion" } else { "text_completion" };
    if !stream {
        let mut det = Detok { ids: vec![], sent: 0 };
        let mut text = String::new();
        let mut finish = None;
        let mut cached = 0;
        while let Some(o) = rx.recv().await {
            text += &det.push(app.codec.as_ref(), &o.new_tokens);
            cached += o.num_cached_tokens;
            if o.finished.is_some() {
                finish = o.finished;
                break;
            }
        }
        let choice = if is_chat {
            json!({"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish.map(|f| f.as_str())})
        } else {
            json!({"index": 0, "text": text, "token_ids": det.ids, "finish_reason": finish.map(|f| f.as_str())})
        };
        return Json(json!({
            "id": rid, "object": object, "model": model, "choices": [choice],
            "usage": {"prompt_tokens": n_prompt, "completion_tokens": det.ids.len(), "total_tokens": n_prompt + det.ids.len(),
                      "prompt_tokens_details": {"cached_tokens": cached}},
        }))
        .into_response();
    }
    let include_usage = body.pointer("/stream_options/include_usage").and_then(Value::as_bool).unwrap_or(false);
    let (etx, erx) = amp::unbounded_channel::<Event>();
    let chunk_obj = if is_chat { "chat.completion.chunk" } else { "text_completion" };
    let codec_app = app.clone();
    tokio::spawn(async move {
        let mut det = Detok { ids: vec![], sent: 0 };
        let mut cached = 0;
        while let Some(o) = rx.recv().await {
            cached += o.num_cached_tokens;
            let delta = det.push(codec_app.codec.as_ref(), &o.new_tokens);
            let fin = o.finished.map(|f| f.as_str());
            let choice = if is_chat {
                json!({"index": 0, "delta": {"content": delta}, "finish_reason": fin})
            } else {
                json!({"index": 0, "text": delta, "token_ids": o.new_tokens, "finish_reason": fin})
            };
            let ev = json!({"id": rid, "object": chunk_obj, "model": model, "choices": [choice]});
            if etx.send(Event::default().data(ev.to_string())).is_err() {
                let _ = codec_app.tx.send(Cmd::Abort(id));
                return;
            }
            if o.finished.is_some() {
                if include_usage {
                    let u = json!({"id": rid, "object": chunk_obj, "model": model, "choices": [],
                        "usage": {"prompt_tokens": n_prompt, "completion_tokens": det.ids.len(), "total_tokens": n_prompt + det.ids.len(),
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
