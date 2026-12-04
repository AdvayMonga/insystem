//! The router in front of the engines: it sends every request of a session to the engine the
//! session started on, and new sessions to the least-loaded engine: fewest requests in flight,
//! then fewest sessions.
//!
//! A session is named by the client's affinity header (`X-Session-ID`, `X-Correlation-ID`,
//! `X-Dynamo-Session-ID` or `X-SMG-Routing-Key`, the first present). Requests without one go
//! to the least-loaded engine. Responses, streamed or not, pass through unchanged. An engine
//! that cannot be reached or is draining (503) is skipped for `DOWN_FOR`; its sessions move to
//! other engines, and the request is retried once elsewhere. A request an engine refuses as
//! overloaded (429) is retried once elsewhere without marking it down.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::{Body, Bytes};
use axum::extract::{Request, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use clap::Args;
use futures_util::StreamExt;
use serde_json::json;

#[derive(Args, Debug)]
pub struct RouterArgs {
    #[arg(long, default_value = "127.0.0.1:8000")]
    pub addr: String,
    /// Engine base URLs, e.g. http://10.0.0.5:8001; repeat for each engine.
    #[arg(long = "engine", required = true)]
    pub engines: Vec<String>,
    /// Sessions idle this long are forgotten (their next request is placed anew).
    #[arg(long, default_value_t = 3600)]
    pub session_ttl_s: u64,
}

const SESSION_HEADERS: [&str; 4] = ["x-session-id", "x-correlation-id", "x-dynamo-session-id", "x-smg-routing-key"];
const DOWN_FOR: Duration = Duration::from_secs(10);

struct EngineState {
    url: String,
    inflight: usize,
    down_until: Option<Instant>,
}

struct Table {
    engines: Vec<EngineState>,
    /// Session → (engine, last request).
    sessions: HashMap<String, (usize, Instant)>,
    ttl: Duration,
    placed: u64,
    moved: u64,
}

impl Table {
    fn up(&self, e: usize, now: Instant) -> bool {
        self.engines[e].down_until.is_none_or(|t| now >= t)
    }

    /// The engine for a request: its session's engine while that one is up, else the least
    /// loaded engine that is up and not in `skip`.
    fn place(&mut self, session: Option<&str>, skip: Option<usize>) -> Option<usize> {
        let now = Instant::now();
        let ttl = self.ttl;
        self.sessions.retain(|_, (_, t)| now.duration_since(*t) < ttl);
        if let Some((e, t)) = session.and_then(|s| self.sessions.get_mut(s)) {
            if Some(*e) != skip && self.engines[*e].down_until.is_none_or(|d| now >= d) {
                *t = now;
                self.engines[*e].inflight += 1;
                return Some(*e);
            }
        }
        // Fewest requests in flight, then fewest sessions, so sessions spread when idle too.
        let mut held = vec![0usize; self.engines.len()];
        for (e, _) in self.sessions.values() {
            held[*e] += 1;
        }
        let e = (0..self.engines.len()).filter(|&e| Some(e) != skip && self.up(e, now)).min_by_key(|&e| (self.engines[e].inflight, held[e]))?;
        if let Some(s) = session {
            if self.sessions.insert(s.to_string(), (e, now)).is_some() {
                self.moved += 1;
            }
        }
        self.placed += 1;
        self.engines[e].inflight += 1;
        Some(e)
    }
}

type Shared = Arc<(Mutex<Table>, reqwest::Client)>;

/// Gives an engine's in-flight slot back when the response is done or dropped.
struct Slot(Shared, usize);

impl Drop for Slot {
    fn drop(&mut self) {
        let mut t = self.0 .0.lock().expect("router table lock");
        t.engines[self.1].inflight -= 1;
    }
}

pub fn run(a: RouterArgs) -> anyhow::Result<()> {
    let table = Table {
        engines: a.engines.iter().map(|u| EngineState { url: u.trim_end_matches('/').to_string(), inflight: 0, down_until: None }).collect(),
        sessions: HashMap::new(),
        ttl: Duration::from_secs(a.session_ttl_s),
        placed: 0,
        moved: 0,
    };
    let client = reqwest::Client::builder().no_proxy().connect_timeout(Duration::from_secs(2)).build()?;
    let shared: Shared = Arc::new((Mutex::new(table), client));
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    rt.block_on(async move {
        let app = Router::new()
            .route("/health", get(|| async { "ok" }))
            .route("/router/stats", get(stats))
            .route("/v1/models", get(forward))
            .route("/v1/completions", post(forward))
            .route("/v1/chat/completions", post(forward))
            .route("/v1/responses", post(forward))
            .with_state(shared);
        let listener = tokio::net::TcpListener::bind(&a.addr).await?;
        crate::log::info("routing", json!({"addr": a.addr, "engines": a.engines}));
        axum::serve(listener, app).with_graceful_shutdown(crate::http::shutdown_signal()).await?;
        Ok(())
    })
}

async fn stats(State(s): State<Shared>) -> Json<serde_json::Value> {
    let t = s.0.lock().expect("router table lock");
    let now = Instant::now();
    Json(json!({
        "sessions": t.sessions.len(),
        "placed": t.placed,
        "moved": t.moved,
        "engines": t.engines.iter().enumerate().map(|(i, e)| json!({"url": e.url, "inflight": e.inflight, "up": t.up(i, now)})).collect::<Vec<_>>(),
    }))
}

/// The session a request names in its affinity header, if any.
pub fn session_of(h: &HeaderMap) -> Option<String> {
    SESSION_HEADERS.iter().find_map(|k| h.get(*k)).and_then(|v| v.to_str().ok()).map(String::from)
}

async fn forward(State(s): State<Shared>, req: Request) -> Response {
    let (parts, body) = req.into_parts();
    let Ok(body) = axum::body::to_bytes(body, 64 << 20).await else { return (StatusCode::PAYLOAD_TOO_LARGE, "request body too large").into_response() };
    let session = session_of(&parts.headers);
    let mut span = crate::trace::Span::start("insystem.route", &parts.headers);
    if let Some(s) = &mut span {
        s.set("http.route", parts.uri.path());
        if let Some(v) = &session {
            s.set("insystem.session", v.as_str());
        }
    }
    let path = parts.uri.path_and_query().map(|p| p.as_str().to_string()).unwrap_or_default();
    let mut skip = None;
    let mut overloaded = false;
    for attempt in 0..2 {
        let placed = s.0.lock().expect("router table lock").place(session.as_deref(), skip);
        let Some(e) = placed else { break };
        let slot = Slot(s.clone(), e);
        let url = format!("{}{path}", s.0.lock().expect("router table lock").engines[e].url);
        let mut rb = s.1.request(parts.method.clone(), &url).body(Bytes::clone(&body));
        for (k, v) in &parts.headers {
            if k != "host" && k != "content-length" && (span.is_none() || k != "traceparent") {
                rb = rb.header(k, v);
            }
        }
        if let Some(s) = &mut span {
            rb = rb.header("traceparent", s.traceparent());
            s.set("insystem.engine", url.as_str());
            s.set("insystem.attempts", attempt + 1);
        }
        match rb.send().await {
            // A draining or overloaded engine answers 503: try another.
            Ok(resp) if resp.status() == StatusCode::SERVICE_UNAVAILABLE => {
                crate::log::warn("engine unavailable", json!({"engine": url}));
                s.0.lock().expect("router table lock").engines[e].down_until = Some(Instant::now() + DOWN_FOR);
                skip = Some(e);
            }
            // A full engine is not down: try another, else pass its answer on.
            Ok(resp) if resp.status() == StatusCode::TOO_MANY_REQUESTS && attempt == 0 => {
                overloaded = true;
                skip = Some(e);
            }
            Ok(resp) => {
                let mut out = Response::builder().status(resp.status().as_u16());
                for (k, v) in resp.headers() {
                    if k != "content-length" && k != "transfer-encoding" {
                        out = out.header(k, v);
                    }
                }
                if let Some(s) = &mut span {
                    s.set("http.response.status_code", resp.status().as_u16());
                }
                // The slot and the span live as long as the response stream.
                let stream = resp.bytes_stream().map(move |c| {
                    let _ = (&slot, &span);
                    c
                });
                return out.body(Body::from_stream(stream)).unwrap_or_else(|_| StatusCode::BAD_GATEWAY.into_response());
            }
            Err(err) => {
                crate::log::warn("engine unreachable", json!({"engine": url, "error": err.to_string()}));
                let mut t = s.0.lock().expect("router table lock");
                t.engines[e].down_until = Some(Instant::now() + DOWN_FOR);
                drop(t);
                skip = Some(e);
            }
        }
    }
    if overloaded {
        return (StatusCode::TOO_MANY_REQUESTS, [(axum::http::header::RETRY_AFTER, "1")], Json(json!({"error": {"message": "overloaded"}}))).into_response();
    }
    (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": {"message": "no engine available"}}))).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(n: usize) -> Table {
        Table { engines: (0..n).map(|i| EngineState { url: format!("e{i}"), inflight: 0, down_until: None }).collect(), sessions: HashMap::new(), ttl: Duration::from_secs(60), placed: 0, moved: 0 }
    }

    #[test]
    fn sessions_stick_and_new_ones_spread() {
        let mut t = table(3);
        let a = t.place(Some("a"), None).unwrap();
        let b = t.place(Some("b"), None).unwrap();
        assert_ne!(a, b);
        assert_eq!(t.place(Some("a"), None), Some(a));
        assert_eq!(t.engines[a].inflight, 2);
    }

    #[test]
    fn idle_engines_share_new_sessions() {
        let mut t = table(2);
        let a = t.place(Some("a"), None).unwrap();
        t.engines[a].inflight = 0;
        assert_ne!(t.place(Some("b"), None).unwrap(), a);
    }

    #[test]
    fn a_down_engine_loses_its_sessions() {
        let mut t = table(2);
        let a = t.place(Some("a"), None).unwrap();
        t.engines[a].down_until = Some(Instant::now() + DOWN_FOR);
        let b = t.place(Some("a"), None).unwrap();
        assert_ne!(a, b);
        assert_eq!(t.moved, 1);
        assert_eq!(t.place(Some("a"), None), Some(b));
    }
}
