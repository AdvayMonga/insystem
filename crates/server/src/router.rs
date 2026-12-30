//! The router in front of the engines: it sends every request of a session to the engine the
//! session started on, and new sessions to the least-loaded engine: fewest requests in flight,
//! then fewest sessions.
//!
//! A session is named by the client's affinity header (`X-Session-ID`, `X-Correlation-ID`,
//! `X-Dynamo-Session-ID` or `X-SMG-Routing-Key`, the first present). A request without one is
//! named by a hash of its first two messages (`messages` or `input`), which an agent resends
//! unchanged every step; a request with neither goes to the least-loaded engine. Responses,
//! streamed or not, pass through unchanged. An engine
//! that cannot be reached or is draining (503) is skipped for `DOWN_FOR`; its sessions move to
//! other engines, and the request is retried once elsewhere. A session moved off an engine that
//! is draining, overloaded or no longer listed by DNS is sent with `x-kv-source` naming it, so its
//! new engine (which trusts it as a KV peer) fetches the session's KV from the old one instead of
//! computing it; one found unreachable is not named. A request an engine refuses as overloaded
//! (429) is retried once elsewhere without marking it down.
//!
//! With `--engines-dns NAME:PORT` the router re-resolves NAME every `DNS_EVERY` and serves
//! `http://ADDR:PORT` for each address: new addresses join the pool, and an address that is no
//! longer listed is treated as down until it is listed again.
//!
//! With prefill engines (`--prefill URL`), a generation request is first sent to a prefill
//! engine as a one-token request, then to its decode engine with `x-kv-source` naming the
//! prefill engine, from which the decode engine fetches the prompt's KV. A session keeps its
//! prefill engine too. If the prefill fails, the decode engine computes the prompt itself.
//!
//! Each request gets a `traceparent` (see `trace`), sent to every engine it reaches, and one
//! `routed` log line.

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
    #[arg(long = "engine", required_unless_present = "engines_dns")]
    pub engines: Vec<String>,
    /// A DNS name and port whose addresses are engines, e.g. insystem-engine:8000 for a
    /// headless service; re-resolved so engines can join and leave.
    #[arg(long, value_parser = name_port)]
    pub engines_dns: Option<String>,
    /// Sessions idle this long are forgotten (their next request is placed anew).
    #[arg(long, default_value_t = 3600)]
    pub session_ttl_s: u64,
    /// Prefill engine base URLs (`serve --role prefill`); repeat for each. The `--engine`s then
    /// decode, and each must list these as `--kv-peer`.
    #[arg(long = "prefill")]
    pub prefills: Vec<String>,
}

/// Accepts NAME:PORT.
pub(crate) fn name_port(s: &str) -> Result<String, String> {
    match s.rsplit_once(':') {
        Some((n, p)) if !n.is_empty() && !n.contains('/') && p.parse::<u16>().is_ok() => Ok(s.to_string()),
        _ => Err("expected NAME:PORT".into()),
    }
}

const SESSION_HEADERS: [&str; 4] = ["x-session-id", "x-correlation-id", "x-dynamo-session-id", "x-smg-routing-key"];
const DOWN_FOR: Duration = Duration::from_secs(10);
const DNS_EVERY: Duration = Duration::from_secs(5);

struct EngineState {
    url: String,
    inflight: usize,
    down_until: Option<Instant>,
    /// Found by `--engines-dns`, so `sync` may drop it.
    dns: bool,
    /// No longer listed by DNS.
    gone: bool,
    /// Its last request failed to connect, so it serves no KV either.
    unreachable: bool,
}

impl EngineState {
    fn new(url: &str, dns: bool) -> Self {
        EngineState { url: url.trim_end_matches('/').to_string(), inflight: 0, down_until: None, dns, gone: false, unreachable: false }
    }
}

struct Table {
    engines: Vec<EngineState>,
    prefills: Vec<EngineState>,
    /// Session → (engine, last request).
    sessions: HashMap<String, (usize, Instant)>,
    ttl: Duration,
    placed: u64,
    moved: u64,
}

impl Table {
    fn up(&self, e: usize, now: Instant) -> bool {
        !self.engines[e].gone && self.engines[e].down_until.is_none_or(|t| now >= t)
    }

    /// Makes the DNS engines `urls`; a new one reuses a gone slot no request or session uses.
    fn sync(&mut self, urls: &[String]) {
        for e in self.engines.iter_mut().filter(|e| e.dns) {
            let gone = !urls.contains(&e.url);
            if gone != e.gone {
                crate::log::info(if gone { "engine left" } else { "engine joined" }, json!({"engine": e.url}));
            }
            e.gone = gone;
        }
        for u in urls {
            if self.engines.iter().any(|e| &e.url == u) {
                continue;
            }
            crate::log::info("engine joined", json!({"engine": u}));
            let free = (0..self.engines.len()).find(|&i| self.engines[i].gone && self.engines[i].inflight == 0 && !self.sessions.values().any(|(e, _)| *e == i));
            match free {
                Some(i) => self.engines[i] = EngineState::new(u, true),
                None => self.engines.push(EngineState::new(u, true)),
            }
        }
    }

    /// The engine for a request: its session's engine while that one is up, else the least
    /// loaded engine that is up and not in `skip`, else one marked down. With it, the engine the session just moved
    /// off, unless that one was found unreachable.
    fn place(&mut self, session: Option<&str>, skip: Option<usize>) -> Option<(usize, Option<usize>)> {
        let now = Instant::now();
        let ttl = self.ttl;
        self.sessions.retain(|_, (_, t)| now.duration_since(*t) < ttl);
        if let Some((e, t)) = session.and_then(|s| self.sessions.get_mut(s)) {
            if Some(*e) != skip && !self.engines[*e].gone && self.engines[*e].down_until.is_none_or(|d| now >= d) {
                *t = now;
                self.engines[*e].inflight += 1;
                return Some((*e, None));
            }
        }
        // Fewest requests in flight, then fewest sessions, so sessions spread when idle too.
        let mut held = vec![0usize; self.engines.len()];
        for (e, _) in self.sessions.values() {
            held[*e] += 1;
        }
        let live = |e: &usize| Some(*e) != skip && !self.engines[*e].gone;
        // With none up, the one marked down longest ago is tried again.
        let e = (0..self.engines.len()).filter(|e| live(e) && self.up(*e, now)).min_by_key(|&e| (self.engines[e].inflight, held[e])).or_else(|| (0..self.engines.len()).filter(live).min_by_key(|&e| self.engines[e].down_until))?;
        let from = session.and_then(|s| self.sessions.insert(s.to_string(), (e, now))).map(|(f, _)| f);
        if from.is_some() {
            self.moved += 1;
        }
        self.placed += 1;
        self.engines[e].inflight += 1;
        Some((e, from.filter(|&f| !self.engines[f].unreachable)))
    }

    /// The prefill engine for a request: the session's own (by hash) while it is up, else the
    /// least loaded one up.
    fn place_prefill(&mut self, session: Option<&str>) -> Option<usize> {
        let now = Instant::now();
        let up = |p: &EngineState| p.down_until.is_none_or(|d| now >= d);
        let n = self.prefills.len();
        let by_session = session.map(|s| {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            s.hash(&mut h);
            (h.finish() % n.max(1) as u64) as usize
        });
        let p = by_session.filter(|&p| up(&self.prefills[p])).or_else(|| (0..n).filter(|&p| up(&self.prefills[p])).min_by_key(|&p| self.prefills[p].inflight))?;
        self.prefills[p].inflight += 1;
        Some(p)
    }
}

/// Paths whose requests generate, and the field that caps their output.
fn generation_limit_field(path: &str) -> Option<&'static str> {
    match path {
        "/v1/completions" | "/v1/chat/completions" => Some("max_tokens"),
        "/v1/responses" => Some("max_output_tokens"),
        _ => None,
    }
}

/// Runs a request's prompt on a prefill engine: the same request cut to one token, not
/// streamed. The prefill engine's URL on success.
async fn prefill(s: &Shared, headers: &HeaderMap, path: &str, body: &Bytes, session: Option<&str>) -> Option<String> {
    let field = generation_limit_field(path)?;
    let mut req: serde_json::Value = serde_json::from_slice(body).ok()?;
    let o = req.as_object_mut()?;
    o.insert(field.into(), 1.into());
    o.insert("stream".into(), false.into());
    o.insert("n".into(), 1.into());
    o.remove("stream_options");
    if field == "max_output_tokens" {
        o.remove("n");
    }
    let p = s.0.lock().expect("router table lock").place_prefill(session)?;
    let base = s.0.lock().expect("router table lock").prefills[p].url.clone();
    let mut rb = s.1.post(format!("{base}{path}")).header("content-type", "application/json").body(req.to_string());
    for k in SESSION_HEADERS.iter().copied().chain(["authorization", crate::trace::TRACEPARENT, crate::trace::TRACESTATE]) {
        if let Some(v) = headers.get(k) {
            rb = rb.header(k, v);
        }
    }
    let r = rb.send().await;
    let trace_id = crate::trace::id(headers);
    let mut t = s.0.lock().expect("router table lock");
    t.prefills[p].inflight -= 1;
    match r {
        Ok(r) if r.status().is_success() => Some(base),
        Ok(r) => {
            crate::log::warn("prefill refused; decode computes the prompt", json!({"engine": base, "trace_id": trace_id, "status": r.status().as_u16()}));
            if r.status() == StatusCode::SERVICE_UNAVAILABLE {
                t.prefills[p].down_until = Some(Instant::now() + DOWN_FOR);
            }
            None
        }
        Err(e) => {
            crate::log::warn("prefill engine unreachable; decode computes the prompt", json!({"engine": base, "trace_id": trace_id, "error": e.to_string()}));
            t.prefills[p].down_until = Some(Instant::now() + DOWN_FOR);
            None
        }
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
        engines: a.engines.iter().map(|u| EngineState::new(u, false)).collect(),
        prefills: a.prefills.iter().map(|u| EngineState::new(u, false)).collect(),
        sessions: HashMap::new(),
        ttl: Duration::from_secs(a.session_ttl_s),
        placed: 0,
        moved: 0,
    };
    let client = reqwest::Client::builder().no_proxy().connect_timeout(Duration::from_secs(2)).build()?;
    let shared: Shared = Arc::new((Mutex::new(table), client));
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    rt.block_on(async move {
        if let Some(name) = a.engines_dns.clone() {
            tokio::spawn(discover(shared.clone(), name));
        }
        let app = Router::new()
            .route("/health", get(|| async { "ok" }))
            .route("/router/stats", get(stats))
            .route("/v1/models", get(forward))
            .route("/v1/completions", post(forward))
            .route("/v1/chat/completions", post(forward))
            .route("/v1/responses", post(forward))
            .layer(axum::middleware::from_fn(crate::trace::layer))
            .with_state(shared);
        let listener = tokio::net::TcpListener::bind(&a.addr).await?;
        crate::log::info("routing", json!({"addr": a.addr, "engines": a.engines, "engines_dns": a.engines_dns, "prefills": a.prefills}));
        axum::serve(listener, app).with_graceful_shutdown(crate::http::shutdown_signal()).await?;
        Ok(())
    })
}

/// Syncs the DNS engines to `name`'s addresses every `DNS_EVERY`; a failed lookup keeps them.
async fn discover(s: Shared, name: String) {
    let mut tick = tokio::time::interval(DNS_EVERY);
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let mut failing = false;
    loop {
        tick.tick().await;
        match tokio::net::lookup_host(&name).await {
            Ok(addrs) => {
                let urls: Vec<String> = addrs.map(|a| format!("http://{a}")).collect();
                s.0.lock().expect("router table lock").sync(&urls);
                if std::mem::take(&mut failing) {
                    crate::log::info("engine lookup recovered", json!({"name": name}));
                }
            }
            Err(e) if !failing => {
                failing = true;
                crate::log::warn("engine lookup failing; keeping the engines it last gave", json!({"name": name, "error": e.to_string()}));
            }
            Err(_) => {}
        }
    }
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

/// A session for a request without an affinity header: a hash of its first two messages.
fn session_from_body(body: &[u8]) -> Option<String> {
    use std::hash::{Hash, Hasher};
    let v: serde_json::Value = serde_json::from_slice(body).ok()?;
    let msgs = v.get("messages").or_else(|| v.get("input"))?.as_array()?;
    if msgs.is_empty() {
        return None;
    }
    let mut h = std::hash::DefaultHasher::new();
    v.get("model").map(|m| m.to_string()).hash(&mut h);
    for m in msgs.iter().take(2) {
        m.to_string().hash(&mut h);
    }
    Some(format!("auto-{:016x}", h.finish()))
}

async fn forward(State(s): State<Shared>, req: Request) -> Response {
    let (parts, body) = req.into_parts();
    let session = session_of(&parts.headers);
    let trace_id = crate::trace::id(&parts.headers);
    let Ok(body) = axum::body::to_bytes(body, 64 << 20).await else {
        crate::log::info("routed", json!({"path": parts.uri.path(), "trace_id": trace_id, "session": session, "status": 413}));
        return (StatusCode::PAYLOAD_TOO_LARGE, "request body too large").into_response();
    };
    let session = session.or_else(|| session_from_body(&body));
    let path = parts.uri.path_and_query().map(|p| p.as_str().to_string()).unwrap_or_default();
    let has_prefills = !s.0.lock().expect("router table lock").prefills.is_empty();
    let source = if has_prefills && parts.method == axum::http::Method::POST { prefill(&s, &parts.headers, parts.uri.path(), &body, session.as_deref()).await } else { None };
    // The request's one log line, with the engine that answered it.
    let logged = |engine: Option<&str>, status: StatusCode| {
        crate::log::info("routed", json!({"path": parts.uri.path(), "trace_id": trace_id, "session": session, "engine": engine, "prefill": source, "status": status.as_u16()}));
    };
    let mut skip = None;
    let mut overloaded = false;
    // The engine the session moved off, kept if the engine it moved to refuses too.
    let mut handoff: Option<String> = None;
    for attempt in 0..2 {
        // URLs read under the lock `place` held, before `sync` can reuse a slot.
        let placed = {
            let mut t = s.0.lock().expect("router table lock");
            t.place(session.as_deref(), skip).map(|(e, from)| (e, t.engines[e].url.clone(), handoff.clone().or_else(|| from.map(|f| t.engines[f].url.clone()))))
        };
        let Some((e, base, drained)) = placed else { break };
        let slot = Slot(s.clone(), e);
        handoff.clone_from(&drained);
        let url = format!("{base}{path}");
        let mut rb = s.1.request(parts.method.clone(), &url).body(Bytes::clone(&body));
        for (k, v) in &parts.headers {
            if k != "host" && k != "content-length" && k != crate::transfer::SOURCE_HEADER {
                rb = rb.header(k, v);
            }
        }
        // A prefill engine holds the whole prompt; else the old engine the session's past turns.
        if let Some(src) = source.as_ref().or(drained.as_ref()) {
            rb = rb.header(crate::transfer::SOURCE_HEADER, src.as_str());
        }
        match rb.send().await {
            // A draining or overloaded engine answers 503: try another.
            Ok(resp) if resp.status() == StatusCode::SERVICE_UNAVAILABLE => {
                crate::log::warn("engine unavailable", json!({"engine": url, "trace_id": trace_id}));
                let mut t = s.0.lock().expect("router table lock");
                t.engines[e].down_until = Some(Instant::now() + DOWN_FOR);
                t.engines[e].unreachable = false;
                drop(t);
                skip = Some(e);
            }
            // A full engine is not down: try another, else pass its answer on.
            Ok(resp) if resp.status() == StatusCode::TOO_MANY_REQUESTS && attempt == 0 => {
                overloaded = true;
                skip = Some(e);
            }
            Ok(resp) => {
                let mut t = s.0.lock().expect("router table lock");
                t.engines[e].unreachable = false;
                t.engines[e].down_until = None;
                drop(t);
                logged(Some(&base), resp.status());
                let mut out = Response::builder().status(resp.status().as_u16());
                for (k, v) in resp.headers() {
                    if k != "content-length" && k != "transfer-encoding" {
                        out = out.header(k, v);
                    }
                }
                // The slot lives as long as the response stream.
                let stream = resp.bytes_stream().map(move |c| {
                    let _ = &slot;
                    c
                });
                return out.body(Body::from_stream(stream)).unwrap_or_else(|_| StatusCode::BAD_GATEWAY.into_response());
            }
            Err(err) => {
                crate::log::warn("engine unreachable", json!({"engine": url, "trace_id": trace_id, "error": err.to_string()}));
                let mut t = s.0.lock().expect("router table lock");
                t.engines[e].down_until = Some(Instant::now() + DOWN_FOR);
                t.engines[e].unreachable = true;
                drop(t);
                skip = Some(e);
            }
        }
    }
    if overloaded {
        logged(None, StatusCode::TOO_MANY_REQUESTS);
        return (StatusCode::TOO_MANY_REQUESTS, [(axum::http::header::RETRY_AFTER, "1")], Json(json!({"error": {"message": "overloaded"}}))).into_response();
    }
    logged(None, StatusCode::SERVICE_UNAVAILABLE);
    (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": {"message": "no engine available"}}))).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(n: usize) -> Table {
        Table { engines: (0..n).map(|i| EngineState::new(&format!("e{i}"), false)).collect(), prefills: vec![], sessions: HashMap::new(), ttl: Duration::from_secs(60), placed: 0, moved: 0 }
    }

    #[test]
    fn agent_steps_without_a_header_share_a_session() {
        let step1 = json!({"model": "m", "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "go"}]});
        let step2 = json!({"model": "m", "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "go"}, {"role": "assistant", "content": "x"}]});
        let other = json!({"model": "m", "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "stop"}]});
        let key = |v: &serde_json::Value| session_from_body(v.to_string().as_bytes());
        assert!(key(&step1).is_some());
        assert_eq!(key(&step1), key(&step2));
        assert_ne!(key(&step1), key(&other));
        assert_eq!(session_from_body(b"{\"prompt\": \"hi\"}"), None);
    }

    #[test]
    fn sessions_stick_and_new_ones_spread() {
        let mut t = table(3);
        let a = t.place(Some("a"), None).unwrap().0;
        let b = t.place(Some("b"), None).unwrap().0;
        assert_ne!(a, b);
        assert_eq!(t.place(Some("a"), None), Some((a, None)));
        assert_eq!(t.engines[a].inflight, 2);
    }

    #[test]
    fn idle_engines_share_new_sessions() {
        let mut t = table(2);
        let a = t.place(Some("a"), None).unwrap().0;
        t.engines[a].inflight = 0;
        assert_ne!(t.place(Some("b"), None).unwrap().0, a);
    }

    #[test]
    fn a_down_engine_loses_its_sessions() {
        let mut t = table(2);
        let a = t.place(Some("a"), None).unwrap().0;
        t.engines[a].down_until = Some(Instant::now() + DOWN_FOR);
        t.engines[a].unreachable = true;
        let (b, from) = t.place(Some("a"), None).unwrap();
        assert_ne!(a, b);
        assert_eq!(from, None, "an unreachable engine serves no KV");
        assert_eq!(t.moved, 1);
        assert_eq!(t.place(Some("a"), None), Some((b, None)));
    }

    #[test]
    fn with_no_engine_up_the_one_down_longest_is_tried() {
        let mut t = table(2);
        t.engines[0].down_until = Some(Instant::now() + DOWN_FOR);
        t.engines[1].down_until = Some(Instant::now() + DOWN_FOR / 2);
        assert_eq!(t.place(None, None).unwrap().0, 1);
        assert_eq!(t.place(None, Some(1)).unwrap().0, 0);
    }

    #[test]
    fn sessions_moved_off_a_draining_engine_name_it() {
        let mut t = table(3);
        let a = t.place(Some("a"), None).unwrap().0;
        let c = t.place(Some("c"), None).unwrap().0;
        assert_ne!(a, c);
        t.engines[a].down_until = Some(Instant::now() + DOWN_FOR);
        let (b, from) = t.place(Some("a"), Some(a)).unwrap();
        assert_ne!(b, a);
        assert_eq!(from, Some(a));
        assert_eq!(t.place(Some("a"), None), Some((b, None)), "only the first request after the move");
        assert_eq!(t.place(Some("new"), None).unwrap().1, None, "a new session has no past KV");
    }

    #[test]
    fn sessions_moved_off_an_engine_dns_dropped_name_it() {
        let mut t = table(0);
        t.sync(&["d1".to_string(), "d2".to_string()]);
        let a = t.place(Some("a"), None).unwrap().0;
        t.engines[a].inflight = 0;
        let left: Vec<String> = t.engines.iter().filter(|e| e.url != t.engines[a].url).map(|e| e.url.clone()).collect();
        t.sync(&left);
        assert_eq!(t.place(Some("a"), None).unwrap().1, Some(a));
    }

    fn urls(v: &[&str]) -> Vec<String> {
        v.iter().map(|u| u.to_string()).collect()
    }

    #[test]
    fn dns_engines_join_leave_and_rejoin() {
        let mut t = table(1);
        t.sync(&urls(&["d1", "d2"]));
        assert_eq!(t.engines.len(), 3);
        let a = t.place(Some("a"), None).unwrap().0;
        let b = t.place(Some("b"), None).unwrap().0;
        let c = t.place(Some("c"), None).unwrap().0;
        assert_eq!([a, b, c].iter().collect::<std::collections::HashSet<_>>().len(), 3, "new engines take new sessions");
        let d1 = t.engines.iter().position(|e| e.url == "d1").unwrap();
        let on_d1 = ["a", "b", "c"].into_iter().find(|s| t.sessions[*s].0 == d1).unwrap();
        // d1 leaves: its session moves, and nothing new lands on it.
        t.sync(&urls(&["d2"]));
        assert!(t.engines[d1].gone);
        assert_ne!(t.place(Some(on_d1), None).map(|p| p.0), Some(d1));
        for s in ["x", "y", "z"] {
            assert_ne!(t.place(Some(s), None).map(|p| p.0), Some(d1));
        }
        // d1 comes back in the same slot and takes sessions again.
        t.sync(&urls(&["d1", "d2"]));
        assert!(!t.engines[d1].gone);
        assert_eq!(t.engines.len(), 3);
        for e in &mut t.engines {
            e.inflight = 0;
        }
        assert_eq!(t.place(Some("w"), None).map(|p| p.0), Some(d1));
    }

    #[test]
    fn engines_dns_needs_a_port() {
        assert!(name_port("insystem-engine:8000").is_ok());
        assert!(name_port("insystem-engine").is_err());
        assert!(name_port(":8000").is_err());
        assert!(name_port("http://insystem-engine:8000").is_err());
    }

    #[test]
    fn dns_leaves_static_engines_alone() {
        let mut t = table(1);
        t.sync(&urls(&["e0", "d1"]));
        assert_eq!(t.engines.len(), 2);
        t.sync(&[]);
        assert!(!t.engines[0].gone && t.engines[1].gone);
    }

    #[test]
    fn a_new_engine_reuses_an_unused_gone_slot() {
        let mut t = table(0);
        t.sync(&urls(&["d1"]));
        assert_eq!(t.place(Some("a"), None).map(|p| p.0), Some(0));
        // d1 has a request in flight, so d2 gets a new slot.
        t.sync(&urls(&["d2"]));
        assert_eq!(t.engines.len(), 2);
        // Session a still names d1, so d3 takes unused d2's slot, not d1's.
        t.engines[0].inflight = 0;
        t.sync(&urls(&["d3"]));
        assert_eq!((t.engines.len(), t.engines[0].url.as_str(), t.engines[1].url.as_str()), (2, "d1", "d3"));
        // Once a has moved, d1's slot is free.
        assert_eq!(t.place(Some("a"), None).map(|p| p.0), Some(1));
        t.sync(&urls(&["d4"]));
        assert_eq!((t.engines.len(), t.engines[0].url.as_str()), (2, "d4"));
    }
}
