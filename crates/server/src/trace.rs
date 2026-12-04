//! OpenTelemetry traces. With `--otlp-endpoint URL` each request gets a span (the router's and
//! the engine's), joined to the caller's trace by the W3C `traceparent` header and exported in
//! batches as OTLP/HTTP JSON to `URL/v1/traces`. A caller's trace marked unsampled is not
//! exported. A span is exported when it is dropped.

use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, RecvTimeoutError, SyncSender};
use std::sync::OnceLock;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::http::HeaderMap;
use serde_json::{json, Map, Value};

static EXPORT: OnceLock<SyncSender<Value>> = OnceLock::new();

/// Starts exporting spans of `service` to the collector at `endpoint` (e.g. `http://otel:4318`).
pub fn init(endpoint: &str, service: &str) -> anyhow::Result<()> {
    let url = format!("{}/v1/traces", endpoint.trim_end_matches('/'));
    let (tx, rx) = sync_channel(4096);
    let service = service.to_string();
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
    std::thread::Builder::new().name("otlp".into()).spawn(move || rt.block_on(export(rx, url, service)))?;
    EXPORT.set(tx).map_err(|_| anyhow::anyhow!("tracing started twice"))
}

async fn export(rx: Receiver<Value>, url: String, service: String) {
    let client = reqwest::Client::new();
    let mut failing = false;
    loop {
        let first = match rx.recv_timeout(Duration::from_secs(3600)) {
            Ok(s) => s,
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => return,
        };
        // Collect what arrives within a second, up to a batch.
        let mut spans = vec![first];
        let until = std::time::Instant::now() + Duration::from_secs(1);
        while spans.len() < 512 {
            match rx.recv_timeout(until.saturating_duration_since(std::time::Instant::now())) {
                Ok(s) => spans.push(s),
                Err(_) => break,
            }
        }
        let r = client.post(&url).header("content-type", "application/json").body(batch(&service, spans).to_string()).timeout(Duration::from_secs(10)).send().await;
        let ok = r.as_ref().is_ok_and(|r| r.status().is_success());
        // Log a failing collector once, and when it recovers.
        if ok == failing {
            failing = !ok;
            let detail = r.map(|r| r.status().to_string()).unwrap_or_else(|e| e.to_string());
            if failing {
                crate::log::warn("trace export failing; spans are dropped", json!({"url": url, "error": detail}));
            } else {
                crate::log::info("trace export recovered", json!({"url": url}));
            }
        }
    }
}

fn batch(service: &str, spans: Vec<Value>) -> Value {
    json!({"resourceSpans": [{
        "resource": {"attributes": [attr("service.name", &json!(service))]},
        "scopeSpans": [{"scope": {"name": "insystem", "version": env!("CARGO_PKG_VERSION")}, "spans": spans}],
    }]})
}

fn attr(k: &str, v: &Value) -> Value {
    let value = match v {
        Value::Bool(b) => json!({"boolValue": b}),
        Value::Number(n) if n.is_i64() || n.is_u64() => json!({"intValue": n.to_string()}),
        Value::Number(n) => json!({"doubleValue": n}),
        Value::String(s) => json!({"stringValue": s}),
        other => json!({"stringValue": other.to_string()}),
    };
    json!({"key": k, "value": value})
}

fn random_u64() -> u64 {
    static N: AtomicU64 = AtomicU64::new(0);
    let mut h = RandomState::new().build_hasher();
    h.write_u64(N.fetch_add(1, Ordering::Relaxed));
    h.write_u128(SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos()));
    h.finish()
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn unhex<const N: usize>(s: &str) -> Option<[u8; N]> {
    if s.len() != 2 * N {
        return None;
    }
    let mut out = [0u8; N];
    for (i, o) in out.iter_mut().enumerate() {
        *o = u8::from_str_radix(s.get(2 * i..2 * i + 2)?, 16).ok()?;
    }
    Some(out)
}

/// A `traceparent` header's trace, parent span and whether it is sampled.
fn parse(tp: &str) -> Option<([u8; 16], [u8; 8], bool)> {
    let mut it = tp.trim().split('-');
    let (ver, trace, span, flags) = (it.next()?, it.next()?, it.next()?, it.next()?);
    if ver != "00" || it.next().is_some() {
        return None;
    }
    let (trace, span, flags) = (unhex::<16>(trace)?, unhex::<8>(span)?, unhex::<1>(flags)?);
    if trace == [0; 16] || span == [0; 8] {
        return None;
    }
    Some((trace, span, flags[0] & 1 == 1))
}

fn now_ns() -> String {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos()).to_string()
}

pub struct Span {
    trace: [u8; 16],
    id: [u8; 8],
    parent: Option<[u8; 8]>,
    name: &'static str,
    /// 2 = server, 3 = client.
    kind: u8,
    start: String,
    attrs: Map<String, Value>,
    events: Vec<Value>,
    error: Option<String>,
}

impl Span {
    /// A span named `name` under the caller's `traceparent` in `headers`, or a new trace; none
    /// when spans are not exported or the caller's trace is unsampled.
    pub fn start(name: &'static str, headers: &HeaderMap) -> Option<Span> {
        EXPORT.get()?;
        Self::under(name, headers.get("traceparent").and_then(|v| v.to_str().ok()))
    }

    fn under(name: &'static str, traceparent: Option<&str>) -> Option<Span> {
        let (trace, parent) = match traceparent.and_then(parse) {
            Some((_, _, false)) => return None,
            Some((t, p, true)) => (t, Some(p)),
            None => {
                let mut t = [0u8; 16];
                t[..8].copy_from_slice(&random_u64().to_be_bytes());
                t[8..].copy_from_slice(&random_u64().to_be_bytes());
                (t, None)
            }
        };
        Some(Span { trace, id: random_u64().max(1).to_be_bytes(), parent, name, kind: 2, start: now_ns(), attrs: Map::new(), events: Vec::new(), error: None })
    }

    /// The `traceparent` that makes a callee's span a child of this one.
    pub fn traceparent(&self) -> String {
        format!("00-{}-{}-01", hex(&self.trace), hex(&self.id))
    }

    pub fn set(&mut self, k: &str, v: impl Into<Value>) {
        self.attrs.insert(k.into(), v.into());
    }

    pub fn event(&mut self, name: &str) {
        self.events.push(json!({"timeUnixNano": now_ns(), "name": name}));
    }

    pub fn fail(&mut self, msg: impl ToString) {
        self.error = Some(msg.to_string());
    }

    fn to_json(&self) -> Value {
        let mut s = json!({
            "traceId": hex(&self.trace), "spanId": hex(&self.id), "name": self.name, "kind": self.kind,
            "startTimeUnixNano": self.start, "endTimeUnixNano": now_ns(),
            "attributes": self.attrs.iter().map(|(k, v)| attr(k, v)).collect::<Vec<_>>(), "events": self.events,
            "status": match &self.error { Some(m) => json!({"code": 2, "message": m}), None => json!({"code": 1}) },
        });
        if let Some(p) = self.parent {
            s["parentSpanId"] = hex(&p).into();
        }
        s
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        if let Some(tx) = EXPORT.get() {
            // A full queue (a collector far behind) drops the span.
            let _ = tx.try_send(self.to_json());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joins_the_callers_trace() {
        let tp = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";
        let mut s = Span::under("x", Some(tp)).unwrap();
        assert!(s.traceparent().starts_with("00-4bf92f3577b34da6a3ce929d0e0e4736-"));
        assert_ne!(s.traceparent(), tp);
        s.set("gen_ai.usage.input_tokens", 12);
        s.set("insystem.ttft_s", 0.5);
        s.fail("timeout");
        let j = s.to_json();
        assert_eq!(j["parentSpanId"], "00f067aa0ba902b7");
        assert_eq!(j["attributes"][0], json!({"key": "gen_ai.usage.input_tokens", "value": {"intValue": "12"}}));
        assert_eq!(j["attributes"][1]["value"], json!({"doubleValue": 0.5}));
        assert_eq!(j["status"]["code"], 2);
        assert!(Span::under("x", Some("00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-00")).is_none(), "unsampled");
        let fresh = Span::under("x", Some("garbage")).unwrap();
        assert!(fresh.parent.is_none() && fresh.trace != [0; 16]);
        assert!(parse("00-00000000000000000000000000000000-00f067aa0ba902b7-01").is_none());
    }
}
