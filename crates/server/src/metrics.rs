//! Request metrics kept by the HTTP layer, and `/metrics` in the Prometheus text format with the
//! engine's own counters and gauges.

use std::collections::BTreeMap;
use std::fmt::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde_json::{json, Value};

use axum::http::HeaderMap;

use crate::tenants::Grant;
use crate::trace::Span;

/// Upper bounds in seconds; latencies from a millisecond to minutes.
const LATENCY: &[f64] = &[0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 2.5, 5.0, 10.0, 20.0, 40.0, 80.0];

#[derive(Default)]
struct Histogram {
    counts: Vec<u64>,
    sum: f64,
    n: u64,
}

impl Histogram {
    fn observe(&mut self, v: f64) {
        if self.counts.is_empty() {
            self.counts = vec![0; LATENCY.len()];
        }
        if let Some(i) = LATENCY.iter().position(|&b| v <= b) {
            self.counts[i] += 1;
        }
        self.sum += v;
        self.n += 1;
    }

    fn render(&self, out: &mut String, name: &str, help: &str) {
        let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} histogram");
        let mut acc = 0;
        for (i, b) in LATENCY.iter().enumerate() {
            acc += self.counts.get(i).copied().unwrap_or(0);
            let _ = writeln!(out, "{name}_bucket{{le=\"{b}\"}} {acc}");
        }
        let _ = writeln!(out, "{name}_bucket{{le=\"+Inf\"}} {}\n{name}_sum {}\n{name}_count {}", self.n, self.sum, self.n);
    }
}

#[derive(Default)]
struct Inner {
    ttft: Histogram,
    itl: Histogram,
    e2e: Histogram,
    prompt_tokens: u64,
    cached_tokens: u64,
    generation_tokens: u64,
    /// Finished requests by finish reason (`abort` when the client went away).
    finished: BTreeMap<String, u64>,
    /// Responses by path and status code.
    http: BTreeMap<(String, u16), u64>,
    /// By tenant: finished requests, prompt tokens, generated tokens.
    tenants: BTreeMap<String, [u64; 3]>,
    /// Requests refused by tenant and limit.
    rejected: BTreeMap<(String, String), u64>,
}

#[derive(Default)]
pub struct Metrics(Mutex<Inner>, AtomicUsize);

impl Metrics {
    /// Requests started and not yet finished.
    pub fn in_flight(&self) -> usize {
        self.1.load(Ordering::Relaxed)
    }

    pub fn http(&self, path: &str, status: u16) {
        *self.0.lock().expect("metrics lock").http.entry((path.to_string(), status)).or_default() += 1;
    }

    pub fn rejected(&self, tenant: &str, reason: &str) {
        *self.0.lock().expect("metrics lock").rejected.entry((tenant.to_string(), reason.to_string())).or_default() += 1;
    }

    /// Prometheus text for these metrics and the engine's `stats` (the `/stats` object).
    pub fn render(&self, stats: &Value) -> String {
        let m = self.0.lock().expect("metrics lock");
        let mut out = String::new();
        let mut counter = |name: &str, help: &str, v: f64| {
            let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} counter\n{name} {v}");
        };
        counter("insystem_prompt_tokens_total", "Prompt tokens of finished requests.", m.prompt_tokens as f64);
        counter("insystem_prompt_tokens_cached_total", "Prompt tokens of finished requests found in the prefix cache.", m.cached_tokens as f64);
        counter("insystem_generation_tokens_total", "Tokens generated for finished requests.", m.generation_tokens as f64);
        let f = |k: &str| stats.get(k).and_then(Value::as_f64).unwrap_or(0.0);
        counter("insystem_steps_total", "Engine steps run.", f("steps"));
        counter("insystem_preemptions_total", "Sequences preempted for KV room.", f("preemptions"));
        counter("insystem_spec_draft_tokens_total", "Draft tokens proposed.", f("spec_proposed"));
        counter("insystem_spec_accepted_tokens_total", "Draft tokens accepted.", f("spec_accepted"));
        let _ = writeln!(out, "# HELP insystem_requests_finished_total Requests finished, by reason.\n# TYPE insystem_requests_finished_total counter");
        for (reason, n) in &m.finished {
            let _ = writeln!(out, "insystem_requests_finished_total{{reason=\"{reason}\"}} {n}");
        }
        let _ = writeln!(out, "# HELP insystem_http_responses_total Responses, by path and status.\n# TYPE insystem_http_responses_total counter");
        for ((path, code), n) in &m.http {
            let _ = writeln!(out, "insystem_http_responses_total{{path=\"{path}\",code=\"{code}\"}} {n}");
        }
        let _ = writeln!(out, "# HELP insystem_tenant_requests_total Finished requests, by tenant.\n# TYPE insystem_tenant_requests_total counter");
        for (t, c) in &m.tenants {
            let _ = writeln!(out, "insystem_tenant_requests_total{{tenant=\"{t}\"}} {}", c[0]);
        }
        let _ = writeln!(out, "# HELP insystem_tenant_tokens_total Tokens of finished requests, by tenant and kind.\n# TYPE insystem_tenant_tokens_total counter");
        for (t, c) in &m.tenants {
            let _ = writeln!(out, "insystem_tenant_tokens_total{{tenant=\"{t}\",kind=\"prompt\"}} {}\ninsystem_tenant_tokens_total{{tenant=\"{t}\",kind=\"generation\"}} {}", c[1], c[2]);
        }
        let _ = writeln!(out, "# HELP insystem_tenant_rejected_total Requests refused by a tenant's limits, by tenant and limit.\n# TYPE insystem_tenant_rejected_total counter");
        for ((t, r), n) in &m.rejected {
            let _ = writeln!(out, "insystem_tenant_rejected_total{{tenant=\"{t}\",limit=\"{r}\"}} {n}");
        }
        let mut gauge = |name: &str, help: &str, v: f64| {
            let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} gauge\n{name} {v}");
        };
        gauge("insystem_requests_in_flight", "Requests the server holds: queued, running or being answered.", self.in_flight() as f64);
        gauge("insystem_requests_running", "Requests being computed.", f("running"));
        gauge("insystem_requests_waiting", "Requests queued for admission.", f("waiting"));
        let sum = |k: &str| stats.get(k).and_then(Value::as_array).map_or(0.0, |a| a.iter().filter_map(Value::as_f64).sum());
        let total = sum("kv_total_blocks");
        gauge("insystem_kv_cache_usage_ratio", "Share of KV cache blocks in use, over all groups.", if total > 0.0 { 1.0 - sum("kv_free_blocks") / total } else { 0.0 });
        gauge("insystem_plan_version", "Plans applied since start.", stats.pointer("/plan/version").and_then(Value::as_f64).unwrap_or(0.0));
        gauge("insystem_plan_speculative_tokens", "Draft tokens per step in the current plan.", stats.pointer("/plan/num_speculative_tokens").and_then(Value::as_f64).unwrap_or(0.0));
        m.ttft.render(&mut out, "insystem_time_to_first_token_seconds", "From request arrival to its first token.");
        m.itl.render(&mut out, "insystem_inter_token_latency_seconds", "Between consecutive output tokens.");
        m.e2e.render(&mut out, "insystem_request_latency_seconds", "From request arrival to its last token.");
        out
    }
}

/// Who a request is from: the session it names, its tenant's grant, and its trace span.
pub struct Origin {
    pub session: Option<String>,
    pub grant: Option<Arc<Grant>>,
    pub span: Option<Span>,
}

impl Origin {
    pub fn of(headers: &HeaderMap, grant: Option<Arc<Grant>>) -> Self {
        Self { session: crate::router::session_of(headers), grant, span: Span::start("insystem.request", headers) }
    }

    /// The scheduling priority of the request's tenant.
    pub fn priority(&self) -> i32 {
        self.grant.as_ref().map_or(0, |g| g.0.priority)
    }
}

/// One request's timing: fed each output as it arrives, recorded and logged when it ends. A
/// request dropped before its end (its client went away) is recorded as `abort`.
pub struct Tracker {
    m: Arc<Metrics>,
    id: String,
    session: Option<String>,
    start: Instant,
    first: Option<f64>,
    last: Instant,
    prompt: usize,
    cached: usize,
    out: usize,
    done: bool,
    grant: Option<Arc<Grant>>,
    span: Option<Span>,
}

impl Tracker {
    /// A request of `prompt` tokens; its tokens are charged to its tenant, whose grant it holds
    /// until it is dropped, and its span ends when it finishes.
    pub fn new(m: Arc<Metrics>, id: String, prompt: usize, origin: Origin) -> Self {
        let Origin { session, grant, span } = origin;
        let now = Instant::now();
        m.1.fetch_add(1, Ordering::Relaxed);
        if let Some(g) = &grant {
            g.charge(prompt);
        }
        Self { m, id, session, start: now, first: None, last: now, prompt, cached: 0, out: 0, done: false, grant, span }
    }

    /// `n` new tokens arrived, `cached` prompt tokens reported with them.
    pub fn tokens(&mut self, n: usize, cached: usize) {
        self.cached += cached;
        if n == 0 {
            return;
        }
        let now = Instant::now();
        let mut m = self.m.0.lock().expect("metrics lock");
        if self.first.is_none() {
            let t = (now - self.start).as_secs_f64();
            self.first = Some(t);
            m.ttft.observe(t);
            if let Some(s) = &mut self.span {
                s.event("first_token");
            }
        } else {
            // Tokens arriving together (accepted drafts) share the gap.
            let gap = (now - self.last).as_secs_f64() / n as f64;
            for _ in 0..n {
                m.itl.observe(gap);
            }
        }
        self.last = now;
        self.out += n;
        if let Some(g) = &self.grant {
            g.charge(n);
        }
    }

    pub fn finish(&mut self, reason: &str) {
        if std::mem::replace(&mut self.done, true) {
            return;
        }
        let e2e = self.start.elapsed().as_secs_f64();
        {
            let mut m = self.m.0.lock().expect("metrics lock");
            m.e2e.observe(e2e);
            m.prompt_tokens += self.prompt as u64;
            m.cached_tokens += self.cached as u64;
            m.generation_tokens += self.out as u64;
            *m.finished.entry(reason.to_string()).or_default() += 1;
            if let Some(g) = &self.grant {
                let c = m.tenants.entry(g.0.name.clone()).or_default();
                c[0] += 1;
                c[1] += self.prompt as u64;
                c[2] += self.out as u64;
            }
        }
        self.m.1.fetch_sub(1, Ordering::Relaxed);
        if let Some(mut s) = self.span.take() {
            s.set("insystem.request_id", self.id.as_str());
            if let Some(v) = &self.session {
                s.set("insystem.session", v.as_str());
            }
            if let Some(g) = &self.grant {
                s.set("insystem.tenant", g.0.name.as_str());
            }
            s.set("gen_ai.usage.input_tokens", self.prompt);
            s.set("gen_ai.usage.output_tokens", self.out);
            s.set("insystem.cached_tokens", self.cached);
            s.set("insystem.finish_reason", reason);
            if let Some(t) = self.first {
                s.set("insystem.ttft_s", t);
            }
            if reason == "timeout" {
                s.fail("request timed out");
            }
        }
        crate::log::info(
            "request",
            json!({"id": self.id, "session": self.session, "tenant": self.grant.as_ref().map(|g| &g.0.name), "finish": reason, "prompt_tokens": self.prompt, "cached_tokens": self.cached,
                   "completion_tokens": self.out, "ttft_s": self.first, "latency_s": e2e}),
        );
    }
}

impl Drop for Tracker {
    fn drop(&mut self) {
        self.finish("abort");
    }
}
