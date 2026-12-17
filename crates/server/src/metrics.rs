//! Request metrics kept by the HTTP layer, and `/metrics` in the Prometheus text format with the
//! engine's own counters and gauges.

use std::collections::BTreeMap;
use std::fmt::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde_json::{json, Value};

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

    /// Prometheus text for these metrics and the engine's `stats` (the `/stats` object); with
    /// `vllm_model`, also under vLLM's names for that model.
    pub fn render(&self, stats: &Value, vllm_model: Option<&str>) -> String {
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
        let _ = writeln!(out, "# HELP insystem_kv_store_loaded_blocks_total Block store entries loaded into the KV cache, by tier.\n# TYPE insystem_kv_store_loaded_blocks_total counter");
        let _ = writeln!(out, "insystem_kv_store_loaded_blocks_total{{medium=\"store\"}} {}\ninsystem_kv_store_loaded_blocks_total{{medium=\"disk\"}} {}", f("kv_store_loads"), f("kv_disk_loads"));
        let _ = writeln!(out, "# HELP insystem_requests_finished_total Requests finished, by reason.\n# TYPE insystem_requests_finished_total counter");
        for (reason, n) in &m.finished {
            let _ = writeln!(out, "insystem_requests_finished_total{{reason=\"{reason}\"}} {n}");
        }
        let _ = writeln!(out, "# HELP insystem_http_responses_total Responses, by path and status.\n# TYPE insystem_http_responses_total counter");
        for ((path, code), n) in &m.http {
            let _ = writeln!(out, "insystem_http_responses_total{{path=\"{path}\",code=\"{code}\"}} {n}");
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
        gauge("insystem_kv_store_blocks", "Block store entries in memory.", f("kv_store_entries"));
        gauge("insystem_kv_disk_blocks", "Block store entries on disk.", f("kv_disk_entries"));
        gauge("insystem_kv_disk_usage_ratio", "Share of the disk tier's entries in use.", if f("kv_disk_capacity") > 0.0 { f("kv_disk_entries") / f("kv_disk_capacity") } else { 0.0 });
        gauge("insystem_plan_version", "Plans applied since start.", stats.pointer("/plan/version").and_then(Value::as_f64).unwrap_or(0.0));
        gauge("insystem_plan_speculative_tokens", "Draft tokens per step in the current plan.", stats.pointer("/plan/num_speculative_tokens").and_then(Value::as_f64).unwrap_or(0.0));
        m.ttft.render(&mut out, "insystem_time_to_first_token_seconds", "From request arrival to its first token.");
        m.itl.render(&mut out, "insystem_inter_token_latency_seconds", "Between consecutive output tokens.");
        m.e2e.render(&mut out, "insystem_request_latency_seconds", "From request arrival to its last token.");
        if let Some(model) = vllm_model {
            let aliases = vllm_names(&out, model);
            out.push_str(&aliases);
        }
        out
    }
}

/// insystem metrics and the vLLM names that report the same thing (old and new where vLLM
/// renamed one).
const VLLM: &[(&str, &[&str])] = &[
    ("insystem_time_to_first_token_seconds", &["vllm:time_to_first_token_seconds"]),
    ("insystem_inter_token_latency_seconds", &["vllm:inter_token_latency_seconds", "vllm:time_per_output_token_seconds"]),
    ("insystem_request_latency_seconds", &["vllm:e2e_request_latency_seconds"]),
    ("insystem_prompt_tokens_total", &["vllm:prompt_tokens_total", "vllm:prefix_cache_queries_total"]),
    ("insystem_prompt_tokens_cached_total", &["vllm:prefix_cache_hits_total"]),
    ("insystem_generation_tokens_total", &["vllm:generation_tokens_total"]),
    ("insystem_requests_running", &["vllm:num_requests_running"]),
    ("insystem_requests_waiting", &["vllm:num_requests_waiting"]),
    ("insystem_requests_finished_total", &["vllm:request_success_total"]),
    ("insystem_preemptions_total", &["vllm:num_preemptions_total"]),
    ("insystem_kv_cache_usage_ratio", &["vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"]),
];

/// The lines of `text` for metrics vLLM also has, under its names and with its `model_name`
/// and `engine` labels.
fn vllm_names(text: &str, model: &str) -> String {
    let mut out = String::new();
    for (ours, name) in VLLM.iter().flat_map(|(ours, theirs)| theirs.iter().map(move |t| (ours, t))) {
        for line in text.lines() {
            let sample = line.strip_prefix("# HELP ").or_else(|| line.strip_prefix("# TYPE ")).unwrap_or(line);
            let Some(rest) = sample.strip_prefix(ours) else { continue };
            let suffix = ["_bucket", "_sum", "_count", ""].iter().find(|s| rest.strip_prefix(**s).is_some_and(|r| r.starts_with([' ', '{']))).copied();
            let Some(suffix) = suffix else { continue };
            let rest = &rest[suffix.len()..];
            let _ = match (line.starts_with('#'), rest.strip_prefix('{')) {
                (true, _) => writeln!(out, "{}{name}{suffix}{rest}", &line[..7]),
                (false, Some(labels)) => writeln!(out, "{name}{suffix}{{model_name=\"{model}\",engine=\"0\",{}", labels.replace("reason=", "finished_reason=")),
                (false, None) => writeln!(out, "{name}{suffix}{{model_name=\"{model}\",engine=\"0\"}}{rest}"),
            };
        }
    }
    out
}

/// One request's timing: fed each output as it arrives, recorded and logged when it ends. A
/// request dropped before its end (its client went away) is recorded as `abort`.
pub struct Tracker {
    m: Arc<Metrics>,
    id: String,
    trace: Option<String>,
    session: Option<String>,
    start: Instant,
    first: Option<f64>,
    last: Instant,
    prompt: usize,
    cached: usize,
    out: usize,
    done: bool,
}

impl Tracker {
    pub fn new(m: Arc<Metrics>, id: String, trace: Option<String>, session: Option<String>, prompt: usize) -> Self {
        let now = Instant::now();
        m.1.fetch_add(1, Ordering::Relaxed);
        Self { m, id, trace, session, start: now, first: None, last: now, prompt, cached: 0, out: 0, done: false }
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
        } else {
            // Tokens arriving together (accepted drafts) share the gap.
            let gap = (now - self.last).as_secs_f64() / n as f64;
            for _ in 0..n {
                m.itl.observe(gap);
            }
        }
        self.last = now;
        self.out += n;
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
        }
        self.m.1.fetch_sub(1, Ordering::Relaxed);
        crate::log::info(
            "request",
            json!({"id": self.id, "trace_id": self.trace, "session": self.session, "finish": reason, "prompt_tokens": self.prompt, "cached_tokens": self.cached,
                   "completion_tokens": self.out, "ttft_s": self.first, "latency_s": e2e}),
        );
    }
}

impl Drop for Tracker {
    fn drop(&mut self) {
        self.finish("abort");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vllm_names_carry_the_model_label() {
        let m = Metrics::default();
        {
            let mut i = m.0.lock().unwrap();
            i.ttft.observe(0.02);
            i.prompt_tokens = 3;
            i.finished.insert("stop".into(), 1);
        }
        let text = m.render(&json!({"running": 2}), Some("m"));
        for want in [
            "# TYPE vllm:time_to_first_token_seconds histogram",
            "vllm:time_to_first_token_seconds_bucket{model_name=\"m\",engine=\"0\",le=\"0.025\"} 1",
            "vllm:time_to_first_token_seconds_count{model_name=\"m\",engine=\"0\"} 1",
            "vllm:prompt_tokens_total{model_name=\"m\",engine=\"0\"} 3",
            "vllm:request_success_total{model_name=\"m\",engine=\"0\",finished_reason=\"stop\"} 1",
            "vllm:num_requests_running{model_name=\"m\",engine=\"0\"} 2",
        ] {
            assert!(text.lines().any(|l| l == want), "{want} not in:\n{text}");
        }
        // Each vLLM name's lines are together, as the text format requires.
        let families: Vec<&str> = text.lines().filter_map(|l| l.strip_prefix("# TYPE vllm:")).collect();
        let mut seen = families.clone();
        seen.dedup();
        assert_eq!(families.len(), seen.len());
        let at = |n: &str| text.lines().position(|l| l.starts_with(n)).unwrap();
        assert!(at("vllm:inter_token_latency_seconds_count") < at("# HELP vllm:time_per_output_token_seconds"));
        assert!(!m.render(&Value::Null, None).contains("vllm:"));
        assert!(!text.contains("vllm:prompt_tokens_cached"));
    }
}
