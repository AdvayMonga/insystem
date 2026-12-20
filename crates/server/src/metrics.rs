//! Request metrics kept by the HTTP layer, and `/metrics` in the Prometheus text format with the
//! engine's own counters and gauges.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use insystem_core::engine::{STEP_BOUNDS, WAIT_BOUNDS};
use insystem_core::attnstats::{COVER_BOUNDS, COVER_MASS, DISTANCE_BOUNDS as ATTN_DISTANCE_BOUNDS};
use insystem_core::kvstats::DISTANCE_BOUNDS;
use insystem_kvkey::BlockHash;

use serde_json::{json, Value};

/// Upper bounds in seconds; latencies from a millisecond to minutes.
const LATENCY: &[f64] = &[0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 2.5, 5.0, 10.0, 20.0, 40.0, 80.0];
/// Seconds between a session's turns: tool calls, up to an hour.
const GAP: &[f64] = &[0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1800.0, 3600.0];
const TOKENS: &[f64] = &[16.0, 64.0, 256.0, 1024.0, 4096.0, 8192.0, 16384.0, 32768.0, 65536.0, 131072.0, 262144.0];
const RATIO: &[f64] = &[0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0];

/// Tokens per block when comparing a session's prompts.
const TURN_BLOCK: usize = 256;
/// An idle session counts as parked for this long after its last turn.
const PARKED_FOR: Duration = Duration::from_secs(300);
/// Sessions held before idle ones are dropped: first those past `PARKED_FOR`, then the oldest,
/// down to three quarters of this.
const MAX_SESSIONS: usize = 4096;

#[derive(Default)]
struct Histogram {
    counts: Vec<u64>,
    sum: f64,
    n: u64,
}

impl Histogram {
    fn observe(&mut self, bounds: &[f64], v: f64) {
        if self.counts.is_empty() {
            self.counts = vec![0; bounds.len()];
        }
        if let Some(i) = bounds.iter().position(|&b| v <= b) {
            self.counts[i] += 1;
        }
        self.sum += v;
        self.n += 1;
    }

    fn render(&self, out: &mut String, bounds: &[f64], name: &str, help: &str) {
        let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} histogram");
        let mut acc = 0;
        for (i, b) in bounds.iter().enumerate() {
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
    turn_gap: Histogram,
    uncached: Histogram,
    prefix_kept: Histogram,
    sessions: HashMap<String, Session>,
    prompt_tokens: u64,
    cached_tokens: u64,
    generation_tokens: u64,
    /// Finished requests by finish reason (`abort` when the client went away).
    finished: BTreeMap<String, u64>,
    /// Responses by path and status code.
    http: BTreeMap<(String, u16), u64>,
}

/// What a session's next turn is compared with.
struct Session {
    in_flight: usize,
    last_end: Option<Instant>,
    /// Block hashes of its last prompt, `TURN_BLOCK` tokens each.
    hashes: Vec<BlockHash>,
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
        counter("insystem_scheduled_tokens_total", "Input tokens computed by engine steps.", f("scheduled_tokens"));
        counter("insystem_prefill_tokens_total", "Input tokens computed in prompt chunks of more than one token.", f("prefill_tokens"));
        counter("insystem_sampled_tokens_total", "Tokens sampled by engine steps.", f("sampled_tokens"));
        counter("insystem_exec_seconds_total", "Time the engine waited on the executor.", f("exec_seconds"));
        counter("insystem_sched_seconds_total", "Time the engine spent scheduling.", f("sched_seconds"));
        let kv = |k: &str| stats.pointer(&format!("/kv_stats/{k}")).and_then(Value::as_f64).unwrap_or(0.0);
        counter("insystem_kv_recomputed_tokens_total", "Prompt tokens computed again whose blocks this engine had computed and given up.", kv("recomputed_tokens"));
        let _ = writeln!(out, "# HELP insystem_kv_store_loaded_blocks_total Block store entries loaded into the KV cache, by tier.\n# TYPE insystem_kv_store_loaded_blocks_total counter");
        let _ = writeln!(out, "insystem_kv_store_loaded_blocks_total{{medium=\"store\"}} {}\ninsystem_kv_store_loaded_blocks_total{{medium=\"disk\"}} {}", f("kv_store_loads"), f("kv_disk_loads"));
        let _ = writeln!(out, "# HELP insystem_kv_lookup_blocks_total Prompt blocks of admitted requests, by where they were found.\n# TYPE insystem_kv_lookup_blocks_total counter");
        for tier in ["device", "store", "disk", "miss"] {
            let _ = writeln!(out, "insystem_kv_lookup_blocks_total{{tier=\"{tier}\"}} {}", kv(&format!("lookup_{tier}")));
        }
        let _ = writeln!(out, "# HELP insystem_kv_evicted_blocks_total Cached blocks the KV cache gave up, by group.\n# TYPE insystem_kv_evicted_blocks_total counter");
        for (g, n) in stats.get("kv_evicted_blocks").and_then(Value::as_array).into_iter().flatten().enumerate() {
            let _ = writeln!(out, "insystem_kv_evicted_blocks_total{{group=\"{g}\"}} {}", n.as_f64().unwrap_or(0.0));
        }
        let _ = writeln!(out, "# HELP insystem_kv_store_evicted_blocks_total Block store entries dropped for room, by tier.\n# TYPE insystem_kv_store_evicted_blocks_total counter");
        let _ = writeln!(out, "insystem_kv_store_evicted_blocks_total{{medium=\"store\"}} {}\ninsystem_kv_store_evicted_blocks_total{{medium=\"disk\"}} {}", kv("store_evicted"), kv("disk_evicted"));
        engine_hist(&mut out, stats, "/kv_stats/reuse_distance", DISTANCE_BOUNDS, "insystem_kv_reuse_distance_evictions", "Blocks the KV cache gave up between giving a block up and a request asking for it again.", "");
        let _ = writeln!(out, "# HELP insystem_admission_stalls_total Scheduling passes that left requests waiting, by what stopped admission.\n# TYPE insystem_admission_stalls_total counter");
        for reason in ["kv", "budget", "seqs", "preempted"] {
            let n = stats.pointer(&format!("/admission_stalls/{reason}")).and_then(Value::as_f64).unwrap_or(0.0);
            let _ = writeln!(out, "insystem_admission_stalls_total{{reason=\"{reason}\"}} {n}");
        }
        engine_hist(&mut out, stats, "/queue_wait", WAIT_BOUNDS, "insystem_queue_wait_seconds", "From request arrival to its admission.", "");
        let _ = writeln!(out, "# HELP insystem_step_tokens Tokens computed per engine step, by phase (decode: one token per sequence; mixed: any prompt tokens).\n# TYPE insystem_step_tokens histogram");
        for phase in ["decode", "mixed"] {
            engine_hist(&mut out, stats, &format!("/step_tokens/{phase}"), STEP_BOUNDS, "insystem_step_tokens", "", &format!("phase=\"{phase}\""));
        }
        attention(&mut out, stats);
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
        gauge("insystem_kv_cached_blocks", "KV cache blocks holding a cached prefix, over all groups.", sum("kv_cached_blocks"));
        gauge("insystem_steps_in_flight", "Engine steps submitted and not yet returned.", f("inflight_steps"));
        gauge("insystem_kv_store_blocks", "Block store entries in memory.", f("kv_store_entries"));
        gauge("insystem_kv_disk_blocks", "Block store entries on disk.", f("kv_disk_entries"));
        gauge("insystem_kv_disk_usage_ratio", "Share of the disk tier's entries in use.", if f("kv_disk_capacity") > 0.0 { f("kv_disk_entries") / f("kv_disk_capacity") } else { 0.0 });
        gauge("insystem_plan_version", "Plans applied since start.", stats.pointer("/plan/version").and_then(Value::as_f64).unwrap_or(0.0));
        gauge("insystem_plan_speculative_tokens", "Draft tokens per step in the current plan.", stats.pointer("/plan/num_speculative_tokens").and_then(Value::as_f64).unwrap_or(0.0));
        gauge("insystem_plan_max_batched_tokens", "Tokens one step may compute in the current plan.", stats.pointer("/plan/max_num_batched_tokens").and_then(Value::as_f64).unwrap_or(0.0));
        let arr = |k: &str| stats.get(k).and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_f64).collect::<Vec<_>>()).unwrap_or_default();
        let _ = writeln!(out, "# HELP insystem_kv_group_usage_ratio Share of a KV group's blocks in use.\n# TYPE insystem_kv_group_usage_ratio gauge");
        for (g, (t, free)) in arr("kv_total_blocks").iter().zip(arr("kv_free_blocks")).enumerate() {
            let _ = writeln!(out, "insystem_kv_group_usage_ratio{{group=\"{g}\"}} {}", if *t > 0.0 { 1.0 - free / t } else { 0.0 });
        }
        let now = Instant::now();
        let active = m.sessions.values().filter(|s| s.in_flight > 0).count();
        let parked = m.sessions.values().filter(|s| s.in_flight == 0 && s.last_end.is_some_and(|t| now - t < PARKED_FOR)).count();
        let _ = writeln!(out, "# HELP insystem_sessions_active Sessions with a request in flight.\n# TYPE insystem_sessions_active gauge\ninsystem_sessions_active {active}");
        let _ = writeln!(out, "# HELP insystem_sessions_parked Sessions with nothing in flight whose last turn ended in the last {}s.\n# TYPE insystem_sessions_parked gauge\ninsystem_sessions_parked {parked}", PARKED_FOR.as_secs());
        m.ttft.render(&mut out, LATENCY, "insystem_time_to_first_token_seconds", "From request arrival to its first token.");
        m.itl.render(&mut out, LATENCY, "insystem_inter_token_latency_seconds", "Between consecutive output tokens.");
        m.e2e.render(&mut out, LATENCY, "insystem_request_latency_seconds", "From request arrival to its last token.");
        m.turn_gap.render(&mut out, GAP, "insystem_session_turn_gap_seconds", "From a session's last request finishing to its next arriving, with none in flight.");
        m.uncached.render(&mut out, TOKENS, "insystem_prompt_uncached_tokens", "Prompt tokens of a finished request found in no cache.");
        m.prefix_kept.render(&mut out, RATIO, "insystem_session_prefix_kept_ratio", "Share of a session's previous prompt its next one starts with (below 1 when the context was compacted or edited).");
        if let Some(model) = vllm_model {
            let aliases = vllm_names(&out, model);
            out.push_str(&aliases);
        }
        out
    }
}

/// Attention probes (`/stats` `attention`), by layer kind: probes, mass by distance from the
/// query (cumulative, as histogram buckets are), sink mass, and the share of blocks covering
/// each share of the mass.
fn attention(out: &mut String, stats: &Value) {
    if stats.get("attention").is_none_or(Value::is_null) {
        return;
    }
    let kinds = ["full", "window"];
    let get = |kind: &str, k: &str| stats.pointer(&format!("/attention/{kind}/{k}")).and_then(Value::as_f64).unwrap_or(0.0);
    let _ = writeln!(out, "# HELP insystem_attention_probes_total Attention probes: one query token in one layer, its mass averaged over heads.\n# TYPE insystem_attention_probes_total counter");
    for kind in kinds {
        let _ = writeln!(out, "insystem_attention_probes_total{{kind=\"{kind}\"}} {}", get(kind, "probes"));
    }
    let _ = writeln!(out, "# HELP insystem_attention_mass_within_distance_total Probed attention mass on blocks within `le` tokens of the query (over probes_total: the share).\n# TYPE insystem_attention_mass_within_distance_total counter");
    for kind in kinds {
        let mass: Vec<f64> = stats.pointer(&format!("/attention/{kind}/mass_by_distance")).and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_f64).collect()).unwrap_or_default();
        let mut acc = 0.0;
        for (i, b) in ATTN_DISTANCE_BOUNDS.iter().enumerate() {
            acc += mass.get(i).copied().unwrap_or(0.0);
            let _ = writeln!(out, "insystem_attention_mass_within_distance_total{{kind=\"{kind}\",le=\"{b}\"}} {acc}");
        }
        let _ = writeln!(out, "insystem_attention_mass_within_distance_total{{kind=\"{kind}\",le=\"+Inf\"}} {}", mass.iter().sum::<f64>());
    }
    let _ = writeln!(out, "# HELP insystem_attention_first_block_mass_total Probed attention mass on a sequence's first block.\n# TYPE insystem_attention_first_block_mass_total counter");
    for kind in kinds {
        let _ = writeln!(out, "insystem_attention_first_block_mass_total{{kind=\"{kind}\"}} {}", get(kind, "first_block_mass"));
    }
    let _ = writeln!(out, "# HELP insystem_attention_sink_logit_mass_total Probed attention mass on learned sink logits, outside every block.\n# TYPE insystem_attention_sink_logit_mass_total counter");
    for kind in kinds {
        let _ = writeln!(out, "insystem_attention_sink_logit_mass_total{{kind=\"{kind}\"}} {}", get(kind, "sink_logit_mass"));
    }
    let name = "insystem_attention_cover_ratio";
    let _ = writeln!(out, "# HELP {name} Share of a probe's attended blocks that holds `mass` of its attention.\n# TYPE {name} histogram");
    for kind in kinds {
        for (i, share) in COVER_MASS.iter().enumerate() {
            engine_hist(out, stats, &format!("/attention/{kind}/cover/{i}"), COVER_BOUNDS, name, "", &format!("kind=\"{kind}\",mass=\"{share}\""));
        }
    }
}

/// The lines of a histogram the engine keeps at `pointer` in `stats`, under `labels`; with
/// `help`, its HELP and TYPE lines too.
fn engine_hist(out: &mut String, stats: &Value, pointer: &str, bounds: &[f64], name: &str, help: &str, labels: &str) {
    if !help.is_empty() {
        let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} histogram");
    }
    let h = stats.pointer(pointer);
    let counts: Vec<u64> = h.and_then(|h| h.get("counts")).and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_u64).collect()).unwrap_or_default();
    let sep = if labels.is_empty() { "" } else { "," };
    let mut acc = 0;
    for (i, b) in bounds.iter().enumerate() {
        acc += counts.get(i).copied().unwrap_or(0);
        let _ = writeln!(out, "{name}_bucket{{{labels}{sep}le=\"{b}\"}} {acc}");
    }
    let total: u64 = counts.iter().sum();
    let sum = h.and_then(|h| h.get("sum")).and_then(Value::as_f64).unwrap_or(0.0);
    let braces = if labels.is_empty() { String::new() } else { format!("{{{labels}}}") };
    let _ = writeln!(out, "{name}_bucket{{{labels}{sep}le=\"+Inf\"}} {total}\n{name}_sum{braces} {sum}\n{name}_count{braces} {total}");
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
    /// Seconds since the session's last turn ended, and the share of that turn's prompt kept.
    gap: Option<f64>,
    kept: Option<f64>,
    done: bool,
}

impl Tracker {
    pub fn new(m: Arc<Metrics>, id: String, trace: Option<String>, session: Option<String>, prompt: &[u32]) -> Self {
        let now = Instant::now();
        m.1.fetch_add(1, Ordering::Relaxed);
        let (mut gap, mut kept) = (None, None);
        if let Some(name) = &session {
            let hashes = insystem_kvkey::block_hashes(insystem_kvkey::root("turns"), prompt, TURN_BLOCK);
            let mut i = m.0.lock().expect("metrics lock");
            if i.sessions.len() >= MAX_SESSIONS {
                i.sessions.retain(|_, s| s.in_flight > 0 || s.last_end.is_some_and(|t| now - t < PARKED_FOR));
                let mut idle: Vec<(Instant, String)> = i.sessions.iter().filter(|(_, s)| s.in_flight == 0).map(|(n, s)| (s.last_end.unwrap_or(now), n.clone())).collect();
                idle.sort_unstable();
                let excess = i.sessions.len().saturating_sub(MAX_SESSIONS * 3 / 4);
                for (_, n) in idle.into_iter().take(excess) {
                    i.sessions.remove(&n);
                }
            }
            let s = i.sessions.entry(name.clone()).or_insert(Session { in_flight: 0, last_end: None, hashes: Vec::new() });
            // A request beside one in flight (a subagent) is not the session's next turn.
            if s.in_flight == 0 {
                gap = s.last_end.map(|t| (now - t).as_secs_f64());
                if !s.hashes.is_empty() {
                    kept = Some(s.hashes.iter().zip(&hashes).take_while(|(a, b)| a == b).count() as f64 / s.hashes.len() as f64);
                }
                s.hashes = hashes;
            }
            s.in_flight += 1;
            if let Some(g) = gap {
                i.turn_gap.observe(GAP, g);
            }
            if let Some(k) = kept {
                i.prefix_kept.observe(RATIO, k);
            }
        }
        Self { m, id, trace, session, start: now, first: None, last: now, prompt: prompt.len(), cached: 0, out: 0, gap, kept, done: false }
    }

    /// `n` new tokens arrived, `cached` prompt tokens reported with them (by each choice once).
    pub fn tokens(&mut self, n: usize, cached: usize) {
        self.cached = self.cached.max(cached);
        if n == 0 {
            return;
        }
        let now = Instant::now();
        let mut m = self.m.0.lock().expect("metrics lock");
        if self.first.is_none() {
            let t = (now - self.start).as_secs_f64();
            self.first = Some(t);
            m.ttft.observe(LATENCY, t);
        } else {
            // Tokens arriving together (accepted drafts) share the gap.
            let gap = (now - self.last).as_secs_f64() / n as f64;
            for _ in 0..n {
                m.itl.observe(LATENCY, gap);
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
            m.e2e.observe(LATENCY, e2e);
            // Cached tokens come with the first token; without one the split is unknown.
            if self.first.is_some() {
                m.uncached.observe(TOKENS, self.prompt.saturating_sub(self.cached) as f64);
            }
            if let Some(s) = self.session.as_ref().and_then(|n| m.sessions.get_mut(n)) {
                s.in_flight -= 1;
                s.last_end = Some(Instant::now());
            }
            m.prompt_tokens += self.prompt as u64;
            m.cached_tokens += self.cached as u64;
            m.generation_tokens += self.out as u64;
            *m.finished.entry(reason.to_string()).or_default() += 1;
        }
        self.m.1.fetch_sub(1, Ordering::Relaxed);
        crate::log::info(
            "request",
            json!({"id": self.id, "trace_id": self.trace, "session": self.session, "finish": reason, "prompt_tokens": self.prompt, "cached_tokens": self.cached,
                   "completion_tokens": self.out, "ttft_s": self.first, "latency_s": e2e, "turn_gap_s": self.gap, "prefix_kept": self.kept}),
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

    /// A session's turns: the second extends the first, the third starts over (a compaction).
    #[test]
    fn session_turns_measure_gap_kept_prefix_and_uncached() {
        let m = Arc::new(Metrics::default());
        let turn = |prompt: &[u32], cached| {
            let mut t = Tracker::new(m.clone(), "r".into(), None, Some("s".into()), prompt);
            t.tokens(1, cached);
            t
        };
        let first: Vec<u32> = (0..512).collect();
        let t = turn(&first, 0);
        let text = m.render(&Value::Null, None);
        assert!(text.contains("insystem_sessions_active 1\n") && text.contains("insystem_sessions_parked 0\n"));
        drop(t);
        let second: Vec<u32> = (0..800).collect();
        drop(turn(&second, 512));
        drop(turn(&[7; 600], 0));
        // Not observed: a subagent request beside one in flight, and a request with no token.
        let main = turn(&[7; 600], 0);
        drop(turn(&[9; 600], 0));
        drop(main);
        drop(Tracker::new(m.clone(), "r".into(), None, None, &[1; 900]));
        // Two choices each report the same cached prefix.
        let mut two = Tracker::new(m.clone(), "r".into(), None, None, &[1; 900]);
        two.tokens(1, 800);
        two.tokens(1, 800);
        drop(two);
        let text = m.render(&Value::Null, None);
        for want in [
            "insystem_sessions_active 0",
            "insystem_sessions_parked 1",
            "insystem_session_turn_gap_seconds_count 3",
            "insystem_session_prefix_kept_ratio_bucket{le=\"0.1\"} 1",
            "insystem_session_prefix_kept_ratio_bucket{le=\"0.99\"} 1",
            "insystem_session_prefix_kept_ratio_bucket{le=\"1\"} 3",
            "insystem_session_prefix_kept_ratio_count 3",
            "insystem_prompt_uncached_tokens_bucket{le=\"64\"} 0",
            "insystem_prompt_uncached_tokens_bucket{le=\"256\"} 1",
            "insystem_prompt_uncached_tokens_bucket{le=\"1024\"} 6",
            "insystem_prompt_uncached_tokens_sum 2700",
            "insystem_prompt_uncached_tokens_count 6",
        ] {
            assert!(text.lines().any(|l| l == want), "{want} not in:\n{text}");
        }
    }

    /// Past the cap, the oldest idle sessions go, down to three quarters of it.
    #[test]
    fn sessions_past_the_cap_drop_the_oldest_idle() {
        let m = Arc::new(Metrics::default());
        let live = Tracker::new(m.clone(), "r".into(), None, Some("live".into()), &[1; 300]);
        for k in 0..MAX_SESSIONS {
            drop(Tracker::new(m.clone(), "r".into(), None, Some(k.to_string()), &[1; 300]));
        }
        {
            let held = &m.0.lock().unwrap().sessions;
            assert_eq!(held.len(), MAX_SESSIONS * 3 / 4 + 1);
            assert!(held.contains_key("live") && held.contains_key(&(MAX_SESSIONS - 1).to_string()) && !held.contains_key("0"));
        }
        drop(live);
    }

    #[test]
    fn scheduler_stats_render_stalls_wait_and_step_tokens() {
        let stats = json!({
            "admission_stalls": {"kv": 3, "budget": 1, "seqs": 0, "preempted": 2},
            "queue_wait": {"counts": [0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1], "sum": 100.005},
            "step_tokens": {"decode": {"counts": [0, 0, 0, 4], "sum": 32.0}, "mixed": {"counts": [], "sum": 0.0}},
        });
        let text = Metrics::default().render(&stats, None);
        for want in [
            "insystem_admission_stalls_total{reason=\"kv\"} 3",
            "insystem_admission_stalls_total{reason=\"preempted\"} 2",
            "insystem_queue_wait_seconds_bucket{le=\"0.0025\"} 2",
            "insystem_queue_wait_seconds_bucket{le=\"80\"} 2",
            "insystem_queue_wait_seconds_bucket{le=\"+Inf\"} 3",
            "insystem_queue_wait_seconds_count 3",
            "insystem_step_tokens_bucket{phase=\"decode\",le=\"8\"} 4",
            "insystem_step_tokens_count{phase=\"decode\"} 4",
            "insystem_step_tokens_count{phase=\"mixed\"} 0",
        ] {
            assert!(text.lines().any(|l| l == want), "{want} not in:\n{text}");
        }
        assert_eq!(text.matches("# TYPE insystem_step_tokens histogram").count(), 1);
    }

    #[test]
    fn attention_renders_by_kind_distance_and_cover() {
        let stats = json!({"attention": {
            "full": {"probes": 2, "mass_by_distance": [0.5, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.25], "first_block_mass": 0.75, "sink_logit_mass": 0.25,
                     "cover": [{"counts": [0, 1, 1], "sum": 0.03}, {"counts": [], "sum": 0.0}, {"counts": [], "sum": 0.0}]},
            "window": {"probes": 0, "mass_by_distance": [], "first_block_mass": 0.0, "cover": [{"counts": [], "sum": 0.0}, {"counts": [], "sum": 0.0}, {"counts": [], "sum": 0.0}]},
        }});
        let text = Metrics::default().render(&stats, None);
        for want in [
            "insystem_attention_probes_total{kind=\"full\"} 2",
            "insystem_attention_mass_within_distance_total{kind=\"full\",le=\"0\"} 0.5",
            "insystem_attention_mass_within_distance_total{kind=\"full\",le=\"16\"} 0.75",
            "insystem_attention_mass_within_distance_total{kind=\"full\",le=\"262144\"} 1.75",
            "insystem_attention_mass_within_distance_total{kind=\"full\",le=\"+Inf\"} 2",
            "insystem_attention_first_block_mass_total{kind=\"full\"} 0.75",
            "insystem_attention_sink_logit_mass_total{kind=\"full\"} 0.25",
            "insystem_attention_cover_ratio_bucket{kind=\"full\",mass=\"0.5\",le=\"0.02\"} 1",
            "insystem_attention_cover_ratio_count{kind=\"full\",mass=\"0.5\"} 2",
            "insystem_attention_cover_ratio_count{kind=\"window\",mass=\"0.99\"} 0",
            "insystem_attention_probes_total{kind=\"window\"} 0",
        ] {
            assert!(text.lines().any(|l| l == want), "{want} not in:\n{text}");
        }
        // An executor that doesn't probe renders no attention series.
        assert!(!Metrics::default().render(&json!({"attention": null}), None).contains("insystem_attention"));
    }

    #[test]
    fn kv_stats_render_by_tier_group_and_distance() {
        let stats = json!({
            "kv_stats": {"lookup_device": 5, "lookup_miss": 2, "recomputed_tokens": 8, "disk_evicted": 1, "reuse_distance": {"counts": [2, 1, 0, 3], "sum": 15.0}},
            "kv_evicted_blocks": [4, 6], "kv_total_blocks": [10, 10], "kv_free_blocks": [5, 10],
        });
        let text = Metrics::default().render(&stats, None);
        for want in [
            "insystem_kv_lookup_blocks_total{tier=\"device\"} 5",
            "insystem_kv_lookup_blocks_total{tier=\"store\"} 0",
            "insystem_kv_lookup_blocks_total{tier=\"miss\"} 2",
            "insystem_kv_recomputed_tokens_total 8",
            "insystem_kv_evicted_blocks_total{group=\"1\"} 6",
            "insystem_kv_store_evicted_blocks_total{medium=\"disk\"} 1",
            "insystem_kv_group_usage_ratio{group=\"0\"} 0.5",
            "insystem_kv_reuse_distance_evictions_bucket{le=\"2\"} 3",
            "insystem_kv_reuse_distance_evictions_bucket{le=\"4\"} 3",
            "insystem_kv_reuse_distance_evictions_bucket{le=\"+Inf\"} 6",
            "insystem_kv_reuse_distance_evictions_sum 15",
        ] {
            assert!(text.lines().any(|l| l == want), "{want} not in:\n{text}");
        }
    }

    #[test]
    fn vllm_names_carry_the_model_label() {
        let m = Metrics::default();
        {
            let mut i = m.0.lock().unwrap();
            i.ttft.observe(LATENCY, 0.02);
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
