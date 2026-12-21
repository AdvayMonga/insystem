//! `bench --requests`: real requests through the real engine, with GPU time per step and per op
//! measured inside those steps.
//!
//! Requests are JSON lines in the Whetstone corpus format: `messages` (a chat), or `prompt` (one
//! user message), and `expected_output_tokens` or `max_tokens` as the answer length. Each prompt
//! is rendered with the model's chat template. `--concurrency` requests run at once, and each
//! one that finishes is replaced by the next. Every answer runs to its length (`ignore_eos`).
//!
//! On CUDA it refuses to run while another process computes on the GPU. With `--ab` it compares
//! two plans on the same steps (see [`insystem_core::ab_summary`]).

use std::io::{BufRead, Write};
use std::path::Path;
use std::time::Instant;

use insystem_core::{Request, SamplingParams};
use serde_json::{json, Value};

use crate::bench::BenchArgs;
use crate::{build_engine, http, text, DeviceKind};

/// The prompt tokens and answer length of one corpus line.
fn request(codec: &text::TextCodec, line: &Value, max_out: usize) -> anyhow::Result<(Vec<u32>, usize)> {
    let messages = match line.get("messages") {
        Some(m) => m.clone(),
        None => {
            let p = line.get("prompt").and_then(Value::as_str).ok_or_else(|| anyhow::anyhow!("a request with neither messages nor prompt"))?;
            json!([{"role": "user", "content": p}])
        }
    };
    let text = http::render_chat(codec, &json!({"messages": messages})).map_err(anyhow::Error::msg)?;
    let out = ["expected_output_tokens", "max_tokens"].iter().find_map(|k| line.get(*k).and_then(Value::as_u64)).unwrap_or(max_out as u64);
    Ok((codec.encode(&text)?, (out as usize).clamp(1, max_out)))
}

/// Fails when another process computes on the GPU.
fn gpu_is_ours() -> anyhow::Result<()> {
    let out = std::process::Command::new("nvidia-smi").args(["--query-compute-apps=pid,process_name", "--format=csv,noheader"]).output()?;
    anyhow::ensure!(out.status.success(), "nvidia-smi failed: {}", String::from_utf8_lossy(&out.stderr).trim());
    let others = String::from_utf8_lossy(&out.stdout).trim().replace('\n', "; ");
    anyhow::ensure!(others.is_empty(), "another process computes on the GPU ({others}): nothing is timed beside it");
    Ok(())
}

pub fn run(mut a: BenchArgs, requests: &Path) -> anyhow::Result<()> {
    a.engine.profile = true;
    if a.engine.device == DeviceKind::Cuda {
        gpu_is_ours()?;
    }
    if a.ab {
        anyhow::ensure!(a.engine.device == DeviceKind::Cuda, "--ab compares plans on --device cuda");
        a.engine.ab_base_kernels = a.base_kernels.clone().or_else(|| a.engine.kernels.clone());
    }
    let codec = text::TextCodec::load(&a.engine.model)?;
    let mut eng = build_engine(&a.engine, false)?;
    let room = eng.sched.cfg.max_model_len;

    let mut fit = Vec::new();
    let mut skipped = 0usize;
    for line in std::io::BufReader::new(std::fs::File::open(requests)?).lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        if a.limit > 0 && fit.len() == a.limit {
            break;
        }
        let (prompt, out) = request(&codec, &serde_json::from_str(&line)?, a.max_output_tokens)?;
        if prompt.len() + out > room {
            skipped += 1;
            continue;
        }
        fit.push((prompt, out));
    }
    // A limit above the corpus serves the corpus again, each pass under its own cache salt.
    let n = if fit.is_empty() { 0 } else { a.limit.max(fit.len()) };
    let mut queue: std::collections::VecDeque<Request> = (0..n)
        .map(|i| {
            let (prompt, out) = fit[i % fit.len()].clone();
            let cache_salt = (i >= fit.len()).then(|| format!("pass {}", i / fit.len()));
            Request { id: i as u64 + 1, prompt, cache_salt, constraint: None, params: SamplingParams { max_tokens: out as u32, ignore_eos: true, temperature: 0.0, ..Default::default() } }
        })
        .collect();
    anyhow::ensure!(!queue.is_empty(), "no request fits in {room} positions");
    let n_req = queue.len();
    let n_in: usize = queue.iter().map(|r| r.prompt.len()).sum();

    // Warm up: one short request, so first-touch costs are not measured.
    eng.add_request(Request { id: u64::MAX, prompt: vec![1, 2, 3, 4], cache_salt: None, constraint: None, params: SamplingParams { max_tokens: 2, ignore_eos: true, ..Default::default() } })?;
    while eng.has_work() {
        eng.step()?;
    }
    eng.stats = Default::default();
    if let Some(p) = eng.exec.profile() {
        *p = Default::default();
    }
    eng.sched.kv.reset_prefix_cache();

    let t0 = Instant::now();
    for _ in 0..a.concurrency.max(1) {
        if let Some(r) = queue.pop_front() {
            eng.add_request(r)?;
        }
    }
    let mut n_out = 0usize;
    while eng.has_work() {
        for o in eng.step()? {
            n_out += o.new_tokens.len();
            if o.finished.is_some() {
                if let Some(r) = queue.pop_front() {
                    eng.add_request(r)?;
                }
            }
        }
    }
    let el = t0.elapsed().as_secs_f64();
    let st = &eng.stats;
    let res = json!({
        "model": eng.exec.spec().name,
        "requests_file": requests,
        "requests": n_req, "skipped": skipped, "concurrency": a.concurrency,
        "kernels": eng.exec.kernels(),
        "elapsed_s": el,
        "input_tokens": n_in, "cached_prompt_tokens": st.cached_prompt_tokens, "output_tokens": n_out,
        "output_tok_s": n_out as f64 / el,
        "total_tok_s": (n_in + n_out) as f64 / el,
        "steps": st.steps,
        "mean_tokens_per_step": st.scheduled_tokens as f64 / st.steps.max(1) as f64,
        "times": eng.exec.profile().map(|p| p.to_json()),
        "ab": eng.exec.profile().filter(|_| a.ab).map(|p| insystem_core::ab_summary(&p.ab, a.ab_warmup)),
    });
    if let (Some(path), Some(p)) = (&a.steps_out, eng.exec.profile()) {
        let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
        writeln!(f, "{}", json!({"kernels": res["kernels"], "requests_file": requests, "concurrency": a.concurrency}))?;
        for (i, s) in p.ab.iter().enumerate() {
            for (v, ms) in [("a", s.a[0]), ("b", s.b[0]), ("b", s.b[1]), ("a", s.a[1])] {
                writeln!(f, "{}", json!({"step": i, "v": v, "bucket": s.bucket, "rows": s.rows, "decode": s.decode, "ms": ms}))?;
            }
        }
    }
    if let Some(ab) = res.get("ab").filter(|v| !v.is_null()) {
        eprintln!("base over current: {ab}");
    }
    eprintln!("{n_req} requests at {} in flight: {el:.1}s, output {:.1} tok/s, total {:.1} tok/s", a.concurrency, res["output_tok_s"].as_f64().unwrap_or(0.0), res["total_tok_s"].as_f64().unwrap_or(0.0));
    if let Some(p) = eng.exec.profile() {
        eprint!("{}", p.report());
    }
    println!("{res}");
    if let Some(path) = &a.out {
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
        writeln!(f, "{res}")?;
    }
    Ok(())
}
