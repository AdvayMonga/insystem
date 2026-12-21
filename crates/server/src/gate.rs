//! The real-hardware gate: a trace driven at a running engine over HTTP under a given setup,
//! and the score the engine itself measured for it. The engine may be a process the gate
//! starts itself, so that it can be started again with another layout.

use std::sync::Arc;
use std::time::Duration;

use insystem_core::{Layout, Setup};
use serde_json::{json, Value};
use tokio::sync::Semaphore;

use crate::engine_thread::EngineFacts;
use crate::library::Cost;
use crate::record::Recorded;
use crate::replay::{self, Session};
use crate::target::Score;

/// An engine started with `--record`.
#[derive(Clone)]
pub struct Gate {
    http: reqwest::Client,
    url: String,
    key: Option<String>,
}

/// What the engine measured over one run of a trace.
pub struct Run {
    pub score: Option<Score>,
    pub facts: EngineFacts,
    pub cost: Cost,
    pub requests: Vec<Recorded>,
}

impl Gate {
    pub fn new(url: &str, key: Option<String>) -> Self {
        Self { http: reqwest::Client::new(), url: url.trim_end_matches('/').to_string(), key }
    }

    async fn call(&self, method: reqwest::Method, path: &str, body: Option<&Value>) -> anyhow::Result<Value> {
        let mut req = self.http.request(method, format!("{}{path}", self.url));
        if let Some(k) = &self.key {
            req = req.bearer_auth(k);
        }
        if let Some(b) = body {
            req = req.header("content-type", "application/json").body(b.to_string());
        }
        let resp = req.send().await?;
        let status = resp.status();
        let text = resp.text().await?;
        anyhow::ensure!(status.is_success(), "{path}: {status}: {text}");
        Ok(serde_json::from_str(&text)?)
    }

    /// The setup the engine runs, and its sizes.
    pub async fn current(&self) -> anyhow::Result<(Setup, EngineFacts)> {
        let v = self.call(reqwest::Method::GET, "/admin/setup", None).await?;
        Ok((serde_json::from_value(v["setup"].clone())?, serde_json::from_value(v["facts"].clone())?))
    }

    /// The sizes the engine started with.
    pub async fn layout(&self) -> anyhow::Result<Layout> {
        let v = self.call(reqwest::Method::GET, "/admin/setup", None).await?;
        Ok(serde_json::from_value(v["layout"].clone())?)
    }

    /// Puts `setup` into effect.
    pub async fn run_setup(&self, setup: &Setup) -> anyhow::Result<()> {
        self.call(reqwest::Method::POST, "/admin/setup", Some(&serde_json::to_value(setup)?)).await.map(|_| ())
    }

    /// Puts `setup` into effect, serves `sessions` (`concurrency` at once where they have no
    /// recorded arrival times), and returns what the engine measured. `salt` keeps this run's
    /// prompts apart from the cache of other runs.
    pub async fn run(&self, setup: &Setup, sessions: Arc<Vec<Session>>, trace_block: usize, concurrency: usize, salt: &str, target: &crate::target::Target) -> anyhow::Result<Run> {
        self.run_setup(setup).await?;
        let (_, facts) = self.current().await?;
        let models = self.call(reqwest::Method::GET, "/v1/models", None).await?;
        let model = models["data"][0]["id"].as_str().unwrap_or("model").to_string();
        self.call(reqwest::Method::POST, "/admin/window", Some(&json!({}))).await?;
        let closed = Arc::new(Semaphore::new(concurrency.max(1)));
        let mut tasks = Vec::new();
        for si in 0..sessions.len() {
            let (gate, sessions, closed, model, salt) = (self.clone(), sessions.clone(), closed.clone(), model.clone(), salt.to_string());
            tasks.push(tokio::spawn(async move {
                let s = &sessions[si];
                let _permit = match s.start {
                    Some(t) => {
                        tokio::time::sleep(Duration::from_secs_f64(t)).await;
                        None
                    }
                    None => Some(closed.acquire_owned().await?),
                };
                // Each request waits for the one it follows, then its gap.
                let done: Vec<Semaphore> = s.reqs.iter().map(|_| Semaphore::new(0)).collect();
                let each = s.reqs.iter().enumerate().map(|(ri, r)| {
                    let (gate, sessions, done, model, salt) = (&gate, &sessions, &done, &model, &salt);
                    async move {
                        if let Some(d) = r.after {
                            done[d].acquire().await?.forget();
                        }
                        tokio::time::sleep(Duration::from_secs_f64(r.gap)).await;
                        let vocab = facts.vocab_size.max(2) as u32;
                        let prompt: Vec<u32> = replay::prompt_of(sessions, si, ri, trace_block).into_iter().map(|t| 1 + t % (vocab - 1)).collect();
                        let body = json!({"model": model, "prompt": prompt, "max_tokens": r.out, "ignore_eos": true, "temperature": if r.greedy { 0 } else { 1 }, "cache_salt": salt});
                        let sent = gate.call(reqwest::Method::POST, "/v1/completions", Some(&body)).await;
                        done[ri].add_permits(Semaphore::MAX_PERMITS / 2);
                        sent.map(|_| ())
                    }
                });
                futures_util::future::try_join_all(each).await.map(|_| ())
            }));
        }
        let mut failed = 0usize;
        let mut first_error = None;
        for t in tasks {
            if let Err(e) = t.await? {
                failed += 1;
                first_error.get_or_insert(e);
            }
        }
        if let Some(e) = first_error {
            anyhow::ensure!(failed * 20 < sessions.len(), "{failed} of {} sessions failed at the gate, the first: {e:#}", sessions.len());
        }
        let w = self.call(reqwest::Method::POST, "/admin/window", Some(&json!({"requests": true, "target": target}))).await?;
        let requests = w["recording"].as_array().into_iter().flatten().map(|l| {
            let r = &l["requests"][0];
            Recorded { t: l["start"].as_f64().unwrap_or(0.0), out: r["out"].as_u64().unwrap_or(1) as u32, hash_ids: r["hash_ids"].as_array().into_iter().flatten().filter_map(Value::as_u64).collect(), tail: r["tail"].as_u64().unwrap_or(0) as usize, greedy: r["greedy"].as_bool().unwrap_or(true) }
        });
        Ok(Run { score: serde_json::from_value(w["score"].clone())?, facts, cost: serde_json::from_value(w["cost"].clone())?, requests: requests.collect() })
    }
}

/// An engine process the gate started, in a process group of its own.
pub struct Started {
    child: std::process::Child,
    stopped: bool,
}

impl Started {
    /// Runs `command` through the shell, with `INSYSTEM_SETUP` naming `setup`'s file when
    /// there is one, and waits until the engine at `gate` answers; fails when the command
    /// exits first or `wait` passes.
    pub async fn start(command: &str, setup: Option<&std::path::Path>, gate: &Gate, wait: Duration) -> anyhow::Result<Self> {
        use std::os::unix::process::CommandExt;
        // The shell's group is ended when this process's end of its input closes, so the engine
        // does not outlive a search that died.
        let mut cmd = std::process::Command::new("sh");
        cmd.arg("-c").arg(r#"exec 3<&0; ( read _ <&3; kill -TERM 0 ) & eval "$INSYSTEM_GATE_COMMAND" </dev/null"#).env("INSYSTEM_GATE_COMMAND", command).stdin(std::process::Stdio::piped()).process_group(0);
        match setup {
            Some(f) => cmd.env("INSYSTEM_SETUP", f),
            None => cmd.env_remove("INSYSTEM_SETUP"),
        };
        let mut started = Self { child: cmd.spawn()?, stopped: false };
        let until = tokio::time::Instant::now() + wait;
        loop {
            tokio::time::sleep(Duration::from_millis(500)).await;
            if let Some(status) = started.child.try_wait()? {
                anyhow::bail!("the gate command ended before its engine answered: {status}");
            }
            if gate.current().await.is_ok() {
                return Ok(started);
            }
            anyhow::ensure!(tokio::time::Instant::now() < until, "the gate's engine did not answer within {} s", wait.as_secs());
        }
    }

    /// Ends the command and everything it started, and waits until all of it is gone.
    pub fn stop(&mut self) {
        if std::mem::replace(&mut self.stopped, true) {
            return;
        }
        drop(self.child.stdin.take());
        let group = format!("-{}", self.child.id());
        let signal = |name: &str| std::process::Command::new("kill").args([name, "--", &group]).stderr(std::process::Stdio::null()).status().is_ok_and(|s| s.success());
        signal("-TERM");
        for _ in 0..300 {
            let _ = self.child.try_wait();
            // Signal 0 reaches the group while any process of it is left.
            if !signal("-0") {
                return;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        signal("-KILL");
        let _ = self.child.wait();
    }
}

impl Drop for Started {
    fn drop(&mut self) {
        self.stop();
    }
}
