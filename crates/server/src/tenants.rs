//! API keys and per-tenant limits (`--api-keys FILE`). Each tenant has keys, a scheduling
//! priority, and optional limits: requests and tokens per minute (token buckets holding a
//! minute's worth) and requests at once. A request over a limit is answered 429 with the seconds
//! until it would fit.
//!
//! ```toml
//! [tenants.acme]
//! keys = ["sk-acme-1", "sk-acme-2"]
//! priority = 0                # lower runs first
//! requests_per_minute = 600
//! tokens_per_minute = 2000000 # prompt and output tokens
//! max_concurrent = 32
//! admin = false               # may call /admin/*
//! ```

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{bail, Context};
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TenantSpec {
    keys: Vec<String>,
    #[serde(default)]
    priority: i32,
    requests_per_minute: Option<f64>,
    tokens_per_minute: Option<f64>,
    max_concurrent: Option<usize>,
    #[serde(default)]
    admin: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    tenants: HashMap<String, TenantSpec>,
}

/// Refills at `rate` per second up to a minute's worth; may go below zero when tokens are
/// charged after the fact.
struct Bucket {
    rate: f64,
    level: f64,
    at: Instant,
}

impl Bucket {
    fn new(per_minute: f64, now: Instant) -> Self {
        Self { rate: per_minute / 60.0, level: per_minute, at: now }
    }

    fn refill(&mut self, now: Instant) {
        let dt = now.saturating_duration_since(self.at).as_secs_f64();
        self.level = (self.level + dt * self.rate).min(self.rate * 60.0);
        self.at = now;
    }

    /// Seconds until the level reaches `need`.
    fn wait(&self, need: f64) -> f64 {
        ((need - self.level) / self.rate).max(0.0)
    }
}

pub struct Tenant {
    pub name: String,
    pub priority: i32,
    pub admin: bool,
    max_concurrent: Option<usize>,
    requests: Option<Mutex<Bucket>>,
    tokens: Option<Mutex<Bucket>>,
    in_flight: AtomicUsize,
}

/// Why a request was refused, and the seconds after which it would be admitted.
#[derive(Debug, PartialEq)]
pub struct Refusal {
    pub reason: &'static str,
    pub retry_after_s: u64,
}

/// An admitted request of a tenant; counts toward its requests at once until dropped.
pub struct Grant(pub Arc<Tenant>);

impl Drop for Grant {
    fn drop(&mut self) {
        self.0.in_flight.fetch_sub(1, Ordering::Relaxed);
    }
}

impl Grant {
    /// Charges `n` prompt or output tokens to the tenant's tokens per minute.
    pub fn charge(&self, n: usize) {
        if let Some(b) = &self.0.tokens {
            b.lock().expect("bucket lock").level -= n as f64;
        }
    }
}

impl Tenant {
    /// Admits a request now, or says why not.
    pub fn admit(self: &Arc<Self>, now: Instant) -> Result<Grant, Refusal> {
        let refuse = |reason, wait: f64| Err(Refusal { reason, retry_after_s: (wait.ceil() as u64).max(1) });
        if self.max_concurrent.is_some_and(|m| self.in_flight.load(Ordering::Relaxed) >= m) {
            return refuse("concurrency", 1.0);
        }
        if let Some(b) = &self.tokens {
            let mut b = b.lock().expect("bucket lock");
            b.refill(now);
            if b.level <= 0.0 {
                return refuse("tokens_per_minute", b.wait(1.0));
            }
        }
        if let Some(b) = &self.requests {
            let mut b = b.lock().expect("bucket lock");
            b.refill(now);
            if b.level < 1.0 {
                return refuse("requests_per_minute", b.wait(1.0));
            }
            b.level -= 1.0;
        }
        self.in_flight.fetch_add(1, Ordering::Relaxed);
        Ok(Grant(self.clone()))
    }
}

pub struct Tenants {
    by_key: HashMap<String, Arc<Tenant>>,
}

impl Tenants {
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("api keys {}", path.display()))?;
        Self::parse(&text, Instant::now()).with_context(|| format!("api keys {}", path.display()))
    }

    fn parse(text: &str, now: Instant) -> anyhow::Result<Self> {
        let f: File = toml::from_str(text)?;
        let mut by_key = HashMap::new();
        for (name, s) in f.tenants {
            for (what, v) in [("requests_per_minute", s.requests_per_minute), ("tokens_per_minute", s.tokens_per_minute)] {
                if v.is_some_and(|v| v.is_nan() || v <= 0.0) {
                    bail!("tenant {name}: {what} must be positive");
                }
            }
            let t = Arc::new(Tenant {
                name: name.clone(),
                priority: s.priority,
                admin: s.admin,
                max_concurrent: s.max_concurrent,
                requests: s.requests_per_minute.map(|r| Mutex::new(Bucket::new(r, now))),
                tokens: s.tokens_per_minute.map(|r| Mutex::new(Bucket::new(r, now))),
                in_flight: AtomicUsize::new(0),
            });
            for k in s.keys {
                if k.len() < 8 {
                    bail!("tenant {name}: keys must have at least 8 characters");
                }
                if by_key.insert(k, t.clone()).is_some() {
                    bail!("tenant {name}: a key is listed twice");
                }
            }
        }
        if by_key.is_empty() {
            bail!("no keys");
        }
        Ok(Self { by_key })
    }

    /// The tenant of an `Authorization: Bearer KEY` header value.
    pub fn of_header(&self, auth: Option<&str>) -> Option<&Arc<Tenant>> {
        let key = auth?.strip_prefix("Bearer ")?.trim();
        self.by_key.get(key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    const FILE: &str = r#"
        [tenants.a]
        keys = ["key-a-0001"]
        requests_per_minute = 2
        tokens_per_minute = 60
        [tenants.b]
        keys = ["key-b-0001", "key-b-0002"]
        priority = 1
        max_concurrent = 1
        admin = true
    "#;

    #[test]
    fn keys_name_tenants() {
        let t = Tenants::parse(FILE, Instant::now()).unwrap();
        assert_eq!(t.of_header(Some("Bearer key-b-0002")).map(|t| (t.name.as_str(), t.priority, t.admin)), Some(("b", 1, true)));
        assert!(t.of_header(Some("Bearer nope-nope")).is_none());
        assert!(t.of_header(Some("key-a-0001")).is_none());
        assert!(t.of_header(None).is_none());
        assert!(Tenants::parse("[tenants.x]\nkeys = [\"short\"]", Instant::now()).is_err());
        assert!(Tenants::parse("[tenants.x]\nkeys = [\"long-enough\"]\nrequests_per_minute = 0", Instant::now()).is_err());
        assert!(Tenants::parse("[tenants.x]\nkeys = [\"long-enough\"]\nrpm = 3", Instant::now()).is_err());
    }

    #[test]
    fn limits_refuse_with_the_wait() {
        let t0 = Instant::now();
        let t = Tenants::parse(FILE, t0).unwrap();
        let a = t.of_header(Some("Bearer key-a-0001")).unwrap().clone();
        let g1 = a.admit(t0).unwrap();
        let _g2 = a.admit(t0).unwrap();
        // Two requests a minute: the third waits 30 s for the next.
        assert_eq!(a.admit(t0).err(), Some(Refusal { reason: "requests_per_minute", retry_after_s: 30 }));
        // Tokens are charged as they are used; a spent budget refuses until it refills.
        g1.charge(90);
        assert_eq!(a.admit(t0 + Duration::from_secs(30)).err(), Some(Refusal { reason: "tokens_per_minute", retry_after_s: 1 }));
        assert!(a.admit(t0 + Duration::from_secs(32)).is_ok());

        let b = t.of_header(Some("Bearer key-b-0001")).unwrap().clone();
        let g = b.admit(t0).unwrap();
        assert_eq!(b.admit(t0).err().map(|r| r.reason), Some("concurrency"));
        drop(g);
        assert!(b.admit(t0).is_ok());
    }
}
