//! Wall time of each engine startup stage, for one log line once serving. A stage run more than
//! once (several shards, tensor-parallel ranks) adds up.

use std::sync::Mutex;
use std::time::{Duration, Instant};

static STAGES: Mutex<Vec<(&'static str, Duration)>> = Mutex::new(Vec::new());

/// Adds `d` to `stage`.
pub fn add(stage: &'static str, d: Duration) {
    let mut s = STAGES.lock().unwrap();
    match s.iter_mut().find(|(n, _)| *n == stage) {
        Some((_, total)) => *total += d,
        None => s.push((stage, d)),
    }
}

/// Runs `f`, adding its wall time to `stage`.
pub fn time<T>(stage: &'static str, f: impl FnOnce() -> T) -> T {
    let t = Instant::now();
    let r = f();
    add(stage, t.elapsed());
    r
}

/// The stages timed so far, in first-run order, as seconds; clears them.
pub fn take() -> Vec<(&'static str, f64)> {
    std::mem::take(&mut *STAGES.lock().unwrap()).into_iter().map(|(n, d)| (n, d.as_secs_f64())).collect()
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    #[test]
    fn stages_add_up_in_first_run_order() {
        super::add("test_a", Duration::from_millis(2));
        super::time("test_b", || ());
        super::add("test_a", Duration::from_millis(3));
        let s: Vec<_> = super::take().into_iter().filter(|x| x.0.starts_with("test_")).collect();
        assert_eq!(s.iter().map(|x| x.0).collect::<Vec<_>>(), ["test_a", "test_b"]);
        assert!((s[0].1 - 0.005).abs() < 1e-9);
    }
}
