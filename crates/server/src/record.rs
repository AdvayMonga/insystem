//! Requests an engine served, kept as a trace `replay` runs: each with its arrival time, its
//! output length and the hashes of its prompt's blocks, so prefixes shared between requests
//! stay shared in the replay.

use std::io::Write;
use std::path::Path;

use serde_json::json;

/// One served request.
#[derive(Clone, Debug, PartialEq)]
pub struct Recorded {
    /// Seconds from the engine's start to its arrival.
    pub t: f64,
    pub out: u32,
    /// The low halves of its prompt's block hashes, and the prompt tokens after the last block.
    pub hash_ids: Vec<u64>,
    pub tail: usize,
    /// Sampled greedily with no grammar: a row that may take drafts.
    pub greedy: bool,
}

/// Writes `reqs` as trace lines, their times counted from the first.
pub fn write(path: &Path, reqs: &[Recorded], block_size: usize) -> anyhow::Result<()> {
    let t0 = reqs.iter().map(|r| r.t).fold(f64::INFINITY, f64::min);
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    for r in reqs {
        writeln!(f, "{}", json!({"block_size": block_size, "start": r.t - t0, "requests": [{"t": 0.0, "out": r.out, "hash_ids": r.hash_ids, "tail": r.tail, "greedy": r.greedy}]}))?;
    }
    Ok(f.flush()?)
}
