//! Equivalence against a reference (Hugging Face transformers, fp32) written by
//! `tools/reference.py`: greedy tokens must match, except after a step where the reference's top
//! two log-probabilities are within twice the tolerance (a near-tie either side may take: each of
//! the two may be off by the tolerance, in opposite directions); log-probs of
//! matched tokens must be within the tolerance. The tolerance is `logprob_tol`. When the
//! reference records how far transformers itself drifts in bf16 (`tools/precision_floor.py`),
//! the mean difference must also be within that run's mean, and the tolerance on single tokens
//! widens to twice that run's largest, which one bf16 sample measures only roughly. All
//! prompts run in one batch; with `--repeat`,
//! the batch runs again after each pass, so later passes are served from what earlier ones
//! left in the prefix cache and the block store.

use std::path::PathBuf;

use clap::Args;
use insystem_core::{Request, SamplingParams};
use serde::Deserialize;
use serde_json::json;

use crate::{build_engine, EngineArgs};

#[derive(Args, Debug)]
pub struct CheckArgs {
    #[command(flatten)]
    pub engine: EngineArgs,
    #[arg(long)]
    pub reference: PathBuf,
    #[arg(long, default_value_t = 0.05)]
    pub logprob_tol: f32,
    /// Passes over the prompts.
    #[arg(long, default_value_t = 1)]
    pub repeat: usize,
}

#[derive(Deserialize)]
struct RefOut {
    tokens: Vec<u32>,
    logprobs: Vec<f32>,
    margins: Vec<f32>,
}

#[derive(Deserialize)]
struct Reference {
    prompts: Vec<Vec<u32>>,
    outputs: Vec<RefOut>,
    #[serde(default)]
    bf16_floor: f32,
    #[serde(default)]
    bf16_mean: Option<f64>,
}

/// Whether two candidates `margin` apart in the reference may swap when each one's
/// log-probability is within `tol` of the reference's.
fn near_tie(margin: f32, tol: f32) -> bool {
    margin < 2.0 * tol
}

pub fn run(a: CheckArgs) -> anyhow::Result<()> {
    let r: Reference = serde_json::from_str(&std::fs::read_to_string(&a.reference)?)?;
    let tol = a.logprob_tol.max(2.0 * r.bf16_floor);
    let mut eng = build_engine(&a.engine, false)?;
    let n = r.prompts.len();
    let mut got: Vec<(Vec<u32>, Vec<f32>)> = vec![(vec![], vec![]); n * a.repeat];
    for pass in 0..a.repeat {
        for (i, (p, o)) in r.prompts.iter().zip(&r.outputs).enumerate() {
            eng.add_request(Request {
                id: (pass * n + i) as u64,
                prompt: p.clone(),
                cache_salt: None,
                constraint: None,
                params: SamplingParams {
                    max_tokens: o.tokens.len() as u32,
                    ignore_eos: true,
                    temperature: 0.0,
                    ..Default::default()
                },
            })?;
        }
        while eng.has_work() {
            for o in eng.step()? {
                let g = &mut got[o.id as usize];
                g.0.extend(&o.new_tokens);
                g.1.extend(&o.logprobs);
            }
        }
    }
    let mut ok = true;
    let mut max_lp = 0f32;
    let mut worst = (0usize, 0usize);
    let mut sum_lp = 0f64;
    let mut compared = 0usize;
    let mut ties = 0usize;
    for (i, (o, g)) in r.outputs.iter().cycle().zip(&got).enumerate() {
        for j in 0..o.tokens.len() {
            if g.0[j] != o.tokens[j] {
                if near_tie(o.margins[j], tol) {
                    ties += 1;
                } else {
                    ok = false;
                    eprintln!(
                        "prompt {i}: token {j} is {} but reference is {} (reference margin {:.3})",
                        g.0[j], o.tokens[j], o.margins[j]
                    );
                }
                break;
            }
            compared += 1;
            let d = (g.1[j] - o.logprobs[j]).abs();
            sum_lp += d as f64;
            if d > max_lp {
                max_lp = d;
                worst = (i, j);
            }
        }
    }
    if max_lp > tol {
        ok = false;
        eprintln!("max log-prob difference {max_lp:.4} (prompt {}, token {}) exceeds {tol}", worst.0, worst.1);
    }
    let mean = sum_lp / compared.max(1) as f64;
    if let Some(m) = r.bf16_mean.filter(|&m| mean > m) {
        ok = false;
        eprintln!("mean log-prob difference {mean:.4} exceeds transformers' bf16 mean {m:.4}");
    }
    println!(
        "{}",
        json!({"pass": ok, "prompts": got.len(), "tokens_compared": compared, "near_tie_divergences": ties, "max_logprob_diff": max_lp, "mean_logprob_diff": mean, "tolerance": tol, "cached_prompt_tokens": eng.stats.cached_prompt_tokens})
    );
    if !ok {
        std::process::exit(1);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_candidates_swap_when_each_moves_by_the_tolerance() {
        assert!(near_tie(0.388, 0.238));
        assert!(!near_tie(0.48, 0.238));
    }
}
