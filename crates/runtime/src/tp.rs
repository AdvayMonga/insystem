//! A model split over ranks in one process: one [`CpuExecutor`] per rank, each on its own
//! thread with its share of the weights and of the KV heads, linked by a [`LocalComm`]. Every
//! rank runs every step; all ranks sample the same tokens, and rank 0's result is returned.

use std::path::Path;
use std::sync::mpsc::{channel, Receiver, Sender};

use anyhow::Context;
use insystem_core::{CacheSpec, Executor, StepDelta, StepResult};
use insystem_kvkey::BlockHash;
use insystem_model::{ModelSpec, WeightStore};

use crate::comm::{Comm, LocalComm};
use crate::executor::{CpuExecutor, ExecutorConfig};

enum Msg {
    Step(StepDelta),
    Read(BlockHash, u32, Sender<Option<Vec<u16>>>),
    Write(BlockHash, u32, Vec<u16>),
}

struct RankLink {
    tx: Sender<Msg>,
    results: Receiver<anyhow::Result<StepResult>>,
}

pub struct TpExecutor {
    /// The whole model's spec.
    pub spec: ModelSpec,
    ranks: Vec<RankLink>,
    cache: CacheSpec,
}

impl TpExecutor {
    /// The model in `dir` split over `size` ranks, each with `cfg` (its KV cache budget is
    /// per rank).
    pub fn load(dir: &Path, cfg: ExecutorConfig, size: usize) -> anyhow::Result<Self> {
        anyhow::ensure!(size >= 1, "at least one rank");
        let spec = insystem_model::hf::load_spec(dir)?;
        let mut ranks = Vec::with_capacity(size);
        let mut specs = Vec::with_capacity(size);
        for comm in LocalComm::group(size) {
            let (tx, rx) = channel::<Msg>();
            let (rtx, results) = channel();
            let (stx, srx) = channel();
            let (rank_spec, cfg, dir) = (spec.clone(), cfg.clone(), dir.to_path_buf());
            std::thread::Builder::new().name(format!("rank-{}", comm.rank())).spawn(move || {
                let exec = WeightStore::open(&dir).and_then(|store| CpuExecutor::rank(rank_spec, store, cfg, Box::new(comm)));
                let mut exec = match exec {
                    Ok(e) => {
                        let _ = stx.send(Ok(e.cache_spec()));
                        e
                    }
                    Err(e) => {
                        let _ = stx.send(Err(e));
                        return;
                    }
                };
                for m in rx {
                    match m {
                        Msg::Step(d) => {
                            let r = exec.submit(d).and_then(|_| exec.wait());
                            if rtx.send(r).is_err() {
                                return;
                            }
                        }
                        Msg::Read(h, g, reply) => {
                            let _ = reply.send(exec.store_read(&h, g));
                        }
                        Msg::Write(h, g, data) => exec.store_write(h, g, data),
                    }
                }
            })?;
            specs.push(srx);
            ranks.push(RankLink { tx, results });
        }
        let mut cache = Vec::with_capacity(size);
        for (r, s) in specs.into_iter().enumerate() {
            cache.push(s.recv().context("rank thread exited")?.with_context(|| format!("rank {r}"))?);
        }
        let first = cache.swap_remove(0);
        anyhow::ensure!(cache.iter().all(|c| c.groups == first.groups && c.store_blocks == first.store_blocks), "ranks disagree on their KV cache");
        Ok(Self { spec, ranks, cache: first })
    }
}

impl Executor for TpExecutor {
    fn cache_spec(&self) -> CacheSpec {
        self.cache.clone()
    }

    fn submit(&mut self, delta: StepDelta) -> anyhow::Result<()> {
        for r in &self.ranks {
            r.tx.send(Msg::Step(delta.clone())).context("rank thread exited")?;
        }
        Ok(())
    }

    fn wait(&mut self) -> anyhow::Result<StepResult> {
        let mut first: Option<StepResult> = None;
        for (i, r) in self.ranks.iter().enumerate() {
            let res = r.results.recv().context("rank thread exited")?.with_context(|| format!("rank {i}"))?;
            match &first {
                None => first = Some(res),
                Some(f) => anyhow::ensure!(
                    f.seqs.iter().zip(&res.seqs).all(|(a, b)| a.tokens == b.tokens),
                    "rank {i} sampled different tokens from rank 0 in step {}",
                    f.step
                ),
            }
        }
        first.context("no ranks")
    }

    /// The entry's bytes on every rank, in rank order.
    fn store_read(&self, hash: &BlockHash, group: u32) -> Option<Vec<u16>> {
        let mut out = Vec::new();
        for r in &self.ranks {
            let (tx, rx) = channel();
            r.tx.send(Msg::Read(*hash, group, tx)).ok()?;
            out.extend(rx.recv().ok()??);
        }
        Some(out)
    }

    fn store_write(&mut self, hash: BlockHash, group: u32, data: Vec<u16>) {
        let n = data.len() / self.ranks.len();
        for (r, part) in self.ranks.iter().zip(data.chunks(n.max(1))) {
            let _ = r.tx.send(Msg::Write(hash, group, part.to_vec()));
        }
    }
}
