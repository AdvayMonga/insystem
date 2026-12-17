//! A model split over ranks in one process: one [`CpuExecutor`] per rank, each on its own
//! thread with its share of the weights and of the KV heads, linked by a [`LocalComm`]. Every
//! rank runs every step; all ranks sample the same tokens, and rank 0's result is returned.

use std::path::Path;
use std::sync::mpsc::{channel, Receiver, Sender};

use anyhow::Context;
use insystem_core::{BlockStore, CacheSpec, Executor, Located, SharedStore, StepDelta, StepResult};
use insystem_kvkey::BlockHash;
use insystem_model::{startup, ModelSpec, WeightStore};

use crate::comm::{Comm, LocalComm};
use crate::executor::{CpuExecutor, ExecutorConfig};

enum Msg {
    Step(StepDelta),
    Read(BlockHash, u32, Sender<Option<Vec<u16>>>),
    Write(BlockHash, u32, Vec<u16>, Sender<anyhow::Result<()>>),
    Forget(BlockHash),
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
                let exec = startup::time("open", || WeightStore::open_with(&dir, cfg.lora.as_deref())).and_then(|store| CpuExecutor::rank(rank_spec, store, cfg, Box::new(comm)));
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
                            let _ = reply.send(exec.store().and_then(|s| s.read(&h, g)));
                        }
                        Msg::Write(h, g, data, reply) => {
                            let _ = reply.send(exec.store_mut().context("no block store").and_then(|s| s.write(h, g, &data)));
                        }
                        Msg::Forget(h) => {
                            if let Some(s) = exec.store_mut() {
                                s.forget(&h);
                            }
                        }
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
        anyhow::ensure!(cache.iter().all(|c| c.groups == first.groups && c.store_blocks == first.store_blocks && c.disk_blocks == first.disk_blocks), "ranks disagree on their KV cache");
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

    fn store(&self) -> Option<&dyn BlockStore> {
        (self.cache.store_blocks > 0).then_some(self as &dyn BlockStore)
    }

    fn store_mut(&mut self) -> Option<&mut dyn BlockStore> {
        (self.cache.store_blocks > 0).then_some(self as &mut dyn BlockStore)
    }
}

/// The ranks' stores together: an entry is every rank's entry, in rank order. Other processes
/// cannot map it.
impl BlockStore for TpExecutor {
    fn describe(&self) -> Option<SharedStore> {
        None
    }

    fn locate(&self, _hash: &BlockHash, _group: u32) -> Option<Located> {
        None
    }

    fn read(&self, hash: &BlockHash, group: u32) -> Option<Vec<u16>> {
        let mut out = Vec::new();
        for r in &self.ranks {
            let (tx, rx) = channel();
            r.tx.send(Msg::Read(*hash, group, tx)).ok()?;
            out.extend(rx.recv().ok()??);
        }
        Some(out)
    }

    fn write(&mut self, hash: BlockHash, group: u32, data: &[u16]) -> anyhow::Result<()> {
        let n = data.len() / self.ranks.len();
        let mut replies = Vec::new();
        for (r, part) in self.ranks.iter().zip(data.chunks(n.max(1))) {
            let (tx, rx) = channel();
            r.tx.send(Msg::Write(hash, group, part.to_vec(), tx)).context("rank thread exited")?;
            replies.push(rx);
        }
        for rx in replies {
            rx.recv().context("rank thread exited")??;
        }
        Ok(())
    }

    fn copy_from(&mut self, _peer: &SharedStore, _entries: &[Located]) -> anyhow::Result<()> {
        anyhow::bail!("a store split over ranks takes entries as bytes only")
    }

    fn forget(&mut self, hash: &BlockHash) {
        for r in &self.ranks {
            let _ = r.tx.send(Msg::Forget(*hash));
        }
    }
}
