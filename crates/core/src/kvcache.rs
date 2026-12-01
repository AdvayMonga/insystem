//! The KV cache of a model whose layers may keep different kinds of state.
//!
//! Layers that keep the same kind of state form a group, and each group has its own pool of
//! blocks. A sequence has one block table per group, all the same length: entry `i` holds
//! positions `i * block_size ..`. A sliding-window group only needs the blocks under its window,
//! so blocks wholly before it are given back and their entries set to [`NULL_BLOCK`]; kernels
//! never read before the window.
//!
//! Prefix caching keys every group's blocks by the same chained block hash. A cached prefix of
//! `n` blocks can be resumed when every group has what it needs there: a full-attention group
//! all `n` blocks, a window group the blocks holding the window before position `n * block_size`.

use insystem_kvkey::BlockHash;
use serde::{Deserialize, Serialize};

use crate::kv::BlockPool;

/// A table entry whose block was given back or never needed.
pub const NULL_BLOCK: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum KvKind {
    /// Attention over every earlier position.
    Full,
    /// Attention over the last `window` positions, the query's own included.
    Window(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroupSpec {
    pub kind: KvKind,
    pub num_blocks: usize,
}

/// A sequence's block tables, one per group.
pub type Tables = Vec<Vec<u32>>;

pub struct KvCache {
    pub block_size: usize,
    kinds: Vec<KvKind>,
    pools: Vec<BlockPool>,
}

impl KvCache {
    pub fn new(block_size: usize, groups: &[GroupSpec], prefix_caching: bool) -> Self {
        assert!(!groups.is_empty(), "a KV cache needs at least one group");
        Self { block_size, kinds: groups.iter().map(|g| g.kind).collect(), pools: groups.iter().map(|g| BlockPool::new(g.num_blocks, prefix_caching)).collect() }
    }

    pub fn num_groups(&self) -> usize {
        self.pools.len()
    }

    pub fn empty_tables(&self) -> Tables {
        vec![Vec::new(); self.pools.len()]
    }

    /// Free blocks in each group.
    pub fn num_free(&self) -> Vec<usize> {
        self.pools.iter().map(BlockPool::num_free).collect()
    }

    /// Blocks holding a cached prefix in each group.
    pub fn num_cached(&self) -> Vec<usize> {
        self.pools.iter().map(BlockPool::num_cached).collect()
    }

    pub fn reset_prefix_cache(&mut self) {
        self.pools.iter_mut().for_each(BlockPool::reset_prefix_cache);
    }

    /// Whether every group was fully given back.
    pub fn all_free(&self) -> bool {
        self.pools.iter().all(|p| p.num_free() == p.num_blocks())
    }

    /// The longest sequence one request can reach with the whole cache to itself.
    pub fn max_tokens(&self) -> usize {
        self.kinds
            .iter()
            .zip(&self.pools)
            .filter(|(k, _)| **k == KvKind::Full)
            .map(|(_, p)| p.num_blocks() * self.block_size)
            .min()
            .unwrap_or(usize::MAX)
    }

    /// First table entry a group needs for queries at `pos` and later.
    fn first_needed(&self, kind: KvKind, pos: usize) -> usize {
        match kind {
            KvKind::Full => 0,
            KvKind::Window(w) => (pos + 1).saturating_sub(w) / self.block_size,
        }
    }

    /// Takes the longest cached prefix of `hashes` that every group can resume from. Returns
    /// its tables (all `n` long, `n <= hashes.len()`).
    pub fn acquire_prefix(&mut self, hashes: &[BlockHash]) -> Tables {
        let found: Vec<Vec<Option<u32>>> = self.pools.iter().map(|p| hashes.iter().map(|h| p.lookup(h)).collect()).collect();
        let resumable = |n: usize| {
            self.kinds.iter().zip(&found).all(|(&kind, f)| f[self.first_needed(kind, n * self.block_size)..n].iter().all(Option::is_some))
        };
        let n = (0..=hashes.len()).rev().find(|&n| resumable(n)).unwrap_or(0);
        let mut tables = self.empty_tables();
        for (g, t) in tables.iter_mut().enumerate() {
            let lo = self.first_needed(self.kinds[g], n * self.block_size);
            for (i, b) in found[g][..n].iter().enumerate() {
                match b {
                    Some(b) if i >= lo => {
                        self.pools[g].acquire(*b);
                        t.push(*b);
                    }
                    _ => t.push(NULL_BLOCK),
                }
            }
        }
        tables
    }

    pub fn can_allocate(&self, n: usize) -> bool {
        self.pools.iter().all(|p| p.can_allocate(n))
    }

    /// `n` more entries for every table, or `None` (and nothing taken) if a group lacks room.
    pub fn allocate(&mut self, n: usize) -> Option<Tables> {
        if !self.can_allocate(n) {
            return None;
        }
        Some(self.pools.iter_mut().map(|p| p.allocate(n).expect("checked")).collect())
    }

    pub fn release(&mut self, tables: &Tables) {
        for (p, t) in self.pools.iter_mut().zip(tables) {
            let live: Vec<u32> = t.iter().copied().filter(|&b| b != NULL_BLOCK).collect();
            p.release(&live);
        }
    }

    /// Takes the blocks no query at `pos` or later needs out of `tables` and returns them for
    /// the caller to release.
    pub fn trim(&self, tables: &mut Tables, pos: usize) -> Tables {
        let mut out = self.empty_tables();
        for (g, t) in tables.iter_mut().enumerate() {
            let lo = self.first_needed(self.kinds[g], pos).min(t.len());
            for b in &mut t[..lo] {
                if *b != NULL_BLOCK {
                    out[g].push(std::mem::replace(b, NULL_BLOCK));
                }
            }
        }
        out
    }

    /// Records that entry `k` of `tables`, now full and computed, holds `hash`.
    pub fn register(&mut self, tables: &Tables, k: usize, hash: BlockHash) {
        for (p, t) in self.pools.iter_mut().zip(tables) {
            if t[k] != NULL_BLOCK {
                p.register(t[k], hash);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cache(groups: &[KvKind]) -> KvCache {
        KvCache::new(4, &groups.iter().map(|&kind| GroupSpec { kind, num_blocks: 16 }).collect::<Vec<_>>(), true)
    }

    fn hashes(n: usize) -> Vec<BlockHash> {
        insystem_kvkey::block_hashes(insystem_kvkey::root("t"), &(0..n as u32 * 4).collect::<Vec<_>>(), 4)
    }

    #[test]
    fn window_group_trims_and_resumes_from_its_window() {
        let mut c = cache(&[KvKind::Full, KvKind::Window(6)]);
        let mut t = c.allocate(5).unwrap();
        let hs = hashes(5);
        for (k, h) in hs.iter().enumerate() {
            c.register(&t, k, *h);
        }
        // A query at 20 sees positions 15..=20: blocks 3 (12..16) and up.
        let freed = c.trim(&mut t, 20);
        assert_eq!((freed[0].len(), freed[1].len()), (0, 3));
        assert_eq!(&t[1][..3], &[NULL_BLOCK; 3]);
        c.release(&freed);
        c.release(&t);
        assert!(c.all_free());
        // All five blocks are still cached in both groups.
        let got = c.acquire_prefix(&hs);
        assert_eq!(got[0].len(), 5);
        // Resuming at 20 needs window blocks 3 and 4 only.
        assert_eq!(&got[1][..3], &[NULL_BLOCK; 3]);
        assert_eq!(c.num_free(), vec![11, 14]);
    }

    #[test]
    fn hit_stops_where_a_window_group_lacks_blocks() {
        let mut c = cache(&[KvKind::Full, KvKind::Window(6)]);
        let t = c.allocate(5).unwrap();
        let hs = hashes(5);
        // The window group never cached block 3.
        let mut partial = t.clone();
        partial[1][3] = NULL_BLOCK;
        for (k, h) in hs.iter().enumerate() {
            c.register(&partial, k, *h);
        }
        c.release(&t);
        // Resuming at block 5 or 4 needs window block 3; at block 3 it needs blocks 1 and 2.
        let got = c.acquire_prefix(&hs);
        assert_eq!((got[0].len(), &got[1][..]), (3, &[NULL_BLOCK, t[1][1], t[1][2]][..]));
    }
}
