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
//! What a group lacks may come from the block store, as loads into newly allocated blocks.
//!
//! Changes to the prefixes held by the primary group (the first full-attention group, which
//! decides how far a prefix reaches) are recorded as [`KvEvent`]s for routers.

use insystem_kvkey::BlockHash;
use serde::{Deserialize, Serialize};

use crate::kv::{BlockPool, Cached, Fate};
use crate::store::{BlockCopy, KvEvent, Medium};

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
    primary: usize,
    /// Record [`KvEvent`]s; off unless something reads them with `take_events`.
    pub publish_events: bool,
    events: Vec<KvEvent>,
    /// Cached blocks of every group taken for reuse, with their parents.
    evicted: Vec<(BlockCopy, Option<BlockHash>, bool)>,
    /// Cached blocks taken for reuse in each group, since start.
    pub evicted_blocks: Vec<u64>,
}

/// A prefix taken from the cache: its tables, and the entries to fill from the block store.
pub struct PrefixHit {
    pub tables: Tables,
    pub loads: Vec<BlockCopy>,
}

impl PrefixHit {
    pub fn num_blocks(&self) -> usize {
        self.tables[0].len()
    }
}

impl KvCache {
    pub fn new(block_size: usize, groups: &[GroupSpec], prefix_caching: bool) -> Self {
        assert!(!groups.is_empty(), "a KV cache needs at least one group");
        let primary = groups.iter().position(|g| g.kind == KvKind::Full).unwrap_or(0);
        Self {
            block_size,
            kinds: groups.iter().map(|g| g.kind).collect(),
            pools: groups.iter().map(|g| BlockPool::new(g.num_blocks, prefix_caching)).collect(),
            primary,
            publish_events: false,
            events: Vec::new(),
            evicted: Vec::new(),
            evicted_blocks: vec![0; groups.len()],
        }
    }

    /// Prefix changes since the last call, in order.
    pub fn take_events(&mut self) -> Vec<KvEvent> {
        self.note_evictions();
        std::mem::take(&mut self.events)
    }

    /// Cached blocks taken for reuse since the last call, each with its parent and whether it
    /// was freed not to be saved. Their contents stay intact until the step they were allocated
    /// for runs, so they can still be saved to the store.
    pub fn take_evicted(&mut self) -> Vec<(BlockCopy, Option<BlockHash>, bool)> {
        self.note_evictions();
        std::mem::take(&mut self.evicted)
    }

    fn note_evictions(&mut self) {
        for (g, p) in self.pools.iter_mut().enumerate() {
            let gone = p.take_evicted();
            if gone.is_empty() {
                continue;
            }
            self.evicted_blocks[g] += gone.len() as u64;
            if g == self.primary && self.publish_events {
                self.events.push(KvEvent::BlockRemoved { block_hashes: gone.iter().map(|e| e.hash).collect(), medium: Medium::Device });
            }
            self.evicted.extend(gone.iter().map(|e| (BlockCopy { hash: e.hash, group: g as u32, block: e.block }, e.parent, e.discard)));
        }
    }

    /// The first full-attention group, which decides how far a prefix reaches.
    pub fn primary(&self) -> usize {
        self.primary
    }

    pub fn primary_blocks(&self) -> usize {
        self.pools[self.primary].num_blocks()
    }

    pub fn num_groups(&self) -> usize {
        self.pools.len()
    }

    pub fn empty_tables(&self) -> Tables {
        vec![Vec::new(); self.pools.len()]
    }

    /// Blocks in each group.
    pub fn num_blocks(&self) -> Vec<usize> {
        self.pools.iter().map(|p| p.num_blocks()).collect()
    }

    /// Free blocks in each group.
    pub fn num_free(&self) -> Vec<usize> {
        self.pools.iter().map(BlockPool::num_free).collect()
    }

    /// Blocks holding a cached prefix in each group.
    pub fn num_cached(&self) -> Vec<usize> {
        self.pools.iter().map(BlockPool::num_cached).collect()
    }

    /// Every cached block of every group, with its parent, but those freed not to be saved.
    pub fn cached(&self) -> Vec<(BlockCopy, Option<BlockHash>)> {
        self.pools.iter().enumerate().flat_map(|(g, p)| p.cached_blocks().into_iter().filter(|e| !e.discard).map(move |e| (BlockCopy { hash: e.hash, group: g as u32, block: e.block }, e.parent))).collect()
    }

    pub fn reset_prefix_cache(&mut self) {
        self.note_evictions();
        self.evicted.clear();
        self.pools.iter_mut().for_each(BlockPool::reset_prefix_cache);
        if self.publish_events {
            self.events.push(KvEvent::AllBlocksCleared);
        }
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

    /// The deepest `n <= hashes.len()` at which every group has what it needs, counting entry
    /// `k` of group `g` as present when `have(g, k)`.
    fn deepest(&self, n_max: usize, have: impl Fn(usize, usize) -> bool) -> usize {
        // Full groups need every entry, so they bound the answer by their unbroken prefix; then
        // only window groups, which need a few entries each, are checked at each depth.
        let full = (0..self.kinds.len()).filter(|&g| self.kinds[g] == KvKind::Full).map(|g| (0..n_max).take_while(|&k| have(g, k)).count()).min().unwrap_or(n_max);
        (0..=full)
            .rev()
            .find(|&n| self.kinds.iter().enumerate().filter(|(_, k)| **k != KvKind::Full).all(|(g, &kind)| (self.first_needed(kind, n * self.block_size)..n).all(|k| have(g, k))))
            .unwrap_or(0)
    }

    /// Takes the first `n` entries: holds every cached block first (so allocating cannot reuse
    /// one of them), then allocates a block for each entry to load from the store. Returns
    /// `None`, holding nothing, if a group lacks room for its loads.
    fn take_prefix(&mut self, hashes: &[BlockHash], found: &[Vec<Option<u32>>], n: usize) -> Option<PrefixHit> {
        let mut hit = PrefixHit { tables: self.empty_tables(), loads: Vec::new() };
        let mut missing = vec![Vec::new(); self.pools.len()];
        for g in 0..self.pools.len() {
            let lo = self.first_needed(self.kinds[g], n * self.block_size);
            for k in 0..n {
                let b = match found[g][k] {
                    _ if k < lo => NULL_BLOCK,
                    Some(b) => {
                        self.pools[g].acquire(b);
                        b
                    }
                    None => {
                        missing[g].push(k);
                        NULL_BLOCK
                    }
                };
                hit.tables[g].push(b);
            }
        }
        if !(0..self.pools.len()).all(|g| self.pools[g].can_allocate(missing[g].len())) {
            self.release(&hit.tables);
            return None;
        }
        for (g, ks) in missing.iter().enumerate() {
            for (&k, b) in ks.iter().zip(self.pools[g].allocate(ks.len()).expect("checked")) {
                hit.tables[g][k] = b;
                hit.loads.push(BlockCopy { hash: hashes[k], group: g as u32, block: b });
            }
        }
        Some(hit)
    }

    /// Takes the longest prefix of `hashes` that every group can resume from, using cached
    /// blocks and, where `in_store(group, k)`, blocks loaded from the store into new blocks.
    /// Falls back to cached blocks alone if the cache has no room for the loads.
    pub fn acquire_prefix(&mut self, hashes: &[BlockHash], in_store: impl Fn(usize, usize) -> bool) -> PrefixHit {
        let found: Vec<Vec<Option<u32>>> = self.pools.iter().map(|p| hashes.iter().map(|h| p.lookup(h)).collect()).collect();
        let with_store = self.deepest(hashes.len(), |g, k| found[g][k].is_some() || in_store(g, k));
        let hit = match self.take_prefix(hashes, &found, with_store) {
            Some(hit) => hit,
            None => {
                let cached = self.deepest(hashes.len(), |g, k| found[g][k].is_some());
                self.take_prefix(hashes, &found, cached).expect("a cached prefix needs no new blocks")
            }
        };
        self.note_evictions();
        hit
    }

    /// Leading entries of `hashes` the primary group holds, without taking them.
    pub fn cached_prefix_len(&self, hashes: &[BlockHash]) -> usize {
        let p = &self.pools[self.primary];
        hashes.iter().take_while(|h| p.lookup(h).is_some()).count()
    }

    pub fn can_allocate(&self, n: usize) -> bool {
        self.pools.iter().all(|p| p.can_allocate(n))
    }

    /// `n` more entries for every table, or `None` (and nothing taken) if a group lacks room.
    pub fn allocate(&mut self, n: usize) -> Option<Tables> {
        if !self.can_allocate(n) {
            return None;
        }
        let t = self.pools.iter_mut().map(|p| p.allocate(n).expect("checked")).collect();
        self.note_evictions();
        Some(t)
    }

    pub fn release(&mut self, tables: &Tables) {
        self.release_to(tables, &[]);
    }

    /// As `release`, with the cached blocks of entry `k` freed to `fates[k]` (the default past
    /// its end).
    pub fn release_to(&mut self, tables: &Tables, fates: &[Fate]) {
        for (p, t) in self.pools.iter_mut().zip(tables) {
            let (live, to): (Vec<u32>, Vec<Fate>) = t.iter().enumerate().filter(|(_, &b)| b != NULL_BLOCK).map(|(k, &b)| (b, fates.get(k).copied().unwrap_or_default())).unzip();
            p.release_to(&live, &to);
        }
    }

    /// What the primary group knows of each entry of `tables` that is the cached block of its
    /// hash.
    pub fn cached_entries(&self, tables: &Tables) -> Vec<Option<Cached>> {
        let p = &self.pools[self.primary];
        tables[self.primary].iter().map(|&b| if b == NULL_BLOCK { None } else { p.cached(b) }).collect()
    }

    /// The primary group's free cached blocks whose room is taken first, at most `n`.
    pub fn next_reused(&self, n: usize) -> Vec<(Cached, Fate)> {
        self.pools[self.primary].next_reused(n)
    }

    /// Gives the free cached blocks of `hash` in every group another fate.
    pub fn refate(&mut self, hash: &BlockHash, fate: Fate) {
        self.pools.iter_mut().for_each(|p| p.refate(hash, fate));
    }

    /// Sets the time blocks registered from now on are born at.
    pub fn set_time(&mut self, now_ms: u64) {
        self.pools.iter_mut().for_each(|p| p.now_ms = now_ms);
    }

    /// Cached blocks of the primary group reused for something else so far.
    pub fn evictions(&self) -> u64 {
        self.evicted_blocks[self.primary]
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

    /// Records that entry `k` of `tables`, now full and computed, holds `hash`, which follows
    /// `parent` (`None` for a sequence's first block).
    pub fn register(&mut self, tables: &Tables, k: usize, hash: BlockHash, parent: Option<BlockHash>) {
        for (g, (p, t)) in self.pools.iter_mut().zip(tables).enumerate() {
            if t[k] != NULL_BLOCK && p.register(t[k], hash, parent, k) && g == self.primary && self.publish_events {
                // Extend the last event when it ends with this block's parent.
                match self.events.last_mut() {
                    Some(KvEvent::BlockStored { block_hashes, medium: Medium::Device, .. }) if parent.is_some() && block_hashes.last() == parent.as_ref() => block_hashes.push(hash),
                    _ => self.events.push(KvEvent::BlockStored { block_hashes: vec![hash], parent_block_hash: parent, medium: Medium::Device }),
                }
            }
        }
    }
}

/// What a KV cache is sized from.
#[derive(Clone, Copy, Debug)]
pub struct KvBudget {
    pub bytes: usize,
    pub block_size: usize,
    /// Blocks each group keeps beyond its count (the executor's probe batch).
    pub probe_blocks: usize,
    /// Most sequences and most tokens in a step, which bound what a window group holds.
    pub max_num_seqs: usize,
    pub max_num_batched_tokens: usize,
}

impl KvBudget {
    /// Blocks a window group holds at most: per sequence its window, the block it writes, one its
    /// step straddles and one given back but still read by the step in flight; and the tokens of
    /// the step scheduled and the one in flight.
    fn window_blocks(&self, window: usize) -> usize {
        self.max_num_seqs * (window.div_ceil(self.block_size) + 3) + 2 * self.max_num_batched_tokens.div_ceil(self.block_size)
    }
}

/// Groups `layers` by kind; returns the kinds, each layer's group and each group's block bytes.
fn group_layers(layers: &[(KvKind, usize)], bs: usize) -> (Vec<KvKind>, Vec<usize>, Vec<usize>) {
    let mut kinds: Vec<KvKind> = Vec::new();
    let mut layer_group = Vec::with_capacity(layers.len());
    for &(kind, _) in layers {
        let g = kinds.iter().position(|&k| k == kind).unwrap_or_else(|| {
            kinds.push(kind);
            kinds.len() - 1
        });
        layer_group.push(g);
    }
    let block_bytes = (0..kinds.len()).map(|g| layers.iter().zip(&layer_group).filter(|(_, &lg)| lg == g).map(|(l, _)| l.1 * bs).sum()).collect();
    (kinds, layer_group, block_bytes)
}

/// Groups layers by the kind of KV state they keep and splits `budget.bytes` between the groups.
/// `layers` gives each layer's kind and its KV bytes per token. Returns the groups and each
/// layer's group.
///
/// A window group gets what its sequences can hold at most ([`KvBudget::window_blocks`]), and
/// full-attention groups the rest, all the same count. With no full-attention group, or a cache
/// too small for that, every group gets the same count.
pub fn plan_groups(layers: &[(KvKind, usize)], budget: &KvBudget) -> anyhow::Result<(Vec<GroupSpec>, Vec<usize>)> {
    let (kinds, layer_group, block_bytes) = group_layers(layers, budget.block_size);
    let p = budget.probe_blocks;
    let equal = (budget.bytes / block_bytes.iter().sum::<usize>()).saturating_sub(p);
    anyhow::ensure!(equal > 0, "KV cache of {} bytes is too small for this model", budget.bytes);
    let mut num: Vec<usize> = kinds.iter().map(|&k| match k {
        KvKind::Window(w) if kinds.contains(&KvKind::Full) => budget.window_blocks(w).min(equal),
        _ => equal,
    }).collect();
    let (window_bytes, full_bytes) = kinds.iter().zip(&num).zip(&block_bytes).fold((0, 0), |(w, f), ((&k, &n), &bb)| if k == KvKind::Full { (w, f + bb) } else { (w + (n + p) * bb, f) });
    if full_bytes > 0 {
        let full = ((budget.bytes - window_bytes) / full_bytes).saturating_sub(p);
        kinds.iter().zip(&mut num).filter(|(&k, _)| k == KvKind::Full).for_each(|(_, n)| *n = full);
    }
    Ok((kinds.into_iter().zip(num).map(|(kind, num_blocks)| GroupSpec { kind, num_blocks }).collect(), layer_group))
}

/// The bytes `plan_groups` turns into `tokens` in each full-attention group (`budget.bytes` is
/// not read).
pub fn kv_bytes(layers: &[(KvKind, usize)], tokens: usize, budget: &KvBudget) -> usize {
    let (kinds, _, block_bytes) = group_layers(layers, budget.block_size);
    let n = tokens.div_ceil(budget.block_size);
    let has_full = kinds.contains(&KvKind::Full);
    kinds
        .iter()
        .zip(&block_bytes)
        .map(|(&k, bb)| {
            let blocks = match k {
                KvKind::Window(w) if has_full => budget.window_blocks(w).min(n),
                _ => n,
            };
            (blocks + budget.probe_blocks) * bb
        })
        .sum()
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
            c.register(&t, k, *h, None);
        }
        // A query at 20 sees positions 15..=20: blocks 3 (12..16) and up.
        let freed = c.trim(&mut t, 20);
        assert_eq!((freed[0].len(), freed[1].len()), (0, 3));
        assert_eq!(&t[1][..3], &[NULL_BLOCK; 3]);
        c.release(&freed);
        c.release(&t);
        assert!(c.all_free());
        // All five blocks are still cached in both groups.
        let got = c.acquire_prefix(&hs, |_, _| false).tables;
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
            c.register(&partial, k, *h, None);
        }
        c.release(&t);
        // Resuming at block 5 or 4 needs window block 3; at block 3 it needs blocks 1 and 2.
        let got = c.acquire_prefix(&hs, |_, _| false).tables;
        assert_eq!((got[0].len(), &got[1][..]), (3, &[NULL_BLOCK, t[1][1], t[1][2]][..]));
    }

    /// Loads into new blocks must not take the cached blocks the same prefix reuses: every
    /// cached block is held before any load block is allocated.
    #[test]
    fn loads_never_take_the_prefix_cached_blocks() {
        let mut c = KvCache::new(4, &[GroupSpec { kind: KvKind::Full, num_blocks: 4 }], true);
        let hs = hashes(4);
        // Blocks 1..4 of the prefix are cached (and free); block 0 is only in the store.
        let t = c.allocate(4).unwrap();
        for k in 1..4 {
            c.register(&t, k, hs[k], Some(hs[k - 1]));
        }
        let lost = t[0][0];
        c.release(&t);
        let hit = c.acquire_prefix(&hs, |_, k| k == 0);
        assert_eq!(hit.num_blocks(), 4);
        assert_eq!(hit.loads.len(), 1);
        assert_eq!(hit.loads[0].block, lost);
        assert_eq!(&hit.tables[0][1..], &t[0][1..]);
        // With no room for the load, the hit falls back to what is cached: nothing here.
        let mut c2 = KvCache::new(4, &[GroupSpec { kind: KvKind::Full, num_blocks: 3 }], true);
        let t2 = c2.allocate(3).unwrap();
        for k in 1..4 {
            c2.register(&t2, k - 1, hs[k], None);
        }
        c2.release(&t2);
        assert_eq!(c2.acquire_prefix(&hs, |_, k| k == 0).num_blocks(), 0);
    }

    fn budget(bytes: usize) -> KvBudget {
        KvBudget { bytes, block_size: 16, probe_blocks: 2, max_num_seqs: 4, max_num_batched_tokens: 64 }
    }

    #[test]
    fn window_groups_get_what_their_sequences_hold() {
        let layers = [(KvKind::Full, 100), (KvKind::Window(128), 100), (KvKind::Full, 100), (KvKind::Window(128), 100)];
        let (groups, layer_group) = plan_groups(&layers, &budget(64_000_000)).unwrap();
        assert_eq!(layer_group, vec![0, 1, 0, 1]);
        // 4 sequences of 128 / 16 + 3 blocks and two steps of 64 / 16; the full group takes the
        // rest of 64e6 / 3200-byte blocks, less 2 probe blocks in each group.
        assert_eq!(groups.iter().map(|g| g.num_blocks).collect::<Vec<_>>(), vec![20_000 - 52 - 4, 52]);
        assert_eq!(kv_bytes(&layers, (20_000 - 56) * 16, &budget(0)), 64_000_000);
    }

    #[test]
    fn sizing_is_unchanged_without_window_layers() {
        let layers = [(KvKind::Full, 100), (KvKind::Full, 100)];
        let (groups, _) = plan_groups(&layers, &budget(64_000_000)).unwrap();
        assert_eq!(groups, vec![GroupSpec { kind: KvKind::Full, num_blocks: 19_998 }]);
        assert_eq!(kv_bytes(&layers, 19_998 * 16, &budget(0)), 64_000_000);
    }

    #[test]
    fn small_caches_and_window_only_models_split_evenly() {
        let mixed = [(KvKind::Full, 100), (KvKind::Window(128), 100)];
        // 20 blocks a group is less than the window group's 52.
        let (groups, _) = plan_groups(&mixed, &budget(64_000)).unwrap();
        assert_eq!(groups.iter().map(|g| g.num_blocks).collect::<Vec<_>>(), vec![18, 18]);
        assert_eq!(kv_bytes(&mixed, 18 * 16, &budget(0)), 64_000);
        let window = [(KvKind::Window(128), 100)];
        assert_eq!(plan_groups(&window, &budget(64_000_000)).unwrap().0[0].num_blocks, 39_998);
    }
}
