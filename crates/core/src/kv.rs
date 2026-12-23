//! One pool of KV blocks with prefix caching.
//!
//! A full block is identified by a hash chained over its parent block's hash and its own tokens
//! (see `insystem_kvkey`), so equal hashes mean equal prefixes. A block whose reference count
//! drops to zero is free but keeps its hash: a later request with the same prefix takes it
//! back. Allocation takes free blocks with no hash first, then cached ones, lowest rank first
//! and the earliest freed among equals, and drops their hashes.

use std::collections::{BTreeSet, HashMap};

use insystem_kvkey::BlockHash;

/// A cached block taken for reuse: its hash, the hash before it, and the block, whose contents
/// stay intact until the step it was allocated for runs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Evicted {
    pub hash: BlockHash,
    pub parent: Option<BlockHash>,
    pub block: u32,
    /// It was freed not to be saved.
    pub discard: bool,
}

/// What becomes of a cached block once it is free.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Fate {
    /// Free cached blocks are reused lowest rank first.
    pub rank: i64,
    /// When its room is taken it is not saved to the block store.
    pub discard: bool,
}

/// What the pool knows of a cached block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cached {
    pub hash: BlockHash,
    /// Times a later request's prefix found it.
    pub hits: u32,
    /// The pool's time when it was registered.
    pub born_ms: u64,
    /// Sequences holding it.
    pub holders: u32,
    /// Blocks before it in its prefix.
    pub depth: u32,
}

#[derive(Clone, Copy)]
struct Block {
    ref_cnt: u32,
    hash: Option<BlockHash>,
    parent: Option<BlockHash>,
    hits: u32,
    born_ms: u64,
    discard: bool,
    /// Blocks before it in the prefix it was registered in.
    depth: u32,
    /// Its place among the free cached blocks, while it is one.
    place: Option<(i64, u64)>,
}

pub struct BlockPool {
    blocks: Vec<Block>,
    /// Free blocks with no hash, the last freed taken first.
    plain: Vec<u32>,
    /// Free cached blocks by rank, then by when they were freed.
    ranked: BTreeSet<(i64, u64, u32)>,
    freed: u64,
    cached: HashMap<BlockHash, u32>,
    pub prefix_caching: bool,
    /// The time blocks registered now are born at.
    pub now_ms: u64,
    /// Cached blocks reused since the last `take_evicted`.
    evicted: Vec<Evicted>,
}

impl BlockPool {
    pub fn new(num_blocks: usize, prefix_caching: bool) -> Self {
        Self {
            blocks: vec![Block { ref_cnt: 0, hash: None, parent: None, hits: 0, born_ms: 0, discard: false, depth: 0, place: None }; num_blocks],
            plain: (0..num_blocks as u32).rev().collect(),
            ranked: BTreeSet::new(),
            freed: 0,
            cached: HashMap::new(),
            prefix_caching,
            now_ms: 0,
            evicted: Vec::new(),
        }
    }

    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }
    pub fn num_free(&self) -> usize {
        self.plain.len() + self.ranked.len()
    }
    pub fn num_cached(&self) -> usize {
        self.cached.len()
    }

    /// The cached block holding `hash`, if any.
    pub fn lookup(&self, hash: &BlockHash) -> Option<u32> {
        if !self.prefix_caching {
            return None;
        }
        self.cached.get(hash).copied()
    }

    /// What the pool knows of block `b`, if it is the cached block of its hash.
    pub fn cached(&self, b: u32) -> Option<Cached> {
        let blk = &self.blocks[b as usize];
        let hash = blk.hash?;
        Some(Cached { hash, hits: blk.hits, born_ms: blk.born_ms, holders: blk.ref_cnt, depth: blk.depth })
    }

    /// Takes a reference on a cached block a prefix found, taking it out of the free blocks if
    /// it is one.
    pub fn acquire(&mut self, b: u32) {
        let blk = &mut self.blocks[b as usize];
        if let Some((rank, at)) = blk.place.take() {
            self.ranked.remove(&(rank, at, b));
        }
        blk.discard = false;
        blk.ref_cnt += 1;
        blk.hits += 1;
    }

    pub fn can_allocate(&self, n: usize) -> bool {
        self.num_free() >= n
    }

    pub fn allocate(&mut self, n: usize) -> Option<Vec<u32>> {
        if self.num_free() < n {
            return None;
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let b = match self.plain.pop() {
                Some(b) => b,
                None => self.ranked.pop_first().expect("counted").2,
            };
            let blk = &mut self.blocks[b as usize];
            blk.place = None;
            if let Some(h) = blk.hash.take() {
                self.cached.remove(&h);
                self.evicted.push(Evicted { hash: h, parent: blk.parent, block: b, discard: blk.discard });
            }
            blk.discard = false;
            blk.ref_cnt = 1;
            blk.hits = 0;
            out.push(b);
        }
        Some(out)
    }

    /// Drops one reference on each block; those left with none are free, the cached ones at
    /// rank 0, to be saved.
    pub fn release(&mut self, blocks: &[u32]) {
        self.release_to(blocks, &[]);
    }

    /// As `release`, with block `i` freed to `fates[i]` (the default past its end). Among equal
    /// ranks a sequence's last blocks are reused before its first.
    pub fn release_to(&mut self, blocks: &[u32], fates: &[Fate]) {
        for (i, &b) in blocks.iter().enumerate().rev() {
            let blk = &mut self.blocks[b as usize];
            debug_assert!(blk.ref_cnt > 0);
            blk.ref_cnt -= 1;
            if blk.ref_cnt > 0 {
                continue;
            }
            if blk.hash.is_none() {
                self.plain.push(b);
                continue;
            }
            let fate = fates.get(i).copied().unwrap_or_default();
            blk.discard = fate.discard;
            let place = (fate.rank, self.freed);
            self.freed += 1;
            blk.place = Some(place);
            self.ranked.insert((place.0, place.1, b));
        }
    }

    /// Records the hash of a block that has just become full and computed. Returns whether the
    /// hash is new to the pool.
    pub fn register(&mut self, block: u32, hash: BlockHash, parent: Option<BlockHash>, depth: usize) -> bool {
        if !self.prefix_caching || self.cached.contains_key(&hash) {
            return false;
        }
        let blk = &mut self.blocks[block as usize];
        blk.hash = Some(hash);
        blk.parent = parent;
        blk.born_ms = self.now_ms;
        blk.depth = depth as u32;
        self.cached.insert(hash, block);
        true
    }

    /// The free cached blocks whose room is taken first, at most `n` in that order: what the
    /// pool knows of each, and its fate.
    pub fn next_reused(&self, n: usize) -> Vec<(Cached, Fate)> {
        self.ranked.iter().take(n).filter_map(|&(rank, _, b)| Some((self.cached(b)?, Fate { rank, discard: self.blocks[b as usize].discard }))).collect()
    }

    /// Gives the cached block of `hash` another fate, if it is free.
    pub fn refate(&mut self, hash: &BlockHash, fate: Fate) {
        let Some(&b) = self.cached.get(hash) else { return };
        let blk = &mut self.blocks[b as usize];
        let Some((rank, at)) = blk.place else { return };
        self.ranked.remove(&(rank, at, b));
        self.ranked.insert((fate.rank, at, b));
        blk.place = Some((fate.rank, at));
        blk.discard = fate.discard;
    }

    /// Cached blocks taken for reuse since the last call.
    pub fn take_evicted(&mut self) -> Vec<Evicted> {
        std::mem::take(&mut self.evicted)
    }

    /// Every block holding a cached prefix: free ones in the order they are reused, then those
    /// in use.
    pub fn cached_blocks(&self) -> Vec<Evicted> {
        let free = self.ranked.iter().map(|&(_, _, b)| b);
        let in_use = self.cached.values().copied().filter(|&b| self.blocks[b as usize].place.is_none());
        free.chain(in_use)
            .filter_map(|b| {
                let blk = &self.blocks[b as usize];
                let h = blk.hash.filter(|h| self.cached.get(h) == Some(&b))?;
                Some(Evicted { hash: h, parent: blk.parent, block: b, discard: blk.discard })
            })
            .collect()
    }

    /// Drops every cached hash (the blocks themselves stay where they are).
    pub fn reset_prefix_cache(&mut self) {
        for (_, b) in self.cached.drain() {
            let blk = &mut self.blocks[b as usize];
            blk.hash = None;
            blk.hits = 0;
            if let Some((rank, at)) = blk.place.take() {
                self.ranked.remove(&(rank, at, b));
                self.plain.push(b);
            }
        }
        self.evicted.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_hit_after_release() {
        let mut m = BlockPool::new(8, true);
        let toks: Vec<u32> = (0..10).collect();
        let hs = insystem_kvkey::block_hashes(insystem_kvkey::root("m"), &toks, 4);
        let a = m.allocate(3).unwrap();
        m.register(a[0], hs[0], None, 0);
        m.register(a[1], hs[1], Some(hs[0]), 0);
        m.release(&a);
        assert_eq!(m.num_free(), 8);
        assert_eq!(hs.iter().map(|h| m.lookup(h)).collect::<Vec<_>>(), vec![Some(a[0]), Some(a[1])]);
        m.acquire(a[0]);
        m.acquire(a[1]);
        assert_eq!(m.num_free(), 6);
    }

    #[test]
    fn cached_blocks_come_least_recent_first() {
        let mut m = BlockPool::new(4, true);
        let a = m.allocate(2).unwrap();
        m.register(a[0], BlockHash(1), None, 0);
        m.register(a[1], BlockHash(2), Some(BlockHash(1)), 0);
        m.release(&a);
        let b = m.allocate(1).unwrap();
        m.register(b[0], BlockHash(3), None, 0);
        // Released in reverse: block 2 is evicted before block 1; block 3 is still in use.
        let order: Vec<u64> = m.cached_blocks().iter().map(|e| e.hash.0 as u64).collect();
        assert_eq!(order, vec![2, 1, 3]);
        assert_eq!(m.cached_blocks()[0].parent, Some(BlockHash(1)));
    }

    #[test]
    fn allocation_evicts_lru_cached_blocks() {
        let mut m = BlockPool::new(2, true);
        let a = m.allocate(2).unwrap();
        m.register(a[0], BlockHash(11), None, 0);
        m.register(a[1], BlockHash(22), None, 0);
        m.release(&a);
        let b = m.allocate(2).unwrap();
        assert_eq!(b.len(), 2);
        assert_eq!(m.num_cached(), 0);
    }

    #[test]
    fn free_cached_blocks_are_reused_lowest_rank_first() {
        let mut m = BlockPool::new(4, true);
        let a = m.allocate(4).unwrap();
        for (i, &b) in a.iter().enumerate() {
            m.register(b, BlockHash(10 + i as u128), None, 0);
        }
        m.release_to(&a, &[5, 1, 9].map(|rank| Fate { rank, discard: rank == 1 }));
        // The block with no rank given is at 0, then 1, 5, 9.
        assert_eq!(m.allocate(3).unwrap(), vec![a[3], a[1], a[0]]);
        assert_eq!(m.take_evicted().iter().map(|e| e.discard).collect::<Vec<_>>(), vec![false, true, false]);
        assert_eq!(m.lookup(&BlockHash(12)), Some(a[2]));
        // A prefix that finds a block counts a hit and takes it out of the free blocks.
        m.acquire(a[2]);
        assert_eq!(m.cached(a[2]).map(|c| (c.hits, c.holders)), Some((1, 1)));
        assert_eq!(m.num_free(), 0);
    }

    #[test]
    fn a_free_cached_block_can_be_given_another_fate() {
        let mut m = BlockPool::new(3, true);
        let a = m.allocate(3).unwrap();
        for (i, &b) in a.iter().enumerate() {
            m.register(b, BlockHash(10 + i as u128), None, i);
        }
        m.release_to(&a[..2], &[1, 2].map(|rank| Fate { rank, discard: false }));
        assert_eq!(m.next_reused(8).iter().map(|(c, f)| (c.depth, f.rank)).collect::<Vec<_>>(), [(0, 1), (1, 2)]);
        m.refate(&BlockHash(10), Fate { rank: 7, discard: true });
        // One still held keeps its fate for when it is freed.
        m.refate(&BlockHash(12), Fate { rank: -1, discard: true });
        assert_eq!(m.allocate(1).unwrap(), vec![a[1]]);
        assert_eq!(m.allocate(1).unwrap(), vec![a[0]]);
        assert_eq!(m.take_evicted().iter().map(|e| e.discard).collect::<Vec<_>>(), [false, true]);
    }

    #[test]
    fn a_block_taken_again_is_no_longer_one_to_discard() {
        let mut m = BlockPool::new(2, true);
        let a = m.allocate(2).unwrap();
        m.register(a[0], BlockHash(1), None, 0);
        m.register(a[1], BlockHash(2), Some(BlockHash(1)), 0);
        m.release_to(&a, &[Fate { rank: 0, discard: true }; 2]);
        assert_eq!(m.cached_blocks().iter().map(|e| e.discard).collect::<Vec<_>>(), vec![true, true]);
        m.acquire(a[0]);
        let of = |m: &BlockPool, h| m.cached_blocks().iter().find(|e| e.hash == BlockHash(h)).map(|e| e.discard);
        assert_eq!((of(&m, 1), of(&m, 2)), (Some(false), Some(true)));
    }
}
