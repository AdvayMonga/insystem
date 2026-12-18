//! One pool of KV blocks with prefix caching.
//!
//! A full block is identified by a hash chained over its parent block's hash and its own tokens
//! (see `insystem_kvkey`), so equal hashes mean equal prefixes. A block whose reference count
//! drops to zero goes to the tail of an LRU free list but keeps its hash: a later request with
//! the same prefix takes it back off the list. Allocation pops the head of the list (the least
//! recently freed block) and drops its hash.

use std::collections::HashMap;

use insystem_kvkey::BlockHash;

const NIL: u32 = u32::MAX;

/// A cached block taken for reuse: its hash, the hash before it, and the block, whose contents
/// stay intact until the step it was allocated for runs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Evicted {
    pub hash: BlockHash,
    pub parent: Option<BlockHash>,
    pub block: u32,
}

#[derive(Clone, Copy)]
struct Block {
    ref_cnt: u32,
    hash: Option<BlockHash>,
    parent: Option<BlockHash>,
    prev: u32,
    next: u32,
    in_free: bool,
}

pub struct BlockPool {
    blocks: Vec<Block>,
    head: u32,
    tail: u32,
    num_free: usize,
    cached: HashMap<BlockHash, u32>,
    pub prefix_caching: bool,
    /// Cached blocks reused since the last `take_evicted`.
    evicted: Vec<Evicted>,
}

impl BlockPool {
    pub fn new(num_blocks: usize, prefix_caching: bool) -> Self {
        let mut m = Self {
            blocks: vec![Block { ref_cnt: 0, hash: None, parent: None, prev: NIL, next: NIL, in_free: false }; num_blocks],
            head: NIL,
            tail: NIL,
            num_free: 0,
            cached: HashMap::new(),
            prefix_caching,
            evicted: Vec::new(),
        };
        for b in 0..num_blocks as u32 {
            m.push_tail(b);
        }
        m
    }

    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }
    pub fn num_free(&self) -> usize {
        self.num_free
    }
    pub fn num_cached(&self) -> usize {
        self.cached.len()
    }

    fn push_tail(&mut self, b: u32) {
        let blk = &mut self.blocks[b as usize];
        debug_assert!(!blk.in_free);
        blk.in_free = true;
        blk.prev = self.tail;
        blk.next = NIL;
        if self.tail != NIL {
            self.blocks[self.tail as usize].next = b;
        } else {
            self.head = b;
        }
        self.tail = b;
        self.num_free += 1;
    }

    fn unlink(&mut self, b: u32) {
        let Block { prev, next, in_free, .. } = self.blocks[b as usize];
        debug_assert!(in_free);
        if prev != NIL {
            self.blocks[prev as usize].next = next;
        } else {
            self.head = next;
        }
        if next != NIL {
            self.blocks[next as usize].prev = prev;
        } else {
            self.tail = prev;
        }
        let blk = &mut self.blocks[b as usize];
        blk.in_free = false;
        blk.prev = NIL;
        blk.next = NIL;
        self.num_free -= 1;
    }

    /// The cached block holding `hash`, if any.
    pub fn lookup(&self, hash: &BlockHash) -> Option<u32> {
        if !self.prefix_caching {
            return None;
        }
        self.cached.get(hash).copied()
    }

    /// Takes a reference on a block (a prefix hit), taking it off the free list if needed.
    pub fn acquire(&mut self, b: u32) {
        if self.blocks[b as usize].in_free {
            self.unlink(b);
        }
        self.blocks[b as usize].ref_cnt += 1;
    }

    pub fn can_allocate(&self, n: usize) -> bool {
        self.num_free >= n
    }

    pub fn allocate(&mut self, n: usize) -> Option<Vec<u32>> {
        if self.num_free < n {
            return None;
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let b = self.head;
            self.unlink(b);
            let blk = &mut self.blocks[b as usize];
            if let Some(h) = blk.hash.take() {
                if self.cached.get(&h) == Some(&b) {
                    self.cached.remove(&h);
                    self.evicted.push(Evicted { hash: h, parent: blk.parent, block: b });
                }
            }
            blk.ref_cnt = 1;
            out.push(b);
        }
        Some(out)
    }

    /// Drops one reference on each block. Blocks are released in reverse so a sequence's tail
    /// blocks are evicted before its shared head blocks.
    pub fn release(&mut self, blocks: &[u32]) {
        self.release_keeping(blocks, usize::MAX);
    }

    /// As `release`, but cached blocks from index `keep` on are reused first, the last of them
    /// before the others.
    pub fn release_keeping(&mut self, blocks: &[u32], keep: usize) {
        let keep = keep.min(blocks.len());
        for (i, &b) in blocks[..keep].iter().enumerate().rev().chain(blocks.iter().enumerate().skip(keep)) {
            let blk = &mut self.blocks[b as usize];
            debug_assert!(blk.ref_cnt > 0);
            blk.ref_cnt -= 1;
            if blk.ref_cnt == 0 {
                if blk.hash.is_none() || i >= keep {
                    // Uncached blocks go to the head: they are reused first.
                    self.push_head(b);
                } else {
                    self.push_tail(b);
                }
            }
        }
    }

    fn push_head(&mut self, b: u32) {
        let old = self.head;
        let blk = &mut self.blocks[b as usize];
        blk.in_free = true;
        blk.prev = NIL;
        blk.next = old;
        if old != NIL {
            self.blocks[old as usize].prev = b;
        } else {
            self.tail = b;
        }
        self.head = b;
        self.num_free += 1;
    }

    /// Records the hash of a block that has just become full and computed. Returns whether the
    /// hash is new to the pool.
    pub fn register(&mut self, block: u32, hash: BlockHash, parent: Option<BlockHash>) -> bool {
        if !self.prefix_caching || self.cached.contains_key(&hash) {
            return false;
        }
        self.blocks[block as usize].hash = Some(hash);
        self.blocks[block as usize].parent = parent;
        self.cached.insert(hash, block);
        true
    }

    /// Cached blocks taken for reuse since the last call.
    pub fn take_evicted(&mut self) -> Vec<Evicted> {
        std::mem::take(&mut self.evicted)
    }

    /// Drops every cached hash (the blocks themselves stay where they are).
    pub fn reset_prefix_cache(&mut self) {
        for (_, b) in self.cached.drain() {
            self.blocks[b as usize].hash = None;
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
        m.register(a[0], hs[0], None);
        m.register(a[1], hs[1], Some(hs[0]));
        m.release(&a);
        assert_eq!(m.num_free(), 8);
        assert_eq!(hs.iter().map(|h| m.lookup(h)).collect::<Vec<_>>(), vec![Some(a[0]), Some(a[1])]);
        m.acquire(a[0]);
        m.acquire(a[1]);
        assert_eq!(m.num_free(), 6);
    }

    #[test]
    fn allocation_evicts_lru_cached_blocks() {
        let mut m = BlockPool::new(2, true);
        let a = m.allocate(2).unwrap();
        m.register(a[0], BlockHash(11), None);
        m.register(a[1], BlockHash(22), None);
        m.release(&a);
        let b = m.allocate(2).unwrap();
        assert_eq!(b.len(), 2);
        assert_eq!(m.num_cached(), 0);
    }
}
