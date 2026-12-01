//! Paged KV block allocator with prefix caching.
//!
//! Blocks hold `block_size` tokens. A full block is identified by a hash chained over its parent
//! block's hash and its own tokens, so equal hashes mean equal prefixes. A block whose reference
//! count drops to zero goes to the tail of an LRU free list but keeps its hash: a later request
//! with the same prefix takes it back off the list. Allocation pops the head of the list (the
//! least recently freed block) and drops its hash.

use std::collections::HashMap;

use insystem_kvkey::BlockHash;

const NIL: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct Block {
    ref_cnt: u32,
    hash: Option<BlockHash>,
    prev: u32,
    next: u32,
    in_free: bool,
}

pub struct BlockManager {
    pub block_size: usize,
    blocks: Vec<Block>,
    head: u32,
    tail: u32,
    num_free: usize,
    cached: HashMap<BlockHash, u32>,
    pub prefix_caching: bool,
}

impl BlockManager {
    pub fn new(num_blocks: usize, block_size: usize, prefix_caching: bool) -> Self {
        let mut m = Self {
            block_size,
            blocks: vec![Block { ref_cnt: 0, hash: None, prev: NIL, next: NIL, in_free: false }; num_blocks],
            head: NIL,
            tail: NIL,
            num_free: 0,
            cached: HashMap::new(),
            prefix_caching,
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

    /// Takes a reference on the cached block of each hash in order, stopping at the first miss.
    pub fn acquire_prefix(&mut self, hashes: &[BlockHash]) -> Vec<u32> {
        let mut blocks = Vec::new();
        if !self.prefix_caching {
            return blocks;
        }
        for h in hashes {
            let Some(&b) = self.cached.get(h) else { break };
            if self.blocks[b as usize].in_free {
                self.unlink(b);
            }
            self.blocks[b as usize].ref_cnt += 1;
            blocks.push(b);
        }
        blocks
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
        for &b in blocks.iter().rev() {
            let blk = &mut self.blocks[b as usize];
            debug_assert!(blk.ref_cnt > 0);
            blk.ref_cnt -= 1;
            if blk.ref_cnt == 0 {
                if blk.hash.is_none() {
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

    /// Records the hash of a block that has just become full and computed.
    pub fn register(&mut self, block: u32, hash: BlockHash) {
        if !self.prefix_caching {
            return;
        }
        if self.cached.contains_key(&hash) {
            return;
        }
        self.blocks[block as usize].hash = Some(hash);
        self.cached.insert(hash, block);
    }

    /// Drops every cached hash (the blocks themselves stay where they are).
    pub fn reset_prefix_cache(&mut self) {
        for (_, b) in self.cached.drain() {
            self.blocks[b as usize].hash = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_hit_after_release() {
        let mut m = BlockManager::new(8, 4, true);
        let toks: Vec<u32> = (0..10).collect();
        let hs = insystem_kvkey::block_hashes(insystem_kvkey::root("m"), &toks, 4);
        let a = m.allocate(3).unwrap();
        m.register(a[0], hs[0]);
        m.register(a[1], hs[1]);
        m.release(&a);
        assert_eq!(m.num_free(), 8);
        assert_eq!(m.acquire_prefix(&hs), vec![a[0], a[1]]);
        assert_eq!(m.num_free(), 6);
        assert_eq!(m.acquire_prefix(&hs[..1]), vec![a[0]]);
    }

    #[test]
    fn allocation_evicts_lru_cached_blocks() {
        let mut m = BlockManager::new(2, 2, true);
        let a = m.allocate(2).unwrap();
        m.register(a[0], BlockHash(11));
        m.register(a[1], BlockHash(22));
        m.release(&a);
        let b = m.allocate(2).unwrap();
        assert_eq!(b.len(), 2);
        assert_eq!(m.num_cached(), 0);
    }
}
