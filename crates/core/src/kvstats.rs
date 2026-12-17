//! Counters of where admitted prompts found their KV blocks, and a ghost list of the blocks the
//! cache gave up, which tells how far back a later request reached for one.

use std::collections::{HashMap, VecDeque};

use insystem_kvkey::BlockHash;
use serde::Serialize;

use crate::engine::Hist;

/// Ghost entries kept at most (about 100 MB).
const MAX_GHOST: usize = 1 << 21;

/// Upper bounds in evictions of `KvStats::reuse_distance`: powers of two to `2^22`.
pub const DISTANCE_BOUNDS: &[f64] = &[
    1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0, 4096.0, 8192.0, 16384.0, 32768.0, 65536.0, 131072.0, 262144.0, 524288.0, 1048576.0, 2097152.0, 4194304.0,
];

#[derive(Clone, Debug, Default, Serialize)]
pub struct KvStats {
    /// Prompt blocks of admitted requests, by where they were found.
    pub lookup_device: u64,
    pub lookup_store: u64,
    pub lookup_disk: u64,
    pub lookup_miss: u64,
    /// Prompt tokens computed again whose blocks this engine had computed and given up.
    pub recomputed_tokens: u64,
    /// Store entries dropped for room, from memory and from disk.
    pub store_evicted: u64,
    pub disk_evicted: u64,
    /// Primary-group evictions between a block leaving the cache and a request asking for it.
    pub reuse_distance: Hist,
}

impl KvStats {
    pub fn add(&mut self, o: &KvStats) {
        self.lookup_device += o.lookup_device;
        self.lookup_store += o.lookup_store;
        self.lookup_disk += o.lookup_disk;
        self.lookup_miss += o.lookup_miss;
        self.recomputed_tokens += o.recomputed_tokens;
        self.store_evicted += o.store_evicted;
        self.disk_evicted += o.disk_evicted;
        self.reuse_distance.add(&o.reuse_distance);
    }

    pub fn observe_distance(&mut self, d: u64) {
        self.reuse_distance.observe(DISTANCE_BOUNDS, d as f64);
    }
}

/// Evicted block hashes of every group, each with the primary group's eviction count when it
/// left; distances count the primary group's evictions.
pub struct Ghost {
    cap: usize,
    evictions: u64,
    order: VecDeque<(BlockHash, u64)>,
    at: HashMap<BlockHash, u64>,
}

impl Ghost {
    pub fn new(cap: usize) -> Self {
        Self { cap: cap.min(MAX_GHOST), evictions: 0, order: VecDeque::new(), at: HashMap::new() }
    }

    pub fn evicted(&mut self, hash: BlockHash, primary: bool) {
        self.evictions += primary as u64;
        self.at.insert(hash, self.evictions);
        self.order.push_back((hash, self.evictions));
        while self.order.len() > self.cap {
            let (h, t) = self.order.pop_front().expect("non-empty");
            if self.at.get(&h) == Some(&t) {
                self.at.remove(&h);
            }
        }
    }

    /// Primary evictions since `hash` left the cache; `None` if it is not held.
    pub fn distance(&self, hash: &BlockHash) -> Option<u64> {
        self.at.get(hash).map(|t| self.evictions - t)
    }

    pub fn forget(&mut self, hash: &BlockHash) {
        self.at.remove(hash);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ghost_measures_evictions_since_and_forgets_the_oldest() {
        let mut g = Ghost::new(2);
        for i in 1..=3 {
            g.evicted(BlockHash(i), true);
        }
        assert_eq!(g.distance(&BlockHash(1)), None, "aged out");
        assert_eq!(g.distance(&BlockHash(2)), Some(1));
        g.forget(&BlockHash(2));
        assert_eq!(g.distance(&BlockHash(2)), None);
        // Other groups' evictions are held but do not move the count.
        g.evicted(BlockHash(4), false);
        assert_eq!(g.distance(&BlockHash(4)), Some(0));
        let mut s = KvStats::default();
        for d in [0, 1, 2, 3, 1 << 40] {
            s.observe_distance(d);
        }
        assert_eq!(&s.reuse_distance.counts[..3], &[2, 1, 1]);
        assert_eq!(s.reuse_distance.counts[DISTANCE_BOUNDS.len()], 1);
    }
}
