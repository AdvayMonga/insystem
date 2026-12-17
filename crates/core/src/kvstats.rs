//! Counters of where admitted prompts found their KV blocks, and a ghost list of the blocks the
//! cache gave up, which tells how far back a later request reached for one.

use std::collections::{HashMap, VecDeque};

use insystem_kvkey::BlockHash;
use serde::Serialize;

/// Ghost entries kept at most (about 100 MB).
const MAX_GHOST: usize = 1 << 21;

/// Reuse distances of up to `2^b` device evictions fall in bucket `b`.
pub const DISTANCE_BUCKETS: usize = 24;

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
    /// `reuse_distance[b]`: blocks asked for again after up to `2^b` device evictions.
    pub reuse_distance: Vec<u64>,
    pub reuse_distance_sum: u64,
}

impl KvStats {
    pub fn observe_distance(&mut self, d: u64) {
        if self.reuse_distance.is_empty() {
            self.reuse_distance = vec![0; DISTANCE_BUCKETS];
        }
        let b = (u64::BITS - d.max(1).saturating_sub(1).leading_zeros()) as usize;
        self.reuse_distance[b.min(DISTANCE_BUCKETS - 1)] += 1;
        self.reuse_distance_sum += d;
    }
}

/// The primary group's evicted block hashes, each with the eviction count when it left.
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

    pub fn evicted(&mut self, hash: BlockHash) {
        self.evictions += 1;
        self.at.insert(hash, self.evictions);
        self.order.push_back((hash, self.evictions));
        while self.order.len() > self.cap {
            let (h, t) = self.order.pop_front().expect("non-empty");
            if self.at.get(&h) == Some(&t) {
                self.at.remove(&h);
            }
        }
    }

    /// Evictions since `hash` left the cache, forgetting it; `None` if it is not held.
    pub fn reused(&mut self, hash: &BlockHash) -> Option<u64> {
        self.at.remove(hash).map(|t| self.evictions - t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ghost_measures_evictions_since_and_forgets_the_oldest() {
        let mut g = Ghost::new(2);
        for i in 1..=3 {
            g.evicted(BlockHash(i));
        }
        assert_eq!(g.reused(&BlockHash(1)), None, "aged out");
        assert_eq!(g.reused(&BlockHash(2)), Some(1));
        assert_eq!(g.reused(&BlockHash(2)), None, "forgotten once reused");
        let mut s = KvStats::default();
        for d in [0, 1, 2, 3, 1 << 40] {
            s.observe_distance(d);
        }
        assert_eq!(&s.reuse_distance[..3], &[2, 1, 1]);
        assert_eq!(s.reuse_distance[DISTANCE_BUCKETS - 1], 1);
    }
}
