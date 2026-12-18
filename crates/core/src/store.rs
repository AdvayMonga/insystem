//! The core's index of the KV block store: a second tier, larger and slower than the executor's
//! cache, that keeps blocks after the cache has reused them.
//!
//! The core decides what the store holds: a cached block is saved when the cache reuses it for
//! something else, so the store keeps exactly what the cache gives up; when the store is full,
//! its least recently used entries are evicted. An entry is one block hash with the payload of
//! each group that saved it. The executor moves the bytes, as the step delta's `saves`, `loads`
//! and `evicts` say.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use insystem_kvkey::BlockHash;
use serde::{Deserialize, Serialize};

/// One block's bytes in one group, moved between the cache and the store.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockCopy {
    pub hash: BlockHash,
    pub group: u32,
    pub block: u32,
}

/// A change in which prefixes an engine can serve, in the shape vLLM publishes (`BlockStored`,
/// `BlockRemoved`, `AllBlocksCleared`), so cache-aware routers can consume it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum KvEvent {
    BlockStored { block_hashes: Vec<BlockHash>, parent_block_hash: Option<BlockHash>, medium: Medium },
    BlockRemoved { block_hashes: Vec<BlockHash>, medium: Medium },
    AllBlocksCleared,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Medium {
    /// The executor's KV cache.
    Device,
    /// The block store.
    Store,
}

/// A store index that one engine or several share. Engines sharing one see each other's
/// saves, so any of them can load a context another computed.
pub type StoreHandle = Arc<Mutex<StoreIndex>>;

pub struct StoreIndex {
    capacity: usize,
    /// Groups held for each hash.
    entries: HashMap<BlockHash, u64>,
    /// Hashes from least to most recently used; may hold stale duplicates, skipped on eviction.
    lru: VecDeque<(BlockHash, u64)>,
    tick: u64,
    last_use: HashMap<BlockHash, u64>,
}

impl StoreIndex {
    pub fn handle(capacity: usize) -> StoreHandle {
        Arc::new(Mutex::new(Self::new(capacity)))
    }

    pub fn new(capacity: usize) -> Self {
        Self { capacity, entries: HashMap::new(), lru: VecDeque::new(), tick: 0, last_use: HashMap::new() }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn is_enabled(&self) -> bool {
        self.capacity > 0
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn contains(&self, hash: &BlockHash, group: usize) -> bool {
        self.entries.get(hash).is_some_and(|m| m & (1 << group) != 0)
    }

    /// The groups an entry holds, as bits.
    pub fn groups(&self, hash: &BlockHash) -> u64 {
        self.entries.get(hash).copied().unwrap_or(0)
    }

    pub fn has_hash(&self, hash: &BlockHash) -> bool {
        self.entries.contains_key(hash)
    }

    /// Marks an entry as just used.
    pub fn touch(&mut self, hash: BlockHash) {
        if self.entries.contains_key(&hash) {
            self.tick += 1;
            self.last_use.insert(hash, self.tick);
            self.lru.push_back((hash, self.tick));
        }
    }

    /// Adds `groups` (a bit per group) under `hash`. Returns the hashes evicted to make room.
    pub fn insert(&mut self, hash: BlockHash, groups: u64) -> Vec<BlockHash> {
        let mut evicted = Vec::new();
        if !self.entries.contains_key(&hash) {
            while self.entries.len() >= self.capacity {
                let Some((h, t)) = self.lru.pop_front() else { break };
                if self.last_use.get(&h) == Some(&t) {
                    self.entries.remove(&h);
                    self.last_use.remove(&h);
                    evicted.push(h);
                }
            }
        }
        *self.entries.entry(hash).or_insert(0) |= groups;
        self.touch(hash);
        evicted
    }

    pub fn remove(&mut self, hash: &BlockHash) {
        self.entries.remove(hash);
        self.last_use.remove(hash);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evicts_least_recently_used() {
        let mut s = StoreIndex::new(2);
        let (a, b, c) = (BlockHash(1), BlockHash(2), BlockHash(3));
        assert!(s.insert(a, 0b11).is_empty());
        assert!(s.insert(b, 0b01).is_empty());
        s.touch(a);
        assert_eq!(s.insert(c, 0b01), vec![b]);
        assert!(s.contains(&a, 1) && !s.contains(&c, 1) && !s.has_hash(&b));
    }
}
