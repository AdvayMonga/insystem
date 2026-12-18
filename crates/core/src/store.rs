//! The core's index of the KV block store: a second tier, larger and slower than the executor's
//! cache, that keeps blocks after the cache has reused them.
//!
//! The core decides what the store holds: a cached block is saved when the cache reuses it for
//! something else, so the store keeps exactly what the cache gives up; when the store is full,
//! its least recently used entries move to its disk tier, if it has one, and the disk tier's
//! least recently used entries are evicted. An entry is one block hash with the payload of
//! each group that saved it. The executor moves the bytes, as the step delta's `saves`, `spills`,
//! `loads` and `evicts` say.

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
    /// The block store's local-disk tier.
    Disk,
}

/// A store index that one engine or several share. Engines sharing one see each other's
/// saves, so any of them can load a context another computed.
pub type StoreHandle = Arc<Mutex<StoreIndex>>;

struct Entry {
    /// Groups held, a bit each.
    groups: u64,
    parent: Option<BlockHash>,
    on_disk: bool,
    /// 0 marks an entry demoted as dead.
    last_use: u64,
}

/// What an insert moved to make room.
#[derive(Debug, Default, PartialEq)]
pub struct Moves {
    /// Entries moved from host memory to disk, with their parents.
    pub spilled: Vec<(BlockHash, Option<BlockHash>)>,
    /// Entries dropped, with the tier they were in.
    pub evicted: Vec<(BlockHash, Medium)>,
}

/// A tier's entries from least to most recently used, with stale duplicates skipped on eviction.
#[derive(Default)]
struct Lru {
    capacity: usize,
    len: usize,
    order: VecDeque<(BlockHash, u64)>,
}

pub struct StoreIndex {
    entries: HashMap<BlockHash, Entry>,
    host: Lru,
    disk: Lru,
    tick: u64,
}

impl StoreIndex {
    pub fn handle(host: usize, disk: usize) -> StoreHandle {
        Arc::new(Mutex::new(Self::new(host, disk)))
    }

    /// An index of `host` entries in memory and `disk` more on disk behind them.
    pub fn new(host: usize, disk: usize) -> Self {
        let lru = |capacity| Lru { capacity, ..Default::default() };
        Self { entries: HashMap::new(), host: lru(host), disk: lru(if host > 0 { disk } else { 0 }), tick: 0 }
    }

    pub fn is_enabled(&self) -> bool {
        self.host.capacity > 0
    }

    /// Entries held, in both tiers.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Entries memory holds at most.
    pub fn capacity(&self) -> usize {
        self.host.capacity
    }

    /// Entries on disk.
    pub fn disk_len(&self) -> usize {
        self.disk.len
    }

    pub fn disk_capacity(&self) -> usize {
        self.disk.capacity
    }

    pub fn contains(&self, hash: &BlockHash, group: usize) -> bool {
        self.entries.get(hash).is_some_and(|e| e.groups & (1 << group) != 0)
    }

    /// The groups an entry holds, as bits.
    pub fn groups(&self, hash: &BlockHash) -> u64 {
        self.entries.get(hash).map_or(0, |e| e.groups)
    }

    pub fn has_hash(&self, hash: &BlockHash) -> bool {
        self.entries.contains_key(hash)
    }

    /// The tier an entry is in.
    pub fn medium(&self, hash: &BlockHash) -> Option<Medium> {
        self.entries.get(hash).map(|e| if e.on_disk { Medium::Disk } else { Medium::Store })
    }

    /// Marks an entry as just used.
    pub fn touch(&mut self, hash: BlockHash) {
        if let Some(e) = self.entries.get_mut(&hash) {
            self.tick += 1;
            e.last_use = self.tick;
            let lru = if e.on_disk { &mut self.disk } else { &mut self.host };
            lru.order.push_back((hash, self.tick));
        }
    }

    /// Makes an entry its tier's next to go; from memory it is dropped, not moved to disk.
    pub fn demote(&mut self, hash: BlockHash) {
        if let Some(e) = self.entries.get_mut(&hash) {
            e.last_use = 0;
            let lru = if e.on_disk { &mut self.disk } else { &mut self.host };
            lru.order.push_front((hash, 0));
        }
    }

    /// Adds `groups` under `hash` in memory, bringing an entry on disk back whole; returns what moved.
    pub fn insert(&mut self, hash: BlockHash, groups: u64, parent: Option<BlockHash>) -> Moves {
        let mut moves = Moves::default();
        match self.entries.get_mut(&hash) {
            Some(e) if !e.on_disk => e.groups |= groups,
            Some(e) => {
                e.groups |= groups;
                e.on_disk = false;
                e.last_use = u64::MAX;
                self.disk.len -= 1;
                self.make_room(1, &mut moves);
                self.host.len += 1;
            }
            None => {
                self.make_room(1, &mut moves);
                self.entries.insert(hash, Entry { groups, parent, on_disk: false, last_use: 0 });
                self.host.len += 1;
            }
        }
        self.touch(hash);
        moves
    }

    /// Frees memory for `n` entries not yet indexed; returns what moved.
    pub fn reserve(&mut self, n: usize) -> Moves {
        let mut moves = Moves::default();
        self.make_room(n.min(self.host.capacity), &mut moves);
        moves
    }

    /// Frees `n` memory slots: memory's least recently used entries go to disk, or are dropped.
    fn make_room(&mut self, n: usize, moves: &mut Moves) {
        while self.host.len + n > self.host.capacity {
            let Some(h) = self.pop_lru(false) else { return };
            if self.disk.capacity == 0 || self.entries[&h].last_use == 0 {
                self.entries.remove(&h);
                self.host.len -= 1;
                moves.evicted.push((h, Medium::Store));
                continue;
            }
            while self.disk.len >= self.disk.capacity {
                let Some(d) = self.pop_lru(true) else { break };
                self.entries.remove(&d);
                self.disk.len -= 1;
                moves.evicted.push((d, Medium::Disk));
            }
            let e = self.entries.get_mut(&h).expect("popped from the index");
            e.on_disk = true;
            self.host.len -= 1;
            self.disk.len += 1;
            moves.spilled.push((h, e.parent));
            self.touch(h);
        }
    }

    /// The least recently used entry of a tier, left in the index.
    fn pop_lru(&mut self, disk: bool) -> Option<BlockHash> {
        let lru = if disk { &mut self.disk } else { &mut self.host };
        while let Some((h, t)) = lru.order.pop_front() {
            if self.entries.get(&h).is_some_and(|e| e.last_use == t && e.on_disk == disk) {
                return Some(h);
            }
        }
        None
    }

    /// Drops an entry; returns the tier it was in.
    pub fn remove(&mut self, hash: &BlockHash) -> Option<Medium> {
        let e = self.entries.remove(hash)?;
        if e.on_disk {
            self.disk.len -= 1;
            Some(Medium::Disk)
        } else {
            self.host.len -= 1;
            Some(Medium::Store)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evicts_least_recently_used() {
        let mut s = StoreIndex::new(2, 0);
        let (a, b, c) = (BlockHash(1), BlockHash(2), BlockHash(3));
        assert_eq!(s.insert(a, 0b11, None), Moves::default());
        assert_eq!(s.insert(b, 0b01, None), Moves::default());
        s.touch(a);
        assert_eq!(s.insert(c, 0b01, None).evicted, vec![(b, Medium::Store)]);
        assert!(s.contains(&a, 1) && !s.contains(&c, 1) && !s.has_hash(&b));
    }

    /// Host victims move to disk; when the disk is full its least recently used entry goes.
    #[test]
    fn spills_to_disk_then_evicts_from_disk() {
        let mut s = StoreIndex::new(1, 2);
        let h = |i| BlockHash(i);
        s.insert(h(1), 1, None);
        assert_eq!(s.insert(h(2), 1, Some(h(1))).spilled, vec![(h(1), None)]);
        assert_eq!(s.insert(h(3), 1, Some(h(2))).spilled, vec![(h(2), Some(h(1)))]);
        assert_eq!((s.medium(&h(1)), s.medium(&h(3)), s.disk_len()), (Some(Medium::Disk), Some(Medium::Store), 2));
        s.touch(h(1));
        // Disk full: h(2), the least recently used there, is dropped to take h(3).
        let m = s.insert(h(4), 1, None);
        assert_eq!((m.spilled, m.evicted), (vec![(h(3), Some(h(2)))], vec![(h(2), Medium::Disk)]));
        assert!(s.has_hash(&h(1)) && !s.has_hash(&h(2)) && s.len() == 3);
        // A save to an entry on disk brings it back to memory whole.
        let m = s.insert(h(1), 0b10, None);
        assert_eq!((s.medium(&h(1)), s.groups(&h(1)), m.spilled), (Some(Medium::Store), 0b11, vec![(h(4), None)]));
        assert!(m.evicted.is_empty());
        assert_eq!((s.remove(&h(4)), s.disk_len(), s.len()), (Some(Medium::Disk), 1, 2));
    }

    #[test]
    fn reserve_frees_memory_for_unindexed_writes() {
        let mut s = StoreIndex::new(3, 4);
        let h = |i| BlockHash(i);
        for i in 1..=3 {
            s.insert(h(i), 1, None);
        }
        assert_eq!(s.reserve(2).spilled, vec![(h(1), None), (h(2), None)]);
        // Indexing the two reserved entries moves nothing more.
        assert!(s.insert(h(4), 1, None).spilled.is_empty() && s.insert(h(5), 1, None).spilled.is_empty());
        assert_eq!(s.reserve(9).spilled.len(), 3);
    }

    /// A demoted entry goes before older ones, and from memory it is dropped, not spilled.
    #[test]
    fn demoted_entries_go_first_and_skip_disk() {
        let mut s = StoreIndex::new(2, 2);
        let h = |i| BlockHash(i);
        s.insert(h(1), 1, None);
        s.insert(h(2), 1, None);
        s.demote(h(2));
        let m = s.insert(h(3), 1, None);
        assert_eq!((m.spilled, m.evicted), (vec![], vec![(h(2), Medium::Store)]));
        // Used again, it is live.
        s.demote(h(3));
        s.touch(h(3));
        assert_eq!(s.insert(h(4), 1, None).spilled, vec![(h(1), None)]);
    }
}
