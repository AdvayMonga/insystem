//! The index of a block store kept in fixed slots of memory another process can map (a prefill
//! engine's store, read in place by decode engines on the same machine).
//!
//! Each (block hash, KV group) entry has a slot. A slot's generation changes whenever it is
//! written or freed, so a reader that copied a slot can tell, by locating it again, whether the
//! copy is the entry it located.

use std::collections::HashMap;

use insystem_kvkey::BlockHash;
use serde::{Deserialize, Serialize};

/// A store another process on this machine can map, as its owner describes it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SharedStore {
    /// `shm`: `handle` is a file path; `cuda`: `handle` is a CUDA IPC handle, hex.
    pub kind: String,
    /// The machine's boot id: readers elsewhere cannot map the store.
    pub machine: String,
    pub handle: String,
    pub bytes: usize,
    /// Bytes from one slot to the next.
    pub slot_bytes: usize,
    /// bf16 values of an entry in each KV group.
    pub entry_len: Vec<usize>,
}

/// An entry's slot in a shared store and the slot's generation when located.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Located {
    pub hash: BlockHash,
    pub group: u32,
    pub slot: u32,
    pub generation: u64,
}

/// A peer's shared store mapped into this process.
pub trait MappedStore: Send + Sync {
    /// For each `(offset, len)`, `len` bf16 values from byte `offset`.
    fn read(&self, spans: &[(usize, usize)]) -> anyhow::Result<Vec<Vec<u16>>>;

    /// The store's address in this process's GPU memory, when it is device memory.
    fn device_ptr(&self) -> Option<u64> {
        None
    }
}

/// This machine's boot id, or an empty string where there is none.
pub fn machine_id() -> String {
    std::fs::read_to_string("/proc/sys/kernel/random/boot_id").map(|s| s.trim().to_string()).unwrap_or_default()
}

pub struct SlotPool {
    index: HashMap<(BlockHash, u32), u32>,
    generation: Vec<u64>,
    free: Vec<u32>,
}

impl SlotPool {
    pub fn new(slots: usize) -> Self {
        Self { index: HashMap::new(), generation: vec![0; slots], free: (0..slots as u32).rev().collect() }
    }

    pub fn slots(&self) -> usize {
        self.generation.len()
    }

    pub fn get(&self, hash: &BlockHash, group: u32) -> Option<u32> {
        self.index.get(&(*hash, group)).copied()
    }

    pub fn locate(&self, hash: &BlockHash, group: u32) -> Option<Located> {
        self.get(hash, group).map(|slot| Located { hash: *hash, group, slot, generation: self.generation[slot as usize] })
    }

    /// The slot to write `(hash, group)` into, its own if it has one; `None` when every slot is
    /// taken. The slot's generation changes.
    pub fn insert(&mut self, hash: BlockHash, group: u32) -> Option<u32> {
        let slot = match self.index.get(&(hash, group)) {
            Some(&s) => s,
            None => {
                let s = self.free.pop()?;
                self.index.insert((hash, group), s);
                s
            }
        };
        self.generation[slot as usize] += 1;
        Some(slot)
    }

    /// Frees every group's entry of `hash`.
    pub fn remove(&mut self, hash: &BlockHash) {
        let gone: Vec<(BlockHash, u32)> = self.index.keys().filter(|(h, _)| h == hash).copied().collect();
        for k in gone {
            let s = self.index.remove(&k).expect("listed");
            self.generation[s as usize] += 1;
            self.free.push(s);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generations_change_on_every_write_and_free() {
        let mut p = SlotPool::new(2);
        let (a, b, c) = (BlockHash(1), BlockHash(2), BlockHash(3));
        let sa = p.insert(a, 0).unwrap();
        let la = p.locate(&a, 0).unwrap();
        assert_eq!(p.insert(a, 0), Some(sa));
        assert_ne!(p.locate(&a, 0).unwrap().generation, la.generation);
        p.insert(b, 1).unwrap();
        assert_eq!(p.insert(c, 0), None);
        let before = p.locate(&a, 0).unwrap();
        p.remove(&a);
        assert_eq!(p.locate(&a, 0), None);
        // The freed slot is reused with a new generation, so a stale reader sees the change.
        let sc = p.insert(c, 0).unwrap();
        assert_eq!(sc, before.slot);
        assert_ne!(p.locate(&c, 0).unwrap().generation, before.generation);
    }
}
