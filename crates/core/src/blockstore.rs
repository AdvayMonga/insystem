//! An executor's block store: the tier behind the KV cache, one entry per (block hash, KV
//! group). Entries sit in fixed slots of memory other processes on this machine can map, so a
//! decode engine copies a prefill engine's entries store to store.
//!
//! A slot's generation changes whenever it is written or freed, so a reader that copied a slot
//! can tell, by locating it again, whether the copy is the entry it located.

use std::collections::HashMap;

use insystem_kvkey::BlockHash;
use serde::{Deserialize, Serialize};

/// The memory a store lives in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StoreKind {
    /// A shared-memory file; the handle is its path.
    Shm,
    /// CUDA device memory; the handle is its IPC handle, hex.
    Cuda,
}

/// A store another process on this machine can map, as its owner describes it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SharedStore {
    pub kind: StoreKind,
    /// Distinct for every store ever created on the machine.
    pub id: u64,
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Located {
    pub hash: BlockHash,
    pub group: u32,
    pub slot: u32,
    pub generation: u64,
}

/// An executor's block store.
pub trait BlockStore {
    /// How another process on this machine maps this store; `None` when it cannot.
    fn describe(&self) -> Option<SharedStore>;

    /// Where the entry is, once every write queued before this call has landed.
    fn locate(&self, hash: &BlockHash, group: u32) -> Option<Located>;

    /// The entry's bf16 values.
    fn read(&self, hash: &BlockHash, group: u32) -> Option<Vec<u16>>;

    fn write(&mut self, hash: BlockHash, group: u32, data: &[u16]) -> anyhow::Result<()>;

    /// Copies `entries` out of `peer`, a store on this machine, into this one, and waits for
    /// the copy.
    fn copy_from(&mut self, peer: &SharedStore, entries: &[Located]) -> anyhow::Result<()>;

    /// Drops every group's entry of `hash`.
    fn forget(&mut self, hash: &BlockHash);
}

/// This machine's boot id, or an empty string where there is none.
pub fn machine_id() -> String {
    std::fs::read_to_string("/proc/sys/kernel/random/boot_id").map(|s| s.trim().to_string()).unwrap_or_default()
}

/// A fresh store id: the process id and the time.
pub fn new_store_id() -> u64 {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos() as u64;
    t ^ ((std::process::id() as u64) << 40)
}

/// The leading entries of `before` (in prefix order, a hash's groups together) whose every
/// entry of that hash is unchanged in `after`, a later locate of the same prefix.
pub fn still_in_place(before: &[Located], after: &[Located]) -> usize {
    let after: std::collections::HashSet<&Located> = after.iter().collect();
    let mut i = 0;
    while i < before.len() {
        let h = before[i].hash;
        let j = before[i..].iter().position(|l| l.hash != h).map_or(before.len(), |k| i + k);
        if !before[i..j].iter().all(|l| after.contains(l)) {
            break;
        }
        i = j;
    }
    i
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
