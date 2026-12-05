//! The CPU executor's block store: a map in process memory, or fixed slots in a shared-memory
//! file that decode engines on this machine map and read in place (see
//! [`insystem_core::pool`]).

use std::collections::HashMap;
use std::os::fd::AsRawFd;

use anyhow::Context;
use insystem_core::{Located, SharedStore, SlotPool};
use insystem_kvkey::BlockHash;

pub enum BlockStore {
    Local(HashMap<(BlockHash, u32), Vec<u16>>),
    Shared(Shared),
}

pub struct Shared {
    pool: SlotPool,
    /// The file stays open for the process's life and is unlinked at once, so it goes away
    /// with the process however it ends; readers open it through `/proc/<pid>/fd`.
    file: std::fs::File,
    mem: memmap2::MmapMut,
    slot_len: usize,
    entry_len: Vec<usize>,
}

impl BlockStore {
    /// A shared store of `entries` entries per group, `entry_len[g]` bf16 values each.
    pub fn shared(entries: usize, entry_len: Vec<usize>) -> anyhow::Result<Self> {
        let slot_len = entry_len.iter().copied().max().unwrap_or(0);
        let slots = entries * entry_len.len();
        let path = std::env::temp_dir().join(format!("insystem-store-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos()));
        let dir = if std::path::Path::new("/dev/shm").is_dir() { std::path::Path::new("/dev/shm").join(path.file_name().expect("named")) } else { path };
        let file = std::fs::OpenOptions::new().read(true).write(true).create_new(true).open(&dir).with_context(|| format!("creating {}", dir.display()))?;
        std::fs::remove_file(&dir)?;
        file.set_len((slots * slot_len * 2).max(1) as u64)?;
        let mem = unsafe { memmap2::MmapMut::map_mut(&file) }?;
        Ok(Self::Shared(Shared { pool: SlotPool::new(slots), file, mem, slot_len, entry_len }))
    }

    pub fn get(&self, hash: &BlockHash, group: u32) -> Option<Vec<u16>> {
        match self {
            Self::Local(m) => m.get(&(*hash, group)).cloned(),
            Self::Shared(s) => {
                let slot = s.pool.get(hash, group)? as usize;
                Some(s.slot(slot)[..s.entry_len[group as usize]].to_vec())
            }
        }
    }

    /// Stores an entry; a shared store with every slot taken drops it.
    pub fn put(&mut self, hash: BlockHash, group: u32, data: &[u16]) {
        match self {
            Self::Local(m) => {
                m.insert((hash, group), data.to_vec());
            }
            Self::Shared(s) => {
                let Some(slot) = s.pool.insert(hash, group) else { return };
                s.slot_mut(slot as usize)[..data.len()].copy_from_slice(data);
            }
        }
    }

    pub fn remove(&mut self, hash: &BlockHash) {
        match self {
            Self::Local(m) => m.retain(|(k, _), _| k != hash),
            Self::Shared(s) => s.pool.remove(hash),
        }
    }

    pub fn locate(&self, hash: &BlockHash, group: u32) -> Option<Located> {
        match self {
            Self::Local(_) => None,
            Self::Shared(s) => s.pool.locate(hash, group),
        }
    }

    pub fn describe(&self) -> Option<SharedStore> {
        let Self::Shared(s) = self else { return None };
        Some(SharedStore {
            kind: "shm".into(),
            machine: insystem_core::pool::machine_id(),
            handle: format!("/proc/{}/fd/{}", std::process::id(), s.file.as_raw_fd()),
            bytes: s.mem.len(),
            slot_bytes: s.slot_len * 2,
            entry_len: s.entry_len.clone(),
        })
    }
}

impl Shared {
    fn slot(&self, i: usize) -> &[u16] {
        let all: &[u16] = bytemuck_u16(&self.mem);
        &all[i * self.slot_len..(i + 1) * self.slot_len]
    }

    fn slot_mut(&mut self, i: usize) -> &mut [u16] {
        let n = self.slot_len;
        let all = unsafe { std::slice::from_raw_parts_mut(self.mem.as_mut_ptr() as *mut u16, self.mem.len() / 2) };
        &mut all[i * n..(i + 1) * n]
    }
}

/// The mapping as bf16 values; mappings are page-aligned.
fn bytemuck_u16(b: &[u8]) -> &[u16] {
    unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u16, b.len() / 2) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_store_is_readable_through_proc() {
        let mut s = BlockStore::shared(2, vec![3, 2]).unwrap();
        s.put(BlockHash(5), 0, &[1, 2, 3]);
        s.put(BlockHash(5), 1, &[4, 5]);
        assert_eq!(s.get(&BlockHash(5), 1), Some(vec![4, 5]));
        let d = s.describe().unwrap();
        let at = s.locate(&BlockHash(5), 1).unwrap();
        let bytes = std::fs::read(&d.handle).unwrap();
        let off = at.slot as usize * d.slot_bytes;
        assert_eq!(&bytes[off..off + 4], &[4, 0, 5, 0]);
        s.remove(&BlockHash(5));
        assert_eq!(s.get(&BlockHash(5), 0), None);
    }
}
