//! The CPU executor's block store: fixed slots in a shared-memory file, which other engines on
//! this machine map and copy from (see [`insystem_core::blockstore`]), and optionally a disk
//! tier behind them that entries spill to.

use std::collections::hash_map::{Entry, HashMap};
use std::os::fd::AsRawFd;

use anyhow::{ensure, Context};
use insystem_core::{BlockStore, DiskTier, Located, SharedStore, SlotPool, StoreKind};
use insystem_kvkey::BlockHash;

pub struct ShmStore {
    id: u64,
    pool: SlotPool,
    /// The file stays open for the process's life and is unlinked at once, so it goes away
    /// with the process however it ends; readers open it through `/proc/<pid>/fd`.
    file: std::fs::File,
    mem: memmap2::MmapMut,
    slot_len: usize,
    entry_len: Vec<usize>,
    /// Peers' stores mapped read-only, by store id.
    peers: HashMap<u64, memmap2::Mmap>,
    disk: Option<DiskTier>,
}

impl ShmStore {
    /// A store of `entries` entries per group, `entry_len[g]` bf16 values each, spilling to `disk`.
    pub fn new(entries: usize, entry_len: Vec<usize>, disk: Option<DiskTier>) -> anyhow::Result<Self> {
        let id = insystem_core::blockstore::new_store_id();
        let slot_len = entry_len.iter().copied().max().unwrap_or(0);
        let slots = entries * entry_len.len();
        let name = format!("insystem-store-{}-{id:x}", std::process::id());
        let dir = if std::path::Path::new("/dev/shm").is_dir() { std::path::Path::new("/dev/shm").to_path_buf() } else { std::env::temp_dir() };
        let path = dir.join(name);
        let file = std::fs::OpenOptions::new().read(true).write(true).create_new(true).open(&path).with_context(|| format!("creating {}", path.display()))?;
        std::fs::remove_file(&path)?;
        file.set_len((slots * slot_len * 2).max(1) as u64)?;
        let mem = unsafe { memmap2::MmapMut::map_mut(&file) }?;
        Ok(Self { id, pool: SlotPool::new(slots), file, mem, slot_len, entry_len, peers: HashMap::new(), disk })
    }

    /// Moves every group's entry of `hash` from memory to the disk tier.
    pub fn spill(&mut self, hash: &BlockHash) {
        if self.disk.is_none() {
            return;
        }
        for g in 0..self.entry_len.len() as u32 {
            if let Some(data) = self.pool.get(hash, g).and_then(|_| self.read(hash, g)) {
                self.disk.as_mut().expect("checked").write(*hash, g, data);
            }
        }
        self.pool.remove(hash);
    }

    /// Writes an entry straight to the disk tier, for one spilled in the step that saves it.
    pub fn write_disk(&mut self, hash: BlockHash, group: u32, data: Vec<u16>) {
        if let Some(d) = self.disk.as_mut() {
            d.write(hash, group, data);
        }
    }

    /// Brings a hash's entries back from disk, before memory takes a write for it.
    fn unspill(&mut self, hash: &BlockHash) -> anyhow::Result<()> {
        let Some(disk) = self.disk.as_mut() else { return Ok(()) };
        let back: Vec<(u32, Option<Vec<u16>>)> = disk.groups(hash).into_iter().map(|g| (g, disk.read(hash, g))).collect();
        disk.remove(hash);
        for (g, data) in back {
            // An unreadable group stays absent: a load of it fails and recomputes.
            if let Some(d) = data {
                self.put(*hash, g, &d)?;
            }
        }
        Ok(())
    }

    /// Writes an entry into memory; with every slot taken, it is dropped.
    fn put(&mut self, hash: BlockHash, group: u32, data: &[u16]) -> anyhow::Result<()> {
        ensure!(data.len() <= self.slot_len, "entry of {} values exceeds the slot's {}", data.len(), self.slot_len);
        if let Some(slot) = self.pool.insert(hash, group) {
            self.slot_mut(slot as usize)[..data.len()].copy_from_slice(data);
        }
        Ok(())
    }

    fn slot(&self, i: usize) -> &[u16] {
        &as_u16(&self.mem)[i * self.slot_len..(i + 1) * self.slot_len]
    }

    fn slot_mut(&mut self, i: usize) -> &mut [u16] {
        let n = self.slot_len;
        let all = unsafe { std::slice::from_raw_parts_mut(self.mem.as_mut_ptr() as *mut u16, self.mem.len() / 2) };
        &mut all[i * n..(i + 1) * n]
    }
}

impl BlockStore for ShmStore {
    fn describe(&self) -> Option<SharedStore> {
        Some(SharedStore {
            kind: StoreKind::Shm,
            id: self.id,
            machine: insystem_core::blockstore::machine_id(),
            handle: format!("/proc/{}/fd/{}", std::process::id(), self.file.as_raw_fd()),
            bytes: self.mem.len(),
            slot_bytes: self.slot_len * 2,
            entry_len: self.entry_len.clone(),
        })
    }

    fn locate(&self, hash: &BlockHash, group: u32) -> Option<Located> {
        self.pool.locate(hash, group)
    }

    fn read(&self, hash: &BlockHash, group: u32) -> Option<Vec<u16>> {
        match self.pool.get(hash, group) {
            Some(slot) => Some(self.slot(slot as usize)[..self.entry_len[group as usize]].to_vec()),
            None => self.disk.as_ref()?.read(hash, group),
        }
    }

    /// With every slot taken, the entry is dropped.
    fn write(&mut self, hash: BlockHash, group: u32, data: &[u16]) -> anyhow::Result<()> {
        self.unspill(&hash)?;
        self.put(hash, group, data)
    }

    fn copy_from(&mut self, peer: &SharedStore, entries: &[Located]) -> anyhow::Result<()> {
        ensure!(peer.kind == StoreKind::Shm, "a {:?} store is not host memory", peer.kind);
        let map = match self.peers.entry(peer.id) {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => {
                let f = std::fs::File::open(&peer.handle).with_context(|| format!("opening {}", peer.handle))?;
                e.insert(unsafe { memmap2::Mmap::map(&f) }?)
            }
        };
        let mut data = Vec::with_capacity(entries.len());
        for l in entries {
            let len = *peer.entry_len.get(l.group as usize).with_context(|| format!("group {} unknown to the peer's store", l.group))?;
            let off = l.slot as usize * peer.slot_bytes;
            data.push(as_u16(map.get(off..off + 2 * len).with_context(|| format!("slot {} past the peer store's end", l.slot))?).to_vec());
        }
        for (l, d) in entries.iter().zip(data) {
            self.write(l.hash, l.group, &d)?;
        }
        Ok(())
    }

    fn forget(&mut self, hash: &BlockHash) {
        self.pool.remove(hash);
        if let Some(d) = self.disk.as_mut() {
            d.remove(hash);
        }
    }
}

/// Mapped bytes as bf16 values; mappings and slots are 2-byte aligned.
fn as_u16(b: &[u8]) -> &[u16] {
    unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u16, b.len() / 2) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_peer_copies_entries_through_proc() {
        let mut a = ShmStore::new(2, vec![3, 2], None).unwrap();
        a.write(BlockHash(5), 0, &[1, 2, 3]).unwrap();
        a.write(BlockHash(5), 1, &[4, 5]).unwrap();
        assert_eq!(a.read(&BlockHash(5), 1), Some(vec![4, 5]));
        let mut b = ShmStore::new(2, vec![3, 2], None).unwrap();
        let at = [a.locate(&BlockHash(5), 0).unwrap(), a.locate(&BlockHash(5), 1).unwrap()];
        b.copy_from(&a.describe().unwrap(), &at).unwrap();
        assert_eq!(b.read(&BlockHash(5), 0), Some(vec![1, 2, 3]));
        assert_eq!(b.read(&BlockHash(5), 1), Some(vec![4, 5]));
        a.forget(&BlockHash(5));
        assert_eq!(a.read(&BlockHash(5), 0), None);
    }

    /// A spilled entry leaves memory, reads from disk, and comes back whole when written again.
    #[test]
    fn spilled_entries_read_from_disk() {
        let dir = std::env::temp_dir().join(format!("insystem-shm-disk-{}", std::process::id()));
        let mut s = ShmStore::new(1, vec![3, 2], Some(DiskTier::new(&dir).unwrap())).unwrap();
        let h = BlockHash(5);
        s.write(h, 0, &[1, 2, 3]).unwrap();
        s.write(h, 1, &[4, 5]).unwrap();
        s.spill(&h);
        assert_eq!((s.locate(&h, 0), s.read(&h, 0), s.read(&h, 1)), (None, Some(vec![1, 2, 3]), Some(vec![4, 5])));
        // Both slots are free again: another entry fits in memory.
        s.write(BlockHash(6), 0, &[9, 9, 9]).unwrap();
        s.write(BlockHash(6), 1, &[9, 9]).unwrap();
        s.forget(&BlockHash(6));
        s.write(h, 1, &[7, 7]).unwrap();
        assert!(s.locate(&h, 0).is_some() && s.disk.as_ref().unwrap().groups(&h).is_empty());
        assert_eq!((s.read(&h, 0), s.read(&h, 1)), (Some(vec![1, 2, 3]), Some(vec![7, 7])));
        s.forget(&h);
        assert_eq!(s.read(&h, 0), None);
        // The writer may still be deleting files.
        let _ = std::fs::remove_dir_all(&dir);
    }
}
