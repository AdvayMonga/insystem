//! The block store: fixed slots of device memory that other processes on this machine map
//! through a CUDA IPC handle (see [`insystem_core::blockstore`]). Copies into and out of it are
//! queued on the executor's stream. Entries spill to an optional disk tier behind it.

use std::collections::hash_map::{Entry, HashMap};
use std::sync::Arc;

use anyhow::{bail, ensure, Context};
use insystem_core::{BlockStore, DiskTier, Located, SharedStore, SlotPool, StoreKind};
use insystem_gpu::cudarc::driver::{result as cu, CudaEvent, CudaStream};
use insystem_gpu::{Mapped, SharedAlloc};
use insystem_kvkey::BlockHash;

pub(crate) struct DeviceStore {
    id: u64,
    stream: Arc<CudaStream>,
    mem: SharedAlloc,
    pool: SlotPool,
    slot_bytes: usize,
    entry_len: Vec<usize>,
    /// The end of the last write queued on the stream; a locate waits for it, so a reader only
    /// sees written slots.
    written: Option<CudaEvent>,
    /// Peers' stores mapped into this process, by store id.
    peers: HashMap<u64, Mapped>,
    disk: Option<DiskTier>,
}

impl DeviceStore {
    /// A store of `entries` entries per group, `entry_len[g]` bf16 values each, spilling to `disk`.
    pub fn new(stream: &Arc<CudaStream>, entries: usize, entry_len: Vec<usize>, disk: Option<DiskTier>) -> anyhow::Result<Self> {
        let slot_bytes = 2 * entry_len.iter().copied().max().unwrap_or(0);
        let slots = entries * entry_len.len();
        let mem = SharedAlloc::new(stream.context(), slots * slot_bytes).context("allocating the shared block store")?;
        Ok(Self { id: insystem_core::blockstore::new_store_id(), stream: stream.clone(), mem, pool: SlotPool::new(slots), slot_bytes, entry_len, written: None, peers: HashMap::new(), disk })
    }

    /// The device address of the entry's slot.
    pub fn slot_ptr(&self, hash: &BlockHash, group: u32) -> Option<u64> {
        self.pool.get(hash, group).map(|s| self.addr(s))
    }

    /// The device address of a slot for the entry, which the caller fills with copies queued
    /// on the stream and then calls [`DeviceStore::queued_write`]; `None` when every slot is
    /// taken. The hash's entries on disk come back first.
    pub fn slot_for_write(&mut self, hash: BlockHash, group: u32) -> anyhow::Result<Option<u64>> {
        self.unspill(&hash)?;
        Ok(self.pool.insert(hash, group).map(|s| self.addr(s)))
    }

    /// The entry from the disk tier, when memory lacks it.
    pub fn read_disk(&self, hash: &BlockHash, group: u32) -> Option<Vec<u16>> {
        self.disk.as_ref()?.read(hash, group)
    }

    /// Writes an entry straight to the disk tier, for one spilled in the step that saves it.
    pub fn write_disk(&mut self, hash: BlockHash, group: u32, data: Vec<u16>) {
        if let Some(d) = self.disk.as_mut() {
            d.write(hash, group, data);
        }
    }

    /// Moves every group's entry of `hash` from device memory to the disk tier.
    pub fn spill(&mut self, hash: &BlockHash) {
        if self.disk.is_none() {
            return;
        }
        for g in 0..self.entry_len.len() as u32 {
            // An entry that cannot be read is dropped: a later load of it recomputes.
            if let Some(data) = self.pool.get(hash, g).and_then(|_| self.read(hash, g)) {
                self.disk.as_mut().expect("checked").write(*hash, g, data);
            }
        }
        self.pool.remove(hash);
    }

    fn unspill(&mut self, hash: &BlockHash) -> anyhow::Result<()> {
        let Some(disk) = self.disk.as_mut() else { return Ok(()) };
        let back: Vec<(u32, Option<Vec<u16>>)> = disk.groups(hash).into_iter().map(|g| (g, disk.read(hash, g))).collect();
        disk.remove(hash);
        for (g, data) in back {
            let Some(d) = data else { continue };
            let Some(s) = self.pool.insert(*hash, g) else { continue };
            self.stream.synchronize()?;
            unsafe { cu::memcpy_htod_sync(self.addr(s), &d) }?;
        }
        Ok(())
    }

    /// Marks the end of the writes queued so far.
    pub fn queued_write(&mut self) -> anyhow::Result<()> {
        self.written = Some(self.stream.record_event(None)?);
        Ok(())
    }

    fn addr(&self, slot: u32) -> u64 {
        self.mem.ptr() + (slot as usize * self.slot_bytes) as u64
    }
}

impl BlockStore for DeviceStore {
    fn describe(&self) -> Option<SharedStore> {
        Some(SharedStore {
            kind: StoreKind::Cuda,
            id: self.id,
            machine: insystem_core::blockstore::machine_id(),
            handle: self.mem.handle().ok()?,
            bytes: self.mem.bytes(),
            slot_bytes: self.slot_bytes,
            entry_len: self.entry_len.clone(),
        })
    }

    fn locate(&self, hash: &BlockHash, group: u32) -> Option<Located> {
        if let Some(e) = &self.written {
            e.synchronize().ok()?;
        }
        self.pool.locate(hash, group)
    }

    fn read(&self, hash: &BlockHash, group: u32) -> Option<Vec<u16>> {
        let Some(at) = self.slot_ptr(hash, group) else { return self.read_disk(hash, group) };
        let mut out = vec![0u16; self.entry_len[group as usize]];
        self.stream.synchronize().ok()?;
        unsafe { cu::memcpy_dtoh_sync(&mut out, at) }.ok()?;
        Some(out)
    }

    /// With every slot taken, the entry is dropped.
    fn write(&mut self, hash: BlockHash, group: u32, data: &[u16]) -> anyhow::Result<()> {
        let want = *self.entry_len.get(group as usize).context("entry of an unknown group")?;
        ensure!(data.len() == want, "entry of {} values for group {group}, expected {want}", data.len());
        let Some(at) = self.slot_for_write(hash, group)? else { return Ok(()) };
        self.stream.synchronize()?;
        unsafe { cu::memcpy_htod_sync(at, data) }?;
        Ok(())
    }

    fn copy_from(&mut self, peer: &SharedStore, entries: &[Located]) -> anyhow::Result<()> {
        ensure!(peer.kind == StoreKind::Cuda, "a {:?} store is not device memory", peer.kind);
        let src = match self.peers.entry(peer.id) {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => e.insert(Mapped::open(self.stream.context(), &peer.handle)?),
        }
        .ptr();
        for l in entries {
            let n = 2 * *self.entry_len.get(l.group as usize).context("entry of an unknown group")?;
            let from = l.slot as usize * peer.slot_bytes;
            ensure!(n <= peer.slot_bytes && from + n <= peer.bytes, "entry {}:{} lies outside the peer's store", l.slot, l.group);
            let Some(at) = self.slot_for_write(l.hash, l.group)? else { bail!("the block store is full") };
            unsafe { cu::memcpy_dtod_async(at, src + from as u64, n, self.stream.cu_stream()) }?;
        }
        self.queued_write()?;
        self.written.as_ref().expect("just recorded").synchronize()?;
        Ok(())
    }

    fn forget(&mut self, hash: &BlockHash) {
        self.pool.remove(hash);
        if let Some(d) = self.disk.as_mut() {
            d.remove(hash);
        }
    }
}
