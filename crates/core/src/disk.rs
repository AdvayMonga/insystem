//! The block store's local-disk tier: one checksummed file per (block hash, group), written off the step loop (D63).

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Sender};
use std::sync::{Arc, Mutex};

use anyhow::Context;
use insystem_kvkey::BlockHash;

const MAGIC: &[u8; 4] = b"IKV1";
/// Every file of the tier starts with it; only those are deleted at start.
const PREFIX: &str = "insystem-kv-";
const HEADER: usize = 16;
/// Bytes queued for the writer beyond which further entries are dropped, not queued.
const MAX_QUEUED_BYTES: usize = 1 << 30;

type Key = (BlockHash, u32);

enum Op {
    Write(Key, Arc<Vec<u16>>),
    Remove(Key),
}

#[derive(Default)]
struct Queued {
    entries: HashMap<Key, Arc<Vec<u16>>>,
    bytes: usize,
}

impl Queued {
    fn take(&mut self, k: &Key) {
        if let Some(v) = self.entries.remove(k) {
            self.bytes -= 2 * v.len();
        }
    }
}

pub struct DiskTier {
    dir: PathBuf,
    /// Groups held for each hash, on disk or queued.
    held: HashMap<BlockHash, Vec<u32>>,
    queued: Arc<Mutex<Queued>>,
    tx: Sender<Op>,
}

impl DiskTier {
    /// A tier in `dir`, created and emptied of an earlier run's files.
    pub fn new(dir: &Path) -> anyhow::Result<Self> {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        for f in std::fs::read_dir(dir)? {
            let p = f?.path();
            if p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(PREFIX)) {
                std::fs::remove_file(&p).with_context(|| format!("removing {}", p.display()))?;
            }
        }
        let queued = Arc::new(Mutex::new(Queued::default()));
        let (tx, rx) = channel::<Op>();
        let (q, d) = (queued.clone(), dir.to_path_buf());
        std::thread::Builder::new().name("kv-disk".into()).spawn(move || {
            for op in rx {
                match op {
                    Op::Write(k, data) => {
                        // A failed write leaves no file: a later read misses and the load recomputes.
                        let _ = write_file(&d, &k, &data);
                        let mut q = q.lock().expect("disk queue lock");
                        if q.entries.get(&k).is_some_and(|v| Arc::ptr_eq(v, &data)) {
                            q.take(&k);
                        }
                    }
                    Op::Remove(k) => {
                        let _ = std::fs::remove_file(path(&d, &k));
                    }
                }
            }
        })?;
        Ok(Self { dir: dir.to_path_buf(), held: HashMap::new(), queued, tx })
    }

    /// Queues the entry for writing; dropped when the writer is too far behind.
    pub fn write(&mut self, hash: BlockHash, group: u32, data: Vec<u16>) {
        let k = (hash, group);
        let data = Arc::new(data);
        {
            let mut q = self.queued.lock().expect("disk queue lock");
            q.take(&k);
            if q.bytes + 2 * data.len() > MAX_QUEUED_BYTES {
                drop(q);
                self.remove_group(hash, group);
                return;
            }
            q.bytes += 2 * data.len();
            q.entries.insert(k, data.clone());
        }
        let groups = self.held.entry(hash).or_default();
        if !groups.contains(&group) {
            groups.push(group);
        }
        let _ = self.tx.send(Op::Write(k, data));
    }

    /// The entry's values; `None` when it is not held or its file is missing or corrupt.
    pub fn read(&self, hash: &BlockHash, group: u32) -> Option<Vec<u16>> {
        if !self.held.get(hash)?.contains(&group) {
            return None;
        }
        let k = (*hash, group);
        if let Some(v) = self.queued.lock().expect("disk queue lock").entries.get(&k) {
            return Some(v.to_vec());
        }
        read_file(&path(&self.dir, &k))
    }

    /// The groups held for `hash`.
    pub fn groups(&self, hash: &BlockHash) -> Vec<u32> {
        self.held.get(hash).cloned().unwrap_or_default()
    }

    /// Drops every group's entry of `hash`.
    pub fn remove(&mut self, hash: &BlockHash) {
        for g in self.groups(hash) {
            self.remove_group(*hash, g);
        }
    }

    fn remove_group(&mut self, hash: BlockHash, group: u32) {
        let k = (hash, group);
        self.queued.lock().expect("disk queue lock").take(&k);
        if let Some(groups) = self.held.get_mut(&hash) {
            groups.retain(|&g| g != group);
            if groups.is_empty() {
                self.held.remove(&hash);
            }
        }
        let _ = self.tx.send(Op::Remove(k));
    }
}

fn path(dir: &Path, (hash, group): &Key) -> PathBuf {
    dir.join(format!("{PREFIX}{:032x}-{group}", hash.0))
}

/// Writes a temporary file renamed into place, so readers see a whole file or none.
fn write_file(dir: &Path, k: &Key, data: &[u16]) -> std::io::Result<()> {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut out = Vec::with_capacity(HEADER + bytes.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(&xxhash_rust::xxh3::xxh3_64(&bytes).to_le_bytes());
    out.extend_from_slice(&bytes);
    let p = path(dir, k);
    let tmp = p.with_extension("tmp");
    let written = std::fs::File::create(&tmp).and_then(|mut f| f.write_all(&out)).and_then(|_| std::fs::rename(&tmp, &p));
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written
}

fn read_file(p: &Path) -> Option<Vec<u16>> {
    let b = std::fs::read(p).ok()?;
    let (head, body) = (b.get(..HEADER)?, &b[HEADER..]);
    let n = u32::from_le_bytes(head[4..8].try_into().ok()?) as usize;
    let sum = u64::from_le_bytes(head[8..16].try_into().ok()?);
    if &head[..4] != MAGIC || body.len() != 2 * n || xxhash_rust::xxh3::xxh3_64(body) != sum {
        return None;
    }
    Some(body.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("insystem-disk-test-{name}-{}", std::process::id()))
    }

    /// Waits for the writer to drain its queue.
    fn flushed(t: &DiskTier) {
        while !t.queued.lock().unwrap().entries.is_empty() {
            std::thread::yield_now();
        }
    }

    #[test]
    fn writes_read_back_and_corruption_reads_as_absent() {
        let d = dir("rw");
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join(format!("{PREFIX}stale")), b"old run").unwrap();
        std::fs::write(d.join("other.kv"), b"not ours").unwrap();
        let mut t = DiskTier::new(&d).unwrap();
        assert!(!d.join(format!("{PREFIX}stale")).exists() && d.join("other.kv").exists(), "only our files wiped at start");
        let (a, b) = (BlockHash(1), BlockHash(2));
        t.write(a, 0, vec![1, 2, 3]);
        t.write(a, 1, vec![4]);
        t.write(b, 0, vec![5, 6]);
        assert_eq!(t.read(&a, 0), Some(vec![1, 2, 3]), "read while queued or written");
        flushed(&t);
        assert_eq!((t.read(&a, 1), t.groups(&a)), (Some(vec![4]), vec![0, 1]));
        // Flip one value's byte: the checksum no longer matches.
        let p = path(&d, &(b, 0));
        let mut bytes = std::fs::read(&p).unwrap();
        *bytes.last_mut().unwrap() ^= 1;
        std::fs::write(&p, bytes).unwrap();
        assert_eq!(t.read(&b, 0), None);
        std::fs::write(&p, b"IKV1").unwrap();
        assert_eq!(t.read(&b, 0), None, "short file");
        t.remove(&a);
        assert_eq!((t.read(&a, 0), t.groups(&a)), (None, vec![]));
        t.write(a, 0, vec![7]);
        flushed(&t);
        assert_eq!(t.read(&a, 0), Some(vec![7]), "rewritten after a remove");
        let _ = std::fs::remove_dir_all(&d);
    }
}
