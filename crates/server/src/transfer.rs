//! KV transfer between engines. A prefill engine (`--role prefill`) keeps each finished
//! request's blocks in its store; a decode engine sent a request with `x-kv-source: URL` (a peer
//! it lists with `--kv-peer`) first fetches the prompt's blocks it lacks from there into its own
//! store, so the request is admitted as a store hit.
//!
//! A peer on the same machine whose store is shared memory (`/kv/info` `shared_store`: a
//! `/dev/shm` file on the CPU, a CUDA IPC allocation on a GPU) is read in place: the decode
//! engine locates the entries (`POST /kv/locate`), copies them out of its mapping of the store,
//! and locates them again; entries whose slot generation changed meanwhile are dropped. A GPU
//! engine copies a GPU peer's entries device to device into its own store. Other
//! peers send the entries as bytes (`POST /kv/blocks`), one after another: hash (16 bytes),
//! group (4), element count (4), then that many bf16 values, all little-endian.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use insystem_core::{ExportedBlock, Located, MappedStore, SharedStore};
use insystem_kvkey::BlockHash;
use serde_json::{json, Value};
use tokio::sync::oneshot;

use crate::engine_thread::Cmd;
use crate::http::{err, App, Shared};

pub const SOURCE_HEADER: &str = "x-kv-source";

pub fn encode(blocks: &[ExportedBlock]) -> Vec<u8> {
    let mut out = Vec::with_capacity(blocks.iter().map(|b| 24 + 2 * b.data.len()).sum());
    for b in blocks {
        out.extend_from_slice(&b.hash.0.to_le_bytes());
        out.extend_from_slice(&b.group.to_le_bytes());
        out.extend_from_slice(&(b.data.len() as u32).to_le_bytes());
        for v in &b.data {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

pub fn decode(mut bytes: &[u8]) -> Result<Vec<ExportedBlock>, String> {
    let mut out = Vec::new();
    while !bytes.is_empty() {
        let short = || "truncated block".to_string();
        let head = bytes.get(..24).ok_or_else(short)?;
        let hash = BlockHash(u128::from_le_bytes(head[..16].try_into().expect("16 bytes")));
        let group = u32::from_le_bytes(head[16..20].try_into().expect("4 bytes"));
        let n = u32::from_le_bytes(head[20..24].try_into().expect("4 bytes")) as usize;
        let body = bytes.get(24..24 + 2 * n).ok_or_else(short)?;
        out.push(ExportedBlock { hash, group, data: body.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect() });
        bytes = &bytes[24 + 2 * n..];
    }
    Ok(out)
}

/// `POST /kv/blocks {"hashes": [...]}`: the store's blocks for a prefix, up to the first hash
/// it lacks.
pub async fn kv_blocks(State(app): State<Shared>, Json(body): Json<Value>) -> Response {
    let hashes: Vec<BlockHash> = match serde_json::from_value(body.get("hashes").cloned().unwrap_or_default()) {
        Ok(h) => h,
        Err(e) => return err(StatusCode::BAD_REQUEST, format!("hashes: {e}")),
    };
    let (reply, rx) = oneshot::channel();
    if app.tx.send(Cmd::Export { hashes, reply }).is_err() {
        return err(StatusCode::SERVICE_UNAVAILABLE, "engine stopped");
    }
    match rx.await {
        Ok(blocks) => ([(axum::http::header::CONTENT_TYPE, "application/octet-stream")], encode(&blocks)).into_response(),
        Err(_) => err(StatusCode::SERVICE_UNAVAILABLE, "engine stopped"),
    }
}

/// `POST /kv/locate {"hashes": [...]}`: where the shared store holds each entry of a prefix, up
/// to the first hash it lacks.
pub async fn kv_locate(State(app): State<Shared>, Json(body): Json<Value>) -> Response {
    let hashes: Vec<BlockHash> = match serde_json::from_value(body.get("hashes").cloned().unwrap_or_default()) {
        Ok(h) => h,
        Err(e) => return err(StatusCode::BAD_REQUEST, format!("hashes: {e}")),
    };
    let (reply, rx) = oneshot::channel();
    if app.tx.send(Cmd::Locate { hashes, reply }).is_err() {
        return err(StatusCode::SERVICE_UNAVAILABLE, "engine stopped");
    }
    match rx.await {
        Ok(found) => Json(json!({"located": found})).into_response(),
        Err(_) => err(StatusCode::SERVICE_UNAVAILABLE, "engine stopped"),
    }
}

/// Maps a peer's shared store of a kind other than `shm` (a CUDA IPC allocation).
pub type OpenStore = Arc<dyn Fn(&SharedStore) -> anyhow::Result<Arc<dyn MappedStore>> + Send + Sync>;

/// What this engine knows of a peer: its shared store, mapped, when it can read it in place.
pub struct Peer {
    shared: Option<(SharedStore, Arc<dyn MappedStore>)>,
}

/// A `/dev/shm` store, mapped through `/proc/<pid>/fd`.
struct ShmStore(memmap2::Mmap);

impl MappedStore for ShmStore {
    fn read(&self, spans: &[(usize, usize)]) -> anyhow::Result<Vec<Vec<u16>>> {
        spans
            .iter()
            .map(|&(off, len)| {
                let b = self.0.get(off..off + 2 * len).ok_or_else(|| anyhow::anyhow!("span {off}+{len} past the store's end"))?;
                Ok(b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
            })
            .collect()
    }
}

/// The peer at `source`, from cache or from its `/kv/info`; `Err` when its KV layout differs
/// from this engine's.
async fn peer(app: &App, source: &str) -> Result<Arc<Peer>, String> {
    if let Some(p) = app.peers.lock().expect("peers lock").get(source) {
        return Ok(p.clone());
    }
    let body = app.client.get(format!("{source}/kv/info")).send().await.map_err(|e| e.to_string())?.bytes().await.map_err(|e| e.to_string())?;
    let info: Value = serde_json::from_slice(&body).map_err(|e| e.to_string())?;
    if info["fingerprint"].as_str() != Some(app.kv_fingerprint.as_str()) {
        return Err(format!("its KV layout {} differs from this engine's {}", info["fingerprint"], app.kv_fingerprint));
    }
    let shared = match serde_json::from_value::<Option<SharedStore>>(info["shared_store"].clone()) {
        Ok(Some(d)) if !d.machine.is_empty() && d.machine == insystem_core::pool::machine_id() => {
            let mapped: anyhow::Result<Arc<dyn MappedStore>> = match d.kind.as_str() {
                "shm" => std::fs::File::open(&d.handle).map_err(anyhow::Error::from).and_then(|f| Ok(Arc::new(ShmStore(unsafe { memmap2::Mmap::map(&f) }?)) as Arc<dyn MappedStore>)),
                _ => match &app.open_store {
                    Some(open) => open(&d),
                    None => Err(anyhow::anyhow!("this engine cannot map a {} store", d.kind)),
                },
            };
            match mapped {
                Ok(m) => Some((d, m)),
                Err(e) => {
                    crate::log::warn("peer store not mapped; fetching bytes", json!({"source": source, "error": e.to_string()}));
                    None
                }
            }
        }
        _ => None,
    };
    let p = Arc::new(Peer { shared });
    app.peers.lock().expect("peers lock").insert(source.to_string(), p.clone());
    Ok(p)
}

async fn locate(app: &App, source: &str, hashes: &[BlockHash]) -> Result<Vec<Located>, String> {
    let r = app.client.post(format!("{source}/kv/locate")).header("content-type", "application/json").body(json!({"hashes": hashes}).to_string()).send().await.map_err(|e| e.to_string())?;
    if !r.status().is_success() {
        return Err(format!("{source}/kv/locate: {}", r.status()));
    }
    let v: Value = serde_json::from_slice(&r.bytes().await.map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    serde_json::from_value(v["located"].clone()).map_err(|e| e.to_string())
}

/// Reads the entries of `hashes` from a peer's mapped store, keeping the leading hashes whose
/// every entry was still in place after the copy.
/// The number of leading entries of `before` (in prefix order) whose whole hash was still in
/// place when `after` was located.
fn still_in_place(before: &[Located], after: &[Located]) -> usize {
    let after: std::collections::HashSet<(u128, u32, u32, u64)> = after.iter().map(|l| (l.hash.0, l.group, l.slot, l.generation)).collect();
    let mut i = 0;
    while i < before.len() {
        let h = before[i].hash;
        let j = before[i..].iter().position(|l| l.hash != h).map_or(before.len(), |k| i + k);
        if !before[i..j].iter().all(|l| after.contains(&(l.hash.0, l.group, l.slot, l.generation))) {
            break;
        }
        i = j;
    }
    i
}

/// Copies the entries of `hashes` from a peer's mapped device store into this engine's device
/// store, then indexes those still in place after the copy. Returns the blocks kept, or `None`
/// when this engine's store cannot take a device copy.
async fn copy_shared(app: &App, source: &str, store: &SharedStore, src: u64, hashes: &[BlockHash]) -> Result<Option<usize>, String> {
    let before = locate(app, source, hashes).await?;
    let (reply, rx) = oneshot::channel();
    app.tx.send(Cmd::CopyFrom { src, slot_bytes: store.slot_bytes, entries: before.clone(), reply }).map_err(|_| "engine stopped".to_string())?;
    if !rx.await.map_err(|_| "engine stopped".to_string())?.map_err(|e| e.to_string())? {
        return Ok(None);
    }
    let keep = match locate(app, source, hashes).await {
        Ok(after) => still_in_place(&before, &after),
        Err(_) => 0,
    };
    let blocks = before[..keep].iter().map(|l| l.hash).collect::<std::collections::HashSet<_>>().len();
    let _ = app.tx.send(Cmd::Commit { entries: before, keep });
    Ok(Some(blocks))
}

async fn read_shared(app: &App, source: &str, store: &SharedStore, mapped: Arc<dyn MappedStore>, hashes: &[BlockHash]) -> Result<Vec<ExportedBlock>, String> {
    let before = locate(app, source, hashes).await?;
    let spans: Vec<(usize, usize)> = before
        .iter()
        .map(|l| store.entry_len.get(l.group as usize).map(|&n| (l.slot as usize * store.slot_bytes, n)).ok_or_else(|| format!("group {} unknown to the peer's store", l.group)))
        .collect::<Result<_, _>>()?;
    let data = tokio::task::spawn_blocking(move || mapped.read(&spans)).await.map_err(|e| e.to_string())?.map_err(|e| e.to_string())?;
    let keep = still_in_place(&before, &locate(app, source, hashes).await?);
    Ok(before[..keep].iter().zip(data).map(|(l, d)| ExportedBlock { hash: l.hash, group: l.group, data: d }).collect())
}

async fn read_bytes(app: &App, source: &str, hashes: &[BlockHash]) -> Result<Vec<ExportedBlock>, String> {
    let url = format!("{source}/kv/blocks");
    let r = app.client.post(&url).header("content-type", "application/json").body(json!({"hashes": hashes}).to_string()).send().await.map_err(|e| e.to_string())?;
    if !r.status().is_success() {
        return Err(format!("{url}: {}", r.status()));
    }
    decode(&r.bytes().await.map_err(|e| e.to_string())?)
}

/// Fetches the blocks of `prompt` this engine lacks from the peer a request names in
/// `x-kv-source`, into the block store. Any failure leaves the prompt to be computed here.
pub async fn fetch_prefix(app: &App, headers: &HeaderMap, prompt: &[u32], salt: Option<&str>) {
    let Some(source) = headers.get(SOURCE_HEADER).and_then(|v| v.to_str().ok()).map(|s| s.trim_end_matches('/')) else { return };
    if !app.kv_peers.iter().any(|p| p == source) {
        crate::log::warn("kv source is not a --kv-peer; computing the prompt", json!({"source": source}));
        return;
    }
    let t0 = Instant::now();
    let p = match peer(app, source).await {
        Ok(p) => p,
        Err(e) => {
            crate::log::warn("kv peer unusable; computing the prompt", json!({"source": source, "error": e}));
            return;
        }
    };
    let (reply, rx) = oneshot::channel();
    if app.tx.send(Cmd::Held { prompt: prompt.to_vec(), salt: salt.map(String::from), reply }).is_err() {
        return;
    }
    let Ok((hashes, held)) = rx.await else { return };
    if held == hashes.len() {
        return;
    }
    let want = &hashes[held..];
    if let Some((store, mapped)) = &p.shared {
        if let Some(src) = mapped.device_ptr() {
            match copy_shared(app, source, store, src, want).await {
                Ok(Some(n)) => {
                    crate::log::info("kv fetched", json!({"source": source, "path": "device", "blocks": n, "wanted": want.len(), "ms": t0.elapsed().as_millis() as u64}));
                    return;
                }
                Ok(None) => {}
                Err(e) => crate::log::warn("device kv copy failed; reading the store", json!({"source": source, "error": e})),
            }
        }
    }
    let (path, got) = match &p.shared {
        Some((store, mapped)) => match read_shared(app, source, store, mapped.clone(), want).await {
            Ok(b) => ("shared", Ok(b)),
            Err(e) => {
                // The peer may have restarted with a new store: map it afresh next time.
                app.peers.lock().expect("peers lock").remove(source);
                crate::log::warn("shared kv read failed; fetching bytes", json!({"source": source, "error": e}));
                ("bytes", read_bytes(app, source, want).await)
            }
        },
        None => ("bytes", read_bytes(app, source, want).await),
    };
    match got {
        Ok(blocks) => {
            let n = blocks.iter().map(|b| b.hash).collect::<std::collections::HashSet<_>>().len();
            let bytes: usize = blocks.iter().map(|b| 2 * b.data.len()).sum();
            crate::log::info("kv fetched", json!({"source": source, "path": path, "blocks": n, "wanted": want.len(), "bytes": bytes, "ms": t0.elapsed().as_millis() as u64}));
            let _ = app.tx.send(Cmd::Import(blocks));
        }
        Err(e) => {
            app.peers.lock().expect("peers lock").remove(source);
            crate::log::warn("kv fetch failed; computing the prompt", json!({"source": source, "error": e}));
        }
    }
}

/// Peers by URL.
pub type Peers = std::sync::Mutex<HashMap<String, Arc<Peer>>>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_round_trip() {
        let blocks = vec![
            ExportedBlock { hash: BlockHash(1 << 100 | 7), group: 0, data: vec![1, 2, 65535] },
            ExportedBlock { hash: BlockHash(9), group: 3, data: vec![] },
        ];
        assert_eq!(decode(&encode(&blocks)).unwrap(), blocks);
        assert!(decode(&encode(&blocks)[..29]).is_err());
    }
}
