//! KV transfer between engines. A prefill engine (`--role prefill`) keeps each finished
//! request's blocks in its store, as a draining engine does; an engine sent a request with
//! `x-kv-source: URL` (a peer it lists with `--kv-peer`) first fetches the prompt's blocks it
//! lacks from there into its own store, so the request is admitted as a store hit. A `--kv-peer`
//! whose host starts `*.` stands for any one host label there, e.g. `http://*.engines:8000` for
//! every pod of a headless service. Two transports:
//!
//! - store to store, when the peer is on this machine and its store is the same kind of memory
//!   as this engine's (`/kv/info` `shared_store`): this engine locates the entries
//!   (`POST /kv/locate`), copies them out of its mapping of the peer's store, and locates them
//!   again; entries whose slot generation changed meanwhile are dropped.
//! - bytes otherwise (`POST /kv/blocks`): one entry after another, hash (16 bytes), group (4),
//!   element count (4), then that many bf16 values, all little-endian.

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use std::time::Instant;

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use insystem_core::blockstore::still_in_place;
use insystem_core::{ExportedBlock, Located, SharedStore, StoreKind};
use insystem_kvkey::BlockHash;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::engine_thread::{EngineHandle, KvInfo};
use crate::http::{err, Shared};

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

/// Whether `source` is the peer `pattern`, where a leading `*.` in its host is one host label.
fn peer_matches(pattern: &str, source: &str) -> bool {
    let Some((scheme, rest)) = pattern.split_once("://*.") else { return pattern == source };
    source.strip_prefix(scheme).and_then(|s| s.strip_prefix("://")).and_then(|s| s.split_once('.')).is_some_and(|(label, tail)| {
        !label.is_empty() && label.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-') && tail == rest
    })
}

#[derive(Deserialize)]
pub struct Hashes {
    hashes: Vec<BlockHash>,
}

/// `POST /kv/blocks {"hashes": [...]}`: the store's entries for a prefix, up to the first hash
/// it lacks, as bytes.
pub async fn kv_blocks(State(app): State<Shared>, Json(req): Json<Hashes>) -> Response {
    match app.engine.export(req.hashes).await {
        Ok(Ok(blocks)) => ([(axum::http::header::CONTENT_TYPE, "application/octet-stream")], encode(&blocks)).into_response(),
        Ok(Err(e)) => err(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")),
        Err(stopped) => stopped.into_response(),
    }
}

/// `POST /kv/locate`'s answer: where the store holds a prefix's entries.
#[derive(Serialize, Deserialize)]
pub struct Locations {
    /// The store's [`SharedStore::id`].
    store: Option<u64>,
    located: Vec<Located>,
}

/// `POST /kv/locate {"hashes": [...]}`: where the store holds each entry of a prefix, up to the
/// first hash it lacks.
pub async fn kv_locate(State(app): State<Shared>, Json(req): Json<Hashes>) -> Response {
    let store = match app.engine.kv_info().await {
        Ok(info) => info.shared_store.map(|s| s.id),
        Err(stopped) => return stopped.into_response(),
    };
    match app.engine.locate(req.hashes).await {
        Ok(Ok(located)) => Json(Locations { store, located }).into_response(),
        Ok(Err(e)) => err(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")),
        Err(stopped) => stopped.into_response(),
    }
}

/// What a decode engine fetches KV with.
pub struct Transfer {
    /// The peers requests may name, base URLs.
    allowed: Vec<String>,
    client: reqwest::Client,
    /// This engine's KV layout; a peer must have the same.
    fingerprint: String,
    /// The kind of this engine's store, when other processes can map it.
    store_kind: Option<StoreKind>,
    /// Each peer's store, when this engine copies from it store to store; `None` when it takes
    /// bytes.
    peers: Mutex<HashMap<String, Option<SharedStore>>>,
}

impl Transfer {
    /// `api_key` is sent to peers, which run with the same key as this engine.
    pub fn new(allowed: &[String], own: &KvInfo, api_key: Option<&str>) -> anyhow::Result<Self> {
        let mut headers = reqwest::header::HeaderMap::new();
        if let Some(k) = api_key {
            headers.insert(reqwest::header::AUTHORIZATION, format!("Bearer {k}").parse()?);
        }
        Ok(Self {
            allowed: allowed.iter().map(|p| p.trim_end_matches('/').to_string()).collect(),
            client: reqwest::Client::builder().no_proxy().default_headers(headers).connect_timeout(std::time::Duration::from_secs(2)).build()?,
            fingerprint: own.fingerprint.clone(),
            store_kind: own.shared_store.as_ref().map(|s| s.kind),
            peers: Mutex::new(HashMap::new()),
        })
    }

    /// Fetches the blocks of `prompt` this engine lacks from the peer a request names in
    /// `x-kv-source`, into the block store. Any failure leaves the prompt to be computed here.
    pub async fn fetch_prefix(&self, engine: &EngineHandle, headers: &HeaderMap, prompt: &[u32], salt: Option<&str>) {
        let Some(source) = headers.get(SOURCE_HEADER).and_then(|v| v.to_str().ok()).map(|s| s.trim_end_matches('/')) else { return };
        if !self.allowed.iter().any(|p| peer_matches(p, source)) {
            crate::log::warn("kv source is not a --kv-peer; computing the prompt", json!({"source": source}));
            return;
        }
        let t0 = Instant::now();
        let peer_store = match self.peer(source).await {
            Ok(p) => p,
            Err(e) => {
                crate::log::warn("kv peer unusable; computing the prompt", json!({"source": source, "error": e}));
                return;
            }
        };
        let Ok((hashes, held)) = engine.held(prompt.to_vec(), salt.map(String::from)).await else { return };
        let want = &hashes[held..];
        if want.is_empty() {
            return;
        }
        let log = |path: &str, blocks: usize| crate::log::info("kv fetched", json!({"source": source, "path": path, "blocks": blocks, "wanted": want.len(), "ms": t0.elapsed().as_millis() as u64}));
        if let Some(store) = peer_store {
            match self.copy(engine, source, store, want).await {
                Ok(n) => return log("store", n),
                Err(e) => {
                    // The peer may have restarted with a new store: describe it afresh next time.
                    self.forget(source);
                    crate::log::warn("store to store kv copy failed; fetching bytes", json!({"source": source, "error": e}));
                }
            }
        }
        match self.bytes(source, want).await {
            Ok(blocks) => {
                let n = blocks.iter().map(|b| b.hash).collect::<HashSet<_>>().len();
                match engine.import(blocks).await {
                    Ok(Ok(())) => log("bytes", n),
                    Ok(Err(e)) => crate::log::warn("kv import failed; computing the prompt", json!({"source": source, "error": format!("{e:#}")})),
                    Err(_) => {}
                }
            }
            Err(e) => {
                self.forget(source);
                crate::log::warn("kv fetch failed; computing the prompt", json!({"source": source, "error": e}));
            }
        }
    }

    /// The peer's store when this engine copies from it store to store, from cache or from its
    /// `/kv/info`; `Err` when its KV layout differs from this engine's.
    async fn peer(&self, source: &str) -> Result<Option<SharedStore>, String> {
        if let Some(p) = self.peers.lock().expect("peers lock").get(source) {
            return Ok(p.clone());
        }
        let info: KvInfo = self.get_json(&format!("{source}/kv/info"), None).await?;
        if info.fingerprint != self.fingerprint {
            return Err(format!("its KV layout {} differs from this engine's {}", info.fingerprint, self.fingerprint));
        }
        let machine = insystem_core::blockstore::machine_id();
        let store = info.shared_store.filter(|s| !machine.is_empty() && s.machine == machine && Some(s.kind) == self.store_kind);
        self.peers.lock().expect("peers lock").insert(source.to_string(), store.clone());
        Ok(store)
    }

    fn forget(&self, source: &str) {
        self.peers.lock().expect("peers lock").remove(source);
    }

    /// Copies the prefix `hashes` from the peer's store into this engine's and indexes the
    /// entries still in place after the copy. Returns the blocks kept.
    async fn copy(&self, engine: &EngineHandle, source: &str, store: SharedStore, hashes: &[BlockHash]) -> Result<usize, String> {
        let before = self.locate(source, &store, hashes).await?;
        engine.copy_from(store.clone(), before.clone()).await.map_err(|e| e.to_string())?.map_err(|e| format!("{e:#}"))?;
        let keep = match self.locate(source, &store, hashes).await {
            Ok(after) => still_in_place(&before, &after),
            Err(_) => 0,
        };
        let entries: Vec<(BlockHash, u32)> = before.iter().map(|l| (l.hash, l.group)).collect();
        engine.commit(entries, keep).await.map_err(|e| e.to_string())?;
        Ok(before[..keep].iter().map(|l| l.hash).collect::<HashSet<_>>().len())
    }

    async fn locate(&self, source: &str, store: &SharedStore, hashes: &[BlockHash]) -> Result<Vec<Located>, String> {
        let r: Locations = self.get_json(&format!("{source}/kv/locate"), Some(json!({"hashes": hashes}))).await?;
        if r.store != Some(store.id) {
            return Err("the peer's store changed".into());
        }
        Ok(r.located)
    }

    async fn bytes(&self, source: &str, hashes: &[BlockHash]) -> Result<Vec<ExportedBlock>, String> {
        let url = format!("{source}/kv/blocks");
        let r = self.client.post(&url).header("content-type", "application/json").body(json!({"hashes": hashes}).to_string()).send().await.map_err(|e| e.to_string())?;
        if !r.status().is_success() {
            return Err(format!("{url}: {}", r.status()));
        }
        decode(&r.bytes().await.map_err(|e| e.to_string())?)
    }

    /// GETs `url`, or POSTs `body` to it, and parses the JSON answer.
    async fn get_json<T: serde::de::DeserializeOwned>(&self, url: &str, body: Option<serde_json::Value>) -> Result<T, String> {
        let req = match body {
            Some(b) => self.client.post(url).header("content-type", "application/json").body(b.to_string()),
            None => self.client.get(url),
        };
        let r = req.send().await.map_err(|e| e.to_string())?;
        if !r.status().is_success() {
            return Err(format!("{url}: {}", r.status()));
        }
        serde_json::from_slice(&r.bytes().await.map_err(|e| e.to_string())?).map_err(|e| format!("{url}: {e}"))
    }
}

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

    #[test]
    fn peers_match_exactly_or_by_one_label() {
        assert!(peer_matches("http://10.0.0.5:8001", "http://10.0.0.5:8001"));
        assert!(!peer_matches("http://10.0.0.5:8001", "http://10.0.0.5:8002"));
        let p = "http://*.r-insystem-engine:8000";
        assert!(peer_matches(p, "http://r-insystem-engine-3.r-insystem-engine:8000"));
        for bad in ["http://.r-insystem-engine:8000", "http://a.b.r-insystem-engine:8000", "https://a.r-insystem-engine:8000", "http://a.r-insystem-engine:8000/x",
                    "http://evil.com@a.r-insystem-engine:8000", "http://r-insystem-engine:8000", "http://a.r-insystem-engine:80000"] {
            assert!(!peer_matches(p, bad), "{bad}");
        }
    }
}
