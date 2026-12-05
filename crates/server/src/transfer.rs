//! KV transfer between engines. A prefill engine (`--role prefill`) keeps each finished
//! request's blocks in its store and serves them at `POST /kv/blocks`; a decode engine sent a
//! request with `x-kv-source: URL` (a peer it lists with `--kv-peer`) first fetches the prompt's
//! blocks it lacks from there into its own store, so the request is admitted as a store hit.
//!
//! Blocks travel as raw bytes, one after another: hash (16 bytes), group (4), element count (4),
//! then that many bf16 values, all little-endian.

use std::time::Instant;

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use insystem_core::ExportedBlock;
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

/// Fetches the blocks of `prompt` this engine lacks from the peer a request names in
/// `x-kv-source`, into the block store. Any failure leaves the prompt to be computed here.
pub async fn fetch_prefix(app: &App, headers: &HeaderMap, prompt: &[u32], salt: Option<&str>) {
    let Some(source) = headers.get(SOURCE_HEADER).and_then(|v| v.to_str().ok()).map(|s| s.trim_end_matches('/')) else { return };
    if !app.kv_peers.iter().any(|p| p == source) {
        crate::log::warn("kv source is not a --kv-peer; computing the prompt", json!({"source": source}));
        return;
    }
    let t0 = Instant::now();
    let (reply, rx) = oneshot::channel();
    if app.tx.send(Cmd::Held { prompt: prompt.to_vec(), salt: salt.map(String::from), reply }).is_err() {
        return;
    }
    let Ok((hashes, held)) = rx.await else { return };
    if held == hashes.len() {
        return;
    }
    let url = format!("{source}/kv/blocks");
    let got = async {
        let r = app.client.post(&url).header("content-type", "application/json").body(json!({"hashes": hashes[held..]}).to_string()).send().await.map_err(|e| e.to_string())?;
        if !r.status().is_success() {
            return Err(format!("{url}: {}", r.status()));
        }
        decode(&r.bytes().await.map_err(|e| e.to_string())?)
    }
    .await;
    match got {
        Ok(blocks) => {
            let n = blocks.iter().map(|b| b.hash).collect::<std::collections::HashSet<_>>().len();
            let bytes: usize = blocks.iter().map(|b| 2 * b.data.len()).sum();
            crate::log::info("kv fetched", json!({"source": source, "blocks": n, "wanted": hashes.len() - held, "bytes": bytes, "ms": t0.elapsed().as_millis() as u64}));
            let _ = app.tx.send(Cmd::Import(blocks));
        }
        Err(e) => crate::log::warn("kv fetch failed; computing the prompt", json!({"source": source, "error": e})),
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
}
