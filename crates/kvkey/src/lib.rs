//! Identity of KV cache blocks.
//!
//! A block of tokens is named by a 128-bit hash chained over its parent block's hash, so two
//! blocks share a hash exactly when they hold the same tokens after the same prefix, under the
//! same model and KV layout. Engines, routers and KV stores compute it independently and must
//! agree, so the byte encoding is fixed:
//!
//! ```text
//! root(fingerprint)              = xxh3_128("insystem-kv-v1" 0x00 fingerprint)
//! chain(parent, tokens, extra)   = xxh3_128(parent as u128 LE
//!                                           ++ len(tokens) as u32 LE
//!                                           ++ each token as u32 LE
//!                                           ++ extra)
//! ```
//!
//! The fingerprint names the model and everything that changes what the KV bytes are (dtype,
//! layout, parallel sharding). A request's chain starts at the root, or at `salted(root, salt)`
//! when the request carries a cache salt, which keeps its blocks unreachable from other salts.

use std::fmt;

use xxhash_rust::xxh3::Xxh3;

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct BlockHash(pub u128);

impl fmt::Debug for BlockHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:032x}", self.0)
    }
}

impl fmt::Display for BlockHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

/// Serialized as 32 lowercase hex digits.
impl serde::Serialize for BlockHash {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&format!("{self}"))
    }
}

impl<'de> serde::Deserialize<'de> for BlockHash {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let s = <std::borrow::Cow<'de, str>>::deserialize(d)?;
        u128::from_str_radix(&s, 16).map(BlockHash).map_err(serde::de::Error::custom)
    }
}

const DOMAIN: &[u8] = b"insystem-kv-v1\0";

pub fn root(fingerprint: &str) -> BlockHash {
    let mut h = Xxh3::new();
    h.update(DOMAIN);
    h.update(fingerprint.as_bytes());
    BlockHash(h.digest128())
}

pub fn chain(parent: BlockHash, tokens: &[u32], extra: &[u8]) -> BlockHash {
    let mut h = Xxh3::new();
    h.update(&parent.0.to_le_bytes());
    h.update(&(tokens.len() as u32).to_le_bytes());
    for t in tokens {
        h.update(&t.to_le_bytes());
    }
    h.update(extra);
    BlockHash(h.digest128())
}

/// The start of the chain for requests that carry `salt`.
pub fn salted(root: BlockHash, salt: &str) -> BlockHash {
    chain(root, &[], salt.as_bytes())
}

/// Hashes of the full blocks of `tokens`, starting from `start`.
pub fn block_hashes(start: BlockHash, tokens: &[u32], block_size: usize) -> Vec<BlockHash> {
    let mut parent = start;
    tokens
        .chunks_exact(block_size)
        .map(|b| {
            parent = chain(parent, b, &[]);
            parent
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoding_is_fixed() {
        // Pinned values: a change here breaks every router and store that shares these keys.
        let r = root("test-model");
        assert_eq!(format!("{r}"), format!("{:032x}", r.0));
        let a = chain(r, &[1, 2, 3, 4], &[]);
        let b = chain(r, &[1, 2, 3, 4], &[]);
        assert_eq!(a, b);
        assert_ne!(a, chain(r, &[1, 2, 3, 5], &[]));
        assert_ne!(a, chain(root("other-model"), &[1, 2, 3, 4], &[]));
        // Token count is encoded, so tokens cannot be confused with extra bytes.
        assert_ne!(chain(r, &[1], &[]), chain(r, &[], &1u32.to_le_bytes()));
        assert_eq!(r.0, 104714410198585971639532815721422156432);
        assert_eq!(a.0, 99609190527343122683777444311455028917);
    }

    #[test]
    fn salt_and_blocks() {
        let r = root("m");
        let toks: Vec<u32> = (0..10).collect();
        let hs = block_hashes(r, &toks, 4);
        assert_eq!(hs.len(), 2);
        assert_eq!(hs[1], chain(hs[0], &toks[4..8], &[]));
        assert_ne!(block_hashes(salted(r, "tenant-a"), &toks, 4), hs);
    }
}
