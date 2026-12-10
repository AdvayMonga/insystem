//! Safetensors shards, memory-mapped. The header format is 8 bytes of little-endian JSON length,
//! the JSON (name → dtype, shape, data_offsets), then the data.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use anyhow::{bail, Context};
use memmap2::Mmap;
use serde_json::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    BF16,
    F16,
    F32,
    /// Raw bytes, such as packed MXFP4 blocks and their scales.
    U8,
}

impl DType {
    fn parse(s: &str) -> anyhow::Result<Self> {
        Ok(match s {
            "BF16" => DType::BF16,
            "F16" => DType::F16,
            "F32" => DType::F32,
            "U8" => DType::U8,
            other => bail!("unsupported tensor dtype {other}"),
        })
    }
    pub fn size(&self) -> usize {
        match self {
            DType::U8 => 1,
            DType::BF16 | DType::F16 => 2,
            DType::F32 => 4,
        }
    }
}

pub struct TensorView<'a> {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub bytes: &'a [u8],
}

struct Entry {
    shard: usize,
    dtype: DType,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

pub struct WeightStore {
    shards: Vec<Mmap>,
    index: HashMap<String, Entry>,
    /// LoRA updates merged into the weights they name as those are read.
    lora: HashMap<String, Lora>,
    lora_id: String,
}

/// A LoRA update of one weight, `scale * b @ a`: `a` is r x in, `b` is out x r.
struct Lora {
    a: Vec<f32>,
    b: Vec<f32>,
    r: usize,
    scale: f32,
}

/// The magnitudes a 4-bit MXFP4 code names; bit 3 is the sign.
pub const FP4: [f32; 8] = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];

/// `w` as MXFP4: per 32 values, 16 bytes of 4-bit codes (low nibble first), and one scale byte,
/// the power of two (bias 127) that loses least.
pub fn mxfp4_pack(w: &[f32]) -> (Vec<u8>, Vec<u8>) {
    let code = |y: f32| [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.].iter().filter(|&&t| y > t).count();
    let (mut blocks, mut scales) = (Vec::with_capacity(w.len() / 2), Vec::with_capacity(w.len() / 32));
    for g in w.chunks_exact(32) {
        let max = g.iter().fold(0f32, |m, x| m.max(x.abs()));
        // The largest value lands in [4, 8) or, one power up, in [2, 4).
        let e0 = if max > 0. { max.log2().floor() as i32 - 2 } else { 0 };
        let err = |e: i32| g.iter().map(|x| (x.abs() - FP4[code(x.abs() * 2f32.powi(-e))] * 2f32.powi(e)).powi(2)).sum::<f32>();
        let e = if err(e0 + 1) < err(e0) { e0 + 1 } else { e0 }.clamp(-127, 128);
        let nib = |x: f32| (code(x.abs() * 2f32.powi(-e)) | if x < 0. { 8 } else { 0 }) as u8;
        blocks.extend(g.chunks_exact(2).map(|p| nib(p[0]) | nib(p[1]) << 4));
        scales.push((e + 127) as u8);
    }
    (blocks, scales)
}

pub fn bf16_to_f32(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

/// Round-to-nearest-even f32 → bf16.
pub fn f32_to_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return 0x7fc0;
    }
    let rounding = 0x7fff + ((b >> 16) & 1);
    ((b + rounding) >> 16) as u16
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            let mut e = 127 - 15 + 1;
            let mut m = frac;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            (sign << 31) | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xff << 23) | (frac << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

impl WeightStore {
    /// Identifies the checkpoint's contents: every shard's length and 64 evenly spaced 4 KiB
    /// samples of its bytes. Different fine-tunes of one architecture differ in every sample.
    pub fn content_id(&self) -> String {
        const SAMPLES: usize = 64;
        const LEN: usize = 4096;
        let mut h = xxhash_rust::xxh3::Xxh3::new();
        for mm in &self.shards {
            h.update(&(mm.len() as u64).to_le_bytes());
            let span = mm.len().saturating_sub(LEN);
            for i in 0..SAMPLES {
                let at = span / (SAMPLES - 1) * i;
                h.update(&mm[at..(at + LEN).min(mm.len())]);
            }
        }
        h.update(self.lora_id.as_bytes());
        format!("{:032x}", h.digest128())
    }

    /// `open`, then `with_lora` when an adapter is given.
    pub fn open_with(dir: &Path, lora: Option<&Path>) -> anyhow::Result<Self> {
        let store = Self::open(dir)?;
        match lora {
            Some(l) => store.with_lora(l),
            None => Ok(store),
        }
    }

    /// The store with the PEFT LoRA adapter in `dir` merged into the dense weights it targets.
    pub fn with_lora(mut self, dir: &Path) -> anyhow::Result<Self> {
        let cfg: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("adapter_config.json")).with_context(|| format!("no adapter_config.json in {}", dir.display()))?)?;
        let empty = |k: &str| cfg.get(k).and_then(Value::as_object).is_none_or(|o| o.is_empty());
        anyhow::ensure!(cfg["use_dora"].as_bool() != Some(true) && empty("rank_pattern") && empty("alpha_pattern"), "only plain LoRA adapters are supported (no DoRA, rank or alpha patterns)");
        let alpha = cfg["lora_alpha"].as_f64().context("lora_alpha")? as f32;
        let adapter = Self::open(dir)?;
        for name in adapter.names() {
            let Some(module) = name.strip_suffix(".lora_A.weight") else {
                anyhow::ensure!(name.ends_with(".lora_B.weight"), "adapter tensor `{name}` is not a LoRA matrix");
                continue;
            };
            let target = format!("{}.weight", module.strip_prefix("base_model.model.").unwrap_or(module));
            let shape = match self.index.get(&target) {
                Some(e) if e.dtype != DType::U8 => &e.shape,
                _ => bail!("the adapter targets `{target}`, which this model does not hold as a dense weight"),
            };
            let (a, sa) = adapter.f32(name)?;
            let (b, sb) = adapter.f32(&format!("{module}.lora_B.weight"))?;
            anyhow::ensure!(sa.len() == 2 && sb.len() == 2 && sb[1] == sa[0] && shape[..] == [sb[0], sa[1]], "adapter shapes {sa:?} and {sb:?} do not fit `{target}` {shape:?}");
            let r = sa[0];
            let scale = alpha / if cfg["use_rslora"].as_bool() == Some(true) { (r as f32).sqrt() } else { r as f32 };
            self.lora.insert(target, Lora { a, b, r, scale });
        }
        anyhow::ensure!(!self.lora.is_empty(), "no LoRA matrices in {}", dir.display());
        self.lora_id = adapter.content_id();
        Ok(self)
    }

    /// Adds `name`'s LoRA update, if it has one, to its values `w`.
    fn merge(&self, name: &str, w: &mut [f32]) {
        let Some(l) = self.lora.get(name) else { return };
        let n_in = l.a.len() / l.r;
        for (row, b) in w.chunks_exact_mut(n_in).zip(l.b.chunks_exact(l.r)) {
            for (a, &bk) in l.a.chunks_exact(n_in).zip(b) {
                let c = bk * l.scale;
                for (x, &y) in row.iter_mut().zip(a) {
                    *x += c * y;
                }
            }
        }
    }

    pub fn open(dir: &Path) -> anyhow::Result<Self> {
        let mut files: Vec<_> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("safetensors"))
            .collect();
        files.sort();
        if files.is_empty() {
            bail!("no .safetensors files in {}", dir.display());
        }
        let mut shards = Vec::new();
        let mut index = HashMap::new();
        for (si, path) in files.iter().enumerate() {
            let file = File::open(path)?;
            // SAFETY: the file is opened read-only and not modified while mapped.
            let mm = unsafe { Mmap::map(&file)? };
            let n = u64::from_le_bytes(mm[..8].try_into().unwrap()) as usize;
            let header: Value = serde_json::from_slice(&mm[8..8 + n]).with_context(|| format!("header of {}", path.display()))?;
            let base = 8 + n;
            for (name, meta) in header.as_object().context("header is not an object")? {
                if name == "__metadata__" {
                    continue;
                }
                let dtype = DType::parse(meta["dtype"].as_str().context("dtype")?)?;
                let shape = meta["shape"].as_array().context("shape")?.iter().map(|x| x.as_u64().unwrap() as usize).collect();
                let off = meta["data_offsets"].as_array().context("data_offsets")?;
                let (s, e) = (off[0].as_u64().unwrap() as usize, off[1].as_u64().unwrap() as usize);
                index.insert(name.clone(), Entry { shard: si, dtype, shape, start: base + s, end: base + e });
            }
            shards.push(mm);
        }
        Ok(Self { shards, index, lora: HashMap::new(), lora_id: String::new() })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.index.keys()
    }

    pub fn get(&self, name: &str) -> anyhow::Result<TensorView<'_>> {
        let e = self.index.get(name).with_context(|| format!("weight `{name}` not found"))?;
        Ok(TensorView { dtype: e.dtype, shape: e.shape.clone(), bytes: &self.shards[e.shard][e.start..e.end] })
    }

    /// The tensor as bf16, converting if stored otherwise.
    pub fn bf16(&self, name: &str) -> anyhow::Result<(Vec<u16>, Vec<usize>)> {
        if self.lora.contains_key(name) {
            let (v, shape) = self.f32(name)?;
            return Ok((v.into_iter().map(f32_to_bf16).collect(), shape));
        }
        let t = self.get(name)?;
        let v = match t.dtype {
            DType::BF16 => t.bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect(),
            DType::F16 => t.bytes.chunks_exact(2).map(|c| f32_to_bf16(f16_to_f32(u16::from_le_bytes([c[0], c[1]])))).collect(),
            DType::F32 => t.bytes.chunks_exact(4).map(|c| f32_to_bf16(f32::from_le_bytes(c.try_into().unwrap()))).collect(),
            DType::U8 => bail!("weight `{name}` is raw bytes, not a float tensor"),
        };
        Ok((v, t.shape))
    }

    /// The tensor as f32.
    pub fn f32(&self, name: &str) -> anyhow::Result<(Vec<f32>, Vec<usize>)> {
        let t = self.get(name)?;
        let mut v: Vec<f32> = match t.dtype {
            DType::BF16 => t.bytes.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            DType::F16 => t.bytes.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            DType::F32 => t.bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            DType::U8 => bail!("weight `{name}` is raw bytes, not a float tensor"),
        };
        self.merge(name, &mut v);
        Ok((v, t.shape))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_roundtrip() {
        for x in [0.0f32, 1.0, -2.5, 3.140625, 1e-3] {
            let y = bf16_to_f32(f32_to_bf16(x));
            assert!((x - y).abs() <= x.abs() * 0.008, "{x} {y}");
        }
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
    }

    #[test]
    fn mxfp4_packs_what_it_can_hold_exactly() {
        let unpack = |b: &[u8], s: &[u8]| -> Vec<f32> {
            let v = |n: u8, s: u8| FP4[(n & 7) as usize] * if n & 8 != 0 { -1. } else { 1. } * 2f32.powi(s as i32 - 127);
            b.iter().enumerate().flat_map(|(i, &x)| [v(x & 15, s[i / 16]), v(x >> 4, s[i / 16])]).collect()
        };
        // Every code at two scales, then a group of small values and one of zeros.
        let mut w: Vec<f32> = (0..64).map(|i| FP4[i % 8] * if i % 16 < 8 { 1. } else { -1. } * if i < 32 { 0.125 } else { 1024. }).collect();
        w.extend((0..32).map(|i| if i == 5 { 0.75 } else { 0.25 }));
        w.extend([0.; 32]);
        let (b, s) = mxfp4_pack(&w);
        assert_eq!((b.len(), s.len()), (64, 4));
        assert_eq!(unpack(&b, &s), w);
        // Anything else lands within half a step of the group's scale.
        let w: Vec<f32> = (0..32).map(|i| (i as f32 * 0.37).sin() * 0.02).collect();
        let (b, s) = mxfp4_pack(&w);
        let step = 2f32.powi(s[0] as i32 - 127);
        assert!(unpack(&b, &s).iter().zip(&w).all(|(a, x)| (a - x).abs() <= step), "{s:?}");
    }

    fn safetensors(path: &Path, tensors: &[(&str, Vec<usize>, Vec<f32>)]) {
        let (mut header, mut data) = (serde_json::Map::new(), Vec::new());
        for (name, shape, v) in tensors {
            let start = data.len();
            data.extend(v.iter().flat_map(|x| x.to_le_bytes()));
            header.insert(name.to_string(), serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]}));
        }
        let h = serde_json::to_vec(&header).unwrap();
        std::fs::write(path, [&(h.len() as u64).to_le_bytes()[..], &h, &data].concat()).unwrap();
    }

    #[test]
    fn lora_is_merged_into_the_weight_it_targets() {
        let dir = std::env::temp_dir().join(format!("insystem-lora-{}", std::process::id()));
        let ad = dir.join("adapter");
        std::fs::create_dir_all(&ad).unwrap();
        // w is 2 x 3, a is 1 x 3, b is 2 x 1, scale is alpha / r = 2.
        safetensors(&dir.join("model.safetensors"), &[("model.q.weight", vec![2, 3], vec![1., 2., 3., 4., 5., 6.]), ("model.o.weight", vec![1, 1], vec![7.])]);
        safetensors(&ad.join("adapter_model.safetensors"), &[("base_model.model.model.q.lora_A.weight", vec![1, 3], vec![1., 0., -1.]), ("base_model.model.model.q.lora_B.weight", vec![2, 1], vec![0.5, 2.])]);
        std::fs::write(ad.join("adapter_config.json"), r#"{"r": 1, "lora_alpha": 2}"#).unwrap();
        let base = WeightStore::open(&dir).unwrap();
        let id = base.content_id();
        let s = base.with_lora(&ad).unwrap();
        assert_eq!(s.f32("model.q.weight").unwrap().0, [2., 2., 2., 8., 5., 2.]);
        assert_eq!(s.bf16("model.q.weight").unwrap().0, [2., 2., 2., 8., 5., 2.].map(f32_to_bf16));
        assert_eq!(s.f32("model.o.weight").unwrap().0, [7.]);
        assert_ne!(s.content_id(), id);
        std::fs::write(ad.join("adapter_config.json"), r#"{"r": 1, "lora_alpha": 2, "use_dora": true}"#).unwrap();
        assert!(WeightStore::open(&dir).unwrap().with_lora(&ad).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
