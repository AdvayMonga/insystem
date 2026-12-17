//! Where attention goes: probes of one query's softmax mass per KV block, summed over probes,
//! kept apart for full-attention and sliding-window layers.

use serde::Serialize;

use crate::engine::Hist;

/// Upper bounds in tokens of the distance from the query back to a block's last key.
pub const DISTANCE_BOUNDS: &[f64] = &[0.0, 16.0, 64.0, 256.0, 1024.0, 4096.0, 16384.0, 65536.0, 262144.0];
/// Upper bounds of the share of attended blocks that holds a given share of the mass.
pub const COVER_BOUNDS: &[f64] = &[0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0];
/// Shares of the mass whose covering blocks `AttnKind::cover` measures.
pub const COVER_MASS: [f64; 3] = [0.5, 0.9, 0.99];

#[derive(Clone, Debug, Default, Serialize)]
pub struct AttnKind {
    /// Probes recorded: one query token in one layer, its mass averaged over heads.
    pub probes: u64,
    /// `mass_by_distance[b]`: mass on blocks within `DISTANCE_BOUNDS[b]` tokens of the query and
    /// past the bound before; the last entry is past every bound.
    pub mass_by_distance: Vec<f64>,
    /// Mass on the sequence's first block (attention sinks), where a probe attends it.
    pub first_block_mass: f64,
    /// Mass on learned sink logits, outside every block (gpt-oss).
    pub sink_logit_mass: f64,
    /// Per `COVER_MASS` share of the mass on blocks: the fewest blocks holding it, over the
    /// blocks attended.
    pub cover: [Hist; 3],
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct AttnStats {
    pub full: AttnKind,
    pub window: AttnKind,
}

impl AttnStats {
    /// Records the mass on each block attended by a query at `pos`, starting at block `first`,
    /// and on learned sinks.
    pub fn record(&mut self, window: bool, first: usize, mass: &[f32], sink: f32, pos: usize, block_size: usize) {
        let k = if window { &mut self.window } else { &mut self.full };
        if k.mass_by_distance.is_empty() {
            k.mass_by_distance = vec![0.0; DISTANCE_BOUNDS.len() + 1];
        }
        k.probes += 1;
        for (i, &m) in mass.iter().enumerate() {
            let last_key = ((first + i + 1) * block_size - 1).min(pos);
            let dist = (pos - last_key) as f64;
            k.mass_by_distance[DISTANCE_BOUNDS.iter().position(|&b| dist <= b).unwrap_or(DISTANCE_BOUNDS.len())] += m as f64;
        }
        k.sink_logit_mass += sink as f64;
        if first == 0 {
            k.first_block_mass += mass.first().copied().unwrap_or(0.0) as f64;
        }
        let mut sorted: Vec<f32> = mass.to_vec();
        sorted.sort_unstable_by(|a, b| b.total_cmp(a));
        let total: f64 = sorted.iter().map(|&m| m as f64).sum();
        for (c, &share) in k.cover.iter_mut().zip(&COVER_MASS) {
            let mut acc = 0.0;
            let n = sorted.iter().position(|&m| {
                acc += m as f64;
                acc >= share * total
            });
            c.observe(COVER_BOUNDS, n.map_or(sorted.len(), |i| i + 1) as f64 / sorted.len().max(1) as f64);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_splits_mass_by_distance_sink_and_cover() {
        let mut s = AttnStats::default();
        // Query at 47 over 3 blocks of 16: the sink holds 0.6, the query's own block 0.3.
        s.record(false, 0, &[0.6, 0.1, 0.3], 0.0, 47, 16);
        let k = &s.full;
        assert_eq!(k.probes, 1);
        // Distances to each block's last key: 32, 16, 0.
        assert!((k.mass_by_distance[0] - 0.3).abs() < 1e-6 && (k.mass_by_distance[1] - 0.1).abs() < 1e-6 && (k.mass_by_distance[2] - 0.6).abs() < 1e-6);
        assert!((k.first_block_mass - 0.6).abs() < 1e-6);
        // 50%: 1 of 3 blocks; 90%: 2; 99%: 3.
        let ratio = |c: &Hist| c.sum;
        assert!((ratio(&k.cover[0]) - 1.0 / 3.0).abs() < 1e-6 && (ratio(&k.cover[1]) - 2.0 / 3.0).abs() < 1e-6 && (ratio(&k.cover[2]) - 1.0).abs() < 1e-6);
        // A window probe that starts past the first block counts no first-block mass. With half
        // the mass on a learned sink, cover is over the blocks' half: one of two blocks holds 50%.
        s.record(true, 2, &[0.4, 0.1], 0.5, 47, 16);
        assert_eq!((s.window.probes, s.window.first_block_mass, s.window.sink_logit_mass), (1, 0.0, 0.5));
        assert!((s.window.cover[0].sum - 0.5).abs() < 1e-6);
    }
}
