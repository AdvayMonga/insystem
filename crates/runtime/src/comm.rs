//! Collective communication between the ranks of a sharded model. [`LocalComm`] connects ranks
//! that are threads of one process; a GPU backend (NCCL) implements the same trait.

use std::sync::{Arc, Barrier, Mutex};

pub trait Comm: Send + Sync {
    fn rank(&self) -> usize;
    fn size(&self) -> usize;
    /// Replaces `x` on every rank with the sum of every rank's `x`, added in rank order so all
    /// ranks get the same bits.
    fn all_reduce_sum(&self, x: &mut [f32]);
}

struct Group {
    slots: Vec<Mutex<Vec<f32>>>,
    barrier: Barrier,
}

pub struct LocalComm {
    rank: usize,
    group: Arc<Group>,
}

impl LocalComm {
    /// The ranks of a group of `size` threads, one each.
    pub fn group(size: usize) -> Vec<LocalComm> {
        let group = Arc::new(Group { slots: (0..size).map(|_| Mutex::new(Vec::new())).collect(), barrier: Barrier::new(size) });
        (0..size).map(|rank| LocalComm { rank, group: group.clone() }).collect()
    }
}

impl Comm for LocalComm {
    fn rank(&self) -> usize {
        self.rank
    }

    fn size(&self) -> usize {
        self.group.slots.len()
    }

    fn all_reduce_sum(&self, x: &mut [f32]) {
        let g = &self.group;
        {
            let mut mine = g.slots[self.rank].lock().expect("comm slot");
            mine.clear();
            mine.extend_from_slice(x);
        }
        g.barrier.wait();
        x.fill(0.0);
        for slot in &g.slots {
            let s = slot.lock().expect("comm slot");
            for (o, v) in x.iter_mut().zip(s.iter()) {
                *o += v;
            }
        }
        // No rank refills its slot until every rank has read them all.
        g.barrier.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranks_agree_on_the_sum() {
        let out: Vec<Vec<f32>> = std::thread::scope(|s| {
            let hs: Vec<_> = LocalComm::group(3)
                .into_iter()
                .map(|c| {
                    s.spawn(move || {
                        let mut last = Vec::new();
                        for round in 0..50 {
                            let mut x = vec![c.rank() as f32 + round as f32, 1.0];
                            c.all_reduce_sum(&mut x);
                            last = x;
                        }
                        last
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert!(out.iter().all(|x| *x == vec![3.0 + 3.0 * 49.0, 3.0]), "{out:?}");
    }
}
