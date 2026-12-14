//! Expert placement for a model that does not fit its device. Every stacked
//! expert tensor sits in host memory, which the device reads in place, only
//! slower. Each layer also has device memory for some of its experts and
//! keeps copies of those routed to most there.

use zengpu::hal::{BufferHandle, GpuError, Scalar};

use super::layers::{Hot, Moe};
use super::plan::{Gpu, Kernels, Plan, flat};

/// `Hot::map` entry of an expert no device slot holds.
pub(super) const NO_SLOT: u32 = u32::MAX;
/// Share of an expert's score that survives one `rebalance`.
const DECAY: f32 = 0.5;
/// An expert replaces one on the device only when routed to this much more.
const KEEP: f32 = 1.25;

struct Slot {
    tally: BufferHandle,
    /// The stacked gate, up and down tensors and the bytes of one expert in each.
    cold: [(BufferHandle, u64); 3],
    /// Device memory for `held`, when that has slots.
    hot: Option<Hot>,
    /// The tally at the last `rebalance`.
    seen: Vec<u32>,
    score: Vec<f32>,
    /// The device slot of each expert, or `NO_SLOT`.
    at: Vec<u32>,
    /// The expert in each device slot.
    held: Vec<Option<usize>>,
}

pub(super) struct Tier {
    slots: Vec<Slot>,
}

impl Tier {
    /// Device slots for the spilled layers of `moes`, the same count in
    /// each, as many as `budget` bytes hold; `None` when no layer spills.
    pub fn new<'a>(
        gpu: &mut Gpu,
        k: &Kernels,
        moes: impl Iterator<Item = &'a mut Moe>,
        budget: u64,
    ) -> Result<Option<Self>, GpuError> {
        let mut found = Vec::new();
        for m in moes {
            let Some(tally) = m.tally else { continue };
            let mut cold = [(m.gate.buf, 0), (m.up.buf, 0), (m.down.buf, 0)];
            for mat in &mut cold {
                mat.1 = gpu.device.buffer_size(mat.0)? / u64::from(m.experts);
            }
            found.push((m, tally, cold));
        }
        if found.is_empty() {
            return Ok(None);
        }
        let sizes = || found.iter().flat_map(|f| f.2).map(|mat| mat.1);
        // `moe_fetch` copies whole 8-byte words.
        let count = match sizes().all(|bytes| bytes.is_multiple_of(8)) {
            true => budget.checked_div(sizes().sum()).unwrap_or(0) as usize,
            false => 0,
        };
        let mut slots = Vec::with_capacity(found.len());
        for (m, tally, cold) in found {
            let n = m.experts as usize;
            let held = vec![None; count.min(n)];
            if !held.is_empty() {
                let mut mats = [tally; 3];
                for (hot, mat) in mats.iter_mut().zip(cold) {
                    *hot = gpu.buffer(held.len() * mat.1 as usize)?;
                }
                let map = gpu.buffer(4 * n)?;
                m.hot = Some(Hot { map, mats });
            }
            slots.push(Slot {
                tally,
                cold,
                hot: m.hot,
                seen: vec![0; n],
                score: vec![0.0; n],
                at: vec![NO_SLOT; n],
                held,
            });
        }
        let mut tier = Self { slots };
        tier.rebalance(gpu, k)?;
        Ok(Some(tier))
    }

    /// Experts the device holds, and all experts.
    pub fn experts(&self) -> (usize, usize) {
        let all = self.slots.iter().map(|s| s.at.len()).sum();
        (self.slots.iter().map(|s| s.held.len()).sum(), all)
    }

    /// Reads the tallies and copies the experts routed to most into the
    /// device slots, over those routed to least. No submission may be
    /// pending.
    pub fn rebalance(&mut self, gpu: &Gpu, k: &Kernels) -> Result<(), GpuError> {
        let mut p = Plan::new(k, 1);
        let mut maps = Vec::new();
        for s in &mut self.slots {
            let Some(hot) = s.hot else { continue };
            let raw = gpu
                .device
                .read_buffer(s.tally, 0, 4 * s.seen.len() as u64)?;
            for (e, w) in raw.as_chunks::<4>().0.iter().enumerate() {
                let now = u32::from_le_bytes(*w);
                s.score[e] = s.score[e] * DECAY + now.wrapping_sub(s.seen[e]) as f32;
                s.seen[e] = now;
            }
            let moved = s.swap();
            let mut i = 0;
            while i < moved.len() {
                let (e, slot) = moved[i];
                let mut run = 1;
                while moved.get(i + run) == Some(&(e + run, slot + run)) {
                    run += 1;
                }
                for (&(src, bytes), &dst) in s.cold.iter().zip(&hot.mats) {
                    let scalars = [e, slot, run, bytes as usize].map(|v| Scalar::U32(v as u32));
                    let threads = (run as u64 * bytes).div_ceil(64) as u32;
                    p.launch(k.moe_fetch, &[src, dst], scalars.to_vec(), flat(threads));
                }
                i += run;
            }
            if !moved.is_empty() {
                let map: Vec<u8> = s.at.iter().flat_map(|a| a.to_le_bytes()).collect();
                maps.push((hot.map, map));
            }
        }
        gpu.submit(&p.ops)?;
        for (map, bytes) in maps {
            gpu.device.write_buffer(map, 0, &bytes)?;
        }
        Ok(())
    }
}

impl Slot {
    /// Gives the device slots to the experts with the best scores and
    /// returns each expert that needs a copy with its slot, by expert.
    fn swap(&mut self) -> Vec<(usize, usize)> {
        let score = &self.score;
        let mut rise: Vec<usize> = (0..score.len())
            .filter(|&e| self.at[e] == NO_SLOT)
            .collect();
        rise.sort_by(|&a, &b| score[b].total_cmp(&score[a]).then(a.cmp(&b)));
        // Free slots first, then those of the experts routed to least.
        let mut fall: Vec<usize> = (0..self.held.len()).collect();
        fall.sort_by(|&a, &b| match (self.held[a], self.held[b]) {
            (Some(x), Some(y)) => score[x].total_cmp(&score[y]),
            (x, y) => x.is_some().cmp(&y.is_some()),
        });
        let mut moved = Vec::new();
        for (e, slot) in rise.into_iter().zip(fall) {
            if let Some(old) = self.held[slot] {
                if score[e] <= KEEP * score[old] {
                    break;
                }
                self.at[old] = NO_SLOT;
            }
            self.at[e] = slot as u32;
            self.held[slot] = Some(e);
            moved.push((e, slot));
        }
        moved.sort_unstable();
        moved
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slot(experts: usize, slots: usize) -> Slot {
        let none = BufferHandle::from_parts(0, 0);
        Slot {
            tally: none,
            cold: [(none, 0); 3],
            hot: None,
            seen: vec![0; experts],
            score: vec![0.0; experts],
            at: vec![NO_SLOT; experts],
            held: vec![None; slots],
        }
    }

    #[test]
    fn slots_follow_the_scores() {
        let mut s = slot(6, 3);
        assert_eq!(s.swap(), [(0, 0), (1, 1), (2, 2)]);
        // Expert 4 is far ahead of an idle one, expert 5 is not ahead of expert 1.
        s.score = vec![0.0, 4.0, 9.0, 0.0, 8.0, 4.5];
        assert_eq!(s.swap(), [(4, 0)]);
        assert_eq!(s.at, [NO_SLOT, 1, 2, NO_SLOT, 0, NO_SLOT]);
        assert_eq!(s.held, [Some(4), Some(1), Some(2)]);
        s.score[5] = 5.5;
        assert_eq!(s.swap(), [(5, 1)]);
        assert_eq!(s.at, [NO_SLOT, NO_SLOT, 2, NO_SLOT, 0, 1]);
        assert!(s.swap().is_empty());
    }
}
