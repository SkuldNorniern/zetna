//! Expert placement for a model that does not fit its devices. Each expert
//! of a layer sits either in a device slot or in a host slot the device
//! reads in place, only slower, and `rebalance` swaps the experts routed to
//! most into the device slots.

use std::fs;
use std::ops::Range;

use zengpu::hal::{BufferHandle, GpuError};

use super::GpuModelError;
use super::layers::{Hot, Moe};
use super::plan::{Gpu, Kernels, Plan};
use crate::gguf::{GgufFile, TensorInfo};
use crate::model::ModelError;

/// Bit of a `Hot::map` entry whose slot is a host slot.
pub(super) const HOST_BIT: u32 = 1 << 31;
/// Share of an expert's score that survives one `rebalance`.
const DECAY: f32 = 0.5;
/// An expert replaces one on the device only when routed to this much more.
const KEEP: f32 = 1.25;
/// Host memory left to everything else after the host slots.
const HOST_RESERVE: u64 = 8 << 30;
/// Bytes read from the model file per copy while filling the slots.
const FILL_BYTES: u64 = 64 << 20;

struct Slot {
    tally: BufferHandle,
    /// Host slots of the gate, up and down matrices and the bytes of one expert in each.
    cold: [(BufferHandle, u64); 3],
    /// Device slots, when the layer has any.
    hot: Option<Hot>,
    /// The tally at the last `rebalance`.
    seen: Vec<u32>,
    score: Vec<f32>,
    /// The `Hot::map` entry of each expert.
    at: Vec<u32>,
    /// The expert in each device slot.
    held: Vec<usize>,
}

pub(super) struct Tier {
    slots: Vec<Slot>,
    /// Device memory for one expert of any matrix, for swaps.
    bounce: Option<BufferHandle>,
}

impl Tier {
    /// Device and host slots for the spilled layers of `moes`, filled from
    /// `g`: the same device slot count in each layer, as many as `budget`
    /// bytes hold, and host slots for the rest. `None` when no layer spills.
    pub fn new<'a>(
        gpu: &mut Gpu,
        g: &GgufFile,
        moes: impl Iterator<Item = &'a mut Moe>,
        budget: u64,
    ) -> Result<Option<Self>, GpuModelError> {
        let mut found = Vec::new();
        for m in moes {
            let Some(tally) = m.tally else { continue };
            let n = u64::from(m.experts);
            let mut mats = Vec::with_capacity(3);
            for part in ["gate", "up", "down"] {
                let name = format!("blk.{}.ffn_{part}_exps.weight", m.block);
                let t = g.tensor(&name).filter(|t| n > 0 && t.size % n == 0).ok_or(
                    ModelError::Tensor {
                        name,
                        expected: vec![n],
                    },
                )?;
                mats.push((t, t.size / n));
            }
            found.push((m, tally, mats));
        }
        let mats = || found.iter().flat_map(|f| &f.2).map(|mat| mat.1);
        let Some(widest) = mats().max() else {
            return Ok(None);
        };
        let per: u64 = mats().sum();
        let count = (budget.saturating_sub(widest) / per) as usize;
        let pinned: u64 = found
            .iter()
            .map(|f| {
                let n = f.0.experts as usize;
                (n - count.min(n)) as u64 * f.2.iter().map(|mat| mat.1).sum::<u64>()
            })
            .sum();
        if let Some(free) = available_host()
            && pinned.saturating_add(HOST_RESERVE) > free
        {
            return Err(GpuModelError::HostMemory {
                need: pinned + HOST_RESERVE,
                free,
            });
        }
        let bounce = (count > 0)
            .then(|| gpu.buffer(widest as usize))
            .transpose()?;
        let mut slots = Vec::with_capacity(found.len());
        for (m, tally, mats) in found {
            let n = m.experts as usize;
            let held = count.min(n);
            let mut cold = [(tally, 0); 3];
            let mut hot = [tally; 3];
            for (j, &(t, bytes)) in mats.iter().enumerate() {
                let host = gpu.host_buffer(((n - held) as u64 * bytes).max(4) as usize)?;
                if held > 0 {
                    hot[j] = gpu.buffer(held * bytes as usize)?;
                }
                fill(gpu, g, t, bytes, 0..held, hot[j])?;
                fill(gpu, g, t, bytes, held..n, host)?;
                cold[j] = (host, bytes);
            }
            [m.gate.buf, m.up.buf, m.down.buf] = cold.map(|c| c.0);
            let at: Vec<u32> = (0..n)
                .map(|e| match e < held {
                    true => e as u32,
                    false => HOST_BIT | (e - held) as u32,
                })
                .collect();
            m.hot = match held {
                0 => None,
                _ => {
                    let map = gpu.buffer(4 * n)?;
                    let bytes: Vec<u8> = at.iter().flat_map(|a| a.to_le_bytes()).collect();
                    gpu.device.write_buffer(map, 0, &bytes)?;
                    Some(Hot { map, mats: hot })
                }
            };
            slots.push(Slot {
                tally,
                cold,
                hot: m.hot,
                seen: vec![0; n],
                score: vec![0.0; n],
                at,
                held: (0..held).collect(),
            });
        }
        Ok(Some(Self { slots, bounce }))
    }

    /// Experts the device holds, and all experts.
    pub fn experts(&self) -> (usize, usize) {
        let all = self.slots.iter().map(|s| s.at.len()).sum();
        (self.slots.iter().map(|s| s.held.len()).sum(), all)
    }

    /// Reads the tallies and swaps the experts routed to most into the
    /// device slots of those routed to least. No submission may be pending.
    pub fn rebalance(&mut self, gpu: &Gpu, k: &Kernels) -> Result<(), GpuError> {
        let Some(bounce) = self.bounce else {
            return Ok(());
        };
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
            if moved.is_empty() {
                continue;
            }
            for &(slot, host) in &moved {
                for (&(cold, bytes), &dev) in s.cold.iter().zip(&hot.mats) {
                    p.copy_to(dev, slot * bytes, bounce, 0, bytes);
                    p.copy_to(cold, host * bytes, dev, slot * bytes, bytes);
                    p.copy_to(bounce, 0, cold, host * bytes, bytes);
                }
            }
            gpu.submit(&p.ops)?;
            p.ops.clear();
            let map: Vec<u8> = s.at.iter().flat_map(|a| a.to_le_bytes()).collect();
            maps.push((hot.map, map));
        }
        for (map, bytes) in maps {
            gpu.device.write_buffer(map, 0, &bytes)?;
        }
        Ok(())
    }
}

/// Copies experts `experts` of stacked tensor `t`, `bytes` each, from the
/// model file to the start of `dst`.
fn fill(
    gpu: &Gpu,
    g: &GgufFile,
    t: &TensorInfo,
    bytes: u64,
    experts: Range<usize>,
    dst: BufferHandle,
) -> Result<(), GpuModelError> {
    let step = (FILL_BYTES / bytes).max(1) as usize;
    let mut raw = Vec::new();
    for at in experts.clone().step_by(step) {
        let len = step.min(experts.end - at);
        raw.resize(len * bytes as usize, 0);
        g.read_tensor_at(t, at as u64 * bytes, &mut raw)?;
        let to = (at - experts.start) as u64 * bytes;
        gpu.device.write_buffer(dst, to, &raw)?;
    }
    Ok(())
}

/// Host memory the system can still give out, where it says.
fn available_host() -> Option<u64> {
    let info = fs::read_to_string("/proc/meminfo").ok()?;
    let line = info.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib << 10)
}

impl Slot {
    /// Swaps the experts with the best scores in host slots with the worst
    /// in device slots and returns each swapped device slot with its host
    /// slot.
    fn swap(&mut self) -> Vec<(u64, u64)> {
        let score = &self.score;
        let mut rise: Vec<usize> = (0..score.len())
            .filter(|&e| self.at[e] & HOST_BIT != 0)
            .collect();
        rise.sort_by(|&a, &b| score[b].total_cmp(&score[a]).then(a.cmp(&b)));
        let mut fall: Vec<usize> = (0..self.held.len()).collect();
        fall.sort_by(|&a, &b| {
            score[self.held[a]]
                .total_cmp(&score[self.held[b]])
                .then(a.cmp(&b))
        });
        let mut moved = Vec::new();
        for (e, slot) in rise.into_iter().zip(fall) {
            let old = self.held[slot];
            if score[e] <= KEEP * score[old] {
                break;
            }
            let host = self.at[e];
            self.at[e] = slot as u32;
            self.at[old] = host;
            self.held[slot] = e;
            moved.push((slot as u64, u64::from(host & !HOST_BIT)));
        }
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
            at: (0..experts)
                .map(|e| match e < slots {
                    true => e as u32,
                    false => HOST_BIT | (e - slots) as u32,
                })
                .collect(),
            held: (0..slots).collect(),
        }
    }

    #[test]
    fn slots_follow_the_scores() {
        const H: u32 = HOST_BIT;
        let mut s = slot(6, 3);
        assert!(s.swap().is_empty());
        // Expert 4 is far ahead of an idle one, expert 5 is not ahead of expert 1.
        s.score = vec![0.0, 4.0, 9.0, 0.0, 8.0, 4.5];
        assert_eq!(s.swap(), [(0, 1)]);
        assert_eq!(s.at, [H | 1, 1, 2, H, 0, H | 2]);
        assert_eq!(s.held, [4, 1, 2]);
        s.score[5] = 5.5;
        assert_eq!(s.swap(), [(1, 2)]);
        assert_eq!(s.at, [H | 1, H | 2, 2, H, 0, 1]);
        assert!(s.swap().is_empty());
    }
}
