//! Expert placement for a model that does not fit its devices. Each expert
//! of a layer sits either in a device slot or in a host slot the device
//! reads in place, only slower, and `rebalance` swaps the experts routed to
//! most into the device slots.

use std::array;
use std::fs;
use std::io;
use std::mem;
use std::ops::Range;
use std::slice;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, mpsc};
use std::thread;
use std::time::Instant;

use zengpu::hal::{BufferHandle, GpuError};

use super::GpuModelError;
use super::layers::{Hot, Moe};
use super::plan::{Cut, Gpu, Kernels, Plan};
use super::tally::Scores;
use super::workers::Workers;
use crate::arch::Act;
use crate::gguf::{GgufError, GgufFile};
use crate::model::ModelError;
use crate::quant::{Q8Row, QuantError, matmul};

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
/// Threads reading the model file at once while filling the slots.
const READERS: usize = 3;
/// Most rows of a pass whose host slot experts the host runs.
pub(super) const CPU_ROWS: usize = 16;
/// Bytes copied to time the link from host slots to the device.
const LINK_BYTES: u64 = 256 << 20;
/// Most threads running host slot experts.
const CPU_THREADS: usize = 64;
/// Host expert passes timed per worker count while tuning.
const TUNE_PASSES: usize = 40;

struct Slot {
    /// Block index of the layer in the model file.
    block: u32,
    tally: BufferHandle,
    /// Host slots of the gate, up and down matrices and the bytes of one expert in each.
    cold: [(BufferHandle, u64); 3],
    /// Where the host reads each of `cold` in place, and its length.
    host: Option<[(usize, usize); 3]>,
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
    bounce: BufferHandle,
    /// Reads from the model file that `fill` still has to run.
    pending: Vec<Job>,
    workers: Workers,
    scratch: Mutex<Scratch>,
    /// Experts per second the link moves from host slots to the device.
    link: f64,
    /// Routed pairs per second the host runs, as f64 bits; infinite until
    /// the first run.
    host_rate: AtomicU64,
}

/// Host buffers for the host slot experts of one pass, kept between passes.
#[derive(Default)]
struct Scratch {
    xq: Vec<Q8Row>,
    aq: Vec<Q8Row>,
    /// Routed pairs to host slots: host slot, row and weight, by slot.
    pairs: Vec<(usize, usize, f32)>,
    /// First pair and pair count of each host slot.
    groups: Vec<(usize, usize)>,
    /// Gate and up outputs, then down outputs, of each slot's pairs, each
    /// row's values next to each other, from `gu_at` and `dn_at`.
    gu: Vec<f32>,
    dn: Vec<f32>,
    gu_at: Vec<usize>,
    dn_at: Vec<usize>,
    act: Vec<f32>,
    tune: Tune,
}

/// Runs of each worker count tried on the first host expert passes, to keep
/// the one that runs the most routed pairs per second on this machine.
#[derive(Default)]
struct Tune {
    /// Worker count, routed pairs and seconds of each count tried so far.
    tried: Vec<(usize, f64, f64, usize)>,
    /// Passes handed out so far; the counts take turns so load that drifts
    /// meanwhile weighs on each alike.
    turn: usize,
    picked: Option<usize>,
}

enum Tuning {
    Trying,
    /// Tuning just ended with this many routed pairs per second.
    Picked(f64),
    Done,
}

impl Tune {
    /// The worker count for the next pass, of at most `max`.
    fn parts(&mut self, max: usize) -> usize {
        if let Some(p) = self.picked {
            return p;
        }
        if self.tried.is_empty() {
            let mut n = 1;
            while n < max {
                self.tried.push((n, 0.0, 0.0, 0));
                n = if n < 4 { n * 2 } else { n + n / 2 };
            }
            self.tried.push((max, 0.0, 0.0, 0));
        }
        self.turn += 1;
        self.tried[self.turn % self.tried.len()].0
    }

    fn record(&mut self, parts: usize, pairs: f64, secs: f64) -> Tuning {
        if self.picked.is_some() {
            return Tuning::Done;
        }
        let warm = self.turn > self.tried.len();
        if let Some(t) = self.tried.iter_mut().find(|t| t.0 == parts && warm) {
            (t.1, t.2, t.3) = (t.1 + pairs, t.2 + secs, t.3 + 1);
        }
        if self.tried.iter().any(|t| t.3 < TUNE_PASSES) {
            return Tuning::Trying;
        }
        let rate = |t: &(usize, f64, f64, usize)| t.1 / t.2;
        let best = self.tried.iter().map(rate).fold(0.0, f64::max);
        let pick = self.tried.iter().find(|t| rate(t) >= 0.95 * best);
        self.picked = pick.map(|t| t.0);
        Tuning::Picked(pick.map_or(best, rate))
    }
}

impl Tier {
    /// Device and host slots for the spilled layers of `moes`, which `fill`
    /// fills from `g`: the same device slot count in each layer, as many as
    /// `budget` bytes hold, and host slots for the rest. The device slots
    /// go to the experts `saved` scores highest. `None` when no layer spills.
    pub fn new<'a>(
        gpu: &mut Gpu,
        g: &GgufFile,
        moes: impl Iterator<Item = &'a mut Moe>,
        budget: u64,
        saved: &Scores,
    ) -> Result<Option<Self>, GpuModelError> {
        let mut found = Vec::new();
        for m in moes {
            let Some(tally) = m.tally else { continue };
            let n = u64::from(m.experts);
            let mut mats = Vec::with_capacity(3);
            for part in ["gate", "up", "down"] {
                let name = format!("blk.{}.ffn_{part}_exps.weight", m.block);
                let t = g
                    .tensors
                    .iter()
                    .position(|t| t.name == name && n > 0 && t.size % n == 0)
                    .ok_or(ModelError::Tensor {
                        name,
                        expected: vec![n],
                    })?;
                mats.push((t, g.tensors[t].size / n));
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
        let bounce = gpu.buffer(widest as usize)?;
        let mut slots = Vec::with_capacity(found.len());
        let mut jobs = Vec::new();
        for (m, tally, mats) in found {
            let n = m.experts as usize;
            let held = count.min(n);
            let score = saved
                .iter()
                .find(|(b, s)| *b == m.block && s.len() == n)
                .map_or_else(|| vec![0.0; n], |(_, s)| s.clone());
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| score[b].total_cmp(&score[a]).then(a.cmp(&b)));
            let (mut on, mut off) = (order[..held].to_vec(), order[held..].to_vec());
            on.sort_unstable();
            off.sort_unstable();
            let mut cold = [(tally, 0); 3];
            let mut hot = [tally; 3];
            for (j, &(t, bytes)) in mats.iter().enumerate() {
                let host = gpu.host_buffer(((n - held) as u64 * bytes).max(4) as usize)?;
                if held > 0 {
                    hot[j] = gpu.buffer(held * bytes as usize)?;
                }
                jobs.extend(chunks(t, bytes, &on, hot[j]));
                jobs.extend(chunks(t, bytes, &off, host));
                cold[j] = (host, bytes);
            }
            [m.gate.buf, m.up.buf, m.down.buf] = cold.map(|c| c.0);
            let mut at = vec![0u32; n];
            for (slot, &e) in on.iter().enumerate() {
                at[e] = slot as u32;
            }
            for (slot, &e) in off.iter().enumerate() {
                at[e] = HOST_BIT | slot as u32;
            }
            m.hot = match held {
                0 => None,
                _ => {
                    let map = gpu.buffer(4 * n)?;
                    let bytes: Vec<u8> = at.iter().flat_map(|a| a.to_le_bytes()).collect();
                    gpu.device.write_buffer(map, 0, &bytes)?;
                    Some(Hot { map, mats: hot })
                }
            };
            let host = cold.map(|(b, bytes)| {
                let (at, len) = gpu.device.host_address(b)?;
                let need = (n - held) * bytes as usize;
                (len >= need).then_some((at.as_ptr() as usize, need))
            });
            slots.push(Slot {
                block: m.block,
                tally,
                cold,
                host: host
                    .iter()
                    .all(Option::is_some)
                    .then(|| host.map(|h| h.unwrap_or_default())),
                hot: m.hot,
                seen: vec![0; n],
                score,
                at,
                held: on,
            });
        }
        let threads = thread::available_parallelism().map_or(1, |n| n.get());
        Ok(Some(Self {
            slots,
            bounce,
            pending: jobs,
            workers: Workers::new(threads.clamp(1, CPU_THREADS)),
            link: f64::INFINITY,
            host_rate: AtomicU64::new(f64::INFINITY.to_bits()),
            scratch: Mutex::new(Scratch::default()),
        }))
    }

    /// Copies every expert from `g` into its slot. Pinning host memory gets
    /// slow once reads fill the page cache, so every tier is made first.
    pub fn fill(&mut self, gpu: &Gpu, g: &GgufFile) -> Result<(), GpuModelError> {
        fill(gpu, g, &mem::take(&mut self.pending))
    }

    /// Whether the host can read every host slot in place, so `cold` runs.
    pub fn cpu_ready(&self) -> bool {
        self.slots.iter().all(|s| s.host.is_some())
    }

    /// Whether the host runs the routed host slot experts of `ids` sooner
    /// than the device reads them over the link: the host pays per routed
    /// pair, the link per expert.
    pub fn prefers_host(&self, cut: &Cut, ids: &[u32]) -> bool {
        let Some(slot) = self.slot(cut) else {
            return false;
        };
        let (mut pairs, mut unique) = (0f64, 0f64);
        for (i, &e) in ids.iter().enumerate() {
            let Some(&at) = slot.at.get(e as usize) else {
                continue;
            };
            if at & HOST_BIT == 0 {
                continue;
            }
            pairs += 1.0;
            if !ids[..i].contains(&e) {
                unique += 1.0;
            }
        }
        let rate = f64::from_bits(self.host_rate.load(Ordering::Relaxed));
        pairs / rate <= unique / self.link
    }

    fn slot(&self, cut: &Cut) -> Option<&Slot> {
        self.slots.iter().find(|s| s.tally == cut.tally)
    }

    /// The weighted sum, per row of `x`, of the routed experts of the layer
    /// `cut` names that sit in host slots, into `out`, from that layer's
    /// `ids` and `wts`. Rows routed to one expert share its weight reads. No
    /// submission that writes a host slot may be pending.
    pub fn cold(
        &self,
        cut: &Cut,
        ids: &[u32],
        wts: &[f32],
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), QuantError> {
        out.fill(0.0);
        let Some((slot, host)) = self.slot(cut).and_then(|s| Some((s, s.host?))) else {
            return Ok(());
        };
        let start = Instant::now();
        let (h, f, k) = (cut.hidden as usize, cut.ffn as usize, cut.top_k as usize);
        let mut guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let sc = &mut *guard;
        let parts = sc.tune.parts(self.workers.count());
        sc.pairs.clear();
        for (i, (&e, &w)) in ids.iter().zip(wts).enumerate() {
            if let Some(&at) = slot.at.get(e as usize)
                && at & HOST_BIT != 0
            {
                sc.pairs.push(((at & !HOST_BIT) as usize, i / k, w));
            }
        }
        if sc.pairs.is_empty() {
            return Ok(());
        }
        sc.pairs.sort_unstable_by_key(|p| p.0);
        sc.groups.clear();
        for (i, p) in sc.pairs.iter().enumerate() {
            match sc.groups.last_mut() {
                Some(g) if sc.pairs[g.0].0 == p.0 => g.1 += 1,
                _ => sc.groups.push((i, 1)),
            }
        }
        let rows = x.len() / h;
        sc.xq.resize_with(rows, Q8Row::default);
        for (q, xr) in sc.xq.iter_mut().zip(x.chunks_exact(h)) {
            q.set(xr);
        }
        // SAFETY: each host slot buffer stays alive with the device that owns
        // it, as long as this tier, and no pending submission writes it.
        let mats = host.map(|(at, len)| unsafe { slice::from_raw_parts(at as *const u8, len) });
        let bytes = slot.cold.map(|c| c.1 as usize);
        let expert = |j: usize, at: usize| &mats[j][at * bytes[j]..(at + 1) * bytes[j]];
        let p = sc.pairs.len();
        offsets(&mut sc.gu_at, &sc.groups, 2 * f);
        offsets(&mut sc.dn_at, &sc.groups, h);
        let (pairs, groups, xq) = (&sc.pairs, &sc.groups, &sc.xq);
        sc.gu.resize(p * 2 * f, 0.0);
        let gu_at = &sc.gu_at;
        spread(
            &self.workers,
            parts,
            &mut sc.gu,
            2 * f,
            gu_at,
            |g, units, y| {
                let (first, count) = groups[g];
                let inputs = refs(|i| &xq[pairs[first + i.min(count - 1)].1]);
                let mut u = units.start;
                let mut y = y;
                while u < units.end {
                    let (j, r) = (u / f, u % f);
                    let take = (f - r).min(units.end - u);
                    let (now, rest) = y.split_at_mut(take * count);
                    let w = expert(j, pairs[first].0);
                    matmul(cut.types[j], w, r..r + take, &inputs[..count], now)?;
                    (u, y) = (u + take, rest);
                }
                Ok(())
            },
        )?;
        sc.aq.resize_with(p, Q8Row::default);
        sc.act.resize(f, 0.0);
        for (g, &(first, count)) in groups.iter().enumerate() {
            let gu = &sc.gu[sc.gu_at[g]..sc.gu_at[g + 1]];
            for i in 0..count {
                for (r, a) in sc.act.iter_mut().enumerate() {
                    *a = act(cut.act, gu[r * count + i]) * gu[(f + r) * count + i];
                }
                sc.aq[first + i].set(&sc.act);
            }
        }
        let aq = &sc.aq;
        sc.dn.resize(p * h, 0.0);
        let dn_at = &sc.dn_at;
        spread(&self.workers, parts, &mut sc.dn, h, dn_at, |g, units, y| {
            let (first, count) = groups[g];
            let inputs = refs(|i| &aq[first + i.min(count - 1)]);
            let w = expert(2, pairs[first].0);
            matmul(cut.types[2], w, units, &inputs[..count], y)
        })?;
        for (g, &(first, count)) in groups.iter().enumerate() {
            let dn = &sc.dn[sc.dn_at[g]..sc.dn_at[g + 1]];
            for i in 0..count {
                let (_, row, w) = pairs[first + i];
                for (r, o) in out[row * h..(row + 1) * h].iter_mut().enumerate() {
                    *o += w * dn[r * count + i];
                }
            }
        }
        let secs = start.elapsed().as_secs_f64();
        let rate = match sc.tune.record(parts, p as f64, secs) {
            Tuning::Trying => f64::INFINITY,
            Tuning::Picked(best) => {
                eprintln!(
                    "zetna: host experts run on {} threads, {best:.0} routed experts/s",
                    sc.tune.picked.unwrap_or(parts)
                );
                best
            }
            Tuning::Done => {
                let old = f64::from_bits(self.host_rate.load(Ordering::Relaxed));
                0.75 * old + 0.25 * p as f64 / secs
            }
        };
        self.host_rate.store(rate.to_bits(), Ordering::Relaxed);
        Ok(())
    }

    /// Times copies from host slots into device memory, for `prefers_host`.
    pub fn measure_link(&mut self, gpu: &Gpu, k: &Kernels) -> Result<(), GpuError> {
        let Some(s) = self.slots.iter().find(|s| s.at.len() > s.held.len()) else {
            return Ok(());
        };
        let (host, bytes) = s.cold[0];
        let count = ((LINK_BYTES / bytes) as usize).clamp(1, s.at.len() - s.held.len());
        let mut p = Plan::new(k, 1);
        p.copy_to(host, 0, self.bounce, 0, bytes);
        gpu.submit(&p.ops)?;
        p.ops.clear();
        for i in 0..count as u64 {
            p.copy_to(host, i * bytes, self.bounce, 0, bytes);
        }
        let start = Instant::now();
        gpu.submit(&p.ops)?;
        let per = start.elapsed().as_secs_f64() / count as f64;
        let all = self
            .slots
            .iter()
            .map(|s| s.cold.map(|c| c.1 as usize))
            .next();
        let share = all.map_or(1.0, |b| expert_bytes(&b) / bytes as f64);
        self.link = 1.0 / (per * share);
        Ok(())
    }

    /// GB/s the link moves host slot experts at, and the most host threads
    /// that run them instead, when the host can.
    pub fn host_path(&self) -> Option<(f64, usize)> {
        let bytes = self.slots.first()?.cold.map(|c| c.1 as usize);
        let gbs = self.link * expert_bytes(&bytes) / 1e9;
        (self.cpu_ready() && gbs.is_finite()).then_some((gbs, self.workers.count()))
    }

    /// Score of each expert of each layer, for the next load.
    pub fn scores(&self) -> Scores {
        self.slots
            .iter()
            .map(|s| (s.block, s.score.clone()))
            .collect()
    }

    /// Experts the device holds, and all experts.
    pub fn experts(&self) -> (usize, usize) {
        let all = self.slots.iter().map(|s| s.at.len()).sum();
        (self.slots.iter().map(|s| s.held.len()).sum(), all)
    }

    /// Reads the tallies and swaps the experts routed to most into the
    /// device slots of those routed to least. No submission may be pending.
    pub fn rebalance(&mut self, gpu: &Gpu, k: &Kernels) -> Result<(), GpuError> {
        let bounce = self.bounce;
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

/// Runs `f` over `per` units of each group whose values start at `at[g]`
/// of `out`, split into one contiguous range of units for each of `parts`
/// workers, with the group, its units and their values.
fn spread(
    workers: &Workers,
    parts: usize,
    out: &mut [f32],
    per: usize,
    at: &[usize],
    f: impl Fn(usize, Range<usize>, &mut [f32]) -> Result<(), QuantError> + Sync,
) -> Result<(), QuantError> {
    let units = per * (at.len() - 1);
    let value = |u: usize| match at.get(u / per) {
        Some(&a) => a + (u % per) * (at[u / per + 1] - a) / per,
        None => at[at.len() - 1],
    };
    let parts = parts.clamp(1, workers.count());
    let share = units.div_ceil(parts).max(1);
    let base = Parts(out.as_mut_ptr());
    let done = Mutex::new(Ok(()));
    workers.run(parts, &|i| {
        let (first, end) = ((i * share).min(units), ((i + 1) * share).min(units));
        let mut u = first;
        while u < end {
            let g = u / per;
            let stop = end.min((g + 1) * per);
            let (from, to) = (
                value(u),
                if stop == (g + 1) * per {
                    at[g + 1]
                } else {
                    value(stop)
                },
            );
            // SAFETY: each unit range maps to its own values of `out`, which outlives `run`.
            let part = unsafe { slice::from_raw_parts_mut(base.at(from), to - from) };
            if let Err(e) = f(g, u % per..u % per + (stop - u), part) {
                *done.lock().unwrap_or_else(|p| p.into_inner()) = Err(e);
            }
            u = stop;
        }
    });
    done.into_inner().unwrap_or_else(|p| p.into_inner())
}

/// `out` of `spread`, shared so each part index writes its own range.
struct Parts(*mut f32);

// SAFETY: parts write disjoint ranges.
unsafe impl Sync for Parts {}

impl Parts {
    fn at(&self, i: usize) -> *mut f32 {
        // SAFETY: `i` is at most the length of the slice this points into.
        unsafe { self.0.add(i) }
    }
}

/// Where each group's values start, `per` per member, and their end.
fn offsets(at: &mut Vec<usize>, groups: &[(usize, usize)], per: usize) {
    at.clear();
    at.push(0);
    for &(_, count) in groups {
        at.push(at[at.len() - 1] + count * per);
    }
}

/// Inputs of one expert's members, at most `CPU_ROWS`.
fn refs<'a>(get: impl Fn(usize) -> &'a Q8Row) -> [&'a Q8Row; CPU_ROWS] {
    array::from_fn(get)
}

/// Bytes of one expert's gate, up and down matrices.
fn expert_bytes(bytes: &[usize; 3]) -> f64 {
    bytes.iter().sum::<usize>() as f64
}

fn act(a: Act, g: f32) -> f32 {
    match a {
        Act::Silu => g / (1.0 + (-g).exp()),
        Act::GeluTanh => {
            let t = (0.797_884_6 * (g + 0.044_715 * g * g * g)).tanh();
            0.5 * g * (1.0 + t)
        }
    }
}

/// One read from the model file into device memory: `len` bytes `from`
/// into tensor `t` of the file, to `to` in `dst`.
struct Job {
    t: usize,
    from: u64,
    len: usize,
    dst: BufferHandle,
    to: u64,
}

/// Jobs that copy `experts`, ascending, of stacked tensor `t`, `bytes`
/// each, to consecutive slots from the start of `dst`, one job per run of
/// neighbouring experts of at most `FILL_BYTES`.
fn chunks(t: usize, bytes: u64, experts: &[usize], dst: BufferHandle) -> Vec<Job> {
    let most = (FILL_BYTES / bytes).max(1) as usize;
    let mut jobs = Vec::new();
    let mut slot = 0;
    while slot < experts.len() {
        let first = experts[slot];
        let mut len = 1;
        while len < most && experts.get(slot + len) == Some(&(first + len)) {
            len += 1;
        }
        jobs.push(Job {
            t,
            from: first as u64 * bytes,
            len: len * bytes as usize,
            dst,
            to: slot as u64 * bytes,
        });
        slot += len;
    }
    jobs
}

/// Runs `jobs`, reading ahead from the model file on `READERS` threads
/// while the last read goes to the device.
fn fill(gpu: &Gpu, g: &GgufFile, jobs: &[Job]) -> Result<(), GpuModelError> {
    let (full, filled) = mpsc::sync_channel::<Result<(usize, Vec<u8>), GgufError>>(READERS);
    let (empty, spare) = mpsc::channel::<Vec<u8>>();
    for _ in 0..=READERS {
        let _ = empty.send(Vec::new());
    }
    let spare = Mutex::new(spare);
    let next = AtomicUsize::new(0);
    thread::scope(|scope| {
        for _ in 0..READERS {
            let full = full.clone();
            let (spare, next) = (&spare, &next);
            scope.spawn(move || {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(job) = jobs.get(i) else { return };
                    let raw = spare.lock().ok().and_then(|r| r.recv().ok());
                    let Some(mut raw) = raw else { return };
                    raw.resize(job.len, 0);
                    let read = g
                        .read_tensor_at(&g.tensors[job.t], job.from, &mut raw)
                        .map(|()| (i, raw));
                    let failed = read.is_err();
                    if full.send(read).is_err() || failed {
                        return;
                    }
                }
            });
        }
        drop(full);
        for _ in jobs {
            let read = filled
                .recv()
                .unwrap_or_else(|_| Err(io::Error::from(io::ErrorKind::UnexpectedEof).into()));
            let (i, raw) = read?;
            gpu.device.write_buffer(jobs[i].dst, jobs[i].to, &raw)?;
            let _ = empty.send(raw);
        }
        Ok(())
    })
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
    use crate::gguf::GgmlType;
    use crate::quant::dequantize;

    fn blocks(ty: GgmlType, count: usize, seed: u32) -> Vec<u8> {
        let mut s = seed.wrapping_mul(2_654_435_761) | 1;
        let size = ty.block_bytes() as usize;
        let mut out: Vec<u8> = (0..count * size)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                s as u8
            })
            .collect();
        let scales: &[usize] = if ty == GgmlType::Q4K { &[0, 2] } else { &[0] };
        for b in out.chunks_mut(size) {
            for &at in scales {
                b[at..at + 2].copy_from_slice(&0x2400u16.to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn host_experts_match_dequantized_reference() {
        let (h, f, n, k, rows) = (256usize, 64usize, 6usize, 4usize, 3usize);
        let types = [GgmlType::Q4K, GgmlType::Q4K, GgmlType::Q8_0];
        let shape = [(f, h), (f, h), (h, f)];
        let bytes: Vec<usize> = (0..3)
            .map(|j| {
                let ty = types[j];
                shape[j].0 * shape[j].1 / ty.block_elems() as usize * ty.block_bytes() as usize
            })
            .collect();
        let data: Vec<Vec<u8>> = (0..3)
            .map(|j| {
                blocks(
                    types[j],
                    n * bytes[j] / types[j].block_bytes() as usize,
                    j as u32 + 1,
                )
            })
            .collect();
        let none = BufferHandle::from_parts(0, 0);
        let mut s = slot(n, 0);
        s.at = vec![HOST_BIT | 3, 0, HOST_BIT | 1, HOST_BIT, 1, HOST_BIT | 2];
        s.cold = [0, 1, 2].map(|j| (none, bytes[j] as u64));
        s.host = Some([0, 1, 2].map(|j| (data[j].as_ptr() as usize, data[j].len())));
        let tier = Tier {
            slots: vec![s],
            bounce: none,
            pending: Vec::new(),
            workers: Workers::new(3),
            scratch: Mutex::new(Scratch::default()),
            link: f64::INFINITY,
            host_rate: AtomicU64::new(f64::INFINITY.to_bits()),
        };
        let cut = Cut {
            at: 0,
            mid: 0,
            join: 0,
            tally: none,
            pack: none,
            cpu: none,
            top_k: k as u32,
            hidden: h as u32,
            ffn: f as u32,
            act: Act::Silu,
            types,
        };
        let ids: Vec<u32> = vec![0, 2, 3, 1, 2, 5, 0, 4, 3, 2, 0, 5];
        let wts: Vec<f32> = (0..ids.len()).map(|i| 0.1 + 0.05 * i as f32).collect();
        let x: Vec<f32> = (0..rows * h)
            .map(|i| ((i * 37) % 101) as f32 / 50.0 - 1.0)
            .collect();
        let mut got = vec![0f32; rows * h];
        tier.cold(&cut, &ids, &wts, &x, &mut got).unwrap();
        let deq = |j: usize, slot: usize| {
            let mut v = vec![0f32; shape[j].0 * shape[j].1];
            dequantize(
                types[j],
                &data[j][slot * bytes[j]..(slot + 1) * bytes[j]],
                &mut v,
            )
            .unwrap();
            v
        };
        let mut want = vec![0f32; rows * h];
        let mut mag = vec![0f32; rows * h];
        for (i, (&e, &w)) in ids.iter().zip(&wts).enumerate() {
            let at = tier.slots[0].at[e as usize];
            if at & HOST_BIT == 0 {
                continue;
            }
            let slot = (at & !HOST_BIT) as usize;
            let (g, u, d) = (deq(0, slot), deq(1, slot), deq(2, slot));
            let xr = &x[(i / k) * h..(i / k + 1) * h];
            let dot = |m: &[f32], r: usize, v: &[f32]| -> f32 {
                m[r * v.len()..(r + 1) * v.len()]
                    .iter()
                    .zip(v)
                    .map(|(a, b)| a * b)
                    .sum()
            };
            let a: Vec<f32> = (0..f)
                .map(|r| act(Act::Silu, dot(&g, r, xr)) * dot(&u, r, xr))
                .collect();
            for r in 0..h {
                let v = w * dot(&d, r, &a);
                let size: f32 = d[r * f..(r + 1) * f]
                    .iter()
                    .zip(&a)
                    .map(|(p, q)| (p * q).abs())
                    .sum();
                want[(i / k) * h + r] += v;
                mag[(i / k) * h + r] += w * size;
            }
        }
        for (i, ((g, w), m)) in got.iter().zip(&want).zip(&mag).enumerate() {
            assert!(
                (g - w).abs() <= 1e-2 * m + 1e-4,
                "value {i}: {g} vs {w} of {m}"
            );
        }
        assert!(want.iter().any(|v| v.abs() > 1e-3));
    }

    fn slot(experts: usize, slots: usize) -> Slot {
        let none = BufferHandle::from_parts(0, 0);
        Slot {
            block: 0,
            tally: none,
            cold: [(none, 0); 3],
            host: None,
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
