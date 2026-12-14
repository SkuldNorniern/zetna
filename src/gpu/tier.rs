//! Expert placement for a model that does not fit its devices. Each expert
//! of a layer sits either in a device slot or in a host slot the device
//! reads in place, only slower, and `rebalance` swaps the experts routed to
//! most into the device slots.

use std::fs;
use std::io;
use std::mem;
use std::ops::Range;
use std::slice;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, mpsc};
use std::thread;

use zengpu::hal::{BufferHandle, GpuError};

use super::GpuModelError;
use super::layers::{Hot, Moe};
use super::plan::{Cut, Gpu, Kernels, Plan};
use super::workers::Workers;
use crate::arch::Act;
use crate::gguf::{GgufError, GgufFile};
use crate::model::ModelError;
use crate::quant::{Q8Row, QuantError, matvec};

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
pub(super) const CPU_ROWS: usize = 4;
/// Most threads running host slot experts.
const CPU_THREADS: usize = 8;

struct Slot {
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
    bounce: Option<BufferHandle>,
    /// Reads from the model file that `fill` still has to run.
    pending: Vec<Job>,
    workers: Workers,
    scratch: Mutex<Scratch>,
}

/// Host buffers for the host slot experts of one pass, kept between passes.
#[derive(Default)]
struct Scratch {
    xq: Vec<Q8Row>,
    aq: Vec<Q8Row>,
    /// Routed pairs to host slots: row, host slot and weight.
    pairs: Vec<(usize, usize, f32)>,
    gu: Vec<f32>,
    dn: Vec<f32>,
    act: Vec<f32>,
}

impl Tier {
    /// Device and host slots for the spilled layers of `moes`, which `fill`
    /// fills from `g`: the same device slot count in each layer, as many as
    /// `budget` bytes hold, and host slots for the rest. `None` when no layer
    /// spills.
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
        let bounce = (count > 0)
            .then(|| gpu.buffer(widest as usize))
            .transpose()?;
        let mut slots = Vec::with_capacity(found.len());
        let mut jobs = Vec::new();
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
                jobs.extend(chunks(t, bytes, 0..held, hot[j]));
                jobs.extend(chunks(t, bytes, held..n, host));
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
            let host = cold.map(|(b, bytes)| {
                let (at, len) = gpu.device.host_address(b)?;
                let need = (n - held) * bytes as usize;
                (len >= need).then_some((at.as_ptr() as usize, need))
            });
            slots.push(Slot {
                tally,
                cold,
                host: host
                    .iter()
                    .all(Option::is_some)
                    .then(|| host.map(|h| h.unwrap_or_default())),
                hot: m.hot,
                seen: vec![0; n],
                score: vec![0.0; n],
                at,
                held: (0..held).collect(),
            });
        }
        let threads = thread::available_parallelism().map_or(1, |n| n.get() / 2);
        Ok(Some(Self {
            slots,
            bounce,
            pending: jobs,
            workers: Workers::new(threads.clamp(1, CPU_THREADS)),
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

    /// The weighted sum, per row of `x`, of the routed experts of the layer
    /// `cut` names that sit in host slots, into `out`, from that layer's
    /// `ids` and `wts`. No submission that writes a host slot may be pending.
    pub fn cold(
        &self,
        cut: &Cut,
        ids: &[u32],
        wts: &[f32],
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), QuantError> {
        out.fill(0.0);
        let Some((slot, host)) = self
            .slots
            .iter()
            .find(|s| s.tally == cut.tally)
            .and_then(|s| Some((s, s.host?)))
        else {
            return Ok(());
        };
        let (h, f, k) = (cut.hidden as usize, cut.ffn as usize, cut.top_k as usize);
        let mut guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let sc = &mut *guard;
        sc.pairs.clear();
        for (i, (&e, &w)) in ids.iter().zip(wts).enumerate() {
            if let Some(&at) = slot.at.get(e as usize)
                && at & HOST_BIT != 0
            {
                sc.pairs.push((i / k, (at & !HOST_BIT) as usize, w));
            }
        }
        let p = sc.pairs.len();
        if p == 0 {
            return Ok(());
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
        let (pairs, xq) = (&sc.pairs, &sc.xq);
        sc.gu.resize(p * 2 * f, 0.0);
        spread(&self.workers, &mut sc.gu, |start, part| {
            each_run(start, part, f, |run, rows, y| {
                let (row, at, _) = pairs[run / 2];
                let j = run % 2;
                let w = &mats[j][at * bytes[j]..(at + 1) * bytes[j]];
                matvec(cut.types[j], w, rows, &xq[row], y)
            })
        })?;
        sc.aq.resize_with(p, Q8Row::default);
        sc.act.resize(f, 0.0);
        for (q, gu) in sc.aq.iter_mut().zip(sc.gu.chunks_exact(2 * f)) {
            let (g, u) = gu.split_at(f);
            for ((a, &g), &u) in sc.act.iter_mut().zip(g).zip(u) {
                *a = act(cut.act, g) * u;
            }
            q.set(&sc.act);
        }
        let aq = &sc.aq;
        sc.dn.resize(p * h, 0.0);
        spread(&self.workers, &mut sc.dn, |start, part| {
            each_run(start, part, h, |run, rows, y| {
                let at = pairs[run].1;
                let w = &mats[2][at * bytes[2]..(at + 1) * bytes[2]];
                matvec(cut.types[2], w, rows, &aq[run], y)
            })
        })?;
        for (&(row, _, w), dn) in sc.pairs.iter().zip(sc.dn.chunks_exact(h)) {
            for (o, &d) in out[row * h..(row + 1) * h].iter_mut().zip(dn) {
                *o += w * d;
            }
        }
        Ok(())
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

/// Runs `f` on one contiguous part of `out` per worker, each with the index
/// in `out` it starts at.
fn spread(
    workers: &Workers,
    out: &mut [f32],
    f: impl Fn(usize, &mut [f32]) -> Result<(), QuantError> + Sync,
) -> Result<(), QuantError> {
    let len = out.len();
    let per = len.div_ceil(workers.count()).max(1);
    let base = Parts(out.as_mut_ptr());
    let done = Mutex::new(Ok(()));
    workers.run(&|i| {
        let start = (i * per).min(len);
        let end = (start + per).min(len);
        // SAFETY: each part index gets its own range of `out`, which outlives `run`.
        let part = unsafe { slice::from_raw_parts_mut(base.at(start), end - start) };
        if let Err(e) = f(start, part) {
            *done.lock().unwrap_or_else(|p| p.into_inner()) = Err(e);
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

/// Splits `part`, which starts at index `start` of runs of `len` values
/// each, at run ends, and calls `f` with the run, its rows and their values.
fn each_run(
    start: usize,
    part: &mut [f32],
    len: usize,
    mut f: impl FnMut(usize, Range<usize>, &mut [f32]) -> Result<(), QuantError>,
) -> Result<(), QuantError> {
    let mut at = start;
    let mut rest = part;
    while !rest.is_empty() {
        let (run, row) = (at / len, at % len);
        let take = (len - row).min(rest.len());
        let (now, next) = rest.split_at_mut(take);
        f(run, row..row + take, now)?;
        (at, rest) = (at + take, next);
    }
    Ok(())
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

/// Jobs that copy experts `experts` of stacked tensor `t`, `bytes` each, to
/// the start of `dst`.
fn chunks(
    t: usize,
    bytes: u64,
    experts: Range<usize>,
    dst: BufferHandle,
) -> impl Iterator<Item = Job> {
    let step = (FILL_BYTES / bytes).max(1) as usize;
    experts.clone().step_by(step).map(move |at| Job {
        t,
        from: at as u64 * bytes,
        len: step.min(experts.end - at) * bytes as usize,
        dst,
        to: (at - experts.start) as u64 * bytes,
    })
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

    fn slot(experts: usize, slots: usize) -> Slot {
        let none = BufferHandle::from_parts(0, 0);
        Slot {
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
