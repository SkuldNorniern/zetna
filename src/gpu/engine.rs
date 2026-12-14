use std::cmp::Reverse;
use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;
use std::{mem, ptr};

use zengpu::hal::{GpuDevice, GpuError, MemoryBudget, ReadSubmission, Submission};

use super::GpuModelError;
use super::layers::Layer;
use super::layers::attention::QSA_DIM;
use super::lookup::{self, remember};
use super::ngram::HostNgram;
use super::plan::{MAX_BATCH, MAX_ROWS, Plan};
use super::stage::{Loc, Shape, Stage, ring_tokens};
use super::tally;
use super::tier::{CPU_ROWS, Tier};
use crate::arch::ArchSpec;
use crate::gguf::{GgmlType, GgufFile};
use crate::quant::dequantize;

/// Where the output head sits when the layers span several devices; the
/// layer split balances the bytes each device streams per decode pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HeadGpu {
    /// `Last`, which decodes fastest across two devices.
    #[default]
    Auto,
    /// Whole head on the first device.
    First,
    /// Whole head on the last device, with the MTP block.
    Last,
    /// Vocabulary rows split between the first and last device, so the
    /// layers split evenly and both halves of the head run at once.
    Split,
}

impl HeadGpu {
    pub fn as_str(self) -> &'static str {
        match self {
            HeadGpu::Auto => "auto",
            HeadGpu::First => "0",
            HeadGpu::Last => "1",
            HeadGpu::Split => "split",
        }
    }
}

pub const CHUNK: usize = 512;
/// Tokens per KV cache page.
pub const PAGE: usize = 64;

/// Element format of the full-attention KV cache: f16, or int8 keys and
/// int8 or int4 values, with one f16 scale per 32. Quantized keys are first
/// rotated by a 32-point Hadamard transform, int4 values too.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvFormat {
    F16,
    Q8,
    /// int8 keys, int4 values.
    K8V4,
}

impl KvFormat {
    pub const ALL: [KvFormat; 3] = [KvFormat::F16, KvFormat::Q8, KvFormat::K8V4];

    /// Bits per cached key and per cached value, scales not counted.
    pub fn bits(self) -> (usize, usize) {
        match self {
            KvFormat::F16 => (16, 16),
            KvFormat::Q8 => (8, 8),
            KvFormat::K8V4 => (8, 4),
        }
    }

    /// Bytes of one cached row of `width` keys and of `width` values.
    pub fn row_bytes(self, width: usize) -> (usize, usize) {
        let row = |bits: usize| match bits {
            16 => width * 2,
            _ => width * bits / 8 + 2 * (width / 32),
        };
        let (k, v) = self.bits();
        (row(k), row(v))
    }

    /// Kernel name infix of the attention and store kernels.
    pub(super) fn tag(self) -> &'static str {
        match self {
            KvFormat::F16 => "",
            KvFormat::Q8 => "8",
            KvFormat::K8V4 => "84",
        }
    }
}

impl fmt::Display for KvFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            KvFormat::F16 => "f16",
            KvFormat::Q8 => "k8v8",
            KvFormat::K8V4 => "k8v4",
        })
    }
}

impl FromStr for KvFormat {
    type Err = String;

    /// Parses `f16`, `k8v8` or `k8v4`; `k16v16` is `f16`.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "f16" | "k16v16" => Ok(KvFormat::F16),
            "k8v8" => Ok(KvFormat::Q8),
            "k8v4" => Ok(KvFormat::K8V4),
            _ => Err(s.to_string()),
        }
    }
}

/// Sequences of one model sharing a paged KV pool, run over its layers
/// split across devices.
pub struct Engine {
    /// Where the expert scores of a spilled model are kept between runs.
    tally: Option<PathBuf>,
    pub spec: ArchSpec,
    stages: Vec<Stage>,
    ctx: usize,
    seqs: Vec<Seq>,
    /// Free KV pages shared by every sequence.
    pool: Vec<u32>,
    /// Sequences holding each page; shared prefix pages hold several.
    refs: Vec<u16>,
    /// Page copies a writer needs before touching a shared page.
    cow: Vec<(u32, u32)>,
    pages: usize,
    maxp: usize,
    table_dirty: bool,
    table: Vec<u8>,
    table_version: u64,
    /// Some layer carries recurrent state, so rewinds land on snapshots.
    recurrent: bool,
    /// Furthest back a rewind can go while windowed layers' rings still
    /// hold the keys it needs.
    reach: Option<usize>,
    /// Host copy of the token embeddings, for MTP rows on the last device.
    embed: Option<HostEmbed>,
    /// `(seq, step, lane)` states to restore before the next pass.
    restore: Vec<(usize, usize, usize)>,
    /// Sequence holding each deep-draft lane.
    lanes: [Option<usize>; DEEP_LANES],
    ngram: Option<HostNgram>,
}

/// Draft rows per sequence and pass the recurrent state can roll back.
pub(super) const MAX_DRAFT: usize = 3;
/// Sequences that can draft more than one row per pass at once; the
/// recurrent state after their later draft rows sits in one lane each.
pub(super) const DEEP_LANES: usize = 2;

struct HostEmbed {
    raw: Vec<u8>,
    ty: GgmlType,
    row: usize,
    hidden: usize,
}

impl HostEmbed {
    fn rows(&self, tokens: &[u32]) -> Result<Vec<u8>, GpuModelError> {
        let mut out = vec![0f32; tokens.len() * self.hidden];
        for (t, dst) in tokens.iter().zip(out.chunks_exact_mut(self.hidden)) {
            let at = *t as usize * self.row;
            let Some(src) = self.raw.get(at..at + self.row) else {
                return Err(GpuModelError::Tensor {
                    name: "token_embd.weight".into(),
                    ty: self.ty,
                });
            };
            dequantize(self.ty, src, dst).map_err(|_| GpuModelError::Tensor {
                name: "token_embd.weight".into(),
                ty: self.ty,
            })?;
        }
        Ok(out.iter().flat_map(|v| v.to_le_bytes()).collect())
    }
}

/// Main-pass rows of a sequence's last decode, for its MTP rows.
#[derive(Clone)]
struct Last {
    pos: usize,
    row: usize,
    tokens: Vec<u32>,
}

/// VRAM a device keeps free after the KV pool is sized: at least
/// `MIN_HEADROOM`, and a share of what it holds on larger devices.
const MIN_HEADROOM: u64 = 512 << 20;
const HEADROOM_SHARE: u64 = 32;

fn headroom(b: &MemoryBudget) -> u64 {
    MIN_HEADROOM.max(b.budget.max(b.device_local) / HEADROOM_SHARE)
}

/// Bytes a device can give to weights and cache.
fn room(d: &Arc<dyn GpuDevice>) -> u64 {
    d.memory_budget()
        .map_or(0, |b| b.headroom().saturating_sub(headroom(&b)))
}

/// Cache bytes one token takes across the paged attention layers.
fn kv_token_bytes(c: &ArchSpec, format: KvFormat) -> u64 {
    c.attention()
        .filter(|a| a.window.is_none())
        .map(|a| {
            let (k, v) = format.row_bytes(a.kv_heads * a.head_dim);
            (k + v + a.indexer.as_ref().map_or(0, |_| QSA_DIM * 2)) as u64
        })
        .sum()
}

/// The fewest devices, roomiest first and kept in their given order, that
/// hold `need` bytes with a tenth to spare; all of them when none do.
fn pick_devices(devices: &[Arc<dyn GpuDevice>], need: u64) -> Vec<(Arc<dyn GpuDevice>, u64)> {
    let rooms: Vec<u64> = devices.iter().map(room).collect();
    let mut order: Vec<usize> = (0..devices.len()).collect();
    order.sort_by_key(|&i| Reverse(rooms[i]));
    let want = need.saturating_add(need / 10);
    let mut have = 0;
    let mut take = order.len();
    for (n, &i) in order.iter().enumerate() {
        have += rooms[i];
        if have >= want {
            take = n + 1;
            break;
        }
    }
    let mut chosen: Vec<usize> = order[..take].to_vec();
    chosen.sort_unstable();
    chosen
        .into_iter()
        .map(|i| (devices[i].clone(), rooms[i].max(1)))
        .collect()
}

struct Seq {
    pos: usize,
    pages: Vec<u32>,
    /// Position each recurrent-state snapshot slot holds.
    snaps: [Option<usize>; SNAPSHOTS],
    marks: Vec<usize>,
    /// Next position whose MTP row has not run.
    mtp_next: usize,
    last: Option<Last>,
    /// Tokens fed so far, for the n-gram embeddings.
    tokens: Vec<u32>,
}

/// Next token of every decoded row, and their logits when asked for.
pub struct Decoded {
    pub next: Vec<u32>,
    pub logits: Option<Vec<f32>>,
}

pub(super) const SNAPSHOTS: usize = 4;
const SNAP_EVERY: usize = 2048;

#[derive(Clone)]
struct Chunk {
    ids: Vec<u32>,
    meta: Vec<u32>,
    groups: Vec<u32>,
    embeds: Option<Vec<u8>>,
    /// Gathered n-gram embedding rows.
    ple: Option<Vec<u8>>,
    shape: Shape,
    snap: Option<(usize, usize)>,
    /// Rollbacks of this chunk's sequences to apply first.
    restore: Vec<(usize, usize, usize)>,
    /// Shared pages to copy before this chunk writes them.
    copies: Vec<(u32, u32)>,
}

/// Where an MTP row's hidden input comes from: its sequence's saved state,
/// a row of the last decode pass, or a row of the previous MTP pass.
#[derive(Clone, Copy)]
enum Src {
    Saved,
    Main,
    Draft,
}

/// A prepared decode pass.
struct Step {
    chunk: Chunk,
    runs: Vec<(usize, usize, usize)>,
    rows: Vec<(usize, u32)>,
    /// Fill tokens the pass feeds after its decode rows.
    took: usize,
}

/// What a pipelined sequence does after a pass: how many of the tokens it
/// fed to keep, and its next token, `None` to stop.
#[derive(Clone, Copy)]
pub struct Pick {
    pub seq: usize,
    pub kept: usize,
    pub next: Option<u32>,
}

/// Prompt tokens of a sequence still prefilling, fed after a pass's
/// decode rows to fill it up to `budget` rows.
#[derive(Clone, Copy)]
pub struct Fill<'a> {
    pub seq: usize,
    pub tokens: &'a [u32],
    pub budget: usize,
}

/// Bytes of the tensors whose names start with `prefix`.
fn tensor_bytes(g: &GgufFile, prefix: &str) -> u64 {
    tensor_bytes_of(g, prefix, "")
}

/// Bytes of the tensors named `prefix...` that also hold `part`.
fn tensor_bytes_of(g: &GgufFile, prefix: &str, part: &str) -> u64 {
    g.tensors
        .iter()
        .filter(|t| t.name.starts_with(prefix) && t.name.contains(part))
        .map(|t| t.size)
        .sum()
}

/// First block of each stage, splitting block bytes plus each stage's
/// `extra` bytes evenly. A stage always keeps at least one block, even when
/// its extra bytes exceed its share.
fn split_points(bytes: &[u64], extra: &[u64], weights: &[u64]) -> Vec<usize> {
    let stages = extra.len();
    let total = u128::from(bytes.iter().sum::<u64>() + extra.iter().sum::<u64>());
    let all = u128::from(weights.iter().sum::<u64>().max(1));
    let share = |s: usize| total * u128::from(weights[..s].iter().sum::<u64>()) / all;
    let mut starts = vec![0];
    let mut acc = extra[0];
    for (i, b) in bytes.iter().enumerate() {
        let last = starts[starts.len() - 1];
        if starts.len() < stages && i > last && u128::from(acc) >= share(starts.len()) {
            starts.push(i);
            acc += extra[starts.len() - 1];
        }
        acc += b;
    }
    starts
}

/// Head rows on the last stage so that both ends stream the same bytes per
/// decode pass, given their other loads; a multiple of 64.
fn head_cut(first: u64, last: u64, head: u64, vocab: usize) -> usize {
    let row = (head / vocab.max(1) as u64).max(1);
    let even = (first + head).saturating_sub(last) / (2 * row);
    (even as usize / 64 * 64).min(vocab)
}

/// Bytes each stage streams per pass, with `tail` bytes on the last one.
fn stage_loads(bytes: &[u64], starts: &[usize], tail: u64) -> Vec<u64> {
    (0..starts.len())
        .map(|s| {
            let to = starts.get(s + 1).copied().unwrap_or(bytes.len());
            let own: u64 = bytes[starts[s]..to].iter().sum();
            own + if s + 1 == starts.len() { tail } else { 0 }
        })
        .collect()
}

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

impl Engine {
    /// `seqs` independent sequences of up to `ctx` tokens each, sharing a
    /// pool of `kv` cache tokens, or all VRAM left after the weights.
    pub fn load(
        devices: &[Arc<dyn GpuDevice>],
        g: &GgufFile,
        ctx: usize,
        seqs: usize,
        kv: Option<usize>,
        place: HeadGpu,
    ) -> Result<Self, GpuModelError> {
        Self::load_format(devices, g, ctx, seqs, kv, place, KvFormat::F16)
    }

    /// Like `load`, with the KV cache in `format`.
    pub fn load_format(
        devices: &[Arc<dyn GpuDevice>],
        g: &GgufFile,
        ctx: usize,
        seqs: usize,
        kv: Option<usize>,
        place: HeadGpu,
        format: KvFormat,
    ) -> Result<Self, GpuModelError> {
        let c = ArchSpec::from_gguf(g)?;
        let seqs = seqs.clamp(1, MAX_BATCH);
        let maxp = ctx.div_ceil(PAGE);
        let blocks = c.layers.len();
        let layer_bytes: Vec<u64> = (0..blocks)
            .map(|i| tensor_bytes(g, &format!("blk.{i}.")))
            .collect();
        let head_bytes = g
            .tensor("output.weight")
            .or(g.tensor("token_embd.weight"))
            .map_or(0, |t| t.size);
        let mtp_bytes = tensor_bytes(g, &format!("blk.{blocks}."));
        let kv_tokens = kv.unwrap_or(seqs * maxp * PAGE) as u64;
        let need = layer_bytes.iter().sum::<u64>()
            + head_bytes
            + mtp_bytes
            + kv_tokens * kv_token_bytes(&c, format);
        let picked = match place {
            HeadGpu::Split | HeadGpu::First => pick_devices(devices, u64::MAX),
            HeadGpu::Auto | HeadGpu::Last => pick_devices(devices, need),
        };
        let weights: Vec<u64> = picked.iter().map(|p| p.1).collect();
        let devices: Vec<Arc<dyn GpuDevice>> = picked.into_iter().map(|p| p.0).collect();
        let count = devices.len().max(1);
        let place = match place {
            _ if count == 1 => HeadGpu::Last,
            HeadGpu::Auto => HeadGpu::Last,
            p => p,
        };
        let mut extra = vec![0u64; count];
        match place {
            HeadGpu::First => {
                extra[0] = head_bytes;
                extra[count - 1] += mtp_bytes;
            }
            HeadGpu::Last => extra[count - 1] = head_bytes + mtp_bytes,
            _ => {}
        }
        // Weights too big for the devices keep the experts in host memory and
        // copies of the busiest on each device, so the layers split by the rest.
        let spill = need.saturating_add(need / 10) > weights.iter().sum::<u64>();
        let layer_bytes: Vec<u64> = match spill {
            true => (0..blocks)
                .map(|i| layer_bytes[i] - tensor_bytes_of(g, &format!("blk.{i}."), "_exps."))
                .collect(),
            false => layer_bytes,
        };
        let starts = split_points(&layer_bytes, &extra, &weights);
        let mut loads = stage_loads(&layer_bytes, &starts, mtp_bytes);
        let cut = match place {
            HeadGpu::First => 0,
            HeadGpu::Split => head_cut(loads[0], loads[count - 1], head_bytes, c.vocab),
            _ => c.vocab,
        };
        let row = head_bytes / c.vocab.max(1) as u64;
        loads[count - 1] += cut as u64 * row;
        loads[0] += (c.vocab - cut) as u64 * row;
        let mib: Vec<u64> = loads.iter().map(|b| b >> 20).collect();
        eprintln!(
            "zetna: head gpu {}, {cut} of {} head rows on the last gpu, stage MiB {mib:?}",
            place.as_str(),
            c.vocab
        );
        let mut stages = Vec::with_capacity(starts.len());
        for (si, &start) in starts.iter().enumerate() {
            let end = starts.get(si + 1).copied().unwrap_or(blocks);
            let last = si + 1 == starts.len();
            let rows = match (si, last) {
                (_, true) => 0..cut,
                (0, false) => cut..c.vocab,
                _ => 0..0,
            };
            stages.push(Stage::load(
                devices[si].clone(),
                g,
                &c,
                maxp,
                seqs,
                start..end,
                si == 0,
                last,
                rows,
                format,
                spill,
            )?);
        }
        let fit = stages
            .iter()
            .filter_map(|st| {
                let per_page = st.page_bytes();
                let b = st.gpu.device.memory_budget()?;
                let free = b
                    .budget
                    .saturating_sub(b.usage)
                    .saturating_sub(headroom(&b) + st.ring_bytes());
                (per_page > 0).then(|| (free / per_page) as usize)
            })
            .min()
            .unwrap_or(0);
        let embed = match (
            stages.last().is_some_and(|st| st.mtp.is_some()),
            g.tensor("token_embd.weight"),
        ) {
            (true, Some(t)) => {
                let mut raw = vec![0u8; t.size as usize];
                g.read_tensor(t, &mut raw)?;
                Some(HostEmbed {
                    row: raw.len() / c.vocab,
                    raw,
                    ty: t.ty,
                    hidden: c.hidden,
                })
            }
            _ => None,
        };
        let pages = match kv {
            Some(tokens) => tokens.div_ceil(PAGE),
            None => fit.min(seqs * maxp),
        }
        .max(1);
        for st in &mut stages {
            st.alloc_kv(pages)?;
        }
        let tally_path = tally::path(g.path());
        if spill {
            // The device slots take all the memory left, so they also leave
            // room for the graphs the device records as it runs plans.
            let (mut on, mut all) = (0, 0);
            let saved = tally_path.as_deref().map(tally::load).unwrap_or_default();
            for st in &mut stages {
                let keep = st.gpu.device.memory_budget().map_or(0, |b| headroom(&b));
                st.alloc_tier(g, 2 * keep, &saved)?;
                let (o, a) = st.tier.as_ref().map_or((0, 0), Tier::experts);
                (on, all) = (on + o, all + a);
            }
            for st in &mut stages {
                st.fill_tier(g)?;
            }
            eprintln!("zetna: experts spill to host memory, the gpus hold {on} of {all}");
            for (i, st) in stages.iter().enumerate() {
                if let Some((gbs, threads)) = st.tier.as_ref().and_then(Tier::host_path) {
                    eprintln!(
                        "zetna: stage {i} reads host experts at {gbs:.1} GB/s, runs them on up to {threads} host threads"
                    );
                }
            }
        }
        let recurrent = c.recurrent();
        let c_ple = c.ple.clone();
        let reach = c
            .attention()
            .filter_map(|a| a.window)
            .min()
            .map(|w| ring_tokens(&c) - w);
        let mut model = Self {
            tally: tally_path.filter(|_| spill),
            spec: c,
            stages,
            ctx,
            pool: (0..pages as u32).collect(),
            refs: vec![0; pages],
            cow: Vec::new(),
            pages,
            maxp,
            table_dirty: true,
            table: Vec::new(),
            table_version: 0,
            embed,
            recurrent,
            reach,
            restore: Vec::new(),
            lanes: [None; DEEP_LANES],
            ngram: c_ple.map(|p| HostNgram::open(g, &p)).transpose()?,
            seqs: (0..seqs)
                .map(|_| Seq {
                    pos: 0,
                    pages: Vec::new(),
                    snaps: [None; SNAPSHOTS],
                    marks: Vec::new(),
                    mtp_next: 0,
                    last: None,
                    tokens: Vec::new(),
                })
                .collect(),
        };
        for seq in 0..seqs {
            model.reset(seq)?;
        }
        Ok(model)
    }

    /// Copies the experts routed to most since the last call into device
    /// memory, when the experts spill to host memory. No submission may be
    /// pending.
    pub fn rebalance(&mut self) -> Result<(), GpuModelError> {
        for st in &mut self.stages {
            if let Some(tier) = &mut st.tier {
                tier.rebalance(&st.gpu, &st.k)?;
            }
        }
        if let Some(path) = &self.tally {
            let scores = self.stages.iter().filter_map(|s| s.tier.as_ref());
            tally::save(path, &scores.flat_map(Tier::scores).collect());
        }
        Ok(())
    }

    pub fn seqs(&self) -> usize {
        self.seqs.len()
    }

    pub fn stages(&self) -> usize {
        self.stages.len()
    }

    /// Tokens the shared KV pool holds.
    pub fn kv_tokens(&self) -> usize {
        self.pages * PAGE
    }

    /// Bytes of KV cache one token takes across all paged layers.
    pub fn kv_bytes_per_token(&self) -> usize {
        self.stages
            .iter()
            .map(|st| st.page_bytes() as usize)
            .sum::<usize>()
            / PAGE
    }

    pub fn free_pages(&self) -> usize {
        self.pool.len()
    }

    /// Pages `seq` still needs to take `add` more tokens.
    pub fn pages_needed(&self, seq: usize, add: usize) -> usize {
        let s = &self.seqs[seq];
        (s.pos + add).div_ceil(PAGE).saturating_sub(s.pages.len())
    }

    fn take_page(&mut self) -> Result<u32, GpuModelError> {
        let page = self.pool.pop().ok_or(GpuModelError::KvFull)?;
        self.refs[page as usize] = 1;
        Ok(page)
    }

    fn drop_page(&mut self, page: u32) {
        let r = &mut self.refs[page as usize];
        *r = r.saturating_sub(1);
        if *r == 0 {
            self.pool.push(page);
        }
    }

    fn grow(&mut self, seq: usize, tokens: usize) -> Result<(), GpuModelError> {
        let pos = self.seqs[seq].pos;
        let at = pos / PAGE;
        if let Some(&old) = self.seqs[seq].pages.get(at)
            && !pos.is_multiple_of(PAGE)
            && self.refs[old as usize] > 1
        {
            let new = self.take_page()?;
            self.drop_page(old);
            self.cow.push((old, new));
            self.seqs[seq].pages[at] = new;
            self.table_dirty = true;
        }
        while self.seqs[seq].pages.len() * PAGE < tokens {
            let page = self.take_page()?;
            self.seqs[seq].pages.push(page);
            self.table_dirty = true;
        }
        Ok(())
    }

    fn shrink(&mut self, seq: usize) {
        let keep = self.seqs[seq].pos.div_ceil(PAGE);
        if self.seqs[seq].pages.len() > keep {
            let gone: Vec<u32> = self.seqs[seq].pages.drain(keep..).collect();
            for page in gone {
                self.drop_page(page);
            }
            self.table_dirty = true;
        }
    }

    /// Position `seq` would resume from if rewound to keep `keep` tokens.
    pub fn resume_point(&self, seq: usize, keep: usize) -> usize {
        let s = &self.seqs[seq];
        if keep >= s.pos {
            return s.pos;
        }
        if self.reach.is_some_and(|r| s.pos - keep > r) {
            return 0;
        }
        if !self.recurrent {
            return keep;
        }
        s.snaps
            .iter()
            .flatten()
            .copied()
            .filter(|&p| p <= keep)
            .max()
            .unwrap_or(0)
    }

    /// Longest prefix of `donor`, at most `limit` tokens, another sequence
    /// can start from: a recurrent-state snapshot position.
    pub fn share_point(&self, donor: usize, limit: usize) -> Option<usize> {
        let d = &self.seqs[donor];
        if self.reach.is_some() {
            return None;
        }
        if !self.recurrent {
            return Some(limit.min(d.pos)).filter(|&p| p > 0);
        }
        d.snaps
            .iter()
            .flatten()
            .copied()
            .filter(|&p| p > 0 && p <= limit && p <= d.pos)
            .max()
    }

    /// Start `seq` from `donor`'s first `point` tokens: share its full KV
    /// pages, copy the partial one, and copy its recurrent state snapshot.
    pub fn share(&mut self, donor: usize, seq: usize, point: usize) -> Result<(), GpuModelError> {
        let slot = (0..SNAPSHOTS).find(|&i| self.seqs[donor].snaps[i] == Some(point));
        if self.recurrent && slot.is_none() {
            return Err(GpuModelError::ContextFull(self.ctx));
        }
        self.reset(seq)?;
        let full = point / PAGE;
        let mut copies = Vec::new();
        for i in 0..full {
            let page = self.seqs[donor].pages[i];
            self.refs[page as usize] += 1;
            self.seqs[seq].pages.push(page);
        }
        if !point.is_multiple_of(PAGE) {
            let new = self.take_page()?;
            copies.push((self.seqs[donor].pages[full], new));
            self.seqs[seq].pages.push(new);
        }
        self.table_dirty = true;
        for st in &self.stages {
            let mut plan = Plan::new(&st.k, 1);
            st.copy_pages(&mut plan, &copies);
            if let Some(slot) = slot {
                st.snap_copy(&mut plan, Loc::Snap(donor, slot), Loc::Live(seq));
                st.snap_copy(&mut plan, Loc::Snap(donor, slot), Loc::Snap(seq, 0));
            }
            st.gpu.submit(&plan.ops)?;
        }
        let known = self.seqs[donor].tokens.len().min(point);
        let tokens = self.seqs[donor].tokens[..known].to_vec();
        let s = &mut self.seqs[seq];
        s.pos = point;
        s.mtp_next = point;
        s.snaps[0] = Some(point);
        s.tokens = tokens;
        Ok(())
    }

    /// Keep the first `keep` tokens of `seq` if a recurrent-state snapshot
    /// allows it; returns the position the sequence now resumes from.
    pub fn rewind(&mut self, seq: usize, keep: usize) -> Result<usize, GpuModelError> {
        if keep >= self.seqs[seq].pos {
            self.shrink(seq);
            return Ok(self.seqs[seq].pos);
        }
        if self.reach.is_some_and(|r| self.seqs[seq].pos - keep > r) {
            self.reset(seq)?;
            return Ok(0);
        }
        if !self.recurrent {
            let s = &mut self.seqs[seq];
            s.pos = keep;
            s.mtp_next = keep;
            s.last = None;
            self.restore.retain(|r| r.0 != seq);
            self.shrink(seq);
            return Ok(keep);
        }
        let s = &mut self.seqs[seq];
        for snap in &mut s.snaps {
            if snap.is_some_and(|p| p > keep) {
                *snap = None;
            }
        }
        let best = (0..SNAPSHOTS)
            .filter_map(|i| s.snaps[i].map(|p| (p, i)))
            .max();
        match best {
            Some((pos, _)) if pos == s.pos => Ok(pos),
            Some((pos, slot)) => {
                s.pos = pos;
                s.mtp_next = pos;
                s.last = None;
                self.restore.retain(|r| r.0 != seq);
                self.shrink(seq);
                for st in &self.stages {
                    let mut plan = Plan::new(&st.k, 1);
                    st.snap_copy(&mut plan, Loc::Snap(seq, slot), Loc::Live(seq));
                    st.gpu.submit(&plan.ops)?;
                }
                Ok(pos)
            }
            None => {
                self.reset(seq)?;
                Ok(0)
            }
        }
    }

    pub fn reset(&mut self, seq: usize) -> Result<(), GpuModelError> {
        self.free_lane(seq);
        let s = &mut self.seqs[seq];
        s.pos = 0;
        s.snaps = [None; SNAPSHOTS];
        s.mtp_next = 0;
        s.last = None;
        s.tokens.clear();
        self.restore.retain(|r| r.0 != seq);
        self.shrink(seq);
        for st in &self.stages {
            if let Some(m) = &st.mtp {
                st.gpu
                    .device
                    .write_buffer(m.h, seq as u64 * m.hb, &vec![0u8; m.hb as usize])?;
            }
            for r in st.layers.iter().flat_map(Layer::states) {
                st.gpu.device.write_buffer(
                    r.live,
                    seq as u64 * r.bytes,
                    &vec![0u8; r.bytes as usize],
                )?;
            }
        }
        Ok(())
    }

    /// Snapshot state of `seq` at these absolute positions during its next
    /// prefill, so a later prompt sharing exactly that prefix resumes there.
    pub fn set_marks(&mut self, seq: usize, marks: Vec<usize>) {
        self.seqs[seq].marks = marks;
    }

    /// End of the slice of `tokens`, fed to `seq` from `start`, that begins
    /// at `at`: at most `size` long and cut at the next mark or periodic
    /// snapshot point; also picks and records the snapshot slot it fills.
    fn cut(
        &mut self,
        seq: usize,
        start: usize,
        tokens: &[u32],
        at: usize,
        size: usize,
    ) -> (usize, Option<usize>) {
        let s = &self.seqs[seq];
        let mut end = (at + size).min(tokens.len());
        let every = (start + at) / SNAP_EVERY * SNAP_EVERY + SNAP_EVERY - start;
        if let Some(m) = s
            .marks
            .iter()
            .filter_map(|m| m.checked_sub(start))
            .chain([every])
            .filter(|&m| m > at && m < end)
            .min()
        {
            end = m;
        }
        let cut = end == tokens.len() || (start + end).is_multiple_of(SNAP_EVERY);
        let snap = (self.recurrent && (cut || s.marks.contains(&(start + end)))).then(|| {
            (0..SNAPSHOTS)
                .min_by_key(|&i| s.snaps[i].map(|p| (s.marks.contains(&p), p)))
                .unwrap_or(0)
        });
        if let Some(slot) = snap {
            self.seqs[seq].snaps[slot] = Some(start + end);
        }
        (end, snap)
    }

    /// Feed `tokens` to `seq` without computing logits.
    pub fn prefill(&mut self, seq: usize, tokens: &[u32]) -> Result<(), GpuModelError> {
        self.feed(seq, tokens, false)
    }

    /// Feed a non-empty `tokens` to `seq` and return the pick and logits of
    /// its last one, from the same pass.
    pub fn prompt(
        &mut self,
        seq: usize,
        tokens: &[u32],
        logits: bool,
    ) -> Result<Decoded, GpuModelError> {
        if tokens.is_empty() {
            return Err(GpuModelError::EmptyPrompt);
        }
        self.feed(seq, tokens, true)?;
        self.outputs(1, logits)
    }

    fn feed(&mut self, seq: usize, tokens: &[u32], head: bool) -> Result<(), GpuModelError> {
        let start = self.seqs[seq].pos;
        if start + tokens.len() > self.ctx {
            return Err(GpuModelError::ContextFull(self.ctx));
        }
        self.grow(seq, start + tokens.len())?;
        let mut chunks = Vec::new();
        let size = tokens.len().div_ceil(4).clamp(256, CHUNK);
        let mut at = 0;
        while at < tokens.len() {
            let (end, snap) = self.cut(seq, start, tokens, at, size);
            let pos0 = (start + at) as u32;
            let ids = tokens[at..end].to_vec();
            let embeds = match &self.embed {
                Some(e) => Some(e.rows(&ids)?),
                None => None,
            };
            let ple = match &mut self.ngram {
                Some(ng) => {
                    let mut out = Vec::new();
                    ng.gather(&mut self.seqs[seq].tokens, start + at, &ids, &mut out)?;
                    Some(out)
                }
                None => {
                    remember(&mut self.seqs[seq].tokens, start + at, &ids);
                    None
                }
            };
            chunks.push(Chunk {
                ple,
                meta: (pos0..pos0 + (end - at) as u32)
                    .flat_map(|p| [p, seq as u32])
                    .collect(),
                groups: vec![0, (end - at) as u32],
                shape: Shape {
                    decode: 0,
                    prefill: Some((seq as u32, pos0)),
                    len: 1,
                    head: head && end == tokens.len(),
                    maxp: self.maxp as u32,
                    groups: 1,
                    mtp: embeds.is_some(),
                },
                embeds,
                ids,
                snap: snap.map(|slot| (seq, slot)),
                restore: if at == 0 {
                    self.take_restore(&[seq])
                } else {
                    Vec::new()
                },
                copies: if at == 0 {
                    mem::take(&mut self.cow)
                } else {
                    Vec::new()
                },
            });
            at = end;
        }
        self.run(chunks)?;
        let s = &mut self.seqs[seq];
        s.pos += tokens.len();
        s.mtp_next = s.pos;
        s.last = None;
        Ok(())
    }

    /// One forward pass over `(seq, token)` rows; a sequence's rows must be
    /// adjacent and continue it in order, its first token then its drafts.
    pub fn decode(
        &mut self,
        rows: &[(usize, u32)],
        logits: bool,
    ) -> Result<Decoded, GpuModelError> {
        Ok(self.step(rows, None, logits)?.0)
    }

    /// `decode` that also feeds the first tokens of `fill` to its sequence,
    /// at most `budget` rows in all; returns how many fill tokens went in.
    pub fn step(
        &mut self,
        rows: &[(usize, u32)],
        fill: Option<Fill<'_>>,
        logits: bool,
    ) -> Result<(Decoded, usize), GpuModelError> {
        let step = self.prepare(rows, fill)?;
        self.run(vec![step.chunk.clone()])?;
        self.complete(&step);
        Ok((self.outputs(rows.len(), logits)?, step.took))
    }

    /// Decode two disjoint groups of sequences in turn, so the second device
    /// runs one group while the first runs the other, each pass also feeding
    /// `fill` until it runs out. `next` takes a group's rows and output and
    /// returns a `Pick` per sequence; the group goes on with every sequence
    /// that has a next token, plus its draft when `draft`. A group also stops
    /// when the KV pool runs out, and both once `fill` is done. Returns how
    /// many fill tokens went in.
    pub fn pipeline(
        &mut self,
        mut groups: [Vec<(usize, u32)>; 2],
        fill: Option<Fill<'_>>,
        logits: bool,
        draft: bool,
        mut next: impl FnMut(usize, &[(usize, u32)], Decoded) -> Vec<Pick>,
    ) -> Result<usize, GpuModelError> {
        let mut took = 0;
        let open = |took: usize| fill.is_none_or(|f| took < f.tokens.len());
        let rest = |took: usize| {
            fill.filter(|f| took < f.tokens.len()).map(|f| Fill {
                tokens: &f.tokens[took..],
                ..f
            })
        };
        if self.stages.len() != 2 {
            let mut g = 0;
            while groups.iter().any(|r| !r.is_empty()) && open(took) {
                if !groups[g].is_empty() {
                    let rows = mem::take(&mut groups[g]);
                    let (out, t) = match self.step(&rows, rest(took), logits) {
                        Err(GpuModelError::KvFull) => return Ok(took),
                        r => r?,
                    };
                    took += t;
                    let picks = next(g, &rows, out);
                    groups[g] = self.follow(&picks, draft)?;
                }
                g = 1 - g;
            }
            return Ok(took);
        }
        let mut alive = groups.clone().map(|g| !g.is_empty());
        let active = |groups: &[Vec<(usize, u32)>; 2], alive: [bool; 2], g: usize, took: usize| {
            open(took) && (!groups[g].is_empty() || (rest(took).is_some() && alive.contains(&true)))
        };
        let mut on0: Option<(usize, Step, Queued)> = None;
        let g = usize::from(groups[0].is_empty());
        if active(&groups, alive, g, took) {
            on0 = self
                .begin(&groups[g], rest(took))?
                .map(|(st, sub)| (g, st, sub));
            took += on0.as_ref().map_or(0, |o| o.1.took);
            groups[g].clear();
        }
        while let Some((g, step, mut sub)) = on0.take() {
            let x = sub.take_x()?;
            drop(sub);
            let sub1 = self.submit_stage(1, &step.chunk, Some(x))?;
            let other = 1 - g;
            if active(&groups, alive, other, took) {
                on0 = self
                    .begin(&groups[other], rest(took))?
                    .map(|(st, sub)| (other, st, sub));
                took += on0.as_ref().map_or(0, |o| o.1.took);
                groups[other].clear();
            }
            sub1.wait(Duration::MAX)?;
            if step.chunk.shape.head && self.split_head() {
                for sub in self.submit_head(step.chunk.shape.head_rows() as usize)? {
                    sub.wait(Duration::MAX)?;
                }
            }
            self.complete(&step);
            if !step.rows.is_empty() {
                let out = self.outputs(step.rows.len(), logits)?;
                let picks = next(g, &step.rows, out);
                groups[g] = self.follow(&picks, draft)?;
                alive[g] = !groups[g].is_empty();
            }
            if on0.is_none() && active(&groups, alive, g, took) {
                on0 = self
                    .begin(&groups[g], rest(took))?
                    .map(|(st, sub)| (g, st, sub));
                took += on0.as_ref().map_or(0, |o| o.1.took);
                groups[g].clear();
            }
        }
        Ok(took)
    }

    /// Commit each pick, then the rows its group goes on with: every next
    /// token and, when `draft`, the token the MTP head drafts after it.
    fn follow(&mut self, picks: &[Pick], draft: bool) -> Result<Vec<(usize, u32)>, GpuModelError> {
        for p in picks {
            self.commit(p.seq, p.kept);
        }
        let rows: Vec<(usize, u32)> = picks
            .iter()
            .filter_map(|p| p.next.map(|t| (p.seq, t)))
            .collect();
        if !self.has_draft() || rows.is_empty() {
            return Ok(rows);
        }
        let drafts = self.draft(&rows, usize::from(draft))?;
        Ok(rows
            .iter()
            .zip(drafts)
            .flat_map(|(&(seq, t), d)| {
                [(seq, t)]
                    .into_iter()
                    .chain(d.into_iter().map(move |d| (seq, d)))
            })
            .collect())
    }

    fn begin(
        &mut self,
        rows: &[(usize, u32)],
        fill: Option<Fill<'_>>,
    ) -> Result<Option<(Step, Queued)>, GpuModelError> {
        let step = match self.prepare(rows, fill) {
            Err(GpuModelError::KvFull) => return Ok(None),
            r => r?,
        };
        let sub = self.submit_stage(0, &step.chunk, None)?;
        Ok(Some((step, sub)))
    }

    fn take_restore(&mut self, seqs: &[usize]) -> Vec<(usize, usize, usize)> {
        let (mine, rest) = mem::take(&mut self.restore)
            .into_iter()
            .partition(|r| seqs.contains(&r.0));
        self.restore = rest;
        mine
    }

    fn prepare(
        &mut self,
        rows: &[(usize, u32)],
        fill: Option<Fill<'_>>,
    ) -> Result<Step, GpuModelError> {
        let size = fill.map_or(0, |f| f.budget.min(CHUNK).saturating_sub(rows.len()));
        let fill = fill.filter(|f| size > 0 && !f.tokens.is_empty());
        assert!(rows.len() <= MAX_ROWS);
        let mut runs: Vec<(usize, usize, usize)> = Vec::new();
        for (i, &(s, _)) in rows.iter().enumerate() {
            match runs.last_mut() {
                Some(r) if r.0 == s => r.2 += 1,
                _ => runs.push((s, i, 1)),
            }
        }
        for &(s, _, m) in &runs {
            if self.seqs[s].pos + m > self.ctx {
                return Err(GpuModelError::ContextFull(self.ctx));
            }
            self.grow(s, self.seqs[s].pos + m)?;
        }
        let mut meta = Vec::with_capacity(rows.len() * 2);
        let mut groups = Vec::with_capacity(runs.len() * 2 + 2);
        for &(s, first, m) in &runs {
            let pos = self.seqs[s].pos;
            for k in 0..m {
                meta.extend([(pos + k) as u32, s as u32]);
            }
            let lane = self.lanes.iter().position(|&l| l == Some(s));
            let code = lane.filter(|_| m > 2).map_or(0, |l| l as u32 + 1);
            groups.extend([first as u32, m as u32 | code << 16]);
        }
        let len = runs.iter().map(|&(s, _, m)| self.seqs[s].pos + m).max();
        let mut ids: Vec<u32> = rows.iter().map(|&(_, t)| t).collect();
        let mut ple = self.ngram.as_ref().map(|_| Vec::new());
        for &(s, first, m) in &runs {
            let seq = &mut self.seqs[s];
            match (&mut self.ngram, &mut ple) {
                (Some(ng), Some(out)) => {
                    ng.gather(&mut seq.tokens, seq.pos, &ids[first..first + m], out)?
                }
                _ => remember(&mut seq.tokens, seq.pos, &ids[first..first + m]),
            }
        }
        let mut seqs: Vec<usize> = runs.iter().map(|r| r.0).collect();
        let (mut prefill, mut snap, mut embeds, mut took) = (None, None, None, 0);
        let room = |e: &Self, seq: usize| {
            let s = &e.seqs[seq];
            ((s.pages.len() + e.pool.len()).saturating_sub(1) * PAGE).saturating_sub(s.pos)
        };
        if let Some(f) = fill.filter(|f| room(self, f.seq) > 0) {
            let start = self.seqs[f.seq].pos;
            let size = size.min(room(self, f.seq));
            let (end, slot) = self.cut(f.seq, start, f.tokens, 0, size);
            if start + end > self.ctx {
                return Err(GpuModelError::ContextFull(self.ctx));
            }
            self.grow(f.seq, start + end)?;
            groups.extend([rows.len() as u32, end as u32]);
            for p in start..start + end {
                meta.extend([p as u32, f.seq as u32]);
            }
            ids.extend_from_slice(&f.tokens[..end]);
            match (&mut self.ngram, &mut ple) {
                (Some(ng), Some(out)) => {
                    ng.gather(&mut self.seqs[f.seq].tokens, start, &f.tokens[..end], out)?
                }
                _ => remember(&mut self.seqs[f.seq].tokens, start, &f.tokens[..end]),
            }
            embeds = match &self.embed {
                Some(e) => Some(e.rows(&f.tokens[..end])?),
                None => None,
            };
            prefill = Some((f.seq as u32, start as u32));
            snap = slot.map(|slot| (f.seq, slot));
            seqs.push(f.seq);
            took = end;
            let s = &mut self.seqs[f.seq];
            s.pos += end;
            s.mtp_next = s.pos;
            s.last = None;
        }
        if ids.is_empty() {
            return Err(GpuModelError::KvFull);
        }
        self.upload_table()?;
        let restore = self.take_restore(&seqs);
        Ok(Step {
            chunk: Chunk {
                ids,
                meta,
                groups: groups.clone(),
                shape: Shape {
                    decode: rows.len() as u32,
                    prefill,
                    len: len.unwrap_or(1) as u32,
                    head: !rows.is_empty(),
                    maxp: self.maxp as u32,
                    groups: (groups.len() / 2) as u32,
                    mtp: embeds.is_some(),
                },
                embeds,
                ple,
                snap,
                restore,
                copies: mem::take(&mut self.cow),
            },
            runs,
            rows: rows.to_vec(),
            took,
        })
    }

    fn complete(&mut self, step: &Step) {
        for &(s, first, m) in &step.runs {
            let seq = &mut self.seqs[s];
            seq.last = Some(Last {
                pos: seq.pos,
                row: first,
                tokens: step.rows[first..first + m].iter().map(|r| r.1).collect(),
            });
            seq.pos += m;
        }
    }

    /// Stages holding output head rows, lowest rows first.
    fn heads(&self) -> Vec<(&Stage, u32, u32)> {
        let mut parts: Vec<(&Stage, u32, u32)> = self
            .stages
            .iter()
            .filter_map(|st| {
                let h = st.head.as_ref().filter(|h| h.rows > 0)?;
                Some((st, h.first, h.rows))
            })
            .collect();
        parts.sort_by_key(|p| p.1);
        parts
    }

    /// Whether the head is split, so a decode pass needs `submit_head`.
    fn split_head(&self) -> bool {
        !self.last().whole_head(&self.spec)
    }

    fn outputs(&self, n: usize, logits: bool) -> Result<Decoded, GpuModelError> {
        let parts = self.heads();
        let mut best: Vec<Option<(f32, u32)>> = vec![None; n];
        for &(st, first, _) in &parts {
            for (b, (v, at)) in
                best.iter_mut()
                    .zip(st.gpu.argmax_best(st.s.best, st.s.best_at, n)?)
            {
                if b.is_none_or(|b| v > b.0) {
                    *b = Some((v, at + first));
                }
            }
        }
        let next = best.into_iter().map(|b| b.map_or(0, |b| b.1)).collect();
        let logits = if logits {
            let vocab = self.spec.vocab;
            let mut all = vec![0f32; n * vocab];
            for &(st, first, rows) in &parts {
                let (first, rows) = (first as usize, rows as usize);
                let part = st.gpu.read_f32(st.s.logits, n * rows)?;
                for (r, src) in part.chunks_exact(rows).enumerate() {
                    all[r * vocab + first..r * vocab + first + rows].copy_from_slice(src);
                }
            }
            Some(all)
        } else {
            None
        };
        Ok(Decoded { next, logits })
    }

    /// Queue the output head over the `nd` decode rows the last stage has
    /// normed, once its pass is done: its own rows there, and the first
    /// stage's rows once the normed rows hop over.
    fn submit_head(&self, nd: usize) -> Result<Vec<Submission>, GpuModelError> {
        let last = self.last();
        let mut subs = Vec::new();
        let mut hop = None;
        for (st, _, _) in self.heads() {
            let mut plan = st.new_plan(nd as u32);
            let input = if ptr::eq(st, last) {
                st.s.normed
            } else {
                let Some(h) = &st.head else { continue };
                if hop.is_none() {
                    let Some(lh) = &last.head else { continue };
                    let bytes = (nd * self.spec.hidden * 4) as u64;
                    hop = Some(last.gpu.device.read_buffer(lh.hop, 0, bytes)?);
                }
                st.gpu
                    .device
                    .write_buffer(h.hop, 0, hop.as_deref().unwrap_or_default())?;
                h.hop
            };
            st.head_plan(&mut plan, &self.spec, nd as u32, input);
            subs.push(st.gpu.submit_async(&plan.ops)?);
        }
        Ok(subs)
    }

    /// Queue `ch` on stage `si`, fed `x` from the stage before it. Inputs go
    /// up as async writes the device orders before the pass, and a stage
    /// with one after it reads its residual rows back behind the pass.
    fn submit_stage(
        &self,
        si: usize,
        ch: &Chunk,
        x: Option<Vec<(u64, ReadSubmission)>>,
    ) -> Result<Queued, GpuModelError> {
        let st = &self.stages[si];
        self.sync_table(st)?;
        let d = &st.gpu.device;
        let mut writes = Vec::with_capacity(5);
        let mut put_at = |buf, at, data: &[u8]| -> Result<(), GpuError> {
            writes.push(d.submit_write_buffer(0, buf, at, data)?);
            Ok(())
        };
        match x {
            Some(x) => {
                for (at, piece) in x {
                    put_at(st.s.x, at, &piece.into_bytes()?)?;
                }
            }
            None => put_at(st.s.ids, 0, &bytes(&ch.ids))?,
        }
        let mut put = |buf, data: &[u8]| put_at(buf, 0, data);
        put(st.s.meta, &bytes(&ch.meta))?;
        put(st.s.groups, &bytes(&ch.groups))?;
        if let (Some(m), Some(e)) = (&st.mtp, &ch.embeds) {
            put(m.e, e)?;
        }
        if let (true, Some(rows)) = (st.layers.iter().any(|l| l.ple.is_some()), &ch.ple) {
            put(st.s.ple, rows)?;
        }
        let mut plan = st.new_plan(ch.ids.len() as u32);
        plan.cold = ch.ids.len() <= CPU_ROWS && st.tier.as_ref().is_some_and(Tier::cpu_ready);
        st.copy_pages(&mut plan, &ch.copies);
        for &(seq, step, lane) in &ch.restore {
            st.roll_back(&mut plan, seq, step, lane);
        }
        st.plan(&mut plan, &self.spec, ch.shape);
        if let Some((seq, slot)) = ch.snap {
            st.snap_copy(&mut plan, Loc::Live(seq), Loc::Snap(seq, slot));
        }
        let run = st.submit_cuts(&plan, &mut writes)?;
        let x = if si + 1 < self.stages.len() {
            let len = (ch.ids.len() * self.spec.residual() * 4) as u64;
            let pieces = (0..len)
                .step_by(X_PIECE as usize)
                .map(|at| {
                    Ok((
                        at,
                        d.submit_read_buffer(0, st.s.x, at, X_PIECE.min(len - at))?,
                    ))
                })
                .collect::<Result<_, GpuError>>()?;
            Some(pieces)
        } else {
            None
        };
        Ok(Queued { run, writes, x })
    }

    /// Whether `pipeline` overlaps two groups across devices.
    pub fn can_pipeline(&self) -> bool {
        self.stages.len() == 2
    }

    pub fn has_draft(&self) -> bool {
        self.embed.is_some()
    }

    /// Keep only the first `kept` tokens `seq` took in the last decode,
    /// rolling its recurrent state back past rejected drafts.
    pub fn commit(&mut self, seq: usize, kept: usize) {
        let s = &mut self.seqs[seq];
        let Some(last) = &mut s.last else { return };
        let fed = last.tokens.len();
        if kept >= 1 && kept < fed {
            s.pos -= fed - kept;
            last.tokens.truncate(kept);
            let lane = self.lanes.iter().position(|&l| l == Some(seq));
            self.restore.push((seq, kept - 1, lane.unwrap_or(0)));
        }
    }

    /// Lane `seq` keeps its later draft rows' recurrent state in: its own,
    /// a free one, or one whose holder has no rollback pending.
    fn take_lane(&mut self, seq: usize, drafting: &[usize]) -> Option<usize> {
        if let Some(l) = self.lanes.iter().position(|&l| l == Some(seq)) {
            return Some(l);
        }
        let l = (0..DEEP_LANES).find(|&l| match self.lanes[l] {
            None => true,
            Some(o) => !drafting.contains(&o) && !self.restore.iter().any(|r| r.0 == o && r.1 > 0),
        })?;
        self.lanes[l] = Some(seq);
        Some(l)
    }

    fn free_lane(&mut self, seq: usize) {
        for l in &mut self.lanes {
            if *l == Some(seq) {
                *l = None;
            }
        }
    }

    /// Run the MTP block over each `(seq, next)`, where `next` was just
    /// chosen from that sequence's last decode, and draft up to `depth`
    /// tokens after it, each from the block's own output for the one
    /// before; with `depth` 0 only the block's cache keeps up. Only
    /// sequences holding a deep-draft lane draft more than one.
    pub fn draft(
        &mut self,
        rows: &[(usize, u32)],
        depth: usize,
    ) -> Result<Vec<Vec<u32>>, GpuModelError> {
        let head = depth > 0;
        let mut out = vec![Vec::new(); rows.len()];
        if self.embed.is_none() || rows.is_empty() {
            return Ok(out);
        }
        let hb = (self.spec.residual() * 4) as u64;
        let mut tokens = Vec::new();
        let mut meta = Vec::new();
        let mut prep = Vec::new();
        let mut keep_h = Vec::new();
        let mut ends = Vec::new();
        for &(seq, next) in rows {
            let s = &self.seqs[seq];
            let Some(last) = s.last.as_ref().filter(|_| s.pos < self.ctx) else {
                ends.push(None);
                continue;
            };
            let big_p = s.pos;
            for j in s.mtp_next.max(last.pos)..=big_p {
                let row = tokens.len() as u64;
                tokens.push(if j < big_p {
                    last.tokens[j - last.pos]
                } else {
                    next
                });
                meta.extend([j as u32, seq as u32]);
                prep.push(if j > last.pos {
                    (
                        Src::Main,
                        (last.row + j - 1 - last.pos) as u64 * hb,
                        row * hb,
                    )
                } else {
                    (Src::Saved, seq as u64 * hb, row * hb)
                });
            }
            if big_p > last.pos {
                keep_h.push((seq, last.row + big_p - 1 - last.pos));
            }
            ends.push(Some(tokens.len() - 1));
        }
        if tokens.is_empty() {
            return Ok(out);
        }
        let next = self.mtp_step(&tokens, &meta, &prep, &keep_h, head)?;
        for (&(seq, _), end) in rows.iter().zip(&ends) {
            if end.is_some() {
                let s = &mut self.seqs[seq];
                s.mtp_next = s.pos + 1;
            }
        }
        if !head {
            return Ok(out);
        }
        let mut at: Vec<Option<usize>> = ends.clone();
        for (o, e) in out.iter_mut().zip(&ends) {
            if let Some(e) = e {
                o.push(next[*e]);
            }
        }
        let drafting: Vec<usize> = rows.iter().map(|r| r.0).collect();
        let most = depth.min(MAX_DRAFT);
        for (i, &(seq, tok)) in rows.iter().enumerate() {
            let Some(&mtp) = out[i].first() else { continue };
            let pos = self.seqs[seq].pos;
            let mut hist = self.seqs[seq].tokens[..pos.min(self.seqs[seq].tokens.len())].to_vec();
            hist.push(tok);
            let (mut found, n) = lookup::prompt_lookup(&hist, lookup::LEAST, lookup::MOST, most);
            if found.is_empty() || (found[0] != mtp && n < lookup::TRUST) {
                continue;
            }
            if found.len() > 1 && self.take_lane(seq, &drafting).is_none() {
                found.truncate(1);
            }
            if found.len() > 1
                && (pos + found.len() >= self.ctx || self.grow(seq, pos + found.len() + 1).is_err())
            {
                found.truncate(1);
            }
            out[i] = found;
            at[i] = None;
        }
        for step in 1..depth.min(MAX_DRAFT) {
            let (mut tokens, mut meta, mut prep) = (Vec::new(), Vec::new(), Vec::new());
            let mut slot = vec![None; rows.len()];
            for (i, &(seq, _)) in rows.iter().enumerate() {
                let (Some(from), Some(&d)) = (at[i], out[i].last()) else {
                    continue;
                };
                let pos = self.seqs[seq].pos + step;
                if out[i].len() != step
                    || pos >= self.ctx
                    || self.take_lane(seq, &drafting).is_none()
                    || self.grow(seq, pos + 1).is_err()
                {
                    continue;
                }
                slot[i] = Some(tokens.len());
                prep.push((Src::Draft, from as u64 * hb, tokens.len() as u64 * hb));
                tokens.push(d);
                meta.extend([pos as u32, seq as u32]);
            }
            if tokens.is_empty() {
                break;
            }
            let next = self.mtp_step(&tokens, &meta, &prep, &[], true)?;
            for i in 0..rows.len() {
                at[i] = slot[i];
                if let Some(r) = slot[i] {
                    out[i].push(next[r]);
                }
            }
        }
        Ok(out)
    }

    /// One MTP block pass over `tokens` at `meta`, its hidden inputs copied
    /// per `(source, from, to)` byte offsets; `keep_h` saves rows of the
    /// last decode pass as sequences' next saved state. Returns each row's
    /// argmax when `head`.
    fn mtp_step(
        &mut self,
        tokens: &[u32],
        meta: &[u32],
        prep: &[(Src, u64, u64)],
        keep_h: &[(usize, usize)],
        head: bool,
    ) -> Result<Vec<u32>, GpuModelError> {
        let n = tokens.len();
        let embeds = self
            .embed
            .as_ref()
            .map(|e| e.rows(tokens))
            .transpose()?
            .unwrap_or_default();
        let len = meta.chunks(2).map(|m| m[0] + 1).max().unwrap_or(1);
        self.upload_table()?;
        let maxp = self.maxp as u32;
        let cfg = &self.spec;
        let st = &self.stages[self.stages.len() - 1];
        let Some(m) = &st.mtp else {
            return Ok(vec![0; n]);
        };
        self.sync_table(st)?;
        st.gpu.device.write_buffer(m.e, 0, &embeds)?;
        st.gpu.device.write_buffer(m.meta, 0, &bytes(meta))?;
        let mut plan = st.new_plan(n as u32);
        let hb = m.hb;
        for &(src, from, to) in prep {
            let buf = match src {
                Src::Saved => m.h,
                Src::Main => m.rows,
                Src::Draft => st.draft_out(cfg),
            };
            plan.copy_to(buf, from, m.hin, to, hb);
        }
        for &(seq, from) in keep_h {
            plan.copy_to(m.rows, from as u64 * hb, m.h, seq as u64 * hb, hb);
        }
        st.mtp_block(
            &mut plan,
            cfg,
            Shape {
                decode: n as u32,
                prefill: None,
                len,
                head,
                maxp,
                groups: 0,
                mtp: false,
            },
            m.meta,
        );
        st.gpu.submit(&plan.ops)?;
        Ok(match head {
            true => st.gpu.argmax_rows(st.s.best, st.s.best_at, n)?,
            false => vec![0; n],
        })
    }

    fn upload_table(&mut self) -> Result<(), GpuModelError> {
        if self.table_dirty {
            let mut table = vec![0u32; self.seqs.len() * self.maxp];
            for (i, s) in self.seqs.iter().enumerate() {
                table[i * self.maxp..i * self.maxp + s.pages.len()].copy_from_slice(&s.pages);
            }
            self.table = bytes(&table);
            self.table_version += 1;
            self.table_dirty = false;
        }
        Ok(())
    }

    /// Bring `st`'s page table up to date; only while `st` is idle.
    fn sync_table(&self, st: &Stage) -> Result<(), GpuModelError> {
        if st.table_at.get() != self.table_version {
            st.gpu.device.write_buffer(st.table, 0, &self.table)?;
            st.table_at.set(self.table_version);
        }
        Ok(())
    }

    /// Logits after feeding `tokens` to sequence 0.
    pub fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, GpuModelError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        Ok(self.prompt(0, tokens, true)?.logits.unwrap_or_default())
    }

    fn last(&self) -> &Stage {
        &self.stages[self.stages.len() - 1]
    }

    fn run(&mut self, chunks: Vec<Chunk>) -> Result<(), GpuModelError> {
        self.upload_table()?;
        let mut pending: Vec<Option<Queued>> = self.stages.iter().map(|_| None).collect();
        let finish = |sub: &mut Option<Queued>| -> Result<(), GpuModelError> {
            if let Some(s) = sub.take() {
                s.wait(Duration::MAX)?;
            }
            Ok(())
        };
        let mut heads = Vec::new();
        let mut ahead = None;
        for (ci, ch) in chunks.iter().enumerate() {
            for si in 0..self.stages.len() {
                let x = match si {
                    0 => None,
                    _ => {
                        let x = pending[si - 1].as_mut().map(Queued::take_x).transpose()?;
                        finish(&mut pending[si - 1])?;
                        x
                    }
                };
                finish(&mut pending[si])?;
                let ready = if si == 0 { ahead.take() } else { None };
                pending[si] = Some(match ready {
                    Some(q) => q,
                    None => self.submit_stage(si, ch, x)?,
                });
                if let (0, Some(next)) = (si, chunks.get(ci + 1)) {
                    ahead = Some(self.submit_stage(0, next, None)?);
                }
            }
            if ch.shape.head && self.split_head() {
                finish(&mut pending[self.stages.len() - 1])?;
                heads.extend(self.submit_head(ch.shape.head_rows() as usize)?);
            }
        }
        for sub in &mut pending {
            finish(sub)?;
        }
        for sub in heads {
            sub.wait(Duration::MAX)?;
        }
        Ok(())
    }
}

/// Bytes per readback piece of the residual rows a stage hands on, so the
/// next stage's upload of one piece overlaps the readback of the next.
const X_PIECE: u64 = 1 << 20;

/// A stage pass in flight: its kernels, the input writes it waits on, and
/// the readback of its residual rows for the next stage, by byte offset.
struct Queued {
    run: Submission,
    writes: Vec<Submission>,
    x: Option<Vec<(u64, ReadSubmission)>>,
}

impl Queued {
    fn wait(&self, timeout: Duration) -> Result<(), GpuError> {
        self.run.wait(timeout)?;
        for w in &self.writes {
            w.wait(timeout)?;
        }
        Ok(())
    }

    /// The readback pieces of the residual rows the pass leaves.
    fn take_x(&mut self) -> Result<Vec<(u64, ReadSubmission)>, GpuModelError> {
        self.x
            .take()
            .ok_or(GpuModelError::Gpu(GpuError::DeviceLost))
    }
}

#[cfg(test)]
mod tests {
    use super::split_points;

    #[test]
    fn split_follows_device_weights() {
        let bytes = vec![10u64; 30];
        assert_eq!(split_points(&bytes, &[0, 0], &[1, 1]), vec![0, 15]);
        assert_eq!(split_points(&bytes, &[0, 0], &[2, 1]), vec![0, 20]);
        assert_eq!(split_points(&bytes, &[0, 60], &[1, 1]), vec![0, 18]);
    }
}
