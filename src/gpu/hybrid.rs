use std::cell::Cell;
use std::mem;
use std::ops::Range;
use std::sync::Arc;
use std::time::Duration;

use zengpu_hal::{BufferHandle, GpuDevice, GpuError, PipelineHandle, Scalar, Submission};

use super::GpuModelError;
use super::dense::{AttnShape, CHUNK, MAX_SPLITS, PAGE, attention};
use super::kernels;
use super::plan::{ARGMAX_GROUPS, Gpu, Kernels, MAX_BATCH, MAX_ROWS, Plan, Weight, flat};
use crate::gguf::{GgmlType, GgufFile};
use crate::model::HybridConfig;
use crate::quant::dequantize;

struct HybridKernels {
    conv: PipelineHandle,
    l2: PipelineHandle,
    gates: PipelineHandle,
    gated_rms: PipelineHandle,
    split: PipelineHandle,
    sigmoid_gate: PipelineHandle,
    delta: PipelineHandle,
    mtp_concat: PipelineHandle,
}

impl HybridKernels {
    fn new(gpu: &mut Gpu, k: &Kernels) -> Result<Self, GpuError> {
        Ok(Self {
            conv: gpu.zsl(&kernels::CONV_SILU, 256)?,
            l2: gpu.zsl(&kernels::L2_HEADS, 64)?,
            gates: gpu.zsl(&kernels::GDN_GATES, 256)?,
            gated_rms: gpu.zsl(&kernels::GATED_RMS, 128)?,
            split: gpu.zsl(&kernels::SPLIT_Q_ROPE, 64)?,
            sigmoid_gate: gpu.zsl(&kernels::SIGMOID_GATE, 256)?,
            delta: gpu.pipe(k.hip, "delta_rule_128", 128)?,
            mtp_concat: gpu.zsl(&kernels::MTP_CONCAT, 256)?,
        })
    }
}

struct Attention {
    q: Weight,
    k: Weight,
    v: Weight,
    o: Weight,
    q_norm: BufferHandle,
    k_norm: BufferHandle,
    /// Index of this block's paged keys and values in `Stage::kv`.
    kv: usize,
}

struct DeltaNet {
    qkv: Weight,
    z: Weight,
    alpha: Weight,
    beta: Weight,
    out: Weight,
    a: BufferHandle,
    dt: BufferHandle,
    conv: BufferHandle,
    norm: BufferHandle,
    hist: BufferHandle,
    state: BufferHandle,
    /// History and state after each draft row, to roll back a rejection.
    spec_hist: BufferHandle,
    spec_state: BufferHandle,
    hist_bytes: u64,
    state_bytes: u64,
}

enum Mixer {
    Attention(Attention),
    DeltaNet(DeltaNet),
}

struct Block {
    attn_norm: BufferHandle,
    post_norm: BufferHandle,
    mixer: Mixer,
    gate: Weight,
    up: Weight,
    down: Weight,
}

struct Scratch {
    x: BufferHandle,
    normed: BufferHandle,
    tmp: BufferHandle,
    qg: BufferHandle,
    q: BufferHandle,
    k: BufferHandle,
    v: BufferHandle,
    attn: BufferHandle,
    mixed: BufferHandle,
    conv: BufferHandle,
    z: BufferHandle,
    alpha: BufferHandle,
    beta: BufferHandle,
    o: BufferHandle,
    gate: BufferHandle,
    up: BufferHandle,
    act: BufferHandle,
    ids: BufferHandle,
    meta: BufferHandle,
    groups: BufferHandle,
    part: BufferHandle,
    best: BufferHandle,
    best_at: BufferHandle,
    logits: BufferHandle,
}

struct Head {
    out_norm: BufferHandle,
    output: Weight,
}

/// Multi-token-prediction block drafting the token after next.
struct Mtp {
    block: Block,
    eh_proj: Weight,
    enorm: BufferHandle,
    hnorm: BufferHandle,
    head_norm: BufferHandle,
    /// Last main hidden state of each sequence before its next MTP row.
    h: BufferHandle,
    e: BufferHandle,
    hin: BufferHandle,
    cat: BufferHandle,
    meta: BufferHandle,
    hb: u64,
}

/// Contiguous blocks on one device.
struct Stage {
    kv: Vec<(BufferHandle, BufferHandle)>,
    kv_row: usize,
    /// Staging for copies whose source and destination share a buffer.
    bounce: Option<BufferHandle>,
    table: BufferHandle,
    /// Version of the page table this device holds.
    table_at: Cell<u64>,
    snap: Option<BufferHandle>,
    snap_bytes: u64,
    half: Option<BufferHandle>,
    blocks: Vec<Block>,
    embed: Option<Weight>,
    head: Option<Head>,
    mtp: Option<Mtp>,
    s: Scratch,
    hk: HybridKernels,
    k: Kernels,
    gpu: Gpu,
}

pub struct HybridGpuModel {
    pub cfg: HybridConfig,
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
    /// Host copy of the token embeddings, for MTP rows on the last device.
    embed: Option<HostEmbed>,
    /// `(seq, step)` states to restore before the next pass.
    restore: Vec<(usize, usize)>,
}

/// Draft rows per sequence and step the recurrent state can roll back.
pub const MAX_DRAFT: usize = 1;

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
            dequantize(self.ty, &self.raw[at..at + self.row], dst).map_err(|_| {
                GpuModelError::Tensor {
                    name: "token_embd.weight".into(),
                    ty: self.ty,
                }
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

/// VRAM each device keeps free after the KV pool is sized.
const HEADROOM: u64 = 512 << 20;

struct Seq {
    pos: usize,
    pages: Vec<u32>,
    /// Position each recurrent-state snapshot slot holds.
    snaps: [Option<usize>; SNAPSHOTS],
    marks: Vec<usize>,
    /// Next position whose MTP row has not run.
    mtp_next: usize,
    last: Option<Last>,
}

/// Next token of every decoded row, and their logits when asked for.
pub struct Decoded {
    pub next: Vec<u32>,
    pub logits: Option<Vec<f32>>,
}

const SNAPSHOTS: usize = 4;
const SNAP_EVERY: usize = 2048;

#[derive(Clone, Copy)]
struct Shape {
    /// Sequence and start position when every row continues one sequence.
    prefill: Option<(u32, u32)>,
    len: u32,
    head: bool,
    maxp: u32,
    groups: u32,
    /// Also run the MTP block over the prefill rows to fill its cache.
    mtp: bool,
}

#[derive(Clone)]
struct Chunk {
    ids: Vec<u32>,
    meta: Vec<u32>,
    groups: Vec<u32>,
    embeds: Option<Vec<u8>>,
    shape: Shape,
    snap: Option<(usize, usize)>,
    /// Rollbacks of this chunk's sequences to apply first.
    restore: Vec<(usize, usize)>,
    /// Shared pages to copy before this chunk writes them.
    copies: Vec<(u32, u32)>,
}

#[derive(Clone, Copy)]
enum Loc {
    Live(usize),
    Snap(usize, usize),
}

/// A prepared decode pass.
struct Step {
    chunk: Chunk,
    runs: Vec<(usize, usize, usize)>,
    rows: Vec<(usize, u32)>,
}

/// First block of each stage, splitting block weight bytes evenly.
fn split_points(g: &GgufFile, blocks: usize, stages: usize) -> Vec<usize> {
    let bytes: Vec<u64> = (0..blocks)
        .map(|i| {
            let prefix = format!("blk.{i}.");
            g.tensors
                .iter()
                .filter(|t| t.name.starts_with(&prefix))
                .map(|t| t.size)
                .sum()
        })
        .collect();
    let total: u64 = bytes.iter().sum();
    let mut starts = vec![0];
    let mut acc = 0;
    for (i, b) in bytes.iter().enumerate() {
        if starts.len() < stages && acc >= total * starts.len() as u64 / stages as u64 {
            starts.push(i);
        }
        acc += b;
    }
    starts
}

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

impl HybridGpuModel {
    /// `seqs` independent sequences of up to `ctx` tokens each, sharing a
    /// pool of `kv` cache tokens, or all VRAM left after the weights.
    pub fn load(
        devices: &[Arc<dyn GpuDevice>],
        g: &GgufFile,
        ctx: usize,
        seqs: usize,
        kv: Option<usize>,
    ) -> Result<Self, GpuModelError> {
        let c = HybridConfig::from_gguf(g)?;
        let seqs = seqs.clamp(1, MAX_BATCH);
        let maxp = ctx.div_ceil(PAGE);
        let starts = split_points(g, c.blocks, devices.len().max(1));
        let mut stages = Vec::with_capacity(starts.len());
        for (si, &start) in starts.iter().enumerate() {
            let end = starts.get(si + 1).copied().unwrap_or(c.blocks);
            let last = si + 1 == starts.len();
            stages.push(Stage::load(
                devices[si].clone(),
                g,
                &c,
                maxp,
                seqs,
                start..end,
                si == 0,
                last,
            )?);
        }
        let kv_row = (c.kv_heads * c.head_dim * 2) as u64;
        let fit = stages
            .iter()
            .filter_map(|st| {
                let per_page = st.attention_blocks() as u64 * 2 * PAGE as u64 * kv_row;
                let b = st.gpu.device.memory_budget()?;
                let free = b.budget.saturating_sub(b.usage).saturating_sub(HEADROOM);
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
            st.alloc_kv(pages, kv_row as usize)?;
        }
        let mut model = Self {
            cfg: c,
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
            restore: Vec::new(),
            seqs: (0..seqs)
                .map(|_| Seq {
                    pos: 0,
                    pages: Vec::new(),
                    snaps: [None; SNAPSHOTS],
                    marks: Vec::new(),
                    mtp_next: 0,
                    last: None,
                })
                .collect(),
        };
        for seq in 0..seqs {
            model.reset(seq)?;
        }
        Ok(model)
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
        let Some(slot) = (0..SNAPSHOTS).find(|&i| self.seqs[donor].snaps[i] == Some(point)) else {
            return Err(GpuModelError::ContextFull(self.ctx));
        };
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
            st.snap_copy(&mut plan, Loc::Snap(donor, slot), Loc::Live(seq));
            st.snap_copy(&mut plan, Loc::Snap(donor, slot), Loc::Snap(seq, 0));
            st.gpu.submit(&plan.ops)?;
        }
        let s = &mut self.seqs[seq];
        s.pos = point;
        s.mtp_next = point;
        s.snaps[0] = Some(point);
        Ok(())
    }

    /// Keep the first `keep` tokens of `seq` if a recurrent-state snapshot
    /// allows it; returns the position the sequence now resumes from.
    pub fn rewind(&mut self, seq: usize, keep: usize) -> Result<usize, GpuModelError> {
        if keep >= self.seqs[seq].pos {
            self.shrink(seq);
            return Ok(self.seqs[seq].pos);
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
        let s = &mut self.seqs[seq];
        s.pos = 0;
        s.snaps = [None; SNAPSHOTS];
        s.mtp_next = 0;
        s.last = None;
        self.restore.retain(|r| r.0 != seq);
        self.shrink(seq);
        for st in &self.stages {
            if let Some(m) = &st.mtp {
                let hb = (self.cfg.hidden * 4) as u64;
                st.gpu
                    .device
                    .write_buffer(m.h, seq as u64 * hb, &vec![0u8; hb as usize])?;
            }
            for b in &st.blocks {
                if let Mixer::DeltaNet(n) = &b.mixer {
                    let d = &st.gpu.device;
                    d.write_buffer(
                        n.hist,
                        seq as u64 * n.hist_bytes,
                        &vec![0u8; n.hist_bytes as usize],
                    )?;
                    d.write_buffer(
                        n.state,
                        seq as u64 * n.state_bytes,
                        &vec![0u8; n.state_bytes as usize],
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Snapshot state of `seq` at these absolute positions during its next
    /// prefill, so a later prompt sharing exactly that prefix resumes there.
    pub fn set_marks(&mut self, seq: usize, marks: Vec<usize>) {
        self.seqs[seq].marks = marks;
    }

    /// Feed `tokens` to `seq` without computing logits.
    pub fn prefill(&mut self, seq: usize, tokens: &[u32]) -> Result<(), GpuModelError> {
        let start = self.seqs[seq].pos;
        if start + tokens.len() > self.ctx {
            return Err(GpuModelError::ContextFull(self.ctx));
        }
        self.grow(seq, start + tokens.len())?;
        let marks = self.seqs[seq].marks.clone();
        let mut chunks = Vec::new();
        let size = tokens.len().div_ceil(4).clamp(256, CHUNK);
        let mut at = 0;
        while at < tokens.len() {
            let mut end = (at + size).min(tokens.len());
            let every = (start + at) / SNAP_EVERY * SNAP_EVERY + SNAP_EVERY - start;
            if let Some(m) = marks
                .iter()
                .filter_map(|m| m.checked_sub(start))
                .chain([every])
                .filter(|&m| m > at && m < end)
                .min()
            {
                end = m;
            }
            let pos0 = (start + at) as u32;
            let snaps = &self.seqs[seq].snaps;
            let cut = end == tokens.len() || (start + end).is_multiple_of(SNAP_EVERY);
            let snap = (cut || marks.contains(&(start + end))).then(|| {
                (0..SNAPSHOTS)
                    .min_by_key(|&i| snaps[i].map(|p| (marks.contains(&p), p)))
                    .unwrap_or(0)
            });
            let ids = tokens[at..end].to_vec();
            let embeds = match &self.embed {
                Some(e) => Some(e.rows(&ids)?),
                None => None,
            };
            chunks.push(Chunk {
                meta: (pos0..pos0 + (end - at) as u32)
                    .flat_map(|p| [p, seq as u32])
                    .collect(),
                groups: vec![0, (end - at) as u32],
                shape: Shape {
                    prefill: Some((seq as u32, pos0)),
                    len: (start + end) as u32,
                    head: false,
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
            if let Some(slot) = snap {
                self.seqs[seq].snaps[slot] = Some(start + end);
            }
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
        let step = self.prepare(rows)?;
        let n = rows.len();
        self.run(vec![step.chunk.clone()])?;
        self.complete(&step);
        self.outputs(n, logits)
    }

    /// Decode two disjoint groups of one-row sequences in turn, so the
    /// second device runs one group while the first runs the other.
    /// `next` takes a group's output and returns its next rows, empty to
    /// stop that group; a group also stops when the KV pool runs out.
    pub fn pipeline(
        &mut self,
        mut groups: [Vec<(usize, u32)>; 2],
        logits: bool,
        mut next: impl FnMut(usize, &[(usize, u32)], Decoded) -> Vec<(usize, u32)>,
    ) -> Result<(), GpuModelError> {
        if self.stages.len() != 2 {
            let mut g = 0;
            while groups.iter().any(|r| !r.is_empty()) {
                if !groups[g].is_empty() {
                    let rows = mem::take(&mut groups[g]);
                    let out = match self.decode(&rows, logits) {
                        Err(GpuModelError::KvFull) => return Ok(()),
                        r => r?,
                    };
                    groups[g] = next(g, &rows, out);
                    if self.has_draft() && !groups[g].is_empty() {
                        self.draft(&groups[g], false)?;
                    }
                }
                g = 1 - g;
            }
            return Ok(());
        }
        let h = self.cfg.hidden;
        let mut on0: Option<(usize, Step, Submission)> = None;
        let g = usize::from(groups[0].is_empty());
        if !groups[g].is_empty() {
            on0 = self.begin(&groups[g])?.map(|(st, sub)| (g, st, sub));
            groups[g].clear();
        }
        while let Some((g, step, sub)) = on0.take() {
            sub.wait(Duration::MAX)?;
            let n = step.rows.len();
            let first = &self.stages[0];
            let x = first
                .gpu
                .device
                .read_buffer(first.s.x, 0, (n * h * 4) as u64)?;
            let sub1 = self.submit_stage(1, &step.chunk, Some(&x))?;
            let other = 1 - g;
            if !groups[other].is_empty() {
                on0 = self
                    .begin(&groups[other])?
                    .map(|(st, sub)| (other, st, sub));
                groups[other].clear();
            }
            sub1.wait(Duration::MAX)?;
            self.complete(&step);
            let out = self.outputs(n, logits)?;
            groups[g] = next(g, &step.rows, out);
            if self.has_draft() && !groups[g].is_empty() {
                self.draft(&groups[g], false)?;
            }
            if on0.is_none() && !groups[g].is_empty() {
                on0 = self.begin(&groups[g])?.map(|(st, sub)| (g, st, sub));
                groups[g].clear();
            }
        }
        Ok(())
    }

    fn begin(
        &mut self,
        rows: &[(usize, u32)],
    ) -> Result<Option<(Step, Submission)>, GpuModelError> {
        let step = match self.prepare(rows) {
            Err(GpuModelError::KvFull) => return Ok(None),
            r => r?,
        };
        let sub = self.submit_stage(0, &step.chunk, None)?;
        Ok(Some((step, sub)))
    }

    fn take_restore(&mut self, seqs: &[usize]) -> Vec<(usize, usize)> {
        let (mine, rest) = mem::take(&mut self.restore)
            .into_iter()
            .partition(|r| seqs.contains(&r.0));
        self.restore = rest;
        mine
    }

    fn prepare(&mut self, rows: &[(usize, u32)]) -> Result<Step, GpuModelError> {
        assert!(!rows.is_empty() && rows.len() <= MAX_ROWS);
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
        let mut groups = Vec::with_capacity(runs.len() * 2);
        for &(s, first, m) in &runs {
            let pos = self.seqs[s].pos;
            for k in 0..m {
                meta.extend([(pos + k) as u32, s as u32]);
            }
            groups.extend([first as u32, m as u32]);
        }
        let len = runs.iter().map(|&(s, _, m)| self.seqs[s].pos + m).max();
        self.upload_table()?;
        let seqs: Vec<usize> = runs.iter().map(|r| r.0).collect();
        let restore = self.take_restore(&seqs);
        Ok(Step {
            chunk: Chunk {
                ids: rows.iter().map(|&(_, t)| t).collect(),
                meta,
                groups,
                embeds: None,
                shape: Shape {
                    prefill: None,
                    len: len.unwrap_or(1) as u32,
                    head: true,
                    maxp: self.maxp as u32,
                    groups: runs.len() as u32,
                    mtp: false,
                },
                snap: None,
                restore,
                copies: mem::take(&mut self.cow),
            },
            runs,
            rows: rows.to_vec(),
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

    fn outputs(&self, n: usize, logits: bool) -> Result<Decoded, GpuModelError> {
        let last = self.last();
        let next = last.gpu.argmax_rows(last.s.best, last.s.best_at, n)?;
        let logits = if logits {
            Some(last.gpu.read_f32(last.s.logits, n * self.cfg.vocab)?)
        } else {
            None
        };
        Ok(Decoded { next, logits })
    }

    /// Queue `ch` on stage `si`, fed `x` from the stage before it.
    fn submit_stage(
        &self,
        si: usize,
        ch: &Chunk,
        x: Option<&[u8]>,
    ) -> Result<Submission, GpuModelError> {
        let st = &self.stages[si];
        self.sync_table(st)?;
        let d = &st.gpu.device;
        match x {
            Some(x) => d.write_buffer(st.s.x, 0, x)?,
            None => d.write_buffer(st.s.ids, 0, &bytes(&ch.ids))?,
        }
        d.write_buffer(st.s.meta, 0, &bytes(&ch.meta))?;
        d.write_buffer(st.s.groups, 0, &bytes(&ch.groups))?;
        if let (Some(m), Some(e)) = (&st.mtp, &ch.embeds) {
            d.write_buffer(m.e, 0, e)?;
        }
        let mut plan = Plan::new(&st.k, ch.ids.len() as u32);
        plan.half = st.half;
        st.copy_pages(&mut plan, &ch.copies);
        for &(seq, step) in &ch.restore {
            st.roll_back(&mut plan, seq, step);
        }
        st.plan(&mut plan, &self.cfg, ch.shape);
        if let Some((seq, slot)) = ch.snap {
            st.snap_copy(&mut plan, Loc::Live(seq), Loc::Snap(seq, slot));
        }
        Ok(st.gpu.submit_async(&plan.ops)?)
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
            self.restore.push((seq, kept - 1));
        }
    }

    /// Run the MTP block over each `(seq, next)`, where `next` was just
    /// chosen from that sequence's last decode, and draft the token after
    /// it when `head`; without it only the block's cache keeps up.
    pub fn draft(
        &mut self,
        rows: &[(usize, u32)],
        head: bool,
    ) -> Result<Vec<Option<u32>>, GpuModelError> {
        let none = vec![None; rows.len()];
        if self.embed.is_none() || rows.is_empty() {
            return Ok(none);
        }
        let h = self.cfg.hidden;
        let hb = (h * 4) as u64;
        let mut tokens = Vec::new();
        let mut meta = Vec::new();
        let mut copies = Vec::new();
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
                let row = tokens.len();
                tokens.push(if j < big_p {
                    last.tokens[j - last.pos]
                } else {
                    next
                });
                meta.extend([j as u32, seq as u32]);
                copies.push(if j > last.pos {
                    (None, last.row + j - 1 - last.pos, row)
                } else {
                    (Some(seq), 0, row)
                });
            }
            if big_p > last.pos {
                keep_h.push((seq, last.row + big_p - 1 - last.pos));
            }
            ends.push(Some(tokens.len() - 1));
        }
        let n = tokens.len();
        if n == 0 {
            return Ok(none);
        }
        let embeds = self
            .embed
            .as_ref()
            .map(|e| e.rows(&tokens))
            .transpose()?
            .unwrap_or_default();
        let len = meta.chunks(2).map(|m| m[0] + 1).max().unwrap_or(1);
        self.upload_table()?;
        let maxp = self.maxp as u32;
        let cfg = &self.cfg;
        let st = &self.stages[self.stages.len() - 1];
        let Some(m) = &st.mtp else {
            return Ok(none);
        };
        self.sync_table(st)?;
        st.gpu.device.write_buffer(m.e, 0, &embeds)?;
        st.gpu.device.write_buffer(m.meta, 0, &bytes(&meta))?;
        let mut plan = Plan::new(&st.k, n as u32);
        plan.half = st.half;
        for (saved, from, to) in copies {
            match saved {
                Some(seq) => plan.copy_to(m.h, seq as u64 * hb, m.hin, to as u64 * hb, hb),
                None => plan.copy_to(st.s.normed, from as u64 * hb, m.hin, to as u64 * hb, hb),
            }
        }
        for (seq, from) in keep_h {
            plan.copy_to(st.s.normed, from as u64 * hb, m.h, seq as u64 * hb, hb);
        }
        st.mtp_block(
            &mut plan,
            cfg,
            Shape {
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
        let next = if head {
            st.gpu.argmax_rows(st.s.best, st.s.best_at, n)?
        } else {
            vec![0; n]
        };
        for (&(seq, _), end) in rows.iter().zip(&ends) {
            if end.is_some() {
                let s = &mut self.seqs[seq];
                s.mtp_next = s.pos + 1;
            }
        }
        Ok(ends
            .into_iter()
            .map(|e| e.filter(|_| head).map(|e| next[e]))
            .collect())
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
        let Some((last, head)) = tokens.split_last() else {
            return Ok(Vec::new());
        };
        self.prefill(0, head)?;
        Ok(self.decode(&[(0, *last)], true)?.logits.unwrap_or_default())
    }

    fn last(&self) -> &Stage {
        &self.stages[self.stages.len() - 1]
    }

    fn run(&mut self, chunks: Vec<Chunk>) -> Result<(), GpuModelError> {
        let h = self.cfg.hidden;
        self.upload_table()?;
        let mut pending: Vec<Option<Submission>> = self.stages.iter().map(|_| None).collect();
        let finish = |sub: &mut Option<Submission>| -> Result<(), GpuModelError> {
            if let Some(s) = sub.take() {
                s.wait(Duration::MAX)?;
            }
            Ok(())
        };
        for ch in &chunks {
            let n = ch.ids.len();
            for si in 0..self.stages.len() {
                let x = if si == 0 {
                    None
                } else {
                    finish(&mut pending[si - 1])?;
                    let prev = &self.stages[si - 1];
                    Some(
                        prev.gpu
                            .device
                            .read_buffer(prev.s.x, 0, (n * h * 4) as u64)?,
                    )
                };
                finish(&mut pending[si])?;
                pending[si] = Some(self.submit_stage(si, ch, x.as_deref())?);
            }
        }
        for sub in &mut pending {
            finish(sub)?;
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn load_block(
    gpu: &mut Gpu,
    g: &GgufFile,
    c: &HybridConfig,
    i: usize,
    attention: bool,
    kv: &mut usize,
    seqs: usize,
) -> Result<Block, GpuModelError> {
    let name = |n: &str| format!("blk.{i}.{n}");
    let channels = 2 * c.k_heads * c.k_dim + c.v_heads * c.v_dim;
    let mixer = if attention {
        *kv += 1;
        Mixer::Attention(Attention {
            q: gpu.upload(g, &name("attn_q.weight"))?,
            k: gpu.upload(g, &name("attn_k.weight"))?,
            v: gpu.upload(g, &name("attn_v.weight"))?,
            o: gpu.upload(g, &name("attn_output.weight"))?,
            q_norm: gpu.upload_f32(g, &name("attn_q_norm.weight"))?,
            k_norm: gpu.upload_f32(g, &name("attn_k_norm.weight"))?,
            kv: *kv - 1,
        })
    } else {
        let hist_bytes = (c.conv_kernel - 1) * channels * 4;
        let state_bytes = c.v_heads * c.k_dim * c.v_dim * 4;
        Mixer::DeltaNet(DeltaNet {
            qkv: gpu.upload(g, &name("attn_qkv.weight"))?,
            z: gpu.upload(g, &name("attn_gate.weight"))?,
            alpha: gpu.upload(g, &name("ssm_alpha.weight"))?,
            beta: gpu.upload(g, &name("ssm_beta.weight"))?,
            out: gpu.upload(g, &name("ssm_out.weight"))?,
            a: gpu.upload_f32(g, &name("ssm_a"))?,
            dt: gpu.upload_f32(g, &name("ssm_dt.bias"))?,
            conv: gpu.upload_f32(g, &name("ssm_conv1d.weight"))?,
            norm: gpu.upload_f32(g, &name("ssm_norm.weight"))?,
            hist: gpu.buffer(seqs * hist_bytes)?,
            state: gpu.buffer(seqs * state_bytes)?,
            spec_hist: gpu.buffer(seqs * MAX_DRAFT * hist_bytes)?,
            spec_state: gpu.buffer(seqs * MAX_DRAFT * state_bytes)?,
            hist_bytes: hist_bytes as u64,
            state_bytes: state_bytes as u64,
        })
    };
    Ok(Block {
        attn_norm: gpu.upload_f32(g, &name("attn_norm.weight"))?,
        post_norm: gpu.upload_f32(g, &name("post_attention_norm.weight"))?,
        mixer,
        gate: gpu.upload(g, &name("ffn_gate.weight"))?,
        up: gpu.upload(g, &name("ffn_up.weight"))?,
        down: gpu.upload(g, &name("ffn_down.weight"))?,
    })
}

impl Stage {
    #[allow(clippy::too_many_arguments)]
    fn load(
        device: Arc<dyn GpuDevice>,
        g: &GgufFile,
        c: &HybridConfig,
        maxp: usize,
        seqs: usize,
        range: Range<usize>,
        first: bool,
        last: bool,
    ) -> Result<Self, GpuModelError> {
        let mut gpu = Gpu::new(device);
        let k = Kernels::new(&mut gpu, c.head_dim)?;
        let hk = HybridKernels::new(&mut gpu, &k)?;
        let (kd, vd) = (c.k_heads * c.k_dim, c.v_heads * c.v_dim);
        let channels = 2 * kd + vd;
        let mut blocks = Vec::with_capacity(range.len());
        let mut kv = 0;
        for i in range {
            blocks.push(load_block(
                &mut gpu,
                g,
                c,
                i,
                c.is_attention(i),
                &mut kv,
                seqs,
            )?);
        }
        let embed = if first {
            Some(gpu.upload(g, "token_embd.weight")?)
        } else {
            None
        };
        let head = if last {
            let output = match g.tensor("output.weight") {
                Some(_) => gpu.upload(g, "output.weight")?,
                None => match embed {
                    Some(e) => e,
                    None => gpu.upload(g, "token_embd.weight")?,
                },
            };
            Some(Head {
                out_norm: gpu.upload_f32(g, "output_norm.weight")?,
                output,
            })
        } else {
            None
        };
        let qd = c.heads * c.head_dim;
        let kvd = c.kv_heads * c.head_dim;
        let rows = |n: usize| n * 4 * CHUNK;
        let nextn = format!("blk.{}.nextn.eh_proj.weight", c.blocks);
        let mtp = match (last, g.tensor(&nextn)) {
            (true, Some(_)) => {
                let name = |n: &str| format!("blk.{}.nextn.{n}.weight", c.blocks);
                let block = load_block(&mut gpu, g, c, c.blocks, true, &mut kv, seqs)?;
                let head_norm = match g.tensor(&name("shared_head_norm")) {
                    Some(_) => gpu.upload_f32(g, &name("shared_head_norm"))?,
                    None => gpu.upload_f32(g, "output_norm.weight")?,
                };
                Some(Mtp {
                    block,
                    eh_proj: gpu.upload(g, &name("eh_proj"))?,
                    enorm: gpu.upload_f32(g, &name("enorm"))?,
                    hnorm: gpu.upload_f32(g, &name("hnorm"))?,
                    head_norm,
                    h: gpu.buffer(seqs * c.hidden * 4)?,
                    e: gpu.buffer(rows(c.hidden))?,
                    hin: gpu.buffer(rows(c.hidden))?,
                    cat: gpu.buffer(rows(2 * c.hidden))?,
                    meta: gpu.buffer(MAX_ROWS * 2 * 4)?,
                    hb: (c.hidden * 4) as u64,
                })
            }
            _ => None,
        };
        let s = Scratch {
            x: gpu.buffer(rows(c.hidden))?,
            normed: gpu.buffer(rows(c.hidden))?,
            tmp: gpu.buffer(rows(c.hidden))?,
            qg: gpu.buffer(rows(2 * qd))?,
            q: gpu.buffer(rows(qd))?,
            k: gpu.buffer(rows(kvd))?,
            v: gpu.buffer(rows(kvd))?,
            attn: gpu.buffer(rows(qd))?,
            mixed: gpu.buffer(rows(channels))?,
            conv: gpu.buffer(rows(channels))?,
            z: gpu.buffer(rows(vd))?,
            alpha: gpu.buffer(rows(c.v_heads))?,
            beta: gpu.buffer(rows(c.v_heads))?,
            o: gpu.buffer(rows(vd))?,
            gate: gpu.buffer(rows(c.ffn))?,
            up: gpu.buffer(rows(c.ffn))?,
            act: gpu.buffer(rows(c.ffn))?,
            ids: gpu.buffer(rows(1))?,
            meta: gpu.buffer(rows(2))?,
            groups: gpu.buffer(MAX_ROWS * 2 * 4)?,
            part: gpu.buffer(MAX_ROWS * c.heads * MAX_SPLITS as usize * (c.head_dim + 2) * 4)?,
            best: gpu.buffer(MAX_ROWS * ARGMAX_GROUPS as usize * 4)?,
            best_at: gpu.buffer(MAX_ROWS * ARGMAX_GROUPS as usize * 4)?,
            logits: gpu.buffer(MAX_ROWS * c.vocab * 4)?,
        };
        let half = match gpu.cols {
            0 => None,
            cols => Some(gpu.buffer(CHUNK * cols * 2)?),
        };
        let snap_bytes: u64 = blocks
            .iter()
            .filter(|b| matches!(b.mixer, Mixer::DeltaNet(_)))
            .map(|_| (((c.conv_kernel - 1) * channels + c.v_heads * c.k_dim * c.v_dim) * 4) as u64)
            .sum::<u64>()
            + if mtp.is_some() {
                (c.hidden * 4) as u64
            } else {
                0
            };
        let snap = match snap_bytes {
            0 => None,
            bytes => Some(gpu.buffer(bytes as usize * SNAPSHOTS * seqs)?),
        };
        Ok(Self {
            kv: Vec::new(),
            kv_row: 0,
            bounce: None,
            table: gpu.buffer(seqs * maxp * 4)?,
            table_at: Cell::new(0),
            snap,
            snap_bytes,
            half,
            blocks,
            embed,
            head,
            mtp,
            s,
            hk,
            k,
            gpu,
        })
    }

    fn attention_blocks(&self) -> usize {
        self.blocks
            .iter()
            .filter(|b| matches!(b.mixer, Mixer::Attention(_)))
            .count()
            + usize::from(self.mtp.is_some())
    }

    /// Put back `seq`'s recurrent state as it was after draft step `step`.
    fn roll_back(&self, p: &mut Plan<'_>, seq: usize, step: usize) {
        for b in &self.blocks {
            if let Mixer::DeltaNet(n) = &b.mixer {
                let at = (seq * MAX_DRAFT + step) as u64;
                p.copy_to(
                    n.spec_hist,
                    at * n.hist_bytes,
                    n.hist,
                    seq as u64 * n.hist_bytes,
                    n.hist_bytes,
                );
                p.copy_to(
                    n.spec_state,
                    at * n.state_bytes,
                    n.state,
                    seq as u64 * n.state_bytes,
                    n.state_bytes,
                );
            }
        }
    }

    /// MTP block over `p.n` rows whose embeddings and hidden inputs are
    /// already in `e` and `hin`.
    fn mtp_block(&self, p: &mut Plan<'_>, c: &HybridConfig, shape: Shape, meta: BufferHandle) {
        let Some(m) = &self.mtp else { return };
        let Mixer::Attention(a) = &m.block.mixer else {
            return;
        };
        let (s, n) = (&self.s, p.n);
        let h = c.hidden as u32;
        let eps = c.norm_eps;
        p.launch(
            self.hk.mtp_concat,
            &[m.e, m.hin, m.enorm, m.hnorm, m.cat],
            vec![Scalar::U32(h), Scalar::F32(eps)],
            [n, 1, 1],
        );
        p.matmul(m.eh_proj, m.cat, s.x, h, 2 * h);
        p.rms(s.x, m.block.attn_norm, s.normed, h, n, eps);
        self.attention(p, a, c, shape, meta);
        p.add_rms(s.x, s.tmp, m.block.post_norm, s.normed, h, eps);
        let ffn = c.ffn as u32;
        p.matmuls(
            &[(m.block.gate, s.gate, ffn), (m.block.up, s.up, ffn)],
            s.normed,
            h,
        );
        p.down(m.block.down, [s.gate, s.up, s.act], s.tmp, h, ffn);
        p.add(s.x, s.tmp, n * h);
        if let (Some(head), true) = (&self.head, shape.head) {
            let vocab = c.vocab as u32;
            p.rms(s.x, m.head_norm, s.normed, h, n, eps);
            p.matmul(head.output, s.normed, s.logits, vocab, h);
            p.argmax(s.logits, s.best, s.best_at, vocab, n);
        }
    }

    fn alloc_kv(&mut self, pages: usize, kv_row: usize) -> Result<(), GpuError> {
        self.kv_row = kv_row;
        let state = self
            .blocks
            .iter()
            .filter_map(|b| match &b.mixer {
                Mixer::DeltaNet(n) => Some(n.state_bytes.max(n.hist_bytes) as usize),
                Mixer::Attention(_) => None,
            })
            .max()
            .unwrap_or(0);
        let hb = self.mtp.as_ref().map_or(0, |m| m.hb as usize);
        self.bounce = Some(self.gpu.buffer((PAGE * kv_row).max(state).max(hb))?);
        for _ in 0..self.attention_blocks() {
            let keys = self.gpu.buffer(pages * PAGE * kv_row)?;
            let values = self.gpu.buffer(pages * PAGE * kv_row)?;
            self.kv.push((keys, values));
        }
        Ok(())
    }

    /// Copy every delta-net block's conv history and state, and the MTP
    /// hidden input, from one place to another.
    fn snap_copy(&self, p: &mut Plan<'_>, from: Loc, to: Loc) {
        let Some(snap) = self.snap else { return };
        let mut at = 0u64;
        let mut copy = |live: BufferHandle, len: u64, at: u64| {
            let place = |l: Loc| match l {
                Loc::Live(seq) => (live, seq as u64 * len),
                Loc::Snap(seq, slot) => {
                    (snap, (seq * SNAPSHOTS + slot) as u64 * self.snap_bytes + at)
                }
            };
            let ((sb, so), (db, dofs)) = (place(from), place(to));
            match self.bounce.filter(|_| sb == db) {
                Some(b) => {
                    p.copy_to(sb, so, b, 0, len);
                    p.copy_to(b, 0, db, dofs, len);
                }
                None => p.copy_to(sb, so, db, dofs, len),
            }
        };
        for b in &self.blocks {
            if let Mixer::DeltaNet(n) = &b.mixer {
                for (buf, len) in [(n.hist, n.hist_bytes), (n.state, n.state_bytes)] {
                    copy(buf, len, at);
                    at += len;
                }
            }
        }
        if let Some(m) = &self.mtp {
            copy(m.h, m.hb, at);
        }
    }

    fn copy_pages(&self, p: &mut Plan<'_>, pages: &[(u32, u32)]) {
        let bytes = (PAGE * self.kv_row) as u64;
        for &(from, to) in pages {
            let Some(b) = self.bounce else { return };
            for &(keys, values) in &self.kv {
                for buf in [keys, values] {
                    p.copy_to(buf, u64::from(from) * bytes, b, 0, bytes);
                    p.copy_to(b, 0, buf, u64::from(to) * bytes, bytes);
                }
            }
        }
    }

    fn plan(&self, p: &mut Plan<'_>, c: &HybridConfig, shape: Shape) {
        let (s, n) = (&self.s, p.n);
        let h = c.hidden as u32;
        let eps = c.norm_eps;
        if let Some(embed) = self.embed {
            p.embed(embed, s.ids, s.x, h);
        }
        p.rms(s.x, self.blocks[0].attn_norm, s.normed, h, n, eps);
        for (li, b) in self.blocks.iter().enumerate() {
            match &b.mixer {
                Mixer::Attention(a) => self.attention(p, a, c, shape, s.meta),
                Mixer::DeltaNet(d) => self.delta_net(p, d, c, shape),
            }
            p.add_rms(s.x, s.tmp, b.post_norm, s.normed, h, eps);
            let ffn = c.ffn as u32;
            p.matmuls(&[(b.gate, s.gate, ffn), (b.up, s.up, ffn)], s.normed, h);
            p.down(b.down, [s.gate, s.up, s.act], s.tmp, h, ffn);
            match self.blocks.get(li + 1) {
                Some(next) => p.add_rms(s.x, s.tmp, next.attn_norm, s.normed, h, eps),
                None => p.add(s.x, s.tmp, n * h),
            }
        }
        if let (Some(head), true) = (&self.head, shape.head) {
            let vocab = c.vocab as u32;
            p.rms(s.x, head.out_norm, s.normed, h, n, eps);
            p.matmul(head.output, s.normed, s.logits, vocab, h);
            p.argmax(s.logits, s.best, s.best_at, vocab, n);
        }
        if let (Some(head), Some(m), true, Some((seq, _))) =
            (&self.head, &self.mtp, shape.mtp, shape.prefill)
        {
            let hb = u64::from(h) * 4;
            let seq = u64::from(seq);
            p.rms(s.x, head.out_norm, s.normed, h, n, eps);
            p.copy_to(m.h, seq * hb, m.hin, 0, hb);
            if n > 1 {
                p.copy_to(s.normed, 0, m.hin, hb, u64::from(n - 1) * hb);
            }
            p.copy_to(s.normed, u64::from(n - 1) * hb, m.h, seq * hb, hb);
            self.mtp_block(
                p,
                c,
                Shape {
                    head: false,
                    ..shape
                },
                s.meta,
            );
        }
    }

    fn attention(
        &self,
        p: &mut Plan<'_>,
        a: &Attention,
        c: &HybridConfig,
        shape: Shape,
        meta: BufferHandle,
    ) {
        let (s, n, hk) = (&self.s, p.n, &self.hk);
        let (keys, values) = self.kv[a.kv];
        let h = c.hidden as u32;
        let d = c.head_dim as u32;
        let (qd, kvd) = (
            (c.heads * c.head_dim) as u32,
            (c.kv_heads * c.head_dim) as u32,
        );
        p.matmuls(
            &[(a.q, s.qg, 2 * qd), (a.k, s.k, kvd), (a.v, s.v, kvd)],
            s.normed,
            h,
        );
        p.launch(
            hk.split,
            &[s.qg, s.q, a.q_norm, s.k, a.k_norm, meta],
            vec![
                Scalar::U32(d),
                Scalar::U32(c.heads as u32),
                Scalar::U32(c.kv_heads as u32),
                Scalar::U32(c.rope_dims as u32),
                Scalar::F32(c.rope_base),
                Scalar::F32(c.norm_eps),
            ],
            [n * (c.heads + c.kv_heads) as u32, 1, 1],
        );
        p.launch(
            p.k.store_kv,
            &[s.k, s.v, keys, values, meta, self.table],
            vec![
                Scalar::U32(n * kvd),
                Scalar::U32(kvd),
                Scalar::U32(shape.maxp),
            ],
            flat(n * kvd),
        );
        let (seq, pos) = shape.prefill.unwrap_or((0, 0));
        attention(
            p,
            s.q,
            keys,
            values,
            s.attn,
            s.part,
            meta,
            self.table,
            AttnShape {
                pos,
                toff: seq * shape.maxp,
                maxp: shape.maxp,
                batch: shape.prefill.is_none(),
                heads: c.heads as u32,
                kv_heads: c.kv_heads as u32,
                d,
                group: (c.heads / c.kv_heads) as u32,
                kv_stride: kvd,
                scale: 1.0 / (c.head_dim as f32).sqrt(),
                len: shape.len,
            },
        );
        p.launch(
            hk.sigmoid_gate,
            &[s.attn, s.qg],
            vec![Scalar::U32(n * qd), Scalar::U32(d)],
            flat(n * qd),
        );
        p.matmul(a.o, s.attn, s.tmp, h, qd);
    }

    fn delta_net(&self, p: &mut Plan<'_>, d: &DeltaNet, c: &HybridConfig, shape: Shape) {
        let (s, n, hk) = (&self.s, p.n, &self.hk);
        let groups = shape.groups;
        let h = c.hidden as u32;
        let (kd, vd) = ((c.k_heads * c.k_dim) as u32, (c.v_heads * c.v_dim) as u32);
        let channels = 2 * kd + vd;
        let vh = c.v_heads as u32;
        p.matmuls(&[(d.qkv, s.mixed, channels), (d.z, s.z, vd)], s.normed, h);
        p.matmuls(&[(d.alpha, s.alpha, vh), (d.beta, s.beta, vh)], s.normed, h);
        p.launch(
            hk.conv,
            &[
                s.mixed,
                d.conv,
                d.hist,
                s.conv,
                s.meta,
                s.groups,
                d.spec_hist,
            ],
            vec![Scalar::U32(channels), Scalar::U32(MAX_DRAFT as u32)],
            [channels.div_ceil(256), groups, 1],
        );
        for (offset, scale) in [(0, 1.0 / (c.k_dim as f32).sqrt()), (kd, 1.0)] {
            p.launch(
                hk.l2,
                &[s.conv],
                vec![
                    Scalar::U32(c.k_dim as u32),
                    Scalar::U32(c.k_heads as u32),
                    Scalar::U32(channels),
                    Scalar::U32(offset),
                    Scalar::F32(scale),
                    Scalar::F32(c.norm_eps),
                ],
                [n * c.k_heads as u32, 1, 1],
            );
        }
        p.launch(
            hk.gates,
            &[s.alpha, s.beta, d.dt, d.a],
            vec![Scalar::U32(n * vh), Scalar::U32(vh)],
            flat(n * vh),
        );
        p.launch(
            hk.delta,
            &[
                s.conv,
                s.alpha,
                s.beta,
                d.state,
                s.o,
                s.meta,
                s.groups,
                d.spec_state,
            ],
            vec![
                Scalar::U32(MAX_DRAFT as u32),
                Scalar::U32(c.k_heads as u32),
                Scalar::U32(vh),
                Scalar::U32(channels),
            ],
            [vh, groups, 1],
        );
        p.launch(
            hk.gated_rms,
            &[s.o, s.z, d.norm],
            vec![Scalar::U32(c.v_dim as u32), Scalar::F32(c.norm_eps)],
            [n * vh, 1, 1],
        );
        p.matmul(d.out, s.o, s.tmp, h, vd);
    }
}
