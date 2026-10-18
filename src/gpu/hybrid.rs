use std::ops::Range;
use std::sync::Arc;
use std::time::Duration;

use zengpu_hal::{BufferHandle, GpuDevice, GpuError, PipelineHandle, Scalar, Submission};

use super::GpuModelError;
use super::dense::{AttnShape, CHUNK, MAX_SPLITS, PAGE, attention};
use super::kernels;
use super::plan::{ARGMAX_GROUPS, Gpu, Kernels, MAX_BATCH, Plan, Weight, flat};
use crate::gguf::GgufFile;
use crate::model::HybridConfig;

struct HybridKernels {
    conv: PipelineHandle,
    l2: PipelineHandle,
    gates: PipelineHandle,
    gated_rms: PipelineHandle,
    split: PipelineHandle,
    sigmoid_gate: PipelineHandle,
    delta: PipelineHandle,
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
    part: BufferHandle,
    best: BufferHandle,
    best_at: BufferHandle,
    logits: BufferHandle,
}

struct Head {
    out_norm: BufferHandle,
    output: Weight,
}

/// Contiguous blocks on one device.
struct Stage {
    kv: Vec<(BufferHandle, BufferHandle)>,
    table: BufferHandle,
    snap: Option<BufferHandle>,
    snap_bytes: u64,
    dequant: Option<BufferHandle>,
    blocks: Vec<Block>,
    embed: Option<Weight>,
    head: Option<Head>,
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
    pages: usize,
    maxp: usize,
    table_dirty: bool,
}

/// VRAM each device keeps free after the KV pool is sized.
const HEADROOM: u64 = 512 << 20;

struct Seq {
    pos: usize,
    pages: Vec<u32>,
    /// Position each recurrent-state snapshot slot holds.
    snaps: [Option<usize>; SNAPSHOTS],
    marks: Vec<usize>,
}

/// Next token of every decoded row, and their logits when asked for.
pub struct Decoded {
    pub next: Vec<u32>,
    pub logits: Option<Vec<f32>>,
}

const SNAPSHOTS: usize = 4;

#[derive(Clone, Copy)]
struct Shape {
    /// Sequence and start position when every row continues one sequence.
    prefill: Option<(u32, u32)>,
    len: u32,
    head: bool,
    maxp: u32,
}

struct Chunk {
    ids: Vec<u32>,
    meta: Vec<u32>,
    shape: Shape,
    snap: Option<(usize, usize)>,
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
            pages,
            maxp,
            table_dirty: true,
            seqs: (0..seqs)
                .map(|_| Seq {
                    pos: 0,
                    pages: Vec::new(),
                    snaps: [None; SNAPSHOTS],
                    marks: Vec::new(),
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

    fn grow(&mut self, seq: usize, tokens: usize) -> Result<(), GpuModelError> {
        let s = &mut self.seqs[seq];
        while s.pages.len() * PAGE < tokens {
            let page = self.pool.pop().ok_or(GpuModelError::KvFull)?;
            s.pages.push(page);
            self.table_dirty = true;
        }
        Ok(())
    }

    fn shrink(&mut self, seq: usize) {
        let s = &mut self.seqs[seq];
        let keep = s.pos.div_ceil(PAGE);
        if s.pages.len() > keep {
            self.pool.extend(s.pages.drain(keep..));
            self.table_dirty = true;
        }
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
                self.shrink(seq);
                for st in &self.stages {
                    let mut plan = Plan::new(&st.k, 1);
                    st.snapshot(&mut plan, seq, slot, true);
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
        self.shrink(seq);
        for st in &self.stages {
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
        let mut at = 0;
        while at < tokens.len() {
            let mut end = (at + CHUNK).min(tokens.len());
            if let Some(m) = marks
                .iter()
                .filter_map(|m| m.checked_sub(start))
                .filter(|&m| m > at && m < end)
                .min()
            {
                end = m;
            }
            let pos0 = (start + at) as u32;
            let snaps = &self.seqs[seq].snaps;
            let slot = (0..SNAPSHOTS)
                .min_by_key(|&i| snaps[i].map_or(0, |p| p + 1))
                .unwrap_or(0);
            chunks.push(Chunk {
                ids: tokens[at..end].to_vec(),
                meta: (pos0..pos0 + (end - at) as u32)
                    .flat_map(|p| [p, seq as u32])
                    .collect(),
                shape: Shape {
                    prefill: Some((seq as u32, pos0)),
                    len: (start + end) as u32,
                    head: false,
                    maxp: self.maxp as u32,
                },
                snap: Some((seq, slot)),
            });
            self.seqs[seq].snaps[slot] = Some(start + end);
            at = end;
        }
        self.run(chunks)?;
        self.seqs[seq].pos += tokens.len();
        Ok(())
    }

    /// One token for each `(seq, token)` row in a single forward pass.
    pub fn decode(
        &mut self,
        rows: &[(usize, u32)],
        logits: bool,
    ) -> Result<Decoded, GpuModelError> {
        assert!(!rows.is_empty() && rows.len() <= MAX_BATCH);
        if rows.iter().any(|&(s, _)| self.seqs[s].pos >= self.ctx) {
            return Err(GpuModelError::ContextFull(self.ctx));
        }
        for &(s, _) in rows {
            self.grow(s, self.seqs[s].pos + 1)?;
        }
        let len = rows.iter().map(|&(s, _)| self.seqs[s].pos + 1).max();
        self.run(vec![Chunk {
            ids: rows.iter().map(|&(_, t)| t).collect(),
            meta: rows
                .iter()
                .flat_map(|&(s, _)| [self.seqs[s].pos as u32, s as u32])
                .collect(),
            shape: Shape {
                prefill: None,
                len: len.unwrap_or(1) as u32,
                head: true,
                maxp: self.maxp as u32,
            },
            snap: None,
        }])?;
        for &(s, _) in rows {
            self.seqs[s].pos += 1;
        }
        let last = self.last();
        let next = last
            .gpu
            .argmax_rows(last.s.best, last.s.best_at, rows.len())?;
        let logits = if logits {
            Some(
                last.gpu
                    .read_f32(last.s.logits, rows.len() * self.cfg.vocab)?,
            )
        } else {
            None
        };
        Ok(Decoded { next, logits })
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
        if self.table_dirty {
            let mut table = vec![0u32; self.seqs.len() * self.maxp];
            for (i, s) in self.seqs.iter().enumerate() {
                table[i * self.maxp..i * self.maxp + s.pages.len()].copy_from_slice(&s.pages);
            }
            let table = bytes(&table);
            for st in &self.stages {
                st.gpu.device.write_buffer(st.table, 0, &table)?;
            }
            self.table_dirty = false;
        }
        let mut pending: Vec<Option<Submission>> = self.stages.iter().map(|_| None).collect();
        let finish = |sub: &mut Option<Submission>| -> Result<(), GpuModelError> {
            if let Some(s) = sub.take() {
                s.wait(Duration::MAX)?;
            }
            Ok(())
        };
        for ch in chunks {
            let n = ch.ids.len();
            let meta = bytes(&ch.meta);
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
                let st = &self.stages[si];
                match x {
                    Some(x) => st.gpu.device.write_buffer(st.s.x, 0, &x)?,
                    None => st.gpu.device.write_buffer(st.s.ids, 0, &bytes(&ch.ids))?,
                }
                st.gpu.device.write_buffer(st.s.meta, 0, &meta)?;
                let mut plan = Plan::new(&st.k, n as u32);
                plan.dequant = st.dequant;
                st.plan(&mut plan, &self.cfg, ch.shape);
                if let Some((seq, slot)) = ch.snap {
                    st.snapshot(&mut plan, seq, slot, false);
                }
                pending[si] = Some(st.gpu.submit_async(&plan.ops)?);
            }
        }
        for sub in &mut pending {
            finish(sub)?;
        }
        Ok(())
    }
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
            let name = |n: &str| format!("blk.{i}.{n}");
            let mixer = if c.is_attention(i) {
                Mixer::Attention(Attention {
                    q: gpu.upload(g, &name("attn_q.weight"))?,
                    k: gpu.upload(g, &name("attn_k.weight"))?,
                    v: gpu.upload(g, &name("attn_v.weight"))?,
                    o: gpu.upload(g, &name("attn_output.weight"))?,
                    q_norm: gpu.upload_f32(g, &name("attn_q_norm.weight"))?,
                    k_norm: gpu.upload_f32(g, &name("attn_k_norm.weight"))?,
                    kv: {
                        kv += 1;
                        kv - 1
                    },
                })
            } else {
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
                    hist: gpu.buffer(seqs * (c.conv_kernel - 1) * channels * 4)?,
                    state: gpu.buffer(seqs * c.v_heads * c.k_dim * c.v_dim * 4)?,
                    hist_bytes: ((c.conv_kernel - 1) * channels * 4) as u64,
                    state_bytes: (c.v_heads * c.k_dim * c.v_dim * 4) as u64,
                })
            };
            blocks.push(Block {
                attn_norm: gpu.upload_f32(g, &name("attn_norm.weight"))?,
                post_norm: gpu.upload_f32(g, &name("post_attention_norm.weight"))?,
                mixer,
                gate: gpu.upload(g, &name("ffn_gate.weight"))?,
                up: gpu.upload(g, &name("ffn_up.weight"))?,
                down: gpu.upload(g, &name("ffn_down.weight"))?,
            });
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
            part: gpu.buffer(MAX_BATCH * c.heads * MAX_SPLITS as usize * (c.head_dim + 2) * 4)?,
            best: gpu.buffer(MAX_BATCH * ARGMAX_GROUPS as usize * 4)?,
            best_at: gpu.buffer(MAX_BATCH * ARGMAX_GROUPS as usize * 4)?,
            logits: gpu.buffer(MAX_BATCH * c.vocab * 4)?,
        };
        let dequant = match gpu.widest {
            0 => None,
            elems => Some(gpu.buffer(elems * 2)?),
        };
        let snap_bytes: u64 = blocks
            .iter()
            .filter(|b| matches!(b.mixer, Mixer::DeltaNet(_)))
            .map(|_| (((c.conv_kernel - 1) * channels + c.v_heads * c.k_dim * c.v_dim) * 4) as u64)
            .sum();
        let snap = match snap_bytes {
            0 => None,
            bytes => Some(gpu.buffer(bytes as usize * SNAPSHOTS * seqs)?),
        };
        Ok(Self {
            kv: Vec::new(),
            table: gpu.buffer(seqs * maxp * 4)?,
            snap,
            snap_bytes,
            dequant,
            blocks,
            embed,
            head,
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
    }

    fn alloc_kv(&mut self, pages: usize, kv_row: usize) -> Result<(), GpuError> {
        for _ in 0..self.attention_blocks() {
            let keys = self.gpu.buffer(pages * PAGE * kv_row)?;
            let values = self.gpu.buffer(pages * PAGE * kv_row)?;
            self.kv.push((keys, values));
        }
        Ok(())
    }

    /// Copy every delta-net block's conv history and state of `seq` into
    /// snapshot `slot`, or back out of it.
    fn snapshot(&self, p: &mut Plan<'_>, seq: usize, slot: usize, restore: bool) {
        let Some(snap) = self.snap else { return };
        let mut at = (seq * SNAPSHOTS + slot) as u64 * self.snap_bytes;
        for b in &self.blocks {
            if let Mixer::DeltaNet(n) = &b.mixer {
                for (buf, len) in [(n.hist, n.hist_bytes), (n.state, n.state_bytes)] {
                    let live = seq as u64 * len;
                    if restore {
                        p.copy_to(snap, at, buf, live, len);
                    } else {
                        p.copy_to(buf, live, snap, at, len);
                    }
                    at += len;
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
                Mixer::Attention(a) => self.attention(p, a, c, shape),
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
    }

    fn attention(&self, p: &mut Plan<'_>, a: &Attention, c: &HybridConfig, shape: Shape) {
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
            &[s.qg, s.q, a.q_norm, s.k, a.k_norm, s.meta],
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
            &[s.k, s.v, keys, values, s.meta, self.table],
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
            s.meta,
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
        let (groups, steps) = match shape.prefill {
            Some(_) => (1, n),
            None => (n, 1),
        };
        let h = c.hidden as u32;
        let (kd, vd) = ((c.k_heads * c.k_dim) as u32, (c.v_heads * c.v_dim) as u32);
        let channels = 2 * kd + vd;
        let vh = c.v_heads as u32;
        p.matmuls(&[(d.qkv, s.mixed, channels), (d.z, s.z, vd)], s.normed, h);
        p.matmuls(&[(d.alpha, s.alpha, vh), (d.beta, s.beta, vh)], s.normed, h);
        p.launch(
            hk.conv,
            &[s.mixed, d.conv, d.hist, s.conv, s.meta],
            vec![Scalar::U32(steps), Scalar::U32(channels)],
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
            &[s.conv, s.alpha, s.beta, d.state, s.o, s.meta],
            vec![
                Scalar::U32(steps),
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
