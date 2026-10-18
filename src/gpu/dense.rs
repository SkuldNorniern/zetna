use std::sync::Arc;

use zengpu_hal::{BufferHandle, GpuDevice, Scalar};

use super::GpuModelError;
use super::plan::{ARGMAX_GROUPS, Gpu, Kernels, Plan, Weight, flat};
use crate::gguf::GgufFile;
use crate::model::DenseConfig;

pub const CHUNK: usize = 2048;
/// Tokens per KV cache page.
pub const PAGE: usize = 64;
pub(super) const MAX_SPLITS: u32 = 64;

struct Block {
    attn_norm: BufferHandle,
    q: Weight,
    k: Weight,
    v: Weight,
    o: Weight,
    q_norm: BufferHandle,
    k_norm: BufferHandle,
    ffn_norm: BufferHandle,
    gate: Weight,
    up: Weight,
    down: Weight,
    keys: BufferHandle,
    values: BufferHandle,
}

struct Scratch {
    x: BufferHandle,
    normed: BufferHandle,
    q: BufferHandle,
    k: BufferHandle,
    v: BufferHandle,
    attn: BufferHandle,
    tmp: BufferHandle,
    gate: BufferHandle,
    up: BufferHandle,
    act: BufferHandle,
    last: BufferHandle,
    ids: BufferHandle,
    meta: BufferHandle,
    table: BufferHandle,
    part: BufferHandle,
    best: BufferHandle,
    best_at: BufferHandle,
    logits: BufferHandle,
}

pub struct GpuModel {
    pub cfg: DenseConfig,
    blocks: Vec<Block>,
    embed: Weight,
    out_norm: BufferHandle,
    output: Weight,
    s: Scratch,
    k: Kernels,
    gpu: Gpu,
    ctx: usize,
    pos: usize,
}

impl GpuModel {
    pub fn load(
        device: Arc<dyn GpuDevice>,
        g: &GgufFile,
        ctx: usize,
    ) -> Result<Self, GpuModelError> {
        let cfg = DenseConfig::from_gguf(g)?;
        let mut gpu = Gpu::new(device);
        let k = Kernels::new(&mut gpu, cfg.head_dim)?;
        let kv_row = cfg.kv_heads * cfg.head_dim * 2;
        let maxp = ctx.div_ceil(PAGE);
        let mut blocks = Vec::with_capacity(cfg.blocks);
        for i in 0..cfg.blocks {
            let name = |n: &str| format!("blk.{i}.{n}.weight");
            blocks.push(Block {
                attn_norm: gpu.upload_f32(g, &name("attn_norm"))?,
                q: gpu.upload(g, &name("attn_q"))?,
                k: gpu.upload(g, &name("attn_k"))?,
                v: gpu.upload(g, &name("attn_v"))?,
                o: gpu.upload(g, &name("attn_output"))?,
                q_norm: gpu.upload_f32(g, &name("attn_q_norm"))?,
                k_norm: gpu.upload_f32(g, &name("attn_k_norm"))?,
                ffn_norm: gpu.upload_f32(g, &name("ffn_norm"))?,
                gate: gpu.upload(g, &name("ffn_gate"))?,
                up: gpu.upload(g, &name("ffn_up"))?,
                down: gpu.upload(g, &name("ffn_down"))?,
                keys: gpu.buffer(maxp * PAGE * kv_row)?,
                values: gpu.buffer(maxp * PAGE * kv_row)?,
            });
        }
        let embed = gpu.upload(g, "token_embd.weight")?;
        let output = match g.tensor("output.weight") {
            Some(_) => gpu.upload(g, "output.weight")?,
            None => embed,
        };
        let rows = |n: usize| n * 4 * CHUNK;
        let s = Scratch {
            x: gpu.buffer(rows(cfg.hidden))?,
            normed: gpu.buffer(rows(cfg.hidden))?,
            q: gpu.buffer(rows(cfg.heads * cfg.head_dim))?,
            k: gpu.buffer(rows(cfg.kv_heads * cfg.head_dim))?,
            v: gpu.buffer(rows(cfg.kv_heads * cfg.head_dim))?,
            attn: gpu.buffer(rows(cfg.heads * cfg.head_dim))?,
            tmp: gpu.buffer(rows(cfg.hidden))?,
            gate: gpu.buffer(rows(cfg.ffn))?,
            up: gpu.buffer(rows(cfg.ffn))?,
            act: gpu.buffer(rows(cfg.ffn))?,
            last: gpu.buffer(cfg.hidden * 4)?,
            ids: gpu.buffer(rows(1))?,
            meta: gpu.buffer(rows(2))?,
            table: gpu.buffer(maxp * 4)?,
            part: gpu.buffer(cfg.heads * MAX_SPLITS as usize * (cfg.head_dim + 2) * 4)?,
            best: gpu.buffer(ARGMAX_GROUPS as usize * 4)?,
            best_at: gpu.buffer(ARGMAX_GROUPS as usize * 4)?,
            logits: gpu.buffer(cfg.vocab * 4)?,
        };
        let identity: Vec<u8> = (0..maxp as u32).flat_map(u32::to_le_bytes).collect();
        gpu.device.write_buffer(s.table, 0, &identity)?;
        Ok(Self {
            out_norm: gpu.upload_f32(g, "output_norm.weight")?,
            embed,
            output,
            blocks,
            s,
            k,
            gpu,
            cfg,
            ctx,
            pos: 0,
        })
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn ctx(&self) -> usize {
        self.ctx
    }

    pub fn reset(&mut self) {
        self.pos = 0;
    }

    /// Keep the first `keep` cached tokens; returns the resume position.
    pub fn rewind(&mut self, keep: usize) -> usize {
        self.pos = self.pos.min(keep);
        self.pos
    }

    pub fn step(&mut self, token: u32) -> Result<Vec<f32>, GpuModelError> {
        self.forward(&[token])
    }

    pub fn prefill(&mut self, tokens: &[u32]) -> Result<(), GpuModelError> {
        if tokens.is_empty() {
            return Ok(());
        }
        self.run(tokens, false)
    }

    pub fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, GpuModelError> {
        self.run(tokens, false)?;
        Ok(self.gpu.read_f32(self.s.logits, self.cfg.vocab)?)
    }

    pub fn forward_argmax(&mut self, tokens: &[u32]) -> Result<u32, GpuModelError> {
        self.run(tokens, true)?;
        Ok(self.gpu.argmax(self.s.best, self.s.best_at)?)
    }

    fn run(&mut self, tokens: &[u32], argmax: bool) -> Result<(), GpuModelError> {
        if self.pos + tokens.len() > self.ctx {
            return Err(GpuModelError::ContextFull(self.ctx));
        }
        for chunk in tokens.chunks(CHUNK) {
            let ids: Vec<u8> = chunk.iter().flat_map(|t| t.to_le_bytes()).collect();
            self.gpu.device.write_buffer(self.s.ids, 0, &ids)?;
            let meta: Vec<u8> = (self.pos..self.pos + chunk.len())
                .flat_map(|p| [p as u32, 0])
                .flat_map(u32::to_le_bytes)
                .collect();
            self.gpu.device.write_buffer(self.s.meta, 0, &meta)?;
            let mut plan = Plan::new(&self.k, chunk.len() as u32);
            self.plan(&mut plan);
            if argmax {
                plan.argmax(
                    self.s.logits,
                    self.s.best,
                    self.s.best_at,
                    self.cfg.vocab as u32,
                    1,
                );
            }
            self.gpu.submit(&plan.ops)?;
            self.pos += chunk.len();
        }
        Ok(())
    }

    fn plan(&self, p: &mut Plan<'_>) {
        let c = &self.cfg;
        let (k, s, n) = (p.k, &self.s, p.n);
        let (h, d) = (c.hidden as u32, c.head_dim as u32);
        let (qd, kvd) = (
            (c.heads * c.head_dim) as u32,
            (c.kv_heads * c.head_dim) as u32,
        );
        let ffn = c.ffn as u32;
        let pos = self.pos as u32;
        let len = pos + n;
        let maxp = self.ctx.div_ceil(PAGE) as u32;
        let eps = c.norm_eps;
        let group = (c.heads / c.kv_heads) as u32;
        let scale = 1.0 / (c.head_dim as f32).sqrt();

        p.embed(self.embed, s.ids, s.x, h);
        p.rms(s.x, self.blocks[0].attn_norm, s.normed, h, n, eps);
        for (li, b) in self.blocks.iter().enumerate() {
            p.matmuls(
                &[(b.q, s.q, qd), (b.k, s.k, kvd), (b.v, s.v, kvd)],
                s.normed,
                h,
            );
            p.launch(
                k.head,
                &[s.q, b.q_norm, s.k, b.k_norm, s.meta],
                vec![
                    Scalar::U32(d),
                    Scalar::U32(c.heads as u32),
                    Scalar::U32(c.kv_heads as u32),
                    Scalar::F32(c.rope_base),
                    Scalar::F32(eps),
                ],
                [n * (c.heads + c.kv_heads) as u32, 1, 1],
            );
            p.launch(
                k.store_kv,
                &[s.k, s.v, b.keys, b.values, s.meta, s.table],
                vec![Scalar::U32(n * kvd), Scalar::U32(kvd), Scalar::U32(maxp)],
                flat(n * kvd),
            );
            attention(
                p,
                s.q,
                b.keys,
                b.values,
                s.attn,
                s.part,
                s.meta,
                s.table,
                AttnShape {
                    pos,
                    toff: 0,
                    maxp,
                    batch: false,
                    heads: c.heads as u32,
                    kv_heads: c.kv_heads as u32,
                    d,
                    group,
                    kv_stride: kvd,
                    scale,
                    len,
                },
            );
            p.matmul(b.o, s.attn, s.tmp, h, qd);
            p.add_rms(s.x, s.tmp, b.ffn_norm, s.normed, h, eps);
            p.matmuls(&[(b.gate, s.gate, ffn), (b.up, s.up, ffn)], s.normed, h);
            p.down(b.down, [s.gate, s.up, s.act], s.tmp, h, ffn);
            match self.blocks.get(li + 1) {
                Some(next) => p.add_rms(s.x, s.tmp, next.attn_norm, s.normed, h, eps),
                None => p.add(s.x, s.tmp, n * h),
            }
        }
        p.copy(s.x, u64::from((n - 1) * h) * 4, s.last, u64::from(h) * 4);
        p.rms(s.last, self.out_norm, s.normed, h, 1, eps);
        p.gemv(self.output, s.normed, s.logits, c.vocab as u32, h);
    }
}

#[derive(Clone, Copy)]
pub(super) struct AttnShape {
    pub pos: u32,
    /// Start of the prefill sequence's row in the page table.
    pub toff: u32,
    /// Page table row length.
    pub maxp: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub d: u32,
    pub group: u32,
    pub kv_stride: u32,
    pub scale: f32,
    pub len: u32,
    /// Each row is its own sequence at the position `meta` gives.
    pub batch: bool,
}

/// Causal attention of the chunk's queries over the f16 cache.
#[allow(clippy::too_many_arguments)]
pub(super) fn attention(
    p: &mut Plan<'_>,
    q: BufferHandle,
    keys: BufferHandle,
    values: BufferHandle,
    out: BufferHandle,
    part: BufferHandle,
    meta: BufferHandle,
    table: BufferHandle,
    a: AttnShape,
) {
    let (k, n) = (p.k, p.n);
    if n == 1 || a.batch {
        let split = a.len.div_ceil(MAX_SPLITS).next_multiple_of(32).max(32);
        let splits = a.len.div_ceil(split);
        p.launch(
            k.decode,
            &[q, keys, values, out, part, meta, table],
            vec![
                Scalar::U32(a.maxp),
                Scalar::U32(a.heads),
                Scalar::U32(a.group),
                Scalar::U32(a.kv_stride),
                Scalar::U32(split),
                Scalar::F32(a.scale),
            ],
            [a.kv_heads, n, splits],
        );
        if splits > 1 {
            p.launch(
                k.combine,
                &[part, out],
                vec![Scalar::U32(a.d), Scalar::U32(a.heads), Scalar::U32(splits)],
                [a.heads, n, 1],
            );
        }
    } else if let Some(prefill) = k.prefill {
        p.launch(
            prefill,
            &[q, keys, values, out, table],
            vec![
                Scalar::U32(a.toff),
                Scalar::U32(a.pos),
                Scalar::U32(n),
                Scalar::U32(a.heads),
                Scalar::U32(a.group),
                Scalar::U32(a.kv_stride),
                Scalar::F32(a.scale),
            ],
            [a.heads, n.div_ceil(64), 1],
        );
    } else {
        p.launch(
            k.attn,
            &[q, keys, values, out, part, table],
            vec![
                Scalar::U32(a.toff),
                Scalar::U32(a.pos),
                Scalar::U32(a.d),
                Scalar::U32(a.heads),
                Scalar::U32(a.group),
                Scalar::U32(a.kv_stride),
                Scalar::U32(a.len),
                Scalar::F32(a.scale),
            ],
            [a.heads, n, 1],
        );
    }
}
