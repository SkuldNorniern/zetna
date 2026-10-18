use std::cell::Cell;
use std::ops::Range;
use std::sync::Arc;

use zengpu_hal::{BufferHandle, GpuDevice, GpuError, Scalar};

use super::GpuModelError;
use super::engine::{CHUNK, PAGE, SNAPSHOTS};
use super::layers::attention::MAX_SPLITS;
use super::layers::{Layer, MixerKernels, MixerWeights};
use super::plan::{ARGMAX_GROUPS, Gpu, Kernels, MAX_ROWS, Plan, Weight};
use crate::arch::{ArchSpec, Mixer};
use crate::gguf::GgufFile;

pub(super) struct Scratch {
    pub x: BufferHandle,
    pub normed: BufferHandle,
    pub tmp: BufferHandle,
    pub qg: BufferHandle,
    pub q: BufferHandle,
    pub k: BufferHandle,
    pub v: BufferHandle,
    pub attn: BufferHandle,
    pub mixed: BufferHandle,
    pub conv: BufferHandle,
    pub z: BufferHandle,
    pub alpha: BufferHandle,
    pub beta: BufferHandle,
    pub o: BufferHandle,
    pub gate: BufferHandle,
    pub up: BufferHandle,
    pub act: BufferHandle,
    pub ids: BufferHandle,
    pub meta: BufferHandle,
    pub groups: BufferHandle,
    pub part: BufferHandle,
    pub best: BufferHandle,
    pub best_at: BufferHandle,
    pub logits: BufferHandle,
}

pub(super) struct Head {
    out_norm: BufferHandle,
    output: Weight,
}

/// Multi-token-prediction block drafting the token after next.
pub(super) struct Mtp {
    block: Layer,
    eh_proj: Weight,
    enorm: BufferHandle,
    hnorm: BufferHandle,
    head_norm: BufferHandle,
    /// Last main hidden state of each sequence before its next MTP row.
    pub h: BufferHandle,
    pub e: BufferHandle,
    pub hin: BufferHandle,
    cat: BufferHandle,
    pub meta: BufferHandle,
    pub hb: u64,
}

#[derive(Clone, Copy)]
pub(super) struct Shape {
    /// Sequence and start position when every row continues one sequence.
    pub prefill: Option<(u32, u32)>,
    pub len: u32,
    pub head: bool,
    pub maxp: u32,
    pub groups: u32,
    /// Also run the MTP block over the prefill rows to fill its cache.
    pub mtp: bool,
}

#[derive(Clone, Copy)]
pub(super) enum Loc {
    Live(usize),
    Snap(usize, usize),
}

/// Contiguous layers on one device.
pub(super) struct Stage {
    /// Paged keys and values of each attention layer, and its token bytes.
    pub kv: Vec<(BufferHandle, BufferHandle)>,
    kv_rows: Vec<usize>,
    /// Staging for copies whose source and destination share a buffer.
    bounce: Option<BufferHandle>,
    pub table: BufferHandle,
    /// Version of the page table this device holds.
    pub table_at: Cell<u64>,
    snap: Option<BufferHandle>,
    snap_bytes: u64,
    pub half: Option<BufferHandle>,
    pub layers: Vec<Layer>,
    embed: Option<Weight>,
    head: Option<Head>,
    pub mtp: Option<Mtp>,
    pub s: Scratch,
    pub mk: MixerKernels,
    pub k: Kernels,
    pub gpu: Gpu,
}

impl Stage {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        device: Arc<dyn GpuDevice>,
        g: &GgufFile,
        c: &ArchSpec,
        maxp: usize,
        seqs: usize,
        range: Range<usize>,
        first: bool,
        last: bool,
    ) -> Result<Self, GpuModelError> {
        let mut gpu = Gpu::new(device);
        let head_dim = c.attention().map(|a| a.head_dim).max().unwrap_or(128);
        let k = Kernels::new(&mut gpu, head_dim)?;
        let mk = MixerKernels::new(&mut gpu, &k)?;
        let mut layers = Vec::with_capacity(range.len());
        let mut kv = 0;
        for i in range {
            layers.push(Layer::load(&mut gpu, g, &c.layers[i], i, &mut kv, seqs)?);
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
        let rows = |n: usize| n.max(1) * 4 * CHUNK;
        let blocks = c.layers.len();
        let nextn = format!("blk.{blocks}.nextn.eh_proj.weight");
        let mtp = match (last, &c.mtp, g.tensor(&nextn)) {
            (true, Some(spec), Some(_)) => {
                let name = |n: &str| format!("blk.{blocks}.nextn.{n}.weight");
                let block = Layer::load(&mut gpu, g, spec, blocks, &mut kv, seqs)?;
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
        let all = c.layers.iter().chain(&c.mtp);
        let widest =
            |f: &dyn Fn(&Mixer) -> usize| all.clone().map(|l| f(&l.mixer)).max().unwrap_or(0);
        let qd = widest(&|m| match m {
            Mixer::Attention(a) => a.heads * a.head_dim,
            Mixer::DeltaNet(_) => 0,
        });
        let kvd = widest(&|m| match m {
            Mixer::Attention(a) => a.kv_heads * a.head_dim,
            Mixer::DeltaNet(_) => 0,
        });
        let heads_part = widest(&|m| match m {
            Mixer::Attention(a) => a.heads * (a.head_dim + 2),
            Mixer::DeltaNet(_) => 0,
        });
        let channels = widest(&|m| match m {
            Mixer::DeltaNet(d) => d.channels(),
            Mixer::Attention(_) => 0,
        });
        let vd = widest(&|m| match m {
            Mixer::DeltaNet(d) => d.v_heads * d.v_dim,
            Mixer::Attention(_) => 0,
        });
        let vh = widest(&|m| match m {
            Mixer::DeltaNet(d) => d.v_heads,
            Mixer::Attention(_) => 0,
        });
        let ffn = all.clone().map(|l| l.ffn.width()).max().unwrap_or(0);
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
            alpha: gpu.buffer(rows(vh))?,
            beta: gpu.buffer(rows(vh))?,
            o: gpu.buffer(rows(vd))?,
            gate: gpu.buffer(rows(ffn))?,
            up: gpu.buffer(rows(ffn))?,
            act: gpu.buffer(rows(ffn))?,
            ids: gpu.buffer(rows(1))?,
            meta: gpu.buffer(rows(2))?,
            groups: gpu.buffer(MAX_ROWS * 2 * 4)?,
            part: gpu.buffer(MAX_ROWS * heads_part.max(1) * MAX_SPLITS as usize * 4)?,
            best: gpu.buffer(MAX_ROWS * ARGMAX_GROUPS as usize * 4)?,
            best_at: gpu.buffer(MAX_ROWS * ARGMAX_GROUPS as usize * 4)?,
            logits: gpu.buffer(MAX_ROWS * c.vocab * 4)?,
        };
        let half = match gpu.cols {
            0 => None,
            cols => Some(gpu.buffer(CHUNK * cols * 2)?),
        };
        let recurrent: u64 = layers
            .iter()
            .filter_map(Layer::delta)
            .map(|d| d.hist_bytes + d.state_bytes)
            .sum();
        let snap_bytes = match (c.recurrent(), &mtp) {
            (false, _) => 0,
            (true, Some(m)) => recurrent + m.hb,
            (true, None) => recurrent,
        };
        let snap = match snap_bytes {
            0 => None,
            bytes => Some(gpu.buffer(bytes as usize * SNAPSHOTS * seqs)?),
        };
        Ok(Self {
            kv: Vec::new(),
            kv_rows: Vec::new(),
            bounce: None,
            table: gpu.buffer(seqs * maxp * 4)?,
            table_at: Cell::new(0),
            snap,
            snap_bytes,
            half,
            layers,
            embed,
            head,
            mtp,
            s,
            mk,
            k,
            gpu,
        })
    }

    fn attention_layers(&self) -> impl Iterator<Item = &Layer> {
        self.layers
            .iter()
            .chain(self.mtp.as_ref().map(|m| &m.block))
    }

    /// Bytes one page of the KV pool takes on this device.
    pub fn page_bytes(&self) -> u64 {
        self.attention_layers()
            .filter_map(Layer::attention)
            .map(|a| (2 * PAGE * a.kv_row()) as u64)
            .sum()
    }

    /// Put back `seq`'s recurrent state as it was after draft step `step`.
    pub fn roll_back(&self, p: &mut Plan<'_>, seq: usize, step: usize) {
        for n in self.layers.iter().filter_map(Layer::delta) {
            let at = (seq * super::engine::MAX_DRAFT + step) as u64;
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

    /// MTP block over `p.n` rows whose embeddings and hidden inputs are
    /// already in `e` and `hin`.
    pub fn mtp_block(&self, p: &mut Plan<'_>, c: &ArchSpec, shape: Shape, meta: BufferHandle) {
        let Some(m) = &self.mtp else { return };
        let Some(a) = m.block.attention() else {
            return;
        };
        let (s, n) = (&self.s, p.n);
        let h = c.hidden as u32;
        let eps = c.norm_eps;
        p.launch(
            self.mk.mtp_concat,
            &[m.e, m.hin, m.enorm, m.hnorm, m.cat],
            vec![Scalar::U32(h), Scalar::F32(eps)],
            [n, 1, 1],
        );
        p.matmul(m.eh_proj, m.cat, s.x, h, 2 * h);
        p.rms(s.x, m.block.mixer_norm, s.normed, h, n, eps);
        self.attention(p, a, h, eps, shape, meta);
        p.add_rms(s.x, s.tmp, m.block.ffn_norm, s.normed, h, eps);
        m.block.ffn(p, s, h);
        p.add(s.x, s.tmp, n * h);
        if let (Some(head), true) = (&self.head, shape.head) {
            let vocab = c.vocab as u32;
            p.rms(s.x, m.head_norm, s.normed, h, n, eps);
            p.matmul(head.output, s.normed, s.logits, vocab, h);
            p.argmax(s.logits, s.best, s.best_at, vocab, n);
        }
    }

    pub fn alloc_kv(&mut self, pages: usize) -> Result<(), GpuError> {
        let rows: Vec<usize> = self
            .attention_layers()
            .filter_map(Layer::attention)
            .map(|a| a.kv_row())
            .collect();
        let state = self
            .layers
            .iter()
            .filter_map(Layer::delta)
            .map(|n| n.state_bytes.max(n.hist_bytes) as usize)
            .max()
            .unwrap_or(0);
        let hb = self.mtp.as_ref().map_or(0, |m| m.hb as usize);
        let page = rows.iter().map(|r| PAGE * r).max().unwrap_or(0);
        self.bounce = Some(self.gpu.buffer(page.max(state).max(hb).max(4))?);
        for &row in &rows {
            let keys = self.gpu.buffer(pages * PAGE * row)?;
            let values = self.gpu.buffer(pages * PAGE * row)?;
            self.kv.push((keys, values));
        }
        self.kv_rows = rows;
        Ok(())
    }

    /// Copy every delta-net layer's conv history and state, and the MTP
    /// hidden input, from one place to another.
    pub fn snap_copy(&self, p: &mut Plan<'_>, from: Loc, to: Loc) {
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
        for n in self.layers.iter().filter_map(Layer::delta) {
            for (buf, len) in [(n.hist, n.hist_bytes), (n.state, n.state_bytes)] {
                copy(buf, len, at);
                at += len;
            }
        }
        if let Some(m) = &self.mtp {
            copy(m.h, m.hb, at);
        }
    }

    pub fn copy_pages(&self, p: &mut Plan<'_>, pages: &[(u32, u32)]) {
        let Some(b) = self.bounce else { return };
        for &(from, to) in pages {
            for (&(keys, values), &row) in self.kv.iter().zip(&self.kv_rows) {
                let bytes = (PAGE * row) as u64;
                for buf in [keys, values] {
                    p.copy_to(buf, u64::from(from) * bytes, b, 0, bytes);
                    p.copy_to(b, 0, buf, u64::from(to) * bytes, bytes);
                }
            }
        }
    }

    pub fn plan(&self, p: &mut Plan<'_>, c: &ArchSpec, shape: Shape) {
        let (s, n) = (&self.s, p.n);
        let h = c.hidden as u32;
        let eps = c.norm_eps;
        if let Some(embed) = self.embed {
            p.embed(embed, s.ids, s.x, h);
        }
        p.rms(s.x, self.layers[0].mixer_norm, s.normed, h, n, eps);
        for (li, l) in self.layers.iter().enumerate() {
            match &l.mixer {
                MixerWeights::Attention(a) => self.attention(p, a, h, eps, shape, s.meta),
                MixerWeights::DeltaNet(d) => self.delta_net(p, d, h, eps, shape),
            }
            p.add_rms(s.x, s.tmp, l.ffn_norm, s.normed, h, eps);
            l.ffn(p, s, h);
            match self.layers.get(li + 1) {
                Some(next) => p.add_rms(s.x, s.tmp, next.mixer_norm, s.normed, h, eps),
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
}
