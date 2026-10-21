use std::cell::Cell;
use std::ops::Range;
use std::sync::Arc;

use zengpu_hal::{BufferHandle, GpuDevice, GpuError, Scalar};

use super::GpuModelError;
use super::engine::{CHUNK, KvFormat, PAGE, SNAPSHOTS};
use super::layers::attention::MAX_SPLITS;
use super::layers::{Layer, MixerKernels, MixerWeights, MoeScratch};
use super::plan::{ARGMAX_GROUPS, Gpu, Kernels, MAX_ROWS, Plan, Weight};
use crate::arch::{ArchSpec, Ffn, Mixer};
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
    pub moe: Option<MoeScratch>,
}

/// Output head rows a stage holds; the vocabulary may be split across
/// the first and last stages.
pub(super) struct Head {
    /// Final norm, on the last stage.
    out_norm: Option<BufferHandle>,
    /// Rows `first..first + rows` of the output matrix.
    output: Option<Weight>,
    pub first: u32,
    pub rows: u32,
    /// Normed final hidden rows: the last stage copies them here, others
    /// get them written in for their own head rows.
    pub hop: BufferHandle,
}

/// Multi-token-prediction block drafting the token after next.
pub(super) struct Mtp {
    block: Layer,
    /// Whole output matrix it drafts from, a copy when the head is split
    /// or on another device.
    draft: Weight,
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
    /// Leading rows that each continue their own sequence at the position
    /// `meta` gives.
    pub decode: u32,
    /// Sequence and start position of the rows after them, which all
    /// continue that one sequence.
    pub prefill: Option<(u32, u32)>,
    /// Longest decode row's sequence length.
    pub len: u32,
    /// Logits and picks of the decode rows.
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
    /// Keys and values of each attention layer, paged or a per-sequence ring.
    pub kv: Vec<(BufferHandle, BufferHandle)>,
    /// Token bytes of each layer's cache, and whether it is paged.
    kv_rows: Vec<((usize, usize), bool)>,
    /// Staging for copies whose source and destination share a buffer.
    bounce: Option<BufferHandle>,
    pub table: BufferHandle,
    /// Fixed pages of each sequence's ring, for windowed layers.
    pub ring_table: BufferHandle,
    seqs: usize,
    /// Version of the page table this device holds.
    pub table_at: Cell<u64>,
    snap: Option<BufferHandle>,
    snap_bytes: u64,
    pub half: Option<BufferHandle>,
    pub layers: Vec<Layer>,
    embed: Option<Weight>,
    pub head: Option<Head>,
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
        rows: Range<usize>,
        format: KvFormat,
    ) -> Result<Self, GpuModelError> {
        let mut gpu = Gpu::new(device);
        let k = Kernels::new(&mut gpu)?;
        if let Some(a) = c
            .attention()
            .find(|a| format != KvFormat::F16 && k.prefill(a.head_dim as u32, format).is_none())
        {
            return Err(GpuModelError::KvPrefill(format.bits().1, a.head_dim));
        }
        let mk = MixerKernels::new(&mut gpu, &k)?;
        let factors = if c.attention().any(|a| a.rope_factors) {
            Some(gpu.upload_f32(g, "rope_freqs.weight")?)
        } else {
            None
        };
        let ring = ring_tokens(c);
        let mut layers = Vec::with_capacity(range.len());
        let mut kv = 0;
        for i in range {
            layers.push(Layer::load(
                &mut gpu,
                g,
                &c.layers[i],
                i,
                &mut kv,
                seqs,
                factors,
                ring,
                format,
            )?);
        }
        let embed = if first {
            Some(gpu.upload(g, "token_embd.weight")?)
        } else {
            None
        };
        let out_name = match g.tensor("output.weight") {
            Some(_) => "output.weight",
            None => "token_embd.weight",
        };
        let output = match (rows.is_empty(), embed) {
            (true, _) => None,
            (false, Some(e)) if out_name == "token_embd.weight" && rows.len() == c.vocab => Some(e),
            (false, _) => Some(gpu.upload_rows(g, out_name, Some(rows.clone()))?),
        };
        let head = if last || output.is_some() {
            Some(Head {
                out_norm: match last {
                    true => Some(gpu.upload_f32(g, "output_norm.weight")?),
                    false => None,
                },
                output,
                first: rows.start as u32,
                rows: rows.len() as u32,
                hop: gpu.buffer(MAX_ROWS * c.hidden * 4)?,
            })
        } else {
            None
        };
        let whole = head
            .as_ref()
            .and_then(|h| h.output.filter(|_| h.rows as usize == c.vocab));
        let rows = |n: usize| n.max(1) * 4 * CHUNK;
        let blocks = c.layers.len();
        let nextn = format!("blk.{blocks}.nextn.eh_proj.weight");
        let mtp = match (last, &c.mtp, g.tensor(&nextn)) {
            (true, Some(spec), Some(_)) => {
                let name = |n: &str| format!("blk.{blocks}.nextn.{n}.weight");
                let block = Layer::load(
                    &mut gpu, g, spec, blocks, &mut kv, seqs, factors, ring, format,
                )?;
                let head_norm = match g.tensor(&name("shared_head_norm")) {
                    Some(_) => gpu.upload_f32(g, &name("shared_head_norm"))?,
                    None => gpu.upload_f32(g, "output_norm.weight")?,
                };
                let draft = match whole {
                    Some(w) => w,
                    None => gpu.upload(g, out_name)?,
                };
                Some(Mtp {
                    block,
                    draft,
                    eh_proj: gpu.upload(g, &name("eh_proj"))?,
                    enorm: gpu.upload_f32(g, &name("enorm"))?,
                    hnorm: gpu.upload_f32(g, &name("hnorm"))?,
                    head_norm,
                    h: gpu.buffer(seqs * c.hidden * 4)?,
                    e: gpu.buffer(rows(c.hidden))?,
                    hin: gpu.buffer(rows(c.hidden))?,
                    cat: gpu.buffer(rows(2 * c.hidden))?,
                    meta: gpu.buffer(rows(2))?,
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
        let top = all.clone().find_map(|l| match l.ffn {
            Ffn::Moe { top_k, ffn, .. } => Some((top_k, ffn)),
            Ffn::Glu { .. } => None,
        });
        let moe = match top {
            Some((top_k, ffn)) => {
                let pairs = 4 * CHUNK * top_k;
                let (h, f) = (c.hidden, ffn);
                let mut sized = |n: usize| gpu.buffer(n.next_multiple_of(4));
                Some(MoeScratch {
                    ids: sized(pairs * 4)?,
                    wts: sized(pairs * 4)?,
                    order: sized(pairs * 4)?,
                    pos: sized(pairs * 4)?,
                    start: sized(129 * 4)?,
                    dn: sized(pairs * h * 4)?,
                    xq: sized(pairs * h + pairs * h / 32 * 8)?,
                    xq2: sized(pairs * f + pairs * f / 32 * 8)?,
                    gate: sized(pairs * f * 4)?,
                    up: sized(pairs * f * 4)?,
                })
            }
            None => None,
        };
        let s = Scratch {
            moe,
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
            groups: gpu.buffer((MAX_ROWS + 1) * 2 * 4)?,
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
        let ring_pages = ring / PAGE;
        let ring_table = gpu.buffer((seqs * ring_pages).max(1) * 4)?;
        if ring_pages > 0 {
            let ids: Vec<u8> = (0..(seqs * ring_pages) as u32)
                .flat_map(u32::to_le_bytes)
                .collect();
            gpu.device.write_buffer(ring_table, 0, &ids)?;
        }
        Ok(Self {
            kv: Vec::new(),
            kv_rows: Vec::new(),
            bounce: None,
            table: gpu.buffer(seqs * maxp * 4)?,
            ring_table,
            seqs,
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
            .filter(|a| a.ring.is_none())
            .map(|a| (PAGE * (a.kv_row().0 + a.kv_row().1)) as u64)
            .sum()
    }

    /// Bytes the windowed layers' rings take on this device.
    pub fn ring_bytes(&self) -> u64 {
        self.attention_layers()
            .filter_map(Layer::attention)
            .filter_map(|a| {
                a.ring
                    .map(|r| (self.seqs * r * (a.kv_row().0 + a.kv_row().1)) as u64)
            })
            .sum()
    }

    /// Put back `seq`'s recurrent state as it was after draft row `step`,
    /// saved on deep-draft `lane` past the first row.
    pub fn roll_back(&self, p: &mut Plan<'_>, seq: usize, step: usize, lane: usize) {
        for n in self.layers.iter().filter_map(Layer::delta) {
            let at = n.spec_slot(seq, step, lane);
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
        if shape.head {
            p.rms(s.x, m.head_norm, s.normed, h, n, eps);
            let vocab = c.vocab as u32;
            p.matmul(m.draft, s.normed, s.logits, vocab, h);
            p.argmax(s.logits, s.best, s.best_at, vocab, n);
        }
    }

    pub fn alloc_kv(&mut self, pages: usize) -> Result<(), GpuError> {
        let rows: Vec<((usize, usize), Option<usize>)> = self
            .attention_layers()
            .filter_map(Layer::attention)
            .map(|a| (a.kv_row(), a.ring))
            .collect();
        let state = self
            .layers
            .iter()
            .filter_map(Layer::delta)
            .map(|n| n.state_bytes.max(n.hist_bytes) as usize)
            .max()
            .unwrap_or(0);
        let hb = self.mtp.as_ref().map_or(0, |m| m.hb as usize);
        let page = rows
            .iter()
            .map(|r| PAGE * r.0.0.max(r.0.1))
            .max()
            .unwrap_or(0);
        self.bounce = Some(self.gpu.buffer(page.max(state).max(hb).max(4))?);
        for &(row, ring) in &rows {
            let tokens = match ring {
                Some(r) => self.seqs * r,
                None => pages * PAGE,
            };
            let keys = self.gpu.buffer(tokens * row.0)?;
            let values = self.gpu.buffer(tokens * row.1)?;
            self.kv.push((keys, values));
        }
        self.kv_rows = rows
            .iter()
            .map(|&(row, ring)| (row, ring.is_none()))
            .collect();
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
            for (&(keys, values), &(row, paged)) in self.kv.iter().zip(&self.kv_rows) {
                if !paged {
                    continue;
                }
                for (buf, row) in [(keys, row.0), (values, row.1)] {
                    let bytes = (PAGE * row) as u64;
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
            if c.embed_scale != 1.0 {
                p.scale(s.x, c.embed_scale, n * h);
            }
        }
        p.rms(s.x, self.layers[0].mixer_norm, s.normed, h, n, eps);
        for (li, l) in self.layers.iter().enumerate() {
            match &l.mixer {
                MixerWeights::Attention(a) => self.attention(p, a, h, eps, shape, s.meta),
                MixerWeights::DeltaNet(d) => self.delta_net(p, d, h, eps, shape),
            }
            match l.post_mixer {
                Some(wp) => p.post_add(s.x, s.tmp, wp, None, Some((l.ffn_norm, s.normed)), h, eps),
                None => p.add_rms(s.x, s.tmp, l.ffn_norm, s.normed, h, eps),
            }
            l.ffn(p, s, h);
            let next = self.layers.get(li + 1).map(|next| next.mixer_norm);
            match (l.post_ffn, next) {
                (Some(wp), next) => p.post_add(
                    s.x,
                    s.tmp,
                    wp,
                    l.out_scale,
                    next.map(|w| (w, s.normed)),
                    h,
                    eps,
                ),
                (None, Some(next)) => p.add_rms(s.x, s.tmp, next, s.normed, h, eps),
                (None, None) => p.add(s.x, s.tmp, n * h),
            }
        }
        let nd = shape.decode;
        let norm = self
            .head
            .as_ref()
            .and_then(|hd| hd.out_norm.map(|w| (w, hd.hop)));
        if let (Some((w, hop)), true, true) = (norm, shape.head, nd > 0) {
            p.n = nd;
            p.rms(s.x, w, s.normed, h, nd, eps);
            if self.whole_head(c) {
                self.head_plan(p, c, nd, s.normed);
            } else {
                p.copy_to(s.normed, 0, hop, 0, u64::from(nd * h) * 4);
            }
            p.n = n;
        }
        if let (Some((out_norm, _)), Some(m), true, Some((seq, _)), true) =
            (norm, &self.mtp, shape.mtp, shape.prefill, n > nd)
        {
            let hb = u64::from(h) * 4;
            let seq = u64::from(seq);
            let (at, rows) = (u64::from(nd) * hb, n - nd);
            p.rms(s.x, out_norm, s.normed, h, n, eps);
            p.copy_to(m.h, seq * hb, m.hin, 0, hb);
            if rows > 1 {
                p.copy_to(s.normed, at, m.hin, hb, u64::from(rows - 1) * hb);
            }
            p.copy_to(s.normed, u64::from(n - 1) * hb, m.h, seq * hb, hb);
            let meta = match nd {
                0 => s.meta,
                _ => {
                    p.copy_to(s.meta, u64::from(nd) * 8, m.meta, 0, u64::from(rows) * 8);
                    m.meta
                }
            };
            p.n = rows;
            self.mtp_block(
                p,
                c,
                Shape {
                    decode: 0,
                    head: false,
                    ..shape
                },
                meta,
            );
            p.n = n;
        }
    }
}

impl Stage {
    /// Whether this stage holds every output row, so its pass ends with
    /// the head instead of handing the normed rows on.
    pub fn whole_head(&self, c: &ArchSpec) -> bool {
        self.head
            .as_ref()
            .is_some_and(|h| h.rows as usize == c.vocab)
    }

    /// Logits and argmax of the `nd` normed hidden rows in `input` over
    /// this stage's output rows.
    pub fn head_plan(&self, p: &mut Plan<'_>, c: &ArchSpec, nd: u32, input: BufferHandle) {
        let Some((w, rows)) = self
            .head
            .as_ref()
            .and_then(|hd| hd.output.map(|w| (w, hd.rows)))
        else {
            return;
        };
        let s = &self.s;
        p.n = nd;
        p.matmul(w, input, s.logits, rows, c.hidden as u32);
        if let Some(cap) = c.softcap {
            p.softcap(s.logits, cap, nd * rows);
        }
        p.argmax(s.logits, s.best, s.best_at, rows, nd);
    }
}

/// Cache tokens per sequence of a windowed layer: the window plus one chunk,
/// so a chunk's writes never overwrite keys its own queries still read.
pub(super) fn ring_tokens(c: &ArchSpec) -> usize {
    c.attention()
        .filter_map(|a| a.window)
        .max()
        .map_or(0, |w| (w + CHUNK).next_multiple_of(PAGE))
}
