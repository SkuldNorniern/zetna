use std::cell::Cell;
use std::ops::Range;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use zengpu::hal::{BufferHandle, GpuDevice, GpuError, Scalar, Submission};

use super::GpuModelError;
use super::engine::{CHUNK, KvFormat, PAGE, SNAPSHOTS};
use super::layers::attention::QSA_DIM;
use super::layers::deltanet::spec_slot;
use super::layers::hyper::Mix;
use super::layers::{Layer, MixerKernels, MixerWeights, MoeScratch};
use super::plan::{Gpu, Kernels, MAX_ROWS, PART_FLOATS, Plan, Weight};
use super::tally::Scores;
use super::tier::{CPU_ROWS, Tier};
use crate::arch::{ArchSpec, Ffn, Mixer};
use crate::gguf::GgmlType;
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
    /// Normed residual streams of a hyper-connection mix.
    pub hcn: BufferHandle,
    /// Low-rank mix inputs with injection logits, then without.
    pub hlo: BufferHandle,
    pub hlo2: BufferHandle,
    /// Per-stream gates of a mix.
    pub hgate: BufferHandle,
    /// Injection logit of each row and stream.
    pub inj: BufferHandle,
    /// Shared expert output.
    pub sh: BufferHandle,
    /// Gathered n-gram embedding rows.
    pub ple: BufferHandle,
}

/// Output head rows a stage holds; the vocabulary may be split across
/// the first and last stages.
pub(super) struct Head {
    /// Final norm, on the last stage.
    out_norm: Option<BufferHandle>,
    /// Final hyper-connection mix in place of the norm.
    mix: Option<Mix>,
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
    head_mix: Option<Mix>,
    /// Last main hidden state of each sequence before its next MTP row.
    pub h: BufferHandle,
    /// Hidden inputs the last decode pass left for its rows' drafts.
    pub rows: BufferHandle,
    pub e: BufferHandle,
    pub hin: BufferHandle,
    cat: BufferHandle,
    pub meta: BufferHandle,
    pub hb: u64,
}

/// Indexer queries and keys of a pass, block scores and the kept blocks.
pub(super) struct QsaScratch {
    pub q: BufferHandle,
    pub k: BufferHandle,
    pub score: BufferHandle,
    pub keep: BufferHandle,
    /// Score row length: the most full blocks a sequence can hold.
    pub pools: u32,
    /// Keep row length in words.
    pub words: u32,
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
    /// Logits and picks of the decode rows, or of the last prefill row when
    /// there are none.
    pub head: bool,
    pub maxp: u32,
    pub groups: u32,
    /// Also run the MTP block over the prefill rows to fill its cache.
    pub mtp: bool,
}

impl Shape {
    /// Rows the head runs over.
    pub fn head_rows(&self) -> u32 {
        match (self.head, self.decode) {
            (false, _) => 0,
            (true, 0) => 1,
            (true, nd) => nd,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum Loc {
    Live(usize),
    Snap(usize, usize),
}

/// Contiguous layers on one device.
pub(super) struct Stage {
    /// Device copies of the experts routed to most, when the experts spill
    /// to host memory.
    pub tier: Option<Tier>,
    /// Host copies for the cuts of `submit_cuts`, kept between passes.
    io: Mutex<HostIo>,
    /// Keys and values of each attention layer, paged or a per-sequence ring.
    pub kv: Vec<(BufferHandle, BufferHandle)>,
    /// Token bytes of each layer's cache, and whether it is paged.
    kv_rows: Vec<((usize, usize), bool)>,
    /// Raw indexer keys of each sparse attention layer, paged like `kv`.
    pub qkeys: Vec<Option<BufferHandle>>,
    pub qsa: Option<QsaScratch>,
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
    pub part: Option<BufferHandle>,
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
    /// An empty plan for `n` rows over this stage's scratch.
    pub fn new_plan(&self, n: u32) -> Plan<'_> {
        let mut plan = Plan::new(&self.k, n);
        plan.half = self.half;
        plan.part = self.part;
        plan
    }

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
        spill: bool,
    ) -> Result<Self, GpuModelError> {
        let mut gpu = Gpu::new(device);
        gpu.spill = spill;
        let types: Vec<GgmlType> = g.tensors.iter().map(|t| t.ty).collect();
        let expert_types: Vec<GgmlType> = g
            .tensors
            .iter()
            .filter(|t| t.name.contains("_exps."))
            .map(|t| t.ty)
            .collect();
        let k = Kernels::new(&mut gpu, &types, &expert_types)?;
        let experts = c.layers.iter().map(|l| l.ffn.experts()).max().unwrap_or(0);
        let mk = MixerKernels::new(&mut gpu, &k, experts)?;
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
                c,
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
        let hyper = |gpu: &mut Gpu, prefix: &str| -> Result<Option<Mix>, GpuModelError> {
            match &c.hyper {
                Some(h) => Mix::load(gpu, g, h, prefix).map(Some),
                None => Ok(None),
            }
        };
        let head = if last || output.is_some() {
            let mix = match last {
                true => hyper(&mut gpu, "output_hc_")?,
                false => None,
            };
            Some(Head {
                out_norm: match (last, &mix) {
                    (true, None) => Some(gpu.upload_f32(g, "output_norm.weight")?),
                    _ => None,
                },
                mix,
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
        let wide = c.residual();
        let st = c.hyper.as_ref().map_or(1, |h| h.streams);
        let rank = c.hyper.as_ref().map_or(0, |h| h.rank);
        let some = |n: usize| if n == 0 { 4 } else { rows(n) };
        let blocks = c.layers.len();
        let nextn = format!("blk.{blocks}.nextn.eh_proj.weight");
        let mtp = match (last, &c.mtp, g.tensor(&nextn)) {
            (true, Some(spec), Some(_)) => {
                let name = |n: &str| format!("blk.{blocks}.nextn.{n}.weight");
                let block = Layer::load(
                    &mut gpu, g, c, spec, blocks, &mut kv, seqs, factors, ring, format,
                )?;
                let head_mix = hyper(&mut gpu, &format!("blk.{blocks}.nextn.hc_head_"))?;
                let head_norm = match (g.tensor(&name("shared_head_norm")), &head_mix) {
                    (Some(_), _) => gpu.upload_f32(g, &name("shared_head_norm"))?,
                    (None, None) => gpu.upload_f32(g, "output_norm.weight")?,
                    (None, Some(_)) => gpu.buffer(4)?,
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
                    head_mix,
                    h: gpu.buffer(seqs * wide * 4)?,
                    rows: gpu.buffer(MAX_ROWS * wide * 4)?,
                    e: gpu.buffer(rows(c.hidden))?,
                    hin: gpu.buffer(rows(wide))?,
                    cat: gpu.buffer(rows(2 * wide))?,
                    meta: gpu.buffer(rows(2))?,
                    hb: (wide * 4) as u64,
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
        let shared = match all.clone().any(|l| {
            matches!(
                l.ffn,
                Ffn::Moe {
                    shared: Some(_),
                    ..
                }
            )
        }) {
            true => c.hidden,
            false => 0,
        };
        let top = all.clone().find_map(|l| match l.ffn {
            Ffn::Moe { top_k, ffn, .. } => Some((top_k, ffn)),
            Ffn::Glu { .. } => None,
        });
        let experts = all.clone().map(|l| l.ffn.experts()).max().unwrap_or(0);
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
                    start: sized((2 * experts + 2) * 4)?,
                    dn: sized(pairs * h * 4)?,
                    xq: sized(pairs * h + pairs * h / 32 * 8)?,
                    xq2: sized(pairs * f + pairs * f / 32 * 8)?,
                    gate: sized(pairs * f * 4)?,
                    up: sized(pairs * f * 4)?,
                    xh: sized(pairs * h.max(f) * 2)?,
                    cpu: sized(CPU_ROWS * h * 4)?,
                    pack: sized(CPU_ROWS * (2 * top_k + h) * 4)?,
                    count: {
                        let b = sized(2 * experts * 4)?;
                        gpu.device.write_buffer(b, 0, &vec![0u8; 2 * experts * 4])?;
                        b
                    },
                })
            }
            None => None,
        };
        let s = Scratch {
            moe,
            x: gpu.buffer(rows(wide))?,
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
            part: gpu.buffer(MAX_ROWS * heads_part.max(1) * gpu.spread as usize * 4)?,
            best: gpu.buffer(MAX_ROWS * gpu.spread as usize * 4)?,
            best_at: gpu.buffer(MAX_ROWS * gpu.spread as usize * 4)?,
            logits: gpu.buffer(MAX_ROWS * c.vocab * 4)?,
            hcn: gpu.buffer(some(if st > 1 { wide } else { 0 }))?,
            hlo: gpu.buffer(some(if st > 1 { rank + st } else { 0 }))?,
            hlo2: gpu.buffer(some(rank))?,
            hgate: gpu.buffer(some(if st > 1 { wide } else { 0 }))?,
            inj: gpu.buffer(some(if st > 1 { st } else { 0 }))?,
            sh: gpu.buffer(some(shared))?,
            ple: gpu.buffer(some(c.ple.as_ref().map_or(0, |p| p.heads() * p.dim)))?,
        };
        let (half, part) = match gpu.cols {
            0 => (None, None),
            cols => (
                Some(gpu.buffer(CHUNK * cols.max(2 * wide) * 2)?),
                Some(gpu.buffer(PART_FLOATS as usize * 4)?),
            ),
        };
        let recurrent: u64 = layers.iter().flat_map(Layer::states).map(|r| r.bytes).sum();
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
            tier: None,
            io: Mutex::default(),
            kv: Vec::new(),
            kv_rows: Vec::new(),
            qkeys: Vec::new(),
            qsa: None,
            bounce: None,
            table: gpu.buffer(seqs * maxp * 4)?,
            ring_table,
            seqs,
            table_at: Cell::new(0),
            snap,
            snap_bytes,
            half,
            part,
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
            .map(|a| (PAGE * (a.kv_row().0 + a.kv_row().1 + a.qkey_row())) as u64)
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
        let at = spec_slot(self.seqs, seq, step, lane);
        for r in self.layers.iter().flat_map(Layer::states) {
            p.copy_to(r.spec, at * r.bytes, r.live, seq as u64 * r.bytes, r.bytes);
        }
    }

    /// Buffer an MTP pass leaves each row's hidden input for the next draft in.
    pub fn draft_out(&self, c: &ArchSpec) -> BufferHandle {
        match c.hyper {
            Some(_) => self.s.x,
            None => self.s.normed,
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
        let st = c.hyper.as_ref().map_or(1, |hy| hy.streams) as u32;
        p.launch(
            self.mk.mtp_concat,
            &[m.e, m.hin, m.enorm, m.hnorm, m.cat],
            vec![Scalar::U32(h), Scalar::F32(eps), Scalar::U32(st)],
            [n * st, 1, 1],
        );
        p.n = n * st;
        p.matmul(m.eh_proj, m.cat, s.x, h, 2 * h);
        p.n = n;
        if let Some([am, fm]) = &m.block.hyper {
            self.hc_mix(p, am, c, s.x, false);
            self.attention(p, a, h, eps, shape, meta);
            self.hc_mix(p, fm, c, s.x, true);
            m.block.ffn(p, s, &self.mk, h);
            if let (true, Some(hm)) = (shape.head, &m.head_mix) {
                self.hc_mix(p, hm, c, s.x, true);
            } else {
                self.hc_post(p, c);
            }
            if let (true, Some(_)) = (shape.head, &m.head_mix) {
                let vocab = c.vocab as u32;
                p.matmul(m.draft, s.normed, s.logits, vocab, h);
                p.argmax(s.logits, s.best, s.best_at, vocab, n);
            }
            return;
        }
        p.rms(s.x, m.block.mixer_norm, s.normed, h, n, eps);
        self.attention(p, a, h, eps, shape, meta);
        p.add_rms(s.x, s.tmp, m.block.ffn_norm, s.normed, h, eps);
        m.block.ffn(p, s, &self.mk, h);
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
            .flat_map(Layer::states)
            .map(|r| r.bytes as usize)
            .max()
            .unwrap_or(0);
        let hb = self.mtp.as_ref().map_or(0, |m| m.hb as usize);
        let page = rows
            .iter()
            .map(|r| PAGE * r.0.0.max(r.0.1).max(QSA_DIM * 2))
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
        let qsa: Vec<Option<(u32, usize)>> = self
            .attention_layers()
            .filter_map(Layer::attention)
            .map(|a| a.qsa.as_ref().map(|q| (q.heads, a.qkey_row())))
            .collect();
        let mut heads = 0;
        for q in &qsa {
            self.qkeys.push(match *q {
                Some((h, row)) => {
                    heads = heads.max(h as usize);
                    Some(self.gpu.buffer(pages * PAGE * row)?)
                }
                None => None,
            });
        }
        if heads > 0 {
            let pools = pages * PAGE / 4;
            let words = pools.div_ceil(32);
            let rows = CHUNK + 64;
            self.qsa = Some(QsaScratch {
                q: self.gpu.buffer(rows * heads * QSA_DIM * 4)?,
                k: self.gpu.buffer(rows * QSA_DIM * 4)?,
                score: self.gpu.buffer(rows * pools * 4)?,
                keep: self.gpu.buffer(rows * words * 4)?,
                pools: pools as u32,
                words: words as u32,
            });
        }
        Ok(())
    }

    /// Gives the device memory left, but `keep` bytes, to copies of the
    /// experts routed to most, when the experts spill to host memory.
    pub fn alloc_tier(
        &mut self,
        g: &GgufFile,
        keep: u64,
        saved: &Scores,
    ) -> Result<(), GpuModelError> {
        let budget = self.gpu.device.memory_budget().filter(|_| self.gpu.spill);
        let Some(b) = budget else { return Ok(()) };
        let free = b.budget.saturating_sub(b.usage).saturating_sub(keep);
        let blocks = self.mtp.as_mut().map(|m| &mut m.block);
        let moes = self.layers.iter_mut().chain(blocks);
        let moes = moes.filter_map(Layer::moe_mut);
        self.tier = Tier::new(&mut self.gpu, g, moes, free, saved)?;
        Ok(())
    }

    /// Queues `plan`, running the host slot experts at each of its cuts on
    /// the host. Submissions that must finish before the pass is read go in
    /// `held`.
    pub fn submit_cuts(
        &self,
        plan: &Plan<'_>,
        held: &mut Vec<Submission>,
    ) -> Result<Submission, GpuModelError> {
        let mut from = 0;
        if let Some(tier) = &self.tier {
            let d = &self.gpu.device;
            let mut guard = self.io.lock().unwrap_or_else(|e| e.into_inner());
            let io = &mut *guard;
            for cut in &plan.cuts {
                self.gpu
                    .submit_async(&plan.ops[from..cut.at])?
                    .wait(Duration::MAX)?;
                let pairs = (plan.n * cut.top_k) as usize;
                let width = (plan.n * cut.hidden) as usize;
                io.raw.resize((2 * pairs + width) * 4, 0);
                d.read_buffer_into(cut.pack, 0, &mut io.raw)?;
                let words = io.raw.as_chunks::<4>().0;
                io.ids.clear();
                io.ids
                    .extend(words[..pairs].iter().map(|&w| u32::from_le_bytes(w)));
                let on_host = tier.prefers_host(cut, &io.ids);
                let ops = match on_host {
                    true => &plan.ops[cut.at..cut.mid],
                    false => &plan.ops[cut.mid..cut.join],
                };
                held.push(self.gpu.submit_async(ops)?);
                if !on_host {
                    io.raw.clear();
                    io.raw.resize(width * 4, 0);
                    held.push(d.submit_write_buffer(0, cut.cpu, 0, &io.raw)?);
                    from = cut.join;
                    continue;
                }
                let words = io.raw.as_chunks::<4>().0;
                io.wts.clear();
                io.wts.extend(
                    words[pairs..2 * pairs]
                        .iter()
                        .map(|&w| f32::from_le_bytes(w)),
                );
                io.x.clear();
                io.x.extend(words[2 * pairs..].iter().map(|&w| f32::from_le_bytes(w)));
                io.sum.resize(width, 0.0);
                tier.cold(cut, &io.ids, &io.wts, &io.x, &mut io.sum)?;
                io.raw.clear();
                io.raw.extend(io.sum.iter().flat_map(|v| v.to_le_bytes()));
                held.push(d.submit_write_buffer(0, cut.cpu, 0, &io.raw)?);
                from = cut.join;
            }
        }
        Ok(self.gpu.submit_async(&plan.ops[from..])?)
    }

    /// Copies the experts into the slots `alloc_tier` made.
    pub fn fill_tier(&mut self, g: &GgufFile) -> Result<(), GpuModelError> {
        match &mut self.tier {
            Some(t) => {
                t.fill(&self.gpu, g)?;
                Ok(t.measure_link(&self.gpu, &self.k)?)
            }
            None => Ok(()),
        }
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
        for r in self.layers.iter().flat_map(Layer::states) {
            copy(r.live, r.bytes, at);
            at += r.bytes;
        }
        if let Some(m) = &self.mtp {
            copy(m.h, m.hb, at);
        }
    }

    pub fn copy_pages(&self, p: &mut Plan<'_>, pages: &[(u32, u32)]) {
        let Some(b) = self.bounce else { return };
        for &(from, to) in pages {
            let layers = self.kv.iter().zip(&self.kv_rows).zip(&self.qkeys);
            for ((&(keys, values), &(row, paged)), qk) in layers {
                if !paged {
                    continue;
                }
                let qk = qk.map(|b| (b, QSA_DIM * 2));
                for (buf, row) in [(keys, row.0), (values, row.1)].into_iter().chain(qk) {
                    let bytes = (PAGE * row) as u64;
                    p.copy_to(buf, u64::from(from) * bytes, b, 0, bytes);
                    p.copy_to(b, 0, buf, u64::from(to) * bytes, bytes);
                }
            }
        }
    }

    pub fn plan(&self, p: &mut Plan<'_>, c: &ArchSpec, shape: Shape) {
        match c.hyper {
            Some(_) => self.hyper_layers(p, c, shape),
            None => self.layers_plan(p, c, shape),
        }
        let (s, n) = (&self.s, p.n);
        let h = c.hidden as u32;
        let nd = shape.decode;
        let head = self
            .head
            .as_ref()
            .filter(|hd| hd.out_norm.is_some() || hd.mix.is_some());
        let hr = shape.head_rows();
        if let (Some(hd), true) = (head, hr > 0) {
            let input = if nd == 0 {
                let row = (c.residual() * 4) as u64;
                p.copy_to(s.x, u64::from(n - 1) * row, s.tmp, 0, row);
                s.tmp
            } else {
                s.x
            };
            p.n = hr;
            self.final_norm(p, hd, c, input);
            if self.whole_head(c) {
                self.head_plan(p, c, hr, s.normed);
            } else {
                p.copy_to(s.normed, 0, hd.hop, 0, u64::from(hr * h) * 4);
            }
            if let Some(m) = &self.mtp {
                let src = match c.hyper {
                    Some(_) => input,
                    None => s.normed,
                };
                p.copy_to(src, 0, m.rows, 0, u64::from(hr) * m.hb);
            }
            p.n = n;
        }
        if let (Some(hd), Some(m), true, Some((seq, _)), true) =
            (head, &self.mtp, shape.mtp, shape.prefill, n > nd)
        {
            let hb = m.hb;
            let seq = u64::from(seq);
            let (at, rows) = (u64::from(nd) * hb, n - nd);
            let src = match c.hyper {
                Some(_) => s.x,
                None => {
                    self.final_norm(p, hd, c, s.x);
                    s.normed
                }
            };
            p.copy_to(m.h, seq * hb, m.hin, 0, hb);
            if rows > 1 {
                p.copy_to(src, at, m.hin, hb, u64::from(rows - 1) * hb);
            }
            p.copy_to(src, u64::from(n - 1) * hb, m.h, seq * hb, hb);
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

    /// The final norm or hyper-connection mix of the first `p.n` rows of
    /// `input` into `s.normed`.
    fn final_norm(&self, p: &mut Plan<'_>, hd: &Head, c: &ArchSpec, input: BufferHandle) {
        let s = &self.s;
        match (&hd.mix, hd.out_norm) {
            (Some(m), _) => self.hc_mix(p, m, c, input, false),
            (None, Some(w)) => p.rms(input, w, s.normed, c.hidden as u32, p.n, c.norm_eps),
            (None, None) => {}
        }
    }

    fn hyper_layers(&self, p: &mut Plan<'_>, c: &ArchSpec, shape: Shape) {
        let (s, n) = (&self.s, p.n);
        let h = c.hidden as u32;
        let eps = c.norm_eps;
        if let Some(embed) = self.embed {
            p.embed(embed, s.ids, s.tmp, h);
            if c.embed_scale != 1.0 {
                p.scale(s.tmp, c.embed_scale, n * h);
            }
            self.hc_spread(p, c);
        }
        let mut pending = false;
        for l in &self.layers {
            let Some([am, fm]) = &l.hyper else {
                unreachable!("hyper-connection models load every layer's mixes")
            };
            if let Some(w) = &l.ple {
                if pending {
                    self.hc_post(p, c);
                    pending = false;
                }
                self.ple(p, w, c, shape.groups);
            }
            self.hc_mix(p, am, c, s.x, pending);
            match &l.mixer {
                MixerWeights::Attention(a) => self.attention(p, a, h, eps, shape, s.meta),
                MixerWeights::DeltaNet(d) => self.delta_net(p, d, h, eps, shape),
            }
            self.hc_mix(p, fm, c, s.x, true);
            l.ffn(p, s, &self.mk, h);
            pending = true;
        }
        if pending {
            self.hc_post(p, c);
        }
    }

    fn layers_plan(&self, p: &mut Plan<'_>, c: &ArchSpec, shape: Shape) {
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
            l.ffn(p, s, &self.mk, h);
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

/// Host copies of one cut: the bytes read or written, and the routed ids,
/// weights, input rows and host expert sum.
#[derive(Default)]
struct HostIo {
    raw: Vec<u8>,
    ids: Vec<u32>,
    wts: Vec<f32>,
    x: Vec<f32>,
    sum: Vec<f32>,
}
