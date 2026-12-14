use zengpu::hal::{BufferHandle, Scalar};

use super::super::GpuModelError;
use super::super::engine::MAX_DRAFT;
use super::super::plan::{Gpu, Plan, Weight, flat};
use super::super::stage::Stage;
use super::MixerKernels;
use super::attention::bf16_proj;
use super::deltanet::spec_slots;
use crate::arch::{ArchSpec, Hyper, Ple};
use crate::gguf::{GgmlType, GgufFile};
use crate::model::ModelError;

/// One hyper-connection mix: per-stream norm, a low-rank gate over all
/// streams and, unless it feeds the head, each stream's injection logit,
/// either as last rows of `down` or as its own `split` matrix.
pub(in crate::gpu) struct Mix {
    norm: BufferHandle,
    down: Weight,
    up: Weight,
    split: Option<Weight>,
    rank: u32,
    inject: u32,
}

impl Mix {
    /// Loads `{prefix}norm`, `{prefix}up` and either `{prefix}down_inject`
    /// or `{prefix}down` with an optional `{prefix}inject`.
    pub fn load(
        gpu: &mut Gpu,
        g: &GgufFile,
        h: &Hyper,
        prefix: &str,
    ) -> Result<Self, GpuModelError> {
        let joined = format!("{prefix}down_inject.weight");
        let (down, split) = match g.tensor(&joined) {
            Some(_) => (joined, None),
            None => (
                format!("{prefix}down.weight"),
                Some(format!("{prefix}inject.weight")).filter(|n| g.tensor(n).is_some()),
            ),
        };
        let rows_of = |name: &str| {
            g.tensor(name)
                .and_then(|t| t.dims.get(1).copied())
                .ok_or_else(|| ModelError::Tensor {
                    name: name.to_string(),
                    expected: Vec::new(),
                })
        };
        let rows = rows_of(&down)? as usize + split.as_deref().map_or(Ok(0), rows_of)? as usize;
        let inject = rows
            .checked_sub(h.rank)
            .filter(|&k| k == 0 || k == h.streams)
            .ok_or_else(|| ModelError::Tensor {
                name: down.clone(),
                expected: vec![(h.rank + h.streams) as u64],
            })?;
        Ok(Self {
            norm: gpu.upload_f32(g, &format!("{prefix}norm.weight"))?,
            down: gpu.upload_or_bf16(g, &down)?,
            up: gpu.upload_or_bf16(g, &format!("{prefix}up.weight"))?,
            split: split.map(|n| gpu.upload_or_bf16(g, &n)).transpose()?,
            rank: h.rank as u32,
            inject: inject as u32,
        })
    }
}

/// `y = w x` for a quantized or bf16 `w`.
fn proj(
    p: &mut Plan<'_>,
    mk: &MixerKernels,
    w: Weight,
    x: BufferHandle,
    y: BufferHandle,
    rows: u32,
    cols: u32,
) {
    match w.ty {
        GgmlType::Bf16 => bf16_proj(p, mk, w.buf, x, y, rows, cols),
        _ => p.matmul(w, x, y, rows, cols),
    }
}

/// Hashed n-gram embedding block: key and value projections, the gate's
/// norms and the dilated conv with its per-sequence history.
pub(in crate::gpu) struct PleWeights {
    key: Weight,
    value: Weight,
    norm_key: BufferHandle,
    norm_query: BufferHandle,
    norm_conv: BufferHandle,
    conv: BufferHandle,
    pub hist: BufferHandle,
    pub spec_hist: BufferHandle,
    pub hist_bytes: u64,
    /// Width of the gathered rows.
    pub input: u32,
    seqs: u32,
}

impl PleWeights {
    pub fn load(
        gpu: &mut Gpu,
        g: &GgufFile,
        c: &ArchSpec,
        pl: &Ple,
        name: &impl Fn(&str) -> String,
        seqs: usize,
    ) -> Result<Self, GpuModelError> {
        let hist_bytes = (pl.kernel - 1) * pl.ngram * c.residual() * 4;
        Ok(Self {
            key: gpu.upload_or_bf16(g, &name("ple_key.weight"))?,
            value: gpu.upload_or_bf16(g, &name("ple_value.weight"))?,
            norm_key: gpu.upload_f32(g, &name("ple_norm_key.weight"))?,
            norm_query: gpu.upload_f32(g, &name("ple_norm_query.weight"))?,
            norm_conv: gpu.upload_f32(g, &name("ple_norm_conv.weight"))?,
            conv: gpu.upload_decoded(g, &name("ple_conv1d.weight"))?,
            hist: gpu.buffer(seqs * hist_bytes)?,
            spec_hist: gpu.buffer(spec_slots(seqs) * hist_bytes)?,
            hist_bytes: hist_bytes as u64,
            input: (pl.heads() * pl.dim) as u32,
            seqs: seqs as u32,
        })
    }
}

fn streams(c: &ArchSpec) -> u32 {
    c.hyper.as_ref().map_or(1, |h| h.streams) as u32
}

impl Stage {
    /// Mix the residual streams in `input` into `s.normed`, leaving the
    /// injection logits in `s.inj`.
    pub(in crate::gpu) fn hc_mix(
        &self,
        p: &mut Plan<'_>,
        m: &Mix,
        c: &ArchSpec,
        input: BufferHandle,
        post: bool,
    ) {
        let (s, mk, n) = (&self.s, &self.mk, p.n);
        let (h, st) = (c.hidden as u32, streams(c));
        let r = h * st;
        let joined = if m.split.is_some() { 0 } else { m.inject };
        let wide = m.rank + joined;
        let quant = m.down.ty != GgmlType::Bf16;
        match p.q8_slot(m.down, r).filter(|_| quant && h % 32 == 0) {
            Some(xq) => {
                p.launch(
                    p.k.group_rms_q8,
                    &[input, s.tmp, s.inj, m.norm, s.hcn, xq],
                    vec![
                        Scalar::U32(h),
                        Scalar::U32(st),
                        Scalar::F32(c.norm_eps),
                        Scalar::U32(n * r),
                        Scalar::U32(if post { st } else { 0 }),
                    ],
                    [n * st, 1, 1],
                );
                p.set_packed(s.hcn, r);
            }
            None if let Some(xh) = p.f16_slot(m.down).filter(|_| quant) => {
                p.launch(
                    mk.post_rms,
                    &[input, s.tmp, s.inj, m.norm, s.hcn, xh],
                    vec![
                        Scalar::U32(h),
                        Scalar::U32(st),
                        Scalar::F32(c.norm_eps),
                        Scalar::U32(u32::from(post)),
                    ],
                    [n * st, 1, 1],
                );
                p.set_packed(s.hcn, r);
            }
            None => {
                if post {
                    self.hc_post(p, c);
                }
                p.launch(
                    mk.group_rms,
                    &[input, m.norm, s.hcn],
                    vec![Scalar::U32(h), Scalar::U32(st), Scalar::F32(c.norm_eps)],
                    [n * st, 1, 1],
                );
            }
        }
        proj(p, mk, m.down, s.hcn, s.hlo, wide, r);
        let scale = 1.0 / st as f32;
        if let Some(w) = m.split {
            proj(p, mk, w, s.hcn, s.inj, m.inject, r);
            p.scale(s.inj, scale, n * m.inject);
        }
        let quant = m.up.ty != GgmlType::Bf16;
        match p
            .q8_slot(m.up, m.rank)
            .filter(|_| quant && m.rank.is_multiple_of(32))
        {
            Some(xq) => {
                p.launch(
                    p.k.hc_split_q8,
                    &[s.hlo, s.hlo2, s.inj, xq],
                    vec![
                        Scalar::U32(n),
                        Scalar::U32(m.rank),
                        Scalar::U32(joined),
                        Scalar::F32(scale),
                    ],
                    flat(n * wide),
                );
                p.set_packed(s.hlo2, m.rank);
            }
            None => {
                let half = p.f16_slot(m.up).filter(|_| quant);
                p.launch(
                    mk.hc_split,
                    &[s.hlo, s.hlo2, s.inj, half.unwrap_or(s.hlo2)],
                    vec![
                        Scalar::U32(n * wide),
                        Scalar::U32(m.rank),
                        Scalar::U32(joined),
                        Scalar::F32(scale),
                        Scalar::U32(u32::from(half.is_some())),
                    ],
                    flat(n * wide),
                );
                if half.is_some() {
                    p.set_packed(s.hlo2, m.rank);
                }
            }
        }
        proj(p, mk, m.up, s.hlo2, s.hgate, r, m.rank);
        p.launch(
            mk.hc_pre,
            &[s.hcn, s.hgate, s.normed],
            vec![Scalar::U32(n * h), Scalar::U32(h), Scalar::U32(st)],
            flat(n * h),
        );
    }

    /// Add the block output in `s.tmp` into every residual stream.
    pub(in crate::gpu) fn hc_post(&self, p: &mut Plan<'_>, c: &ArchSpec) {
        let (s, n) = (&self.s, p.n);
        let (h, st) = (c.hidden as u32, streams(c));
        p.launch(
            self.mk.hc_post,
            &[s.x, s.tmp, s.inj],
            vec![Scalar::U32(n * h * st), Scalar::U32(h), Scalar::U32(st)],
            flat(n * h * st),
        );
    }

    /// Fill every stream of the residual with the embedded rows in `s.tmp`.
    pub(in crate::gpu) fn hc_spread(&self, p: &mut Plan<'_>, c: &ArchSpec) {
        let (s, n) = (&self.s, p.n);
        let (h, st) = (c.hidden as u32, streams(c));
        p.launch(
            self.mk.hc_spread,
            &[s.tmp, s.x],
            vec![Scalar::U32(n * h * st), Scalar::U32(h), Scalar::U32(st)],
            flat(n * h * st),
        );
    }

    /// Add the gated n-gram embeddings in `s.ple` into the residual.
    pub(in crate::gpu) fn ple(&self, p: &mut Plan<'_>, w: &PleWeights, c: &ArchSpec, groups: u32) {
        let (s, mk, n) = (&self.s, &self.mk, p.n);
        let (h, st) = (c.hidden as u32, streams(c));
        let r = h * st;
        for (m, y, rows) in [(w.key, s.hgate, r), (w.value, s.tmp, h)] {
            match m.ty {
                GgmlType::Bf16 => bf16_proj(p, mk, m.buf, s.ple, y, rows, w.input),
                _ => p.matmul(m, s.ple, y, rows, w.input),
            }
        }
        p.launch(
            mk.ple_gate,
            &[
                s.hgate,
                s.x,
                s.tmp,
                w.norm_key,
                w.norm_query,
                w.norm_conv,
                s.inj,
                s.hcn,
            ],
            vec![Scalar::U32(h), Scalar::U32(st), Scalar::F32(c.norm_eps)],
            [n * st, 1, 1],
        );
        p.launch(
            mk.ple_conv,
            &[s.hcn, w.conv, w.hist, s.x, s.meta, s.groups, w.spec_hist],
            vec![
                Scalar::U32(r),
                Scalar::U32(MAX_DRAFT as u32),
                Scalar::U32(w.seqs),
            ],
            [r.div_ceil(256), groups, 1],
        );
    }
}
