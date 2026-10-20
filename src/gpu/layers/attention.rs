use zengpu_hal::{BufferHandle, Scalar};

use super::super::GpuModelError;
use super::super::engine::KvFormat;
use super::super::plan::{Gpu, Plan, Weight, flat};
use super::super::stage::{Shape, Stage};
use crate::arch::Attention;
use crate::gguf::GgufFile;

pub(in crate::gpu) const MAX_SPLITS: u32 = 64;

pub(in crate::gpu) struct AttnWeights {
    pub spec: Attention,
    q: Weight,
    k: Weight,
    v: Option<Weight>,
    o: Weight,
    q_norm: BufferHandle,
    k_norm: BufferHandle,
    factors: Option<BufferHandle>,
    /// Index of this layer's keys and values in `Stage::kv`.
    pub kv: usize,
    /// Ring of this many cached tokens per sequence for windowed layers.
    pub ring: Option<usize>,
    pub format: KvFormat,
}

impl AttnWeights {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        gpu: &mut Gpu,
        g: &GgufFile,
        spec: &Attention,
        name: impl Fn(&str) -> String,
        kv: usize,
        factors: Option<BufferHandle>,
        ring: usize,
        format: KvFormat,
    ) -> Result<Self, GpuModelError> {
        Ok(Self {
            spec: spec.clone(),
            q: gpu.upload(g, &name("attn_q.weight"))?,
            k: gpu.upload(g, &name("attn_k.weight"))?,
            v: if spec.v_from_k {
                None
            } else {
                Some(gpu.upload(g, &name("attn_v.weight"))?)
            },
            o: gpu.upload(g, &name("attn_output.weight"))?,
            q_norm: gpu.upload_f32(g, &name("attn_q_norm.weight"))?,
            k_norm: gpu.upload_f32(g, &name("attn_k_norm.weight"))?,
            factors: factors.filter(|_| spec.rope_factors),
            kv,
            ring: spec.window.map(|_| ring),
            format,
        })
    }

    /// Bytes of one cached token's keys or values.
    pub fn kv_row(&self) -> usize {
        let width = self.spec.kv_heads * self.spec.head_dim;
        match self.format {
            KvFormat::F16 => width * 2,
            KvFormat::Q8 => width + 2 * (width / 32),
        }
    }
}

impl Stage {
    pub(in crate::gpu) fn attention(
        &self,
        p: &mut Plan<'_>,
        a: &AttnWeights,
        hidden: u32,
        eps: f32,
        shape: Shape,
        meta: BufferHandle,
    ) {
        let (s, n, c) = (&self.s, p.n, &a.spec);
        let (keys, values) = self.kv[a.kv];
        let d = c.head_dim as u32;
        let (heads, kv_heads) = (c.heads as u32, c.kv_heads as u32);
        let (qd, kvd) = (heads * d, kv_heads * d);
        let rope = c.rope_dims as u32;
        if c.gate {
            p.matmuls(
                &[
                    (a.q, s.qg, 2 * qd),
                    (a.k, s.k, kvd),
                    (a.v.unwrap_or(a.k), s.v, kvd),
                ],
                s.normed,
                hidden,
            );
            p.launch(
                self.mk.split,
                &[s.qg, s.q, a.q_norm, s.k, a.k_norm, meta],
                vec![
                    Scalar::U32(d),
                    Scalar::U32(heads),
                    Scalar::U32(kv_heads),
                    Scalar::U32(rope),
                    Scalar::F32(c.rope_base),
                    Scalar::F32(eps),
                ],
                [n * (heads + kv_heads), 1, 1],
            );
        } else {
            let mut mats = vec![(a.q, s.q, qd), (a.k, s.k, kvd)];
            mats.extend(a.v.map(|v| (v, s.v, kvd)));
            p.matmuls(&mats, s.normed, hidden);
            if a.v.is_none() {
                p.copy_to(s.k, 0, s.v, 0, u64::from(n * kvd) * 4);
            }
            let (base, f) = (c.rope_base, a.factors);
            p.norm_rope(s.q, Some(a.q_norm), f, meta, [d, heads, rope], base, eps);
            p.norm_rope(s.k, Some(a.k_norm), f, meta, [d, kv_heads, rope], base, eps);
            if c.v_norm {
                p.norm_rope(s.v, None, None, meta, [d, kv_heads, 0], 0.0, eps);
            }
        }
        let (table, maxp) = match a.ring {
            Some(r) => (self.ring_table, (r / super::super::engine::PAGE) as u32),
            None => (self.table, shape.maxp),
        };
        let ring = a.ring.unwrap_or(0) as u32;
        match a.format {
            KvFormat::F16 => p.launch(
                p.k.store_kv,
                &[s.k, s.v, keys, values, meta, table],
                vec![
                    Scalar::U32(n * kvd),
                    Scalar::U32(kvd),
                    Scalar::U32(maxp),
                    Scalar::U32(ring),
                ],
                flat(n * kvd),
            ),
            KvFormat::Q8 => p.launch(
                p.k.store_kv8,
                &[s.k, s.v, keys, values, meta, table],
                vec![
                    Scalar::U32(n * kvd / 32),
                    Scalar::U32(kvd),
                    Scalar::U32(maxp),
                    Scalar::U32(ring),
                    Scalar::U32(32),
                ],
                flat(n * kvd / 32),
            ),
        }
        attention(
            p,
            s.q,
            keys,
            values,
            s.attn,
            s.part,
            meta,
            table,
            AttnShape {
                decode: shape.decode,
                prefill: shape.prefill.map(|(seq, pos)| (seq * maxp, pos)),
                maxp,
                heads,
                kv_heads,
                d,
                group: heads / kv_heads,
                kv_stride: kvd,
                scale: c.scale,
                len: shape.len,
                window: c.window.unwrap_or(0) as u32,
                ring,
                q8: a.format == KvFormat::Q8,
            },
        );
        if c.gate {
            p.launch(
                self.mk.sigmoid_gate,
                &[s.attn, s.qg],
                vec![Scalar::U32(n * qd), Scalar::U32(d)],
                flat(n * qd),
            );
        }
        p.matmul(a.o, s.attn, s.tmp, hidden, qd);
    }
}

#[derive(Clone, Copy)]
pub(in crate::gpu) struct AttnShape {
    /// Leading rows that each continue their own sequence at the position
    /// `meta` gives.
    pub decode: u32,
    /// Page table offset and start position of the rows after them, which
    /// all continue one sequence.
    pub prefill: Option<(u32, u32)>,
    /// Page table row length.
    pub maxp: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub d: u32,
    pub group: u32,
    pub kv_stride: u32,
    pub scale: f32,
    /// Longest decode row's sequence length.
    pub len: u32,
    /// Keys a query sees, 0 for all before it.
    pub window: u32,
    /// Cache slots per sequence when the cache is a ring, else 0.
    pub ring: u32,
    /// The cache is kv8 rows, see `KvFormat::Q8`.
    pub q8: bool,
}

/// Causal attention of the chunk's queries over the f16 cache.
#[allow(clippy::too_many_arguments)]
pub(in crate::gpu) fn attention(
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
    let k = p.k;
    let tail = [Scalar::U32(a.window), Scalar::U32(a.ring)];
    if a.decode > 0 {
        let span = if a.window > 0 {
            a.len.min(a.window)
        } else {
            a.len
        };
        let split = span.div_ceil(MAX_SPLITS).next_multiple_of(32).max(32);
        let splits = span.div_ceil(split);
        let (pipe, g) = k.decode(a.d, a.group, a.q8);
        let mut scalars = vec![
            Scalar::U32(a.maxp),
            Scalar::U32(a.heads),
            Scalar::U32(a.group),
            Scalar::U32(a.kv_stride),
            Scalar::U32(split),
            Scalar::F32(a.scale),
        ];
        scalars.extend(tail);
        p.launch(
            pipe,
            &[q, keys, values, out, part, meta, table],
            scalars,
            [a.kv_heads * a.group.div_ceil(g), a.decode, splits],
        );
        if splits > 1 {
            p.launch(
                k.combine,
                &[part, out],
                vec![Scalar::U32(a.d), Scalar::U32(a.heads), Scalar::U32(splits)],
                [a.heads, a.decode, 1],
            );
        }
    }
    let n = p.n - a.decode;
    let Some((toff, pos)) = a.prefill.filter(|_| n > 0) else {
        return;
    };
    let first = Scalar::U32(a.decode);
    if let Some((prefill, rows)) = k.prefill(a.d, a.q8) {
        let mut scalars = vec![
            Scalar::U32(toff),
            Scalar::U32(pos),
            Scalar::U32(n),
            Scalar::U32(a.heads),
            Scalar::U32(a.group),
            Scalar::U32(a.kv_stride),
            Scalar::F32(a.scale),
        ];
        scalars.extend(tail);
        scalars.push(first);
        p.launch(
            prefill,
            &[q, keys, values, out, table],
            scalars,
            [a.heads, n.div_ceil(rows), 1],
        );
    } else {
        let mut scalars = vec![
            Scalar::U32(toff),
            Scalar::U32(pos),
            Scalar::U32(a.d),
            Scalar::U32(a.heads),
            Scalar::U32(a.group),
            Scalar::U32(a.kv_stride),
            Scalar::U32(u32::MAX),
            Scalar::F32(a.scale),
        ];
        scalars.extend(tail);
        scalars.push(first);
        p.launch(
            k.attn,
            &[q, keys, values, out, part, table],
            scalars,
            [a.heads, n, 1],
        );
    }
}
