use zengpu_hal::{BufferHandle, Scalar};

use super::super::GpuModelError;
use super::super::plan::{Gpu, Plan, Weight, flat};
use super::super::stage::{Shape, Stage};
use crate::arch::Attention;
use crate::gguf::GgufFile;

pub(in crate::gpu) const MAX_SPLITS: u32 = 64;

pub(in crate::gpu) struct AttnWeights {
    pub spec: Attention,
    q: Weight,
    k: Weight,
    v: Weight,
    o: Weight,
    q_norm: BufferHandle,
    k_norm: BufferHandle,
    /// Index of this layer's paged keys and values in `Stage::kv`.
    pub kv: usize,
}

impl AttnWeights {
    pub fn load(
        gpu: &mut Gpu,
        g: &GgufFile,
        spec: &Attention,
        name: impl Fn(&str) -> String,
        kv: usize,
    ) -> Result<Self, GpuModelError> {
        Ok(Self {
            spec: spec.clone(),
            q: gpu.upload(g, &name("attn_q.weight"))?,
            k: gpu.upload(g, &name("attn_k.weight"))?,
            v: gpu.upload(g, &name("attn_v.weight"))?,
            o: gpu.upload(g, &name("attn_output.weight"))?,
            q_norm: gpu.upload_f32(g, &name("attn_q_norm.weight"))?,
            k_norm: gpu.upload_f32(g, &name("attn_k_norm.weight"))?,
            kv,
        })
    }

    /// Bytes of one cached token's keys or values.
    pub fn kv_row(&self) -> usize {
        self.spec.kv_heads * self.spec.head_dim * 2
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
        if c.gate {
            p.matmuls(
                &[(a.q, s.qg, 2 * qd), (a.k, s.k, kvd), (a.v, s.v, kvd)],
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
                    Scalar::U32(c.rope_dims as u32),
                    Scalar::F32(c.rope_base),
                    Scalar::F32(eps),
                ],
                [n * (heads + kv_heads), 1, 1],
            );
        } else {
            p.matmuls(
                &[(a.q, s.q, qd), (a.k, s.k, kvd), (a.v, s.v, kvd)],
                s.normed,
                hidden,
            );
            p.launch(
                p.k.head,
                &[s.q, a.q_norm, s.k, a.k_norm, meta],
                vec![
                    Scalar::U32(d),
                    Scalar::U32(heads),
                    Scalar::U32(kv_heads),
                    Scalar::F32(c.rope_base),
                    Scalar::F32(eps),
                ],
                [n * (heads + kv_heads), 1, 1],
            );
        }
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
                heads,
                kv_heads,
                d,
                group: heads / kv_heads,
                kv_stride: kvd,
                scale: c.scale,
                len: shape.len,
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
