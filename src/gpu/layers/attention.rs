use zengpu::hal::{BufferHandle, Scalar};

use super::super::GpuModelError;
use super::super::engine::KvFormat;
use super::super::plan::{Gpu, MAX_ROWS, Plan, Weight, flat};
use super::super::stage::{Shape, Stage};
use super::MixerKernels;
use crate::arch::Attention;
use crate::gguf::{GgmlType, GgufFile};
use crate::model::ModelError;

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
    pub qsa: Option<Qsa>,
}

/// Block-sparse selection: bf16 indexer projections and the norms of the
/// pooled keys and the queries.
pub(in crate::gpu) struct Qsa {
    k_proj: BufferHandle,
    q_proj: BufferHandle,
    k_norm: BufferHandle,
    q_norm: BufferHandle,
    pub heads: u32,
    /// Input width of the projections.
    pub cols: u32,
    /// Blocks a query keeps once it sees more.
    pub top: u32,
}

/// Width of a cached raw indexer key; `qsa.hip` is written for it.
pub(in crate::gpu) const QSA_DIM: usize = 128;
const QSA_ROPE: usize = 64;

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
            qsa: match &spec.indexer {
                Some(ix) => {
                    if ix.dim != QSA_DIM || ix.block != 4 || spec.rope_dims != QSA_ROPE {
                        return Err(ModelError::UnsupportedArchitecture(format!(
                            "sparse attention with {}-dim keys, blocks of {}, {}-dim rope",
                            ix.dim, ix.block, spec.rope_dims
                        ))
                        .into());
                    }
                    let dims = |n: &str| g.tensor(&name(n)).map(|t| t.dims.clone());
                    let (kd, qd) = (dims("indexer.k_proj.weight"), dims("indexer.q_proj.weight"));
                    let cols = match (kd.as_deref(), qd.as_deref()) {
                        (Some(&[c, k]), Some(&[c2, q]))
                            if c == c2
                                && k == QSA_DIM as u64
                                && q == (ix.heads * QSA_DIM) as u64 =>
                        {
                            c as u32
                        }
                        _ => {
                            return Err(ModelError::Tensor {
                                name: name("indexer.q_proj.weight"),
                                expected: vec![0, (ix.heads * QSA_DIM) as u64],
                            }
                            .into());
                        }
                    };
                    Some(Qsa {
                        cols,
                        k_proj: gpu.upload_as(g, &name("indexer.k_proj.weight"), GgmlType::Bf16)?,
                        q_proj: gpu.upload_as(g, &name("indexer.q_proj.weight"), GgmlType::Bf16)?,
                        k_norm: gpu.upload_f32(g, &name("indexer.k_norm.weight"))?,
                        q_norm: gpu.upload_f32(g, &name("indexer.q_norm.weight"))?,
                        heads: ix.heads as u32,
                        top: (ix.budget / ix.block) as u32,
                    })
                }
                None => None,
            },
        })
    }

    /// Bytes of one cached token's raw indexer key.
    pub fn qkey_row(&self) -> usize {
        if self.qsa.is_some() { QSA_DIM * 2 } else { 0 }
    }

    /// Bytes of one cached token's keys and of its values.
    pub fn kv_row(&self) -> (usize, usize) {
        self.format
            .row_bytes(self.spec.kv_heads * self.spec.head_dim)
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
        let sparse = self.qsa_select(p, a, hidden, eps, shape, meta, table, maxp);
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
            q => p.launch(
                p.k.store_quant(q),
                &[s.k, s.v, keys, values, meta, table],
                vec![
                    Scalar::U32(n * kvd / 32),
                    Scalar::U32(kvd),
                    Scalar::U32(maxp),
                    Scalar::U32(ring),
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
                format: a.format,
                sparse,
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

impl Stage {
    /// Stores the rows' raw indexer keys and, when some row sees more full
    /// blocks than it keeps, scores the blocks and picks the kept ones.
    #[allow(clippy::too_many_arguments)]
    fn qsa_select(
        &self,
        p: &mut Plan<'_>,
        a: &AttnWeights,
        hidden: u32,
        eps: f32,
        shape: Shape,
        meta: BufferHandle,
        table: BufferHandle,
        maxp: u32,
    ) -> Option<(BufferHandle, u32, u32)> {
        let (x, qs) = (a.qsa.as_ref()?, self.qsa.as_ref()?);
        let cache = self.qkeys[a.kv]?;
        let (s, n, mk) = (&self.s, p.n, &self.mk);
        let dim = QSA_DIM as u32;
        bf16_proj(p, mk, x.k_proj, s.normed, qs.k, dim, hidden);
        p.launch(
            mk.qsa_store,
            &[qs.k, cache, meta, table],
            vec![Scalar::U32(n * dim), Scalar::U32(dim), Scalar::U32(maxp)],
            flat(n * dim),
        );
        let end = shape
            .prefill
            .map_or(0, |(_, pos)| pos + n - shape.decode)
            .max(shape.len);
        if end / 4 <= x.top {
            return None;
        }
        let qd = x.heads * dim;
        bf16_proj(p, mk, x.q_proj, s.normed, qs.q, qd, hidden);
        let c = &a.spec;
        let rope = [dim, x.heads, QSA_ROPE as u32];
        p.norm_rope(qs.q, Some(x.q_norm), None, meta, rope, c.rope_base, eps);
        p.launch(
            mk.qsa_score,
            &[qs.q, cache, x.k_norm, meta, table, qs.score],
            vec![
                Scalar::U32(maxp),
                Scalar::U32(x.heads),
                Scalar::U32(qs.pools),
                Scalar::U32(x.top),
                Scalar::F32(c.rope_base),
                Scalar::F32(eps),
            ],
            [(end / 4).div_ceil(8), n, 1],
        );
        p.launch(
            mk.qsa_select,
            &[qs.score, qs.keep, meta],
            vec![
                Scalar::U32(qs.pools),
                Scalar::U32(qs.words),
                Scalar::U32(x.top),
            ],
            [n, 1, 1],
        );
        Some((qs.keep, qs.words, x.top))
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
    /// Element format of the cache rows.
    pub format: KvFormat,
    /// Kept blocks, words per row and blocks kept, when a row may attend
    /// sparsely.
    pub sparse: Option<(BufferHandle, u32, u32)>,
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
    let (keep, words, top) = a.sparse.unwrap_or((table, 0, u32::MAX));
    let sel = [Scalar::U32(words), Scalar::U32(top)];
    let prefill_rows = p.n - a.decode;
    let by_row = a.format != KvFormat::F16
        && prefill_rows > 0
        && a.prefill.is_some()
        && k.prefill(a.d, a.format).is_none();
    let (rows, len) = match (by_row, a.prefill) {
        (true, Some((_, pos))) => (p.n, a.len.max(pos + prefill_rows)),
        _ => (a.decode, a.len),
    };
    if let Some(per) = (k.spread * MAX_ROWS as u32).checked_div(rows) {
        let span = if a.window > 0 { len.min(a.window) } else { len };
        let most = per.clamp(1, k.spread);
        let split = span.div_ceil(most).next_multiple_of(32).max(32);
        let splits = span.div_ceil(split);
        let (pipe, g, split_pipe) = k.decode(a.d, a.group, a.format);
        let mut scalars = vec![
            Scalar::U32(a.maxp),
            Scalar::U32(a.heads),
            Scalar::U32(a.group),
            Scalar::U32(a.kv_stride),
            Scalar::U32(split),
            Scalar::F32(a.scale),
        ];
        scalars.extend(tail);
        scalars.extend(sel);
        let pipe = match split_pipe.filter(|_| splits > 1) {
            Some(sp) => {
                scalars.push(Scalar::U32(splits));
                sp
            }
            None => pipe,
        };
        p.launch(
            pipe,
            &[q, keys, values, out, part, meta, table, keep],
            scalars,
            [a.kv_heads * a.group.div_ceil(g), rows, splits],
        );
        if splits > 1 {
            p.launch(
                k.combine,
                &[part, out],
                vec![Scalar::U32(a.d), Scalar::U32(a.heads), Scalar::U32(splits)],
                [a.heads, rows, 1],
            );
        }
    }
    let n = prefill_rows;
    let Some((toff, pos)) = a.prefill.filter(|_| n > 0 && !by_row) else {
        return;
    };
    let first = Scalar::U32(a.decode);
    if let Some((prefill, rows)) = k.prefill(a.d, a.format) {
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
        scalars.extend(sel);
        p.launch(
            prefill,
            &[q, keys, values, out, table, keep],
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
        scalars.extend(sel);
        p.launch(
            k.attn,
            &[q, keys, values, out, part, table, keep],
            scalars,
            [a.heads, n, 1],
        );
    }
}

/// `y[row]` = bf16 `w` (`rows` by `cols`) times `x[row]` for each of the plan's rows.
pub(super) fn bf16_proj(
    p: &mut Plan<'_>,
    mk: &MixerKernels,
    w: BufferHandle,
    x: BufferHandle,
    y: BufferHandle,
    rows: u32,
    cols: u32,
) {
    let n = p.n;
    if n as usize > MAX_ROWS && cols.is_multiple_of(16) {
        p.tiled_gemm(mk.gemm_bf16, x, w, y, rows, cols);
    } else {
        p.launch(
            mk.gemv_bf16,
            &[w, x, y],
            vec![Scalar::U32(rows), Scalar::U32(cols)],
            [rows.div_ceil(8), n, 1],
        );
    }
}

#[cfg(test)]
mod tests {
    use zengpu::hal::Scalar;

    use super::super::super::plan::{Gpu, Kernels, Plan, flat};
    use super::super::super::test_setup;
    use super::{AttnShape, KvFormat, attention};

    #[test]
    fn kv8_attention_matches_cpu() {
        let Some((_path, devices, _gpu)) =
            test_setup("lmstudio-community/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf")
        else {
            return;
        };
        let mut gpu = Gpu::new(devices[0].clone());
        let k = Kernels::new(&mut gpu, &[], &[]).unwrap();
        let (d, group, n) = (128usize, 2usize, 80usize);
        let wave = |i: usize, f: f32| ((i as f32 * f).sin() * 1.7).fract();
        let keys: Vec<f32> = (0..n * d)
            .map(|i| wave(i, 0.37) * if i % d == 5 { 20.0 } else { 2.0 })
            .collect();
        let values: Vec<f32> = (0..n * d).map(|i| wave(i, 0.73)).collect();
        let q: Vec<f32> = (0..n * group * d).map(|i| wave(i, 1.31)).collect();
        let scale = 1.0 / (d as f32).sqrt();
        let want = |row: usize, h: usize| -> Vec<f32> {
            let qh = &q[(row * group + h) * d..][..d];
            let s: Vec<f32> = (0..=row)
                .map(|t| {
                    qh.iter()
                        .zip(&keys[t * d..][..d])
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        * scale
                })
                .collect();
            let m = s.iter().copied().fold(f32::MIN, f32::max);
            let p: Vec<f32> = s.iter().map(|x| (x - m).exp()).collect();
            let l: f32 = p.iter().sum();
            (0..d)
                .map(|i| (0..=row).map(|t| p[t] * values[t * d + i]).sum::<f32>() / l)
                .collect()
        };
        let upload = |gpu: &mut Gpu, words: Vec<[u8; 4]>| {
            let b = gpu.buffer(words.len() * 4).unwrap();
            gpu.device.write_buffer(b, 0, &words.concat()).unwrap();
            b
        };
        let f32s = |v: &[f32]| v.iter().map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        let u32s = |v: &[u32]| v.iter().map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        let (kb, vb, qb) = (
            upload(&mut gpu, f32s(&keys)),
            upload(&mut gpu, f32s(&values)),
            upload(&mut gpu, f32s(&q)),
        );
        let meta: Vec<u32> = (0..n as u32).flat_map(|p| [p, 0]).collect();
        let (mb, tb) = (
            upload(&mut gpu, u32s(&meta)),
            upload(&mut gpu, u32s(&[1, 0])),
        );
        let last = upload(&mut gpu, u32s(&[n as u32 - 1, 0]));
        let last_q = upload(&mut gpu, f32s(&q[(n - 1) * group * d..]));
        let kc = gpu.buffer(2 * 64 * d * 2).unwrap();
        let vc = gpu.buffer(2 * 64 * d * 2).unwrap();
        let out = gpu.buffer(n * group * d * 4).unwrap();
        let part = gpu.buffer(group * 64 * (d + 2) * 4).unwrap();
        let shape = AttnShape {
            decode: 0,
            prefill: Some((0, 0)),
            maxp: 2,
            heads: group as u32,
            kv_heads: 1,
            d: d as u32,
            group: group as u32,
            kv_stride: d as u32,
            scale,
            len: n as u32,
            window: 0,
            ring: 0,
            format: KvFormat::Q8,
            sparse: None,
        };
        let mut p = Plan::new(&k, n as u32);
        let groups = (n * d / 32) as u32;
        let args = vec![
            Scalar::U32(groups),
            Scalar::U32(d as u32),
            Scalar::U32(2),
            Scalar::U32(0),
        ];
        p.launch(
            k.store_quant(KvFormat::Q8),
            &[kb, vb, kc, vc, mb, tb],
            args,
            flat(groups),
        );
        attention(&mut p, qb, kc, vc, out, part, mb, tb, shape);
        gpu.submit(&p.ops).unwrap();
        let prefill = gpu.read_f32(out, n * group * d).unwrap();
        let mut p = Plan::new(&k, 1);
        let decode_shape = AttnShape {
            decode: 1,
            prefill: None,
            ..shape
        };
        attention(&mut p, last_q, kc, vc, out, part, last, tb, decode_shape);
        gpu.submit(&p.ops).unwrap();
        let decode = gpu.read_f32(out, group * d).unwrap();
        let mut worst = 0f32;
        for row in [0, 63, 64, n - 1] {
            for h in 0..group {
                for (i, w) in want(row, h).into_iter().enumerate() {
                    worst = worst.max((prefill[(row * group + h) * d + i] - w).abs());
                    if row == n - 1 {
                        worst = worst.max((decode[h * d + i] - w).abs());
                    }
                }
            }
        }
        assert!(worst < 0.02, "kv8 attention off by {worst}");
    }
}
