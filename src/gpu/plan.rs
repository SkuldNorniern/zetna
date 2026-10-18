use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use zengpu_hal::{
    BackendPreference, Bindings, BufferCopyOp, BufferDesc, BufferHandle, BufferUsage, ComputeOp,
    ComputePipelineDesc, DispatchOp, GpuDevice, GpuError, MemoryUsage, PipelineHandle, Scalar,
    ShaderDesc, ShaderHandle, Submission,
};
use zengpu_spirv::ZslShader;

use super::{GpuModelError, kernels};
use crate::gguf::{GgmlType, GgufFile};
use crate::model::ModelError;

pub(super) const ARGMAX_GROUPS: u32 = 64;
/// Most sequences decoding together.
pub const MAX_BATCH: usize = 8;
/// Most rows one decode step carries: every sequence's token and drafts.
pub const MAX_ROWS: usize = 16;
/// Multi-row gemv kernels: most rows each takes, and weight rows per wave
/// (`ROWS*_W` in quant.hip).
const ROWS: [(u32, u32); 4] = [(2, 1), (4, 4), (8, 4), (16, 2)];

pub(super) const QUANTS: [(GgmlType, &str); 6] = [
    (GgmlType::Q8_0, "q8_0"),
    (GgmlType::Iq4Nl, "iq4_nl"),
    (GgmlType::Q4K, "q4_k"),
    (GgmlType::Q5K, "q5_k"),
    (GgmlType::Q6K, "q6_k"),
    (GgmlType::Iq4Xs, "iq4_xs"),
];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Weight {
    pub buf: BufferHandle,
    pub ty: GgmlType,
}

/// Owns every buffer, shader and pipeline it made and frees them on drop.
pub(super) struct Gpu {
    pub device: Arc<dyn GpuDevice>,
    /// Largest k-quant weight row, in elements, for the f16 activation scratch.
    pub cols: usize,
    buffers: Vec<BufferHandle>,
    pipelines: Vec<PipelineHandle>,
    shaders: Vec<ShaderHandle>,
}

impl Gpu {
    pub fn new(device: Arc<dyn GpuDevice>) -> Self {
        Self {
            device,
            cols: 0,
            buffers: Vec::new(),
            pipelines: Vec::new(),
            shaders: Vec::new(),
        }
    }

    pub fn buffer(&mut self, bytes: usize) -> Result<BufferHandle, GpuError> {
        let b = self.device.create_buffer(BufferDesc {
            size: bytes.next_multiple_of(4).max(4) as u64,
            usage: BufferUsage::STORAGE
                | BufferUsage::TRANSFER_SRC
                | BufferUsage::TRANSFER_DST
                | BufferUsage::READBACK,
            memory: MemoryUsage::GpuOnly,
        })?;
        self.buffers.push(b);
        Ok(b)
    }

    pub fn upload(&mut self, g: &GgufFile, name: &str) -> Result<Weight, GpuModelError> {
        let t = g.tensor(name).ok_or_else(|| ModelError::Tensor {
            name: name.to_string(),
            expected: Vec::new(),
        })?;
        if t.ty != GgmlType::F32 && !QUANTS.iter().any(|q| q.0 == t.ty) {
            return Err(GpuModelError::Tensor {
                name: name.to_string(),
                ty: t.ty,
            });
        }
        let mut raw = vec![0u8; t.size as usize];
        g.read_tensor(t, &mut raw)?;
        raw.resize(raw.len().next_multiple_of(4), 0);
        let buf = self.buffer(raw.len())?;
        self.device.write_buffer(buf, 0, &raw)?;
        if name.starts_with("blk.") && !matches!(t.ty, GgmlType::F32 | GgmlType::Q8_0) {
            self.cols = self.cols.max(t.dims[0] as usize);
        }
        Ok(Weight { buf, ty: t.ty })
    }

    pub fn upload_f32(&mut self, g: &GgufFile, name: &str) -> Result<BufferHandle, GpuModelError> {
        let w = self.upload(g, name)?;
        if w.ty != GgmlType::F32 {
            return Err(GpuModelError::Tensor {
                name: name.to_string(),
                ty: w.ty,
            });
        }
        Ok(w.buf)
    }

    pub fn shader(&mut self, src: &str) -> Result<ShaderHandle, GpuError> {
        let s = match self.device.backend() {
            BackendPreference::Cuda => self.device.create_shader(ShaderDesc::cuda_src(src))?,
            _ => self.device.create_shader(ShaderDesc::hip(src))?,
        };
        self.shaders.push(s);
        Ok(s)
    }

    pub fn pipe(
        &mut self,
        shader: ShaderHandle,
        entry: &str,
        block: u32,
    ) -> Result<PipelineHandle, GpuError> {
        let p = self.device.create_compute_pipeline(ComputePipelineDesc {
            shader,
            entry,
            block: [block, 1, 1],
        })?;
        self.pipelines.push(p);
        Ok(p)
    }

    pub fn zsl(&mut self, z: &ZslShader, block: u32) -> Result<PipelineHandle, GpuError> {
        let (shader, entry) = z.create(&*self.device)?;
        self.shaders.push(shader);
        self.pipe(shader, entry, block)
    }

    pub fn read_f32(&self, b: BufferHandle, count: usize) -> Result<Vec<f32>, GpuError> {
        let bytes = self.device.read_buffer(b, 0, (count * 4) as u64)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect())
    }

    pub fn argmax(&self, best: BufferHandle, at: BufferHandle) -> Result<u32, GpuError> {
        Ok(self.argmax_rows(best, at, 1)?[0])
    }

    pub fn argmax_rows(
        &self,
        best: BufferHandle,
        at: BufferHandle,
        rows: usize,
    ) -> Result<Vec<u32>, GpuError> {
        let g = ARGMAX_GROUPS as usize;
        let n = (g * rows * 4) as u64;
        let best = self.device.read_buffer(best, 0, n)?;
        let at = self.device.read_buffer(at, 0, n)?;
        let word = |b: &[u8], i: usize| [b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]];
        let value = |i: usize| f32::from_le_bytes(word(&best, i));
        Ok((0..rows)
            .map(|r| {
                let pick = (r * g..(r + 1) * g)
                    .max_by(|&a, &b| value(a).total_cmp(&value(b)).then(b.cmp(&a)))
                    .unwrap_or(r * g);
                u32::from_le_bytes(word(&at, pick))
            })
            .collect())
    }

    pub fn submit(&self, ops: &[Op]) -> Result<(), GpuError> {
        self.submit_async(ops)?.wait(Duration::MAX)
    }

    pub fn submit_async(&self, ops: &[Op]) -> Result<Submission, GpuError> {
        let launches: Vec<ComputeOp<'_>> = ops
            .iter()
            .map(|op| match op {
                Op::Launch {
                    pipeline,
                    buffers,
                    scalars,
                    grid,
                } => ComputeOp::Dispatch(DispatchOp {
                    pipeline: *pipeline,
                    bindings: Bindings {
                        buffers,
                        scalars,
                        textures: &[],
                        images: &[],
                    },
                    grid: *grid,
                }),
                Op::Copy(c) => ComputeOp::CopyBuffer(*c),
            })
            .collect();
        self.device.submit_compute_ops(0, &launches)
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        let d = &*self.device;
        for &b in &self.buffers {
            d.destroy_buffer(b);
        }
        for &p in &self.pipelines {
            d.destroy_pipeline(p);
        }
        for &s in &self.shaders {
            d.destroy_shader(s);
        }
    }
}

pub(super) struct Matmul {
    gemv: PipelineHandle,
    gemv_rows: [PipelineHandle; 4],
    gemv_wmma: Option<PipelineHandle>,
    gemv_silu: PipelineHandle,
    gemm: PipelineHandle,
    embed: PipelineHandle,
    gemm_q: Option<PipelineHandle>,
}

pub(super) struct Kernels {
    pub hip: ShaderHandle,
    mm: HashMap<GgmlType, Matmul>,
    to_f16: PipelineHandle,
    silu_f16: PipelineHandle,
    pub attn: PipelineHandle,
    pub combine: PipelineHandle,
    pub prefill: Option<PipelineHandle>,
    pub decode: PipelineHandle,
    pub rms: PipelineHandle,
    pub head: PipelineHandle,
    pub add: PipelineHandle,
    pub silu: PipelineHandle,
    pub store_kv: PipelineHandle,
    pub argmax: PipelineHandle,
    pub add_rms: PipelineHandle,
}

impl Kernels {
    pub fn new(gpu: &mut Gpu, head_dim: usize) -> Result<Self, GpuError> {
        let hip = gpu.shader(kernels::HIP)?;
        let wmma = gpu.pipe(hip, "gemm_wmma_q8_0", 128).is_ok();
        let mut mm = HashMap::new();
        for (ty, name) in QUANTS {
            let gemm = if wmma {
                gpu.pipe(hip, &format!("gemm_wmma_{name}"), 128)?
            } else {
                gpu.pipe(hip, &format!("gemm_{name}"), 256)?
            };
            mm.insert(
                ty,
                Matmul {
                    gemv: gpu.pipe(hip, &format!("gemv_{name}"), 256)?,
                    gemv_wmma: gpu.pipe(hip, &format!("gemv_wmma_{name}"), 128).ok(),
                    gemv_rows: [
                        gpu.pipe(hip, &format!("gemv_rows2_{name}"), 256)?,
                        gpu.pipe(hip, &format!("gemv_rows4_{name}"), 256)?,
                        gpu.pipe(hip, &format!("gemv_rows8_{name}"), 256)?,
                        gpu.pipe(hip, &format!("gemv_rows16_{name}"), 256)?,
                    ],
                    gemv_silu: gpu.pipe(hip, &format!("gemv_silu_{name}"), 256)?,
                    gemm,
                    embed: gpu.pipe(hip, &format!("embed_{name}"), 256)?,
                    gemm_q: gpu.pipe(hip, &format!("gemm_q_{name}"), 256).ok(),
                },
            );
        }
        let wide = head_dim == 256;
        Ok(Self {
            hip,
            mm,
            to_f16: gpu.pipe(hip, "to_f16", 256)?,
            silu_f16: gpu.pipe(hip, "silu_mul_f16", 256)?,
            attn: gpu.pipe(hip, "attention", 128)?,
            combine: gpu.pipe(hip, "attention_combine", 128)?,
            prefill: gpu
                .pipe(
                    hip,
                    if wide {
                        "attention_wmma_256"
                    } else {
                        "attention_wmma_128"
                    },
                    256,
                )
                .ok(),
            decode: gpu.pipe(
                hip,
                if wide {
                    "attention_decode_256"
                } else {
                    "attention_decode_128"
                },
                128,
            )?,
            rms: gpu.zsl(&kernels::RMS_NORM, 256)?,
            head: gpu.zsl(&kernels::HEAD_NORM_ROPE, 64)?,
            add: gpu.zsl(&kernels::ADD, 256)?,
            silu: gpu.zsl(&kernels::SILU_MUL, 256)?,
            store_kv: gpu.zsl(&kernels::STORE_KV, 256)?,
            argmax: gpu.zsl(&kernels::ARGMAX, 256)?,
            add_rms: gpu.zsl(&kernels::ADD_RMS_NORM, 256)?,
        })
    }

    fn mm(&self, ty: GgmlType) -> &Matmul {
        self.mm
            .get(&ty)
            .unwrap_or_else(|| &self.mm[&GgmlType::Q8_0])
    }
}

pub(super) enum Op {
    Launch {
        pipeline: PipelineHandle,
        buffers: Vec<u32>,
        scalars: Vec<Scalar>,
        grid: [u32; 3],
    },
    Copy(BufferCopyOp),
}

/// Ops of one chunk of `n` tokens.
pub(super) struct Plan<'a> {
    pub k: &'a Kernels,
    pub n: u32,
    pub ops: Vec<Op>,
    /// f16 scratch holding the prefill gemm input.
    pub half: Option<BufferHandle>,
}

pub(super) fn flat(count: u32) -> [u32; 3] {
    [count.div_ceil(256), 1, 1]
}

impl<'a> Plan<'a> {
    pub fn new(k: &'a Kernels, n: u32) -> Self {
        Self {
            k,
            n,
            ops: Vec::new(),
            half: None,
        }
    }

    pub fn launch(
        &mut self,
        pipeline: PipelineHandle,
        buffers: &[BufferHandle],
        scalars: Vec<Scalar>,
        grid: [u32; 3],
    ) {
        self.ops.push(Op::Launch {
            pipeline,
            buffers: buffers.iter().map(|b| b.index()).collect(),
            scalars,
            grid,
        });
    }

    pub fn copy_to(
        &mut self,
        src: BufferHandle,
        src_offset: u64,
        dst: BufferHandle,
        dst_offset: u64,
        len: u64,
    ) {
        self.ops.push(Op::Copy(BufferCopyOp {
            src,
            src_offset,
            dst,
            dst_offset,
            len,
        }));
    }

    pub fn copy(&mut self, src: BufferHandle, src_offset: u64, dst: BufferHandle, len: u64) {
        self.ops.push(Op::Copy(BufferCopyOp {
            src,
            src_offset,
            dst,
            dst_offset: 0,
            len,
        }));
    }

    /// `y = W x` for each `(W, y, rows)`, in one launch per weight type.
    pub fn matmuls(&mut self, mats: &[(Weight, BufferHandle, u32)], x: BufferHandle, cols: u32) {
        let mut i = 0;
        while i < mats.len() {
            let ty = mats[i].0.ty;
            let mut group = vec![mats[i]];
            i += 1;
            while i < mats.len() && mats[i].0.ty == ty && group.len() < 3 {
                group.push(mats[i]);
                i += 1;
            }
            self.matmul_group(&group, x, cols);
        }
    }

    pub fn matmul(&mut self, w: Weight, x: BufferHandle, y: BufferHandle, rows: u32, cols: u32) {
        self.matmul_group(&[(w, y, rows)], x, cols);
    }

    /// Single-row matmul regardless of chunk size, for the logits.
    pub fn gemv(&mut self, w: Weight, x: BufferHandle, y: BufferHandle, rows: u32, cols: u32) {
        let n = self.n;
        self.n = 1;
        self.matmul(w, x, y, rows, cols);
        self.n = n;
    }

    fn matmul_group(&mut self, mats: &[(Weight, BufferHandle, u32)], x: BufferHandle, cols: u32) {
        let n = self.n;
        let m = self.k.mm(mats[0].0.ty);
        if let Some((gemm, xh)) = self.wide(mats[0].0.ty) {
            self.launch(
                self.k.to_f16,
                &[x, xh],
                vec![Scalar::U32(n * cols)],
                flat((n * cols).div_ceil(8)),
            );
            self.gemm(gemm, mats, xh, cols);
            return;
        }
        let at = |i: usize| mats.get(i).copied().unwrap_or((mats[0].0, mats[0].1, 0));
        let (w, y, r): (Vec<_>, Vec<_>, Vec<_>) =
            (0..3)
                .map(at)
                .fold((vec![], vec![], vec![]), |mut acc, (w, y, r)| {
                    acc.0.push(w.buf);
                    acc.1.push(y);
                    acc.2.push(r);
                    acc
                });
        let rows_gemv = n as usize <= MAX_ROWS;
        let class = ROWS.iter().position(|&(cap, _)| n <= cap).unwrap_or(3);
        let wmma = m.gemv_wmma.filter(|_| rows_gemv && n > ROWS[2].0);
        let per = match n {
            _ if wmma.is_some() => 64,
            1 => 8,
            _ if rows_gemv => 8 * ROWS[class].1,
            _ => 64,
        };
        let blocks: u32 = r.iter().map(|r| r.div_ceil(per)).sum();
        let mut scalars: Vec<Scalar> = r.iter().map(|&r| Scalar::U32(r)).collect();
        if n > 1 {
            scalars.push(Scalar::U32(n));
        }
        scalars.push(Scalar::U32(cols));
        let (pipe, groups) = match n {
            _ if let Some(p) = wmma => (p, 1),
            1 => (m.gemv, 1),
            _ if rows_gemv => (m.gemv_rows[class], 1),
            _ => (m.gemm, n.div_ceil(64)),
        };
        self.launch(
            pipe,
            &[w[0], w[1], w[2], x, y[0], y[1], y[2]],
            scalars,
            [blocks, groups, 1],
        );
    }

    /// Fused-dequant gemm and the f16 input scratch, when this chunk is wide.
    fn wide(&self, ty: GgmlType) -> Option<(PipelineHandle, BufferHandle)> {
        let gemm = self.k.mm(ty).gemm_q?;
        (self.n as usize > MAX_ROWS && ty != GgmlType::Q8_0).then_some((gemm, self.half?))
    }

    fn gemm(
        &mut self,
        gemm: PipelineHandle,
        mats: &[(Weight, BufferHandle, u32)],
        xh: BufferHandle,
        cols: u32,
    ) {
        let n = self.n;
        for &(w, y, rows) in mats {
            self.launch(
                gemm,
                &[w.buf, xh, y],
                vec![Scalar::U32(n), Scalar::U32(rows), Scalar::U32(cols)],
                [n.div_ceil(128) * rows.div_ceil(128), 1, 1],
            );
        }
    }

    /// `y = W (silu(gate) * up)`; one token fuses the activation into the gemv.
    pub fn down(
        &mut self,
        w: Weight,
        [gate, up, act]: [BufferHandle; 3],
        y: BufferHandle,
        rows: u32,
        cols: u32,
    ) {
        if self.n == 1 {
            let p = self.k.mm(w.ty).gemv_silu;
            self.launch(
                p,
                &[w.buf, gate, up, y],
                vec![Scalar::U32(rows), Scalar::U32(cols)],
                [rows.div_ceil(8), 1, 1],
            );
        } else if let Some((gemm, xh)) = self.wide(w.ty) {
            let count = self.n * cols;
            self.launch(
                self.k.silu_f16,
                &[gate, up, xh],
                vec![Scalar::U32(count)],
                flat(count.div_ceil(8)),
            );
            self.gemm(gemm, &[(w, y, rows)], xh, cols);
        } else {
            let count = self.n * cols;
            self.launch(
                self.k.silu,
                &[gate, up, act],
                vec![Scalar::U32(count)],
                flat(count),
            );
            self.matmul(w, act, y, rows, cols);
        }
    }

    pub fn embed(&mut self, w: Weight, ids: BufferHandle, out: BufferHandle, hidden: u32) {
        let p = self.k.mm(w.ty).embed;
        let n = self.n;
        self.launch(
            p,
            &[w.buf, ids, out],
            vec![Scalar::U32(n), Scalar::U32(hidden)],
            flat(n * hidden / 32),
        );
    }

    pub fn rms(
        &mut self,
        x: BufferHandle,
        w: BufferHandle,
        out: BufferHandle,
        width: u32,
        rows: u32,
        eps: f32,
    ) {
        self.launch(
            self.k.rms,
            &[x, w, out],
            vec![Scalar::U32(width), Scalar::F32(eps)],
            [rows, 1, 1],
        );
    }

    pub fn add_rms(
        &mut self,
        x: BufferHandle,
        y: BufferHandle,
        w: BufferHandle,
        out: BufferHandle,
        width: u32,
        eps: f32,
    ) {
        let rows = self.n;
        self.launch(
            self.k.add_rms,
            &[x, y, w, out],
            vec![Scalar::U32(width), Scalar::F32(eps)],
            [rows, 1, 1],
        );
    }

    pub fn add(&mut self, x: BufferHandle, y: BufferHandle, count: u32) {
        self.launch(self.k.add, &[x, y], vec![Scalar::U32(count)], flat(count));
    }

    /// Per-row argmax of `rows` logit rows, reduced on the host.
    pub fn argmax(
        &mut self,
        logits: BufferHandle,
        best: BufferHandle,
        at: BufferHandle,
        vocab: u32,
        rows: u32,
    ) {
        let per = vocab.div_ceil(ARGMAX_GROUPS);
        self.launch(
            self.k.argmax,
            &[logits, best, at],
            vec![
                Scalar::U32(vocab),
                Scalar::U32(per),
                Scalar::U32(ARGMAX_GROUPS),
            ],
            [ARGMAX_GROUPS, rows, 1],
        );
    }
}
