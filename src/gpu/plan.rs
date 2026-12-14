use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;
use std::time::Duration;

use zengpu::compute::kernels as small;
use zengpu::hal::{
    BackendPreference, Bindings, BufferCopyOp, BufferDesc, BufferHandle, BufferUsage, ComputeOp,
    ComputePipelineDesc, DispatchOp, GpuDevice, GpuError, MemoryUsage, PipelineHandle, Scalar,
    ShaderDesc, ShaderHandle, Submission,
};
use zengpu::shader::{ZslShader, create_zsl};

use super::engine::KvFormat;
use super::layers::{Moe, MoeKernels, MoeScratch};
use super::{GpuModelError, kernels};
use crate::arch::Act;
use crate::gguf::{GgmlType, GgufFile};
use crate::model::ModelError;
use crate::quant::dequantize;

/// Work groups to spread one row of split work over when the device does
/// not report its compute units.
const SPREAD_UNKNOWN: u32 = 64;
/// Most sequences decoding together.
pub const MAX_BATCH: usize = 8;
/// Most rows one decode step carries: every sequence's token and drafts.
pub const MAX_ROWS: usize = 16;
/// Multi-row gemv kernels: most rows each takes, and weight rows per wave
/// (`ROWS*_W` in quant.hip).
const ROWS: [(u32, u32); 4] = [(2, 1), (4, 4), (8, 4), (16, 2)];
/// Most rows each int8-dot gemv takes; each block covers 16 weight rows.
const Q8_ROWS: [u32; 5] = [1, 2, 4, 8, 16];

pub(super) const QUANTS: [(GgmlType, &str); 7] = [
    (GgmlType::Q8_0, "q8_0"),
    (GgmlType::Q5_0, "q5_0"),
    (GgmlType::Iq4Nl, "iq4_nl"),
    (GgmlType::Q4K, "q4_k"),
    (GgmlType::Q5K, "q5_k"),
    (GgmlType::Q6K, "q6_k"),
    (GgmlType::Iq4Xs, "iq4_xs"),
];

/// Types the expert gemv reads a stacked expert tensor in.
pub(super) const EXPERT_QUANTS: [(GgmlType, &str); 7] = [
    (GgmlType::Q8_0, "q8_0"),
    (GgmlType::Q5_0, "q5_0"),
    (GgmlType::Q4K, "q4_k"),
    (GgmlType::Q6K, "q6_k"),
    (GgmlType::Iq3Xxs, "iq3_xxs"),
    (GgmlType::Iq3S, "iq3_s"),
    (GgmlType::Iq4Xs, "iq4_xs"),
];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Weight {
    pub buf: BufferHandle,
    pub ty: GgmlType,
}

fn buffer_desc(bytes: usize) -> BufferDesc {
    BufferDesc {
        size: bytes.next_multiple_of(4).max(4) as u64,
        usage: BufferUsage::STORAGE
            | BufferUsage::TRANSFER_SRC
            | BufferUsage::TRANSFER_DST
            | BufferUsage::READBACK,
        memory: MemoryUsage::GpuOnly,
    }
}

/// Owns every buffer, shader and pipeline it made and frees them on drop.
pub(super) struct Gpu {
    pub device: Arc<dyn GpuDevice>,
    /// Work groups one row of split attention or argmax spreads over, two
    /// per compute unit.
    pub spread: u32,
    /// Largest k-quant weight row, in elements, for the f16 activation scratch.
    pub cols: usize,
    /// Stacked expert tensors go to host memory, and `Tier` keeps copies of
    /// some on the device.
    pub spill: bool,
    buffers: Vec<BufferHandle>,
    pipelines: Vec<PipelineHandle>,
    shaders: Vec<ShaderHandle>,
}

impl Gpu {
    pub fn new(device: Arc<dyn GpuDevice>) -> Self {
        let spread = match device.limits().compute_units {
            0 => SPREAD_UNKNOWN,
            cu => (2 * cu).next_power_of_two().clamp(16, 256),
        };
        Self {
            device,
            spread,
            cols: 0,
            spill: false,
            buffers: Vec::new(),
            pipelines: Vec::new(),
            shaders: Vec::new(),
        }
    }

    pub fn buffer(&mut self, bytes: usize) -> Result<BufferHandle, GpuError> {
        let b = self.device.create_buffer(buffer_desc(bytes))?;
        self.buffers.push(b);
        Ok(b)
    }

    /// A buffer in host memory that the device reads in place, only slower,
    /// for weights the device cannot hold.
    pub(super) fn host_buffer(&mut self, bytes: usize) -> Result<BufferHandle, GpuError> {
        let b = self.device.create_buffer(BufferDesc {
            memory: MemoryUsage::Host,
            ..buffer_desc(bytes)
        })?;
        self.buffers.push(b);
        Ok(b)
    }

    pub fn upload(&mut self, g: &GgufFile, name: &str) -> Result<Weight, GpuModelError> {
        self.upload_rows(g, name, None)
    }

    /// Upload only rows `rows` of matrix `name`, or all of it.
    pub fn upload_rows(
        &mut self,
        g: &GgufFile,
        name: &str,
        rows: Option<Range<usize>>,
    ) -> Result<Weight, GpuModelError> {
        self.upload_typed(g, name, rows, &QUANTS)
    }

    /// Like `upload`, and a bf16 matrix as it is, for `bf16_proj`.
    pub fn upload_or_bf16(&mut self, g: &GgufFile, name: &str) -> Result<Weight, GpuModelError> {
        let ty = GgmlType::Bf16;
        match g.tensor(name) {
            Some(t) if t.ty == ty => Ok(Weight {
                buf: self.upload_as(g, name, ty)?,
                ty,
            }),
            _ => self.upload(g, name),
        }
    }

    /// A stacked expert tensor, in a type of `EXPERT_QUANTS`. When `spill`
    /// is set only its type is checked, and `Tier` places it later.
    pub fn upload_experts(&mut self, g: &GgufFile, name: &str) -> Result<Weight, GpuModelError> {
        if !self.spill {
            return self.upload_typed(g, name, None, &EXPERT_QUANTS);
        }
        let ty = g.tensor(name).map(|t| t.ty);
        match ty.filter(|ty| EXPERT_QUANTS.iter().any(|q| q.0 == *ty)) {
            Some(ty) => Ok(Weight {
                buf: self.buffer(4)?,
                ty,
            }),
            None => Err(match ty {
                Some(ty) => GpuModelError::Tensor {
                    name: name.to_string(),
                    ty,
                },
                None => ModelError::Tensor {
                    name: name.to_string(),
                    expected: Vec::new(),
                }
                .into(),
            }),
        }
    }

    /// Upload rows `rows` of `name`, or all of it, when it is f32 or a type
    /// of `quants`; to host memory the device reads in place with `host`.
    fn upload_typed(
        &mut self,
        g: &GgufFile,
        name: &str,
        rows: Option<Range<usize>>,
        quants: &[(GgmlType, &str)],
    ) -> Result<Weight, GpuModelError> {
        let t = g.tensor(name).ok_or_else(|| ModelError::Tensor {
            name: name.to_string(),
            expected: Vec::new(),
        })?;
        if t.ty != GgmlType::F32 && !quants.iter().any(|q| q.0 == t.ty) {
            return Err(GpuModelError::Tensor {
                name: name.to_string(),
                ty: t.ty,
            });
        }
        let mut raw = vec![0u8; t.size as usize];
        g.read_tensor(t, &mut raw)?;
        if let Some(r) = rows {
            let count = t.dims.get(1).copied().unwrap_or(1).max(1);
            if r.start > r.end || r.end as u64 > count {
                return Err(ModelError::Tensor {
                    name: name.to_string(),
                    expected: vec![t.dims[0], r.end as u64],
                }
                .into());
            }
            let row = raw.len() / count as usize;
            raw = raw[r.start * row..r.end * row].to_vec();
        }
        raw.resize(raw.len().next_multiple_of(4), 0);
        let buf = self.buffer(raw.len())?;
        self.device.write_buffer(buf, 0, &raw)?;
        if name.starts_with("blk.") && !matches!(t.ty, GgmlType::F32 | GgmlType::Q8_0) {
            self.cols = self.cols.max(t.dims[0] as usize);
        }
        Ok(Weight { buf, ty: t.ty })
    }

    /// The raw bytes of a tensor that must be of type `ty`.
    pub fn upload_as(
        &mut self,
        g: &GgufFile,
        name: &str,
        ty: GgmlType,
    ) -> Result<BufferHandle, GpuModelError> {
        let t = g.tensor(name).ok_or_else(|| ModelError::Tensor {
            name: name.to_string(),
            expected: Vec::new(),
        })?;
        if t.ty != ty {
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
        Ok(buf)
    }

    /// A tensor of any type the CPU can decode, as f32.
    pub fn upload_decoded(
        &mut self,
        g: &GgufFile,
        name: &str,
    ) -> Result<BufferHandle, GpuModelError> {
        let t = g.tensor(name).ok_or_else(|| ModelError::Tensor {
            name: name.to_string(),
            expected: Vec::new(),
        })?;
        let mut raw = vec![0u8; t.size as usize];
        g.read_tensor(t, &mut raw)?;
        let count: u64 = t.dims.iter().product();
        let mut out = vec![0f32; count as usize];
        dequantize(t.ty, &raw, &mut out).map_err(|_| GpuModelError::Tensor {
            name: name.to_string(),
            ty: t.ty,
        })?;
        let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
        let buf = self.buffer(bytes.len())?;
        self.device.write_buffer(buf, 0, &bytes)?;
        Ok(buf)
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

    /// A kernel from ZSL text, lowered for this device.
    pub fn zsl_text(&mut self, src: &str, block: u32) -> Result<PipelineHandle, GpuError> {
        let (shader, entry) = create_zsl(&*self.device, src)?;
        self.shaders.push(shader);
        self.pipe(shader, &entry, block)
    }

    pub fn zsl(&mut self, z: &ZslShader, block: u32) -> Result<PipelineHandle, GpuError> {
        let (shader, entry) = z.create(&*self.device)?;
        self.shaders.push(shader);
        self.pipe(shader, entry, block)
    }

    pub fn read_f32(&self, b: BufferHandle, count: usize) -> Result<Vec<f32>, GpuError> {
        let bytes = self.device.read_buffer(b, 0, (count * 4) as u64)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect())
    }

    pub fn argmax_rows(
        &self,
        best: BufferHandle,
        at: BufferHandle,
        rows: usize,
    ) -> Result<Vec<u32>, GpuError> {
        Ok(self
            .argmax_best(best, at, rows)?
            .into_iter()
            .map(|b| b.1)
            .collect())
    }

    /// Largest logit of each row and its index, the lowest index on ties.
    pub fn argmax_best(
        &self,
        best: BufferHandle,
        at: BufferHandle,
        rows: usize,
    ) -> Result<Vec<(f32, u32)>, GpuError> {
        let g = self.spread as usize;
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
                (value(pick), u32::from_le_bytes(word(&at, pick)))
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
    /// Int8-dot gemv per row class of `Q8_ROWS`, for types that have it.
    gemv_q8: Option<[PipelineHandle; 5]>,
    gemm: PipelineHandle,
    embed: PipelineHandle,
    gemm_q: Option<PipelineHandle>,
}

pub(super) struct Kernels {
    /// The native HIP module, on HIP devices only.
    native: Option<ShaderHandle>,
    pub spread: u32,
    mm: HashMap<GgmlType, Matmul>,
    to_f16: PipelineHandle,
    quantize_q8: PipelineHandle,
    glu: PipelineHandle,
    glu_f16: PipelineHandle,
    glu_q8: PipelineHandle,
    pub group_rms_q8: PipelineHandle,
    pub hc_split_q8: PipelineHandle,
    moe_gather_q8: PipelineHandle,
    norm_rope: PipelineHandle,
    post_add: PipelineHandle,
    scale: PipelineHandle,
    gemv_f32: PipelineHandle,
    softcap: PipelineHandle,
    pub attn: PipelineHandle,
    pub combine: PipelineHandle,
    /// Prefill attention per cache format and head dim, and the query rows
    /// each block takes.
    prefill: Vec<(KvFormat, u32, PipelineHandle, u32)>,
    /// Decode attention per cache format, head dim and query heads per block, and the form for
    /// split launches when it differs (ZSL takes the split count as a last scalar).
    decode: Vec<(KvFormat, u32, u32, PipelineHandle, Option<PipelineHandle>)>,
    /// Quantizing cache writers per format.
    store_q: Vec<(KvFormat, PipelineHandle)>,
    pub rms: PipelineHandle,
    pub add: PipelineHandle,
    pub store_kv: PipelineHandle,
    pub argmax: PipelineHandle,
    /// Router and pair sort for 128 and for 256 experts.
    moe_logits: PipelineHandle,
    f32_gemm: PipelineHandle,
    split_sum: PipelineHandle,

    moe_combine: PipelineHandle,
    moe_tally: PipelineHandle,
    /// Expert gemv per type of `EXPERT_QUANTS`.
    moe_gemv: HashMap<GgmlType, PipelineHandle>,
    /// Expert gemms for q4_k and q6_k on devices with the wmma kernels.
    moe_gemm: Option<(PipelineHandle, PipelineHandle)>,
    moe_gather_h: PipelineHandle,
    pub add_rms: PipelineHandle,
}

/// The native HIP matmuls for every quant type.
fn native_matmuls(gpu: &mut Gpu, hip: ShaderHandle) -> Result<HashMap<GgmlType, Matmul>, GpuError> {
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
                gemv_q8: Q8_ROWS
                    .map(|r| gpu.pipe(hip, &format!("gemv_q8_{r}_{name}"), 256).ok())
                    .into_iter()
                    .collect::<Option<Vec<_>>>()
                    .and_then(|v| v.try_into().ok()),
                gemm,
                embed: gpu.pipe(hip, &format!("embed_{name}"), 256)?,
                gemm_q: gpu.pipe(hip, &format!("gemm_q_{name}"), 256).ok(),
            },
        );
    }
    Ok(mm)
}

/// ZSL matmuls for the quant types in `types`, lowered for this device.
fn portable_matmuls(
    gpu: &mut Gpu,
    types: &[GgmlType],
) -> Result<HashMap<GgmlType, Matmul>, GpuError> {
    let mut mm = HashMap::new();
    for (ty, _) in QUANTS
        .into_iter()
        .filter(|q| types.contains(&q.0) || q.0 == GgmlType::Q8_0)
    {
        let rows = ROWS.map(|(r, w)| gpu.zsl_text(&kernels::matvec(ty, r, w, true), 256));
        let [r2, r4, r8, r16] = rows;
        mm.insert(
            ty,
            Matmul {
                gemv: gpu.zsl_text(&kernels::matvec(ty, 1, 1, false), 256)?,
                gemv_rows: [r2?, r4?, r8?, r16?],
                gemv_wmma: None,
                gemv_silu: gpu.zsl_text(&kernels::gemv_silu(ty), 256)?,
                gemv_q8: match ty {
                    GgmlType::Q8_0 | GgmlType::Q5_0 | GgmlType::Q4K | GgmlType::Q6K => Some(
                        Q8_ROWS
                            .map(|r| gpu.zsl_text(&kernels::gemv_q8(ty, r), 256))
                            .into_iter()
                            .collect::<Result<Vec<_>, _>>()?
                            .try_into()
                            .map_err(|_| GpuError::Unsupported("gemv_q8 rows".into()))?,
                    ),
                    _ => None,
                },
                gemm: gpu.zsl_text(&kernels::gemm(ty), 256)?,
                embed: gpu.zsl_text(&kernels::embed(ty), 256)?,
                gemm_q: None,
            },
        );
    }
    Ok(mm)
}

/// A kernel's portable form: a `zsl!` const or ZSL text.
enum Zsl<'a> {
    Const(&'a ZslShader),
    Text(String),
}

impl Gpu {
    /// The native HIP entry `name` when `native` is set, else the ZSL kernel.
    fn either(
        &mut self,
        native: Option<ShaderHandle>,
        name: &str,
        block: u32,
        zsl: Zsl<'_>,
    ) -> Result<PipelineHandle, GpuError> {
        match (native, zsl) {
            (Some(hip), _) => self.pipe(hip, name, block),
            (None, Zsl::Const(z)) => self.zsl(z, block),
            (None, Zsl::Text(t)) => self.zsl_text(&t, block),
        }
    }
}

impl Kernels {
    /// Kernels for a model whose quantized weights are of `types` and stacked experts of
    /// `experts`. HIP takes the native kernels; every other backend the ZSL ones, quant kernels
    /// built only for those types.
    pub fn new(gpu: &mut Gpu, types: &[GgmlType], experts: &[GgmlType]) -> Result<Self, GpuError> {
        let native = match gpu.device.backend() {
            BackendPreference::Hip => Some(gpu.shader(kernels::HIP)?),
            _ => None,
        };
        let mm = match native {
            Some(hip) => native_matmuls(gpu, hip)?,
            None => portable_matmuls(gpu, types)?,
        };
        let caps = gpu.device.compute_caps();
        let (mut prefill, mut decode, mut store_q) = (Vec::new(), Vec::new(), Vec::new());
        for f in KvFormat::ALL {
            let t = f.tag();
            for (d, rows) in [(128, 64), (256, 64), (512, 32)] {
                let pipe = match native {
                    Some(hip) => gpu
                        .pipe(hip, &format!("attention_wmma{t}_{d}"), 256)
                        .ok()
                        .map(|p| (p, rows)),
                    None => match kernels::Tile::pick(d, &caps) {
                        Some(tile) => Some((
                            gpu.zsl_text(&kernels::attention_prefill(f, tile), 256)?,
                            tile.rows(),
                        )),
                        None => None,
                    },
                };
                if let Some((p, rows)) = pipe {
                    prefill.push((f, d, p, rows));
                }
            }
            for (d, g) in [(128, 8), (256, 8), (256, 2), (512, 4)] {
                let (p, split) = match native {
                    Some(hip) => (
                        gpu.pipe(hip, &format!("attention_decode{t}_{d}_{g}"), 128)?,
                        None,
                    ),
                    None => (
                        gpu.zsl_text(&kernels::attention_decode(d, g, f, false), 128)?,
                        Some(gpu.zsl_text(&kernels::attention_decode(d, g, f, true), 128)?),
                    ),
                };
                decode.push((f, d, g, p, split));
            }
            if let Some(src) = kernels::store_kv(f) {
                let name = format!("store_kv{t}");
                store_q.push((f, gpu.either(native, &name, 256, Zsl::Text(src))?));
            }
        }
        let moe_gemm = match native {
            Some(hip) => gpu
                .pipe(hip, "moe_gemm_q4_k", 128)
                .ok()
                .zip(gpu.pipe(hip, "moe_gemm_q6_k", 128).ok()),
            None => {
                let mut pair = |matrix: bool| -> Result<_, GpuError> {
                    Ok((
                        gpu.zsl_text(&kernels::moe_gemm(GgmlType::Q4K, matrix), 128)?,
                        gpu.zsl_text(&kernels::moe_gemm(GgmlType::Q6K, matrix), 128)?,
                    ))
                };
                Some(pair(true).or_else(|_| pair(false))?)
            }
        };
        let mut moe_gemv = HashMap::new();
        for (ty, name) in EXPERT_QUANTS {
            let pipe = match native {
                Some(hip) => gpu.pipe(hip, &format!("moe_gemv_{name}"), 256)?,
                None if !experts.contains(&ty) => continue,
                None => match ty {
                    GgmlType::Q8_0 | GgmlType::Q5_0 | GgmlType::Q4K | GgmlType::Q6K => {
                        gpu.zsl_text(&kernels::moe_gemv(ty), 256)?
                    }
                    _ => return Err(GpuError::Unsupported(format!("{name} experts off hip"))),
                },
            };
            moe_gemv.insert(ty, pipe);
        }
        let n = native;
        Ok(Self {
            spread: gpu.spread,
            native,
            mm,
            to_f16: gpu.zsl(&small::TO_F16, 256)?,
            quantize_q8: gpu.either(n, "quantize_q8", 256, Zsl::Text(kernels::quantize_q8()))?,
            glu: gpu.either(n, "glu", 256, Zsl::Text(kernels::glu(false)))?,
            glu_f16: gpu.zsl(&small::GLU_F16, 256)?,
            glu_q8: gpu.either(n, "glu_q8", 256, Zsl::Text(kernels::glu(true)))?,
            group_rms_q8: gpu.either(
                n,
                "group_rms_q8",
                1024,
                Zsl::Text(kernels::group_rms_q8()),
            )?,
            hc_split_q8: gpu.either(n, "hc_split_q8", 256, Zsl::Text(kernels::hc_split_q8()))?,
            moe_gather_q8: gpu.either(
                n,
                "moe_gather_q8",
                256,
                Zsl::Text(kernels::moe_gather_q8()),
            )?,
            norm_rope: gpu.either(n, "norm_rope", 128, Zsl::Const(&kernels::NORM_ROPE))?,
            post_add: gpu.either(n, "post_add", 256, Zsl::Const(&kernels::POST_ADD))?,
            scale: gpu.either(n, "scale", 256, Zsl::Const(&kernels::SCALE))?,
            gemv_f32: gpu.zsl(&kernels::GEMV_F32, 256)?,
            softcap: gpu.either(n, "softcap", 256, Zsl::Const(&kernels::SOFTCAP))?,
            attn: gpu.either(n, "attention", 128, Zsl::Text(kernels::attention(false)))?,
            combine: gpu.either(
                n,
                "attention_combine",
                128,
                Zsl::Text(kernels::attention_combine()),
            )?,
            prefill,
            decode,
            store_q,
            rms: gpu.zsl(&kernels::RMS_NORM, 256)?,
            add: gpu.zsl(&kernels::ADD, 256)?,
            store_kv: gpu.zsl(&kernels::STORE_KV, 256)?,
            moe_logits: gpu.either(n, "moe_logits", 256, Zsl::Const(&kernels::MOE_LOGITS))?,
            f32_gemm: gpu.zsl(&kernels::F32_GEMM, 256)?,
            split_sum: gpu.zsl(&small::SUM_SLICES, 256)?,
            moe_combine: gpu.either(n, "moe_combine", 256, Zsl::Const(&kernels::MOE_COMBINE))?,
            moe_tally: gpu.either(n, "moe_tally", 256, Zsl::Const(&kernels::MOE_COUNT))?,
            moe_gemv,
            moe_gemm,
            moe_gather_h: gpu.either(n, "moe_gather_h", 256, Zsl::Const(&kernels::MOE_GATHER_H))?,
            argmax: gpu.zsl(&kernels::ARGMAX, 256)?,
            add_rms: gpu.zsl(&kernels::ADD_RMS_NORM, 256)?,
        })
    }

    /// The native HIP entry `name` when the device runs native kernels, else the ZSL kernel.
    pub fn pick(
        &self,
        gpu: &mut Gpu,
        name: &str,
        block: u32,
        zsl: &ZslShader,
    ) -> Result<PipelineHandle, GpuError> {
        gpu.either(self.native, name, block, Zsl::Const(zsl))
    }

    /// [`Kernels::pick`] with ZSL text.
    pub fn pick_text(
        &self,
        gpu: &mut Gpu,
        name: &str,
        block: u32,
        zsl: String,
    ) -> Result<PipelineHandle, GpuError> {
        gpu.either(self.native, name, block, Zsl::Text(zsl))
    }

    /// Prefill attention over `format` rows for head dim `d` and the query
    /// rows per block.
    pub fn prefill(&self, d: u32, format: KvFormat) -> Option<(PipelineHandle, u32)> {
        self.prefill
            .iter()
            .find(|p| p.0 == format && p.1 == d)
            .map(|&(_, _, p, rows)| (p, rows))
    }

    /// Writer of quantized `format` cache rows.
    pub fn store_quant(&self, format: KvFormat) -> PipelineHandle {
        self.store_q
            .iter()
            .find(|s| s.0 == format)
            .map_or(self.store_kv, |s| s.1)
    }

    /// Decode attention for head dim `d` serving `group` query heads per
    /// kv head, and the query heads each block takes.
    pub fn decode(
        &self,
        d: u32,
        group: u32,
        format: KvFormat,
    ) -> (PipelineHandle, u32, Option<PipelineHandle>) {
        let want = match d {
            512 => 4,
            256 if group <= 2 => 2,
            _ => 8,
        };
        let mut table = self.decode.iter().filter(|e| e.0 == format);
        let first = table.clone().next().unwrap_or(&self.decode[0]);
        table
            .find(|e| e.1 == d && e.2 == want)
            .map_or((first.3, first.2, first.4), |&(_, _, g, p, split)| {
                (p, g, split)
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
    /// f32 scratch for the partial sums of a gemm split along `cols`.
    pub part: Option<BufferHandle>,
    /// Input whose packed form `half` holds, int8 for gemv rows and f16 for
    /// wide chunks, with its width, row count, and the op count right after
    /// it was written; valid only while no other op has run since.
    packed: Option<(BufferHandle, u32, u32, usize)>,
    /// Whether the host runs the host slot experts of spilled layers.
    pub cold: bool,
    pub cuts: Vec<Cut>,
}

/// Routed experts of one spilled layer past ops up to `at`. Either ops up
/// to `mid` run the device slot experts while the host runs the host slot
/// ones, or ops from `mid` to `join` run them all on the device. Ops from
/// `join` add the host sum in `cpu`, zero in the second case, to the output.
pub(super) struct Cut {
    pub at: usize,
    pub mid: usize,
    pub join: usize,
    pub tally: BufferHandle,
    /// The layer's routed ids, their weights and its input rows, in turn.
    pub pack: BufferHandle,
    pub cpu: BufferHandle,
    pub top_k: u32,
    pub hidden: u32,
    pub ffn: u32,
    pub act: Act,
    pub types: [GgmlType; 3],
}

/// Workgroups below which a prefill gemm splits along `cols`.
const SPLIT_TILES: u32 = 32;

/// [`SPLIT_TILES`] for the fp32 tiled gemms, which need more workgroups.
const SPLIT_TILED: u32 = 128;

/// Capacity of `Plan::part` in floats.
pub(super) const PART_FLOATS: u32 = 1 << 20;

/// Bytes of one expert's `rows x cols` matrix in 256-weight blocks.
pub(super) fn expert_bytes(ty: GgmlType, rows: u32, cols: u32) -> u32 {
    rows * (cols / ty.block_elems() as u32) * ty.block_bytes() as u32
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
            part: None,
            packed: None,
            cold: false,
            cuts: Vec::new(),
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

    /// Where a producer may leave its output quantized for a following
    /// matmul by `w` over `cols`, when that matmul takes the int8 path.
    pub fn q8_slot(&self, w: Weight, cols: u32) -> Option<BufferHandle> {
        self.half.filter(|_| {
            self.k.mm(w.ty).gemv_q8.is_some()
                && self.n <= Q8_ROWS[4]
                && cols.is_multiple_of(32)
                && self.wide(w.ty).is_none()
        })
    }

    /// The f16 slot a wide gemm over `w` reads its input from.
    pub fn f16_slot(&self, w: Weight) -> Option<BufferHandle> {
        self.wide(w.ty).map(|(_, xh)| xh)
    }

    /// The last op left `x` packed in the `q8_slot` or `f16_slot`.
    pub fn set_packed(&mut self, x: BufferHandle, cols: u32) {
        self.packed = Some((x, cols, self.n, self.ops.len()));
    }

    pub fn matmul(&mut self, w: Weight, x: BufferHandle, y: BufferHandle, rows: u32, cols: u32) {
        self.matmul_group(&[(w, y, rows)], x, cols);
    }

    fn matmul_group(&mut self, mats: &[(Weight, BufferHandle, u32)], x: BufferHandle, cols: u32) {
        let n = self.n;
        if mats.iter().any(|m| m.0.ty == GgmlType::F32) {
            for &(w, y, rows) in mats {
                match w.ty {
                    GgmlType::F32 => self.launch(
                        self.k.gemv_f32,
                        &[w.buf, x, y],
                        vec![Scalar::U32(rows), Scalar::U32(cols)],
                        [rows.div_ceil(8), n, 1],
                    ),
                    _ => self.matmul_group(&[(w, y, rows)], x, cols),
                }
            }
            return;
        }
        let m = self.k.mm(mats[0].0.ty);
        if let Some((gemm, xh)) = self.wide(mats[0].0.ty) {
            if self.packed != Some((x, cols, n, self.ops.len())) {
                self.launch(
                    self.k.to_f16,
                    &[x, xh],
                    vec![Scalar::U32(n * cols)],
                    flat((n * cols).div_ceil(8)),
                );
            }
            self.gemm(gemm, mats, xh, cols);
            self.packed = Some((x, cols, n, self.ops.len()));
            return;
        }
        let at = |i: usize| mats.get(i).copied().unwrap_or((mats[0].0, mats[0].1, 0));
        let q8 = m.gemv_q8.zip(self.half).filter(|_| n <= Q8_ROWS[4]);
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
            _ if q8.is_some() => 16 * rows_per_wave(mats[0].0.ty, cols),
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
        if let Some((pipes, xq)) = q8 {
            if self.packed != Some((x, cols, n, self.ops.len())) {
                self.launch(
                    self.k.quantize_q8,
                    &[x, xq],
                    vec![Scalar::U32(n), Scalar::U32(cols)],
                    flat(n * cols),
                );
            }
            if n == 1 {
                scalars.insert(3, Scalar::U32(n));
            }
            let class = Q8_ROWS.iter().position(|&cap| n <= cap).unwrap_or(4);
            self.launch(
                pipes[class],
                &[w[0], w[1], w[2], xq, y[0], y[1], y[2]],
                scalars,
                [blocks, 1, 1],
            );
            self.packed = Some((x, cols, n, self.ops.len()));
            return;
        }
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
            let tiles = n.div_ceil(128) * rows.div_ceil(128);
            let (parts, part) = self.split(tiles, SPLIT_TILES, n * rows, cols, 256);
            self.launch(
                gemm,
                &[w.buf, xh, y, part.unwrap_or(y)],
                vec![Scalar::U32(n), Scalar::U32(rows), Scalar::U32(cols)],
                [tiles, parts, 1],
            );
            self.sum_parts(y, part, n * rows, parts);
        }
    }

    /// `y[row][col]` = `x` row dot `w` row over `h` for `p.n` rows, with a
    /// generated tiled gemm `pipe` such as `F32_GEMM`.
    pub fn tiled_gemm(
        &mut self,
        pipe: PipelineHandle,
        x: BufferHandle,
        w: BufferHandle,
        y: BufferHandle,
        cols: u32,
        h: u32,
    ) {
        let rows = self.n;
        let grid = [cols.div_ceil(64), rows.div_ceil(64)];
        let (parts, part) = self.split(grid[0] * grid[1], SPLIT_TILED, rows * cols, h, 16);
        self.launch(
            pipe,
            &[x, w, y, part.unwrap_or(y)],
            vec![
                Scalar::U32(rows),
                Scalar::U32(cols),
                Scalar::U32(h),
                Scalar::U32(parts),
            ],
            [grid[0], grid[1], parts],
        );
        self.sum_parts(y, part, rows * cols, parts);
    }

    /// Slices of `k`, a multiple of `unit`, to split a gemm of `tiles`
    /// workgroups and `outputs` floats into to reach `target` workgroups, and
    /// the scratch for slices past the first.
    fn split(
        &self,
        tiles: u32,
        target: u32,
        outputs: u32,
        k: u32,
        unit: u32,
    ) -> (u32, Option<BufferHandle>) {
        let Some(part) = self.part else {
            return (1, None);
        };
        let mut parts = 1;
        while tiles * parts < target
            && k.is_multiple_of(parts * 2 * unit)
            && (2 * parts - 1) * outputs <= PART_FLOATS
        {
            parts *= 2;
        }
        (parts, (parts > 1).then_some(part))
    }

    fn sum_parts(&mut self, y: BufferHandle, part: Option<BufferHandle>, outputs: u32, parts: u32) {
        if let Some(part) = part {
            self.launch(
                self.k.split_sum,
                &[y, part],
                vec![Scalar::U32(outputs), Scalar::U32(parts - 1)],
                flat(outputs.div_ceil(8)),
            );
        }
    }

    /// Routed experts of `x` (`n` rows of `hidden`) into `out`: route each
    /// row to its `top_k` experts, sort the pairs by expert so each expert's
    /// weights are read once, run gate, up and down on its run, and sum the
    /// weighted outputs per row.
    #[allow(clippy::too_many_arguments)]
    pub fn moe(
        &mut self,
        m: &Moe,
        mo: MoeKernels,
        sc: &MoeScratch,
        x: BufferHandle,
        out: BufferHandle,
        hidden: u32,
        ffn: u32,
        top_k: u32,
        func: Act,
    ) {
        let (n, pairs) = (self.n, self.n * top_k);
        let act = Scalar::U32(u32::from(func == Act::GeluTanh));
        if n as usize > MAX_ROWS && hidden.is_multiple_of(16) {
            self.tiled_gemm(self.k.f32_gemm, x, m.router, sc.gate, m.experts, hidden);
        } else {
            self.launch(
                self.k.moe_logits,
                &[x, m.router, sc.gate],
                vec![Scalar::U32(hidden), Scalar::U32(m.experts)],
                [m.experts.div_ceil(8), n, 1],
            );
        }
        self.launch(
            mo.route,
            &[sc.gate, sc.ids, sc.wts],
            vec![Scalar::U32(top_k), Scalar::U32(m.experts)],
            [n, 1, 1],
        );
        if let Some(tally) = m.tally {
            self.launch(
                self.k.moe_tally,
                &[sc.ids, tally],
                vec![Scalar::U32(pairs)],
                flat(pairs),
            );
        }
        let kinds = [m.gate.ty, m.up.ty, m.down.ty];
        if let (true, Some(tally)) = (self.cold, m.tally) {
            let ids = u64::from(pairs) * 4;
            self.copy_to(sc.ids, 0, sc.pack, 0, ids);
            self.copy_to(sc.wts, 0, sc.pack, ids, ids);
            self.copy_to(x, 0, sc.pack, 2 * ids, u64::from(n * hidden) * 4);
            self.launch(
                mo.group,
                &[sc.ids, sc.order, sc.pos, sc.start],
                vec![Scalar::U32(pairs), Scalar::U32(m.experts)],
                [1, 1, 1],
            );
            let held = m.hot.is_some();
            let at = self.ops.len();
            self.moe_rows(
                m,
                sc,
                x,
                out,
                hidden,
                ffn,
                top_k,
                act,
                if held { 2 } else { 3 },
            );
            let mid = self.ops.len();
            self.moe_rows(m, sc, x, out, hidden, ffn, top_k, act, u32::from(held));
            let join = self.ops.len();
            self.add(out, sc.cpu, n * hidden);
            self.cuts.push(Cut {
                at,
                mid,
                join,
                tally,
                pack: sc.pack,
                cpu: sc.cpu,
                top_k,
                hidden,
                ffn,
                act: func,
                types: kinds,
            });
            return;
        }
        if n as usize > MAX_ROWS {
            self.launch(
                mo.count,
                &[sc.ids, sc.count],
                vec![Scalar::U32(pairs)],
                flat(pairs),
            );
            self.launch(
                mo.scan,
                &[sc.count, sc.start],
                vec![Scalar::U32(m.experts)],
                [1, 1, 1],
            );
            self.launch(
                mo.place,
                &[sc.ids, sc.start, sc.count, sc.order, sc.pos],
                vec![Scalar::U32(pairs), Scalar::U32(m.experts)],
                flat(pairs),
            );
        } else {
            self.launch(
                mo.group,
                &[sc.ids, sc.order, sc.pos, sc.start],
                vec![Scalar::U32(pairs), Scalar::U32(m.experts)],
                [1, 1, 1],
            );
        }
        let gemm = self.k.moe_gemm.filter(|_| {
            m.hot.is_none()
                && n as usize > MAX_ROWS
                && hidden.is_multiple_of(64)
                && ffn.is_multiple_of(64)
                && kinds
                    .iter()
                    .all(|t| matches!(t, GgmlType::Q4K | GgmlType::Q6K))
        });
        if let Some(pipes) = gemm {
            self.launch(
                self.k.moe_gather_h,
                &[x, sc.order, sc.xh],
                vec![Scalar::U32(pairs), Scalar::U32(top_k), Scalar::U32(hidden)],
                flat(pairs * hidden),
            );
            self.moe_gemm(
                m, pipes, m.gate, sc.xh, sc.gate, sc.start, ffn, hidden, pairs,
            );
            self.moe_gemm(m, pipes, m.up, sc.xh, sc.up, sc.start, ffn, hidden, pairs);
            self.launch(
                self.k.glu_f16,
                &[sc.gate, sc.up, sc.xh],
                vec![Scalar::U32(pairs * ffn), act],
                flat((pairs * ffn).div_ceil(8)),
            );
            self.moe_gemm(m, pipes, m.down, sc.xh, sc.dn, sc.start, hidden, ffn, pairs);
            self.launch(
                self.k.moe_combine,
                &[sc.dn, sc.wts, sc.pos, out],
                vec![Scalar::U32(n), Scalar::U32(top_k), Scalar::U32(hidden)],
                flat(n * hidden),
            );
            return;
        }
        let mapped = u32::from(m.hot.is_some());
        self.moe_rows(m, sc, x, out, hidden, ffn, top_k, act, mapped);
    }

    /// Groups the routed pairs of few rows by expert, runs the int8 expert
    /// gemvs with `mapped` as `moe_gemv` takes it, and sums them into `out`.
    #[allow(clippy::too_many_arguments)]
    fn moe_rows(
        &mut self,
        m: &Moe,
        sc: &MoeScratch,
        x: BufferHandle,
        out: BufferHandle,
        hidden: u32,
        ffn: u32,
        top_k: u32,
        act: Scalar,
        mapped: u32,
    ) {
        let (n, pairs) = (self.n, self.n * top_k);
        self.launch(
            self.k.moe_gather_q8,
            &[x, sc.order, sc.xq],
            vec![Scalar::U32(pairs), Scalar::U32(top_k), Scalar::U32(hidden)],
            flat(pairs * hidden),
        );
        self.moe_matmul(m, 0, sc.xq, sc.gate, sc.start, ffn, hidden, pairs, mapped);
        self.moe_matmul(m, 1, sc.xq, sc.up, sc.start, ffn, hidden, pairs, mapped);
        self.launch(
            self.k.glu_q8,
            &[sc.gate, sc.up, sc.gate, sc.xq2],
            vec![Scalar::U32(pairs * ffn), act],
            flat(pairs * ffn),
        );
        self.moe_matmul(m, 2, sc.xq2, sc.dn, sc.start, hidden, ffn, pairs, mapped);
        self.launch(
            self.k.moe_combine,
            &[sc.dn, sc.wts, sc.pos, out],
            vec![Scalar::U32(n), Scalar::U32(top_k), Scalar::U32(hidden)],
            flat(n * hidden),
        );
    }

    /// Per expert `y[run] = W_e x[run]` over the sorted f16 pairs in `xh`.
    #[allow(clippy::too_many_arguments)]
    fn moe_gemm(
        &mut self,
        m: &Moe,
        pipes: (PipelineHandle, PipelineHandle),
        w: Weight,
        xh: BufferHandle,
        y: BufferHandle,
        start: BufferHandle,
        rows: u32,
        cols: u32,
        pairs: u32,
    ) {
        let pipe = match w.ty {
            GgmlType::Q6K => pipes.1,
            _ => pipes.0,
        };
        self.launch(
            pipe,
            &[w.buf, xh, y, start],
            vec![
                Scalar::U32(rows),
                Scalar::U32(cols),
                Scalar::U32(expert_bytes(w.ty, rows, cols)),
                Scalar::U32(m.experts),
            ],
            [rows.div_ceil(64), pairs.min(m.experts), 1],
        );
    }

    /// Per expert `y[run] = W_e x[run]` over the sorted pairs in `xq`, for
    /// `W` the gate, up or down matrix `mat` of `m`.
    #[allow(clippy::too_many_arguments)]
    fn moe_matmul(
        &mut self,
        m: &Moe,
        mat: usize,
        xq: BufferHandle,
        y: BufferHandle,
        start: BufferHandle,
        rows: u32,
        cols: u32,
        pairs: u32,
        mapped: u32,
    ) {
        let w = [m.gate, m.up, m.down][mat];
        let blocks = expert_bytes(w.ty, rows, cols);
        // Without device slots the kernel reads neither buffer.
        let (hot, map) = m.hot.map_or((w.buf, start), |h| (h.mats[mat], h.map));
        self.launch(
            self.k.moe_gemv[&w.ty],
            &[w.buf, xq, y, start, hot, map],
            vec![
                Scalar::U32(rows),
                Scalar::U32(cols),
                Scalar::U32(pairs),
                Scalar::U32(blocks),
                Scalar::U32(m.experts),
                Scalar::U32(mapped),
            ],
            [
                rows.div_ceil(16 * rows_per_wave(w.ty, cols)),
                pairs.min(m.experts),
                1,
            ],
        );
    }

    /// `y = W (act(gate) * up)`; one token fuses silu into the gemv.
    #[allow(clippy::too_many_arguments)]
    pub fn down(
        &mut self,
        w: Weight,
        [gate, up, act]: [BufferHandle; 3],
        y: BufferHandle,
        rows: u32,
        cols: u32,
        func: Act,
    ) {
        let code = Scalar::U32(u32::from(func == Act::GeluTanh));
        let count = self.n * cols;
        if self.n == 1 && func == Act::Silu && self.k.mm(w.ty).gemv_q8.is_none() {
            let p = self.k.mm(w.ty).gemv_silu;
            self.launch(
                p,
                &[w.buf, gate, up, y],
                vec![Scalar::U32(rows), Scalar::U32(cols)],
                [rows.div_ceil(8), 1, 1],
            );
        } else if let Some((gemm, xh)) = self.wide(w.ty) {
            self.launch(
                self.k.glu_f16,
                &[gate, up, xh],
                vec![Scalar::U32(count), code],
                flat(count.div_ceil(8)),
            );
            self.gemm(gemm, &[(w, y, rows)], xh, cols);
        } else {
            let half = self.half.filter(|_| {
                self.k.mm(w.ty).gemv_q8.is_some() && self.n <= Q8_ROWS[4] && cols.is_multiple_of(32)
            });
            match half {
                Some(xq) => {
                    self.launch(
                        self.k.glu_q8,
                        &[gate, up, act, xq],
                        vec![Scalar::U32(count), code],
                        flat(count),
                    );
                    self.packed = Some((act, cols, self.n, self.ops.len()));
                }
                None => self.launch(
                    self.k.glu,
                    &[gate, up, act],
                    vec![Scalar::U32(count), code],
                    flat(count),
                ),
            }
            self.matmul(w, act, y, rows, cols);
        }
    }

    /// Per row and head of `x`: rms norm (times `w`), then neox rope over the
    /// first `rope` dims, angles divided by `factors`.
    #[allow(clippy::too_many_arguments)]
    pub fn norm_rope(
        &mut self,
        x: BufferHandle,
        w: Option<BufferHandle>,
        factors: Option<BufferHandle>,
        meta: BufferHandle,
        [d, heads, rope]: [u32; 3],
        base: f32,
        eps: f32,
    ) {
        let flags = u32::from(w.is_some()) | u32::from(factors.is_some()) << 1;
        self.launch(
            self.k.norm_rope,
            &[x, w.unwrap_or(x), factors.unwrap_or(x), meta],
            vec![
                Scalar::U32(d),
                Scalar::U32(heads),
                Scalar::U32(rope),
                Scalar::F32(base),
                Scalar::F32(eps),
                Scalar::U32(flags),
            ],
            [self.n * heads, 1, 1],
        );
    }

    /// `x = (x + rms(t) * wp) * scale`, then `normed = rms(x) * next`.
    #[allow(clippy::too_many_arguments)]
    pub fn post_add(
        &mut self,
        x: BufferHandle,
        t: BufferHandle,
        wp: BufferHandle,
        scale: Option<BufferHandle>,
        next: Option<(BufferHandle, BufferHandle)>,
        width: u32,
        eps: f32,
    ) {
        let flags = u32::from(scale.is_some()) | u32::from(next.is_some()) << 1;
        let (wn, normed) = next.unwrap_or((wp, t));
        self.launch(
            self.k.post_add,
            &[x, t, wp, scale.unwrap_or(wp), wn, normed],
            vec![Scalar::U32(width), Scalar::F32(eps), Scalar::U32(flags)],
            [self.n, 1, 1],
        );
    }

    pub fn scale(&mut self, x: BufferHandle, s: f32, count: u32) {
        self.launch(
            self.k.scale,
            &[x],
            vec![Scalar::F32(s), Scalar::U32(count)],
            flat(count),
        );
    }

    pub fn softcap(&mut self, x: BufferHandle, cap: f32, count: u32) {
        self.launch(
            self.k.softcap,
            &[x],
            vec![Scalar::F32(cap), Scalar::U32(count)],
            flat(count),
        );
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
        let groups = self.k.spread;
        let per = vocab.div_ceil(groups);
        self.launch(
            self.k.argmax,
            &[logits, best, at],
            vec![Scalar::U32(vocab), Scalar::U32(per), Scalar::U32(groups)],
            [groups, rows, 1],
        );
    }
}

/// Weight rows one wave of the int8 gemvs covers.
fn rows_per_wave(ty: GgmlType, cols: u32) -> u32 {
    let elems = match ty {
        GgmlType::Q8_0 | GgmlType::Q5_0 => 32,
        _ => 64,
    };
    lane_rows(cols / elems)
}

/// Weight rows that share one wave's lanes for rows of `units` dot units,
/// matching `lane_span` in `common.hip`.
fn lane_rows(units: u32) -> u32 {
    32 / match units {
        32.. => 32,
        16.. => 16,
        8.. => 8,
        _ => 4,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::layers::Hot;
    use crate::gpu::test_devices;
    use crate::gpu::tier::HOST_BIT;

    /// `Plan::matmul` over f32 and q5_0 weights, through the grids it picks
    /// for one row and for a few.
    #[test]
    fn matmul_matches_cpu_for_f32_and_q5_0() {
        let Some((devices, _gpu)) = test_devices() else {
            return;
        };
        let mut gpu = Gpu::new(devices[0].clone());
        let k = Kernels::new(&mut gpu, &[GgmlType::Q5_0], &[]).unwrap();
        let rows = 300usize;
        let hb = gpu.buffer(64 * 2560 * 4).unwrap();
        for (ty, cols) in [GgmlType::F32, GgmlType::Q5_0]
            .into_iter()
            .flat_map(|ty| [(ty, 320usize), (ty, 2560)])
        {
            let raw: Vec<u8> = match ty {
                GgmlType::F32 => (0..rows * cols)
                    .flat_map(|i| (((i * 7919) % 2003) as f32 / 1001.0 - 1.0).to_le_bytes())
                    .collect(),
                _ => (0..rows * cols / 32)
                    .flat_map(|b| {
                        let mut blk = [0u8; 22];
                        blk[..2].copy_from_slice(&(0x2000u16 | (b as u16 & 0x3ff)).to_le_bytes());
                        for (j, v) in blk[2..].iter_mut().enumerate() {
                            *v = ((b * 131 + j * 37) % 251) as u8;
                        }
                        blk
                    })
                    .collect(),
            };
            let mut w = vec![0f32; rows * cols];
            dequantize(ty, &raw, &mut w).unwrap();
            let wb = gpu.buffer(raw.len()).unwrap();
            gpu.device.write_buffer(wb, 0, &raw).unwrap();
            for n in [1usize, 4, 16, 64] {
                let x: Vec<f32> = (0..n * cols)
                    .map(|i| ((i * 31) % 257) as f32 / 128.0 - 1.0)
                    .collect();
                let xb = gpu.buffer(x.len() * 4).unwrap();
                let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
                gpu.device.write_buffer(xb, 0, &bytes).unwrap();
                let yb = gpu.buffer(n * rows * 4).unwrap();
                let mut p = Plan::new(&k, n as u32);
                p.half = Some(hb);
                p.matmul(Weight { buf: wb, ty }, xb, yb, rows as u32, cols as u32);
                gpu.submit(&p.ops).unwrap();
                let got = gpu.read_f32(yb, n * rows).unwrap();
                for i in 0..n {
                    for (r, wr) in w.chunks(cols).enumerate() {
                        let xr = &x[i * cols..][..cols];
                        let want: f32 = wr.iter().zip(xr).map(|(a, b)| a * b).sum();
                        let mag: f32 = wr.iter().zip(xr).map(|(a, b)| (a * b).abs()).sum();
                        let g = got[i * rows + r];
                        assert!(
                            (g - want).abs() <= 2e-2 * mag + 1e-4,
                            "{ty:?} cols {cols} n {n} [{i}][{r}]: {g} vs {want}"
                        );
                    }
                }
            }
        }
    }

    /// Bytes of the f16 scales in one block of an expert type.
    fn scale_bytes(ty: GgmlType) -> &'static [usize] {
        match ty {
            GgmlType::Q4K => &[0, 2],
            GgmlType::Q6K => &[208],
            _ => &[0],
        }
    }

    #[test]
    fn expert_gemv_matches_cpu_dequant() {
        let Some((devices, _gpu)) = test_devices() else {
            return;
        };
        let mut gpu = Gpu::new(devices[0].clone());
        let k = Kernels::new(&mut gpu, &[], &[]).unwrap();
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as u32
        };
        // Expert 1 takes pairs 0 and 1, expert 3 takes pair 2.
        let (experts, pairs) = (4u32, 3usize);
        let start: [u32; 8] = [0, 0, 2, 2, 3, 2, 1, 3];
        let owner = [1usize, 1, 3];
        for (ty, name) in EXPERT_QUANTS {
            for (rows, cols) in [(96usize, 512usize), (40, 2048)] {
                let block = ty.block_bytes() as usize;
                let one = expert_bytes(ty, rows as u32, cols as u32) as usize;
                let mut raw: Vec<u8> = (0..experts as usize * one).map(|_| next() as u8).collect();
                for b in raw.chunks_exact_mut(block) {
                    for &at in scale_bytes(ty) {
                        b[at..at + 2].copy_from_slice(&0x2000u16.to_le_bytes());
                    }
                }
                // Each block of 32 holds a 127, so the int8 input is exact.
                let x: Vec<f32> = (0..pairs * cols)
                    .map(|i| match i % 32 {
                        0 => 1.0,
                        _ => (next() % 255) as f32 / 127.0 - 1.0,
                    })
                    .collect();
                let wb = gpu.buffer(raw.len()).unwrap();
                gpu.device.write_buffer(wb, 0, &raw).unwrap();
                let xb = gpu.buffer(x.len() * 4).unwrap();
                let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
                gpu.device.write_buffer(xb, 0, &bytes).unwrap();
                let xq = gpu.buffer(pairs * cols * 5 / 4).unwrap();
                let yb = gpu.buffer(pairs * rows * 4).unwrap();
                let sb = gpu.buffer(start.len() * 4).unwrap();
                let bytes: Vec<u8> = start.iter().flat_map(|v| v.to_le_bytes()).collect();
                gpu.device.write_buffer(sb, 0, &bytes).unwrap();
                let w = Weight { buf: wb, ty };
                let mut m = Moe {
                    experts,
                    block: 0,
                    tally: None,
                    hot: None,
                    router: wb,
                    gate: w,
                    up: w,
                    down: w,
                };
                let (n, r, c) = (pairs as u32, rows as u32, cols as u32);
                for mapped in [false, true] {
                    if mapped {
                        // Expert 3 moves to slot 0 of `hot`, and `w` loses it.
                        let hb = gpu.buffer(one).unwrap();
                        gpu.device.write_buffer(hb, 0, &raw[3 * one..]).unwrap();
                        let zero = vec![0u8; one];
                        gpu.device.write_buffer(wb, 3 * one as u64, &zero).unwrap();
                        let mb = gpu.buffer(4 * experts as usize).unwrap();
                        let map = [HOST_BIT, HOST_BIT | 1, HOST_BIT | 2, 0];
                        let bytes: Vec<u8> = map.iter().flat_map(|v| v.to_le_bytes()).collect();
                        gpu.device.write_buffer(mb, 0, &bytes).unwrap();
                        m.hot = Some(Hot {
                            map: mb,
                            mats: [hb; 3],
                        });
                    }
                    let mut p = Plan::new(&k, n);
                    p.launch(
                        k.quantize_q8,
                        &[xb, xq],
                        vec![Scalar::U32(n), Scalar::U32(c)],
                        flat(n * c),
                    );
                    p.moe_matmul(&m, 0, xq, yb, sb, r, c, n, u32::from(m.hot.is_some()));
                    gpu.submit(&p.ops).unwrap();
                    let got = gpu.read_f32(yb, pairs * rows).unwrap();
                    let mut dense = vec![0f32; rows * cols];
                    for (pair, &e) in owner.iter().enumerate() {
                        dequantize(ty, &raw[e * one..(e + 1) * one], &mut dense).unwrap();
                        for row in 0..rows {
                            let want: f32 = dense[row * cols..(row + 1) * cols]
                                .iter()
                                .zip(&x[pair * cols..(pair + 1) * cols])
                                .map(|(a, b)| a * b)
                                .sum();
                            let got = got[pair * rows + row];
                            assert!(
                                (got - want).abs() <= 2e-3 * want.abs().max(1.0),
                                "{name} {rows}x{cols} pair {pair} row {row} mapped {mapped}: \
                                 {got} vs {want}"
                            );
                        }
                    }
                }
            }
        }
    }
}
