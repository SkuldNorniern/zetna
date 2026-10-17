mod kernels;

use std::sync::Arc;
use std::time::Duration;
use std::{error, fmt};

use zengpu_hal::{
    Bindings, BufferCopyOp, BufferDesc, BufferHandle, BufferUsage, ComputeOp, ComputePipelineDesc,
    DispatchOp, GpuDevice, GpuError, MemoryUsage, PipelineHandle, Scalar, ShaderDesc, ShaderHandle,
};
use zengpu_spirv::ZslShader;

use crate::gguf::{GgmlType, GgufError, GgufFile};
use crate::model::{DenseConfig, ModelError};

#[derive(Debug)]
pub enum GpuModelError {
    Model(ModelError),
    Gguf(GgufError),
    Gpu(GpuError),
    Tensor { name: String, ty: GgmlType },
    ContextFull(usize),
}

impl fmt::Display for GpuModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GpuModelError::Model(e) => write!(f, "{e}"),
            GpuModelError::Gguf(e) => write!(f, "{e}"),
            GpuModelError::Gpu(e) => write!(f, "gpu: {e}"),
            GpuModelError::Tensor { name, ty } => {
                write!(f, "tensor {name} is {ty}, not supported on gpu yet")
            }
            GpuModelError::ContextFull(n) => write!(f, "context of {n} tokens is full"),
        }
    }
}

impl error::Error for GpuModelError {}

impl From<ModelError> for GpuModelError {
    fn from(e: ModelError) -> Self {
        GpuModelError::Model(e)
    }
}

impl From<GgufError> for GpuModelError {
    fn from(e: GgufError) -> Self {
        GpuModelError::Gguf(e)
    }
}

impl From<GpuError> for GpuModelError {
    fn from(e: GpuError) -> Self {
        GpuModelError::Gpu(e)
    }
}

struct Pipelines {
    gemv: PipelineHandle,
    attn: PipelineHandle,
    embed: PipelineHandle,
    rms: PipelineHandle,
    head: PipelineHandle,
    add: PipelineHandle,
    silu: PipelineHandle,
    shaders: Vec<ShaderHandle>,
}

struct Block {
    attn_norm: BufferHandle,
    q: BufferHandle,
    k: BufferHandle,
    v: BufferHandle,
    o: BufferHandle,
    q_norm: BufferHandle,
    k_norm: BufferHandle,
    ffn_norm: BufferHandle,
    gate: BufferHandle,
    up: BufferHandle,
    down: BufferHandle,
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
    scores: BufferHandle,
    logits: BufferHandle,
}

pub struct GpuModel {
    device: Arc<dyn GpuDevice>,
    pub cfg: DenseConfig,
    pipes: Pipelines,
    blocks: Vec<Block>,
    embed: BufferHandle,
    out_norm: BufferHandle,
    output: BufferHandle,
    s: Scratch,
    ctx: usize,
    pos: usize,
}

fn usage() -> BufferUsage {
    BufferUsage::STORAGE
        | BufferUsage::TRANSFER_SRC
        | BufferUsage::TRANSFER_DST
        | BufferUsage::READBACK
}

fn buffer(device: &dyn GpuDevice, bytes: usize) -> Result<BufferHandle, GpuError> {
    device.create_buffer(BufferDesc {
        size: bytes.next_multiple_of(4).max(4) as u64,
        usage: usage(),
        memory: MemoryUsage::GpuOnly,
    })
}

fn upload(
    device: &dyn GpuDevice,
    g: &GgufFile,
    name: &str,
    types: &[GgmlType],
) -> Result<BufferHandle, GpuModelError> {
    let t = g.tensor(name).ok_or_else(|| ModelError::Tensor {
        name: name.to_string(),
        expected: Vec::new(),
    })?;
    if !types.contains(&t.ty) {
        return Err(GpuModelError::Tensor {
            name: name.to_string(),
            ty: t.ty,
        });
    }
    let mut raw = vec![0u8; t.size as usize];
    g.read_tensor(t, &mut raw)?;
    raw.resize(raw.len().next_multiple_of(4), 0);
    let b = buffer(device, raw.len())?;
    device.write_buffer(b, 0, &raw)?;
    Ok(b)
}

impl Pipelines {
    fn new(device: &dyn GpuDevice) -> Result<Self, GpuError> {
        let mut shaders = Vec::new();
        let hip = device.create_shader(ShaderDesc::hip(kernels::HIP_DECODE))?;
        shaders.push(hip);
        let pipe = |shader, entry, block| {
            device.create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry,
                block: [block, 1, 1],
            })
        };
        let mut zsl = |z: &ZslShader, block| -> Result<PipelineHandle, GpuError> {
            let (shader, entry) = z.create(device)?;
            shaders.push(shader);
            pipe(shader, entry, block)
        };
        Ok(Self {
            embed: zsl(&kernels::EMBED_Q8_0, 256)?,
            rms: zsl(&kernels::RMS_NORM, 256)?,
            head: zsl(&kernels::HEAD_NORM_ROPE, 64)?,
            add: zsl(&kernels::ADD, 256)?,
            silu: zsl(&kernels::SILU_MUL, 256)?,
            gemv: pipe(hip, "gemv_q8_0", 256)?,
            attn: pipe(hip, "attn_decode", 256)?,
            shaders,
        })
    }
}

enum Op {
    Launch {
        pipeline: PipelineHandle,
        buffers: Vec<u32>,
        scalars: Vec<Scalar>,
        grid: u32,
    },
    Copy(BufferCopyOp),
}

impl GpuModel {
    pub fn load(
        device: Arc<dyn GpuDevice>,
        g: &GgufFile,
        ctx: usize,
    ) -> Result<Self, GpuModelError> {
        let cfg = DenseConfig::from_gguf(g)?;
        let dev = &*device;
        let pipes = Pipelines::new(dev)?;
        let q8 = [GgmlType::Q8_0];
        let f32s = [GgmlType::F32];
        let kv_row = cfg.kv_heads * cfg.head_dim * 4;
        let mut blocks = Vec::with_capacity(cfg.blocks);
        for i in 0..cfg.blocks {
            let t = |name: &str, types: &[GgmlType]| {
                upload(dev, g, &format!("blk.{i}.{name}.weight"), types)
            };
            blocks.push(Block {
                attn_norm: t("attn_norm", &f32s)?,
                q: t("attn_q", &q8)?,
                k: t("attn_k", &q8)?,
                v: t("attn_v", &q8)?,
                o: t("attn_output", &q8)?,
                q_norm: t("attn_q_norm", &f32s)?,
                k_norm: t("attn_k_norm", &f32s)?,
                ffn_norm: t("ffn_norm", &f32s)?,
                gate: t("ffn_gate", &q8)?,
                up: t("ffn_up", &q8)?,
                down: t("ffn_down", &q8)?,
                keys: buffer(dev, ctx * kv_row)?,
                values: buffer(dev, ctx * kv_row)?,
            });
        }
        let embed = upload(dev, g, "token_embd.weight", &q8)?;
        let output = match g.tensor("output.weight") {
            Some(_) => upload(dev, g, "output.weight", &q8)?,
            None => embed,
        };
        let f = |n: usize| buffer(dev, n * 4);
        let s = Scratch {
            x: f(cfg.hidden)?,
            normed: f(cfg.hidden)?,
            q: f(cfg.heads * cfg.head_dim)?,
            k: f(cfg.kv_heads * cfg.head_dim)?,
            v: f(cfg.kv_heads * cfg.head_dim)?,
            attn: f(cfg.heads * cfg.head_dim)?,
            tmp: f(cfg.hidden)?,
            gate: f(cfg.ffn)?,
            up: f(cfg.ffn)?,
            act: f(cfg.ffn)?,
            scores: f(cfg.heads * ctx)?,
            logits: f(cfg.vocab)?,
        };
        Ok(Self {
            out_norm: upload(dev, g, "output_norm.weight", &f32s)?,
            embed,
            output,
            blocks,
            pipes,
            s,
            cfg,
            ctx,
            pos: 0,
            device,
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
    }

    pub fn step(&mut self, token: u32) -> Result<Vec<f32>, GpuModelError> {
        if self.pos >= self.ctx {
            return Err(GpuModelError::ContextFull(self.ctx));
        }
        let ops = self.plan(token);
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
                    grid: [*grid, 1, 1],
                }),
                Op::Copy(c) => ComputeOp::CopyBuffer(*c),
            })
            .collect();
        self.device
            .submit_compute_ops(0, &launches)?
            .wait(Duration::MAX)?;
        self.pos += 1;
        let bytes = self
            .device
            .read_buffer(self.s.logits, 0, (self.cfg.vocab * 4) as u64)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect())
    }

    fn plan(&self, token: u32) -> Vec<Op> {
        let c = &self.cfg;
        let (p, s) = (&self.pipes, &self.s);
        let (h, d) = (c.hidden as u32, c.head_dim as u32);
        let (qd, kvd) = (
            (c.heads * c.head_dim) as u32,
            (c.kv_heads * c.head_dim) as u32,
        );
        let ffn = c.ffn as u32;
        let pos = self.pos as u32;
        let ix = |b: BufferHandle| b.index();
        let launch =
            |pipeline, buffers: &[BufferHandle], scalars: Vec<Scalar>, grid: u32| Op::Launch {
                pipeline,
                buffers: buffers.iter().map(|&b| ix(b)).collect(),
                scalars,
                grid,
            };
        let gemv = |w, x, y, rows: u32, cols: u32| {
            launch(
                p.gemv,
                &[w, x, y],
                vec![Scalar::U32(rows), Scalar::U32(cols)],
                rows.div_ceil(8),
            )
        };
        let rms = |x, w, out, n: u32| {
            launch(
                p.rms,
                &[x, w, out],
                vec![Scalar::U32(n), Scalar::F32(c.norm_eps)],
                1,
            )
        };
        let add = |x, y, n: u32| launch(p.add, &[x, y], vec![Scalar::U32(n)], n.div_ceil(256));
        let head = |x, w, heads: usize| {
            launch(
                p.head,
                &[x, w],
                vec![
                    Scalar::U32(d),
                    Scalar::U32(pos),
                    Scalar::F32(c.rope_base),
                    Scalar::F32(c.norm_eps),
                ],
                heads as u32,
            )
        };

        let mut ops = vec![launch(
            p.embed,
            &[self.embed, self.embed, s.x],
            vec![Scalar::U32(token), Scalar::U32(h)],
            h.div_ceil(256),
        )];
        for b in &self.blocks {
            ops.push(rms(s.x, b.attn_norm, s.normed, h));
            ops.push(gemv(b.q, s.normed, s.q, qd, h));
            ops.push(gemv(b.k, s.normed, s.k, kvd, h));
            ops.push(gemv(b.v, s.normed, s.v, kvd, h));
            ops.push(head(s.q, b.q_norm, c.heads));
            ops.push(head(s.k, b.k_norm, c.kv_heads));
            let row = u64::from(kvd) * 4;
            for (src, dst) in [(s.k, b.keys), (s.v, b.values)] {
                ops.push(Op::Copy(BufferCopyOp {
                    src,
                    src_offset: 0,
                    dst,
                    dst_offset: u64::from(pos) * row,
                    len: row,
                }));
            }
            ops.push(launch(
                p.attn,
                &[s.q, b.keys, b.values, s.attn, s.scores],
                vec![
                    Scalar::U32(pos + 1),
                    Scalar::U32(d),
                    Scalar::U32((c.heads / c.kv_heads) as u32),
                    Scalar::U32(kvd),
                    Scalar::U32(self.ctx as u32),
                    Scalar::F32(1.0 / (c.head_dim as f32).sqrt()),
                ],
                c.heads as u32,
            ));
            ops.push(gemv(b.o, s.attn, s.tmp, h, qd));
            ops.push(add(s.x, s.tmp, h));
            ops.push(rms(s.x, b.ffn_norm, s.normed, h));
            ops.push(gemv(b.gate, s.normed, s.gate, ffn, h));
            ops.push(gemv(b.up, s.normed, s.up, ffn, h));
            ops.push(launch(
                p.silu,
                &[s.gate, s.up, s.act],
                vec![Scalar::U32(ffn)],
                ffn.div_ceil(256),
            ));
            ops.push(gemv(b.down, s.act, s.tmp, h, ffn));
            ops.push(add(s.x, s.tmp, h));
        }
        ops.push(rms(s.x, self.out_norm, s.normed, h));
        ops.push(gemv(self.output, s.normed, s.logits, c.vocab as u32, h));
        ops
    }
}

impl Drop for GpuModel {
    fn drop(&mut self) {
        let d = &*self.device;
        let s = &self.s;
        let mut bufs = vec![
            s.x,
            s.normed,
            s.q,
            s.k,
            s.v,
            s.attn,
            s.tmp,
            s.gate,
            s.up,
            s.act,
            s.scores,
            s.logits,
            self.embed,
            self.out_norm,
        ];
        if self.output != self.embed {
            bufs.push(self.output);
        }
        for b in &self.blocks {
            bufs.extend([
                b.attn_norm,
                b.q,
                b.k,
                b.v,
                b.o,
                b.q_norm,
                b.k_norm,
                b.ffn_norm,
                b.gate,
                b.up,
                b.down,
                b.keys,
                b.values,
            ]);
        }
        for b in bufs {
            d.destroy_buffer(b);
        }
        let p = &self.pipes;
        for pipe in [p.gemv, p.attn, p.embed, p.rms, p.head, p.add, p.silu] {
            d.destroy_pipeline(pipe);
        }
        for &sh in &p.shaders {
            d.destroy_shader(sh);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::{env, fs};

    use zengpu_hal::{AdapterRequest, DeviceRequest, GpuInstance};
    use zengpu_hip::HipInstance;

    use super::*;
    use crate::reference::{CpuModel, log_softmax};

    #[test]
    fn matches_cpu_reference_on_qwen3() {
        let Some(home) = env::var_os("HOME") else {
            return;
        };
        let path = PathBuf::from(home)
            .join(".lmstudio/models/lmstudio-community/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf");
        let Ok(inst) = HipInstance::new() else { return };
        if !path.exists() {
            return;
        }
        let adapter = inst.request_adapter(AdapterRequest::default()).unwrap();
        let device: Arc<dyn GpuDevice> = Arc::from(adapter.open(DeviceRequest::default()).unwrap());
        let g = GgufFile::open(&path).unwrap();
        let mut gpu = GpuModel::load(device, &g, 256).unwrap();
        let mut cpu = CpuModel::load(&g).unwrap();
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/reference");
        let fixture = fs::read_to_string(dir.join("qwen3-0.6b.txt")).unwrap();
        let prompt: Vec<u32> = fixture
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .skip(1)
            .map(|t| t.parse().unwrap())
            .collect();
        for (i, &t) in prompt.iter().enumerate() {
            let (a, b) = (
                log_softmax(&gpu.step(t).unwrap()),
                log_softmax(&cpu.step(t)),
            );
            let worst = a
                .iter()
                .zip(&b)
                .filter(|(_, b)| **b > -10.0)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(worst < 1e-3, "position {i}: logprob off by {worst}");
        }
    }
}
