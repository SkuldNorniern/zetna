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
    gemm: (PipelineHandle, u32),
    attn: PipelineHandle,
    combine: PipelineHandle,
    prefill: Option<PipelineHandle>,
    embed: PipelineHandle,
    rms: PipelineHandle,
    head: PipelineHandle,
    add: PipelineHandle,
    silu: PipelineHandle,
    store_kv: PipelineHandle,
    decode: PipelineHandle,
    argmax: PipelineHandle,
    add_rms: PipelineHandle,
    gemv_silu: PipelineHandle,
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
    last: BufferHandle,
    ids: BufferHandle,
    part: BufferHandle,
    best: BufferHandle,
    best_at: BufferHandle,
    logits: BufferHandle,
}

const CHUNK: usize = 512;
const MAX_SPLITS: u32 = 64;
const ARGMAX_GROUPS: u32 = 64;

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
    fn new(device: &dyn GpuDevice, head_dim: usize) -> Result<Self, GpuError> {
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
            store_kv: zsl(&kernels::STORE_KV, 256)?,
            argmax: zsl(&kernels::ARGMAX, 256)?,
            add_rms: zsl(&kernels::ADD_RMS_NORM, 256)?,
            gemv_silu: pipe(hip, "gemv_q8_0_silu", 256)?,
            decode: pipe(
                hip,
                if head_dim == 256 {
                    "attention_decode_256"
                } else {
                    "attention_decode_128"
                },
                128,
            )?,
            gemv: pipe(hip, "gemv_q8_0", 256)?,
            gemm: match pipe(hip, "gemm_q8_0_wmma", 128) {
                Ok(p) => (p, 128),
                Err(_) => (pipe(hip, "gemm_q8_0", 256)?, 256),
            },
            attn: pipe(hip, "attention", 128)?,
            combine: pipe(hip, "attention_combine", 128)?,
            prefill: match head_dim {
                128 => pipe(hip, "attention_wmma_128", 128).ok(),
                256 => pipe(hip, "attention_wmma_256", 128).ok(),
                _ => None,
            },
            shaders,
        })
    }
}

enum Op {
    Launch {
        pipeline: PipelineHandle,
        buffers: Vec<u32>,
        scalars: Vec<Scalar>,
        grid: [u32; 3],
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
        let pipes = Pipelines::new(dev, cfg.head_dim)?;
        let q8 = [GgmlType::Q8_0];
        let f32s = [GgmlType::F32];
        let kv_row = cfg.kv_heads * cfg.head_dim * 2;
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
        let f = |n: usize| buffer(dev, n * 4 * CHUNK);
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
            last: buffer(dev, cfg.hidden * 4)?,
            ids: f(1)?,
            best: buffer(dev, ARGMAX_GROUPS as usize * 4)?,
            best_at: buffer(dev, ARGMAX_GROUPS as usize * 4)?,
            part: buffer(
                dev,
                cfg.heads * MAX_SPLITS as usize * (cfg.head_dim + 2) * 4,
            )?,
            logits: buffer(dev, cfg.vocab * 4)?,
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
        self.forward(&[token])
    }

    pub fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, GpuModelError> {
        self.run(tokens, false)?;
        let bytes = self
            .device
            .read_buffer(self.s.logits, 0, (self.cfg.vocab * 4) as u64)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect())
    }

    pub fn forward_argmax(&mut self, tokens: &[u32]) -> Result<u32, GpuModelError> {
        self.run(tokens, true)?;
        let n = u64::from(ARGMAX_GROUPS) * 4;
        let best = self.device.read_buffer(self.s.best, 0, n)?;
        let at = self.device.read_buffer(self.s.best_at, 0, n)?;
        let word = |b: &[u8], i: usize| [b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]];
        let value = |i: usize| f32::from_le_bytes(word(&best, i));
        let pick = (0..ARGMAX_GROUPS as usize)
            .max_by(|&a, &b| value(a).total_cmp(&value(b)).then(b.cmp(&a)))
            .unwrap_or(0);
        Ok(u32::from_le_bytes(word(&at, pick)))
    }

    fn run(&mut self, tokens: &[u32], argmax: bool) -> Result<(), GpuModelError> {
        if self.pos + tokens.len() > self.ctx {
            return Err(GpuModelError::ContextFull(self.ctx));
        }
        for chunk in tokens.chunks(CHUNK) {
            let ids: Vec<u8> = chunk.iter().flat_map(|t| t.to_le_bytes()).collect();
            self.device.write_buffer(self.s.ids, 0, &ids)?;
            let mut ops = self.plan(chunk.len() as u32);
            if argmax {
                let per = (self.cfg.vocab as u32).div_ceil(ARGMAX_GROUPS);
                ops.push(Op::Launch {
                    pipeline: self.pipes.argmax,
                    buffers: vec![
                        self.s.logits.index(),
                        self.s.best.index(),
                        self.s.best_at.index(),
                    ],
                    scalars: vec![Scalar::U32(self.cfg.vocab as u32), Scalar::U32(per)],
                    grid: [ARGMAX_GROUPS, 1, 1],
                });
            }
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
            self.device
                .submit_compute_ops(0, &launches)?
                .wait(Duration::MAX)?;
            self.pos += chunk.len();
        }
        Ok(())
    }

    fn plan(&self, n: u32) -> Vec<Op> {
        let c = &self.cfg;
        let (p, s) = (&self.pipes, &self.s);
        let (h, d) = (c.hidden as u32, c.head_dim as u32);
        let (qd, kvd) = (
            (c.heads * c.head_dim) as u32,
            (c.kv_heads * c.head_dim) as u32,
        );
        let ffn = c.ffn as u32;
        let pos = self.pos as u32;
        let len = pos + n;
        let (split, splits) = if n == 1 {
            let split = len.div_ceil(MAX_SPLITS).next_multiple_of(32).max(32);
            (split, len.div_ceil(split))
        } else {
            (len, 1)
        };
        let launch =
            |pipeline, buffers: &[BufferHandle], scalars: Vec<Scalar>, grid: [u32; 3]| Op::Launch {
                pipeline,
                buffers: buffers.iter().map(|b| b.index()).collect(),
                scalars,
                grid,
            };
        let flat = |count: u32| [count.div_ceil(256), 1, 1];
        let matmuls = |mats: &[(BufferHandle, BufferHandle, u32)], x, cols: u32| {
            let (w, y, r): (Vec<_>, Vec<_>, Vec<_>) = (0..3)
                .map(|i| mats.get(i).copied().unwrap_or((mats[0].0, mats[0].1, 0)))
                .fold((vec![], vec![], vec![]), |mut acc, (w, y, r)| {
                    acc.0.push(w);
                    acc.1.push(y);
                    acc.2.push(r);
                    acc
                });
            let per = if n == 1 { 8 } else { 64 };
            let blocks: u32 = r.iter().map(|r| r.div_ceil(per)).sum();
            let mut scalars: Vec<Scalar> = r.iter().map(|&r| Scalar::U32(r)).collect();
            if n > 1 {
                scalars.push(Scalar::U32(n));
            }
            scalars.push(Scalar::U32(cols));
            launch(
                if n == 1 { p.gemv } else { p.gemm.0 },
                &[w[0], w[1], w[2], x, y[0], y[1], y[2]],
                scalars,
                [blocks, n.div_ceil(64), 1],
            )
        };
        let matmul = |w, x, y, rows: u32, cols: u32| matmuls(&[(w, y, rows)], x, cols);
        let rms = |x, w, out, rows: u32| {
            launch(
                p.rms,
                &[x, w, out],
                vec![Scalar::U32(h), Scalar::F32(c.norm_eps)],
                [rows, 1, 1],
            )
        };
        let add = |x, y, count: u32| launch(p.add, &[x, y], vec![Scalar::U32(count)], flat(count));
        let add_rms = |x, y, w, out| {
            launch(
                p.add_rms,
                &[x, y, w, out],
                vec![Scalar::U32(h), Scalar::F32(c.norm_eps)],
                [n, 1, 1],
            )
        };
        let mut ops = vec![launch(
            p.embed,
            &[self.embed, self.embed, s.ids, s.x],
            vec![Scalar::U32(n), Scalar::U32(h)],
            flat(n * h),
        )];
        ops.push(rms(s.x, self.blocks[0].attn_norm, s.normed, n));
        for (li, b) in self.blocks.iter().enumerate() {
            ops.push(matmuls(
                &[(b.q, s.q, qd), (b.k, s.k, kvd), (b.v, s.v, kvd)],
                s.normed,
                h,
            ));
            ops.push(launch(
                p.head,
                &[s.q, b.q_norm, s.k, b.k_norm],
                vec![
                    Scalar::U32(d),
                    Scalar::U32(c.heads as u32),
                    Scalar::U32(c.kv_heads as u32),
                    Scalar::U32(pos),
                    Scalar::F32(c.rope_base),
                    Scalar::F32(c.norm_eps),
                ],
                [n * (c.heads + c.kv_heads) as u32, 1, 1],
            ));
            ops.push(launch(
                p.store_kv,
                &[s.k, s.v, b.keys, b.values],
                vec![Scalar::U32(n * kvd), Scalar::U32(pos * kvd)],
                flat(n * kvd),
            ));
            if let (true, Some(prefill)) = (n > 1, p.prefill) {
                ops.push(launch(
                    prefill,
                    &[s.q, b.keys, b.values, s.attn],
                    vec![
                        Scalar::U32(pos),
                        Scalar::U32(n),
                        Scalar::U32(c.heads as u32),
                        Scalar::U32((c.heads / c.kv_heads) as u32),
                        Scalar::U32(kvd),
                        Scalar::F32(1.0 / (c.head_dim as f32).sqrt()),
                    ],
                    [c.heads as u32, n.div_ceil(64), 1],
                ));
            } else if n == 1 {
                ops.push(launch(
                    p.decode,
                    &[s.q, b.keys, b.values, s.attn, s.part],
                    vec![
                        Scalar::U32(len),
                        Scalar::U32(c.heads as u32),
                        Scalar::U32((c.heads / c.kv_heads) as u32),
                        Scalar::U32(kvd),
                        Scalar::U32(split),
                        Scalar::F32(1.0 / (c.head_dim as f32).sqrt()),
                    ],
                    [c.kv_heads as u32, 1, splits],
                ));
            } else {
                ops.push(launch(
                    p.attn,
                    &[s.q, b.keys, b.values, s.attn, s.part],
                    vec![
                        Scalar::U32(pos),
                        Scalar::U32(d),
                        Scalar::U32(c.heads as u32),
                        Scalar::U32((c.heads / c.kv_heads) as u32),
                        Scalar::U32(kvd),
                        Scalar::U32(len),
                        Scalar::F32(1.0 / (c.head_dim as f32).sqrt()),
                    ],
                    [c.heads as u32, n, 1],
                ));
            }
            if splits > 1 {
                ops.push(launch(
                    p.combine,
                    &[s.part, s.attn],
                    vec![
                        Scalar::U32(d),
                        Scalar::U32(c.heads as u32),
                        Scalar::U32(splits),
                    ],
                    [c.heads as u32, 1, 1],
                ));
            }
            ops.push(matmul(b.o, s.attn, s.tmp, h, qd));
            ops.push(add_rms(s.x, s.tmp, b.ffn_norm, s.normed));
            ops.push(matmuls(
                &[(b.gate, s.gate, ffn), (b.up, s.up, ffn)],
                s.normed,
                h,
            ));
            if n == 1 {
                ops.push(launch(
                    p.gemv_silu,
                    &[b.down, s.gate, s.up, s.tmp],
                    vec![Scalar::U32(h), Scalar::U32(ffn)],
                    [h.div_ceil(8), 1, 1],
                ));
            } else {
                ops.push(launch(
                    p.silu,
                    &[s.gate, s.up, s.act],
                    vec![Scalar::U32(n * ffn)],
                    flat(n * ffn),
                ));
                ops.push(matmul(b.down, s.act, s.tmp, h, ffn));
            }
            match self.blocks.get(li + 1) {
                Some(next) => ops.push(add_rms(s.x, s.tmp, next.attn_norm, s.normed)),
                None => ops.push(add(s.x, s.tmp, n * h)),
            }
        }
        ops.push(Op::Copy(BufferCopyOp {
            src: s.x,
            src_offset: u64::from((n - 1) * h) * 4,
            dst: s.last,
            dst_offset: 0,
            len: u64::from(h) * 4,
        }));
        ops.push(rms(s.last, self.out_norm, s.normed, 1));
        ops.push(launch(
            p.gemv,
            &[
                self.output,
                self.output,
                self.output,
                s.normed,
                s.logits,
                s.logits,
                s.logits,
            ],
            vec![
                Scalar::U32(c.vocab as u32),
                Scalar::U32(0),
                Scalar::U32(0),
                Scalar::U32(h),
            ],
            [(c.vocab as u32).div_ceil(8), 1, 1],
        ));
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
            s.last,
            s.ids,
            s.part,
            s.best,
            s.best_at,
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
        for pipe in [
            p.gemv,
            p.gemm.0,
            p.attn,
            p.combine,
            p.embed,
            p.rms,
            p.head,
            p.add,
            p.silu,
            p.store_kv,
            p.decode,
            p.argmax,
            p.add_rms,
            p.gemv_silu,
        ] {
            d.destroy_pipeline(pipe);
        }
        if let Some(pipe) = p.prefill {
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
        let mut gpu = GpuModel::load(device, &g, 1024).unwrap();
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
        let close = |a: &[f32], b: &[f32]| {
            let (a, b) = (log_softmax(a), log_softmax(b));
            a.iter()
                .zip(&b)
                .filter(|(_, b)| **b > -10.0)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max)
        };
        let prompt = prompt.repeat(8);
        let mut want = Vec::new();
        for &t in &prompt {
            want = cpu.step(t);
        }
        let got = gpu.forward(&prompt).unwrap();
        let worst = close(&got, &want);
        assert!(worst < 0.05, "prefill logprob off by {worst}");
        let mut next = prompt[0];
        for i in 0..4 {
            let (got, want) = (gpu.step(next).unwrap(), cpu.step(next));
            let worst = close(&got, &want);
            assert!(worst < 0.05, "decode {i}: logprob off by {worst}");
            next = (0..want.len())
                .max_by(|&a, &b| want[a].total_cmp(&want[b]))
                .unwrap() as u32;
        }
    }
}
