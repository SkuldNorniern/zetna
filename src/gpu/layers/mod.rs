//! Weights and plan ops of each kind of layer the engine runs.

pub(super) mod attention;
pub(super) mod deltanet;
pub(super) mod hyper;

use zengpu::hal::{BufferHandle, GpuError, PipelineHandle, Scalar};

use super::GpuModelError;
use super::engine::KvFormat;
use super::kernels;
use super::plan::{Gpu, Kernels, Plan, Weight};
use super::stage::Scratch;
use crate::arch::{ArchSpec, Ffn, LayerSpec, Mixer};
use crate::gguf::GgufFile;
use crate::model::ModelError;
use attention::AttnWeights;
use deltanet::DeltaWeights;
use hyper::{Mix, PleWeights};

pub(super) struct MixerKernels {
    pub conv: PipelineHandle,
    pub l2: PipelineHandle,
    pub gates: PipelineHandle,
    pub gated_rms: PipelineHandle,
    pub split: PipelineHandle,
    pub sigmoid_gate: PipelineHandle,
    pub delta: PipelineHandle,
    pub mtp_concat: PipelineHandle,
    pub group_rms: PipelineHandle,
    pub post_rms: PipelineHandle,
    pub hc_split: PipelineHandle,
    pub hc_pre: PipelineHandle,
    pub hc_post: PipelineHandle,
    pub hc_spread: PipelineHandle,
    pub shared_gate: PipelineHandle,
    pub ple_gate: PipelineHandle,
    pub ple_conv: PipelineHandle,
    pub gemv_bf16: PipelineHandle,
    pub gemm_bf16: PipelineHandle,
    pub qsa_store: PipelineHandle,
    pub qsa_score: PipelineHandle,
    pub qsa_select: PipelineHandle,
    /// Router top-k and expert grouping, a thread per expert of the model.
    pub moe: Option<MoeKernels>,
}

#[derive(Clone, Copy)]
pub(in crate::gpu) struct MoeKernels {
    pub route: PipelineHandle,
    pub group: PipelineHandle,
    pub count: PipelineHandle,
    pub scan: PipelineHandle,
    pub place: PipelineHandle,
}

impl MixerKernels {
    pub fn new(gpu: &mut Gpu, k: &Kernels, experts: usize) -> Result<Self, GpuError> {
        let threads = experts.next_multiple_of(32) as u32;
        let moe = match experts {
            0 => None,
            _ => Some(MoeKernels {
                route: k.pick_text(gpu, "moe_route", threads, kernels::moe_route(threads))?,
                group: k.pick_text(gpu, "moe_group", threads, kernels::moe_group(threads))?,
                count: gpu.zsl(&kernels::MOE_COUNT, 256)?,
                scan: gpu.zsl(&kernels::MOE_SCAN, 1024)?,
                place: gpu.zsl(&kernels::MOE_PLACE, 256)?,
            }),
        };
        Ok(Self {
            moe,
            conv: gpu.zsl(&kernels::CONV_SILU, 256)?,
            l2: gpu.zsl(&kernels::L2_HEADS, 64)?,
            gates: gpu.zsl(&kernels::GDN_GATES, 256)?,
            gated_rms: gpu.zsl(&kernels::GATED_RMS, 128)?,
            split: gpu.zsl(&kernels::SPLIT_Q_ROPE, 64)?,
            sigmoid_gate: gpu.zsl(&kernels::SIGMOID_GATE, 256)?,
            delta: gpu.zsl(&kernels::DELTA_RULE, 256)?,
            mtp_concat: gpu.zsl(&kernels::MTP_CONCAT, 256)?,
            group_rms: gpu.zsl(&kernels::GROUP_RMS, 256)?,
            post_rms: gpu.zsl(&kernels::POST_RMS, 256)?,
            hc_split: gpu.zsl(&kernels::HC_SPLIT, 256)?,
            hc_pre: gpu.zsl(&kernels::HC_PRE, 256)?,
            hc_post: gpu.zsl(&kernels::HC_POST, 256)?,
            hc_spread: gpu.zsl(&kernels::HC_SPREAD, 256)?,
            shared_gate: gpu.zsl(&kernels::SHARED_GATE, 256)?,
            ple_gate: gpu.zsl(&kernels::PLE_GATE, 256)?,
            ple_conv: gpu.zsl(&kernels::PLE_CONV, 256)?,
            gemv_bf16: k.pick(gpu, "gemv_bf16", 256, &kernels::GEMV_BF16)?,
            gemm_bf16: gpu.zsl(&kernels::BF16_GEMM, 256)?,
            qsa_store: k.pick(gpu, "qsa_store", 256, &kernels::QSA_STORE)?,
            qsa_score: k.pick(gpu, "qsa_score", 256, &kernels::QSA_SCORE)?,
            qsa_select: k.pick(gpu, "qsa_select", 256, &kernels::QSA_SELECT)?,
        })
    }
}

pub(super) enum MixerWeights {
    Attention(AttnWeights),
    DeltaNet(DeltaWeights),
}

/// Device memory for copies of some experts of a spilled `Moe`.
#[derive(Clone, Copy)]
pub(super) struct Hot {
    /// The slot of each expert in `mats`, or `NO_SLOT`.
    pub map: BufferHandle,
    /// Slots of the gate, up and down matrices.
    pub mats: [BufferHandle; 3],
}

/// Router and stacked expert matrices of a mixture-of-experts FFN.
pub(super) struct Moe {
    pub experts: u32,
    /// Routed pairs per expert since load, counted when the experts spill.
    pub tally: Option<BufferHandle>,
    pub hot: Option<Hot>,
    pub router: BufferHandle,
    pub gate: Weight,
    pub up: Weight,
    pub down: Weight,
}

/// Device buffers for routing `pairs` (rows times top-k) to experts.
pub(super) struct MoeScratch {
    pub ids: BufferHandle,
    pub wts: BufferHandle,
    pub order: BufferHandle,
    pub pos: BufferHandle,
    pub start: BufferHandle,
    /// Gathered rows of width hidden, then the down outputs in sorted order.
    pub dn: BufferHandle,
    pub xq: BufferHandle,
    pub xq2: BufferHandle,
    /// Gate outputs, which the glu overwrites with the activation.
    pub gate: BufferHandle,
    pub up: BufferHandle,
    /// f16 gathered rows, then the f16 activation, for the expert gemm.
    pub xh: BufferHandle,
    /// Pairs per expert, then each expert's placed pairs; zero between passes.
    pub count: BufferHandle,
}

pub(super) enum FfnWeights {
    Glu {
        gate: Weight,
        up: Weight,
        down: Weight,
    },
    Moe(Box<Moe>, Option<Shared>),
}

/// Always-on expert added after the routed ones, scaled by its own gate.
pub(super) struct Shared {
    ffn: u32,
    gate: Weight,
    up: Weight,
    down: Weight,
    /// Gate vector dotted with the normed row.
    gate_inp: BufferHandle,
}

/// A per-sequence recurrent buffer, with its draft rollback slots.
#[derive(Clone, Copy)]
pub(super) struct State {
    pub live: BufferHandle,
    pub spec: BufferHandle,
    pub bytes: u64,
}

pub(super) struct Layer {
    pub mixer_norm: BufferHandle,
    pub ffn_norm: BufferHandle,
    pub post_mixer: Option<BufferHandle>,
    pub post_ffn: Option<BufferHandle>,
    pub out_scale: Option<BufferHandle>,
    pub mixer: MixerWeights,
    pub ffn: Ffn,
    weights: FfnWeights,
    /// Hyper-connection mixes before the mixer and before the FFN.
    pub hyper: Option<[Mix; 2]>,
    pub ple: Option<PleWeights>,
}

impl Layer {
    /// Block `i` of the GGUF; `kv` counts attention layers loaded so far,
    /// `factors` is the model's rope frequency factors, `ring` the cache
    /// tokens per sequence of a windowed layer and `format` the KV cache's.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        gpu: &mut Gpu,
        g: &GgufFile,
        c: &ArchSpec,
        spec: &LayerSpec,
        i: usize,
        kv: &mut usize,
        seqs: usize,
        factors: Option<BufferHandle>,
        ring: usize,
        format: KvFormat,
    ) -> Result<Self, GpuModelError> {
        let name = |n: &str| format!("blk.{i}.{n}");
        let mixer = match &spec.mixer {
            Mixer::Attention(a) => {
                *kv += 1;
                let w = AttnWeights::load(gpu, g, a, name, *kv - 1, factors, ring, format)?;
                if w.qsa.as_ref().is_some_and(|q| q.cols as usize != c.hidden) {
                    return Err(ModelError::Tensor {
                        name: name("indexer.k_proj.weight"),
                        expected: vec![c.hidden as u64, attention::QSA_DIM as u64],
                    }
                    .into());
                }
                MixerWeights::Attention(w)
            }
            Mixer::DeltaNet(d) => {
                MixerWeights::DeltaNet(DeltaWeights::load(gpu, g, d, name, seqs)?)
            }
        };
        let weights = match spec.ffn {
            Ffn::Glu { .. } => FfnWeights::Glu {
                gate: gpu.upload(g, &name("ffn_gate.weight"))?,
                up: gpu.upload(g, &name("ffn_up.weight"))?,
                down: gpu.upload(g, &name("ffn_down.weight"))?,
            },
            Ffn::Moe { shared, .. } => {
                let router = gpu.upload_f32(g, &name("ffn_gate_inp.weight"))?;
                let gate = gpu.upload_experts(g, &name("ffn_gate_exps.weight"))?;
                let up = gpu.upload_experts(g, &name("ffn_up_exps.weight"))?;
                let down = gpu.upload_experts(g, &name("ffn_down_exps.weight"))?;
                let shared = match shared {
                    Some(f) => Some(Shared {
                        ffn: f as u32,
                        gate: gpu.upload(g, &name("ffn_gate_shexp.weight"))?,
                        up: gpu.upload(g, &name("ffn_up_shexp.weight"))?,
                        down: gpu.upload(g, &name("ffn_down_shexp.weight"))?,
                        gate_inp: gpu.upload_f32(g, &name("ffn_gate_inp_shexp.weight"))?,
                    }),
                    None => None,
                };
                let tally = match gpu.spill {
                    true => {
                        let zero = vec![0u8; spec.ffn.experts() * 4];
                        let b = gpu.buffer(zero.len())?;
                        gpu.device.write_buffer(b, 0, &zero)?;
                        Some(b)
                    }
                    false => None,
                };
                let moe = Moe {
                    experts: spec.ffn.experts() as u32,
                    tally,
                    hot: None,
                    router,
                    gate,
                    up,
                    down,
                };
                FfnWeights::Moe(Box::new(moe), shared)
            }
        };
        let hyper = match &c.hyper {
            Some(h) => Some([
                Mix::load(
                    gpu,
                    g,
                    h,
                    &name("hc_attn_norm.weight"),
                    &name("hc_attn_down_inject.weight"),
                    &name("hc_attn_up.weight"),
                )?,
                Mix::load(
                    gpu,
                    g,
                    h,
                    &name("hc_ffn_norm.weight"),
                    &name("hc_ffn_down_inject.weight"),
                    &name("hc_ffn_up.weight"),
                )?,
            ]),
            None => None,
        };
        let ple = match &c.ple {
            Some(pl) if pl.layer == i => Some(PleWeights::load(gpu, g, c, pl, &name, seqs)?),
            _ => None,
        };
        let mut norm = |n: &str| gpu.upload_f32(g, &name(&format!("{n}.weight")));
        Ok(Self {
            mixer_norm: norm(spec.norms.mixer)?,
            ffn_norm: norm(spec.norms.ffn)?,
            post_mixer: spec.norms.post_mixer.map(&mut norm).transpose()?,
            post_ffn: spec.norms.post_ffn.map(&mut norm).transpose()?,
            out_scale: if spec.out_scale {
                Some(norm("layer_output_scale")?)
            } else {
                None
            },
            mixer,
            ffn: spec.ffn.clone(),
            weights,
            hyper,
            ple,
        })
    }

    /// Recurrent buffers the layer keeps per sequence.
    pub fn states(&self) -> impl Iterator<Item = State> {
        let delta = self.delta().into_iter().flat_map(|d| {
            [
                State {
                    live: d.hist,
                    spec: d.spec_hist,
                    bytes: d.hist_bytes,
                },
                State {
                    live: d.state,
                    spec: d.spec_state,
                    bytes: d.state_bytes,
                },
            ]
        });
        let ple = self.ple.as_ref().map(|p| State {
            live: p.hist,
            spec: p.spec_hist,
            bytes: p.hist_bytes,
        });
        delta.chain(ple)
    }

    pub fn moe_mut(&mut self) -> Option<&mut Moe> {
        match &mut self.weights {
            FfnWeights::Moe(m, _) => Some(m.as_mut()),
            FfnWeights::Glu { .. } => None,
        }
    }

    pub fn attention(&self) -> Option<&AttnWeights> {
        match &self.mixer {
            MixerWeights::Attention(a) => Some(a),
            MixerWeights::DeltaNet(_) => None,
        }
    }

    pub fn delta(&self) -> Option<&DeltaWeights> {
        match &self.mixer {
            MixerWeights::DeltaNet(d) => Some(d),
            MixerWeights::Attention(_) => None,
        }
    }

    /// FFN of the normed rows into `s.tmp`.
    pub fn ffn(&self, p: &mut Plan<'_>, s: &Scratch, mk: &MixerKernels, hidden: u32) {
        match (&self.ffn, &self.weights) {
            (Ffn::Glu { ffn, act }, FfnWeights::Glu { gate, up, down }) => {
                let ffn = *ffn as u32;
                p.matmuls(&[(*gate, s.gate, ffn), (*up, s.up, ffn)], s.normed, hidden);
                p.down(*down, [s.gate, s.up, s.act], s.tmp, hidden, ffn, *act);
            }
            (
                Ffn::Moe {
                    top_k, ffn, act, ..
                },
                FfnWeights::Moe(m, shared),
            ) => {
                let Some(sc) = &s.moe else {
                    unreachable!("moe layers have moe scratch")
                };
                let Some(mo) = mk.moe else {
                    unreachable!("moe layers have moe kernels")
                };
                p.moe(
                    m,
                    mo,
                    sc,
                    s.normed,
                    s.tmp,
                    hidden,
                    *ffn as u32,
                    *top_k as u32,
                    *act,
                );
                if let Some(sh) = shared {
                    let f = sh.ffn;
                    p.matmuls(&[(sh.gate, s.gate, f), (sh.up, s.up, f)], s.normed, hidden);
                    p.down(sh.down, [s.gate, s.up, s.act], s.sh, hidden, f, *act);
                    p.launch(
                        mk.shared_gate,
                        &[s.tmp, s.sh, s.normed, sh.gate_inp],
                        vec![Scalar::U32(hidden)],
                        [p.n, 1, 1],
                    );
                }
            }
            _ => unreachable!("layer weights follow its ffn spec"),
        }
    }
}
