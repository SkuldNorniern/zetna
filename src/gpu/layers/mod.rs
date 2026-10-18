//! Weights and plan ops of each kind of layer the engine runs.

pub(super) mod attention;
pub(super) mod deltanet;

use zengpu_hal::{BufferHandle, GpuError, PipelineHandle};

use super::GpuModelError;
use super::kernels;
use super::plan::{Gpu, Kernels, Plan, Weight};
use super::stage::Scratch;
use crate::arch::{Ffn, LayerSpec, Mixer};
use crate::gguf::GgufFile;
use attention::AttnWeights;
use deltanet::DeltaWeights;

pub(super) struct MixerKernels {
    pub conv: PipelineHandle,
    pub l2: PipelineHandle,
    pub gates: PipelineHandle,
    pub gated_rms: PipelineHandle,
    pub split: PipelineHandle,
    pub sigmoid_gate: PipelineHandle,
    pub delta: PipelineHandle,
    pub mtp_concat: PipelineHandle,
}

impl MixerKernels {
    pub fn new(gpu: &mut Gpu, k: &Kernels) -> Result<Self, GpuError> {
        Ok(Self {
            conv: gpu.zsl(&kernels::CONV_SILU, 256)?,
            l2: gpu.zsl(&kernels::L2_HEADS, 64)?,
            gates: gpu.zsl(&kernels::GDN_GATES, 256)?,
            gated_rms: gpu.zsl(&kernels::GATED_RMS, 128)?,
            split: gpu.zsl(&kernels::SPLIT_Q_ROPE, 64)?,
            sigmoid_gate: gpu.zsl(&kernels::SIGMOID_GATE, 256)?,
            delta: gpu.pipe(k.hip, "delta_rule_128", 128)?,
            mtp_concat: gpu.zsl(&kernels::MTP_CONCAT, 256)?,
        })
    }
}

pub(super) enum MixerWeights {
    Attention(AttnWeights),
    DeltaNet(DeltaWeights),
}

pub(super) struct Layer {
    pub mixer_norm: BufferHandle,
    pub ffn_norm: BufferHandle,
    pub mixer: MixerWeights,
    pub ffn: Ffn,
    gate: Weight,
    up: Weight,
    down: Weight,
}

impl Layer {
    /// Block `i` of the GGUF; `kv` counts attention layers loaded so far.
    pub fn load(
        gpu: &mut Gpu,
        g: &GgufFile,
        spec: &LayerSpec,
        i: usize,
        kv: &mut usize,
        seqs: usize,
    ) -> Result<Self, GpuModelError> {
        let name = |n: &str| format!("blk.{i}.{n}");
        let mixer = match &spec.mixer {
            Mixer::Attention(a) => {
                *kv += 1;
                MixerWeights::Attention(AttnWeights::load(gpu, g, a, name, *kv - 1)?)
            }
            Mixer::DeltaNet(d) => {
                MixerWeights::DeltaNet(DeltaWeights::load(gpu, g, d, name, seqs)?)
            }
        };
        Ok(Self {
            mixer_norm: gpu.upload_f32(g, &name(&format!("{}.weight", spec.norms.mixer)))?,
            ffn_norm: gpu.upload_f32(g, &name(&format!("{}.weight", spec.norms.ffn)))?,
            mixer,
            ffn: spec.ffn.clone(),
            gate: gpu.upload(g, &name("ffn_gate.weight"))?,
            up: gpu.upload(g, &name("ffn_up.weight"))?,
            down: gpu.upload(g, &name("ffn_down.weight"))?,
        })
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
    pub fn ffn(&self, p: &mut Plan<'_>, s: &Scratch, hidden: u32) {
        match self.ffn {
            Ffn::SwiGlu { ffn } => {
                let ffn = ffn as u32;
                p.matmuls(
                    &[(self.gate, s.gate, ffn), (self.up, s.up, ffn)],
                    s.normed,
                    hidden,
                );
                p.down(self.down, [s.gate, s.up, s.act], s.tmp, hidden, ffn);
            }
        }
    }
}
