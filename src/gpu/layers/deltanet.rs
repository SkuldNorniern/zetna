use zengpu::hal::{BufferHandle, Scalar};

use super::super::GpuModelError;
use super::super::engine::{DEEP_LANES, MAX_DRAFT};
use super::super::plan::{Gpu, Plan, Weight, flat};
use super::super::stage::{Shape, Stage};
use crate::arch::{DeltaNet, Gate};
use crate::gguf::GgufFile;

pub(in crate::gpu) struct DeltaWeights {
    pub spec: DeltaNet,
    qkv: Weight,
    z: Weight,
    alpha: Weight,
    beta: Weight,
    out: Weight,
    a: BufferHandle,
    dt: BufferHandle,
    conv: BufferHandle,
    norm: BufferHandle,
    pub hist: BufferHandle,
    pub state: BufferHandle,
    /// History and state after each draft row, to roll back a rejection:
    /// after the first row per sequence, then after each later draft row
    /// per deep-draft lane.
    pub spec_hist: BufferHandle,
    pub spec_state: BufferHandle,
    pub hist_bytes: u64,
    pub state_bytes: u64,
    seqs: u32,
}

/// Rollback slots of `seqs` sequences: one each after the first row, and
/// one per lane and later draft row.
pub(in crate::gpu) fn spec_slots(seqs: usize) -> usize {
    seqs + DEEP_LANES * (MAX_DRAFT - 1)
}

/// Slot holding the state after draft row `step` of `seq` on `lane`.
pub(in crate::gpu) fn spec_slot(seqs: usize, seq: usize, step: usize, lane: usize) -> u64 {
    match step {
        0 => seq as u64,
        _ => (seqs + lane * (MAX_DRAFT - 1) + step - 1) as u64,
    }
}

impl DeltaWeights {
    pub fn load(
        gpu: &mut Gpu,
        g: &GgufFile,
        spec: &DeltaNet,
        name: impl Fn(&str) -> String,
        seqs: usize,
    ) -> Result<Self, GpuModelError> {
        let hist_bytes = (spec.conv_kernel - 1) * spec.channels() * 4;
        let state_bytes = spec.v_heads * spec.k_dim * spec.v_dim * 4;
        let (channels, vd, vh) = (spec.channels(), spec.v_heads * spec.v_dim, spec.v_heads);
        let merged = g.tensor(&name("attn_qkv_gate.weight")).is_some();
        let (qkv, z, alpha, beta) = match merged {
            true => {
                let qz = name("attn_qkv_gate.weight");
                let ba = name("ssm_beta_alpha.weight");
                (
                    gpu.upload_rows(g, &qz, Some(0..channels))?,
                    gpu.upload_rows(g, &qz, Some(channels..channels + vd))?,
                    gpu.upload_rows(g, &ba, Some(vh..2 * vh))?,
                    gpu.upload_rows(g, &ba, Some(0..vh))?,
                )
            }
            false => (
                gpu.upload(g, &name("attn_qkv.weight"))?,
                gpu.upload(g, &name("attn_gate.weight"))?,
                gpu.upload(g, &name("ssm_alpha.weight"))?,
                gpu.upload(g, &name("ssm_beta.weight"))?,
            ),
        };
        Ok(Self {
            spec: spec.clone(),
            qkv,
            z,
            alpha,
            beta,
            out: gpu.upload(g, &name("ssm_out.weight"))?,
            a: gpu.upload_f32(g, &name("ssm_a"))?,
            dt: gpu.upload_f32(g, &name("ssm_dt.bias"))?,
            conv: gpu.upload_f32(g, &name("ssm_conv1d.weight"))?,
            norm: gpu.upload_f32(g, &name("ssm_norm.weight"))?,
            hist: gpu.buffer(seqs * hist_bytes)?,
            state: gpu.buffer(seqs * state_bytes)?,
            spec_hist: gpu.buffer(spec_slots(seqs) * hist_bytes)?,
            spec_state: gpu.buffer(spec_slots(seqs) * state_bytes)?,
            seqs: seqs as u32,
            hist_bytes: hist_bytes as u64,
            state_bytes: state_bytes as u64,
        })
    }
}

impl Stage {
    pub(in crate::gpu) fn delta_net(
        &self,
        p: &mut Plan<'_>,
        d: &DeltaWeights,
        hidden: u32,
        eps: f32,
        shape: Shape,
    ) {
        let (s, n, mk, c) = (&self.s, p.n, &self.mk, &d.spec);
        let groups = shape.groups;
        let (kd, vd) = ((c.k_heads * c.k_dim) as u32, (c.v_heads * c.v_dim) as u32);
        let channels = 2 * kd + vd;
        let vh = c.v_heads as u32;
        p.matmuls(
            &[(d.qkv, s.mixed, channels), (d.z, s.z, vd)],
            s.normed,
            hidden,
        );
        p.matmuls(
            &[(d.alpha, s.alpha, vh), (d.beta, s.beta, vh)],
            s.normed,
            hidden,
        );
        p.launch(
            mk.conv,
            &[
                s.mixed,
                d.conv,
                d.hist,
                s.conv,
                s.meta,
                s.groups,
                d.spec_hist,
            ],
            vec![
                Scalar::U32(channels),
                Scalar::U32(MAX_DRAFT as u32),
                Scalar::U32(d.seqs),
            ],
            [channels.div_ceil(256), groups, p.n.div_ceil(16)],
        );
        let kh = c.k_heads as u32;
        p.launch(
            mk.l2,
            &[s.conv],
            vec![
                Scalar::U32(c.k_dim as u32),
                Scalar::U32(2 * kh),
                Scalar::U32(channels),
                Scalar::U32(kh),
                Scalar::F32(1.0 / (c.k_dim as f32).sqrt()),
                Scalar::F32(eps),
            ],
            [n * 2 * kh, 1, 1],
        );
        p.launch(
            mk.gates,
            &[s.alpha, s.beta, d.dt, d.a],
            vec![Scalar::U32(n * vh), Scalar::U32(vh)],
            flat(n * vh),
        );
        p.launch(
            mk.delta,
            &[
                s.conv,
                s.alpha,
                s.beta,
                d.state,
                s.o,
                s.meta,
                s.groups,
                d.spec_state,
            ],
            vec![
                Scalar::U32(MAX_DRAFT as u32),
                Scalar::U32(d.seqs),
                Scalar::U32(c.k_heads as u32),
                Scalar::U32(vh),
                Scalar::U32(channels),
            ],
            [vh, groups, 1],
        );
        let half = p.f16_slot(d.out);
        p.launch(
            mk.gated_rms,
            &[s.o, s.z, d.norm, half.unwrap_or(s.o)],
            vec![
                Scalar::U32(c.v_dim as u32),
                Scalar::F32(eps),
                Scalar::U32(u32::from(c.out_gate == Gate::Sigmoid)),
                Scalar::U32(u32::from(half.is_some())),
            ],
            [n * vh, 1, 1],
        );
        if half.is_some() {
            p.set_packed(s.o, vd);
        }
        p.matmul(d.out, s.o, s.tmp, hidden, vd);
    }
}
