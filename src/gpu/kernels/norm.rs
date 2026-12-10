use zengpu::shader::{ZslShader, zsl};

pub(in crate::gpu) const RMS_NORM: ZslShader = zsl!(
    push P { n: u32, eps: f32 }
    @workgroup_size(256)
    kernel rms_norm(x: device buffer<f32>, w: device buffer<f32>, out: device mut buffer<f32>, p: P) {
        let lx = local_id().x
        let base = group_id().x * p.n
        let s: f32 = 0.0
        for j in 0..(p.n + 255) / 256 {
            let i = lx + j * 256
            if i < p.n {
                let v = x[base + i]
                s = s + v * v
            }
        }
        let total = workgroup_reduce_add(s)
        let inv = 1.0 / sqrt(total / f32(p.n) + p.eps)
        for j in 0..(p.n + 255) / 256 {
            let i = lx + j * 256
            if i < p.n {
                out[base + i] = x[base + i] * inv * w[i]
            }
        }
    }
);

pub(in crate::gpu) const ADD: ZslShader = zsl!(
    push P { n: u32 }
    @workgroup_size(256)
    kernel add_into(x: device mut buffer<f32>, y: device buffer<f32>, p: P, id: global_id) {
        let i = id.x
        if i < p.n {
            x[i] = x[i] + y[i]
        }
    }
);

pub(in crate::gpu) const ADD_RMS_NORM: ZslShader = zsl!(
    push P { n: u32, eps: f32 }
    @workgroup_size(256)
    kernel add_rms_norm(x: device mut buffer<f32>, y: device buffer<f32>, w: device buffer<f32>, out: device mut buffer<f32>, p: P) {
        let lx = local_id().x
        let base = group_id().x * p.n
        let s: f32 = 0.0
        for j in 0..(p.n + 255) / 256 {
            let i = lx + j * 256
            if i < p.n {
                let v = x[base + i] + y[base + i]
                x[base + i] = v
                s = s + v * v
            }
        }
        let total = workgroup_reduce_add(s)
        let inv = 1.0 / sqrt(total / f32(p.n) + p.eps)
        for j in 0..(p.n + 255) / 256 {
            let i = lx + j * 256
            if i < p.n {
                out[base + i] = x[base + i] * inv * w[i]
            }
        }
    }
);

/// RMS norm of each `n`-wide group, group `g` scaled by weight row `g % wrap`.
pub(in crate::gpu) const GROUP_RMS: ZslShader = zsl!(
    push P { n: u32, wrap: u32, eps: f32 }
    @workgroup_size(256)
    kernel group_rms(x: device buffer<f32>, w: device buffer<f32>, out: device mut buffer<f32>, p: P) {
        let lx = local_id().x
        let g = group_id().x
        let base = g * p.n
        let wb = (g - (g / p.wrap) * p.wrap) * p.n
        let s: f32 = 0.0
        for j in 0..(p.n + 255) / 256 {
            let i = lx + j * 256
            if i < p.n {
                let v = x[base + i]
                s = s + v * v
            }
        }
        let total = workgroup_reduce_add(s)
        let inv = 1.0 / sqrt(total / f32(p.n) + p.eps)
        for j in 0..(p.n + 255) / 256 {
            let i = lx + j * 256
            if i < p.n {
                out[base + i] = x[base + i] * inv * w[wb + i]
            }
        }
    }
);

/// Gated rms norm of each `dim` head of `x` in place, also into `half` as
/// f16 when `pack` is set.
pub(in crate::gpu) const GATED_RMS: ZslShader = zsl!(
    push P { dim: u32, eps: f32, sigmoid: u32, pack: u32 }
    @workgroup_size(128)
    kernel gated_rms(x: device mut buffer<f32>, z: device buffer<f32>, w: device buffer<f32>, half: device mut buffer<f16>, p: P) {
        let lx = local_id().x
        let base = group_id().x * p.dim
        let s: f32 = 0.0
        for j in 0..(p.dim + 127) / 128 {
            let i = lx + j * 128
            if i < p.dim {
                let v = x[base + i]
                s = s + v * v
            }
        }
        let total = workgroup_reduce_add(s)
        let inv = 1.0 / sqrt(total / f32(p.dim) + p.eps)
        for j in 0..(p.dim + 127) / 128 {
            let i = lx + j * 128
            if i < p.dim {
                let g = z[base + i]
                let gate: f32 = g / (1.0 + exp(0.0 - g))
                if p.sigmoid > 0 {
                    gate = 1.0 / (1.0 + exp(0.0 - g))
                }
                let o = x[base + i] * inv * w[i] * gate
                x[base + i] = o
                if p.pack != 0 {
                    half[base + i] = o
                }
            }
        }
    }
);
