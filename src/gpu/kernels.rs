use zengpu_spirv::{ZslShader, zsl};

pub(super) const HIP_DECODE: &str = include_str!("../../kernels/hip/decode.hip");

pub(super) const EMBED_Q8_0: ZslShader = zsl!(
    push P { n: u32, hidden: u32 }
    @workgroup_size(256)
    kernel embed_q8_0(table: device buffer<u32>, scales: device buffer<f16>, ids: device buffer<u32>, out: device mut buffer<f32>, p: P, id: global_id) {
        let i = id.x
        if i < p.n * p.hidden {
            let row = i / p.hidden
            let col = i - row * p.hidden
            let b = ids[row] * (p.hidden >> 5) + (col >> 5)
            let at = b * 34 + 2 + (col & 31)
            let q = (table[at >> 2] >> ((at & 3) << 3)) & 255
            out[i] = scales[b * 17] * (f32(q) - 256.0 * f32(q >> 7))
        }
    }
);

pub(super) const RMS_NORM: ZslShader = zsl!(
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

pub(super) const HEAD_NORM_ROPE: ZslShader = zsl!(
    push P { d: u32, heads: u32, kv_heads: u32, pos: u32, base: f32, eps: f32 }
    @workgroup_size(64)
    kernel head_norm_rope(x: device mut buffer<f32>, w: device buffer<f32>, xk: device mut buffer<f32>, wk: device buffer<f32>, p: P) {
        shared t: array<f32, 512>
        shared nw: array<f32, 512>
        let lx = local_id().x
        let all = p.heads + p.kv_heads
        let row = group_id().x / all
        let slot = group_id().x - row * all
        let q_off = (row * p.heads + slot) * p.d
        let k_off = (row * p.kv_heads + slot - p.heads) * p.d
        let s: f32 = 0.0
        for j in 0..(p.d + 63) / 64 {
            let i = lx + j * 64
            if i < p.d {
                let v: f32 = 0.0
                if slot < p.heads {
                    v = x[q_off + i]
                    nw[i] = w[i]
                } else {
                    v = xk[k_off + i]
                    nw[i] = wk[i]
                }
                t[i] = v
                s = s + v * v
            }
        }
        let total = workgroup_reduce_add(s)
        barrier()
        let inv = 1.0 / sqrt(total / f32(p.d) + p.eps)
        let half = p.d / 2
        let theta0 = f32(p.pos + row)
        for j in 0..(half + 63) / 64 {
            let i = lx + j * 64
            if i < half {
                let a = t[i] * inv * nw[i]
                let b = t[i + half] * inv * nw[i + half]
                let theta = theta0 * pow(p.base, -2.0 * f32(i) / f32(p.d))
                let c = cos(theta)
                let sn = sin(theta)
                if slot < p.heads {
                    x[q_off + i] = a * c - b * sn
                    x[q_off + i + half] = a * sn + b * c
                } else {
                    xk[k_off + i] = a * c - b * sn
                    xk[k_off + i + half] = a * sn + b * c
                }
            }
        }
    }
);

pub(super) const ADD: ZslShader = zsl!(
    push P { n: u32 }
    @workgroup_size(256)
    kernel add_into(x: device mut buffer<f32>, y: device buffer<f32>, p: P, id: global_id) {
        let i = id.x
        if i < p.n {
            x[i] = x[i] + y[i]
        }
    }
);

pub(super) const SILU_MUL: ZslShader = zsl!(
    push P { n: u32 }
    @workgroup_size(256)
    kernel silu_mul(gate: device buffer<f32>, up: device buffer<f32>, out: device mut buffer<f32>, p: P, id: global_id) {
        let i = id.x
        if i < p.n {
            let g = gate[i]
            out[i] = g / (1.0 + exp(0.0 - g)) * up[i]
        }
    }
);

pub(super) const STORE_KV: ZslShader = zsl!(
    push P { count: u32, offset: u32 }
    @workgroup_size(256)
    kernel store_kv(k: device buffer<f32>, v: device buffer<f32>, kc: device mut buffer<f16>, vc: device mut buffer<f16>, p: P, id: global_id) {
        let i = id.x
        if i < p.count {
            kc[p.offset + i] = k[i]
            vc[p.offset + i] = v[i]
        }
    }
);

pub(super) const ARGMAX: ZslShader = zsl!(
    push P { n: u32, per: u32 }
    @workgroup_size(256)
    kernel argmax(x: device buffer<f32>, best: device mut buffer<f32>, at: device mut buffer<u32>, p: P) {
        shared sv: array<f32, 256>
        shared si: array<f32, 256>
        let lx = local_id().x
        let start = group_id().x * p.per
        let bv: f32 = 0.0 - 3.0e38
        let bi: f32 = 0.0
        for j in 0..(p.per + 255) / 256 {
            let k = j * 256 + lx
            let i = start + k
            if k < p.per && i < p.n {
                let v = x[i]
                if v > bv {
                    bv = v
                    bi = f32(i)
                }
            }
        }
        sv[lx] = bv
        si[lx] = bi
        barrier()
        for r in 0..8 {
            let s = 128 >> r
            if lx < s {
                let ov = sv[lx + s]
                let oi = si[lx + s]
                if ov > sv[lx] || (ov == sv[lx] && oi < si[lx]) {
                    sv[lx] = ov
                    si[lx] = oi
                }
            }
            barrier()
        }
        if lx == 0 {
            best[group_id().x] = sv[0]
            at[group_id().x] = u32(si[0])
        }
    }
);

pub(super) const ADD_RMS_NORM: ZslShader = zsl!(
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
