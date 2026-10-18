use zengpu_spirv::{ZslShader, zsl};

pub(super) const HIP: &str = concat!(
    include_str!("../../kernels/hip/common.hip"),
    include_str!("../../kernels/hip/quant.hip"),
    include_str!("../../kernels/hip/attention.hip"),
    include_str!("../../kernels/hip/deltanet.hip"),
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
    push P { d: u32, heads: u32, kv_heads: u32, base: f32, eps: f32 }
    @workgroup_size(64)
    kernel head_norm_rope(x: device mut buffer<f32>, w: device buffer<f32>, xk: device mut buffer<f32>, wk: device buffer<f32>, meta: device buffer<u32>, p: P) {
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
        let theta0 = f32(meta[row * 2])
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
    push P { count: u32, width: u32, maxp: u32 }
    @workgroup_size(256)
    kernel store_kv(k: device buffer<f32>, v: device buffer<f32>, kc: device mut buffer<f16>, vc: device mut buffer<f16>, meta: device buffer<u32>, table: device buffer<u32>, p: P, id: global_id) {
        let i = id.x
        if i < p.count {
            let row = i / p.width
            let pos = meta[row * 2]
            let page = table[meta[row * 2 + 1] * p.maxp + pos / 64]
            let at = (page * 64 + pos - (pos / 64) * 64) * p.width + i - row * p.width
            kc[at] = k[i]
            vc[at] = v[i]
        }
    }
);

pub(super) const ARGMAX: ZslShader = zsl!(
    push P { n: u32, per: u32, groups: u32 }
    @workgroup_size(256)
    kernel argmax(x: device buffer<f32>, best: device mut buffer<f32>, at: device mut buffer<u32>, p: P) {
        shared sv: array<f32, 256>
        shared si: array<f32, 256>
        let lx = local_id().x
        let row = group_id().y
        let start = group_id().x * p.per
        let bv: f32 = 0.0 - 3.0e38
        let bi: f32 = 0.0
        for j in 0..(p.per + 255) / 256 {
            let k = j * 256 + lx
            let i = start + k
            if k < p.per && i < p.n {
                let v = x[row * p.n + i]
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
            let slot = row * p.groups + group_id().x
            best[slot] = sv[0]
            at[slot] = u32(si[0])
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

pub(super) const CONV_SILU: ZslShader = zsl!(
    push P { channels: u32, drafts: u32 }
    @workgroup_size(256)
    kernel conv_silu(x: device buffer<f32>, w: device buffer<f32>, hist: device mut buffer<f32>, out: device mut buffer<f32>, meta: device buffer<u32>, groups: device buffer<u32>, spec: device mut buffer<f32>, p: P, id: global_id) {
        let c = id.x
        if c < p.channels {
            let t0 = groups[id.y * 2]
            let n = groups[id.y * 2 + 1]
            let slot = meta[t0 * 2 + 1]
            let hb = slot * 3 * p.channels + c
            let h0 = hist[hb]
            let h1 = hist[hb + p.channels]
            let h2 = hist[hb + 2 * p.channels]
            let w0 = w[c * 4]
            let w1 = w[c * 4 + 1]
            let w2 = w[c * 4 + 2]
            let w3 = w[c * 4 + 3]
            for j in 0..n {
                let t = t0 + j
                let v = x[t * p.channels + c]
                let s = w0 * h0 + w1 * h1 + w2 * h2 + w3 * v
                out[t * p.channels + c] = s / (1.0 + exp(0.0 - s))
                h0 = h1
                h1 = h2
                h2 = v
                if j < p.drafts && j + 1 < n {
                    let kb = (slot * p.drafts + j) * 3 * p.channels + c
                    spec[kb] = h0
                    spec[kb + p.channels] = h1
                    spec[kb + 2 * p.channels] = h2
                }
            }
            hist[hb] = h0
            hist[hb + p.channels] = h1
            hist[hb + 2 * p.channels] = h2
        }
    }
);

pub(super) const L2_HEADS: ZslShader = zsl!(
    push P { dim: u32, heads: u32, stride: u32, offset: u32, scale: f32, eps: f32 }
    @workgroup_size(64)
    kernel l2_heads(x: device mut buffer<f32>, p: P) {
        let lx = local_id().x
        let row = group_id().x / p.heads
        let head = group_id().x - row * p.heads
        let base = row * p.stride + p.offset + head * p.dim
        let s: f32 = 0.0
        for j in 0..(p.dim + 63) / 64 {
            let i = lx + j * 64
            if i < p.dim {
                let v = x[base + i]
                s = s + v * v
            }
        }
        let total = workgroup_reduce_add(s)
        let inv = p.scale / sqrt(total + p.eps)
        for j in 0..(p.dim + 63) / 64 {
            let i = lx + j * 64
            if i < p.dim {
                x[base + i] = x[base + i] * inv
            }
        }
    }
);

pub(super) const GDN_GATES: ZslShader = zsl!(
    push P { count: u32, heads: u32 }
    @workgroup_size(256)
    kernel gdn_gates(alpha: device mut buffer<f32>, beta: device mut buffer<f32>, dt: device buffer<f32>, a: device buffer<f32>, p: P, id: global_id) {
        let i = id.x
        if i < p.count {
            let h = i - (i / p.heads) * p.heads
            let z = alpha[i] + dt[h]
            let sp: f32 = z
            if z < 20.0 {
                sp = log(1.0 + exp(z))
            }
            alpha[i] = exp(sp * a[h])
            beta[i] = 1.0 / (1.0 + exp(0.0 - beta[i]))
        }
    }
);

pub(super) const GATED_RMS: ZslShader = zsl!(
    push P { dim: u32, eps: f32 }
    @workgroup_size(128)
    kernel gated_rms(x: device mut buffer<f32>, z: device buffer<f32>, w: device buffer<f32>, p: P) {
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
                x[base + i] = x[base + i] * inv * w[i] * g / (1.0 + exp(0.0 - g))
            }
        }
    }
);

pub(super) const SPLIT_Q_ROPE: ZslShader = zsl!(
    push P { d: u32, heads: u32, kv_heads: u32, rope: u32, base: f32, eps: f32 }
    @workgroup_size(64)
    kernel split_q_rope(qg: device buffer<f32>, q: device mut buffer<f32>, w: device buffer<f32>, k: device mut buffer<f32>, wk: device buffer<f32>, meta: device buffer<u32>, p: P) {
        shared t: array<f32, 512>
        shared nw: array<f32, 512>
        let lx = local_id().x
        let all = p.heads + p.kv_heads
        let row = group_id().x / all
        let slot = group_id().x - row * all
        let src = row * p.heads * 2 * p.d + slot * 2 * p.d
        let q_off = (row * p.heads + slot) * p.d
        let k_off = (row * p.kv_heads + slot - p.heads) * p.d
        let s: f32 = 0.0
        for j in 0..(p.d + 63) / 64 {
            let i = lx + j * 64
            if i < p.d {
                let v: f32 = 0.0
                if slot < p.heads {
                    v = qg[src + i]
                    nw[i] = w[i]
                } else {
                    v = k[k_off + i]
                    nw[i] = wk[i]
                }
                t[i] = v
                s = s + v * v
            }
        }
        let total = workgroup_reduce_add(s)
        barrier()
        let inv = 1.0 / sqrt(total / f32(p.d) + p.eps)
        let half = p.rope / 2
        let theta0 = f32(meta[row * 2])
        for j in 0..(p.d + 63) / 64 {
            let i = lx + j * 64
            if i < p.d {
                let y: f32 = t[i] * inv * nw[i]
                if i < p.rope {
                    let pair = i - (i / half) * half
                    let theta = theta0 * pow(p.base, -2.0 * f32(pair) / f32(p.rope))
                    let c = cos(theta)
                    let sn = sin(theta)
                    if i < half {
                        y = y * c - t[i + half] * inv * nw[i + half] * sn
                    } else {
                        y = t[i - half] * inv * nw[i - half] * sn + y * c
                    }
                }
                if slot < p.heads {
                    q[q_off + i] = y
                } else {
                    k[k_off + i] = y
                }
            }
        }
    }
);

pub(super) const SIGMOID_GATE: ZslShader = zsl!(
    push P { count: u32, d: u32 }
    @workgroup_size(256)
    kernel sigmoid_gate(x: device mut buffer<f32>, qg: device buffer<f32>, p: P, id: global_id) {
        let i = id.x
        if i < p.count {
            let head = i / p.d
            let j = i - head * p.d
            let g = qg[head * 2 * p.d + p.d + j]
            x[i] = x[i] / (1.0 + exp(0.0 - g))
        }
    }
);

pub(super) const MTP_CONCAT: ZslShader = zsl!(
    push P { n: u32, eps: f32 }
    @workgroup_size(256)
    kernel mtp_concat(e: device buffer<f32>, h: device buffer<f32>, we: device buffer<f32>, wh: device buffer<f32>, out: device mut buffer<f32>, p: P) {
        let lx = local_id().x
        let base = group_id().x * p.n
        let se: f32 = 0.0
        let sh: f32 = 0.0
        for j in 0..(p.n + 255) / 256 {
            let i = lx + j * 256
            if i < p.n {
                let a = e[base + i]
                let b = h[base + i]
                se = se + a * a
                sh = sh + b * b
            }
        }
        let te = workgroup_reduce_add(se)
        barrier()
        let th = workgroup_reduce_add(sh)
        let ie = 1.0 / sqrt(te / f32(p.n) + p.eps)
        let ih = 1.0 / sqrt(th / f32(p.n) + p.eps)
        let ob = group_id().x * 2 * p.n
        for j in 0..(p.n + 255) / 256 {
            let i = lx + j * 256
            if i < p.n {
                out[ob + i] = e[base + i] * ie * we[i]
                out[ob + p.n + i] = h[base + i] * ih * wh[i]
            }
        }
    }
);
