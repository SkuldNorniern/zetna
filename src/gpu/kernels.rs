use zengpu::shader::{ZslShader, zsl};

pub(super) const HIP: &str = concat!(
    include_str!("../../kernels/hip/common.hip"),
    include_str!("../../kernels/hip/quant.hip"),
    include_str!("../../kernels/hip/attention.hip"),
    include_str!("../../kernels/hip/deltanet.hip"),
    include_str!("../../kernels/hip/ops.hip"),
    include_str!("../../kernels/hip/moe.hip"),
    include_str!("../../kernels/hip/qsa.hip"),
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

pub(super) const STORE_KV: ZslShader = zsl!(
    push P { count: u32, width: u32, maxp: u32, ring: u32 }
    @workgroup_size(256)
    kernel store_kv(k: device buffer<f32>, v: device buffer<f32>, kc: device mut buffer<f16>, vc: device mut buffer<f16>, meta: device buffer<u32>, table: device buffer<u32>, p: P, id: global_id) {
        let i = id.x
        if i < p.count {
            let row = i / p.width
            let pos = meta[row * 2]
            if p.ring > 0 {
                pos = pos - (pos / p.ring) * p.ring
            }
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
    push P { channels: u32, drafts: u32, seqs: u32 }
    @workgroup_size(256)
    kernel conv_silu(x: device buffer<f32>, w: device buffer<f32>, hist: device mut buffer<f32>, out: device mut buffer<f32>, meta: device buffer<u32>, groups: device buffer<u32>, spec: device mut buffer<f32>, p: P, id: global_id) {
        let c = id.x
        if c < p.channels {
            let t0 = groups[id.y * 2]
            let n = groups[id.y * 2 + 1] & 65535
            let lane = groups[id.y * 2 + 1] >> 16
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
                if j + 1 < n && (j == 0 || (j < p.drafts && lane > 0)) {
                    let at = slot
                    if j > 0 {
                        at = p.seqs + (lane - 1) * (p.drafts - 1) + j - 1
                    }
                    let kb = at * 3 * p.channels + c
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
    push P { dim: u32, eps: f32, sigmoid: u32 }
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
                let gate: f32 = g / (1.0 + exp(0.0 - g))
                if p.sigmoid > 0 {
                    gate = 1.0 / (1.0 + exp(0.0 - g))
                }
                x[base + i] = x[base + i] * inv * w[i] * gate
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
    push P { n: u32, eps: f32, streams: u32 }
    @workgroup_size(256)
    kernel mtp_concat(e: device buffer<f32>, h: device buffer<f32>, we: device buffer<f32>, wh: device buffer<f32>, out: device mut buffer<f32>, p: P) {
        let lx = local_id().x
        let g = group_id().x
        let row = g / p.streams
        let st = g - row * p.streams
        let eb = row * p.n
        let hbase = g * p.n
        let se: f32 = 0.0
        let sh: f32 = 0.0
        for j in 0..(p.n + 255) / 256 {
            let i = lx + j * 256
            if i < p.n {
                let a = e[eb + i]
                let b = h[hbase + i]
                se = se + a * a
                sh = sh + b * b
            }
        }
        let te = workgroup_reduce_add(se)
        barrier()
        let th = workgroup_reduce_add(sh)
        let ie = 1.0 / sqrt(te / f32(p.n) + p.eps)
        let ih = 1.0 / sqrt(th / f32(p.n) + p.eps)
        let ob = g * 2 * p.n
        for j in 0..(p.n + 255) / 256 {
            let i = lx + j * 256
            if i < p.n {
                out[ob + i] = e[eb + i] * ie * we[i]
                out[ob + p.n + i] = h[hbase + i] * ih * wh[st * p.n + i]
            }
        }
    }
);

/// RMS norm of each `n`-wide group, group `g` scaled by weight row `g % wrap`.
pub(super) const GROUP_RMS: ZslShader = zsl!(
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

/// Splits each row of `rank + k` scaled values into silu'd low-rank inputs
/// and `k` raw injection logits.
pub(super) const HC_SPLIT: ZslShader = zsl!(
    push P { count: u32, rank: u32, k: u32, scale: f32 }
    @workgroup_size(256)
    kernel hc_split(x: device buffer<f32>, lo: device mut buffer<f32>, inj: device mut buffer<f32>, p: P, id: global_id) {
        let i = id.x
        if i < p.count {
            let w = p.rank + p.k
            let row = i / w
            let j = i - row * w
            let v = x[i] * p.scale
            if j < p.rank {
                lo[row * p.rank + j] = v / (1.0 + exp(0.0 - v))
            } else {
                inj[row * p.k + j - p.rank] = v
            }
        }
    }
);

/// Mean over the streams of each normed stream times the sigmoid of its gate.
pub(super) const HC_PRE: ZslShader = zsl!(
    push P { count: u32, n: u32, streams: u32 }
    @workgroup_size(256)
    kernel hc_pre(xn: device buffer<f32>, gate: device buffer<f32>, out: device mut buffer<f32>, p: P, id: global_id) {
        let i = id.x
        if i < p.count {
            let row = i / p.n
            let j = i - row * p.n
            let acc: f32 = 0.0
            for st in 0..p.streams {
                let at = (row * p.streams + st) * p.n + j
                acc = acc + xn[at] / (1.0 + exp(0.0 - gate[at]))
            }
            out[i] = acc / f32(p.streams)
        }
    }
);

/// Adds the block output into every stream, scaled by twice the sigmoid of
/// that stream's injection logit.
pub(super) const HC_POST: ZslShader = zsl!(
    push P { count: u32, n: u32, streams: u32 }
    @workgroup_size(256)
    kernel hc_post(x: device mut buffer<f32>, b: device buffer<f32>, inj: device buffer<f32>, p: P, id: global_id) {
        let i = id.x
        if i < p.count {
            let rs = i / p.n
            let j = i - rs * p.n
            let row = rs / p.streams
            x[i] = x[i] + 2.0 / (1.0 + exp(0.0 - inj[rs])) * b[row * p.n + j]
        }
    }
);

/// Copies each row into every stream.
pub(super) const HC_SPREAD: ZslShader = zsl!(
    push P { count: u32, n: u32, streams: u32 }
    @workgroup_size(256)
    kernel hc_spread(e: device buffer<f32>, x: device mut buffer<f32>, p: P, id: global_id) {
        let i = id.x
        if i < p.count {
            let rs = i / p.n
            let j = i - rs * p.n
            x[i] = e[(rs / p.streams) * p.n + j]
        }
    }
);

/// Adds the shared expert output scaled by the sigmoid of its gate's dot
/// product with the normed row.
pub(super) const SHARED_GATE: ZslShader = zsl!(
    push P { n: u32 }
    @workgroup_size(256)
    kernel shared_gate(out: device mut buffer<f32>, sh: device buffer<f32>, x: device buffer<f32>, w: device buffer<f32>, p: P) {
        let lx = local_id().x
        let base = group_id().x * p.n
        let s: f32 = 0.0
        for j in 0..(p.n + 255) / 256 {
            let i = lx + j * 256
            if i < p.n {
                s = s + x[base + i] * w[i]
            }
        }
        let total = workgroup_reduce_add(s)
        let g = 1.0 / (1.0 + exp(0.0 - total))
        for j in 0..(p.n + 255) / 256 {
            let i = lx + j * 256
            if i < p.n {
                out[base + i] = out[base + i] + g * sh[base + i]
            }
        }
    }
);

/// Per row and stream: the gate between the normed n-gram key and the
/// normed residual stream, the normed gated value for the conv, and the
/// gated value added into the stream.
pub(super) const PLE_GATE: ZslShader = zsl!(
    push P { n: u32, streams: u32, eps: f32 }
    @workgroup_size(256)
    kernel ple_gate(key: device buffer<f32>, x: device mut buffer<f32>, value: device buffer<f32>, nk: device buffer<f32>, nq: device buffer<f32>, nc: device buffer<f32>, gate: device mut buffer<f32>, normed: device mut buffer<f32>, p: P) {
        let lx = local_id().x
        let g = group_id().x
        let row = g / p.streams
        let st = g - row * p.streams
        let base = g * p.n
        let vb = row * p.n
        let wb = st * p.n
        let sk: f32 = 0.0
        let sx: f32 = 0.0
        let sd: f32 = 0.0
        let sv: f32 = 0.0
        for j in 0..(p.n + 255) / 256 {
            let i = lx + j * 256
            if i < p.n {
                let a = key[base + i]
                let b = x[base + i]
                let v = value[vb + i]
                sk = sk + a * a
                sx = sx + b * b
                sd = sd + a * nk[wb + i] * b * nq[wb + i]
                sv = sv + v * v
            }
        }
        let tk = workgroup_reduce_add(sk)
        barrier()
        let tx = workgroup_reduce_add(sx)
        barrier()
        let td = workgroup_reduce_add(sd)
        barrier()
        let tv = workgroup_reduce_add(sv)
        let nf = f32(p.n)
        let ik = 1.0 / sqrt(tk / nf + p.eps)
        let ix = 1.0 / sqrt(tx / nf + p.eps)
        let sc = td * ik * ix / sqrt(nf)
        let mag: f32 = sc
        if sc < 0.0 {
            mag = 0.0 - sc
        }
        if mag < 0.000001 {
            mag = 0.000001
        }
        let sg: f32 = sqrt(mag)
        if sc < 0.0 {
            sg = 0.0 - sg
        }
        if sc == 0.0 {
            sg = 0.0
        }
        let gt = 1.0 / (1.0 + exp(0.0 - sg))
        let ig = 1.0 / sqrt(gt * gt * tv / nf + p.eps)
        if lx == 0 {
            gate[g] = gt
        }
        barrier()
        for j in 0..(p.n + 255) / 256 {
            let i = lx + j * 256
            if i < p.n {
                let gv = value[vb + i] * gt
                normed[base + i] = gv * ig * nc[wb + i]
                x[base + i] = x[base + i] + gv
            }
        }
    }
);

/// Depthwise causal conv of four taps three rows apart over the normed
/// gated values, with nine rows of history per sequence; adds the silu of
/// the conv into the residual.
pub(super) const PLE_CONV: ZslShader = zsl!(
    push P { channels: u32, drafts: u32, seqs: u32 }
    @workgroup_size(256)
    kernel ple_conv(u: device buffer<f32>, w: device buffer<f32>, hist: device mut buffer<f32>, x: device mut buffer<f32>, meta: device buffer<u32>, groups: device buffer<u32>, spec: device mut buffer<f32>, p: P, id: global_id) {
        let c = id.x
        if c < p.channels {
            let t0 = groups[id.y * 2]
            let n = groups[id.y * 2 + 1] & 65535
            let lane = groups[id.y * 2 + 1] >> 16
            let slot = meta[t0 * 2 + 1]
            let cc = p.channels
            let hb = slot * 9 * cc + c
            let h0 = hist[hb]
            let h1 = hist[hb + cc]
            let h2 = hist[hb + 2 * cc]
            let h3 = hist[hb + 3 * cc]
            let h4 = hist[hb + 4 * cc]
            let h5 = hist[hb + 5 * cc]
            let h6 = hist[hb + 6 * cc]
            let h7 = hist[hb + 7 * cc]
            let h8 = hist[hb + 8 * cc]
            let w0 = w[c * 4]
            let w1 = w[c * 4 + 1]
            let w2 = w[c * 4 + 2]
            let w3 = w[c * 4 + 3]
            for j in 0..n {
                let t = t0 + j
                let v = u[t * cc + c]
                let s = w0 * h0 + w1 * h3 + w2 * h6 + w3 * v
                x[t * cc + c] = x[t * cc + c] + s / (1.0 + exp(0.0 - s))
                h0 = h1
                h1 = h2
                h2 = h3
                h3 = h4
                h4 = h5
                h5 = h6
                h6 = h7
                h7 = h8
                h8 = v
                if j + 1 < n && (j == 0 || (j < p.drafts && lane > 0)) {
                    let at = slot
                    if j > 0 {
                        at = p.seqs + (lane - 1) * (p.drafts - 1) + j - 1
                    }
                    let kb = at * 9 * cc + c
                    spec[kb] = h0
                    spec[kb + cc] = h1
                    spec[kb + 2 * cc] = h2
                    spec[kb + 3 * cc] = h3
                    spec[kb + 4 * cc] = h4
                    spec[kb + 5 * cc] = h5
                    spec[kb + 6 * cc] = h6
                    spec[kb + 7 * cc] = h7
                    spec[kb + 8 * cc] = h8
                }
            }
            hist[hb] = h0
            hist[hb + cc] = h1
            hist[hb + 2 * cc] = h2
            hist[hb + 3 * cc] = h3
            hist[hb + 4 * cc] = h4
            hist[hb + 5 * cc] = h5
            hist[hb + 6 * cc] = h6
            hist[hb + 7 * cc] = h7
            hist[hb + 8 * cc] = h8
        }
    }
);

/// Counts the pairs routed to each expert into `count[0..experts]`.
pub(super) const MOE_COUNT: ZslShader = zsl!(
    push P { pairs: u32 }
    @workgroup_size(256)
    kernel moe_count(ids: device buffer<u32>, count: device mut buffer<u32>, p: P, id: global_id) {
        let i = id.x
        if i < p.pairs {
            atomic_add(count, ids[i], 1u)
        }
    }
);

/// One workgroup: each expert's first sorted slot into `start`, the total
/// after them, the count of experts with pairs and then those experts; zeroes
/// `count` and the placing counters after it for the next pass.
pub(super) const MOE_SCAN: ZslShader = zsl!(
    push P { experts: u32 }
    @workgroup_size(1024)
    kernel moe_scan(count: device mut buffer<u32>, start: device mut buffer<u32>, p: P) {
        shared tot: array<u32, 64>
        shared act: array<u32, 64>
        let t = local_id().x
        let c: u32 = 0u
        if t < p.experts {
            c = count[t]
            count[t] = 0u
            count[p.experts + t] = 0u
        }
        let a: u32 = 0u
        if c > 0u {
            a = 1u
        }
        let ex = subgroup_scan_exclusive_add(c)
        let ax = subgroup_scan_exclusive_add(a)
        let sg = subgroup_id()
        if subgroup_local_id() == subgroup_size() - 1u {
            tot[sg] = ex + c
            act[sg] = ax + a
        }
        barrier()
        let base: u32 = 0u
        let abase: u32 = 0u
        for j in 0..sg {
            base = base + tot[j]
            abase = abase + act[j]
        }
        if t < p.experts {
            start[t] = base + ex
            if a > 0u {
                start[p.experts + 2u + abase + ax] = t
            }
            if t == p.experts - 1u {
                start[p.experts] = base + ex + c
                start[p.experts + 1u] = abase + ax + a
            }
        }
    }
);

/// Each pair's slot in its expert's run: `order[slot]` is the pair and
/// `pos[pair]` the slot.
pub(super) const MOE_PLACE: ZslShader = zsl!(
    push P { pairs: u32, experts: u32 }
    @workgroup_size(256)
    kernel moe_place(ids: device buffer<u32>, start: device buffer<u32>, count: device mut buffer<u32>, order: device mut buffer<u32>, pos: device mut buffer<u32>, p: P, id: global_id) {
        let i = id.x
        if i < p.pairs {
            let e = ids[i]
            let slot = atomic_add(count, p.experts + e, 1u)
            let s = start[e] + slot
            order[s] = i
            pos[i] = s
        }
    }
);

/// Router logits for many rows: `out[row][expert]` = x row dot router row, as
/// 64 by 64 tiles over 16-wide slices of `h`; `h` must be a multiple of 16.
pub(super) const ROUTER_GEMM: ZslShader = zsl!(
    push P { rows: u32, experts: u32, h: u32 }
    @workgroup_size(256)
    kernel router_gemm(x: device buffer<f32>, w: device buffer<f32>, out: device mut buffer<f32>, p: P) {
        shared xs: array<f32, 1024>
        shared ws: array<f32, 1024>
        let t = local_id().x
        let tx = t - (t / 16u) * 16u
        let ty = t / 16u
        let r0 = group_id().y * 64u
        let e0 = group_id().x * 64u
        let a00: f32 = 0.0
        let a01: f32 = 0.0
        let a02: f32 = 0.0
        let a03: f32 = 0.0
        let a10: f32 = 0.0
        let a11: f32 = 0.0
        let a12: f32 = 0.0
        let a13: f32 = 0.0
        let a20: f32 = 0.0
        let a21: f32 = 0.0
        let a22: f32 = 0.0
        let a23: f32 = 0.0
        let a30: f32 = 0.0
        let a31: f32 = 0.0
        let a32: f32 = 0.0
        let a33: f32 = 0.0
        for kb in 0..p.h / 16u {
            for q in 0..4 {
                let idx = q * 256u + t
                let r = idx / 16u
                let kk = idx - r * 16u
                let xv: f32 = 0.0
                if r0 + r < p.rows {
                    xv = x[(r0 + r) * p.h + kb * 16u + kk]
                }
                xs[kk * 64u + r] = xv
                let wv: f32 = 0.0
                if e0 + r < p.experts {
                    wv = w[(e0 + r) * p.h + kb * 16u + kk]
                }
                ws[kk * 64u + r] = wv
            }
            barrier()
            for kk in 0..16 {
                let x0 = xs[kk * 64u + ty * 4u + 0u]
                let x1 = xs[kk * 64u + ty * 4u + 1u]
                let x2 = xs[kk * 64u + ty * 4u + 2u]
                let x3 = xs[kk * 64u + ty * 4u + 3u]
                let w0 = ws[kk * 64u + tx + 0u]
                let w1 = ws[kk * 64u + tx + 16u]
                let w2 = ws[kk * 64u + tx + 32u]
                let w3 = ws[kk * 64u + tx + 48u]
                a00 = a00 + x0 * w0
                a01 = a01 + x0 * w1
                a02 = a02 + x0 * w2
                a03 = a03 + x0 * w3
                a10 = a10 + x1 * w0
                a11 = a11 + x1 * w1
                a12 = a12 + x1 * w2
                a13 = a13 + x1 * w3
                a20 = a20 + x2 * w0
                a21 = a21 + x2 * w1
                a22 = a22 + x2 * w2
                a23 = a23 + x2 * w3
                a30 = a30 + x3 * w0
                a31 = a31 + x3 * w1
                a32 = a32 + x3 * w2
                a33 = a33 + x3 * w3
            }
            barrier()
        }
        if r0 + ty * 4u + 0u < p.rows && e0 + tx + 0u < p.experts {
            out[(r0 + ty * 4u + 0u) * p.experts + e0 + tx + 0u] = a00
        }
        if r0 + ty * 4u + 0u < p.rows && e0 + tx + 16u < p.experts {
            out[(r0 + ty * 4u + 0u) * p.experts + e0 + tx + 16u] = a01
        }
        if r0 + ty * 4u + 0u < p.rows && e0 + tx + 32u < p.experts {
            out[(r0 + ty * 4u + 0u) * p.experts + e0 + tx + 32u] = a02
        }
        if r0 + ty * 4u + 0u < p.rows && e0 + tx + 48u < p.experts {
            out[(r0 + ty * 4u + 0u) * p.experts + e0 + tx + 48u] = a03
        }
        if r0 + ty * 4u + 1u < p.rows && e0 + tx + 0u < p.experts {
            out[(r0 + ty * 4u + 1u) * p.experts + e0 + tx + 0u] = a10
        }
        if r0 + ty * 4u + 1u < p.rows && e0 + tx + 16u < p.experts {
            out[(r0 + ty * 4u + 1u) * p.experts + e0 + tx + 16u] = a11
        }
        if r0 + ty * 4u + 1u < p.rows && e0 + tx + 32u < p.experts {
            out[(r0 + ty * 4u + 1u) * p.experts + e0 + tx + 32u] = a12
        }
        if r0 + ty * 4u + 1u < p.rows && e0 + tx + 48u < p.experts {
            out[(r0 + ty * 4u + 1u) * p.experts + e0 + tx + 48u] = a13
        }
        if r0 + ty * 4u + 2u < p.rows && e0 + tx + 0u < p.experts {
            out[(r0 + ty * 4u + 2u) * p.experts + e0 + tx + 0u] = a20
        }
        if r0 + ty * 4u + 2u < p.rows && e0 + tx + 16u < p.experts {
            out[(r0 + ty * 4u + 2u) * p.experts + e0 + tx + 16u] = a21
        }
        if r0 + ty * 4u + 2u < p.rows && e0 + tx + 32u < p.experts {
            out[(r0 + ty * 4u + 2u) * p.experts + e0 + tx + 32u] = a22
        }
        if r0 + ty * 4u + 2u < p.rows && e0 + tx + 48u < p.experts {
            out[(r0 + ty * 4u + 2u) * p.experts + e0 + tx + 48u] = a23
        }
        if r0 + ty * 4u + 3u < p.rows && e0 + tx + 0u < p.experts {
            out[(r0 + ty * 4u + 3u) * p.experts + e0 + tx + 0u] = a30
        }
        if r0 + ty * 4u + 3u < p.rows && e0 + tx + 16u < p.experts {
            out[(r0 + ty * 4u + 3u) * p.experts + e0 + tx + 16u] = a31
        }
        if r0 + ty * 4u + 3u < p.rows && e0 + tx + 32u < p.experts {
            out[(r0 + ty * 4u + 3u) * p.experts + e0 + tx + 32u] = a32
        }
        if r0 + ty * 4u + 3u < p.rows && e0 + tx + 48u < p.experts {
            out[(r0 + ty * 4u + 3u) * p.experts + e0 + tx + 48u] = a33
        }
    }
);

/// [`ROUTER_GEMM`] over bf16 weights read two to a word.
pub(super) const BF16_GEMM: ZslShader = zsl!(
    push P { rows: u32, experts: u32, h: u32 }
    @workgroup_size(256)
    kernel bf16_gemm(x: device buffer<f32>, w: device buffer<u32>, out: device mut buffer<f32>, p: P) {
        shared xs: array<f32, 1024>
        shared ws: array<f32, 1024>
        let t = local_id().x
        let tx = t - (t / 16u) * 16u
        let ty = t / 16u
        let r0 = group_id().y * 64u
        let e0 = group_id().x * 64u
        let a00: f32 = 0.0
        let a01: f32 = 0.0
        let a02: f32 = 0.0
        let a03: f32 = 0.0
        let a10: f32 = 0.0
        let a11: f32 = 0.0
        let a12: f32 = 0.0
        let a13: f32 = 0.0
        let a20: f32 = 0.0
        let a21: f32 = 0.0
        let a22: f32 = 0.0
        let a23: f32 = 0.0
        let a30: f32 = 0.0
        let a31: f32 = 0.0
        let a32: f32 = 0.0
        let a33: f32 = 0.0
        for kb in 0..p.h / 16u {
            for q in 0..4 {
                let idx = q * 256u + t
                let r = idx / 16u
                let kk = idx - r * 16u
                let xv: f32 = 0.0
                if r0 + r < p.rows {
                    xv = x[(r0 + r) * p.h + kb * 16u + kk]
                }
                xs[kk * 64u + r] = xv
                let wv: f32 = 0.0
                if e0 + r < p.experts {
                    let word = w[((e0 + r) * p.h + kb * 16u + kk) / 2u]
                    if (kk & 1u) == 0u {
                        wv = bitcast_f32(word << 16u)
                    } else {
                        wv = bitcast_f32(word & 4294901760u)
                    }
                }
                ws[kk * 64u + r] = wv
            }
            barrier()
            for kk in 0..16 {
                let x0 = xs[kk * 64u + ty * 4u + 0u]
                let x1 = xs[kk * 64u + ty * 4u + 1u]
                let x2 = xs[kk * 64u + ty * 4u + 2u]
                let x3 = xs[kk * 64u + ty * 4u + 3u]
                let w0 = ws[kk * 64u + tx + 0u]
                let w1 = ws[kk * 64u + tx + 16u]
                let w2 = ws[kk * 64u + tx + 32u]
                let w3 = ws[kk * 64u + tx + 48u]
                a00 = a00 + x0 * w0
                a01 = a01 + x0 * w1
                a02 = a02 + x0 * w2
                a03 = a03 + x0 * w3
                a10 = a10 + x1 * w0
                a11 = a11 + x1 * w1
                a12 = a12 + x1 * w2
                a13 = a13 + x1 * w3
                a20 = a20 + x2 * w0
                a21 = a21 + x2 * w1
                a22 = a22 + x2 * w2
                a23 = a23 + x2 * w3
                a30 = a30 + x3 * w0
                a31 = a31 + x3 * w1
                a32 = a32 + x3 * w2
                a33 = a33 + x3 * w3
            }
            barrier()
        }
        if r0 + ty * 4u + 0u < p.rows && e0 + tx + 0u < p.experts {
            out[(r0 + ty * 4u + 0u) * p.experts + e0 + tx + 0u] = a00
        }
        if r0 + ty * 4u + 0u < p.rows && e0 + tx + 16u < p.experts {
            out[(r0 + ty * 4u + 0u) * p.experts + e0 + tx + 16u] = a01
        }
        if r0 + ty * 4u + 0u < p.rows && e0 + tx + 32u < p.experts {
            out[(r0 + ty * 4u + 0u) * p.experts + e0 + tx + 32u] = a02
        }
        if r0 + ty * 4u + 0u < p.rows && e0 + tx + 48u < p.experts {
            out[(r0 + ty * 4u + 0u) * p.experts + e0 + tx + 48u] = a03
        }
        if r0 + ty * 4u + 1u < p.rows && e0 + tx + 0u < p.experts {
            out[(r0 + ty * 4u + 1u) * p.experts + e0 + tx + 0u] = a10
        }
        if r0 + ty * 4u + 1u < p.rows && e0 + tx + 16u < p.experts {
            out[(r0 + ty * 4u + 1u) * p.experts + e0 + tx + 16u] = a11
        }
        if r0 + ty * 4u + 1u < p.rows && e0 + tx + 32u < p.experts {
            out[(r0 + ty * 4u + 1u) * p.experts + e0 + tx + 32u] = a12
        }
        if r0 + ty * 4u + 1u < p.rows && e0 + tx + 48u < p.experts {
            out[(r0 + ty * 4u + 1u) * p.experts + e0 + tx + 48u] = a13
        }
        if r0 + ty * 4u + 2u < p.rows && e0 + tx + 0u < p.experts {
            out[(r0 + ty * 4u + 2u) * p.experts + e0 + tx + 0u] = a20
        }
        if r0 + ty * 4u + 2u < p.rows && e0 + tx + 16u < p.experts {
            out[(r0 + ty * 4u + 2u) * p.experts + e0 + tx + 16u] = a21
        }
        if r0 + ty * 4u + 2u < p.rows && e0 + tx + 32u < p.experts {
            out[(r0 + ty * 4u + 2u) * p.experts + e0 + tx + 32u] = a22
        }
        if r0 + ty * 4u + 2u < p.rows && e0 + tx + 48u < p.experts {
            out[(r0 + ty * 4u + 2u) * p.experts + e0 + tx + 48u] = a23
        }
        if r0 + ty * 4u + 3u < p.rows && e0 + tx + 0u < p.experts {
            out[(r0 + ty * 4u + 3u) * p.experts + e0 + tx + 0u] = a30
        }
        if r0 + ty * 4u + 3u < p.rows && e0 + tx + 16u < p.experts {
            out[(r0 + ty * 4u + 3u) * p.experts + e0 + tx + 16u] = a31
        }
        if r0 + ty * 4u + 3u < p.rows && e0 + tx + 32u < p.experts {
            out[(r0 + ty * 4u + 3u) * p.experts + e0 + tx + 32u] = a32
        }
        if r0 + ty * 4u + 3u < p.rows && e0 + tx + 48u < p.experts {
            out[(r0 + ty * 4u + 3u) * p.experts + e0 + tx + 48u] = a33
        }
    }
);
