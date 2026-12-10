use zengpu::shader::{ZslShader, zsl};

pub(in crate::gpu) const CONV_SILU: ZslShader = zsl!(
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

pub(in crate::gpu) const L2_HEADS: ZslShader = zsl!(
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

pub(in crate::gpu) const GDN_GATES: ZslShader = zsl!(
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
