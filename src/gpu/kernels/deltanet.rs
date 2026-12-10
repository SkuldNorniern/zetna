use zengpu::shader::{ZslShader, zsl};

/// Causal width-4 conv and silu of channel `id.x` over 16 tokens from
/// `16 * id.z` of group `id.y`; the first block alone reads and keeps the
/// history.
pub(in crate::gpu) const CONV_SILU: ZslShader = zsl!(
    push P { channels: u32, drafts: u32, seqs: u32 }
    @workgroup_size(256)
    kernel conv_silu(x: device buffer<f32>, w: device buffer<f32>, hist: device mut buffer<f32>, out: device mut buffer<f32>, meta: device buffer<u32>, groups: device buffer<u32>, spec: device mut buffer<f32>, p: P, id: global_id) {
        let c = id.x
        let j0 = id.z * 16
        let n = groups[id.y * 2 + 1] & 65535
        if c < p.channels && j0 < n {
            let t0 = groups[id.y * 2]
            let lane = groups[id.y * 2 + 1] >> 16
            let slot = meta[t0 * 2 + 1]
            let hb = slot * 3 * p.channels + c
            let h0: f32 = 0.0
            let h1: f32 = 0.0
            let h2: f32 = 0.0
            if j0 == 0 {
                h0 = hist[hb]
                h1 = hist[hb + p.channels]
                h2 = hist[hb + 2 * p.channels]
            } else {
                h0 = x[(t0 + j0 - 3) * p.channels + c]
                h1 = x[(t0 + j0 - 2) * p.channels + c]
                h2 = x[(t0 + j0 - 1) * p.channels + c]
            }
            let w0 = w[c * 4]
            let w1 = w[c * 4 + 1]
            let w2 = w[c * 4 + 2]
            let w3 = w[c * 4 + 3]
            let j1 = j0 + 16
            if j1 > n {
                j1 = n
            }
            for j in j0..j1 {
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
            if j0 == 0 {
                if j1 < n {
                    h0 = x[(t0 + n - 3) * p.channels + c]
                    h1 = x[(t0 + n - 2) * p.channels + c]
                    h2 = x[(t0 + n - 1) * p.channels + c]
                }
                hist[hb] = h0
                hist[hb + p.channels] = h1
                hist[hb + 2 * p.channels] = h2
            }
        }
    }
);

/// L2-normalizes each of the `heads` leading heads of every row, scaling the
/// first `scaled` of them by `scale`.
pub(in crate::gpu) const L2_HEADS: ZslShader = zsl!(
    push P { dim: u32, heads: u32, stride: u32, scaled: u32, scale: f32, eps: f32 }
    @workgroup_size(64)
    kernel l2_heads(x: device mut buffer<f32>, p: P) {
        let lx = local_id().x
        let row = group_id().x / p.heads
        let head = group_id().x - row * p.heads
        let base = row * p.stride + head * p.dim
        let s: f32 = 0.0
        for j in 0..(p.dim + 63) / 64 {
            let i = lx + j * 64
            if i < p.dim {
                let v = x[base + i]
                s = s + v * v
            }
        }
        let total = workgroup_reduce_add(s)
        let k: f32 = 1.0
        if head < p.scaled {
            k = p.scale
        }
        let inv = k / sqrt(total + p.eps)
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

/// Gated delta rule over each group's tokens for one value head (`group_id().x`)
/// with 128-wide heads. Two lanes share a state column, 64 rows each, and their
/// partial dot products meet through one lane shuffle. Steps alternate halves
/// of `qk`, so one barrier per step keeps a step's writes off the last one's
/// reads. At the first step, and
/// at each draft step of a deep lane, the state is also kept in `spec`.
pub(in crate::gpu) const DELTA_RULE: ZslShader = zsl!(
    push P { drafts: u32, seqs: u32, k_heads: u32, v_heads: u32, channels: u32 }
    @workgroup_size(256)
    @launch_bounds(256)
    kernel delta_rule(mixed: device buffer<f32>, decay: device buffer<f32>, beta: device buffer<f32>, state: device mut buffer<f32>, out: device mut buffer<f32>, meta: device buffer<u32>, groups: device buffer<u32>, spec: device mut buffer<f32>, p: P) {
        shared qk: array<f32, 512>
        let tid = local_id().x
        let j = group_id().x
        let gy = group_id().y
        let b = tid / 2u
        let a0 = (tid & 1u) * 64u
        let kh = j - (j / p.k_heads) * p.k_heads
        let kd = p.k_heads * 128u
        let t0 = groups[2u * gy]
        let n = groups[2u * gy + 1u] & 65535u
        let lane = groups[2u * gy + 1u] >> 16u
        let slot = meta[2u * t0 + 1u]
        let pick: u32 = kh * 128u + tid
        if tid >= 128u {
            pick = kd + kh * 128u + tid - 128u
        }
        let sj = (slot * p.v_heads + j) * 16384u
        let s: array<f32, 64>
        let kr: array<f32, 64>
        for a in 0..64 {
            s[a] = state[sj + (a0 + a) * 128u + b]
        }
        let vat = 2u * kd + j * 128u + b
        let nx = mixed[t0 * p.channels + pick]
        let nv = mixed[t0 * p.channels + vat]
        let ng = decay[t0 * p.v_heads + j]
        let nb = beta[t0 * p.v_heads + j]
        for t in t0..t0 + n {
            let q0 = ((t - t0) & 1u) * 256u
            let k0 = q0 + 128u
            qk[q0 + tid] = nx
            barrier()
            let g = ng
            let be = nb
            let v = nv
            if t + 1u < t0 + n {
                let row = (t + 1u) * p.channels
                nx = mixed[row + pick]
                nv = mixed[row + vat]
                ng = decay[(t + 1u) * p.v_heads + j]
                nb = beta[(t + 1u) * p.v_heads + j]
            }
            let sk0: f32 = 0.0
            let sk1: f32 = 0.0
            for h in 0..32 {
                let a = h * 2u
                kr[a] = qk[k0 + a0 + a]
                kr[a + 1u] = qk[k0 + a0 + a + 1u]
                s[a] = s[a] * g
                s[a + 1u] = s[a + 1u] * g
                sk0 = sk0 + s[a] * kr[a]
                sk1 = sk1 + s[a + 1u] * kr[a + 1u]
            }
            let sk = sk0 + sk1
            let skt = sk + subgroup_shuffle_xor(sk, 1u)
            let d = (v - skt) * be
            let o0: f32 = 0.0
            let o1: f32 = 0.0
            for h in 0..32 {
                let a = h * 2u
                s[a] = s[a] + kr[a] * d
                s[a + 1u] = s[a + 1u] + kr[a + 1u] * d
                o0 = o0 + s[a] * qk[q0 + a0 + a]
                o1 = o1 + s[a + 1u] * qk[q0 + a0 + a + 1u]
            }
            let o = o0 + o1
            let ot = o + subgroup_shuffle_xor(o, 1u)
            if a0 == 0u {
                out[t * p.v_heads * 128u + j * 128u + b] = ot
            }
            let step = t - t0
            if t + 1u < t0 + n && (step == 0u || (step < p.drafts && lane > 0u)) {
                let at: u32 = slot
                if step > 0u {
                    at = p.seqs + (lane - 1u) * (p.drafts - 1u) + step - 1u
                }
                let keep = (at * p.v_heads + j) * 16384u
                for a in 0..64 {
                    spec[keep + (a0 + a) * 128u + b] = s[a]
                }
            }
        }
        for a in 0..64 {
            state[sj + (a0 + a) * 128u + b] = s[a]
        }
    }
);
