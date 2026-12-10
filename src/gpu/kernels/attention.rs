use zengpu::shader::{ZslShader, zsl};

pub(in crate::gpu) const STORE_KV: ZslShader = zsl!(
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

pub(in crate::gpu) const SPLIT_Q_ROPE: ZslShader = zsl!(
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

pub(in crate::gpu) const SIGMOID_GATE: ZslShader = zsl!(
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
