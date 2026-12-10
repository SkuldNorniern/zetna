use zengpu::shader::{ZslShader, zsl};

/// Splits each row of `rank + k` scaled values into silu'd low-rank inputs
/// and `k` raw injection logits.
pub(in crate::gpu) const HC_SPLIT: ZslShader = zsl!(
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
pub(in crate::gpu) const HC_PRE: ZslShader = zsl!(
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
pub(in crate::gpu) const HC_POST: ZslShader = zsl!(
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
pub(in crate::gpu) const HC_SPREAD: ZslShader = zsl!(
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
