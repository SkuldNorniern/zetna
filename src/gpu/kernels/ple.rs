use zengpu::shader::{ZslShader, zsl};

/// Per row and stream: the gate between the normed n-gram key and the
/// normed residual stream, the normed gated value for the conv, and the
/// gated value added into the stream.
pub(in crate::gpu) const PLE_GATE: ZslShader = zsl!(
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
pub(in crate::gpu) const PLE_CONV: ZslShader = zsl!(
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
