use zengpu::shader::{ZslShader, zsl};

pub(in crate::gpu) const ARGMAX: ZslShader = zsl!(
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

pub(in crate::gpu) const MTP_CONCAT: ZslShader = zsl!(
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
