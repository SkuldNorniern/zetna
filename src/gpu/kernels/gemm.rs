use zengpu::shader::{ZslShader, zsl};

/// Router logits for many rows: `out[row][expert]` = x row dot router row, as
/// 64 by 64 tiles over 16-wide slices of `h`; `h` must be a multiple of 16.
pub(in crate::gpu) const ROUTER_GEMM: ZslShader = zsl!(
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
pub(in crate::gpu) const BF16_GEMM: ZslShader = zsl!(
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
