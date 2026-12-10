use zengpu::shader::{ZslShader, zsl};

/// `out[row][col]` = `x` row dot `w` row, as 64 by 64 tiles over 16-wide
/// slices of `h`; `h` must be a multiple of 16. Group `z` of `parts` sums
/// its share of `h`, into `out` for the first and `part[z - 1]` after.
pub(in crate::gpu) const F32_GEMM: ZslShader = zsl!(
    push P { rows: u32, cols: u32, h: u32, parts: u32 }
    @workgroup_size(256)
    kernel f32_gemm(x: device buffer<f32>, w: device buffer<f32>, out: device mut buffer<f32>, part: device mut buffer<f32>, p: P) {
        shared xs: array<f32, 1024>
        shared ws: array<f32, 1024>
        let t = local_id().x
        let tx = t - (t / 16u) * 16u
        let ty = t / 16u
        let r0 = group_id().y * 64u
        let e0 = group_id().x * 64u
        let z = group_id().z
        let span = p.h / 16u / p.parts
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
        for q in 0..span {
            let kb = z * span + q
            for q in 0..4 {
                let idx = q * 256u + t
                let r = idx / 16u
                let kk = idx - r * 16u
                let v: f32 = 0.0
                if r0 + r < p.rows {
                    v = x[(r0 + r) * p.h + kb * 16u + kk]
                }
                xs[kk * 64u + r] = v
            }
            for q in 0..4 {
                let idx = q * 256u + t
                let r = idx / 16u
                let kk = idx - r * 16u
                let v: f32 = 0.0
                if e0 + r < p.cols {
                    v = w[(e0 + r) * p.h + kb * 16u + kk]
                }
                ws[kk * 64u + r] = v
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
        if r0 + ty * 4u + 0u < p.rows && e0 + tx + 0u < p.cols {
            let o = (r0 + ty * 4u + 0u) * p.cols + e0 + tx + 0u
            if z == 0u {
                out[o] = a00
            } else {
                part[(z - 1u) * p.rows * p.cols + o] = a00
            }
        }
        if r0 + ty * 4u + 0u < p.rows && e0 + tx + 16u < p.cols {
            let o = (r0 + ty * 4u + 0u) * p.cols + e0 + tx + 16u
            if z == 0u {
                out[o] = a01
            } else {
                part[(z - 1u) * p.rows * p.cols + o] = a01
            }
        }
        if r0 + ty * 4u + 0u < p.rows && e0 + tx + 32u < p.cols {
            let o = (r0 + ty * 4u + 0u) * p.cols + e0 + tx + 32u
            if z == 0u {
                out[o] = a02
            } else {
                part[(z - 1u) * p.rows * p.cols + o] = a02
            }
        }
        if r0 + ty * 4u + 0u < p.rows && e0 + tx + 48u < p.cols {
            let o = (r0 + ty * 4u + 0u) * p.cols + e0 + tx + 48u
            if z == 0u {
                out[o] = a03
            } else {
                part[(z - 1u) * p.rows * p.cols + o] = a03
            }
        }
        if r0 + ty * 4u + 1u < p.rows && e0 + tx + 0u < p.cols {
            let o = (r0 + ty * 4u + 1u) * p.cols + e0 + tx + 0u
            if z == 0u {
                out[o] = a10
            } else {
                part[(z - 1u) * p.rows * p.cols + o] = a10
            }
        }
        if r0 + ty * 4u + 1u < p.rows && e0 + tx + 16u < p.cols {
            let o = (r0 + ty * 4u + 1u) * p.cols + e0 + tx + 16u
            if z == 0u {
                out[o] = a11
            } else {
                part[(z - 1u) * p.rows * p.cols + o] = a11
            }
        }
        if r0 + ty * 4u + 1u < p.rows && e0 + tx + 32u < p.cols {
            let o = (r0 + ty * 4u + 1u) * p.cols + e0 + tx + 32u
            if z == 0u {
                out[o] = a12
            } else {
                part[(z - 1u) * p.rows * p.cols + o] = a12
            }
        }
        if r0 + ty * 4u + 1u < p.rows && e0 + tx + 48u < p.cols {
            let o = (r0 + ty * 4u + 1u) * p.cols + e0 + tx + 48u
            if z == 0u {
                out[o] = a13
            } else {
                part[(z - 1u) * p.rows * p.cols + o] = a13
            }
        }
        if r0 + ty * 4u + 2u < p.rows && e0 + tx + 0u < p.cols {
            let o = (r0 + ty * 4u + 2u) * p.cols + e0 + tx + 0u
            if z == 0u {
                out[o] = a20
            } else {
                part[(z - 1u) * p.rows * p.cols + o] = a20
            }
        }
        if r0 + ty * 4u + 2u < p.rows && e0 + tx + 16u < p.cols {
            let o = (r0 + ty * 4u + 2u) * p.cols + e0 + tx + 16u
            if z == 0u {
                out[o] = a21
            } else {
                part[(z - 1u) * p.rows * p.cols + o] = a21
            }
        }
        if r0 + ty * 4u + 2u < p.rows && e0 + tx + 32u < p.cols {
            let o = (r0 + ty * 4u + 2u) * p.cols + e0 + tx + 32u
            if z == 0u {
                out[o] = a22
            } else {
                part[(z - 1u) * p.rows * p.cols + o] = a22
            }
        }
        if r0 + ty * 4u + 2u < p.rows && e0 + tx + 48u < p.cols {
            let o = (r0 + ty * 4u + 2u) * p.cols + e0 + tx + 48u
            if z == 0u {
                out[o] = a23
            } else {
                part[(z - 1u) * p.rows * p.cols + o] = a23
            }
        }
        if r0 + ty * 4u + 3u < p.rows && e0 + tx + 0u < p.cols {
            let o = (r0 + ty * 4u + 3u) * p.cols + e0 + tx + 0u
            if z == 0u {
                out[o] = a30
            } else {
                part[(z - 1u) * p.rows * p.cols + o] = a30
            }
        }
        if r0 + ty * 4u + 3u < p.rows && e0 + tx + 16u < p.cols {
            let o = (r0 + ty * 4u + 3u) * p.cols + e0 + tx + 16u
            if z == 0u {
                out[o] = a31
            } else {
                part[(z - 1u) * p.rows * p.cols + o] = a31
            }
        }
        if r0 + ty * 4u + 3u < p.rows && e0 + tx + 32u < p.cols {
            let o = (r0 + ty * 4u + 3u) * p.cols + e0 + tx + 32u
            if z == 0u {
                out[o] = a32
            } else {
                part[(z - 1u) * p.rows * p.cols + o] = a32
            }
        }
        if r0 + ty * 4u + 3u < p.rows && e0 + tx + 48u < p.cols {
            let o = (r0 + ty * 4u + 3u) * p.cols + e0 + tx + 48u
            if z == 0u {
                out[o] = a33
            } else {
                part[(z - 1u) * p.rows * p.cols + o] = a33
            }
        }
    }
);

/// [`F32_GEMM`] over bf16 weights read two to a word.
pub(in crate::gpu) const BF16_GEMM: ZslShader = zsl!(
    push P { rows: u32, cols: u32, h: u32, parts: u32 }
    @workgroup_size(256)
    kernel bf16_gemm(x: device buffer<f32>, w: device buffer<u32>, out: device mut buffer<f32>, part: device mut buffer<f32>, p: P) {
        shared xs: array<f32, 1024>
        shared ws: array<f32, 1024>
        let t = local_id().x
        let tx = t - (t / 16u) * 16u
        let ty = t / 16u
        let r0 = group_id().y * 64u
        let e0 = group_id().x * 64u
        let z = group_id().z
        let span = p.h / 16u / p.parts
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
        for q in 0..span {
            let kb = z * span + q
            for q in 0..4 {
                let idx = q * 256u + t
                let r = idx / 16u
                let kk = idx - r * 16u
                let v: f32 = 0.0
                if r0 + r < p.rows {
                    v = x[(r0 + r) * p.h + kb * 16u + kk]
                }
                xs[kk * 64u + r] = v
            }
            for q in 0..4 {
                let idx = q * 256u + t
                let r = idx / 16u
                let kk = idx - r * 16u
                let v: f32 = 0.0
                if e0 + r < p.cols {
                    let word = w[((e0 + r) * p.h + kb * 16u + kk) / 2u]
                    if (kk & 1u) == 0u {
                        v = bitcast_f32(word << 16u)
                    } else {
                        v = bitcast_f32(word & 4294901760u)
                    }
                }
                ws[kk * 64u + r] = v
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
        if r0 + ty * 4u + 0u < p.rows && e0 + tx + 0u < p.cols {
            let o = (r0 + ty * 4u + 0u) * p.cols + e0 + tx + 0u
            if z == 0u {
                out[o] = a00
            } else {
                part[(z - 1u) * p.rows * p.cols + o] = a00
            }
        }
        if r0 + ty * 4u + 0u < p.rows && e0 + tx + 16u < p.cols {
            let o = (r0 + ty * 4u + 0u) * p.cols + e0 + tx + 16u
            if z == 0u {
                out[o] = a01
            } else {
                part[(z - 1u) * p.rows * p.cols + o] = a01
            }
        }
        if r0 + ty * 4u + 0u < p.rows && e0 + tx + 32u < p.cols {
            let o = (r0 + ty * 4u + 0u) * p.cols + e0 + tx + 32u
            if z == 0u {
                out[o] = a02
            } else {
                part[(z - 1u) * p.rows * p.cols + o] = a02
            }
        }
        if r0 + ty * 4u + 0u < p.rows && e0 + tx + 48u < p.cols {
            let o = (r0 + ty * 4u + 0u) * p.cols + e0 + tx + 48u
            if z == 0u {
                out[o] = a03
            } else {
                part[(z - 1u) * p.rows * p.cols + o] = a03
            }
        }
        if r0 + ty * 4u + 1u < p.rows && e0 + tx + 0u < p.cols {
            let o = (r0 + ty * 4u + 1u) * p.cols + e0 + tx + 0u
            if z == 0u {
                out[o] = a10
            } else {
                part[(z - 1u) * p.rows * p.cols + o] = a10
            }
        }
        if r0 + ty * 4u + 1u < p.rows && e0 + tx + 16u < p.cols {
            let o = (r0 + ty * 4u + 1u) * p.cols + e0 + tx + 16u
            if z == 0u {
                out[o] = a11
            } else {
                part[(z - 1u) * p.rows * p.cols + o] = a11
            }
        }
        if r0 + ty * 4u + 1u < p.rows && e0 + tx + 32u < p.cols {
            let o = (r0 + ty * 4u + 1u) * p.cols + e0 + tx + 32u
            if z == 0u {
                out[o] = a12
            } else {
                part[(z - 1u) * p.rows * p.cols + o] = a12
            }
        }
        if r0 + ty * 4u + 1u < p.rows && e0 + tx + 48u < p.cols {
            let o = (r0 + ty * 4u + 1u) * p.cols + e0 + tx + 48u
            if z == 0u {
                out[o] = a13
            } else {
                part[(z - 1u) * p.rows * p.cols + o] = a13
            }
        }
        if r0 + ty * 4u + 2u < p.rows && e0 + tx + 0u < p.cols {
            let o = (r0 + ty * 4u + 2u) * p.cols + e0 + tx + 0u
            if z == 0u {
                out[o] = a20
            } else {
                part[(z - 1u) * p.rows * p.cols + o] = a20
            }
        }
        if r0 + ty * 4u + 2u < p.rows && e0 + tx + 16u < p.cols {
            let o = (r0 + ty * 4u + 2u) * p.cols + e0 + tx + 16u
            if z == 0u {
                out[o] = a21
            } else {
                part[(z - 1u) * p.rows * p.cols + o] = a21
            }
        }
        if r0 + ty * 4u + 2u < p.rows && e0 + tx + 32u < p.cols {
            let o = (r0 + ty * 4u + 2u) * p.cols + e0 + tx + 32u
            if z == 0u {
                out[o] = a22
            } else {
                part[(z - 1u) * p.rows * p.cols + o] = a22
            }
        }
        if r0 + ty * 4u + 2u < p.rows && e0 + tx + 48u < p.cols {
            let o = (r0 + ty * 4u + 2u) * p.cols + e0 + tx + 48u
            if z == 0u {
                out[o] = a23
            } else {
                part[(z - 1u) * p.rows * p.cols + o] = a23
            }
        }
        if r0 + ty * 4u + 3u < p.rows && e0 + tx + 0u < p.cols {
            let o = (r0 + ty * 4u + 3u) * p.cols + e0 + tx + 0u
            if z == 0u {
                out[o] = a30
            } else {
                part[(z - 1u) * p.rows * p.cols + o] = a30
            }
        }
        if r0 + ty * 4u + 3u < p.rows && e0 + tx + 16u < p.cols {
            let o = (r0 + ty * 4u + 3u) * p.cols + e0 + tx + 16u
            if z == 0u {
                out[o] = a31
            } else {
                part[(z - 1u) * p.rows * p.cols + o] = a31
            }
        }
        if r0 + ty * 4u + 3u < p.rows && e0 + tx + 32u < p.cols {
            let o = (r0 + ty * 4u + 3u) * p.cols + e0 + tx + 32u
            if z == 0u {
                out[o] = a32
            } else {
                part[(z - 1u) * p.rows * p.cols + o] = a32
            }
        }
        if r0 + ty * 4u + 3u < p.rows && e0 + tx + 48u < p.cols {
            let o = (r0 + ty * 4u + 3u) * p.cols + e0 + tx + 48u
            if z == 0u {
                out[o] = a33
            } else {
                part[(z - 1u) * p.rows * p.cols + o] = a33
            }
        }
    }
);

/// Adds the `parts` slices of `part`, each `n` long, into `y` in order.
pub(in crate::gpu) const SPLIT_SUM: ZslShader = zsl!(
    push P { n: u32, parts: u32 }
    @workgroup_size(256)
    kernel split_sum(y: device mut buffer<f32>, part: device buffer<f32>, p: P, id: global_id) {
        let i = id.x
        if i < p.n {
            let s = y[i]
            for k in 0..p.parts {
                s = s + part[k * p.n + i]
            }
            y[i] = s
        }
    }
);
