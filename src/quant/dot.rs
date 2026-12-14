//! Matrix-vector products on the CPU over quantized rows and an int8 input,
//! for experts that live in host memory.

use std::ops::Range;

use super::{QuantError, dequantize, f16_at, scale_min_k4, supported};
use crate::gguf::GgmlType;

/// An input row quantized in blocks of 32: values, each block's scale, the
/// exact sum of its values and the sum of its int8 values.
#[derive(Default)]
pub struct Q8Row {
    q: Vec<i8>,
    d: Vec<f32>,
    sum: Vec<f32>,
    isum: Vec<i32>,
    raw: Vec<f32>,
}

impl Q8Row {
    /// Quantizes `x`, whose length is a multiple of 32.
    pub fn set(&mut self, x: &[f32]) {
        let blocks = x.len() / 32;
        self.q.resize(blocks * 32, 0);
        self.d.resize(blocks, 0.0);
        self.sum.resize(blocks, 0.0);
        self.isum.resize(blocks, 0);
        self.raw.clear();
        self.raw.extend_from_slice(x);
        for (b, xb) in x.as_chunks::<32>().0.iter().enumerate() {
            let amax = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
            let d = amax / 127.0;
            let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
            for (q, v) in self.q[b * 32..b * 32 + 32].iter_mut().zip(xb) {
                *q = (v * inv).round() as i8;
            }
            self.d[b] = d;
            self.sum[b] = xb.iter().sum();
            self.isum[b] = self.q[b * 32..b * 32 + 32]
                .iter()
                .map(|&q| i32::from(q))
                .sum();
        }
    }

    pub fn len(&self) -> usize {
        self.raw.len()
    }

    pub fn is_empty(&self) -> bool {
        self.raw.is_empty()
    }
}

/// Whether `matvec` has an int8 kernel for `ty`; other supported types go
/// through dequantization.
pub fn fast(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Q8_0 | GgmlType::Q5_0 | GgmlType::Q4K | GgmlType::Q6K
    )
}

/// `y[r - rows.start] = W[r] . x` for rows `rows` of `w`, a matrix of
/// `x.len()` columns in `ty`.
pub fn matvec(
    ty: GgmlType,
    w: &[u8],
    rows: Range<usize>,
    x: &Q8Row,
    y: &mut [f32],
) -> Result<(), QuantError> {
    matmul(ty, w, rows, &[x], y)
}

/// `y[(r - rows.start) * k + i] = W[r] . xs[i]` for rows `rows` of `w`, a
/// matrix in `ty` of as many columns as each of the `k` inputs, reading each
/// weight once for all of them.
pub fn matmul(
    ty: GgmlType,
    w: &[u8],
    rows: Range<usize>,
    xs: &[&Q8Row],
    y: &mut [f32],
) -> Result<(), QuantError> {
    let cols = xs.first().map_or(0, |x| x.len());
    let (elems, size) = (ty.block_elems() as usize, ty.block_bytes() as usize);
    let row = cols / elems * size;
    let k = xs.len();
    if !supported(ty)
        || k == 0
        || xs.iter().any(|x| x.len() != cols)
        || !cols.is_multiple_of(elems.max(32))
        || rows.end * row > w.len()
        || y.len() < rows.len() * k
    {
        return Err(QuantError::Length {
            ty,
            bytes: w.len(),
            out: rows.end * cols,
        });
    }
    let w = &w[rows.start * row..rows.end * row];
    let y = &mut y[..rows.len() * k];
    if !fast(ty) {
        let mut deq = vec![0f32; cols];
        for (y, wr) in y.chunks_exact_mut(k).zip(w.chunks_exact(row)) {
            dequantize(ty, wr, &mut deq)?;
            for (y, x) in y.iter_mut().zip(xs) {
                *y = deq.iter().zip(&x.raw).map(|(a, b)| a * b).sum();
            }
        }
        return Ok(());
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // Safety: both target features were just detected on this CPU.
        unsafe { rows_avx2(ty, w, row, xs, y) };
        return Ok(());
    }
    rows_any(ty, w, row, xs, y);
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn rows_avx2(ty: GgmlType, w: &[u8], row: usize, xs: &[&Q8Row], y: &mut [f32]) {
    let k = xs.len();
    for (y, wr) in y.chunks_exact_mut(k).zip(w.chunks_exact(row)) {
        for (y, xs) in y.chunks_mut(4).zip(xs.chunks(4)) {
            match xs {
                [a] => y.copy_from_slice(&avx2::row(ty, wr, [*a])),
                [a, b] => y.copy_from_slice(&avx2::row(ty, wr, [*a, *b])),
                [a, b, c] => y.copy_from_slice(&avx2::row(ty, wr, [*a, *b, *c])),
                [a, b, c, d] => y.copy_from_slice(&avx2::row(ty, wr, [*a, *b, *c, *d])),
                _ => {}
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    use super::{Q8Row, f16_at, row_q6_k, scale_min_k4};
    use crate::gguf::GgmlType;

    #[target_feature(enable = "avx2,fma")]
    pub fn row<const N: usize>(ty: GgmlType, w: &[u8], xs: [&Q8Row; N]) -> [f32; N] {
        match ty {
            GgmlType::Q8_0 => row_q8_0(w, xs),
            GgmlType::Q5_0 => row_q5_0(w, xs),
            GgmlType::Q4K => row_q4_k(w, xs),
            _ => xs.map(|x| row_q6_k(w, x)),
        }
    }

    #[target_feature(enable = "avx2,fma")]
    fn hsum(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)))
    }

    /// Sums of four products of unsigned `a` and signed `b`, per 32-bit lane.
    #[target_feature(enable = "avx2,fma")]
    fn dot(a: __m256i, b: __m256i) -> __m256 {
        let pairs = _mm256_maddubs_epi16(a, b);
        _mm256_cvtepi32_ps(_mm256_madd_epi16(pairs, _mm256_set1_epi16(1)))
    }

    #[target_feature(enable = "avx2,fma")]
    fn load<T>(v: &[T]) -> __m256i {
        assert!(size_of_val(v) >= 32);
        // SAFETY: `v` holds at least 32 bytes.
        unsafe { _mm256_loadu_si256(v.as_ptr().cast()) }
    }

    #[target_feature(enable = "avx2,fma")]
    fn block(x: &Q8Row, b: usize) -> __m256i {
        load(&x.q[b * 32..b * 32 + 32])
    }

    /// 0xFF in byte `i` where bit `i` of `bits` is set, else 0.
    #[target_feature(enable = "avx2,fma")]
    fn bit_bytes(bits: u32) -> __m256i {
        let spread = _mm256_shuffle_epi8(
            _mm256_set1_epi32(bits as i32),
            _mm256_set_epi64x(
                0x0303_0303_0303_0303,
                0x0202_0202_0202_0202,
                0x0101_0101_0101_0101,
                0,
            ),
        );
        let others = _mm256_or_si256(spread, _mm256_set1_epi64x(0x7fbf_dfef_f7fb_fdfe));
        _mm256_cmpeq_epi8(others, _mm256_set1_epi64x(-1))
    }

    #[target_feature(enable = "avx2,fma")]
    fn row_q8_0<const N: usize>(w: &[u8], xs: [&Q8Row; N]) -> [f32; N] {
        let mut acc = [_mm256_setzero_ps(); N];
        for (b, blk) in w.as_chunks::<34>().0.iter().enumerate() {
            let wq = load(&blk[2..]);
            let (abs, d) = (_mm256_sign_epi8(wq, wq), f16_at(blk, 0));
            for (a, x) in acc.iter_mut().zip(xs) {
                let p = dot(abs, _mm256_sign_epi8(block(x, b), wq));
                *a = _mm256_fmadd_ps(_mm256_set1_ps(d * x.d[b]), p, *a);
            }
        }
        acc.map(|a| hsum(a))
    }

    #[target_feature(enable = "avx2,fma")]
    fn row_q5_0<const N: usize>(w: &[u8], xs: [&Q8Row; N]) -> [f32; N] {
        let mut acc = [_mm256_setzero_ps(); N];
        let mut off = [0f32; N];
        let low = _mm_set1_epi8(0x0F);
        for (b, blk) in w.as_chunks::<22>().0.iter().enumerate() {
            let d = f16_at(blk, 0);
            let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
            // SAFETY: `blk[6..22]` is 16 bytes.
            let qs = unsafe { _mm_loadu_si128(blk[6..].as_ptr().cast()) };
            let nib = _mm256_set_m128i(
                _mm_and_si128(_mm_srli_epi16(qs, 4), low),
                _mm_and_si128(qs, low),
            );
            let fifth = _mm256_and_si256(bit_bytes(qh), _mm256_set1_epi8(0x10));
            let q = _mm256_or_si256(nib, fifth);
            for ((a, o), x) in acc.iter_mut().zip(&mut off).zip(xs) {
                let dx = d * x.d[b];
                *a = _mm256_fmadd_ps(_mm256_set1_ps(dx), dot(q, block(x, b)), *a);
                *o += dx * 16.0 * x.isum[b] as f32;
            }
        }
        let mut out = [0f32; N];
        for ((y, a), o) in out.iter_mut().zip(acc).zip(off) {
            *y = hsum(a) - o;
        }
        out
    }

    #[target_feature(enable = "avx2,fma")]
    fn row_q4_k<const N: usize>(w: &[u8], xs: [&Q8Row; N]) -> [f32; N] {
        let mut acc = [_mm256_setzero_ps(); N];
        let mut mins = [0f32; N];
        let low = _mm256_set1_epi8(0x0F);
        for (sb, blk) in w.as_chunks::<144>().0.iter().enumerate() {
            let (d, dmin) = (f16_at(blk, 0), f16_at(blk, 2));
            let scales = &blk[4..16];
            for c in 0..4 {
                let v = load(&blk[16 + 32 * c..48 + 32 * c]);
                let halves = [
                    _mm256_and_si256(v, low),
                    _mm256_and_si256(_mm256_srli_epi16(v, 4), low),
                ];
                for (k, q) in halves.into_iter().enumerate() {
                    let j = 2 * c + k;
                    let b = sb * 8 + j;
                    let (sc, m) = scale_min_k4(j, scales);
                    for ((a, mn), x) in acc.iter_mut().zip(&mut mins).zip(xs) {
                        let p = dot(q, block(x, b));
                        *a = _mm256_fmadd_ps(_mm256_set1_ps(d * sc * x.d[b]), p, *a);
                        *mn += dmin * m * x.sum[b];
                    }
                }
            }
        }
        let mut out = [0f32; N];
        for ((y, a), m) in out.iter_mut().zip(acc).zip(mins) {
            *y = hsum(a) - m;
        }
        out
    }
}

#[inline(always)]
fn rows_any(ty: GgmlType, w: &[u8], row: usize, xs: &[&Q8Row], y: &mut [f32]) {
    for (y, wr) in y.chunks_exact_mut(xs.len()).zip(w.chunks_exact(row)) {
        for (y, x) in y.iter_mut().zip(xs) {
            *y = match ty {
                GgmlType::Q8_0 => row_q8_0(wr, x),
                GgmlType::Q5_0 => row_q5_0(wr, x),
                GgmlType::Q4K => row_q4_k(wr, x),
                _ => row_q6_k(wr, x),
            };
        }
    }
}

#[inline(always)]
fn idot(a: &[i8; 32], b: &[i8]) -> i32 {
    let mut s = 0i32;
    for i in 0..32 {
        s += i32::from(a[i]) * i32::from(b[i]);
    }
    s
}

#[inline(always)]
fn idot16(a: &[i8], b: &[i8]) -> i32 {
    let mut s = 0i32;
    for i in 0..16 {
        s += i32::from(a[i]) * i32::from(b[i]);
    }
    s
}

#[inline(always)]
fn row_q8_0(w: &[u8], x: &Q8Row) -> f32 {
    let mut acc = 0f32;
    for (b, blk) in w.as_chunks::<34>().0.iter().enumerate() {
        let mut q = [0i8; 32];
        for (q, &v) in q.iter_mut().zip(&blk[2..34]) {
            *q = v as i8;
        }
        acc += f16_at(blk, 0) * x.d[b] * idot(&q, &x.q[b * 32..]) as f32;
    }
    acc
}

#[inline(always)]
fn row_q5_0(w: &[u8], x: &Q8Row) -> f32 {
    let mut acc = 0f32;
    for (b, blk) in w.as_chunks::<22>().0.iter().enumerate() {
        let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
        let mut q = [0i8; 32];
        for j in 0..16 {
            let v = blk[6 + j];
            q[j] = ((v & 0xF) | (((qh >> j) & 1) as u8) << 4) as i8 - 16;
            q[j + 16] = ((v >> 4) | (((qh >> (j + 16)) & 1) as u8) << 4) as i8 - 16;
        }
        acc += f16_at(blk, 0) * x.d[b] * idot(&q, &x.q[b * 32..]) as f32;
    }
    acc
}

#[inline(always)]
fn row_q4_k(w: &[u8], x: &Q8Row) -> f32 {
    let mut acc = 0f32;
    for (sb, blk) in w.as_chunks::<144>().0.iter().enumerate() {
        let (d, dmin) = (f16_at(blk, 0), f16_at(blk, 2));
        let scales = &blk[4..16];
        for chunk in 0..4 {
            let qs = &blk[16 + 32 * chunk..48 + 32 * chunk];
            let (mut lo, mut hi) = ([0i8; 32], [0i8; 32]);
            for l in 0..32 {
                lo[l] = (qs[l] & 0xF) as i8;
                hi[l] = (qs[l] >> 4) as i8;
            }
            for (k, q) in [lo, hi].iter().enumerate() {
                let j = 2 * chunk + k;
                let b = sb * 8 + j;
                let (sc, m) = scale_min_k4(j, scales);
                acc += d * sc * x.d[b] * idot(q, &x.q[b * 32..]) as f32 - dmin * m * x.sum[b];
            }
        }
    }
    acc
}

#[inline(always)]
fn row_q6_k(w: &[u8], x: &Q8Row) -> f32 {
    let mut acc = 0f32;
    for (sb, blk) in w.as_chunks::<210>().0.iter().enumerate() {
        let d = f16_at(blk, 208);
        for half in 0..2 {
            let ql = &blk[half * 64..half * 64 + 64];
            let qh = &blk[128 + half * 32..160 + half * 32];
            let sc = &blk[192 + half * 8..200 + half * 8];
            let mut q = [[0i8; 32]; 4];
            for l in 0..32 {
                let h = qh[l];
                q[0][l] = ((ql[l] & 0xF) | ((h & 3) << 4)) as i8 - 32;
                q[1][l] = ((ql[l + 32] & 0xF) | (((h >> 2) & 3) << 4)) as i8 - 32;
                q[2][l] = ((ql[l] >> 4) | (((h >> 4) & 3) << 4)) as i8 - 32;
                q[3][l] = ((ql[l + 32] >> 4) | (((h >> 6) & 3) << 4)) as i8 - 32;
            }
            for (k, q) in q.iter().enumerate() {
                let b = sb * 8 + half * 4 + k;
                let xq = &x.q[b * 32..b * 32 + 32];
                let s0 = f32::from(sc[2 * k] as i8) * idot16(&q[..16], &xq[..16]) as f32;
                let s1 = f32::from(sc[2 * k + 1] as i8) * idot16(&q[16..], &xq[16..]) as f32;
                acc += d * x.d[b] * (s0 + s1);
            }
        }
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blocks(ty: GgmlType, count: usize, seed: u32) -> Vec<u8> {
        let mut s = seed.wrapping_mul(2654435761) | 1;
        let size = ty.block_bytes() as usize;
        let mut out: Vec<u8> = (0..count * size)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                s as u8
            })
            .collect();
        let halves: &[usize] = match ty {
            GgmlType::Q4K => &[0, 2],
            GgmlType::Q6K => &[208],
            _ => &[0],
        };
        for b in out.chunks_mut(size) {
            for &at in halves {
                b[at..at + 2].copy_from_slice(&0x2400u16.to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn matvec_matches_dequantized_rows() {
        let (rows, cols) = (24usize, 512usize);
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i * 37) % 101) as f32 / 50.0 - 1.0)
            .collect();
        let mut xq = Q8Row::default();
        xq.set(&x);
        let xr: Vec<f32> = (0..cols)
            .map(|i| f32::from(xq.q[i]) * xq.d[i / 32])
            .collect();
        for ty in [
            GgmlType::Q8_0,
            GgmlType::Q5_0,
            GgmlType::Q4K,
            GgmlType::Q6K,
            GgmlType::Iq4Xs,
        ] {
            let raw = blocks(ty, rows * cols / ty.block_elems() as usize, 3);
            let mut w = vec![0f32; rows * cols];
            dequantize(ty, &raw, &mut w).unwrap();
            let mut y = vec![0f32; rows - 4];
            matvec(ty, &raw, 4..rows, &xq, &mut y).unwrap();
            if fast(ty) {
                let row = raw.len() / rows;
                let mut plain = vec![0f32; rows - 4];
                rows_any(ty, &raw[4 * row..], row, &[&xq], &mut plain);
                for (a, b) in y.iter().zip(&plain) {
                    assert!(
                        (a - b).abs() <= 1e-4 * a.abs().max(1.0),
                        "{ty:?} {a} vs {b}"
                    );
                }
            }
            for (r, &got) in y.iter().enumerate() {
                let wr = &w[(r + 4) * cols..(r + 5) * cols];
                let xin = if fast(ty) { &xr } else { &x };
                let want: f32 = wr.iter().zip(xin).map(|(a, b)| a * b).sum();
                let mag: f32 = wr.iter().zip(&x).map(|(a, b)| (a * b).abs()).sum();
                assert!(
                    (got - want).abs() <= 1e-4 * mag + 1e-5,
                    "{ty:?} row {r}: {got} vs {want}"
                );
            }
        }
        let others: Vec<Q8Row> = (1..5)
            .map(|s| {
                let mut q = Q8Row::default();
                let v: Vec<f32> = x
                    .iter()
                    .enumerate()
                    .map(|(i, v)| v * (s + i % 3) as f32)
                    .collect();
                q.set(&v);
                q
            })
            .collect();
        let xs: Vec<&Q8Row> = [&xq].into_iter().chain(&others).collect();
        for ty in [GgmlType::Q8_0, GgmlType::Q5_0, GgmlType::Q4K, GgmlType::Q6K] {
            let raw = blocks(ty, rows * cols / ty.block_elems() as usize, 5);
            let mut all = vec![0f32; rows * xs.len()];
            matmul(ty, &raw, 0..rows, &xs, &mut all).unwrap();
            for (i, x) in xs.iter().enumerate() {
                let mut one = vec![0f32; rows];
                matvec(ty, &raw, 0..rows, x, &mut one).unwrap();
                for (r, &v) in one.iter().enumerate() {
                    assert_eq!(all[r * xs.len() + i], v, "{ty:?} row {r} input {i}");
                }
            }
        }
        let mut y = vec![0f32; 4];
        assert!(matvec(GgmlType::Q4K, &[0u8; 100], 0..4, &xq, &mut y).is_err());
    }
}
