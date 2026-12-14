//! Sparse attention block selection and its bf16 projection, the ZSL side of `qsa.hip`. Buffers,
//! scalars, workgroup sizes and grids match the native launches.

use zengpu::shader::{ZslShader, zsl};

/// `y[r] = W x[r]` for a bf16 matrix of `rows` by `cols`: 32 lanes per output, 8 outputs per
/// workgroup of 256, one input row per `group_id().y`.
#[cfg_attr(not(test), expect(dead_code))]
pub(in crate::gpu) const GEMV_BF16: ZslShader = zsl!(
    push P { rows: u32, cols: u32 }
    @workgroup_size(256)
    kernel gemv_bf16(w: device buffer<u32>, x: device buffer<f32>, y: device mut buffer<f32>, p: P) {
        let lane = local_id().x % 32u
        let o = group_id().x * 8u + local_id().x / 32u
        let live = o < p.rows
        let wr = select(live, o, 0u) * p.cols
        let xr = group_id().y * p.cols
        let a: f32 = 0.0
        for q in 0..(p.cols + 31u) / 32u {
            let i = lane + q * 32u
            if i < p.cols {
                let e = wr + i
                a = a + bitcast_f32((w[e / 2u] >> (16u * (e % 2u))) << 16u) * x[xr + i]
            }
        }
        a = a + subgroup_shuffle_xor(a, 16u)
        a = a + subgroup_shuffle_xor(a, 8u)
        a = a + subgroup_shuffle_xor(a, 4u)
        a = a + subgroup_shuffle_xor(a, 2u)
        a = a + subgroup_shuffle_xor(a, 1u)
        if live && lane == 0u {
            y[group_id().y * p.rows + o] = a
        }
    }
);

/// Writes each row's raw indexer key into its cache slot as f16.
#[cfg_attr(not(test), expect(dead_code))]
pub(in crate::gpu) const QSA_STORE: ZslShader = zsl!(
    push P { count: u32, dim: u32, maxp: u32 }
    @workgroup_size(256)
    kernel qsa_store(raw: device buffer<f32>, cache: device mut buffer<f16>, meta: device buffer<u32>, table: device buffer<u32>, p: P, id: global_id) {
        let i = id.x
        if i < p.count {
            let row = i / p.dim
            let tab = meta[2u * row + 1u] * p.maxp
            let t = meta[2u * row]
            let slot = table[tab + t / 64u] * 64u + t % 64u
            cache[slot * p.dim + i % p.dim] = raw[i]
        }
    }
);

/// Score of each full block of four cached 128-dim keys a row sees: the mean key, rms normed by
/// `knorm` and roped over its first 64 dims at the block's first position, against each normed
/// roped query head, rectified, summed over heads and scaled. 32 lanes per block, 8 blocks per
/// workgroup, one row per `group_id().y`; rows that see at most `top` blocks are skipped.
#[cfg_attr(not(test), expect(dead_code))]
pub(in crate::gpu) const QSA_SCORE: ZslShader = zsl!(
    push P { maxp: u32, heads: u32, pools: u32, top: u32, base: f32, eps: f32 }
    @workgroup_size(256)
    kernel qsa_score(q: device buffer<f32>, cache: device buffer<f16>, knorm: device buffer<f32>, meta: device buffer<u32>, table: device buffer<u32>, score: device mut buffer<f32>, p: P) {
        let lane = local_id().x % 32u
        let g = group_id().x * 8u + local_id().x / 32u
        let r = group_id().y
        let nv = (meta[2u * r] + 1u) / 4u
        let live = nv > p.top && g < nv
        let gc = select(g < nv, g, 0u)
        let tab = meta[2u * r + 1u] * p.maxp
        let v0: f32 = 0.0
        let v1: f32 = 0.0
        let v2: f32 = 0.0
        let v3: f32 = 0.0
        for m in 0..4 {
            let t = gc * 4u + m
            let kb = (table[tab + t / 64u] * 64u + t % 64u) * 128u + lane
            v0 = v0 + cache[kb]
            v1 = v1 + cache[kb + 32u]
            v2 = v2 + cache[kb + 64u]
            v3 = v3 + cache[kb + 96u]
        }
        v0 = v0 * 0.25
        v1 = v1 * 0.25
        v2 = v2 * 0.25
        v3 = v3 * 0.25
        let ss: f32 = v0 * v0
        ss = ss + v1 * v1
        ss = ss + v2 * v2
        ss = ss + v3 * v3
        ss = ss + subgroup_shuffle_xor(ss, 16u)
        ss = ss + subgroup_shuffle_xor(ss, 8u)
        ss = ss + subgroup_shuffle_xor(ss, 4u)
        ss = ss + subgroup_shuffle_xor(ss, 2u)
        ss = ss + subgroup_shuffle_xor(ss, 1u)
        let inv = rsqrt(ss / 128.0 + p.eps)
        v0 = v0 * (inv * knorm[lane])
        v1 = v1 * (inv * knorm[lane + 32u])
        v2 = v2 * (inv * knorm[lane + 64u])
        v3 = v3 * (inv * knorm[lane + 96u])
        let theta = f32(gc * 4u) * pow(p.base, -2.0 * f32(lane) / 64.0)
        let c = cos(theta)
        let s = sin(theta)
        let a = v0
        let b = v1
        v0 = a * c - b * s
        v1 = a * s + b * c
        let qr = r * p.heads * 128u + lane
        let total: f32 = 0.0
        for h in 0..p.heads {
            let qh = qr + h * 128u
            let d: f32 = q[qh] * v0
            d = d + q[qh + 32u] * v1
            d = d + q[qh + 64u] * v2
            d = d + q[qh + 96u] * v3
            d = d + subgroup_shuffle_xor(d, 16u)
            d = d + subgroup_shuffle_xor(d, 8u)
            d = d + subgroup_shuffle_xor(d, 4u)
            d = d + subgroup_shuffle_xor(d, 2u)
            d = d + subgroup_shuffle_xor(d, 1u)
            total = total + max(d, 0.0)
        }
        if live && lane == 0u {
            score[r * p.pools + g] = total * rsqrt(128.0)
        }
    }
);

/// Bit per block of the `top` best scores of each row that sees more than `top` blocks, by radix
/// select over the scores' bits (all non-negative, so their bits order like their values). Ties
/// at the threshold go to the lowest block indices, one of the outcomes the native kernel's
/// atomic claim order allows. One workgroup of 256 per row; `score` is read as raw f32 bits.
#[cfg_attr(not(test), expect(dead_code))]
pub(in crate::gpu) const QSA_SELECT: ZslShader = zsl!(
    push P { pools: u32, words: u32, top: u32 }
    @workgroup_size(256)
    kernel qsa_select(score: device buffer<u32>, keep: device mut buffer<u32>, meta: device buffer<u32>, p: P) {
        shared hist: array<u32, 256>
        shared tile: array<u32, 256>
        shared st: array<u32, 2>
        let tid = local_id().x
        let r = group_id().x
        let nv = (meta[2u * r] + 1u) / 4u
        let active = nv > p.top
        let cnt = select(active, nv, 0u)
        let tiles = (cnt + 255u) / 256u
        let sr = r * p.pools
        let kr = r * p.words
        if tid == 0u {
            st[0u] = p.top
            st[1u] = 0u
        }
        barrier()
        let mask: u32 = 0u
        for ps in 0..4 {
            let shift = 24u - 8u * ps
            let pre = st[1u]
            let count: u32 = 0u
            for t in 0..tiles {
                let e = t * 256u + tid
                let b = score[sr + select(e < cnt, e, 0u)]
                let bucket: u32 = 256u
                if e < cnt && (b & mask) == pre {
                    bucket = (b >> shift) & 255u
                }
                tile[tid] = bucket
                barrier()
                for k in 0..256 {
                    if tile[k] == tid {
                        count = count + 1u
                    }
                }
                barrier()
            }
            hist[tid] = count
            barrier()
            if tid == 0u {
                let want = st[0u]
                let above: u32 = 0u
                let sel: u32 = 0u
                let found: u32 = 0u
                for k in 0..255 {
                    let bk = 255u - k
                    if found == 0u {
                        if above + hist[bk] >= want {
                            found = 1u
                            sel = bk
                        }
                    }
                    if found == 0u {
                        above = above + hist[bk]
                    }
                }
                st[1u] = pre | (sel << shift)
                st[0u] = want - above
            }
            mask = mask | (255u << shift)
            barrier()
        }
        let thr = st[1u]
        let left = st[0u]
        let carry: u32 = 0u
        for t in 0..tiles {
            let e = t * 256u + tid
            let valid = e < cnt
            let b = score[sr + select(valid, e, 0u)]
            let tie: u32 = 0u
            if valid && b == thr {
                tie = 1u
            }
            tile[tid] = tie
            barrier()
            let before: u32 = 0u
            let all: u32 = 0u
            for k in 0..256 {
                let f = tile[k]
                all = all + f
                if k < tid {
                    before = before + f
                }
            }
            let on: u32 = 0u
            if valid && b > thr {
                on = 1u
            }
            if tie == 1u && carry + before < left {
                on = 1u
            }
            carry = carry + all
            hist[tid] = on
            barrier()
            let wi = t * 8u + tid
            if tid < 8u && wi < p.words {
                let word: u32 = 0u
                for k in 0..32 {
                    word = word | (hist[tid * 32u + k] << k)
                }
                keep[kr + wi] = word
            }
            barrier()
        }
        for j in 0..(p.words + 255u) / 256u {
            let wi = tid + j * 256u
            if active && wi < p.words && wi >= tiles * 8u {
                keep[kr + wi] = 0u
            }
        }
    }
);

#[cfg(test)]
mod tests {
    use zengpu::hal::{BufferHandle, PipelineHandle, Scalar};

    use super::{GEMV_BF16, QSA_SCORE, QSA_SELECT, QSA_STORE};
    use crate::gpu::plan::{Gpu, Op};
    use crate::gpu::test_backends;

    fn put<T: Copy>(gpu: &mut Gpu, v: &[T], bytes: fn(T) -> [u8; 4]) -> BufferHandle {
        let b = gpu.buffer(v.len() * 4 + 64).unwrap();
        let data: Vec<u8> = v.iter().flat_map(|&x| bytes(x)).collect();
        gpu.device.write_buffer(b, 0, &data).unwrap();
        b
    }

    fn run(
        gpu: &Gpu,
        pipe: PipelineHandle,
        bufs: &[BufferHandle],
        sc: Vec<Scalar>,
        grid: [u32; 3],
    ) {
        gpu.submit(&[Op::Launch {
            pipeline: pipe,
            buffers: bufs.iter().map(|b| b.index()).collect(),
            scalars: sc,
            grid,
        }])
        .unwrap();
    }

    fn read_u32(gpu: &Gpu, b: BufferHandle, n: usize) -> Vec<u32> {
        let bytes = gpu.device.read_buffer(b, 0, (n * 4) as u64).unwrap();
        bytes
            .chunks(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn half(h: u16) -> f32 {
        let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 31) as i32, (h & 1023) as f32);
        let v = if e == 0 {
            m * 2f32.powi(-24)
        } else {
            (1.0 + m / 1024.0) * 2f32.powi(e - 15)
        };
        if s == 1 { -v } else { v }
    }

    fn rng(seed: u32) -> impl FnMut() -> u32 {
        let mut s = seed.wrapping_mul(2654435761) | 1;
        move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        }
    }

    #[test]
    fn zsl_qsa_matches_cpu_on_every_backend() {
        let (devices, _lock) = test_backends();
        let f = |x: f32| x.to_le_bytes();
        let u = |x: u32| x.to_le_bytes();
        for device in devices {
            let name = format!("{:?}", device.backend());
            let mut gpu = Gpu::new(device);
            let mut next = rng(7);

            let (rows, cols, n) = (70usize, 300usize, 3usize);
            let wbits: Vec<u16> = (0..rows * cols)
                .map(|_| (next() as u16 & 0x807f) | 0x3f00)
                .collect();
            let wpacked: Vec<u32> = wbits
                .chunks(2)
                .map(|c| c[0] as u32 | (c[1] as u32) << 16)
                .collect();
            let x: Vec<f32> = (0..n * cols).map(|i| (i as f32 * 0.37).sin()).collect();
            let (wb, xb) = (put(&mut gpu, &wpacked, u), put(&mut gpu, &x, f));
            let yb = gpu.buffer(n * rows * 4).unwrap();
            let pipe = gpu.zsl(&GEMV_BF16, 256).unwrap();
            run(
                &gpu,
                pipe,
                &[wb, xb, yb],
                vec![Scalar::U32(rows as u32), Scalar::U32(cols as u32)],
                [(rows as u32).div_ceil(8), n as u32, 1],
            );
            let got = gpu.read_f32(yb, n * rows).unwrap();
            for (i, g) in got.iter().enumerate() {
                let (r, o) = (i / rows, i % rows);
                let want: f32 = (0..cols)
                    .map(|c| f32::from_bits((wbits[o * cols + c] as u32) << 16) * x[r * cols + c])
                    .sum();
                assert!(
                    (g - want).abs() <= 1e-4 * want.abs().max(1.0),
                    "{name} gemv_bf16 [{i}]: {g} vs {want}"
                );
            }

            let (dim, maxp) = (128usize, 2usize);
            let table = put(&mut gpu, &[3u32, 1, 0, 2], u);
            let page = |seq: usize, t: usize| [[3usize, 1], [0, 2]][seq][t / 64] * 64 + t % 64;
            let meta = put(&mut gpu, &[70u32, 0, 5, 1], u);
            let raw: Vec<f32> = (0..2 * dim)
                .map(|i| (i as f32 * 0.21).cos() * 3.0)
                .collect();
            let rawb = put(&mut gpu, &raw, f);
            let cache = put(&mut gpu, &vec![0u32; 4 * 64 * dim / 2], u);
            let pipe = gpu.zsl(&QSA_STORE, 256).unwrap();
            run(
                &gpu,
                pipe,
                &[rawb, cache, meta, table],
                vec![
                    Scalar::U32(2 * dim as u32),
                    Scalar::U32(dim as u32),
                    Scalar::U32(maxp as u32),
                ],
                [1, 1, 1],
            );
            let got = gpu
                .device
                .read_buffer(cache, 0, (4 * 64 * dim * 2) as u64)
                .unwrap();
            let at = |slot: usize| half(u16::from_le_bytes([got[2 * slot], got[2 * slot + 1]]));
            for (row, (seq, pos)) in [(0usize, 70usize), (1, 5)].into_iter().enumerate() {
                for j in 0..dim {
                    let (g, w) = (at(page(seq, pos) * dim + j), raw[row * dim + j]);
                    assert!(
                        (g - w).abs() <= w.abs() / 2048.0,
                        "{name} qsa_store {row} {j}: {g} vs {w}"
                    );
                }
            }

            let heads = 3usize;
            let (top, pools, base, eps) = (4usize, 32usize, 10000f32, 1e-6f32);
            let kbits: Vec<u16> = (0..4 * 64 * dim).map(|_| next() as u16 & 0xbbff).collect();
            let kpacked: Vec<u32> = kbits
                .chunks(2)
                .map(|c| c[0] as u32 | (c[1] as u32) << 16)
                .collect();
            let cache = put(&mut gpu, &kpacked, u);
            let q: Vec<f32> = (0..2 * heads * dim)
                .map(|i| (i as f32 * 0.13).sin())
                .collect();
            let knorm: Vec<f32> = (0..dim)
                .map(|i| 0.5 + (i as f32 * 0.07).cos() * 0.4)
                .collect();
            let meta = put(&mut gpu, &[99u32, 0, 10, 1], u);
            let (qb, kb) = (put(&mut gpu, &q, f), put(&mut gpu, &knorm, f));
            let sb = put(&mut gpu, &vec![-1f32; 2 * pools], f);
            let pipe = gpu.zsl(&QSA_SCORE, 256).unwrap();
            run(
                &gpu,
                pipe,
                &[qb, cache, kb, meta, table, sb],
                vec![
                    Scalar::U32(maxp as u32),
                    Scalar::U32(heads as u32),
                    Scalar::U32(pools as u32),
                    Scalar::U32(top as u32),
                    Scalar::F32(base),
                    Scalar::F32(eps),
                ],
                [25u32.div_ceil(8), 2, 1],
            );
            let got = gpu.read_f32(sb, 2 * pools).unwrap();
            for (g, &score) in got[..pools].iter().enumerate() {
                let want = if g >= 25 {
                    -1.0
                } else {
                    let mut v = [0f32; 128];
                    for m in 0..4 {
                        let slot = page(0, g * 4 + m);
                        for (j, x) in v.iter_mut().enumerate() {
                            *x += half(kbits[slot * dim + j]);
                        }
                    }
                    let ss: f32 = v.iter().map(|x| x * 0.25 * x * 0.25).sum();
                    let inv = 1.0 / (ss / 128.0 + eps).sqrt();
                    for (j, x) in v.iter_mut().enumerate() {
                        *x *= 0.25 * inv * knorm[j];
                    }
                    for i in 0..32 {
                        let theta = (g * 4) as f32 * base.powf(-2.0 * i as f32 / 64.0);
                        let (s, c) = theta.sin_cos();
                        let (a, b) = (v[i], v[i + 32]);
                        v[i] = a * c - b * s;
                        v[i + 32] = a * s + b * c;
                    }
                    let total: f32 = (0..heads)
                        .map(|h| {
                            (0..dim)
                                .map(|j| q[h * dim + j] * v[j])
                                .sum::<f32>()
                                .max(0.0)
                        })
                        .sum();
                    total / 128f32.sqrt()
                };
                assert!(
                    (score - want).abs() <= 1e-3 * want.abs().max(1.0),
                    "{name} qsa_score [{g}]: {score} vs {want}"
                );
            }
            assert!(
                got[pools..].iter().all(|&s| s == -1.0),
                "{name} qsa_score skipped row"
            );

            let (pools, words, top) = (704usize, 22usize, 37usize);
            let nvs = [700usize, 3, 300];
            let mut scores = vec![0f32; 3 * pools];
            for (r, &nv) in nvs.iter().enumerate() {
                for s in &mut scores[r * pools..][..nv] {
                    *s = match r {
                        0 => (next() % 100_000) as f32 * 0.37,
                        _ => (next() % 6) as f32 * 0.5,
                    };
                }
            }
            let meta: Vec<u32> = nvs
                .iter()
                .flat_map(|&nv| [(nv * 4 + 2) as u32, 0])
                .collect();
            let (sb, mb) = (put(&mut gpu, &scores, f), put(&mut gpu, &meta, u));
            let kb = put(&mut gpu, &vec![0xdead_beefu32; 3 * words], u);
            let pipe = gpu.zsl(&QSA_SELECT, 256).unwrap();
            run(
                &gpu,
                pipe,
                &[sb, kb, mb],
                vec![
                    Scalar::U32(pools as u32),
                    Scalar::U32(words as u32),
                    Scalar::U32(top as u32),
                ],
                [3, 1, 1],
            );
            let got = read_u32(&gpu, kb, 3 * words);
            for (r, &nv) in nvs.iter().enumerate() {
                let mut want = vec![if nv <= top { 0xdead_beefu32 } else { 0 }; words];
                if nv > top {
                    let row = &scores[r * pools..][..nv];
                    let mut order: Vec<usize> = (0..nv).collect();
                    order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
                    for &i in &order[..top] {
                        want[i / 32] |= 1 << (i % 32);
                    }
                }
                assert_eq!(
                    got[r * words..][..words],
                    want[..],
                    "{name} qsa_select row {r}"
                );
            }
        }
    }
}
