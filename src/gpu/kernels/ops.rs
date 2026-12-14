//! Elementwise, norm and int8-packing kernels, the ZSL side of the native ones in `ops.hip`.
//! Buffers, scalars, workgroup sizes and grids match the native launches.

use zengpu::shader::{ZslShader, zsl};

/// Stores `{v}` at element `{i}` of `xq` packed like `quantize_q8`: int8 blocks of 32, then each
/// block's (scale, scale * sum) after the `{total}` bytes. Every lane runs it; `{live}` guards the
/// stores, and a 32-lane group is either all live or all dead.
fn q8_store(v: &str, i: &str, live: &str, total: &str) -> String {
    let max: String = [16, 8, 4, 2, 1]
        .map(|o| format!("qm = max(qm, subgroup_shuffle_xor(qm, {o}u))\n"))
        .concat();
    let sum: String = [16, 8, 4, 2, 1]
        .map(|o| format!("qs = qs + subgroup_shuffle_xor(qs, {o}u)\n"))
        .concat();
    format!(
        "let qm: f32 = abs({v})
{max}let qd = qm / 127.0
let qq: i32 = 0
if qd > 0.0 {{
qq = i32(round_even({v} / qd))
}}
let qs: i32 = qq
{sum}if {live} {{
xq[{i}] = qq
let ql = ({i}) % 32u
if ql < 8u {{
let qw = select(ql < 4u, bitcast_u32(qd), bitcast_u32(qd * f32(qs)))
xq[{total} + (({i}) / 32u) * 8u + ql] = i32((qw >> (8u * (ql % 4u))) & 255u)
}}
}}
",
    )
}

/// `y = act(gate) * up` over `count` elements, silu when `act` is 0 and tanh gelu otherwise; with
/// `q8` also packed into `xq` like `quantize_q8`.
pub(in crate::gpu) fn glu(q8: bool) -> String {
    let (xq, pack) = if q8 {
        (
            "xq: device mut buffer<i8>, ",
            q8_store("v", "i", "live", "p.count"),
        )
    } else {
        ("", String::new())
    };
    format!(
        "push P {{ count: u32, act: u32 }}
@workgroup_size(256)
kernel glu(gate: device buffer<f32>, up: device buffer<f32>, y: device mut buffer<f32>, {xq}p: P, id: global_id) {{
let i = id.x
let live = i < p.count
let c = select(live, i, 0u)
let g = gate[c]
let a: f32 = g / (1.0 + fast_exp(0.0 - g))
if p.act != 0u {{
a = 0.5 * g * (1.0 + tanh(0.7978845608 * (g + 0.044715 * g * g * g)))
}}
let v = select(live, a * up[c], 0.0)
if live {{
y[i] = v
}}
{pack}}}
"
    )
}

/// Per group of `n` (one workgroup each): rms norm times row `group % wrap` of `w` into `out`
/// and packed into `xq` over `total` elements. With `streams` > 0 the group first adds row
/// `group / streams` of `b`, gated by 2 sigmoid(`inj[group]`), into `x`. `n` is a multiple of 32.
pub(in crate::gpu) fn group_rms_q8() -> String {
    format!(
        "push P {{ n: u32, wrap: u32, eps: f32, total: u32, streams: u32 }}
@workgroup_size(1024)
kernel group_rms_q8(x: device mut buffer<f32>, b: device buffer<f32>, inj: device buffer<f32>, w: device buffer<f32>, out: device mut buffer<f32>, xq: device mut buffer<i8>, p: P) {{
let lx = local_id().x
let g = group_id().x
let base = g * p.n
let wb = (g % p.wrap) * p.n
let span = (p.n + 1023u) / 1024u
let ss: f32 = 0.0
if p.streams > 0u {{
let br = (g / p.streams) * p.n
let gate = 2.0 / (1.0 + fast_exp(0.0 - inj[g]))
for j in 0..span {{
let i = lx + j * 1024u
if i < p.n {{
let v = x[base + i] + gate * b[br + i]
x[base + i] = v
ss = ss + v * v
}}
}}
}} else {{
for j in 0..span {{
let i = lx + j * 1024u
if i < p.n {{
let v = x[base + i]
ss = ss + v * v
}}
}}
}}
let inv = rsqrt(workgroup_reduce_add(ss) / f32(p.n) + p.eps)
for j in 0..span {{
let i = lx + j * 1024u
let live = i < p.n
let c = select(live, i, 0u)
let v = select(live, x[base + c] * inv * w[wb + c], 0.0)
if live {{
out[base + i] = v
}}
{pack}}}
}}
",
        pack = q8_store("v", "base + i", "live", "p.total"),
    )
}

/// Splits each row of `rank + k` mix inputs, scaled: silu of the first `rank` into `lo`, also
/// packed into `xq`, and the last `k` into `inj`. `rank` is a multiple of 32.
pub(in crate::gpu) fn hc_split_q8() -> String {
    format!(
        "push P {{ rows: u32, rank: u32, k: u32, scale: f32 }}
@workgroup_size(256)
kernel hc_split_q8(x: device buffer<f32>, lo: device mut buffer<f32>, inj: device mut buffer<f32>, xq: device mut buffer<i8>, p: P, id: global_id) {{
let i = id.x
let w = p.rank + p.k
let low = p.rows * p.rank
let live = i < low
let c = select(live, i, 0u)
let row = c / p.rank
let s = x[row * w + c % p.rank] * p.scale
let v = select(live, s / (1.0 + fast_exp(0.0 - s)), 0.0)
if live {{
lo[i] = v
}}
{pack}if i >= low && i < low + p.rows * p.k {{
let t = i - low
inj[t] = x[(t / p.k) * w + p.rank + t % p.k] * p.scale
}}
}}
",
        pack = q8_store("v", "i", "live", "low"),
    )
}

/// Per (row, head) of `d` dims: rms norm, times `w` when flags & 1, then neox rope over the first
/// `rope` dims at the row's position, angles divided by `factors` when flags & 2. `d` <= 512.
pub(in crate::gpu) const NORM_ROPE: ZslShader = zsl!(
    push P { d: u32, heads: u32, rope: u32, base: f32, eps: f32, flags: u32 }
    @workgroup_size(128)
    kernel norm_rope(x: device mut buffer<f32>, w: device buffer<f32>, factors: device buffer<f32>, meta: device buffer<u32>, p: P) {
        shared t: array<f32, 512>
        let lx = local_id().x
        let g = group_id().x
        let row = g / p.heads
        let hb = g * p.d
        let span = (p.d + 127u) / 128u
        let ss: f32 = 0.0
        for j in 0..span {
            let i = lx + j * 128u
            if i < p.d {
                let v = x[hb + i]
                t[i] = v
                ss = ss + v * v
            }
        }
        let inv = rsqrt(workgroup_reduce_add(ss) / f32(p.d) + p.eps)
        for j in 0..span {
            let i = lx + j * 128u
            if i < p.d {
                let s: f32 = inv
                if (p.flags & 1u) != 0u {
                    s = inv * w[i]
                }
                t[i] = t[i] * s
            }
        }
        barrier()
        let pos = f32(meta[2u * row])
        let half = p.rope / 2u
        for j in 0..span {
            let i = lx + j * 128u
            if i < p.d {
                let y: f32 = t[i]
                if i < p.rope {
                    let pair = i % half
                    let theta: f32 = pos * pow(p.base, -2.0 * f32(pair) / f32(p.rope))
                    if (p.flags & 2u) != 0u {
                        theta = theta / factors[pair]
                    }
                    let c = cos(theta)
                    let s = sin(theta)
                    if i < half {
                        y = t[i] * c - t[i + half] * s
                    } else {
                        y = t[i - half] * s + t[i] * c
                    }
                }
                x[hb + i] = y
            }
        }
    }
);

/// Per row of `d`: `x = (x + rms(t) * wp) * scale[0]` (scale when flags & 1), then
/// `normed = rms(x) * wn` when flags & 2.
pub(in crate::gpu) const POST_ADD: ZslShader = zsl!(
    push P { d: u32, eps: f32, flags: u32 }
    @workgroup_size(256)
    kernel post_add(x: device mut buffer<f32>, t: device buffer<f32>, wp: device buffer<f32>, scale: device buffer<f32>, wn: device buffer<f32>, normed: device mut buffer<f32>, p: P) {
        let lx = local_id().x
        let base = group_id().x * p.d
        let span = (p.d + 255u) / 256u
        let ss: f32 = 0.0
        for j in 0..span {
            let i = lx + j * 256u
            if i < p.d {
                let v = t[base + i]
                ss = ss + v * v
            }
        }
        let inv = rsqrt(workgroup_reduce_add(ss) / f32(p.d) + p.eps)
        let s: f32 = 1.0
        if (p.flags & 1u) != 0u {
            s = scale[0u]
        }
        let xs: f32 = 0.0
        for j in 0..span {
            let i = lx + j * 256u
            if i < p.d {
                let v = (x[base + i] + t[base + i] * inv * wp[i]) * s
                x[base + i] = v
                xs = xs + v * v
            }
        }
        if (p.flags & 2u) != 0u {
            let xinv = rsqrt(workgroup_reduce_add(xs) / f32(p.d) + p.eps)
            for j in 0..span {
                let i = lx + j * 256u
                if i < p.d {
                    normed[base + i] = x[base + i] * xinv * wn[i]
                }
            }
        }
    }
);

/// `y[r] = W x[r]` for an f32 matrix of `rows` by `cols`: 32 lanes per output, 8 outputs per
/// workgroup of 256, one input row per `group_id().y`.
pub(in crate::gpu) const GEMV_F32: ZslShader = zsl!(
    push P { rows: u32, cols: u32 }
    @workgroup_size(256)
    kernel gemv_f32(w: device buffer<f32>, x: device buffer<f32>, y: device mut buffer<f32>, p: P) {
        let lane = local_id().x % 32u
        let o = group_id().x * 8u + local_id().x / 32u
        let live = o < p.rows
        let wr = select(live, o, 0u) * p.cols
        let xr = group_id().y * p.cols
        let a: f32 = 0.0
        for q in 0..(p.cols + 31u) / 32u {
            let i = lane + q * 32u
            if i < p.cols {
                a = a + w[wr + i] * x[xr + i]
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

pub(in crate::gpu) const SCALE: ZslShader = zsl!(
    push P { s: f32, n: u32 }
    @workgroup_size(256)
    kernel scale(x: device mut buffer<f32>, p: P, id: global_id) {
        let i = id.x
        if i < p.n {
            x[i] = x[i] * p.s
        }
    }
);

pub(in crate::gpu) const SOFTCAP: ZslShader = zsl!(
    push P { cap: f32, n: u32 }
    @workgroup_size(256)
    kernel softcap(x: device mut buffer<f32>, p: P, id: global_id) {
        let i = id.x
        if i < p.n {
            x[i] = tanh(x[i] / p.cap) * p.cap
        }
    }
);

#[cfg(test)]
mod tests {
    use zengpu::hal::{BufferHandle, PipelineHandle, Scalar};

    use super::{NORM_ROPE, POST_ADD, SCALE, SOFTCAP, glu, group_rms_q8, hc_split_q8};
    use crate::gpu::plan::{Gpu, Op};
    use crate::gpu::test_backends;

    fn wave(n: usize, k: f32) -> Vec<f32> {
        (0..n).map(|i| ((i as f32) * k).sin() * 1.7).collect()
    }

    fn put(gpu: &mut Gpu, v: &[f32]) -> BufferHandle {
        let b = gpu.buffer(v.len() * 4 + 64).unwrap();
        let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
        gpu.device.write_buffer(b, 0, &bytes).unwrap();
        b
    }

    fn put_u32(gpu: &mut Gpu, v: &[u32]) -> BufferHandle {
        let b = gpu.buffer(v.len() * 4 + 64).unwrap();
        let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
        gpu.device.write_buffer(b, 0, &bytes).unwrap();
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

    fn close(what: &str, got: &[f32], want: &[f32], tol: f32) {
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() <= tol * w.abs().max(1.0),
                "{what} [{i}]: {g} vs {w}"
            );
        }
    }

    fn rms(v: &[f32], eps: f32) -> f32 {
        1.0 / (v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32 + eps).sqrt()
    }

    fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    fn gelu(x: f32) -> f32 {
        0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh())
    }

    /// Checks `xq` (int8 values, then (scale, scale * sum) per block of 32) against `v`
    /// quantized on the CPU. A value may land one step off only when `v / scale` sits within
    /// 1e-3 of a rounding boundary, since backends may divide a few ulp apart.
    fn check_q8(what: &str, xq: &[u8], v: &[f32]) {
        let total = v.len();
        for (blk, vals) in v.chunks(32).enumerate() {
            let a = vals.iter().fold(0f32, |m, x| m.max(x.abs()));
            let d = a / 127.0;
            let at = total + blk * 8;
            let word = |o: usize| f32::from_le_bytes(xq[at + o..at + o + 4].try_into().unwrap());
            let (gd, gds) = (word(0), word(4));
            assert!(
                (gd - d).abs() <= 1e-6 * d,
                "{what} block {blk} scale {gd} vs {d}"
            );
            let mut sum = 0i32;
            for (j, &x) in vals.iter().enumerate() {
                let got = xq[blk * 32 + j] as i8 as i32;
                sum += got;
                let r = if d > 0.0 { x / d } else { 0.0 };
                let want = r.round_ties_even() as i32;
                let edge = (r.abs().fract() - 0.5).abs() < 1e-3;
                assert!(
                    got == want || (edge && (got - want).abs() == 1),
                    "{what} [{}]: {got} vs {want} ({r})",
                    blk * 32 + j
                );
            }
            assert!(
                (gds - gd * sum as f32).abs() <= 1e-6 * gds.abs().max(1e-30),
                "{what} block {blk} sum {gds} vs {}",
                gd * sum as f32
            );
        }
    }

    #[test]
    fn zsl_ops_match_cpu_on_every_backend() {
        let (devices, _lock) = test_backends();
        for device in devices {
            let name = format!("{:?}", device.backend());
            let mut gpu = Gpu::new(device);
            let n = 1000usize;
            let (gate, up) = (wave(n, 0.37), wave(n, 0.11));
            let pipe = gpu.zsl_text(&glu(false), 256).unwrap();
            for act in [0u32, 1] {
                let (g, u, y) = (
                    put(&mut gpu, &gate),
                    put(&mut gpu, &up),
                    put(&mut gpu, &[0.0; 1000]),
                );
                run(
                    &gpu,
                    pipe,
                    &[g, u, y],
                    vec![Scalar::U32(n as u32), Scalar::U32(act)],
                    [4, 1, 1],
                );
                let f = if act == 0 { silu } else { gelu };
                let want: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| f(*g) * u).collect();
                close(
                    &format!("{name} glu {act}"),
                    &gpu.read_f32(y, n).unwrap(),
                    &want,
                    1e-5,
                );
            }

            let x = put(&mut gpu, &gate);
            let pipe = gpu.zsl(&SCALE, 256).unwrap();
            run(
                &gpu,
                pipe,
                &[x],
                vec![Scalar::F32(0.5), Scalar::U32(n as u32 - 3)],
                [4, 1, 1],
            );
            let pipe = gpu.zsl(&SOFTCAP, 256).unwrap();
            run(
                &gpu,
                pipe,
                &[x],
                vec![Scalar::F32(0.6), Scalar::U32(n as u32 - 3)],
                [4, 1, 1],
            );
            let want: Vec<f32> = gate
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    if i < n - 3 {
                        (v * 0.5 / 0.6).tanh() * 0.6
                    } else {
                        v
                    }
                })
                .collect();
            close(
                &format!("{name} scale softcap"),
                &gpu.read_f32(x, n).unwrap(),
                &want,
                1e-5,
            );

            let pipe = gpu.zsl(&NORM_ROPE, 128).unwrap();
            let (rows, heads, base, eps) = (3usize, 2usize, 10000f32, 1e-6f32);
            let pos = [0f32, 7.0, 300.0];
            let meta = put_u32(&mut gpu, &[0, 0, 7, 1, 300, 0]);
            for (d, rope, flags) in [(128usize, 64usize, 3u32), (256, 256, 0), (512, 128, 1)] {
                let src = wave(rows * heads * d, 0.73);
                let w = wave(d, 0.05);
                let factors: Vec<f32> = (0..rope / 2).map(|i| 1.0 + i as f32 * 0.25).collect();
                let (xb, wb, fb) = (
                    put(&mut gpu, &src),
                    put(&mut gpu, &w),
                    put(&mut gpu, &factors),
                );
                run(
                    &gpu,
                    pipe,
                    &[xb, wb, fb, meta],
                    vec![
                        Scalar::U32(d as u32),
                        Scalar::U32(heads as u32),
                        Scalar::U32(rope as u32),
                        Scalar::F32(base),
                        Scalar::F32(eps),
                        Scalar::U32(flags),
                    ],
                    [(rows * heads) as u32, 1, 1],
                );
                let mut want = Vec::new();
                for (h, hx) in src.chunks(d).enumerate() {
                    let inv = rms(hx, eps);
                    let t: Vec<f32> = (0..d)
                        .map(|i| hx[i] * inv * if flags & 1 != 0 { w[i] } else { 1.0 })
                        .collect();
                    let half = rope / 2;
                    want.extend((0..d).map(|i| {
                        if i >= rope {
                            return t[i];
                        }
                        let pair = i % half;
                        let mut theta =
                            pos[h / heads] * base.powf(-2.0 * pair as f32 / rope as f32);
                        if flags & 2 != 0 {
                            theta /= factors[pair];
                        }
                        let (s, c) = theta.sin_cos();
                        if i < half {
                            t[i] * c - t[i + half] * s
                        } else {
                            t[i - half] * s + t[i] * c
                        }
                    }));
                }
                let got = gpu.read_f32(xb, want.len()).unwrap();
                close(&format!("{name} norm_rope {d}"), &got, &want, 1e-3);
            }

            let pipe = gpu.zsl(&POST_ADD, 256).unwrap();
            let (rows, d) = (3usize, 700usize);
            for flags in [0u32, 3] {
                let (x0, t0) = (wave(rows * d, 0.21), wave(rows * d, 0.43));
                let (wp, wn) = (wave(d, 0.07), wave(d, 0.13));
                let (xb, tb, wpb, sb, wnb) = (
                    put(&mut gpu, &x0),
                    put(&mut gpu, &t0),
                    put(&mut gpu, &wp),
                    put(&mut gpu, &[0.75]),
                    put(&mut gpu, &wn),
                );
                let nb = put(&mut gpu, &vec![0.0; rows * d]);
                run(
                    &gpu,
                    pipe,
                    &[xb, tb, wpb, sb, wnb, nb],
                    vec![Scalar::U32(d as u32), Scalar::F32(eps), Scalar::U32(flags)],
                    [rows as u32, 1, 1],
                );
                let s = if flags & 1 != 0 { 0.75 } else { 1.0 };
                let (mut wx, mut wnorm) = (Vec::new(), Vec::new());
                for r in 0..rows {
                    let (xr, tr) = (&x0[r * d..][..d], &t0[r * d..][..d]);
                    let inv = rms(tr, eps);
                    let v: Vec<f32> = (0..d).map(|i| (xr[i] + tr[i] * inv * wp[i]) * s).collect();
                    let xinv = rms(&v, eps);
                    wnorm.extend((0..d).map(|i| {
                        if flags & 2 != 0 {
                            v[i] * xinv * wn[i]
                        } else {
                            0.0
                        }
                    }));
                    wx.extend(v);
                }
                let what = format!("{name} post_add {flags}");
                close(&what, &gpu.read_f32(xb, rows * d).unwrap(), &wx, 1e-4);
                close(&what, &gpu.read_f32(nb, rows * d).unwrap(), &wnorm, 1e-4);
            }
        }
    }

    #[test]
    fn zsl_q8_writers_match_cpu_on_every_backend() {
        let (devices, _lock) = test_backends();
        for device in devices {
            let name = format!("{:?}", device.backend());
            let mut gpu = Gpu::new(device);
            let read_q8 = |gpu: &Gpu, b: BufferHandle, total: usize| {
                gpu.device
                    .read_buffer(b, 0, (total + total / 32 * 8) as u64)
                    .unwrap()
            };

            let count = 640usize;
            let (gate, up) = (wave(count, 0.37), wave(count, 0.11));
            let pipe = gpu.zsl_text(&glu(true), 256).unwrap();
            for act in [0u32, 1] {
                let (g, u) = (put(&mut gpu, &gate), put(&mut gpu, &up));
                let xq = gpu.buffer(count * 2).unwrap();
                run(
                    &gpu,
                    pipe,
                    &[g, u, g, xq],
                    vec![Scalar::U32(count as u32), Scalar::U32(act)],
                    [3, 1, 1],
                );
                let f = if act == 0 { silu } else { gelu };
                let want: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| f(*g) * u).collect();
                let got = gpu.read_f32(g, count).unwrap();
                let what = format!("{name} glu_q8 {act}");
                close(&what, &got, &want, 1e-5);
                check_q8(&what, &read_q8(&gpu, xq, count), &got);
            }

            let pipe = gpu.zsl_text(&group_rms_q8(), 1024).unwrap();
            let (n, eps) = (1088usize, 1e-6f32);
            let groups = 4usize;
            let total = groups * n;
            for st in [0usize, 2] {
                let (x0, b, inj, w) = (
                    wave(total, 0.31),
                    wave(2 * n, 0.17),
                    wave(groups, 1.3),
                    wave(2 * n, 0.05),
                );
                let (xb, bb, ib, wb) = (
                    put(&mut gpu, &x0),
                    put(&mut gpu, &b),
                    put(&mut gpu, &inj),
                    put(&mut gpu, &w),
                );
                let out = put(&mut gpu, &vec![0.0; total]);
                let xq = gpu.buffer(total * 2).unwrap();
                run(
                    &gpu,
                    pipe,
                    &[xb, bb, ib, wb, out, xq],
                    vec![
                        Scalar::U32(n as u32),
                        Scalar::U32(2),
                        Scalar::F32(eps),
                        Scalar::U32(total as u32),
                        Scalar::U32(st as u32),
                    ],
                    [groups as u32, 1, 1],
                );
                let (mut wx, mut wout) = (Vec::new(), Vec::new());
                for g in 0..groups {
                    let mut xr = x0[g * n..][..n].to_vec();
                    if let Some(row) = g.checked_div(st) {
                        let gate = 2.0 / (1.0 + (-inj[g]).exp());
                        for (i, v) in xr.iter_mut().enumerate() {
                            *v += gate * b[row * n + i];
                        }
                    }
                    let inv = rms(&xr, eps);
                    wout.extend((0..n).map(|i| xr[i] * inv * w[(g % 2) * n + i]));
                    wx.extend(xr);
                }
                let what = format!("{name} group_rms_q8 {st}");
                close(&what, &gpu.read_f32(xb, total).unwrap(), &wx, 1e-5);
                let got = gpu.read_f32(out, total).unwrap();
                close(&what, &got, &wout, 1e-4);
                check_q8(&what, &read_q8(&gpu, xq, total), &got);
            }

            let pipe = gpu.zsl_text(&hc_split_q8(), 256).unwrap();
            let (rows, rank, k, scale) = (3usize, 64usize, 5usize, 0.5f32);
            let x = wave(rows * (rank + k), 0.29);
            let xb = put(&mut gpu, &x);
            let lo = put(&mut gpu, &vec![0.0; rows * rank]);
            let inj = put(&mut gpu, &vec![0.0; rows * k]);
            let xq = gpu.buffer(rows * rank * 2).unwrap();
            run(
                &gpu,
                pipe,
                &[xb, lo, inj, xq],
                vec![
                    Scalar::U32(rows as u32),
                    Scalar::U32(rank as u32),
                    Scalar::U32(k as u32),
                    Scalar::F32(scale),
                ],
                [(rows * (rank + k)).div_ceil(256) as u32, 1, 1],
            );
            let row = |r: usize| &x[r * (rank + k)..][..rank + k];
            let wlo: Vec<f32> = (0..rows)
                .flat_map(|r| row(r)[..rank].iter().map(|v| silu(v * scale)))
                .collect();
            let winj: Vec<f32> = (0..rows)
                .flat_map(|r| row(r)[rank..].iter().map(|v| v * scale))
                .collect();
            let got = gpu.read_f32(lo, rows * rank).unwrap();
            let what = format!("{name} hc_split_q8");
            close(&what, &got, &wlo, 1e-5);
            close(&what, &gpu.read_f32(inj, rows * k).unwrap(), &winj, 0.0);
            check_q8(&what, &read_q8(&gpu, xq, rows * rank), &got);
        }
    }
}
