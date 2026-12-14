//! ZSL text for the int8 path: activations quantized to blocks of 32 int8 values, and gemvs that
//! take int8 dot products of them with Q8_0, Q4_K or Q6_K weight rows.
//!
//! The int8 buffer `xq` is bound as words: `n * cols` int8 values, then a `(scale, scale * sum)`
//! f32 pair per block of 32. Weights are bound as words too; every block field read here sits at
//! an even byte offset.

use super::quant::PICK;
use crate::gguf::GgmlType;

/// Weight rows each lane group takes, as `Q8_W` in quant.hip.
pub(super) const WIDE: u32 = 2;

const LOW_NIBBLES: u32 = 0x0F0F_0F0F;

/// Elements in one dot unit of `ty`.
fn unit_elems(ty: GgmlType) -> u32 {
    match ty {
        GgmlType::Q8_0 | GgmlType::Q5_0 => 32,
        _ => 64,
    }
}

/// Quantizes `v`, element `i` of `total`, into `xq` like `q8_store` in quant.hip: each 32 lanes
/// hold one block. Every lane must run it; `live` guards only the stores.
pub(super) fn q8_store(v: &str, i: &str, total: &str, live: &str) -> String {
    let mut s = format!("let qa = abs({v})\n");
    for o in [16, 8, 4, 2, 1] {
        s += &format!("qa = max(qa, subgroup_shuffle_xor(qa, {o}u))\n");
    }
    s += &format!(
        "let qd = qa / 127.0
let qv: i32 = 0
if qd > 0.0 {{
qv = i32(round_even({v} / qd))
}}
let qs = qv
"
    );
    for o in [16, 8, 4, 2, 1] {
        s += &format!("qs = qs + subgroup_shuffle_xor(qs, {o}u)\n");
    }
    s + &format!(
        "let qb = bitcast_u32(qv) & 255u
let qb1 = subgroup_shuffle_xor(qb, 1u)
let qb2 = subgroup_shuffle_xor(qb, 2u)
let qb3 = subgroup_shuffle_xor(qb, 3u)
if {live} && {i} % 4u == 0u {{
xq[{i} / 4u] = qb | (qb1 << 8u) | (qb2 << 16u) | (qb3 << 24u)
}}
if {live} && {i} % 32u == 0u {{
let qt = {total} / 4u + 2u * ({i} / 32u)
xq[qt] = bitcast_u32(qd)
xq[qt + 1u] = bitcast_u32(qd * f32(qs))
}}
"
    )
}

/// `x` rows as int8 blocks in `xq`. Launch: `[x, xq]`, `(n, cols)`, 256 wide, one thread per
/// element.
pub(in crate::gpu) fn quantize_q8() -> String {
    format!(
        "push P {{ n: u32, cols: u32 }}
@workgroup_size(256)
kernel quantize_q8(x: device buffer<f32>, xq: device mut buffer<u32>, p: P, id: global_id) {{
let i = id.x
let total = p.n * p.cols
let live = i < total
let v = x[min(i, total - 1u)]
{}}}
",
        q8_store("v", "i", "total", "live")
    )
}

/// Binds `{name}0..{name}{n - 1}` to the `n` little-endian words from even byte `at` of `w`.
pub(super) fn words(w: &str, at: &str, n: u32, name: &str) -> String {
    let mut s = format!("let {name}_i = ({at}) / 4u\nlet {name}_h = (({at}) & 2u) / 2u\n");
    for k in 0..n {
        s += &format!("let {name}_r{k} = {w}[{name}_i + {k}u]\n");
    }
    s += &format!("let {name}_r{n} = {w}[{name}_i + {}u + {name}_h]\n", n - 1);
    for k in 0..n {
        s += &format!(
            "let {name}{k} = funnel_shr({name}_r{}, {name}_r{k}, {name}_h * 16u)\n",
            k + 1
        );
    }
    s
}

/// Binds `sc` and `mn` to the six-bit scale and min of Q4_K sub-block `j`, from the block's
/// header words `h` (with `{}` for 1..3), which hold the 12 scale bytes.
pub(super) fn k4_scale(h: &str, j: &str, sc: &str, mn: &str) -> String {
    let at = |k: &str| {
        format!(
            "byte(select(({k}) < 4u, {}, select(({k}) < 8u, {}, {})), ({k}) % 4u)",
            h.replace("{}", "1"),
            h.replace("{}", "2"),
            h.replace("{}", "3"),
        )
    };
    format!(
        "let {sc} = select({j} < 4u, {a} & 63u, ({b} & 15u) | (({c} >> 6u) << 4u))
let {mn} = select({j} < 4u, {b} & 63u, ({b} >> 4u) | (({a} >> 6u) << 4u))
",
        a = at(j),
        b = at(&format!("{j} + 4u")),
        c = at(&format!("{j} - 4u")),
    )
}

/// The word among `{name}0..{name}3` that holds byte `i` of their 16.
fn pick16(name: &str, i: &str) -> String {
    format!(
        "select(({i}) < 8u, select(({i}) < 4u, {name}0, {name}1), select(({i}) < 12u, {name}2, {name}3))"
    )
}

/// ZSL that loads dot unit `u` of the weight row at byte `rb` of `w` into locals tagged `t`.
fn unit_load(ty: GgmlType, w: &str, rb: &str, t: &str) -> String {
    match ty {
        GgmlType::Q8_0 => format!(
            "let b{t} = {rb} + u * 34u
let hw{t} = {w}[b{t} / 4u]
let d{t} = f16_lo(select((b{t} & 2u) != 0u, hw{t} >> 16u, hw{t}))
{}",
            words(w, &format!("b{t} + 2u"), 8, &format!("q{t}_"))
        ),
        GgmlType::Q5_0 => {
            let mut s = format!(
                "let b{t} = {rb} + u * 22u
let hw{t} = {w}[b{t} / 4u]
let d{t} = f16_lo(select((b{t} & 2u) != 0u, hw{t} >> 16u, hw{t}))
"
            );
            s += &words(w, &format!("b{t} + 2u"), 1, &format!("h{t}_"));
            s += &words(w, &format!("b{t} + 6u"), 4, &format!("s{t}_"));
            for k in 0..4 {
                for (half, sh, bit) in [(0, 0, 0), (4, 4, 16)] {
                    let bytes: Vec<String> = (0..4)
                        .map(|i| {
                            format!(
                                "((((((s{t}_{k} >> {}u) & 15u) | (((h{t}_0 >> {}u) & 1u) << 4u)) + 240u) & 255u) << {}u)",
                                8 * i + sh,
                                bit + 4 * k + i,
                                8 * i
                            )
                        })
                        .collect();
                    s += &format!("let q{t}_{} = {}\n", k + half, bytes.join(" | "));
                }
            }
            s
        }
        GgmlType::Q4K => {
            let mut s = format!(
                "let b{t} = ({rb} + (u / 4u) * 144u) / 4u
let qq{t} = u % 4u
let h0{t} = {w}[b{t}]
let h1{t} = {w}[b{t} + 1u]
let h2{t} = {w}[b{t} + 2u]
let h3{t} = {w}[b{t} + 3u]
let wi{t} = b{t} + 4u + 8u * qq{t}
"
            );
            for k in 0..8 {
                s += &format!(
                    "let wq{t}_{k} = {w}[wi{t} + {k}u]
let lo{t}_{k} = wq{t}_{k} & {LOW_NIBBLES}u
let hi{t}_{k} = (wq{t}_{k} >> 4u) & {LOW_NIBBLES}u
"
                );
            }
            for (half, j) in [
                ("0", format!("2u * qq{t}")),
                ("1", format!("2u * qq{t} + 1u")),
            ] {
                let jj = format!("j{half}{t}");
                s += &format!("let {jj} = {j}\n");
                s += &k4_scale(
                    &format!("h{{}}{t}"),
                    &jj,
                    &format!("sc{half}{t}"),
                    &format!("mn{half}{t}"),
                );
            }
            s + &format!(
                "let dd{t} = f16_lo(h0{t})
let dm{t} = f16_hi(h0{t})
let a0{t} = dd{t} * f32(sc0{t})
let a1{t} = dd{t} * f32(sc1{t})
let m0{t} = dm{t} * f32(mn0{t})
let m1{t} = dm{t} * f32(mn1{t})
"
            )
        }
        GgmlType::Q6K => {
            let mut s = format!(
                "let b{t} = {rb} + (u / 4u) * 210u
let hh{t} = (u % 4u) / 2u
let l0{t} = (u % 2u) * 16u
"
            );
            s += &words(
                w,
                &format!("b{t} + hh{t} * 64u + l0{t}"),
                4,
                &format!("A{t}_"),
            );
            s += &words(
                w,
                &format!("b{t} + hh{t} * 64u + l0{t} + 32u"),
                4,
                &format!("B{t}_"),
            );
            s += &words(
                w,
                &format!("b{t} + 128u + hh{t} * 32u + l0{t}"),
                4,
                &format!("H{t}_"),
            );
            s += &words(w, &format!("b{t} + 192u"), 4, &format!("S{t}_"));
            s += &format!(
                "let D{t}_ = {w}[(b{t} + 208u) / 4u]
let d{t} = f16_lo(select((b{t} & 2u) != 0u, D{t}_ >> 16u, D{t}_))
let si{t} = hh{t} * 8u + u % 2u
"
            );
            for p in 0..4 {
                let i = format!("si{t} + {}u", 2 * p);
                s += &format!(
                    "let sc{p}{t} = f32(sbyte({}, ({i}) % 4u))\n",
                    pick16(&format!("S{t}_"), &i)
                );
            }
            s
        }
        _ => String::new(),
    }
}

/// ZSL that adds unit `u` of the weights tagged `t` dotted with the int8 row starting at word
/// `xw` of `xq`, whose block scales start at word `xs`, into `acc`. `g` tags its locals.
fn unit_dot(ty: GgmlType, t: &str, xw: &str, xs: &str, acc: &str, g: &str) -> String {
    match ty {
        GgmlType::Q8_0 | GgmlType::Q5_0 => {
            let mut s = format!("let xb{g} = {xw} + u * 8u\nlet s{g}: i32 = 0\n");
            for k in 0..8 {
                s += &format!("s{g} = dot4_i8(q{t}_{k}, xq[xb{g} + {k}u], s{g})\n");
            }
            s + &format!("{acc} = {acc} + d{t} * bitcast_f32(xq[{xs} + 2u * u]) * f32(s{g})\n")
        }
        GgmlType::Q4K => {
            let mut s =
                format!("let xb{g} = {xw} + u * 16u\nlet s0{g}: i32 = 0\nlet s1{g}: i32 = 0\n");
            for k in 0..8 {
                s += &format!(
                    "s0{g} = dot4_i8(lo{t}_{k}, xq[xb{g} + {k}u], s0{g})\ns1{g} = dot4_i8(hi{t}_{k}, xq[xb{g} + {}u], s1{g})\n",
                    k + 8
                );
            }
            s + &format!(
                "let xd{g} = {xs} + 4u * u
{acc} = {acc} + a0{t} * bitcast_f32(xq[xd{g}]) * f32(s0{g}) + a1{t} * bitcast_f32(xq[xd{g} + 2u]) * f32(s1{g}) - (m0{t} * bitcast_f32(xq[xd{g} + 1u]) + m1{t} * bitcast_f32(xq[xd{g} + 3u]))
"
            )
        }
        GgmlType::Q6K => {
            let mut s = format!("let bb{g} = u / 4u\nlet r{g}: f32 = 0.0\n");
            for p in 0..4u32 {
                let half = if p & 1 == 1 { "B" } else { "A" };
                s += &format!(
                    "let j{p}{g} = 4u * hh{t} + {p}u
let xb{p}{g} = {xw} + (bb{g} * 256u + j{p}{g} * 32u + l0{t}) / 4u
let s{p}{g}: i32 = 0
"
                );
                for k in 0..4 {
                    let lo = if p & 2 == 2 {
                        format!("(({half}{t}_{k} >> 4u) & {LOW_NIBBLES}u)")
                    } else {
                        format!("({half}{t}_{k} & {LOW_NIBBLES}u)")
                    };
                    s += &format!(
                        "s{p}{g} = dot4_i8((((({lo} | (((H{t}_{k} >> {sh}u) << 4u) & 808464432u)) | 2155905152u) - 538976288u) ^ 2155905152u), xq[xb{p}{g} + {k}u], s{p}{g})\n",
                        sh = 2 * p
                    );
                }
                s += &format!(
                    "r{g} = r{g} + sc{p}{t} * bitcast_f32(xq[{xs} + 2u * (bb{g} * 8u + j{p}{g})]) * f32(s{p}{g})\n"
                );
            }
            s + &format!("{acc} = {acc} + d{t} * r{g}\n")
        }
        _ => String::new(),
    }
}

/// Shared head of the int8 gemvs: the dot unit count, lanes per weight row (`span`, as
/// `lane_span` in common.hip), rows per lane group, and this lane's place.
pub(super) fn lanes(ty: GgmlType) -> String {
    format!(
        "let units = p.cols / {e}u
let span = select(units >= 32u, 32u, select(units >= 16u, 16u, select(units >= 8u, 8u, 4u)))
let perl = 32u / span
let lane = local_id().x % span
let sub = (local_id().x % 32u) / span
let g = local_id().x / 32u
let stride = (p.cols / {be}u) * {bb}u
",
        e = unit_elems(ty),
        be = ty.block_elems(),
        bb = ty.block_bytes(),
    )
}

/// Dots of `WIDE` weight rows of `w` (byte offsets `rb0`, `rb1`) with `r` int8 rows into
/// `a{w}_{i}`; row `i` starts at word `xw{i}` with scales at word `xs{i}`, and only the first `n`
/// rows count.
pub(super) fn dots(ty: GgmlType, w: &str, r: u32, n: &str) -> String {
    let mut s = String::new();
    for i in 0..r {
        for k in 0..WIDE {
            s += &format!("let a{k}_{i}: f32 = 0.0\n");
        }
    }
    s += "for ut in 0..(units + span - 1u) / span {\nlet u = lane + ut * span\nif u < units {\n";
    for k in 0..WIDE {
        s += &unit_load(ty, w, &format!("rb{k}"), &format!("w{k}"));
    }
    for i in 0..r {
        s += &format!("if {i}u < {n} {{\n");
        for k in 0..WIDE {
            s += &unit_dot(
                ty,
                &format!("w{k}"),
                &format!("xw{i}"),
                &format!("xs{i}"),
                &format!("a{k}_{i}"),
                &format!("_{k}_{i}"),
            );
        }
        s += "}\n";
    }
    s + "}\n}\n"
}

/// Sums `v` over the `span` lanes of its row group, left in each; every lane must run it.
pub(super) fn span_sum(v: &str) -> String {
    [16, 8, 4, 2, 1]
        .map(|o| {
            format!("let {v}_{o} = subgroup_shuffle_xor({v}, {o}u)\n{v} = select({o}u < span, {v} + {v}_{o}, {v})\n")
        })
        .concat()
}

/// `y[i][row] = w row . xq row i` over int8 rows from `quantize_q8`, as `gemv_q8_{r}_{type}`.
/// Launch: `[w0, w1, w2, xq, y0, y1, y2]`, `(r0, r1, r2, n, cols)`, 256 wide, a workgroup per
/// `16 * (32 / span)` rows of each matrix in turn.
pub(in crate::gpu) fn gemv_q8(ty: GgmlType, r: u32) -> String {
    let mut s = format!(
        "push P {{ r0: u32, r1: u32, r2: u32, n: u32, cols: u32 }}
@workgroup_size(256)
kernel gemv_q8(w0: device buffer<u32>, w1: device buffer<u32>, w2: device buffer<u32>, xq: device buffer<u32>, y0: device mut buffer<f32>, y1: device mut buffer<f32>, y2: device mut buffer<f32>, p: P) {{
{lanes}let per = 8u * {WIDE}u * perl
let b0 = (p.r0 + per - 1u) / per
let b1 = (p.r1 + per - 1u) / per
let blk = group_id().x
let n = p.n
let tw = n * p.cols / 4u
",
        lanes = lanes(ty),
    );
    for i in 0..r {
        s += &format!(
            "let xw{i} = min({i}u, n - 1u) * (p.cols / 4u)\nlet xs{i} = tw + 2u * min({i}u, n - 1u) * (p.cols / 32u)\n"
        );
    }
    for (w, y, rows, first, test) in PICK {
        s += &format!(
            "if {test} {{\nlet row0 = (((blk - ({first})) * 8u + g) * perl + sub) * {WIDE}u\n"
        );
        for k in 0..WIDE {
            s += &format!("let rb{k} = min(row0 + {k}u, {rows} - 1u) * stride\n");
        }
        s += &dots(ty, w, r, "n");
        for i in 0..r {
            for k in 0..WIDE {
                s += &span_sum(&format!("a{k}_{i}"));
                s += &format!(
                    "if lane == 0u && row0 + {k}u < {rows} && {i}u < n {{\n{y}[{i}u * {rows} + row0 + {k}u] = a{k}_{i}\n}}\n"
                );
            }
        }
        s += "}\n";
    }
    s + "}\n"
}

#[cfg(test)]
pub(super) mod tests {
    use zengpu::hal::Scalar;

    use super::{gemv_q8, quantize_q8};
    use crate::gguf::GgmlType;
    use crate::gpu::kernels::quant::tests::blocks;
    use crate::gpu::plan::{Gpu, Op};
    use crate::gpu::test_backends;
    use crate::quant::dequantize;

    /// `x` rows quantized like `q8_store`: int8 values, then each block's scale and scale * sum.
    pub(in crate::gpu) fn q8_ref(x: &[f32]) -> (Vec<i8>, Vec<(f32, f32)>) {
        let mut q = Vec::with_capacity(x.len());
        let mut scales = Vec::new();
        for b in x.chunks(32) {
            let d = b.iter().fold(0f32, |a, v| a.max(v.abs())) / 127.0;
            let qs: Vec<i32> = b
                .iter()
                .map(|v| {
                    if d > 0.0 {
                        (v / d).round_ties_even() as i32
                    } else {
                        0
                    }
                })
                .collect();
            scales.push((d, d * qs.iter().sum::<i32>() as f32));
            q.extend(qs.iter().map(|&v| v as i8));
        }
        (q, scales)
    }

    /// Checks GPU `xq` bytes against [`q8_ref`]: each value within one step, the scales close and
    /// each sum exact for the GPU's own values. Returns the GPU's values dequantized.
    pub(in crate::gpu) fn check_q8(what: &str, got: &[u8], x: &[f32]) -> Vec<f32> {
        let (q, scales) = q8_ref(x);
        let (vals, tail) = got.split_at(x.len());
        let mut out = Vec::with_capacity(x.len());
        for (b, ((qb, gb), &(d, _))) in q.chunks(32).zip(vals.chunks(32)).zip(&scales).enumerate() {
            let f = |k: usize| f32::from_le_bytes(tail[8 * b + 4 * k..][..4].try_into().unwrap());
            let (gd, gs) = (f(0), f(1));
            assert!(
                (gd - d).abs() <= 1e-6 * d.abs(),
                "{what} block {b} scale: {gd} vs {d}"
            );
            let sum: i32 = gb.iter().map(|&v| v as i8 as i32).sum();
            assert_eq!(gs, gd * sum as f32, "{what} block {b} sum");
            for (i, (&w, &g)) in qb.iter().zip(gb).enumerate() {
                assert!(
                    (w as i32 - g as i8 as i32).abs() <= 1,
                    "{what} [{}]",
                    b * 32 + i
                );
                out.push(g as i8 as f32 * gd);
            }
        }
        out
    }

    #[test]
    fn zsl_int8_gemv_matches_cpu_on_every_backend() {
        let (devices, _lock) = test_backends();
        let rows = 70usize;
        for device in devices {
            let name = format!("{:?}", device.backend());
            let mut gpu = Gpu::new(device);
            let quant = gpu.zsl_text(&quantize_q8(), 256).unwrap();
            for (cols, n) in [(512usize, 16usize), (2304, 3), (256, 1)] {
                let x: Vec<f32> = (0..n * cols).map(|i| ((i as f32) * 0.37).sin()).collect();
                let bytes: Vec<u8> = x.iter().flat_map(|f| f.to_le_bytes()).collect();
                let xb = gpu.buffer(bytes.len()).unwrap();
                gpu.device.write_buffer(xb, 0, &bytes).unwrap();
                let xq = gpu.buffer(n * cols + n * cols / 32 * 8).unwrap();
                let yb = gpu.buffer(n * rows * 4).unwrap();
                gpu.submit(&[Op::Launch {
                    pipeline: quant,
                    buffers: vec![xb.index(), xq.index()],
                    scalars: vec![Scalar::U32(n as u32), Scalar::U32(cols as u32)],
                    grid: [((n * cols) as u32).div_ceil(256), 1, 1],
                }])
                .unwrap();
                let got = gpu
                    .device
                    .read_buffer(xq, 0, (n * cols + n * cols / 32 * 8) as u64)
                    .unwrap();
                let xd = check_q8(&format!("{name} quantize {cols}"), &got, &x);
                for (seed, ty) in [GgmlType::Q8_0, GgmlType::Q5_0, GgmlType::Q4K, GgmlType::Q6K]
                    .into_iter()
                    .enumerate()
                {
                    if cols % ty.block_elems() as usize != 0 {
                        continue;
                    }
                    let raw = blocks(ty, rows * cols / ty.block_elems() as usize, seed as u32 + 7);
                    let mut w = vec![0f32; rows * cols];
                    dequantize(ty, &raw, &mut w).unwrap();
                    let wb = gpu.buffer(raw.len()).unwrap();
                    gpu.device.write_buffer(wb, 0, &raw).unwrap();
                    for r in [1u32, 2, 4, 8, 16].into_iter().filter(|&r| r as usize >= n) {
                        let src = gemv_q8(ty, r);
                        let pipe = gpu
                            .zsl_text(&src, 256)
                            .unwrap_or_else(|e| panic!("{name} {ty:?} gemv_q8 {r}: {e}"));
                        let span = match cols / super::unit_elems(ty) as usize {
                            32.. => 32,
                            16.. => 16,
                            8.. => 8,
                            _ => 4,
                        };
                        let per = 16 * 32 / span;
                        gpu.submit(&[Op::Launch {
                            pipeline: pipe,
                            buffers: vec![
                                wb.index(),
                                wb.index(),
                                wb.index(),
                                xq.index(),
                                yb.index(),
                                yb.index(),
                                yb.index(),
                            ],
                            scalars: [rows as u32, 0, 0, n as u32, cols as u32]
                                .map(Scalar::U32)
                                .to_vec(),
                            grid: [(rows as u32).div_ceil(per), 1, 1],
                        }])
                        .unwrap();
                        let got = gpu.read_f32(yb, n * rows).unwrap();
                        for i in 0..n {
                            for (row, wr) in w.chunks(cols).enumerate() {
                                let xr = &xd[i * cols..][..cols];
                                let want: f32 = wr.iter().zip(xr).map(|(a, b)| a * b).sum();
                                let mag: f32 = wr.iter().zip(xr).map(|(a, b)| (a * b).abs()).sum();
                                let g = got[i * rows + row];
                                assert!(
                                    (g - want).abs() <= 1e-4 * mag + 1e-6,
                                    "{name} {ty:?} r{r} cols {cols} [{i}][{row}]: {g} vs {want}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
