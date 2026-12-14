//! ZSL text for the quantized matmuls, one kernel per weight type. Lowered at runtime for the
//! device that runs it.

use crate::gguf::GgmlType;

/// Nibble `hi` (0 low, 1 high) of byte `v`.
fn nib(v: &str, hi: &str) -> String {
    format!("((({v}) >> (4u * ({hi}))) & 15u)")
}

/// The IQ4 code book entry for nibble `n`, as a select tree on its bits.
fn iq4(n: &str) -> String {
    const BOOK: [i32; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ];
    fn tree(n: &str, lo: usize, width: usize) -> String {
        if width == 1 {
            return format!("{:.1}", BOOK[lo] as f32);
        }
        let half = width / 2;
        format!(
            "select((({n}) & {bit}u) != 0u, {hi}, {lo})",
            bit = half,
            hi = tree(n, lo + half, half),
            lo = tree(n, lo, half),
        )
    }
    tree(n, 0, 16)
}

/// Q4_K/Q5_K six-bit scale (`min` false) or min of sub-block `j`, from the 12 scale bytes at `q`.
fn k4(q: &str, min: bool) -> String {
    let (low, high) = if min {
        (
            format!("(w[{q} + 4u + j % 4u] & 63u)"),
            format!("((w[{q} + 4u + j] >> 4u) | ((w[{q} + j] >> 6u) << 4u))"),
        )
    } else {
        (
            format!("(w[{q} + j] & 63u)"),
            format!("((w[{q} + 4u + j] & 15u) | ((w[{q} + j % 4u] >> 6u) << 4u))"),
        )
    };
    format!("select(j >= 4u, {high}, {low})")
}

/// ZSL that sets up chunk `c` (32 weights) of the row at byte `rb` of `w`, then the expression for
/// its weight `l`.
fn chunk(ty: GgmlType) -> (String, String) {
    let half = |at: &str| format!("f16_lo(w[{at}] | (w[{at} + 1u] << 8u))");
    match ty {
        GgmlType::Q8_0 => (
            format!("let b = rb + c * 34u\nlet d = {}", half("b")),
            "d * f32(sbyte(w[b + 2u + l], 0u))".into(),
        ),
        GgmlType::Q5_0 => (
            format!(
                "let b = rb + c * 22u\nlet d = {}\nlet qh = w[b + 2u] | (w[b + 3u] << 8u) | (w[b + 4u] << 16u) | (w[b + 5u] << 24u)",
                half("b")
            ),
            format!(
                "d * f32(i32({} | (((qh >> l) & 1u) << 4u)) - 16)",
                nib("w[b + 6u + l % 16u]", "l / 16u")
            ),
        ),
        GgmlType::Iq4Nl => (
            format!("let b = rb + c * 18u\nlet d = {}", half("b")),
            format!("d * {}", iq4(&nib("w[b + 2u + l % 16u]", "l / 16u"))),
        ),
        GgmlType::Q4K | GgmlType::Q5K => {
            let size = if ty == GgmlType::Q4K { 144 } else { 176 };
            let setup = format!(
                "let b = rb + (c / 8u) * {size}u
let j = c % 8u
let a = {d} * f32({sc})
let o = {dmin} * f32({m})",
                d = half("b"),
                dmin = half("b + 2u"),
                sc = k4("b + 4u", false),
                m = k4("b + 4u", true),
            );
            let elem = if ty == GgmlType::Q4K {
                format!(
                    "a * f32({}) - o",
                    nib("w[b + 16u + 32u * (j / 2u) + l]", "j % 2u")
                )
            } else {
                format!(
                    "a * f32({} + 16u * ((w[b + 16u + l] >> j) & 1u)) - o",
                    nib("w[b + 48u + 32u * (j / 2u) + l]", "j % 2u")
                )
            };
            (setup, elem)
        }
        GgmlType::Q6K => (
            format!(
                "let b = rb + (c / 8u) * 210u
let j = c % 8u
let d = {}
let part = j % 4u
let ql = b + (j / 4u) * 64u + (part % 2u) * 32u
let qh = b + 128u + (j / 4u) * 32u
let sc = b + 192u + (j / 4u) * 8u + 2u * part",
                half("b + 208u")
            ),
            format!(
                "d * f32(sbyte(w[sc + l / 16u], 0u)) * f32(i32({} | (((w[qh + l] >> (2u * part)) & 3u) << 4u)) - 32)",
                nib("w[ql + l]", "part / 2u")
            ),
        ),
        GgmlType::Iq4Xs => (
            format!(
                "let b = rb + (c / 8u) * 136u
let j = c % 8u
let sh = w[b + 2u] | (w[b + 3u] << 8u)
let ls = {} | (((sh >> (2u * j)) & 3u) << 4u)
let dl = {} * f32(i32(ls) - 32)",
                nib("w[b + 4u + j / 2u]", "j % 2u"),
                half("b")
            ),
            format!(
                "dl * {}",
                iq4(&nib("w[b + 8u + j * 16u + l % 16u]", "l / 16u"))
            ),
        ),
        _ => (String::new(), "0.0".into()),
    }
}

/// Row bytes of `ty` for `chunks` chunks of 32 weights, as ZSL.
fn row_bytes(ty: GgmlType, chunks: &str) -> String {
    let per = ty.block_elems() / 32;
    format!("({chunks} / {per}u) * {}u", ty.block_bytes())
}

/// `{w}`, `{y}`, `{rows}` and the first block of each of the three matrices a launch walks.
pub(super) const PICK: [(&str, &str, &str, &str, &str); 3] = [
    ("w0", "y0", "p.r0", "0u", "blk < b0"),
    ("w1", "y1", "p.r1", "b0", "blk >= b0 && blk < b0 + b1"),
    ("w2", "y2", "p.r2", "b0 + b1", "blk >= b0 + b1"),
];

const PICK_PARAMS: &str = "w0: device buffer<u8>, w1: device buffer<u8>, w2: device buffer<u8>, x: device buffer<f32>, y0: device mut buffer<f32>, y1: device mut buffer<f32>, y2: device mut buffer<f32>";

/// Chunk `c` of the row at byte `rb` of buffer `w`, decoded into `out(l, v)` for each of its
/// 32 weights, in its own scope.
fn decode(ty: GgmlType, w: &str, rb: &str, c: &str, guard: &str, out: &str) -> String {
    let (setup, elem) = chunk(ty);
    let setup = setup
        .replace("w[", &format!("{w}["))
        .replace("rb", &format!("({rb})"))
        .replace(" c ", &format!(" ({c}) "))
        .replace(" c\n", &format!(" ({c})\n"))
        .replace("(c ", &format!("(({c}) "));
    let elem = elem.replace("w[", &format!("{w}["));
    format!(
        "if {guard} {{
{setup}
for l in 0..32 {{
let v = {elem}
{out}
}}
}}"
    )
}

/// Sum of `v` over each 32-lane group, left in every lane. Lanes past the last row must still run
/// it, so no lane in a group is ever inactive.
fn lane_sum(v: &str) -> String {
    [16, 8, 4, 2, 1]
        .map(|o| format!("{v} = {v} + subgroup_shuffle_xor({v}, {o}u)\n"))
        .concat()
}

/// `y[i][row] = w row . x row i` for the `n` (at most `r`) rows of `x`. Each 32-lane group takes
/// `wide` weight rows, so a workgroup of 256 takes `8 * wide`. Without `take_n` the push block has
/// no `n` and `x` is one row.
pub(in crate::gpu) fn matvec(ty: GgmlType, r: u32, wide: u32, take_n: bool) -> String {
    let stride = row_bytes(ty, "chunks");
    let per = 8 * wide;
    let mut s = format!(
        "push P {{ r0: u32, r1: u32, r2: u32, {n}cols: u32 }}
@workgroup_size(256)
kernel matvec({PICK_PARAMS}, p: P) {{
let lane = local_id().x % 32u
let g = local_id().x / 32u
let b0 = (p.r0 + {m}u) / {per}u
let b1 = (p.r1 + {m}u) / {per}u
let blk = group_id().x
let chunks = p.cols / 32u
let span = (chunks + 31u) / 32u
let n = {nv}
",
        n = if take_n { "n: u32, " } else { "" },
        nv = if take_n { "p.n" } else { "1u" },
        m = per - 1,
    );
    for (w, y, rows, first, test) in PICK {
        s += &format!("if {test} {{\nlet row0 = (blk - ({first})) * {per}u + g * {wide}u\n");
        for k in 0..wide {
            s += &format!(
                "let live{k} = row0 + {k}u < {rows}\nlet rb{k} = select(live{k}, row0 + {k}u, 0u) * {stride}\n"
            );
        }
        for i in 0..r {
            s += &format!("let x{i} = min({i}u, n - 1u) * p.cols\n");
            for k in 0..wide {
                s += &format!("let a{k}_{i}: f32 = 0.0\n");
            }
        }
        s += "for q in 0..span {\nlet c = lane + q * 32u\n";
        for k in 0..wide {
            let out: String = (0..r)
                .map(|i| format!("a{k}_{i} = a{k}_{i} + v * x[x{i} + c * 32u + l]\n"))
                .collect();
            s += &decode(
                ty,
                w,
                &format!("rb{k}"),
                "c",
                &format!("c < chunks && live{k}"),
                &out,
            );
            s += "\n";
        }
        s += "}\n";
        for i in 0..r {
            for k in 0..wide {
                s += &lane_sum(&format!("a{k}_{i}"));
                s += &format!(
                    "if lane == 0u && live{k} && {i}u < n {{\n{y}[{i}u * {rows} + row0 + {k}u] = a{k}_{i}\n}}\n"
                );
            }
        }
        s += "}\n";
    }
    s + "}\n"
}

/// `y[row] = w row . (silu(gate) * up)`, one row per 32 lanes.
pub(in crate::gpu) fn gemv_silu(ty: GgmlType) -> String {
    let stride = row_bytes(ty, "chunks");
    let out = "let gv = gate[c * 32u + l]\nsum = sum + v * (gv / (1.0 + fast_exp(0.0 - gv)) * up[c * 32u + l])";
    format!(
        "push P {{ rows: u32, cols: u32 }}
@workgroup_size(256)
kernel gemv_silu(w: device buffer<u8>, gate: device buffer<f32>, up: device buffer<f32>, y: device mut buffer<f32>, p: P) {{
let lane = local_id().x % 32u
let row = group_id().x * 8u + local_id().x / 32u
let live = row < p.rows
let chunks = p.cols / 32u
let rb = select(live, row, 0u) * {stride}
let sum: f32 = 0.0
let span = (chunks + 31u) / 32u
for q in 0..span {{
let c = lane + q * 32u
{body}
}}
{reduce}if live && lane == 0u {{
y[row] = sum
}}
}}
",
        body = decode(ty, "w", "rb", "c", "live && c < chunks", out),
        reduce = lane_sum("sum"),
    )
}

/// Row `ids[i]` of `w`, decoded, into row `i` of `out`; one thread per chunk of 32.
pub(in crate::gpu) fn embed(ty: GgmlType) -> String {
    let stride = row_bytes(ty, "per");
    format!(
        "push P {{ n: u32, hidden: u32 }}
@workgroup_size(256)
kernel embed(w: device buffer<u8>, ids: device buffer<u32>, out: device mut buffer<f32>, p: P, id: global_id) {{
let i = id.x
let per = p.hidden / 32u
let row = i / per
let c = i % per
let rb = ids[select(i < p.n * per, row, 0u)] * {stride}
{body}
}}
",
        body = decode(
            ty,
            "w",
            "rb",
            "c",
            "i < p.n * per",
            "out[row * p.hidden + c * 32u + l] = v"
        ),
    )
}

/// Tiled gemm for many rows of `x`: a workgroup of 256 takes 64 weight rows by 64 rows of `x`, each
/// thread four by four, stepping through `cols` 32 at a time with both tiles in shared memory.
pub(in crate::gpu) fn gemm(ty: GgmlType) -> String {
    let stride = row_bytes(ty, "chunks");
    let mut s = format!(
        "push P {{ r0: u32, r1: u32, r2: u32, n: u32, cols: u32 }}
@workgroup_size(256)
kernel gemm({PICK_PARAMS}, p: P) {{
shared ws: array<f32, 2112>
shared xs: array<f32, 2112>
let t = local_id().x
let tx = t % 16u
let ty = t / 16u
let lr = t / 4u
let l0 = (t % 4u) * 8u
let b0 = (p.r0 + 63u) / 64u
let b1 = (p.r1 + 63u) / 64u
let blk = group_id().x
let m0 = group_id().y * 64u
let chunks = p.cols / 32u
"
    );
    for (w, y, rows, first, test) in PICK {
        s += &format!(
            "if {test} {{
let o0 = (blk - ({first})) * 64u
let wl = o0 + lr < {rows}
let rb = select(wl, o0 + lr, 0u) * {stride}
let xl = m0 + lr < p.n
let xr = select(xl, m0 + lr, 0u) * p.cols
"
        );
        for i in 0..4 {
            for j in 0..4 {
                s += &format!("let a{i}{j}: f32 = 0.0\n");
            }
        }
        s += "for c in 0..chunks {\n";
        s += "for e in 0..8 {\nws[(l0 + e) * 66u + lr] = 0.0\nxs[(l0 + e) * 66u + lr] = select(xl, x[xr + c * 32u + l0 + e], 0.0)\n}\n";
        s += &decode(
            ty,
            w,
            "rb",
            "c",
            "wl",
            "if l >= l0 && l < l0 + 8u {\nws[l * 66u + lr] = v\n}",
        );
        s += "\nbarrier()\nfor k in 0..32 {\n";
        for i in 0..4 {
            s += &format!("let x{i} = xs[k * 66u + ty * 4u + {i}u]\n");
            s += &format!("let w{i} = ws[k * 66u + tx + {}u]\n", 16 * i);
        }
        for i in 0..4 {
            for j in 0..4 {
                s += &format!("a{i}{j} = a{i}{j} + x{i} * w{j}\n");
            }
        }
        s += "}\nbarrier()\n}\n";
        for i in 0..4 {
            for j in 0..4 {
                s += &format!(
                    "if m0 + ty * 4u + {i}u < p.n && o0 + tx + {o}u < {rows} {{\n{y}[(m0 + ty * 4u + {i}u) * {rows} + o0 + tx + {o}u] = a{i}{j}\n}}\n",
                    o = 16 * j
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

    use super::{embed, gemm, gemv_silu, matvec};
    use crate::gguf::GgmlType;
    use crate::gpu::plan::{Gpu, Op, QUANTS};
    use crate::gpu::test_backends;
    use crate::quant::dequantize;

    /// Random blocks of `ty` with every f16 scale small and finite.
    pub(in crate::gpu) fn blocks(ty: GgmlType, count: usize, seed: u32) -> Vec<u8> {
        let mut s = seed.wrapping_mul(2654435761) | 1;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        let size = ty.block_bytes() as usize;
        let mut out: Vec<u8> = (0..count * size).map(|_| next() as u8).collect();
        let halves: &[usize] = match ty {
            GgmlType::Q4K | GgmlType::Q5K => &[0, 2],
            GgmlType::Q6K => &[208],
            _ => &[0],
        };
        for b in out.chunks_mut(size) {
            for &at in halves {
                let h = 0x2000u16 | (next() as u16 & 0x83ff);
                b[at..at + 2].copy_from_slice(&h.to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn zsl_matmuls_match_cpu_dequant_on_every_backend() {
        let (devices, _lock) = test_backends();
        let (rows, cols, n) = (70usize, 512usize, 37usize);
        let x: Vec<f32> = (0..n * cols).map(|i| ((i as f32) * 0.37).sin()).collect();
        let up: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.11).cos()).collect();
        let ids: Vec<u32> = vec![5, 0, 69, 33];
        let bytes = |v: &[f32]| v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>();
        for device in devices {
            let name = format!("{:?}", device.backend());
            let mut gpu = Gpu::new(device);
            let upload = |gpu: &mut Gpu, data: &[u8]| {
                let b = gpu.buffer(data.len()).unwrap();
                gpu.device.write_buffer(b, 0, data).unwrap();
                b
            };
            let xb = upload(&mut gpu, &bytes(&x));
            let ub = upload(&mut gpu, &bytes(&up));
            let ib = upload(
                &mut gpu,
                &ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
            );
            let yb = gpu.buffer(n * rows * 4).unwrap();
            let spare = gpu.buffer(n * rows * 4).unwrap();
            for (seed, (ty, tname)) in QUANTS.into_iter().enumerate() {
                let raw = blocks(ty, rows * cols / ty.block_elems() as usize, seed as u32 + 1);
                let mut w = vec![0f32; rows * cols];
                dequantize(ty, &raw, &mut w).unwrap();
                let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
                let wb = upload(&mut gpu, &raw);
                let check = |gpu: &mut Gpu,
                             what: &str,
                             src: String,
                             bufs: Vec<u32>,
                             sc: Vec<u32>,
                             grid: [u32; 3],
                             want: Vec<f32>| {
                    let pipe = gpu
                        .zsl_text(&src, 256)
                        .unwrap_or_else(|e| panic!("{name} {tname} {what}: {e}"));
                    gpu.submit(&[Op::Launch {
                        pipeline: pipe,
                        buffers: bufs,
                        scalars: sc.into_iter().map(Scalar::U32).collect(),
                        grid,
                    }])
                    .unwrap();
                    let got = gpu.read_f32(yb, want.len()).unwrap();
                    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                        assert!(
                            (g - w).abs() <= 1e-3 * w.abs().max(1.0),
                            "{name} {tname} {what} [{i}]: {g} vs {w}"
                        );
                    }
                };
                let pick = vec![
                    wb.index(),
                    wb.index(),
                    wb.index(),
                    xb.index(),
                    spare.index(),
                    spare.index(),
                    yb.index(),
                ];
                let rows_of = |m: usize| -> Vec<f32> {
                    (0..m)
                        .flat_map(|i| w.chunks(cols).map(move |r| (i, r)))
                        .map(|(i, r)| dot(r, &x[i * cols..][..cols]))
                        .collect()
                };
                let r = rows as u32;
                check(
                    &mut gpu,
                    "gemv",
                    matvec(ty, 1, 1, false),
                    pick.clone(),
                    vec![r, r, r, cols as u32],
                    [3 * r.div_ceil(8), 1, 1],
                    rows_of(1),
                );
                check(
                    &mut gpu,
                    "rows",
                    matvec(ty, 4, 4, true),
                    pick.clone(),
                    vec![r, r, r, 3, cols as u32],
                    [3 * r.div_ceil(32), 1, 1],
                    rows_of(3),
                );
                check(
                    &mut gpu,
                    "gemm",
                    gemm(ty),
                    pick.clone(),
                    vec![r, r, r, n as u32, cols as u32],
                    [3 * r.div_ceil(64), (n as u32).div_ceil(64), 1],
                    rows_of(n),
                );
                let act: Vec<f32> = x[..cols]
                    .iter()
                    .zip(&up)
                    .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
                    .collect();
                check(
                    &mut gpu,
                    "silu",
                    gemv_silu(ty),
                    vec![wb.index(), xb.index(), ub.index(), yb.index()],
                    vec![r, cols as u32],
                    [r.div_ceil(8), 1, 1],
                    w.chunks(cols).map(|row| dot(row, &act)).collect(),
                );
                let want: Vec<f32> = ids
                    .iter()
                    .flat_map(|&i| w[i as usize * cols..][..cols].to_vec())
                    .collect();
                check(
                    &mut gpu,
                    "embed",
                    embed(ty),
                    vec![wb.index(), ib.index(), yb.index()],
                    vec![ids.len() as u32, cols as u32],
                    [((ids.len() * cols / 32) as u32).div_ceil(256), 1, 1],
                    want,
                );
            }
        }
    }
}
