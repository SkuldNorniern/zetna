use zengpu::shader::{ZslShader, zsl};

use super::int8::{WIDE, dots, k4_scale, lanes, q8_store, span_sum, words};
use crate::gguf::GgmlType;

/// Adds the shared expert output scaled by the sigmoid of its gate's dot
/// product with the normed row.
pub(in crate::gpu) const SHARED_GATE: ZslShader = zsl!(
    push P { n: u32 }
    @workgroup_size(256)
    kernel shared_gate(out: device mut buffer<f32>, sh: device buffer<f32>, x: device buffer<f32>, w: device buffer<f32>, p: P) {
        let lx = local_id().x
        let base = group_id().x * p.n
        let s: f32 = 0.0
        for j in 0..(p.n + 255) / 256 {
            let i = lx + j * 256
            if i < p.n {
                s = s + x[base + i] * w[i]
            }
        }
        let total = workgroup_reduce_add(s)
        let g = 1.0 / (1.0 + exp(0.0 - total))
        for j in 0..(p.n + 255) / 256 {
            let i = lx + j * 256
            if i < p.n {
                out[base + i] = out[base + i] + g * sh[base + i]
            }
        }
    }
);

/// Counts the pairs routed to each expert into `count[0..experts]`.
pub(in crate::gpu) const MOE_COUNT: ZslShader = zsl!(
    push P { pairs: u32 }
    @workgroup_size(256)
    kernel moe_count(ids: device buffer<u32>, count: device mut buffer<u32>, p: P, id: global_id) {
        let i = id.x
        if i < p.pairs {
            atomic_add(count, ids[i], 1u)
        }
    }
);

/// One workgroup: each expert's first sorted slot into `start`, the total
/// after them, the count of experts with pairs and then those experts; zeroes
/// `count` and the placing counters after it for the next pass.
pub(in crate::gpu) const MOE_SCAN: ZslShader = zsl!(
    push P { experts: u32 }
    @workgroup_size(1024)
    kernel moe_scan(count: device mut buffer<u32>, start: device mut buffer<u32>, p: P) {
        shared tot: array<u32, 64>
        shared act: array<u32, 64>
        let t = local_id().x
        let c: u32 = 0u
        if t < p.experts {
            c = count[t]
            count[t] = 0u
            count[p.experts + t] = 0u
        }
        let a: u32 = 0u
        if c > 0u {
            a = 1u
        }
        let ex = subgroup_scan_exclusive_add(c)
        let ax = subgroup_scan_exclusive_add(a)
        let sg = subgroup_id()
        if subgroup_local_id() == subgroup_size() - 1u {
            tot[sg] = ex + c
            act[sg] = ax + a
        }
        barrier()
        let base: u32 = 0u
        let abase: u32 = 0u
        for j in 0..sg {
            base = base + tot[j]
            abase = abase + act[j]
        }
        if t < p.experts {
            start[t] = base + ex
            if a > 0u {
                start[p.experts + 2u + abase + ax] = t
            }
            if t == p.experts - 1u {
                start[p.experts] = base + ex + c
                start[p.experts + 1u] = abase + ax + a
            }
        }
    }
);

/// Each pair's slot in its expert's run: `order[slot]` is the pair and
/// `pos[pair]` the slot.
pub(in crate::gpu) const MOE_PLACE: ZslShader = zsl!(
    push P { pairs: u32, experts: u32 }
    @workgroup_size(256)
    kernel moe_place(ids: device buffer<u32>, start: device buffer<u32>, count: device mut buffer<u32>, order: device mut buffer<u32>, pos: device mut buffer<u32>, p: P, id: global_id) {
        let i = id.x
        if i < p.pairs {
            let e = ids[i]
            let slot = atomic_add(count, p.experts + e, 1u)
            let s = start[e] + slot
            order[s] = i
            pos[i] = s
        }
    }
);

/// Router logits, a 32-lane group per expert and `group_id().y` the row, as `moe_logits`.
/// Launch: `[x, router, logits]`, `(h, experts)`, 256 wide, grid `[experts / 8, n]`.
pub(in crate::gpu) const MOE_LOGITS: ZslShader = zsl!(
    push P { h: u32, experts: u32 }
    @workgroup_size(256)
    kernel moe_logits(x: device buffer<f32>, router: device buffer<f32>, logits: device mut buffer<f32>, p: P) {
        let lane = local_id().x % 32u
        let ex = group_id().x * 8u + local_id().x / 32u
        let row = group_id().y
        let live = ex < p.experts
        let xr = row * p.h
        let wr = select(live, ex, 0u) * p.h
        let s: f32 = 0.0
        if p.h % 4u == 0u {
            let quads = p.h / 4u
            for j in 0..(quads + 31u) / 32u {
                let i = lane + j * 32u
                if i < quads {
                    let a = wr + 4u * i
                    let b = xr + 4u * i
                    s = s + (router[a] * x[b] + router[a + 1u] * x[b + 1u] + router[a + 2u] * x[b + 2u] + router[a + 3u] * x[b + 3u])
                }
            }
        } else {
            for j in 0..(p.h + 31u) / 32u {
                let i = lane + j * 32u
                if i < p.h {
                    s = s + router[wr + i] * x[xr + i]
                }
            }
        }
        s = s + subgroup_shuffle_xor(s, 16u)
        s = s + subgroup_shuffle_xor(s, 8u)
        s = s + subgroup_shuffle_xor(s, 4u)
        s = s + subgroup_shuffle_xor(s, 2u)
        s = s + subgroup_shuffle_xor(s, 1u)
        if lane == 0u && live {
            logits[row * p.experts + ex] = s
        }
    }
);

/// The larger of `(v, vi)` and its xor partner at `off`, the lower index on ties.
fn top_step(off: u32) -> String {
    format!(
        "let ov{off} = subgroup_shuffle_xor(v, {off}u)
let oi{off} = subgroup_shuffle_xor(vi, {off}u)
if ov{off} > v || (ov{off} == v && oi{off} < vi) {{
v = ov{off}
vi = oi{off}
}}
"
    )
}

/// Softmax over each row's router logits, then the `k` (at most 16) largest in order with their
/// weights renormalized over the picks, as `moe_route`. Launch: `[logits, ids, wts]`,
/// `(k, experts)`, `width` wide (experts rounded up to 32, at most 1024), a workgroup per row.
pub(in crate::gpu) fn moe_route(width: u32) -> String {
    let waves = width / 32;
    let tsum: String = [16, 8, 4, 2, 1]
        .map(|o| format!("t = t + subgroup_shuffle_xor(t, {o}u)\n"))
        .concat();
    let top: String = [16, 8, 4, 2, 1].map(top_step).concat();
    format!(
        "push P {{ k: u32, experts: u32 }}
@workgroup_size({width})
kernel moe_route(logits: device buffer<f32>, ids: device mut buffer<u32>, wts: device mut buffer<f32>, p: P) {{
shared wv: array<f32, 32>
shared wi: array<u32, 32>
let e = local_id().x
let lane = e % 32u
let wave = e / 32u
let row = group_id().x
let real = e < p.experts
let s = select(real, logits[row * p.experts + min(e, p.experts - 1u)], bitcast_f32(4286578688u))
let m = s
m = max(m, subgroup_shuffle_xor(m, 16u))
m = max(m, subgroup_shuffle_xor(m, 8u))
m = max(m, subgroup_shuffle_xor(m, 4u))
m = max(m, subgroup_shuffle_xor(m, 2u))
m = max(m, subgroup_shuffle_xor(m, 1u))
if lane == 0u {{
wv[wave] = m
}}
barrier()
let mx = wv[0u]
for w in 0..{waves} {{
mx = max(mx, wv[w])
}}
barrier()
let ex = select(real, fast_exp(s - mx), 0.0)
let t = ex
{tsum}if lane == 0u {{
wv[wave] = t
}}
barrier()
let sum: f32 = 0.0
for w in 0..{waves} {{
sum = sum + wv[w]
}}
let pr = select(real, ex / sum, -2.0)
barrier()
let taken = 0u
let vals: array<f32, 16>
let picks: array<u32, 16>
for j in 0..p.k {{
let v = select(taken != 0u, -1.0, pr)
let vi = e
{top}if lane == 0u {{
wv[wave] = v
wi[wave] = vi
}}
barrier()
let bv = wv[0u]
let bi = wi[0u]
for w in 0..{waves} {{
let cv = wv[w]
let ci = wi[w]
if cv > bv || (cv == bv && ci < bi) {{
bv = cv
bi = ci
}}
}}
vals[j] = bv
picks[j] = bi
if e == bi {{
taken = 1u
}}
barrier()
}}
if e == 0u {{
let total: f32 = 0.0
for j in 0..p.k {{
total = total + vals[j]
}}
for j in 0..p.k {{
ids[row * p.k + j] = picks[j]
wts[row * p.k + j] = vals[j] / total
}}
}}
}}
"
    )
}

/// Sorts the pairs by expert into `order`, `pos` and `start`, laid out as `MOE_SCAN` and
/// `MOE_PLACE` leave them, in one workgroup, as `moe_group`. Launch: `[ids, order, pos, start]`,
/// `(pairs, experts)`, `width` wide (experts rounded up to 32, at most 1024), one workgroup.
pub(in crate::gpu) fn moe_group(width: u32) -> String {
    let steps = width.next_power_of_two().trailing_zeros();
    format!(
        "push P {{ pairs: u32, experts: u32 }}
@workgroup_size({width})
kernel moe_group(ids: device buffer<u32>, order: device mut buffer<u32>, pos: device mut buffer<u32>, start: device mut buffer<u32>, p: P) {{
shared sc: array<u32, {width}>
shared ac: array<u32, {width}>
let e = local_id().x
let c: u32 = 0u
if e < p.experts {{
for i in 0..p.pairs {{
if ids[i] == e {{
c = c + 1u
}}
}}
}}
sc[e] = c
ac[e] = select(c > 0u, 1u, 0u)
barrier()
for st in 0..{steps} {{
let off = 1u << u32(st)
let back = e >= off
let from = select(back, e - off, 0u)
let v = select(back, sc[from], 0u)
let a = select(back, ac[from], 0u)
barrier()
sc[e] = sc[e] + v
ac[e] = ac[e] + a
barrier()
}}
if e < p.experts {{
let s0 = sc[e] - c
start[e] = s0
if e == 0u {{
start[p.experts] = p.pairs
}}
if e == p.experts - 1u {{
start[p.experts + 1u] = ac[e]
}}
if c > 0u {{
start[p.experts + 1u + ac[e]] = e
}}
let j: u32 = 0u
for i in 0..p.pairs {{
if ids[i] == e {{
order[s0 + j] = i
pos[i] = s0 + j
j = j + 1u
}}
}}
}}
}}
"
    )
}

/// The rows of `x` for the sorted pairs, quantized like `quantize_q8`, as `moe_gather_q8`.
/// Launch: `[x, order, xq]`, `(pairs, k, h)`, 256 wide, one thread per element.
pub(in crate::gpu) fn moe_gather_q8() -> String {
    format!(
        "push P {{ pairs: u32, k: u32, h: u32 }}
@workgroup_size(256)
kernel moe_gather_q8(x: device buffer<f32>, order: device buffer<u32>, xq: device mut buffer<u32>, p: P, id: global_id) {{
let i = id.x
let total = p.pairs * p.h
let live = i < total
let ic = min(i, total - 1u)
let v = x[(order[ic / p.h] / p.k) * p.h + ic % p.h]
{}}}
",
        q8_store("v", "i", "total", "live")
    )
}

/// Pairs each expert gemv takes per pass, as `R` of `moe_gemv` in moe.hip.
const PASS: u32 = 8;

/// Bit of a `map` entry whose slot is in `w`, not `hot`, as `HOST` in moe.hip.
const HOST: &str = "2147483648u";

/// Expert `group_id().y` of the active list in `start` over its run of sorted int8 pairs in `xq`,
/// read from slot `map[expert]` of `hot`, or of `w` with `HOST` set, when `mapped` is set, as
/// `moe_gemv_{type}`. With `mapped` 2, an expert in `w` gives zeros and is not read; with 3,
/// every expert does. Launch: `[w, xq, y, start, hot, map]`, `(rows, cols, total, expert_bytes,
/// experts, mapped)`, 256 wide, grid `[rows / (16 * (32 / span)), min(pairs, experts)]`.
pub(in crate::gpu) fn moe_gemv(ty: GgmlType) -> String {
    let mut s = format!(
        "push P {{ rows: u32, cols: u32, total: u32, expert_bytes: u32, experts: u32, mapped: u32 }}
@workgroup_size(256)
kernel moe_gemv(w: device buffer<u32>, xq: device buffer<u32>, y: device mut buffer<f32>, start: device buffer<u32>, hot: device buffer<u32>, map: device buffer<u32>, p: P) {{
{lanes}let gy = group_id().y
let act = gy < start[p.experts + 1u]
let e = select(act, start[p.experts + 2u + gy], 0u)
let s0 = start[e]
let c = select(act, start[e + 1u] - s0, 0u)
let slot = select(p.mapped == 1u || p.mapped == 2u, map[e], e | {HOST})
let base = (slot & 2147483647u) * p.expert_bytes
let row0 = ((group_id().x * 8u + g) * perl + sub) * {WIDE}u
let tw = p.total * p.cols / 4u
",
        lanes = lanes(ty),
    );
    for k in 0..WIDE {
        s += &format!("let rb{k} = base + min(row0 + {k}u, p.rows - 1u) * stride\n");
    }
    s += &format!(
        "for pt in 0..(c + {m}u) / {PASS}u {{\nlet i0 = s0 + pt * {PASS}u\nlet n = min({PASS}u, s0 + c - i0)\n",
        m = PASS - 1
    );
    for i in 0..PASS {
        s += &format!(
            "let xw{i} = (i0 + min({i}u, n - 1u)) * (p.cols / 4u)\nlet xs{i} = tw + 2u * (i0 + min({i}u, n - 1u)) * (p.cols / 32u)\n"
        );
    }
    s += &format!("if (slot & {HOST}) != 0u && p.mapped >= 2u {{\n");
    for i in 0..PASS {
        for k in 0..WIDE {
            s += &format!(
                "if lane == 0u && row0 + {k}u < p.rows && {i}u < n {{\ny[(i0 + {i}u) * p.rows + row0 + {k}u] = 0.0\n}}\n"
            );
        }
    }
    s += "}\n";
    for (test, w) in [("!= 0u && p.mapped < 2u", "w"), ("== 0u", "hot")] {
        s += &format!("if (slot & {HOST}) {test} {{\n");
        s += &dots(ty, w, PASS, "n");
        for i in 0..PASS {
            for k in 0..WIDE {
                s += &span_sum(&format!("a{k}_{i}"));
                s += &format!(
                    "if lane == 0u && row0 + {k}u < p.rows && {i}u < n {{\ny[(i0 + {i}u) * p.rows + row0 + {k}u] = a{k}_{i}\n}}\n"
                );
            }
        }
        s += "}\n";
    }
    s + "}\n}\n"
}

/// Each row's `k` expert outputs, `dn` in sorted pair order, weighted by `wts` and summed, as
/// `moe_combine`. Launch: `[dn, wts, pos, out]`, `(n, k, h)`, 256 wide, one thread per element.
pub(in crate::gpu) const MOE_COMBINE: ZslShader = zsl!(
    push P { n: u32, k: u32, h: u32 }
    @workgroup_size(256)
    kernel moe_combine(dn: device buffer<f32>, wts: device buffer<f32>, pos: device buffer<u32>, out: device mut buffer<f32>, p: P, id: global_id) {
        let i = id.x
        if i < p.n * p.h {
            let row = i / p.h
            let j = i % p.h
            let a: f32 = 0.0
            for kk in 0..p.k {
                a = a + wts[row * p.k + kk] * dn[pos[row * p.k + kk] * p.h + j]
            }
            out[i] = a
        }
    }
);

/// The rows of `x` for the sorted pairs as f16, as `moe_gather_h`. Launch: `[x, order, y]`,
/// `(pairs, k, h)`, 256 wide, one thread per element.
pub(in crate::gpu) const MOE_GATHER_H: ZslShader = zsl!(
    push P { pairs: u32, k: u32, h: u32 }
    @workgroup_size(256)
    kernel moe_gather_h(x: device buffer<f32>, order: device buffer<u32>, y: device mut buffer<f16>, p: P, id: global_id) {
        let i = id.x
        if i < p.pairs * p.h {
            y[i] = x[(order[i / p.h] / p.k) * p.h + i % p.h]
        }
    }
);

/// ZSL that decodes Q4_K or Q6_K chunk `cc` (32 weights) of the row at byte `rb` of word buffer
/// `w`, passing each weight's index and value to `store`.
fn chunk_words(ty: GgmlType, store: impl Fn(u32, &str) -> String) -> String {
    let mut s = String::new();
    if ty == GgmlType::Q4K {
        s += "let qb = (rb + (cc / 8u) * 144u) / 4u
let qj = cc % 8u
let qh0 = w[qb]
let qh1 = w[qb + 1u]
let qh2 = w[qb + 2u]
let qh3 = w[qb + 3u]
";
        s += &k4_scale("qh{}", "qj", "qsc", "qmn");
        s += "let qa = f16_lo(qh0) * f32(qsc)
let qo = f16_hi(qh0) * f32(qmn)
let qsh = (qj % 2u) * 4u
let qw = qb + 4u + 8u * (qj / 2u)
";
        for k in 0..8 {
            s += &format!("let q{k} = w[qw + {k}u]\n");
            for i in 0..4 {
                s += &store(
                    4 * k + i,
                    &format!("qa * f32((q{k} >> ({}u + qsh)) & 15u) - qo", 8 * i),
                );
            }
        }
    } else {
        s += "let qb = rb + (cc / 8u) * 210u
let qj = cc % 8u
let qp = qj % 4u
";
        s += &words("w", "qb + (qj / 4u) * 64u + (qp % 2u) * 32u", 8, "qL");
        s += &words("w", "qb + 128u + (qj / 4u) * 32u", 8, "qH");
        s += &words("w", "qb + 192u + (qj / 4u) * 8u + 2u * qp", 1, "qC");
        s += "let qD = w[(qb + 208u) / 4u]
let qd = f16_lo(select((qb & 2u) != 0u, qD >> 16u, qD))
let qs0 = qd * f32(sbyte(qC0, 0u))
let qs1 = qd * f32(sbyte(qC0, 1u))
let qls = (qp / 2u) * 4u
let qhs = 2u * qp
";
        for l in 0..32 {
            let (k, sh) = (l / 4, 8 * (l % 4));
            s += &store(
                l,
                &format!(
                    "qs{} * f32(i32(((qL{k} >> ({sh}u + qls)) & 15u) | (((qH{k} >> ({sh}u + qhs)) & 3u) << 4u)) - 32)",
                    l / 16
                ),
            );
        }
    }
    s
}

/// Active expert `group_id().y`, weight rows from `group_id().x * 64`, over its run of sorted f16
/// pairs in `x`, 32 pairs per pass, as `moe_gemm_{type}`. With `matrix` each 32-lane group takes
/// 16 rows by `mma` on 16x16x16 f16 fragments, and the pipeline fails to build where the device
/// has none; without it each thread sums four rows by four pairs in f32. Launch:
/// `[w, x, y, start]`, `(rows, cols, expert_bytes, experts)`, 128 wide, grid
/// `[rows / 64, min(pairs, experts)]`; `cols` a multiple of 64.
pub(in crate::gpu) fn moe_gemm(ty: GgmlType, matrix: bool) -> String {
    let (shared, a_store, b_store) = if matrix {
        (
            "shared xs: array<f16, 2304>\nshared bs: array<f16, 4608>\nshared ys: array<f32, 2048>\n",
            "xs[ar * 72u + ak + q]",
            "bs[r * 72u + k0 + {l}u] = {v}\n",
        )
    } else {
        (
            "shared xs: array<f32, 2048>\nshared bs: array<f32, 4096>\n",
            "xs[(ak + q) * 32u + ar]",
            "bs[(k0 + {l}u) * 64u + r] = {v}\n",
        )
    };
    let mut s = format!(
        "push P {{ rows: u32, cols: u32, expert_bytes: u32, experts: u32 }}
@workgroup_size(128)
kernel moe_gemm(w: device buffer<u32>, x: device buffer<f16>, y: device mut buffer<f32>, start: device buffer<u32>, p: P) {{
{shared}let t = local_id().x
let gy = group_id().y
let act = gy < start[p.experts + 1u]
let e = select(act, start[p.experts + 2u + gy], 0u)
let s0 = start[e]
let c = select(act, start[e + 1u] - s0, 0u)
let o0 = group_id().x * 64u
let r = t / 2u
let k0 = (t % 2u) * 32u
let ar = t / 4u
let ak = (t % 4u) * 16u
let wave = t / 32u
let tx = t % 16u
let ty = t / 16u
let rb = e * p.expert_bytes + min(o0 + r, p.rows - 1u) * ((p.cols / {be}u) * {bb}u)
for mt in 0..(c + 31u) / 32u {{
let m0 = mt * 32u
let live = m0 + ar < c
let xa = (s0 + min(m0 + ar, c - 1u)) * p.cols + ak
",
        be = ty.block_elems(),
        bb = ty.block_bytes(),
    );
    if matrix {
        s += "let f0: frag<f32, 16, 16, acc> = frag_zero_acc()\nlet f1: frag<f32, 16, 16, acc> = frag_zero_acc()\n";
    } else {
        for i in 0..4 {
            for j in 0..4 {
                s += &format!("let a{i}{j}: f32 = 0.0\n");
            }
        }
    }
    s += &format!(
        "for kt in 0..p.cols / 64u {{
let k = kt * 64u
for q in 0..16 {{
{a_store} = select(live, x[xa + k + q], 0.0)
}}
let cc = (k + k0) / 32u
{}
barrier()
",
        chunk_words(ty, |l, v| b_store
            .replace("{l}", &l.to_string())
            .replace("{v}", v))
    );
    if matrix {
        s += "for kk in 0..4 {
let fb: frag<f16, 16, 16, b> = frag_load_b_t(bs, wave * 1152u + kk * 16u, 72)
let fa0: frag<f16, 16, 16, a> = frag_load_a(xs, kk * 16u, 72)
let fa1: frag<f16, 16, 16, a> = frag_load_a(xs, 1152u + kk * 16u, 72)
f0 = mma(fa0, fb, f0)
f1 = mma(fa1, fb, f1)
}
barrier()
}
frag_store(ys, wave * 16u, 64, f0)
frag_store(ys, 1024u + wave * 16u, 64, f1)
barrier()
for it in 0..16 {
let q = t + it * 128u
let row = q / 64u
let col = q % 64u
if m0 + row < c && o0 + col < p.rows {
y[(s0 + m0 + row) * p.rows + o0 + col] = ys[q]
}
}
barrier()
";
    } else {
        s += "for kk in 0..64 {\n";
        for i in 0..4 {
            s += &format!("let x{i} = xs[kk * 32u + ty * 4u + {i}u]\n");
            s += &format!("let w{i} = bs[kk * 64u + tx + {}u]\n", 16 * i);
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
                    "if m0 + ty * 4u + {i}u < c && o0 + tx + {o}u < p.rows {{\ny[(s0 + m0 + ty * 4u + {i}u) * p.rows + o0 + tx + {o}u] = a{i}{j}\n}}\n",
                    o = 16 * j
                );
            }
        }
    }
    s + "}\n}\n"
}

#[cfg(test)]
mod tests {
    use zengpu::hal::{BackendPreference, BufferHandle, DType, PipelineHandle, Scalar};

    use super::{
        MOE_COMBINE, MOE_GATHER_H, MOE_LOGITS, moe_gather_q8, moe_gemm, moe_gemv, moe_group,
        moe_route,
    };
    use crate::gguf::GgmlType;
    use crate::gpu::kernels::HIP;
    use crate::gpu::kernels::int8::tests::check_q8;
    use crate::gpu::kernels::quant::tests::blocks;
    use crate::gpu::plan::EXPERT_QUANTS;
    use crate::gpu::plan::{Gpu, Op};
    use crate::gpu::test_backends;
    use crate::gpu::tier::HOST_BIT;
    use crate::quant::{dequantize, f16_to_f32};

    fn wave(i: usize, f: f32) -> f32 {
        ((i as f32) * f).sin()
    }

    fn upload(gpu: &mut Gpu, bytes: &[u8]) -> BufferHandle {
        let b = gpu.buffer(bytes.len()).unwrap();
        gpu.device.write_buffer(b, 0, bytes).unwrap();
        b
    }

    fn f32s(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|f| f.to_le_bytes()).collect()
    }

    fn u32s(v: &[u32]) -> Vec<u8> {
        v.iter().flat_map(|f| f.to_le_bytes()).collect()
    }

    fn run(gpu: &Gpu, pipe: PipelineHandle, bufs: &[BufferHandle], sc: &[u32], grid: [u32; 3]) {
        gpu.submit(&[Op::Launch {
            pipeline: pipe,
            buffers: bufs.iter().map(|b| b.index()).collect(),
            scalars: sc.iter().map(|&v| Scalar::U32(v)).collect(),
            grid,
        }])
        .unwrap();
    }

    fn read_u32(gpu: &Gpu, b: BufferHandle, n: usize) -> Vec<u32> {
        gpu.device
            .read_buffer(b, 0, n as u64 * 4)
            .unwrap()
            .chunks(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn close(what: &str, got: &[f32], want: &[f32], mag: &[f32], tol: f32) {
        for (i, ((g, w), m)) in got.iter().zip(want).zip(mag).enumerate() {
            assert!((g - w).abs() <= tol * m + 1e-6, "{what} [{i}]: {g} vs {w}");
        }
    }

    /// `(order, pos, start)` for the pairs' experts, as `moe_group` lays them out.
    fn group_ref(ids: &[u32], experts: usize) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
        let mut order: Vec<u32> = (0..ids.len() as u32).collect();
        order.sort_by_key(|&i| ids[i as usize]);
        let mut pos = vec![0u32; ids.len()];
        for (s, &i) in order.iter().enumerate() {
            pos[i as usize] = s as u32;
        }
        let mut start: Vec<u32> = (0..experts as u32)
            .map(|e| ids.iter().filter(|&&v| v < e).count() as u32)
            .collect();
        start.push(ids.len() as u32);
        let active: Vec<u32> = (0..experts as u32).filter(|e| ids.contains(e)).collect();
        start.push(active.len() as u32);
        start.extend(active);
        (order, pos, start)
    }

    #[test]
    fn zsl_moe_routing_matches_cpu_and_native() {
        let (devices, _lock) = test_backends();
        let n = 5usize;
        for device in devices {
            let name = format!("{:?}", device.backend());
            let native = device.backend() == BackendPreference::Hip;
            let mut gpu = Gpu::new(device);
            let hip = native.then(|| gpu.shader(HIP).unwrap());
            let logits_pipe = gpu.zsl(&MOE_LOGITS, 256).unwrap();
            let combine = gpu.zsl(&MOE_COMBINE, 256).unwrap();
            let gather_h = gpu.zsl(&MOE_GATHER_H, 256).unwrap();
            for (h, experts, k) in [(200usize, 40usize, 4usize), (131, 20, 8)] {
                let what = format!("{name} h {h} experts {experts}");
                let width = experts.next_multiple_of(32) as u32;
                let route = gpu.zsl_text(&moe_route(width), width).unwrap();
                let group = gpu.zsl_text(&moe_group(width), width).unwrap();
                let x: Vec<f32> = (0..n * h).map(|i| wave(i, 0.37)).collect();
                let router: Vec<f32> = (0..experts * h).map(|i| wave(i, 0.73) * 0.2).collect();
                let xb = upload(&mut gpu, &f32s(&x));
                let rb = upload(&mut gpu, &f32s(&router));
                let lb = gpu.buffer(n * experts * 4).unwrap();
                run(
                    &gpu,
                    logits_pipe,
                    &[xb, rb, lb],
                    &[h as u32, experts as u32],
                    [(experts as u32).div_ceil(8), n as u32, 1],
                );
                let logits = gpu.read_f32(lb, n * experts).unwrap();
                let (want, mag): (Vec<f32>, Vec<f32>) = (0..n * experts)
                    .map(|i| {
                        let (xr, wr) =
                            (&x[i / experts * h..][..h], &router[i % experts * h..][..h]);
                        let dot = xr.iter().zip(wr).map(|(a, b)| a * b);
                        (dot.clone().sum::<f32>(), dot.map(f32::abs).sum::<f32>())
                    })
                    .unzip();
                close(&format!("{what} logits"), &logits, &want, &mag, 1e-5);

                let pairs = n * k;
                let ids = gpu.buffer(pairs * 4).unwrap();
                let wts = gpu.buffer(pairs * 4).unwrap();
                run(
                    &gpu,
                    route,
                    &[lb, ids, wts],
                    &[k as u32, experts as u32],
                    [n as u32, 1, 1],
                );
                let got_ids = read_u32(&gpu, ids, pairs);
                let got_wts = gpu.read_f32(wts, pairs).unwrap();
                for (row, l) in logits.chunks(experts).enumerate() {
                    let mx = l.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                    let sum: f32 = l.iter().map(|v| (v - mx).exp()).sum();
                    let mut p: Vec<(f32, u32)> = l
                        .iter()
                        .zip(0..)
                        .map(|(v, i)| ((v - mx).exp() / sum, i))
                        .collect();
                    p.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                    let total: f32 = p[..k].iter().map(|v| v.0).sum();
                    for (j, &(v, i)) in p[..k].iter().enumerate() {
                        assert_eq!(got_ids[row * k + j], i, "{what} route [{row}][{j}]");
                        let g = got_wts[row * k + j];
                        assert!(
                            (g - v / total).abs() <= 1e-5,
                            "{what} weight [{row}][{j}]: {g}"
                        );
                    }
                }

                let order = gpu.buffer(pairs * 4).unwrap();
                let pos = gpu.buffer(pairs * 4).unwrap();
                let start = gpu.buffer((2 * experts + 2) * 4).unwrap();
                run(
                    &gpu,
                    group,
                    &[ids, order, pos, start],
                    &[pairs as u32, experts as u32],
                    [1, 1, 1],
                );
                let (want_order, want_pos, want_start) = group_ref(&got_ids, experts);
                assert_eq!(read_u32(&gpu, order, pairs), want_order, "{what} order");
                assert_eq!(read_u32(&gpu, pos, pairs), want_pos, "{what} pos");
                assert_eq!(
                    read_u32(&gpu, start, want_start.len()),
                    want_start,
                    "{what} start"
                );

                if let Some(hip) = hip {
                    let (ids2, wts2) = (
                        gpu.buffer(pairs * 4).unwrap(),
                        gpu.buffer(pairs * 4).unwrap(),
                    );
                    let pipe = gpu.pipe(hip, "moe_route", width).unwrap();
                    run(
                        &gpu,
                        pipe,
                        &[lb, ids2, wts2],
                        &[k as u32, experts as u32],
                        [n as u32, 1, 1],
                    );
                    assert_eq!(read_u32(&gpu, ids2, pairs), got_ids, "{what} native route");
                    let native_wts = gpu.read_f32(wts2, pairs).unwrap();
                    let ones = vec![1.0; pairs];
                    close(
                        &format!("{what} native weights"),
                        &got_wts,
                        &native_wts,
                        &ones,
                        1e-6,
                    );
                }

                let dn: Vec<f32> = (0..pairs * h).map(|i| wave(i, 0.11)).collect();
                let db = upload(&mut gpu, &f32s(&dn));
                let ob = gpu.buffer(n * h * 4).unwrap();
                run(
                    &gpu,
                    combine,
                    &[db, wts, pos, ob],
                    &[n as u32, k as u32, h as u32],
                    [((n * h) as u32).div_ceil(256), 1, 1],
                );
                let (want, mag): (Vec<f32>, Vec<f32>) = (0..n * h)
                    .map(|i| {
                        let (row, j) = (i / h, i % h);
                        let terms = (0..k).map(|kk| {
                            got_wts[row * k + kk] * dn[want_pos[row * k + kk] as usize * h + j]
                        });
                        (terms.clone().sum::<f32>(), terms.map(f32::abs).sum::<f32>())
                    })
                    .unzip();
                close(
                    &format!("{what} combine"),
                    &gpu.read_f32(ob, n * h).unwrap(),
                    &want,
                    &mag,
                    1e-6,
                );

                let hb = gpu.buffer(pairs * h * 2).unwrap();
                run(
                    &gpu,
                    gather_h,
                    &[xb, order, hb],
                    &[pairs as u32, k as u32, h as u32],
                    [((pairs * h) as u32).div_ceil(256), 1, 1],
                );
                let got = gpu
                    .device
                    .read_buffer(hb, 0, (pairs * h * 2) as u64)
                    .unwrap();
                for (i, c) in got.chunks(2).enumerate() {
                    let g = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                    let w = x[want_order[i / h] as usize / k * h + i % h];
                    assert!(
                        (g - w).abs() <= w.abs() / 2048.0 + 1e-7,
                        "{what} gather_h [{i}]"
                    );
                }
            }
        }
    }

    #[test]
    fn zsl_moe_experts_match_cpu() {
        let (devices, _lock) = test_backends();
        let (n, k, experts, hidden, rows) = (16usize, 3usize, 6usize, 512usize, 96usize);
        let pairs = n * k;
        let ids: Vec<u32> = (0..pairs as u32)
            .map(|i| if i % 4 != 3 { 0 } else { 1 + i / 4 % 3 })
            .collect();
        let (order, _, start) = group_ref(&ids, experts);
        let x: Vec<f32> = (0..n * hidden).map(|i| wave(i, 0.37)).collect();
        let gathered: Vec<f32> = order
            .iter()
            .flat_map(|&i| x[i as usize / k * hidden..][..hidden].to_vec())
            .collect();
        let grid_y = pairs.min(experts) as u32;
        for device in devices {
            let name = format!("{:?}", device.backend());
            let mma = device.compute_caps().mma.iter().any(|s| {
                (s.m, s.n, s.k, s.a, s.acc, s.subgroup) == (16, 16, 16, DType::F16, DType::F32, 32)
            });
            let native = device.backend() == BackendPreference::Hip;
            let mut gpu = Gpu::new(device);
            let hip = native.then(|| gpu.shader(HIP).unwrap());
            let xb = upload(&mut gpu, &f32s(&x));
            let ob = upload(&mut gpu, &u32s(&order));
            let sb = upload(&mut gpu, &u32s(&start));
            let xq = gpu
                .buffer(pairs * hidden + pairs * hidden / 32 * 8)
                .unwrap();
            let gather = gpu.zsl_text(&moe_gather_q8(), 256).unwrap();
            run(
                &gpu,
                gather,
                &[xb, ob, xq],
                &[pairs as u32, k as u32, hidden as u32],
                [((pairs * hidden) as u32).div_ceil(256), 1, 1],
            );
            let got = gpu
                .device
                .read_buffer(xq, 0, (pairs * hidden + pairs * hidden / 32 * 8) as u64)
                .unwrap();
            let xd = check_q8(&format!("{name} gather_q8"), &got, &gathered);
            let xh = gpu.buffer(pairs * hidden * 2).unwrap();
            let gather_h = gpu.zsl(&MOE_GATHER_H, 256).unwrap();
            run(
                &gpu,
                gather_h,
                &[xb, ob, xh],
                &[pairs as u32, k as u32, hidden as u32],
                [((pairs * hidden) as u32).div_ceil(256), 1, 1],
            );
            let xr: Vec<f32> = gpu
                .device
                .read_buffer(xh, 0, (pairs * hidden * 2) as u64)
                .unwrap()
                .chunks(2)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect();
            let yb = gpu.buffer(pairs * rows * 4).unwrap();
            for (seed, (ty, tname)) in EXPERT_QUANTS.into_iter().enumerate() {
                if !matches!(
                    ty,
                    GgmlType::Q8_0 | GgmlType::Q5_0 | GgmlType::Q4K | GgmlType::Q6K
                ) {
                    continue;
                }
                let per = rows * hidden / ty.block_elems() as usize;
                let raw = blocks(ty, experts * per, seed as u32 + 11);
                let mut w = vec![0f32; experts * rows * hidden];
                dequantize(ty, &raw, &mut w).unwrap();
                let wb = upload(&mut gpu, &raw);
                let bytes = (per * ty.block_bytes() as usize) as u32;
                let want = |input: &[f32]| -> (Vec<f32>, Vec<f32>) {
                    (0..pairs * rows)
                        .map(|i| {
                            let (s, row) = (i / rows, i % rows);
                            let e = ids[order[s] as usize] as usize;
                            let wr = &w[(e * rows + row) * hidden..][..hidden];
                            let dot = wr
                                .iter()
                                .zip(&input[s * hidden..][..hidden])
                                .map(|(a, b)| a * b);
                            (dot.clone().sum::<f32>(), dot.map(f32::abs).sum::<f32>())
                        })
                        .unzip()
                };
                let mut gemvs = vec![("zsl", gpu.zsl_text(&moe_gemv(ty), 256).unwrap())];
                if let Some(hip) = hip {
                    let entry = format!("moe_gemv_{tname}");
                    gemvs.push(("native", gpu.pipe(hip, &entry, 256).unwrap()));
                }
                let unit = match ty {
                    GgmlType::Q8_0 | GgmlType::Q5_0 => 32,
                    _ => 64,
                };
                let span = match hidden / unit {
                    32.. => 32,
                    16.. => 16,
                    8.. => 8,
                    _ => 4,
                };
                let hot_bytes: Vec<u8> = (0..experts)
                    .rev()
                    .flat_map(|e| raw[e * bytes as usize..][..bytes as usize].to_vec())
                    .collect();
                let hot = upload(&mut gpu, &hot_bytes);
                let map: Vec<u32> = (0..experts as u32)
                    .map(|e| {
                        if e % 2 == 0 {
                            experts as u32 - 1 - e
                        } else {
                            HOST_BIT | e
                        }
                    })
                    .collect();
                let mb = upload(&mut gpu, &u32s(&map));
                let (want_q8, mag_q8) = want(&xd);
                let zeros = vec![0f32; want_q8.len()];
                let mut want_skip = want_q8.clone();
                for (i, v) in want_skip.iter_mut().enumerate() {
                    if ids[order[i / rows] as usize] % 2 == 1 {
                        *v = 0.0;
                    }
                }
                for ((kind, gemv), mapped) in
                    gemvs.iter().flat_map(|&g| [0, 1, 2, 3].map(|m| (g, m)))
                {
                    gpu.device
                        .write_buffer(yb, 0, &u32s(&vec![1.0f32.to_bits(); pairs * rows]))
                        .unwrap();
                    run(
                        &gpu,
                        gemv,
                        &[wb, xq, yb, sb, hot, mb],
                        &[
                            rows as u32,
                            hidden as u32,
                            pairs as u32,
                            bytes,
                            experts as u32,
                            mapped,
                        ],
                        [(rows as u32).div_ceil(16 * 32 / span), grid_y, 1],
                    );
                    close(
                        &format!("{name} {kind} {ty:?} moe_gemv mapped {mapped}"),
                        &gpu.read_f32(yb, pairs * rows).unwrap(),
                        match mapped {
                            2 => &want_skip,
                            3 => &zeros,
                            _ => &want_q8,
                        },
                        &mag_q8,
                        1e-4,
                    );
                }
                let (want_h, mag_h) = want(&xr);
                let gemm_types = matches!(ty, GgmlType::Q4K | GgmlType::Q6K);
                for matrix in [true, false].into_iter().filter(|_| gemm_types) {
                    let what = format!("{name} {ty:?} moe_gemm matrix {matrix}");
                    let pipe = match gpu.zsl_text(&moe_gemm(ty, matrix), 128) {
                        Ok(p) => p,
                        Err(_) if matrix && !mma => continue,
                        Err(e) => panic!("{what}: {e}"),
                    };
                    gpu.device
                        .write_buffer(yb, 0, &vec![0; pairs * rows * 4])
                        .unwrap();
                    run(
                        &gpu,
                        pipe,
                        &[wb, xh, yb, sb],
                        &[rows as u32, hidden as u32, bytes, experts as u32],
                        [(rows as u32).div_ceil(64), grid_y, 1],
                    );
                    let tol = if matrix { 2e-3 } else { 1e-5 };
                    close(
                        &what,
                        &gpu.read_f32(yb, pairs * rows).unwrap(),
                        &want_h,
                        &mag_h,
                        tol,
                    );
                }
            }
        }
    }
}
