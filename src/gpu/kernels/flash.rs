//! ZSL text for attention over the paged KV cache, one generator per kernel family, lowered at
//! runtime for the device that runs it. Each matches the buffers, scalars, workgroup size and grid
//! of the native kernel of the same name.

use crate::gpu::engine::KvFormat;

const RSQRT32: &str = "0.17677669529663687";
const NEG: &str = "-1.0e30";
const NO_TOP: &str = "4294967295u";

/// ZSL source under construction, with fresh local names.
struct Zsl {
    s: String,
    n: u32,
}

impl Zsl {
    fn new() -> Self {
        Self {
            s: String::new(),
            n: 0,
        }
    }

    fn line(&mut self, l: &str) {
        self.s.push_str(l);
        self.s.push('\n');
    }

    fn tmp(&mut self) -> String {
        self.n += 1;
        format!("zt{}", self.n)
    }
}

fn names(prefix: &str, n: u32) -> Vec<String> {
    (0..n).map(|i| format!("{prefix}{i}")).collect()
}

fn bits(format: KvFormat) -> (u32, u32) {
    match format {
        KvFormat::F16 => (16, 16),
        KvFormat::Q8 => (8, 8),
        KvFormat::K8V4 => (8, 4),
    }
}

/// `x = H x / sqrt(32)` on 32-value groups held `x.len()` consecutive values per lane, the lanes of
/// a group adjacent. Every lane of the subgroup must run it.
fn had(z: &mut Zsl, x: &[String], lane: &str) {
    let v = x.len();
    let mut h = 1;
    while h < v {
        for i in (0..v).filter(|i| i & h == 0) {
            let t = z.tmp();
            let (a, b) = (&x[i], &x[i + h]);
            z.line(&format!("let {t} = {a}\n{a} = {t} + {b}\n{b} = {t} - {b}"));
        }
        h *= 2;
    }
    let mut m = 1;
    while m * v < 32 {
        for xi in x {
            let t = z.tmp();
            z.line(&format!(
                "let {t} = subgroup_shuffle_xor({xi}, {m}u)\n{xi} = select(({lane} & {m}u) != 0u, {t} - {xi}, {xi} + {t})"
            ));
        }
        m *= 2;
    }
    for xi in x {
        z.line(&format!("{xi} = {xi} * {RSQRT32}"));
    }
}

/// Cache row `slot` of position `t` in the page table row at `tab`.
fn slot(z: &mut Zsl, name: &str, t: &str, tab: &str) {
    z.line(&format!(
        "let {name}r = select(p.ring > 0u, ({t}) % max(p.ring, 1u), {t})\nlet {name} = table[{tab} + {name}r / 64u] * 64u + {name}r % 64u"
    ));
}

/// `let`s `out` to the values at `at` of cache row `slot` in `buf` (a `u32` view) holding `bits`-bit
/// rows of `kvs` values: f16, or int8 or int4 (biased by 8, low nibble first) then an f16 scale per
/// 32. `at` must be a multiple of `out.len()`, itself even.
fn kv_load(z: &mut Zsl, bits: u32, buf: &str, slot: &str, at: &str, kvs: &str, out: &[String]) {
    let v = out.len();
    let b = z.tmp();
    if bits == 16 {
        z.line(&format!("let {b} = ({slot} * {kvs} + {at}) / 2u"));
        for i in (0..v).step_by(2) {
            let w = z.tmp();
            z.line(&format!(
                "let {w} = {buf}[{b} + {h}u]\nlet {o0} = f16_lo({w})\nlet {o1} = f16_hi({w})",
                h = i / 2,
                o0 = out[i],
                o1 = out[i + 1]
            ));
        }
        return;
    }
    let data = if bits == 8 {
        kvs.to_string()
    } else {
        format!("{kvs} / 2u")
    };
    let (sw, s) = (z.tmp(), z.tmp());
    z.line(&format!(
        "let {b} = {slot} * (({data} + {kvs} / 16u) / 4u)
let {sw} = {buf}[{b} + ({data} + 2u * (({at}) / 32u)) / 4u]
let {s} = select(((({at}) / 32u) & 1u) == 1u, f16_hi({sw}), f16_lo({sw}))"
    ));
    if bits == 8 {
        for (i, o) in out.iter().enumerate() {
            if i % 4 == 0 {
                z.line(&format!(
                    "let {b}w{i} = {buf}[{b} + ({at}) / 4u + {}u]",
                    i / 4
                ));
            }
            z.line(&format!(
                "let {o} = f32(sbyte({b}w{w}, {k}u)) * {s}",
                w = i / 4 * 4,
                k = i % 4
            ));
        }
        return;
    }
    let zero = z.tmp();
    z.line(&format!("let {zero} = -8.0 * {s}"));
    if v >= 8 {
        for j in 0..v / 8 {
            z.line(&format!("let {b}w{j} = {buf}[{b} + ({at}) / 8u + {j}u]"));
        }
    } else {
        z.line(&format!(
            "let {b}w0 = {buf}[{b} + ({at}) / 8u] >> (((({at}) / 4u) & 1u) * 16u)"
        ));
    }
    for (i, o) in out.iter().enumerate() {
        z.line(&format!(
            "let {o} = f32(({b}w{w} >> {sh}u) & 15u) * {s} + {zero}",
            w = i / 8,
            sh = 4 * (i % 8)
        ));
    }
}

/// Lanes of `v` within aligned groups of `width` lanes reduced by `op` (`max` or `+`), left in
/// every lane of the group.
fn lane_reduce(z: &mut Zsl, v: &str, width: u32, op: &str) {
    let mut o = width / 2;
    while o > 0 {
        let e = if op == "max" {
            format!("{v} = max({v}, subgroup_shuffle_xor({v}, {o}u))")
        } else {
            format!("{v} = {v} + subgroup_shuffle_xor({v}, {o}u)")
        };
        z.line(&e);
        o /= 2;
    }
}

/// Whether row state `dense`, `full` (positions of its full blocks of four) and `kb` (its kept
/// block bits) keeps key `t`.
fn kept(t: &str, dense: &str, full: &str, kb: &str) -> String {
    format!(
        "({dense} || {t} >= {full} || ((keep[{kb} + {t} / 128u] >> (({t} / 4u) % 32u)) & 1u) != 0u)"
    )
}

const DECODE_PUSH: &str = "maxp: u32, heads: u32, group: u32, kv_stride: u32, split: u32, scale: f32, window: u32, ring: u32, words: u32, top: u32";

/// Decode attention for head dim `d`, `g` query heads per block and `format`: one block of 128
/// per (kv head, run of up to `g` of its query heads, split), rows from `meta`.
///
/// Buffers `q, keys, values, out, part, meta, table, keep`; scalars `maxp, heads, group,
/// kv_stride, split, scale, window, ring, words, top`; grid `[kv_heads * ceil(group / g), rows,
/// splits]`. With `splits` the block writes its `(m, l, acc)` to `part` for
/// [`attention_combine`] and takes the split count as one more scalar after `top`; without it
/// the grid must have one split and the block writes `out`.
#[cfg_attr(not(test), expect(dead_code))]
pub(in crate::gpu) fn attention_decode(d: u32, g: u32, format: KvFormat, splits: bool) -> String {
    let (kb, vb) = bits(format);
    let v = d / 32;
    let w = d + 2;
    let mut z = Zsl::new();
    z.line(&format!(
        "push P {{ {DECODE_PUSH}{} }}
@workgroup_size(128)
kernel attention_decode(q: device buffer<f32>, keys: device buffer<u32>, values: device buffer<u32>, out: device mut buffer<f32>, part: device mut buffer<f32>, meta: device buffer<u32>, table: device buffer<u32>, keep: device buffer<u32>, p: P) {{
shared merge: array<f32, {m}>
let tid = local_id().x
let lane = tid % 32u
let wave = tid / 32u
let runs = (p.group + {g1}u) / {g}u
let kvh = group_id().x / runs
let g0 = (group_id().x % runs) * {g}u
let r = group_id().y
let z = group_id().z
let len = meta[2u * r] + 1u
let lo = select(p.window > 0u && len > p.window, len - p.window, 0u)
let dense = p.top == {NO_TOP} || len / 4u <= p.top
let full = (len / 4u) * 4u
let kb = select(dense, 0u, r * p.words)
let begin = lo + z * p.split
let end = min(len, begin + p.split)
let count = min({g}u, p.group - g0)
let tab = meta[2u * r + 1u] * p.maxp
let at = kvh * {d}u + lane * {v}u
let h0 = kvh * p.group + g0",
        if splits { ", splits: u32" } else { "" },
        m = 4 * g * w,
        g1 = g - 1,
    ));
    for gi in 0..g {
        z.line(&format!(
            "let qh{gi} = (r * p.heads + h0 + min({gi}u, count - 1u)) * {d}u + lane * {v}u"
        ));
        let qv = names(&format!("q{gi}_"), v);
        for (i, x) in qv.iter().enumerate() {
            z.line(&format!("let {x} = q[qh{gi} + {i}u] * p.scale"));
        }
        if kb != 16 {
            had(&mut z, &qv, "lane");
        }
        z.line(&format!("let m{gi}: f32 = {NEG}\nlet l{gi}: f32 = 0.0"));
        for i in 0..v {
            z.line(&format!("let a{gi}_{i}: f32 = 0.0"));
        }
    }
    z.line(
        "let steps = select(end > begin, (end - begin + 3u) / 4u, 0u)
for it in 0..steps {
let t0 = begin + wave + it * 4u
let t = min(t0, end - 1u)",
    );
    z.line(&format!(
        "let live = t0 < end && {}",
        kept("t", "dense", "full", "kb")
    ));
    slot(&mut z, "sl", "t", "tab");
    let (kx, vx) = (names("k", v), names("v", v));
    kv_load(&mut z, kb, "keys", "sl", "at", "p.kv_stride", &kx);
    kv_load(&mut z, vb, "values", "sl", "at", "p.kv_stride", &vx);
    for gi in 0..g {
        let dot: Vec<String> = (0..v).map(|i| format!("q{gi}_{i} * k{i}")).collect();
        z.line(&format!("let s{gi} = {}", dot.join(" + ")));
        lane_reduce(&mut z, &format!("s{gi}"), 32, "+");
        z.line(&format!(
            "let mn{gi} = max(m{gi}, s{gi})
let c{gi} = select(live, fast_exp(m{gi} - mn{gi}), 1.0)
let e{gi} = select(live, fast_exp(s{gi} - mn{gi}), 0.0)
l{gi} = l{gi} * c{gi} + e{gi}
m{gi} = select(live, mn{gi}, m{gi})"
        ));
        for i in 0..v {
            z.line(&format!("a{gi}_{i} = a{gi}_{i} * c{gi} + e{gi} * v{i}"));
        }
    }
    z.line("}");
    for gi in 0..g {
        if vb == 4 {
            had(&mut z, &names(&format!("a{gi}_"), v), "lane");
        }
        z.line(&format!(
            "if {gi}u < count {{
let mb{gi} = (wave * {g}u + {gi}u) * {w}u
if lane == 0u {{
merge[mb{gi}] = m{gi}
merge[mb{gi} + 1u] = l{gi}
}}"
        ));
        for i in 0..v {
            z.line(&format!(
                "merge[mb{gi} + 2u + lane * {v}u + {i}u] = a{gi}_{i}"
            ));
        }
        z.line("}");
    }
    let ws = g * w;
    z.line(&format!(
        "barrier()
for gi in 0..{rounds} {{
let gg = wave + gi * 4u
if gg < count {{
let mb = gg * {w}u
let mm = max(max(merge[mb], merge[mb + {ws}u]), max(merge[mb + {ws2}u], merge[mb + {ws3}u]))
let sc0 = fast_exp(merge[mb] - mm)
let sc1 = fast_exp(merge[mb + {ws}u] - mm)
let sc2 = fast_exp(merge[mb + {ws2}u] - mm)
let sc3 = fast_exp(merge[mb + {ws3}u] - mm)
let ll = merge[mb + 1u] * sc0 + merge[mb + {ws}u + 1u] * sc1 + merge[mb + {ws2}u + 1u] * sc2 + merge[mb + {ws3}u + 1u] * sc3
let hd = h0 + gg",
        rounds = g.div_ceil(4),
        ws2 = 2 * ws,
        ws3 = 3 * ws,
    ));
    if splits {
        z.line(&format!(
            "let dst = ((r * p.heads + hd) * p.splits + z) * {w}u
if lane == 0u {{
part[dst] = mm
part[dst + 1u] = ll
}}"
        ));
    }
    z.line(&format!(
        "for j in 0..{v} {{
let i = lane + j * 32u
let a = merge[mb + 2u + i] * sc0 + merge[mb + {ws}u + 2u + i] * sc1 + merge[mb + {ws2}u + 2u + i] * sc2 + merge[mb + {ws3}u + 2u + i] * sc3",
        ws2 = 2 * ws,
        ws3 = 3 * ws,
    ));
    if splits {
        z.line("part[dst + 2u + i] = a");
    } else {
        z.line(&format!("out[(r * p.heads + hd) * {d}u + i] = a / ll"));
    }
    z.line("}\n}\n}\n}");
    z.s
}

/// Merges the `splits` partial `(m, l, acc)` rows `attention_decode` or `attention` wrote to
/// `part`. Buffers `part, out`; scalars `d, heads, splits`; block 128; grid `[heads, rows, 1]`.
#[cfg_attr(not(test), expect(dead_code))]
pub(in crate::gpu) fn attention_combine() -> String {
    let mut z = Zsl::new();
    z.line(&format!(
        "push P {{ d: u32, heads: u32, splits: u32 }}
@workgroup_size(128)
kernel attention_combine(part: device buffer<f32>, out: device mut buffer<f32>, p: P) {{
shared red: array<f32, 2>
let h = group_id().x
let r = group_id().y
let tid = local_id().x
let lane = tid % 32u
let w = p.d + 2u
let src = (r * p.heads + h) * p.splits * w
let rounds = (p.splits + 31u) / 32u
let m: f32 = {NEG}
for it in 0..rounds {{
let zi = lane + it * 32u
if zi < p.splits {{
m = max(m, part[src + zi * w])
}}
}}"
    ));
    lane_reduce(&mut z, "m", 32, "max");
    z.line(
        "let l: f32 = 0.0
for it in 0..rounds {
let zi = lane + it * 32u
if zi < p.splits {
let mz = part[src + zi * w]
if mz > -5.0e29 {
l = l + part[src + zi * w + 1u] * fast_exp(mz - m)
}
}
}",
    );
    lane_reduce(&mut z, "l", 32, "+");
    z.line(
        "if tid == 0u {
red[0u] = m
red[1u] = l
}
barrier()
let mm = red[0u]
let inv = 1.0 / red[1u]
for j in 0..(p.d + 127u) / 128u {
let i = tid + j * 128u
if i < p.d {
let a: f32 = 0.0
for zi in 0..p.splits {
let mz = part[src + zi * w]
if mz > -5.0e29 {
a = a + part[src + zi * w + 2u + i] * fast_exp(mz - mm)
}
}
out[(r * p.heads + h) * p.d + i] = a * inv
}
}
}",
    );
    z.s
}

/// Attention of any length over the f16 cache, one block of 128 per (head, query row, split).
///
/// Buffers `q, keys, values, out, part, table, keep`; scalars `toff, pos0, d, heads, group,
/// kv_stride, split, scale, window, ring, first, words, top`; grid `[heads, rows, splits]`; `d` at
/// most 512. With `splits` the block writes `part` for [`attention_combine`] and takes the split
/// count as one more scalar after `top`; without it the grid must have one split.
#[cfg_attr(not(test), expect(dead_code))]
pub(in crate::gpu) fn attention(splits: bool) -> String {
    let mut z = Zsl::new();
    z.line(&format!(
        "push P {{ toff: u32, pos0: u32, d: u32, heads: u32, group: u32, kv_stride: u32, split: u32, scale: f32, window: u32, ring: u32, first: u32, words: u32, top: u32{} }}
@workgroup_size(128)
kernel attention(q: device buffer<f32>, keys: device buffer<f16>, values: device buffer<f16>, out: device mut buffer<f32>, part: device mut buffer<f32>, table: device buffer<u32>, keep: device buffer<u32>, p: P) {{
shared qs: array<f32, 512>
shared sc: array<f32, 128>
let h = group_id().x
let r = group_id().y
let z = group_id().z
let tid = local_id().x
let len = p.pos0 + r + 1u
let lo = select(p.window > 0u && len > p.window, len - p.window, 0u)
let dense = p.top == {NO_TOP} || len / 4u <= p.top
let full = (len / 4u) * 4u
let kb = select(dense, 0u, (p.first + r) * p.words)
let zs = z * p.split
let begin = max(lo, zs)
let end = min(len, zs + p.split)
let kv = (h / p.group) * p.d
let qh = ((p.first + r) * p.heads + h) * p.d
for j in 0..4 {{
let i = tid + j * 128u
if i < p.d {{
qs[i] = q[qh + i]
}}
}}
barrier()
let m: f32 = {NEG}
let l: f32 = 0.0
let acc0: f32 = 0.0
let acc1: f32 = 0.0
let acc2: f32 = 0.0
let acc3: f32 = 0.0
let i0 = tid
let i1 = tid + 128u
let i2 = tid + 256u
let i3 = tid + 384u
let steps = select(end > begin, (end - begin + 127u) / 128u, 0u)
for it in 0..steps {{
let c = begin + it * 128u
let t0 = c + tid
let t = min(t0, end - 1u)
let live = t0 < end && {kept}",
        if splits { ", splits: u32" } else { "" },
        kept = kept("t", "dense", "full", "kb"),
    ));
    slot(&mut z, "ks", "t", "p.toff");
    z.line(&format!(
        "let kr = ks * p.kv_stride + kv
let s: f32 = 0.0
for i in 0..p.d {{
s = s + qs[i] * keys[kr + i]
}}
s = select(live, s * p.scale, {NEG})
let mn = max(m, workgroup_reduce_max(s))
let e = select(live, fast_exp(s - mn), 0.0)
sc[tid] = e
let corr = fast_exp(m - mn)
l = l * corr + workgroup_reduce_add(e)
barrier()
let span = min(128u, end - c)"
    ));
    for j in 0..4 {
        z.line(&format!(
            "if i{j} < p.d {{
let a{j} = acc{j} * corr
for u in 0..span {{"
        ));
        slot(&mut z, &format!("vs{j}"), "c + u", "p.toff");
        z.line(&format!(
            "a{j} = a{j} + sc[u] * values[vs{j} * p.kv_stride + kv + i{j}]
}}
acc{j} = a{j}
}}"
        ));
    }
    z.line("m = mn\nbarrier()\n}");
    if splits {
        z.line(
            "let dst = ((r * p.heads + h) * p.splits + z) * (p.d + 2u)
if tid == 0u {
part[dst] = m
part[dst + 1u] = l
}",
        );
    } else {
        z.line("let inv = 1.0 / l\nlet ob = ((p.first + r) * p.heads + h) * p.d");
    }
    for j in 0..4 {
        let store = if splits {
            format!("part[dst + 2u + i{j}] = acc{j}")
        } else {
            format!("out[ob + i{j}] = acc{j} * inv")
        };
        z.line(&format!("if i{j} < p.d {{\n{store}\n}}"));
    }
    z.line("}");
    z.s
}

/// Quantizing cache writer for `format` (int8 keys, int8 or int4 values; f16 has its own): one
/// thread per (token, 32-value group), keys rotated by the 32-point Hadamard transform, int4
/// values too. Buffers `k, v, kc, vc, meta, table`; scalars `count, kvd, maxp, ring` with `count`
/// the groups; block 256; grid `ceil(count / 256)`. `None` for f16.
#[cfg_attr(not(test), expect(dead_code))]
pub(in crate::gpu) fn store_kv(format: KvFormat) -> Option<String> {
    let (kb, vb) = bits(format);
    if kb == 16 {
        return None;
    }
    let mut z = Zsl::new();
    z.line(
        "push P { count: u32, kvd: u32, maxp: u32, ring: u32 }
@workgroup_size(256)
kernel store_kv(k: device buffer<f32>, v: device buffer<f32>, kc: device mut buffer<u32>, vc: device mut buffer<u32>, meta: device buffer<u32>, table: device buffer<u32>, p: P, id: global_id) {
let live = id.x < p.count
let i = min(id.x, p.count - 1u)
let groups = p.kvd / 32u
let row = i / groups
let hd = i % groups
let pos0 = meta[row * 2u]
let pos = select(p.ring > 0u, pos0 % max(p.ring, 1u), pos0)
let slot = table[meta[row * 2u + 1u] * p.maxp + pos / 64u] * 64u + pos % 64u
let src = row * p.kvd + hd * 32u",
    );
    for (buf, dst, b, rotate) in [("k", "kc", kb, true), ("v", "vc", vb, vb == 4)] {
        let x = names(&format!("{buf}x"), 32);
        for (j, xj) in x.iter().enumerate() {
            z.line(&format!("let {xj} = {buf}[src + {j}u]"));
        }
        if rotate {
            had(&mut z, &x, "0u");
        }
        z.line(&format!(
            "let {buf}amax: f32 = 0.0\nlet {buf}big: f32 = 0.0"
        ));
        for xj in &x {
            z.line(&format!(
                "let {xj}a = abs({xj})
let {xj}g = {xj}a > {buf}amax
{buf}big = select({xj}g, {xj}, {buf}big)
{buf}amax = select({xj}g, {xj}a, {buf}amax)"
            ));
        }
        let data = if b == 8 { "p.kvd" } else { "p.kvd / 2u" };
        z.line(&format!(
            "let {buf}base = slot * (({data} + p.kvd / 16u) / 4u)"
        ));
        if b == 8 {
            z.line(&format!(
                "let {buf}s = f16_round(max({buf}amax, 0.001) / 127.0)"
            ));
            for w in 0..8 {
                let bytes: Vec<String> = (0..4)
                    .map(|k| {
                        format!(
                            "((u32(clamp(round_even({x} / {buf}s), -127.0, 127.0) + 256.0) & 255u) << {sh}u)",
                            x = x[4 * w + k],
                            sh = 8 * k
                        )
                    })
                    .collect();
                z.line(&format!("let {buf}w{w} = {}", bytes.join(" | ")));
            }
        } else {
            z.line(&format!(
                "let {buf}s = f16_round(select({buf}amax < 0.001, 0.000125, {buf}big / -8.0))"
            ));
            for w in 0..4 {
                let nibs: Vec<String> = (0..8)
                    .map(|k| {
                        format!(
                            "(u32(clamp(round_even({x} / {buf}s), -8.0, 7.0) + 8.0) << {sh}u)",
                            x = x[8 * w + k],
                            sh = 4 * k
                        )
                    })
                    .collect();
                z.line(&format!("let {buf}w{w} = {}", nibs.join(" | ")));
            }
        }
        let words = b;
        z.line(&format!(
            "let {buf}n = subgroup_shuffle_xor({buf}s, 1u)
if live {{"
        ));
        for w in 0..words {
            z.line(&format!(
                "{dst}[{buf}base + hd * {words}u + {w}u] = {buf}w{w}"
            ));
        }
        z.line(&format!(
            "if hd % 2u == 0u {{
{dst}[{buf}base + ({data} + 2u * hd) / 4u] = pack_f16x2({buf}s, {buf}n)
}}
}}"
        ));
    }
    z.line("}");
    Some(z.s)
}
