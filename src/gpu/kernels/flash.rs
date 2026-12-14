//! ZSL text for attention over the paged KV cache, one generator per kernel family, lowered at
//! runtime for the device that runs it. Each matches the buffers, scalars, workgroup size and grid
//! of the native kernel of the same name.

use zengpu::hal::{ComputeCaps, DType};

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

/// Query rows and keys a prefill block takes, and whether it runs on matrix units.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct Tile {
    d: u32,
    rows: u32,
    keys: u32,
    mma: bool,
}

/// Shared memory a static ZSL array may take on every backend.
const SHARED_LIMIT: u32 = 48 * 1024;

impl Tile {
    /// A tile of `rows` queries over `keys` keys at a time for head dim `d`, or `None` when the
    /// shape does not fit the kernel: `d` a multiple of 32 up to 512, `keys` a power of two from
    /// 4 to 32, `rows` a multiple of 8; on matrix units both multiples of 16 with the 16x16 score
    /// and output fragments spread evenly over 8 waves.
    #[cfg_attr(not(test), expect(dead_code))]
    pub fn new(d: u32, rows: u32, keys: u32, mma: bool) -> Option<Self> {
        let t = Self { d, rows, keys, mma };
        let base = d.is_multiple_of(32)
            && (32..=512).contains(&d)
            && keys.is_power_of_two()
            && (4..=32).contains(&keys)
            && rows.is_multiple_of(8)
            && rows > 0
            && rows <= 256;
        let fits = if mma {
            let (rg, nk) = (rows / 16, keys / 16);
            let jobs = rg * nk;
            rows.is_multiple_of(16)
                && keys.is_multiple_of(16)
                && (rg * d / 16).is_multiple_of(8)
                && if jobs <= 8 {
                    8 % jobs == 0 && (d / (8 / jobs)).is_multiple_of(16)
                } else {
                    jobs.is_multiple_of(8) && nk.is_multiple_of(jobs / 8)
                }
        } else {
            true
        };
        (base && fits && t.shared_bytes() <= SHARED_LIMIT).then_some(t)
    }

    /// The largest tile for head dim `d` whose shared memory `caps` has, on matrix units when
    /// it has 16x16x16 f16 ones on 32-lane subgroups.
    #[cfg_attr(not(test), expect(dead_code))]
    pub fn pick(d: u32, caps: &ComputeCaps) -> Option<Self> {
        let mma = caps.mma.iter().any(|s| {
            (s.m, s.n, s.k, s.a, s.b, s.acc, s.subgroup)
                == (16, 16, 16, DType::F16, DType::F16, DType::F32, 32)
        });
        let shapes: &[(u32, u32)] = if mma {
            &[(64, 32), (64, 16), (32, 16), (16, 16)]
        } else {
            &[
                (64, 8),
                (32, 16),
                (32, 8),
                (16, 16),
                (16, 8),
                (8, 8),
                (8, 4),
            ]
        };
        shapes
            .iter()
            .filter_map(|&(rows, keys)| Self::new(d, rows, keys, mma))
            .find(|t| t.shared_bytes() <= caps.shared_bytes)
    }

    /// Query rows per block: the grid is `[heads, ceil(n / rows), 1]`.
    #[cfg_attr(not(test), expect(dead_code))]
    pub fn rows(self) -> u32 {
        self.rows
    }

    pub fn shared_bytes(self) -> u32 {
        let (d, r, kt) = (self.d, self.rows, self.keys);
        if self.mma {
            let frags = 8 * (r / 16 * kt / 16).div_ceil(8);
            2 * (2 * kt).max(r) * (d + 8) + 4 * (frags * 256 + r * (kt + 8) + 2 * r)
        } else {
            4 * (r * d + kt * (2 * d + 1) + r * kt + 2 * r)
        }
    }
}

const PREFILL_PUSH: &str = "toff: u32, pos0: u32, n: u32, heads: u32, group: u32, kv_stride: u32, scale: f32, window: u32, ring: u32, first: u32, words: u32, top: u32";

/// Causal flash-attention prefill over `format` rows for one query tile per block of 256: key
/// tiles stream through shared memory under an online softmax. Quantized keys meet queries
/// rotated like them; int4 values are rotated back as they are staged.
///
/// Buffers `q, keys, values, out, table, keep`; scalars `toff, pos0, n, heads, group, kv_stride,
/// scale, window, ring, first, words, top`; grid `[heads, ceil(n / tile.rows()), 1]`.
#[cfg_attr(not(test), expect(dead_code))]
pub(in crate::gpu) fn attention_prefill(format: KvFormat, tile: Tile) -> String {
    let (kb, vb) = bits(format);
    let Tile {
        d,
        rows: r,
        keys: kt,
        mma,
    } = tile;
    let mut z = Zsl::new();
    z.line(&format!(
        "push P {{ {PREFILL_PUSH} }}
@workgroup_size(256)
kernel attention_prefill(q: device buffer<f32>, keys: device buffer<u32>, values: device buffer<u32>, out: device mut buffer<f32>, table: device buffer<u32>, keep: device buffer<u32>, p: P) {{"
    ));
    let (ldk, ldv, ldp, kbuf, vbuf, vo) = if mma {
        z.line(&format!(
            "shared kvs: array<f16, {k}>
shared sx: array<f32, {x}>
shared ps: array<f32, {pp}>",
            k = (2 * kt).max(r) * (d + 8),
            x = 256 * 8 * (r / 16 * kt / 16).div_ceil(8),
            pp = r * (kt + 8),
        ));
        (d + 8, d + 8, kt + 8, "kvs", "kvs", kt * (d + 8))
    } else {
        z.line(&format!(
            "shared qs: array<f32, {q}>
shared ks: array<f32, {k}>
shared vs: array<f32, {v}>
shared ps: array<f32, {pp}>",
            q = r * d,
            k = kt * (d + 1),
            v = kt * d,
            pp = r * kt,
        ));
        (d + 1, d, kt, "ks", "vs", 0)
    };
    z.line(&format!(
        "shared rc: array<f32, {r}>
shared rl: array<f32, {r}>
let tid = local_id().x
let lane = tid % 32u
let wave = tid / 32u
let h = group_id().x
let q0 = group_id().y * {r}u
let kv = (h / p.group) * {d}u
let kend = p.pos0 + min(q0 + {r}u, p.n)
let fpos = p.pos0 + q0
let cstart = select(p.window > 0u && fpos + 1u > p.window, ((fpos + 1u - p.window) / {kt}u) * {kt}u, 0u)
let tiles = (kend - cstart + {kt1}u) / {kt}u
let qscale = p.scale",
        kt1 = kt - 1,
    ));
    let stage_q = |z: &mut Zsl, rows: u32, row0: u32, dst: &str, ld: u32| {
        let total = rows * d / 8;
        for c in 0..total.div_ceil(256) {
            let n = format!("q{row0}_{c}");
            z.line(&format!(
                "let {n}e = tid + {o}u
let {n}l = {n}e < {total}u
let {n}r = min({n}e / {dc}u, {rl}u)
let {n}j = ({n}e % {dc}u) * 8u
let {n}ok = {n}l && q0 + {row0}u + {n}r < p.n
let {n}s = ((p.first + min(q0 + {row0}u + {n}r, p.n - 1u)) * p.heads + h) * {d}u + {n}j",
                o = c * 256,
                dc = d / 8,
                rl = rows - 1
            ));
            let x = names(&format!("{n}x"), 8);
            for (i, xi) in x.iter().enumerate() {
                z.line(&format!(
                    "let {xi} = select({n}ok, q[{n}s + {i}u] * qscale, 0.0)"
                ));
            }
            if kb != 16 {
                had(z, &x, "tid");
            }
            z.line(&format!("if {n}l {{"));
            for (i, xi) in x.iter().enumerate() {
                z.line(&format!("{dst}[{n}r * {ld}u + {n}j + {i}u] = {xi}"));
            }
            z.line("}");
        }
    };
    let (rg, nk) = (r / 16, kt / 16);
    let (sd, jw) = if mma {
        let jobs = rg * nk;
        if jobs <= 8 {
            (8 / jobs, 1)
        } else {
            (1, jobs / 8)
        }
    } else {
        (1, 1)
    };
    let fq = d / sd / 16;
    if mma {
        z.line(&format!(
            "let job0 = wave * {jw}u
let wrg = job0 / {per}u
let wd0 = (job0 % {sd}u) * {dq}u",
            per = nk * sd,
            dq = d / sd
        ));
        stage_q(&mut z, r, 0, "kvs", ldk);
        z.line("barrier()");
        for f in 0..fq {
            z.line(&format!(
                "let qa{f}: frag<f16, 16, 16, a> = frag_load_a(kvs, wrg * {o1}u + wd0 + {o2}u, {ldk}u)",
                o1 = 16 * ldk,
                o2 = f * 16
            ));
        }
        z.line("barrier()");
    } else {
        stage_q(&mut z, r, 0, "qs", d);
    }
    let rp = 256 / kt;
    let sp = r.div_ceil(rp);
    z.line(&format!("let sk = tid % {kt}u"));
    for i in 0..sp {
        z.line(&format!(
            "let sr{i} = min(tid / {kt}u + {o}u, {rl}u)
let sv{i} = tid / {kt}u + {o}u < {r}u
let sq{i} = p.pos0 + q0 + sr{i}
let sd{i} = p.top == {NO_TOP} || (sq{i} + 1u) / 4u <= p.top
let sf{i} = ((sq{i} + 1u) / 4u) * 4u
let sb{i} = select(sd{i}, 0u, (p.first + min(q0 + sr{i}, p.n - 1u)) * p.words)
let m{i}: f32 = {NEG}
let l{i}: f32 = 0.0",
            o = i * rp,
            rl = r - 1
        ));
    }
    let (orows, ocols) = if mma {
        (rg * d / 16 / 8, 8)
    } else {
        (r / 8, d / 32)
    };
    for i in 0..orows {
        if mma {
            z.line(&format!(
                "let pj{i} = wave * {orows}u + {i}u\nlet pg{i} = pj{i} / {fd}u\nlet pc{i} = pj{i} % {fd}u",
                fd = d / 16
            ));
        } else {
            z.line(&format!("let or{i} = wave + {o}u", o = 8 * i));
        }
        for j in 0..ocols {
            z.line(&format!("let o{i}_{j}: f32 = 0.0"));
        }
    }
    z.line(&format!(
        "for it in 0..tiles {{\nlet c = cstart + it * {kt}u"
    ));
    let total = kt * d / 8;
    for c in 0..total.div_ceil(256) {
        let z = &mut z;
        z.line(&format!(
            "let ce{c} = tid + {o}u
let cl{c} = ce{c} < {total}u
let kt{c} = min(ce{c} / {dc}u, {kl}u)
let kj{c} = (ce{c} % {dc}u) * 8u
let kat{c} = kv + kj{c}",
            o = c * 256,
            dc = d / 8,
            kl = kt - 1
        ));
        slot(
            z,
            &format!("kslot{c}"),
            &format!("min(c + kt{c}, kend - 1u)"),
            "p.toff",
        );
        let (kx, vx) = (names(&format!("kx{c}_"), 8), names(&format!("vx{c}_"), 8));
        let at = format!("kat{c}");
        let sl = format!("kslot{c}");
        kv_load(z, kb, "keys", &sl, &at, "p.kv_stride", &kx);
        kv_load(z, vb, "values", &sl, &at, "p.kv_stride", &vx);
        if vb == 4 {
            had(z, &vx, "tid");
        }
        z.line(&format!("if cl{c} {{"));
        for i in 0..8 {
            z.line(&format!(
                "{kbuf}[kt{c} * {ldk}u + kj{c} + {i}u] = kx{c}_{i}\n{vbuf}[{vo}u + kt{c} * {ldv}u + kj{c} + {i}u] = vx{c}_{i}"
            ));
        }
        z.line("}");
    }
    z.line("barrier()");
    if mma {
        for jj in 0..jw {
            z.line(&format!(
                "let jb{jj} = job0 + {jj}u
let jn{jj} = (jb{jj} / {sd}u) % {nk}u
let sa{jj}: frag<f32, 16, 16, acc> = frag_zero_acc()"
            ));
            for f in 0..fq {
                z.line(&format!(
                    "let kf{jj}_{f}: frag<f16, 16, 16, b> = frag_load_b_t(kvs, jn{jj} * {o1}u + wd0 + {o2}u, {ldk}u)
sa{jj} = mma(qa{f}, kf{jj}_{f}, sa{jj})",
                    o1 = 16 * ldk,
                    o2 = f * 16
                ));
            }
            z.line(&format!("frag_store(sx, jb{jj} * 256u, 16u, sa{jj})"));
        }
        z.line("barrier()");
    }
    for i in 0..sp {
        z.line(&format!("let t{i} = c + sk"));
        if mma {
            let parts: Vec<String> = (0..sd)
                .map(|ds| {
                    format!(
                        "sx[((sr{i} / 16u * {nk}u + sk / 16u) * {sd}u + {ds}u) * 256u + (sr{i} % 16u) * 16u + sk % 16u]"
                    )
                })
                .collect();
            z.line(&format!("let s{i} = {}", parts.join(" + ")));
        } else {
            z.line(&format!(
                "let s{i}: f32 = 0.0
for di in 0..{d} {{
s{i} = s{i} + qs[sr{i} * {d}u + di] * ks[sk * {ldk}u + di]
}}"
            ));
        }
        z.line(&format!(
            "let ok{i} = t{i} <= sq{i} && t{i} < kend && (p.window == 0u || sq{i} - t{i} < p.window) && {kept}
let x{i} = select(ok{i}, s{i}, {NEG})",
            kept = kept(&format!("t{i}"), &format!("sd{i}"), &format!("sf{i}"), &format!("sb{i}"))
        ));
        lane_reduce(&mut z, &format!("x{i}"), kt, "max");
        z.line(&format!(
            "let mn{i} = max(m{i}, x{i})
let cr{i} = fast_exp(m{i} - mn{i})
let e{i} = select(ok{i}, fast_exp(s{i} - mn{i}), 0.0)
let es{i} = e{i}"
        ));
        lane_reduce(&mut z, &format!("es{i}"), kt, "+");
        z.line(&format!(
            "l{i} = l{i} * cr{i} + es{i}
m{i} = mn{i}
if sv{i} {{
ps[sr{i} * {ldp}u + sk] = e{i}
if sk == 0u {{
rc[sr{i}] = cr{i}
}}
}}"
        ));
    }
    z.line("barrier()");
    if mma {
        let cpw = orows;
        for cf in 0..cpw {
            z.line(&format!(
                "let pa{cf}: frag<f32, 16, 16, acc> = frag_zero_acc()"
            ));
            for kk in 0..nk {
                z.line(&format!(
                    "let pp{cf}_{kk}: frag<f16, 16, 16, a> = frag_load_a(ps, pg{cf} * {o1}u + {o2}u, {ldp}u)
let pv{cf}_{kk}: frag<f16, 16, 16, b> = frag_load_b(kvs, {o3}u + pc{cf} * 16u, {ldv}u)
pa{cf} = mma(pp{cf}_{kk}, pv{cf}_{kk}, pa{cf})",
                    o1 = 16 * ldp,
                    o2 = kk * 16,
                    o3 = vo + kk * 16 * ldv
                ));
            }
            z.line(&format!(
                "frag_store(sx, wave * 256u, 16u, pa{cf})\nbarrier()"
            ));
            for e in 0..8 {
                z.line(&format!(
                    "o{cf}_{e} = o{cf}_{e} * rc[pg{cf} * 16u + lane / 16u + {r2}u] + sx[wave * 256u + lane + {o}u]",
                    r2 = 2 * e,
                    o = 32 * e
                ));
            }
            z.line("barrier()");
        }
    } else {
        for i in 0..orows {
            z.line(&format!("let oc{i} = rc[or{i}]"));
            for j in 0..ocols {
                z.line(&format!("o{i}_{j} = o{i}_{j} * oc{i}"));
            }
        }
        z.line(&format!("for k in 0..{kt} {{"));
        for i in 0..orows {
            z.line(&format!("let pk{i} = ps[or{i} * {ldp}u + k]"));
            for j in 0..ocols {
                z.line(&format!(
                    "o{i}_{j} = o{i}_{j} + pk{i} * vs[k * {ldv}u + lane + {o}u]",
                    o = 32 * j
                ));
            }
        }
        z.line("}\nbarrier()");
    }
    z.line("}");
    for i in 0..sp {
        z.line(&format!("if sv{i} && sk == 0u {{\nrl[sr{i}] = l{i}\n}}"));
    }
    z.line("barrier()");
    let store = |z: &mut Zsl, row: &str, col: &str, val: &str| {
        z.line(&format!(
            "if q0 + {row} < p.n {{\nout[((p.first + q0 + {row}) * p.heads + h) * {d}u + {col}] = {val} / rl[{row}]\n}}"
        ));
    };
    for i in 0..orows {
        for j in 0..ocols {
            if mma {
                let row = format!("(pg{i} * 16u + lane / 16u + {}u)", 2 * j);
                let col = format!("pc{i} * 16u + lane % 16u");
                store(&mut z, &row, &col, &format!("o{i}_{j}"));
            } else {
                store(
                    &mut z,
                    &format!("or{i}"),
                    &format!("lane + {}u", 32 * j),
                    &format!("o{i}_{j}"),
                );
            }
        }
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
