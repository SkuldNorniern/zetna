/// Whether key `t` falls in a full block of four the sparse selection
/// `kr` (a bit per block, null when the row attends densely) left out;
/// keys past the `nv` full blocks are the row's own partial block.
__device__ __forceinline__ bool qsa_drop(const unsigned int* kr, unsigned int t, unsigned int nv) {
    return kr && t < nv * 4 && !((kr[t >> 7] >> ((t >> 2) & 31)) & 1u);
}

/// Selection row of query `row` at sequence length `len`, or null when it
/// sees at most `top` full blocks and so keeps them all.
__device__ __forceinline__ const unsigned int* qsa_row(const unsigned int* keep, unsigned int row,
                                                        unsigned int len, unsigned int words,
                                                        unsigned int top) {
    return top != 0xffffffffu && len / 4 > top ? keep + (size_t)row * words : nullptr;
}

extern "C" __global__ __launch_bounds__(128) void attention(
    const float* q, const f16* keys, const f16* values, float* out, float* part,
    const unsigned int* table, const unsigned int* keep, unsigned int toff, unsigned int pos0,
    unsigned int d, unsigned int heads, unsigned int group, unsigned int kv_stride,
    unsigned int split, float scale, unsigned int window, unsigned int ring, unsigned int first,
    unsigned int words, unsigned int top) {
    __shared__ float qs[512];
    __shared__ float sc[128];
    __shared__ float red[128];
    unsigned int h = blockIdx.x, r = blockIdx.y, z = blockIdx.z, tid = threadIdx.x;
    q += (size_t)first * heads * d;
    out += (size_t)first * heads * d;
    unsigned int len = pos0 + r + 1;
    unsigned int lo = window && len > window ? len - window : 0;
    const unsigned int* kr = qsa_row(keep, first + r, len, words, top);
    unsigned int nv = len / 4;
    unsigned int begin = max(lo, z * split);
    unsigned int end = min(len, z * split + split);
    unsigned int kv = (h / group) * d;
    const unsigned int* tab = table + toff;
    const float* qh = q + ((size_t)r * heads + h) * d;
    for (unsigned int i = tid; i < d; i += 128) qs[i] = qh[i];
    __syncthreads();
    float m = -ZINF, l = 0.f;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (unsigned int c = begin; c < end; c += 128) {
        unsigned int t = c + tid;
        float s = -ZINF;
        bool live = t < end && !qsa_drop(kr, t, nv);
        if (live) {
            const f16* k = keys + KV_ROW(tab, KV_SLOT(t, ring)) * kv_stride + kv;
            s = 0.f;
            for (unsigned int i = 0; i < d; ++i) s += qs[i] * (float)k[i];
            s *= scale;
        }
        float mn = fmaxf(m, block_reduce(s, red, true));
        float p = live ? __expf(s - mn) : 0.f;
        sc[tid] = p;
        float corr = m == -ZINF ? 0.f : __expf(m - mn);
        l = l * corr + block_reduce(p, red, false);
        unsigned int span = min(128u, end - c);
        for (int j = 0; j < 4; ++j) {
            unsigned int i = tid + j * 128;
            if (i >= d) break;
            float a = acc[j] * corr;
            for (unsigned int u = 0; u < span; ++u)
                a += sc[u] * (float)values[KV_ROW(tab, KV_SLOT(c + u, ring)) * kv_stride + kv + i];
            acc[j] = a;
        }
        m = mn;
        __syncthreads();
    }
    if (gridDim.z == 1) {
        float inv = 1.f / l;
        for (int j = 0; j < 4; ++j) {
            unsigned int i = tid + j * 128;
            if (i < d) out[((size_t)r * heads + h) * d + i] = acc[j] * inv;
        }
        return;
    }
    float* dst = part + ((size_t)(r * heads + h) * gridDim.z + z) * (d + 2);
    if (tid == 0) {
        dst[0] = m;
        dst[1] = l;
    }
    for (int j = 0; j < 4; ++j) {
        unsigned int i = tid + j * 128;
        if (i < d) dst[2 + i] = acc[j];
    }
}

extern "C" __global__ __launch_bounds__(128) void attention_combine(
    const float* part, float* out, unsigned int d, unsigned int heads, unsigned int splits) {
    __shared__ float top, total;
    unsigned int h = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    const float* src = part + (size_t)(r * heads + h) * splits * (d + 2);
    if (tid < 32) {
        float m = -ZINF;
        for (unsigned int z = tid; z < splits; z += 32) m = fmaxf(m, src[z * (d + 2)]);
        for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, SHFL_XOR(m, off, 32));
        float l = 0.f;
        for (unsigned int z = tid; z < splits; z += 32) {
            float mz = src[z * (d + 2)];
            l += mz == -ZINF ? 0.f : src[z * (d + 2) + 1] * __expf(mz - m);
        }
        for (int off = 16; off > 0; off >>= 1) l += SHFL_XOR(l, off, 32);
        if (tid == 0) {
            top = m;
            total = l;
        }
    }
    __syncthreads();
    float m = top, inv = 1.f / total;
    for (unsigned int i = tid; i < d; i += 128) {
        float a = 0.f;
        for (unsigned int z = 0; z < splits; ++z) {
            float mz = src[z * (d + 2)];
            if (mz != -ZINF) a += src[z * (d + 2) + 2 + i] * __expf(mz - m);
        }
        out[((size_t)r * heads + h) * d + i] = a * inv;
    }
}

/// Orthonormal 32-point Walsh-Hadamard transform of the 32-value groups of a
/// wave whose lanes hold `V` consecutive values each. kv8 keys are stored
/// rotated by it, which spreads outlier channels over their group; queries
/// get the same rotation so their dot products are unchanged.
template <int V>
__device__ __forceinline__ void had32_lanes(float* x, unsigned int lane) {
#pragma unroll
    for (int h = 1; h < V && h < 32; h <<= 1)
#pragma unroll
        for (int i = 0; i < V; ++i)
            if (!(i & h)) {
                float a = x[i], b = x[i + h];
                x[i] = a + b;
                x[i + h] = a - b;
            }
#pragma unroll
    for (int m = 1; m * V < 32; m <<= 1)
#pragma unroll
        for (int i = 0; i < V; ++i) {
            float o = SHFL_XOR(x[i], m, 32);
            x[i] = (lane & m) ? o - x[i] : x[i] + o;
        }
#pragma unroll
    for (int i = 0; i < V; ++i) x[i] *= 0.17677669529663687f;
}

/// Bytes of one cached row of `kvd` values at `B` bits: f16, or int8 or
/// int4 (two per byte, low nibble first, stored biased by 8) followed by one
/// f16 scale per 32 values.
template <int B>
__device__ __forceinline__ size_t kv_row(unsigned int kvd) {
    return B == 16 ? 2 * (size_t)kvd : (size_t)kvd * B / 8 + kvd / 16;
}

/// Reads `V` values at `at` of cache row `slot`, dequantized in registers.
template <int B, int V>
__device__ __forceinline__ void kv_load(const f16* cache, size_t slot, unsigned int kvd,
                                        unsigned int at, float* out) {
    if constexpr (B == 16) {
        const f16* r = cache + slot * kvd + at;
        for (int i = 0; i < V; ++i) out[i] = (float)r[i];
    } else {
        const unsigned char* b = (const unsigned char*)cache + slot * kv_row<B>(kvd);
        float s = (float)*(const f16*)(b + (size_t)kvd * B / 8 + 2 * (at / 32));
        if constexpr (B == 8) {
            const signed char* c = (const signed char*)b + at;
            for (int i = 0; i < V; ++i) out[i] = (float)c[i] * s;
        } else {
            constexpr int N = V >= 8 ? V / 8 : 1;
            unsigned int w[N];
            if constexpr (V >= 8)
                for (int j = 0; j < N; ++j) w[j] = ((const unsigned int*)(b + at / 2))[j];
            else
                w[0] = *(const unsigned short*)(b + at / 2);
            float z = -8.f * s;
            for (int i = 0; i < V; ++i) out[i] = fmaf((float)((w[i / 8] >> (4 * (i % 8))) & 15u), s, z);
        }
    }
}

template <int B>
__device__ __forceinline__ h8 kv_h8(const f16* cache, size_t slot, unsigned int kvd, unsigned int at) {
    if constexpr (B == 16) {
        return *(const h8*)&cache[slot * kvd + at];
    } else {
        float v[8];
        kv_load<B, 8>(cache, slot, kvd, at, v);
        h8 r;
        for (int i = 0; i < 8; ++i) r[i] = (f16)v[i];
        return r;
    }
}

/// One block per (kv head, run of up to G of its query heads, split).
template <int D, int G, int KB, int VB>
__device__ void attention_decode(
    const float* q, const f16* keys, const f16* values, float* out, float* part,
    const unsigned int* meta, const unsigned int* table, const unsigned int* keep,
    unsigned int maxp, unsigned int heads, unsigned int group, unsigned int kv_stride,
    unsigned int split, float scale, unsigned int window, unsigned int ring, unsigned int words,
    unsigned int top) {
    constexpr int V = D / 32;
    __shared__ float merge[4][G][D + 2];
    unsigned int runs = (group + G - 1) / G;
    unsigned int kvh = blockIdx.x / runs, g0 = blockIdx.x % runs * G;
    unsigned int r = blockIdx.y, z = blockIdx.z, tid = threadIdx.x;
    unsigned int lane = tid & 31, wave = tid >> 5;
    unsigned int len = meta[2 * r] + 1;
    unsigned int lo = window && len > window ? len - window : 0;
    const unsigned int* kr = qsa_row(keep, r, len, words, top);
    unsigned int nv = len / 4;
    unsigned int begin = lo + z * split, end = min(len, begin + split);
    unsigned int count = min((unsigned int)G, group - g0);
    const unsigned int* tab = table + meta[2 * r + 1] * maxp;
    q += (size_t)r * heads * D;
    out += (size_t)r * heads * D;
    part += (size_t)r * heads * gridDim.z * (D + 2);
    unsigned int kv = kvh * D + lane * V;
    unsigned int h0 = kvh * group + g0;
    float qv[G][V], acc[G][V], m[G], l[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        m[g] = -ZINF;
        l[g] = 0.f;
        for (int i = 0; i < V; ++i) {
            acc[g][i] = 0.f;
            qv[g][i] = g < (int)count ? q[(size_t)(h0 + g) * D + lane * V + i] * scale : 0.f;
        }
        if constexpr (KB != 16) had32_lanes<V>(qv[g], lane);
    }
    for (unsigned int t = begin + wave; t < end; t += 4) {
        if (qsa_drop(kr, t, nv)) continue;
        float k[V], v[V];
        size_t slot = KV_ROW(tab, KV_SLOT(t, ring));
        kv_load<KB, V>(keys, slot, kv_stride, kv, k);
        kv_load<VB, V>(values, slot, kv_stride, kv, v);
#pragma unroll
        for (int g = 0; g < G; ++g) {
            if (g >= (int)count) continue;
            float s = 0.f;
            for (int i = 0; i < V; ++i) s += qv[g][i] * k[i];
            for (int off = 16; off > 0; off >>= 1) s += SHFL_XOR(s, off, 32);
            float mn = fmaxf(m[g], s);
            float corr = __expf(m[g] - mn);
            float p = __expf(s - mn);
            l[g] = l[g] * corr + p;
            for (int i = 0; i < V; ++i) acc[g][i] = acc[g][i] * corr + p * v[i];
            m[g] = mn;
        }
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
        if (g >= (int)count) continue;
        if constexpr (VB == 4) had32_lanes<V>(acc[g], lane);
        if (lane == 0) {
            merge[wave][g][0] = m[g];
            merge[wave][g][1] = l[g];
        }
        for (int i = 0; i < V; ++i) merge[wave][g][2 + lane * V + i] = acc[g][i];
    }
    __syncthreads();
    for (unsigned int g = wave; g < count; g += 4) {
        float mm = -ZINF;
        for (int w = 0; w < 4; ++w) mm = fmaxf(mm, merge[w][g][0]);
        float ll = 0.f, sc[4];
        for (int w = 0; w < 4; ++w) {
            sc[w] = merge[w][g][0] == -ZINF ? 0.f : __expf(merge[w][g][0] - mm);
            ll += merge[w][g][1] * sc[w];
        }
        unsigned int h = h0 + g;
        float* dst = gridDim.z == 1 ? nullptr : part + ((size_t)h * gridDim.z + z) * (D + 2);
        if (dst && lane == 0) {
            dst[0] = mm;
            dst[1] = ll;
        }
        for (unsigned int i = lane; i < D; i += 32) {
            float a = 0.f;
            for (int w = 0; w < 4; ++w) a += merge[w][g][2 + i] * sc[w];
            if (dst)
                dst[2 + i] = a;
            else
                out[(size_t)h * D + i] = a / ll;
        }
    }
}

#define DECODE(NAME, D, G, KB, VB)                                                                    \
    extern "C" __global__ __launch_bounds__(128) void NAME(                                       \
        const float* q, const f16* keys, const f16* values, float* out, float* part,              \
        const unsigned int* meta, const unsigned int* table, const unsigned int* keep,            \
        unsigned int maxp, unsigned int heads, unsigned int group, unsigned int kv_stride,        \
        unsigned int split, float scale, unsigned int window, unsigned int ring,                  \
        unsigned int words, unsigned int top) {                                                   \
        attention_decode<D, G, KB, VB>(q, keys, values, out, part, meta, table, keep, maxp,       \
                                       heads, group, kv_stride, split, scale, window, ring,       \
                                       words, top);                                               \
    }
#define DECODES(TAG, KB, VB)                                                                      \
    DECODE(attention_decode##TAG##_128_8, 128, 8, KB, VB)                                         \
    DECODE(attention_decode##TAG##_256_8, 256, 8, KB, VB)                                         \
    DECODE(attention_decode##TAG##_256_2, 256, 2, KB, VB)                                         \
    DECODE(attention_decode##TAG##_512_4, 512, 4, KB, VB)
DECODES(, 16, 16)
DECODES(8, 8, 8)
DECODES(84, 8, 4)

#if ZETNA_WMMA
template <int OFF>
__device__ __forceinline__ float xor16(float v) {
    return __builtin_bit_cast(
        float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x160 | OFF, 0xf, 0xf, false));
}

/// Causal prefill attention: 8 waves, each S of them splitting one 16-row
/// query tile's head dim, over key tiles of KT.
template <int D, int S, int KT, int KB, int VB>
__device__ void attention_wmma(
    const float* q, const f16* keys, const f16* values, float* out,
    const unsigned int* table, const unsigned int* keep, unsigned int toff, unsigned int pos0,
    unsigned int n, unsigned int heads, unsigned int group, unsigned int kv_stride, float scale,
    unsigned int window, unsigned int ring, unsigned int words, unsigned int top) {
    constexpr int W = 8, F = D / (16 * S), T = W * 32, PER = KT * D / 8 / T, R = W / S * 16;
    constexpr int NK = KT / 16;
    __shared__ f16 ks[KT][D + 8];
    __shared__ f16 vt[D][KT + 8];
    __shared__ f16 ps[W][16][KT + 8];
    __shared__ float sx[W][NK][8][32];
    unsigned int h = blockIdx.x, q0 = blockIdx.y * R, tid = threadIdx.x;
    unsigned int lane = tid & 31, wave = tid >> 5, dh = wave % S, rg = wave / S;
    unsigned int qrow0 = q0 + rg * 16, d0 = dh * (D / S);
    unsigned int kvh = h / group, kv = kvh * D;
    const unsigned int* tab = table + toff;
    h8 qa[F];
    {
        unsigned int r = qrow0 + (lane & 15);
        float qf[F][8];
        for (int f = 0; f < F; ++f) {
            const float4* src = (const float4*)(q + ((size_t)r * heads + h) * D + d0 + f * 16 + (lane >> 4) * 8);
            float4 a = {}, b = {};
            if (r < n) {
                a = src[0];
                b = src[1];
            }
            float t[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            for (int i = 0; i < 8; ++i) qf[f][i] = t[i] * scale;
        }
        if constexpr (KB != 16) {
            for (int f = 0; f < F; ++f) {
                for (int h2 = 1; h2 < 8; h2 <<= 1)
                    for (int i = 0; i < 8; ++i)
                        if (!(i & h2)) {
                            float a = qf[f][i], b = qf[f][i + h2];
                            qf[f][i] = a + b;
                            qf[f][i + h2] = a - b;
                        }
                for (int i = 0; i < 8; ++i) {
                    float o = SHFL_XOR(qf[f][i], 16, 32);
                    qf[f][i] = (lane & 16) ? o - qf[f][i] : qf[f][i] + o;
                }
            }
            for (int f = 0; f < F; f += 2)
                for (int i = 0; i < 8; ++i) {
                    float a = qf[f][i], b = qf[f + 1][i];
                    qf[f][i] = (a + b) * 0.17677669529663687f;
                    qf[f + 1][i] = (a - b) * 0.17677669529663687f;
                }
        }
        for (int f = 0; f < F; ++f)
            for (int i = 0; i < 8; ++i) qa[f][i] = (f16)qf[f][i];
    }
    f8 o[F];
    for (int f = 0; f < F; ++f) o[f] = f8{};
    float mrow[8], lrow[8];
    for (int e = 0; e < 8; ++e) {
        mrow[e] = -ZINF;
        lrow[e] = 0.f;
    }
    unsigned int kend = pos0 + min(q0 + R, n);
    unsigned int wend = pos0 + min(qrow0 + 16, n);
    unsigned int first = pos0 + q0, wfirst = pos0 + qrow0;
    unsigned int cstart = window && first + 1 > window ? (first + 1 - window) / KT * KT : 0;
    unsigned int wlo = window && wfirst + 1 > window ? wfirst + 1 - window : 0;
    h8 rk[PER], rv[PER];
    auto load = [&](unsigned int c) {
        for (int p = 0; p < PER; ++p) {
            unsigned int e = tid + p * T, t = e / (D / 8), j = (e % (D / 8)) * 8;
            size_t kslot = KV_ROW(tab, KV_SLOT(min(c + t, kend - 1), ring));
            unsigned int tv = e % KT, jv = e / KT * 8;
            size_t vslot = KV_ROW(tab, KV_SLOT(min(c + tv, kend - 1), ring));
            rk[p] = kv_h8<KB>(keys, kslot, kv_stride, kv + j);
            rv[p] = kv_h8<VB>(values, vslot, kv_stride, kv + jv);
        }
    };
    load(cstart);
    for (unsigned int c = cstart; c < kend; c += KT) {
        __syncthreads();
        for (int p = 0; p < PER; ++p) {
            unsigned int e = tid + p * T, t = e / (D / 8), j = (e % (D / 8)) * 8;
            *(h8*)&ks[t][j] = rk[p];
            unsigned int tv = e % KT, jv = e / KT * 8;
            for (int x = 0; x < 8; ++x) vt[jv + x][tv] = rv[p][x];
        }
        __syncthreads();
        if (c + KT < kend) load(c + KT);
        bool live = c < wend && c + KT > wlo;
        f8 s[NK];
        if (live)
            for (int nf = 0; nf < NK; ++nf) {
                f8 acc = {};
                for (int f = 0; f < F; ++f) {
                    h8 b = *(const h8*)&ks[nf * 16 + (lane & 15)][d0 + f * 16 + (lane >> 4) * 8];
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(qa[f], b, acc);
                }
                s[nf] = acc;
                for (int e = 0; e < 8; ++e) sx[wave][nf][e][lane] = acc[e];
            }
        __syncthreads();
        if (!live) continue;
        for (int x = 1; x < S; ++x) {
            unsigned int other = rg * S + (dh + x) % S;
            for (int nf = 0; nf < NK; ++nf)
                for (int e = 0; e < 8; ++e) s[nf][e] += sx[other][nf][e][lane];
        }
        bool qsa = top != 0xffffffffu && (pos0 + n) / 4 > top;
        bool mask = c + KT > wfirst || window || qsa;
        float corr[8];
        for (int e = 0; e < 8; ++e) {
            unsigned int rr = (lane >> 4) * 8 + e;
            unsigned int qpos = wfirst + rr;
            const unsigned int* kr = qsa ? qsa_row(keep, qrow0 + rr, qpos + 1, words, top) : nullptr;
            float rmax = -ZINF;
            for (int nf = 0; nf < NK; ++nf) {
                unsigned int t = c + nf * 16 + (lane & 15);
                if (mask && (t > qpos || t >= kend || (window && qpos - t >= window) ||
                             qsa_drop(kr, t, (qpos + 1) / 4)))
                    s[nf][e] = -ZINF;
                rmax = fmaxf(rmax, s[nf][e]);
            }
            rmax = fmaxf(rmax, xor16<8>(rmax));
            rmax = fmaxf(rmax, xor16<4>(rmax));
            rmax = fmaxf(rmax, xor16<2>(rmax));
            rmax = fmaxf(rmax, xor16<1>(rmax));
            float mn = fmaxf(mrow[e], rmax);
            float cr = mn == -ZINF ? 1.f : __expf(mrow[e] - mn);
            float psum = 0.f;
            for (int nf = 0; nf < NK; ++nf) {
                float p = mn == -ZINF ? 0.f : __expf(s[nf][e] - mn);
                ps[wave][rr][nf * 16 + (lane & 15)] = (f16)p;
                psum += p;
            }
            psum += xor16<8>(psum);
            psum += xor16<4>(psum);
            psum += xor16<2>(psum);
            psum += xor16<1>(psum);
            lrow[e] = lrow[e] * cr + psum;
            mrow[e] = mn;
            corr[e] = cr;
        }
        for (int f = 0; f < F; ++f)
            for (int e = 0; e < 8; ++e) o[f][e] *= corr[e];
        for (int kk = 0; kk < NK; ++kk) {
            h8 pa = *(const h8*)&ps[wave][lane & 15][kk * 16 + (lane >> 4) * 8];
            for (int f = 0; f < F; ++f) {
                h8 v = *(const h8*)&vt[d0 + f * 16 + (lane & 15)][kk * 16 + (lane >> 4) * 8];
                o[f] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pa, v, o[f]);
            }
        }
    }
    if constexpr (VB == 4) {
        for (int f = 0; f < F; ++f)
            for (int m = 1; m < 16; m <<= 1)
                for (int e = 0; e < 8; ++e) {
                    float x = SHFL_XOR(o[f][e], m, 32);
                    o[f][e] = (lane & m) ? x - o[f][e] : o[f][e] + x;
                }
        for (int f = 0; f < F; f += 2)
            for (int e = 0; e < 8; ++e) {
                float a = o[f][e], b = o[f + 1][e];
                o[f][e] = (a + b) * 0.17677669529663687f;
                o[f + 1][e] = (a - b) * 0.17677669529663687f;
            }
    }
    for (int e = 0; e < 8; ++e) {
        unsigned int r = qrow0 + (lane >> 4) * 8 + e;
        if (r >= n) continue;
        float inv = 1.f / lrow[e];
        for (int f = 0; f < F; ++f)
            out[((size_t)r * heads + h) * D + d0 + f * 16 + (lane & 15)] = o[f][e] * inv;
    }
}

#define PREFILL(NAME, D, S, KT, KB, VB)                                                               \
    extern "C" __global__ __launch_bounds__(256) void NAME(                                       \
        const float* q, const f16* keys, const f16* values, float* out,                           \
        const unsigned int* table, const unsigned int* keep, unsigned int toff, unsigned int pos0, \
        unsigned int n, unsigned int heads, unsigned int group, unsigned int kv_stride,           \
        float scale, unsigned int window, unsigned int ring, unsigned int first,                  \
        unsigned int words, unsigned int top) {                                                   \
        size_t at = (size_t)first * heads * D;                                                    \
        attention_wmma<D, S, KT, KB, VB>(q + at, keys, values, out + at, table,                   \
                                         keep + (size_t)first * words, toff, pos0, n, heads,      \
                                         group, kv_stride, scale, window, ring, words, top);      \
    }
#define PREFILLS(TAG, KB, VB)                                                                     \
    PREFILL(attention_wmma##TAG##_128, 128, 2, 32, KB, VB)                                        \
    PREFILL(attention_wmma##TAG##_256, 256, 2, 32, KB, VB)                                        \
    PREFILL(attention_wmma##TAG##_512, 512, 4, 16, KB, VB)
PREFILLS(, 16, 16)
PREFILLS(8, 8, 8)
PREFILLS(84, 8, 4)
#endif

/// Quantizes 32 values to `B`-bit cache layout with one f16 scale: int8
/// symmetric in [-127, 127]; int4 scaled so the value of largest magnitude
/// maps to -8, giving all 16 levels.
template <int B>
__device__ void quant_group(const float* x, unsigned char* dst, f16* scale) {
    float amax = 0.f, big = 0.f;
    for (int i = 0; i < 32; ++i) {
        float a = fabsf(x[i]);
        if (a > amax) {
            amax = a;
            big = x[i];
        }
    }
    if constexpr (B == 8) {
        f16 s = (f16)(fmaxf(amax, 1e-3f) / 127.f);
        float sf = (float)s;
        for (int i = 0; i < 32; ++i)
            dst[i] = (unsigned char)(signed char)fminf(fmaxf(rintf(x[i] / sf), -127.f), 127.f);
        *scale = s;
    } else {
        f16 s = (f16)(amax < 1e-3f ? 1.25e-4f : big / -8.f);
        float sf = (float)s;
        unsigned int w[4] = {0u, 0u, 0u, 0u};
        for (int i = 0; i < 32; ++i) {
            float q = fminf(fmaxf(rintf(x[i] / sf), -8.f), 7.f) + 8.f;
            w[i / 8] |= (unsigned int)q << (4 * (i % 8));
        }
        for (int j = 0; j < 4; ++j) ((unsigned int*)dst)[j] = w[j];
        *scale = s;
    }
}

/// One thread per (token, 32-value group), written to the row layout of
/// `kv_row`: keys rotated by `had32_lanes`, int4 values rotated too.
template <int KB, int VB>
__device__ void store_kv_q(const float* k, const float* v, f16* kc, f16* vc,
                           const unsigned int* meta, const unsigned int* table, unsigned int count,
                           unsigned int kvd, unsigned int maxp, unsigned int ring) {
    unsigned int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= count) return;
    unsigned int groups = kvd / 32, row = i / groups, hd = i % groups;
    unsigned int pos = meta[row * 2];
    if (ring) pos %= ring;
    size_t page = table[meta[row * 2 + 1] * maxp + pos / KV_PAGE];
    size_t slot = page * KV_PAGE + pos % KV_PAGE;
    unsigned char* kb = (unsigned char*)kc + slot * kv_row<KB>(kvd);
    unsigned char* vb = (unsigned char*)vc + slot * kv_row<VB>(kvd);
    float x[32];
    const float* src = k + (size_t)row * kvd + hd * 32;
    for (int j = 0; j < 32; ++j) x[j] = src[j];
    had32_lanes<32>(x, 0);
    quant_group<KB>(x, kb + hd * 32 * KB / 8, (f16*)(kb + (size_t)kvd * KB / 8 + 2 * hd));
    src = v + (size_t)row * kvd + hd * 32;
    for (int j = 0; j < 32; ++j) x[j] = src[j];
    if constexpr (VB == 4) had32_lanes<32>(x, 0);
    quant_group<VB>(x, vb + hd * 32 * VB / 8, (f16*)(vb + (size_t)kvd * VB / 8 + 2 * hd));
}

#define STORE(NAME, KB, VB)                                                                       \
    extern "C" __global__ __launch_bounds__(256) void NAME(                                       \
        const float* k, const float* v, f16* kc, f16* vc, const unsigned int* meta,               \
        const unsigned int* table, unsigned int count, unsigned int kvd, unsigned int maxp,       \
        unsigned int ring) {                                                                      \
        store_kv_q<KB, VB>(k, v, kc, vc, meta, table, count, kvd, maxp, ring);                    \
    }
STORE(store_kv8, 8, 8)
STORE(store_kv84, 8, 4)
