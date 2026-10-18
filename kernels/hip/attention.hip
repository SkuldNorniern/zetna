extern "C" __global__ __launch_bounds__(128) void attention(
    const float* q, const f16* keys, const f16* values, float* out, float* part,
    const unsigned int* table, unsigned int toff, unsigned int pos0, unsigned int d,
    unsigned int heads, unsigned int group, unsigned int kv_stride, unsigned int split,
    float scale) {
    __shared__ float qs[512];
    __shared__ float sc[128];
    __shared__ float red[128];
    unsigned int h = blockIdx.x, r = blockIdx.y, z = blockIdx.z, tid = threadIdx.x;
    unsigned int len = pos0 + r + 1;
    unsigned int begin = z * split;
    unsigned int end = min(len, begin + split);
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
        if (t < end) {
            const f16* k = keys + KV_ROW(tab, t) * kv_stride + kv;
            s = 0.f;
            for (unsigned int i = 0; i < d; ++i) s += qs[i] * (float)k[i];
            s *= scale;
        }
        float mn = fmaxf(m, block_reduce(s, red, true));
        float p = t < end ? __expf(s - mn) : 0.f;
        sc[tid] = p;
        float corr = __expf(m - mn);
        l = l * corr + block_reduce(p, red, false);
        unsigned int span = min(128u, end - c);
        for (int j = 0; j < 4; ++j) {
            unsigned int i = tid + j * 128;
            if (i >= d) break;
            float a = acc[j] * corr;
            for (unsigned int u = 0; u < span; ++u)
                a += sc[u] * (float)values[KV_ROW(tab, c + u) * kv_stride + kv + i];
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
    __shared__ float wz[64];
    __shared__ float total;
    unsigned int h = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    const float* src = part + (size_t)(r * heads + h) * splits * (d + 2);
    if (tid < 32) {
        float m = -ZINF;
        for (unsigned int z = tid; z < splits; z += 32) m = fmaxf(m, src[z * (d + 2)]);
        for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, SHFL_XOR(m, off, 32));
        float l = 0.f;
        for (unsigned int z = tid; z < splits; z += 32) {
            float mz = src[z * (d + 2)];
            float w = mz == -ZINF ? 0.f : __expf(mz - m);
            wz[z] = w;
            l += src[z * (d + 2) + 1] * w;
        }
        for (int off = 16; off > 0; off >>= 1) l += SHFL_XOR(l, off, 32);
        if (tid == 0) total = l;
    }
    __syncthreads();
    float inv = 1.f / total;
    for (unsigned int i = tid; i < d; i += 128) {
        float a = 0.f;
        for (unsigned int z = 0; z < splits; ++z) a += src[z * (d + 2) + 2 + i] * wz[z];
        out[((size_t)r * heads + h) * d + i] = a * inv;
    }
}

template <int D>
__device__ void attention_decode(
    const float* q, const f16* keys, const f16* values, float* out, float* part,
    const unsigned int* meta, const unsigned int* table, unsigned int maxp, unsigned int heads,
    unsigned int group, unsigned int kv_stride, unsigned int split, float scale) {
    constexpr int V = D / 32;
    constexpr int GMAX = 8;
    __shared__ float merge[4][GMAX][D + 2];
    unsigned int kvh = blockIdx.x, r = blockIdx.y, z = blockIdx.z, tid = threadIdx.x;
    unsigned int lane = tid & 31, wave = tid >> 5;
    unsigned int len = meta[2 * r] + 1;
    unsigned int begin = z * split, end = min(len, begin + split);
    const unsigned int* tab = table + meta[2 * r + 1] * maxp;
    q += (size_t)r * heads * D;
    out += (size_t)r * heads * D;
    part += (size_t)r * heads * gridDim.z * (D + 2);
    unsigned int kv = kvh * D + lane * V;
    float qv[GMAX][V], acc[GMAX][V], m[GMAX], l[GMAX];
    for (int g = 0; g < GMAX; ++g) {
        m[g] = -ZINF;
        l[g] = 0.f;
        for (int i = 0; i < V; ++i) {
            acc[g][i] = 0.f;
            qv[g][i] = g < (int)group ? q[(size_t)(kvh * group + g) * D + lane * V + i] * scale : 0.f;
        }
    }
    for (unsigned int t = begin + wave; t < end; t += 4) {
        float k[V], v[V];
        size_t row = KV_ROW(tab, t) * kv_stride + kv;
        const f16* kr = keys + row;
        const f16* vr = values + row;
        for (int i = 0; i < V; ++i) {
            k[i] = (float)kr[i];
            v[i] = (float)vr[i];
        }
        for (int g = 0; g < GMAX; ++g) {
            if (g >= (int)group) break;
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
    for (int g = 0; g < GMAX; ++g) {
        if (g >= (int)group) break;
        if (lane == 0) {
            merge[wave][g][0] = m[g];
            merge[wave][g][1] = l[g];
        }
        for (int i = 0; i < V; ++i) merge[wave][g][2 + lane * V + i] = acc[g][i];
    }
    __syncthreads();
    for (unsigned int g = wave; g < group; g += 4) {
        float mm = -ZINF;
        for (int w = 0; w < 4; ++w) mm = fmaxf(mm, merge[w][g][0]);
        float ll = 0.f, sc[4];
        for (int w = 0; w < 4; ++w) {
            sc[w] = merge[w][g][0] == -ZINF ? 0.f : __expf(merge[w][g][0] - mm);
            ll += merge[w][g][1] * sc[w];
        }
        unsigned int h = kvh * group + g;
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

extern "C" __global__ __launch_bounds__(128) void attention_decode_128(
    const float* q, const f16* keys, const f16* values, float* out, float* part,
    const unsigned int* meta, const unsigned int* table, unsigned int maxp, unsigned int heads,
    unsigned int group, unsigned int kv_stride, unsigned int split, float scale) {
    attention_decode<128>(q, keys, values, out, part, meta, table, maxp, heads, group, kv_stride, split, scale);
}

extern "C" __global__ __launch_bounds__(128) void attention_decode_256(
    const float* q, const f16* keys, const f16* values, float* out, float* part,
    const unsigned int* meta, const unsigned int* table, unsigned int maxp, unsigned int heads,
    unsigned int group, unsigned int kv_stride, unsigned int split, float scale) {
    attention_decode<256>(q, keys, values, out, part, meta, table, maxp, heads, group, kv_stride, split, scale);
}

#if ZETNA_WMMA
template <int OFF>
__device__ __forceinline__ float xor16(float v) {
    return __builtin_bit_cast(
        float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x160 | OFF, 0xf, 0xf, false));
}

template <int D>
__device__ void attention_wmma(
    const float* q, const f16* keys, const f16* values, float* out,
    const unsigned int* table, unsigned int toff, unsigned int pos0, unsigned int n,
    unsigned int heads, unsigned int group, unsigned int kv_stride, float scale) {
    constexpr int W = 8, F = D / 32, T = W * 32, PER = 32 * D / 8 / T, R = W / 2 * 16;
    __shared__ f16 ks[32][D + 8];
    __shared__ f16 vt[D][40];
    __shared__ f16 ps[W][16][40];
    __shared__ float sx[W][2][8][32];
    unsigned int h = blockIdx.x, q0 = blockIdx.y * R, tid = threadIdx.x;
    unsigned int lane = tid & 31, wave = tid >> 5, dh = wave & 1;
    unsigned int qrow0 = q0 + (wave >> 1) * 16, d0 = dh * (D / 2);
    unsigned int kv = (h / group) * D;
    const unsigned int* tab = table + toff;
    h8 qa[F];
    {
        unsigned int r = qrow0 + (lane & 15);
        for (int f = 0; f < F; ++f) {
            const float4* src = (const float4*)(q + ((size_t)r * heads + h) * D + d0 + f * 16 + (lane >> 4) * 8);
            h8 v = {};
            if (r < n) {
                float4 a = src[0], b = src[1];
                v = h8{(f16)(a.x * scale), (f16)(a.y * scale), (f16)(a.z * scale), (f16)(a.w * scale),
                       (f16)(b.x * scale), (f16)(b.y * scale), (f16)(b.z * scale), (f16)(b.w * scale)};
            }
            qa[f] = v;
        }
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
    h8 rk[PER], rv[PER];
    auto load = [&](unsigned int c) {
        for (int p = 0; p < PER; ++p) {
            unsigned int e = tid + p * T, t = e / (D / 8), j = (e % (D / 8)) * 8;
            rk[p] = *(const h8*)&keys[KV_ROW(tab, min(c + t, kend - 1)) * kv_stride + kv + j];
            unsigned int tv = e % 32, jv = e / 32 * 8;
            rv[p] = *(const h8*)&values[KV_ROW(tab, min(c + tv, kend - 1)) * kv_stride + kv + jv];
        }
    };
    load(0);
    for (unsigned int c = 0; c < kend; c += 32) {
        __syncthreads();
        for (int p = 0; p < PER; ++p) {
            unsigned int e = tid + p * T, t = e / (D / 8), j = (e % (D / 8)) * 8;
            *(h8*)&ks[t][j] = rk[p];
            unsigned int tv = e % 32, jv = e / 32 * 8;
            for (int x = 0; x < 8; ++x) vt[jv + x][tv] = rv[p][x];
        }
        __syncthreads();
        if (c + 32 < kend) load(c + 32);
        bool live = c < wend;
        f8 s[2];
        if (live)
            for (int nf = 0; nf < 2; ++nf) {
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
        for (int nf = 0; nf < 2; ++nf)
            for (int e = 0; e < 8; ++e) s[nf][e] += sx[wave ^ 1][nf][e][lane];
        bool diag = c + 32 > pos0 + qrow0;
        float corr[8];
        for (int e = 0; e < 8; ++e) {
            unsigned int rr = (lane >> 4) * 8 + e;
            unsigned int qpos = pos0 + qrow0 + rr;
            float rmax = -ZINF;
            for (int nf = 0; nf < 2; ++nf) {
                unsigned int t = c + nf * 16 + (lane & 15);
                if (diag && (t > qpos || t >= kend)) s[nf][e] = -ZINF;
                rmax = fmaxf(rmax, s[nf][e]);
            }
            rmax = fmaxf(rmax, xor16<8>(rmax)); rmax = fmaxf(rmax, xor16<4>(rmax)); rmax = fmaxf(rmax, xor16<2>(rmax)); rmax = fmaxf(rmax, xor16<1>(rmax));
            float mn = fmaxf(mrow[e], rmax);
            float cr = __expf(mrow[e] - mn);
            float psum = 0.f;
            for (int nf = 0; nf < 2; ++nf) {
                float p = __expf(s[nf][e] - mn);
                ps[wave][rr][nf * 16 + (lane & 15)] = (f16)p;
                psum += p;
            }
            psum += xor16<8>(psum); psum += xor16<4>(psum); psum += xor16<2>(psum); psum += xor16<1>(psum);
            lrow[e] = lrow[e] * cr + psum;
            mrow[e] = mn;
            corr[e] = cr;
        }
        for (int f = 0; f < F; ++f)
            for (int e = 0; e < 8; ++e) o[f][e] *= corr[e];
        h8 pa0 = *(const h8*)&ps[wave][lane & 15][(lane >> 4) * 8];
        h8 pa1 = *(const h8*)&ps[wave][lane & 15][16 + (lane >> 4) * 8];
        for (int f = 0; f < F; ++f) {
            h8 v0 = *(const h8*)&vt[d0 + f * 16 + (lane & 15)][(lane >> 4) * 8];
            h8 v1 = *(const h8*)&vt[d0 + f * 16 + (lane & 15)][16 + (lane >> 4) * 8];
            o[f] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pa0, v0, o[f]);
            o[f] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pa1, v1, o[f]);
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
extern "C" __global__ __launch_bounds__(256) void attention_wmma_128(
    const float* q, const f16* keys, const f16* values, float* out,
    const unsigned int* table, unsigned int toff, unsigned int pos0, unsigned int n,
    unsigned int heads, unsigned int group, unsigned int kv_stride, float scale) {
    attention_wmma<128>(q, keys, values, out, table, toff, pos0, n, heads, group, kv_stride, scale);
}

extern "C" __global__ __launch_bounds__(256) void attention_wmma_256(
    const float* q, const f16* keys, const f16* values, float* out,
    const unsigned int* table, unsigned int toff, unsigned int pos0, unsigned int n,
    unsigned int heads, unsigned int group, unsigned int kv_stride, float scale) {
    attention_wmma<256>(q, keys, values, out, table, toff, pos0, n, heads, group, kv_stride, scale);
}
#endif
