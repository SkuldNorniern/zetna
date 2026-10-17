struct Pick {
    const unsigned char* w;
    float* y;
    unsigned int rows;
    unsigned int block;
};

__device__ Pick pick(const unsigned char* w0, const unsigned char* w1, const unsigned char* w2,
                     float* y0, float* y1, float* y2, unsigned int r0, unsigned int r1,
                     unsigned int r2, unsigned int per) {
    unsigned int b = blockIdx.x, b0 = (r0 + per - 1) / per, b1 = (r1 + per - 1) / per;
    if (b < b0) return {w0, y0, r0, b};
    if (b < b0 + b1) return {w1, y1, r1, b - b0};
    return {w2, y2, r2, b - b0 - b1};
}

extern "C" __global__ __launch_bounds__(256) void gemv_q8_0(
    const unsigned char* w0, const unsigned char* w1, const unsigned char* w2, const float* x,
    float* y0, float* y1, float* y2, unsigned int r0, unsigned int r1, unsigned int r2,
    unsigned int cols) {
    Pick m = pick(w0, w1, w2, y0, y1, y2, r0, r1, r2, 8);
    const unsigned char* w = m.w;
    float* y = m.y;
    unsigned int rows = m.rows;
    unsigned int g = threadIdx.x / 32, lane = threadIdx.x & 31;
    unsigned int row = m.block * 8 + g;
    if (row >= rows) return;
    unsigned int blocks = cols / 32;
    const unsigned char* r = w + (size_t)row * blocks * 34;
    float sum = 0.f;
    for (unsigned int b = lane; b < blocks; b += 32) {
        const unsigned char* blk = r + b * 34;
        unsigned short bits = (unsigned short)(blk[0] | (blk[1] << 8));
        float d = (float)__builtin_bit_cast(_Float16, bits);
        const signed char* q = (const signed char*)(blk + 2);
        float s = 0.f;
        for (int j = 0; j < 32; ++j) s += (float)q[j] * x[b * 32 + j];
        sum += d * s;
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 32);
    if (lane == 0) y[row] = sum;
}

extern "C" __global__ __launch_bounds__(256) void gemv_q8_0_silu(
    const unsigned char* w, const float* gate, const float* up, float* y, unsigned int rows,
    unsigned int cols) {
    unsigned int g = threadIdx.x / 32, lane = threadIdx.x & 31;
    unsigned int row = blockIdx.x * 8 + g;
    if (row >= rows) return;
    unsigned int blocks = cols / 32;
    const unsigned char* r = w + (size_t)row * blocks * 34;
    float sum = 0.f;
    for (unsigned int b = lane; b < blocks; b += 32) {
        const unsigned char* blk = r + b * 34;
        unsigned short bits = (unsigned short)(blk[0] | (blk[1] << 8));
        float d = (float)__builtin_bit_cast(_Float16, bits);
        const signed char* q = (const signed char*)(blk + 2);
        float s = 0.f;
        for (int j = 0; j < 32; ++j) {
            float gv = gate[b * 32 + j];
            s += (float)q[j] * (gv / (1.f + __expf(-gv)) * up[b * 32 + j]);
        }
        sum += d * s;
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 32);
    if (lane == 0) y[row] = sum;
}

__device__ float block_reduce(float v, float* red, bool max) {
    red[threadIdx.x] = v;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            float o = red[threadIdx.x + s];
            red[threadIdx.x] = max ? fmaxf(red[threadIdx.x], o) : red[threadIdx.x] + o;
        }
        __syncthreads();
    }
    float r = red[0];
    __syncthreads();
    return r;
}

extern "C" __global__ __launch_bounds__(256) void gemm_q8_0(
    const unsigned char* w0, const unsigned char* w1, const unsigned char* w2, const float* x,
    float* y0, float* y1, float* y2, unsigned int r0, unsigned int r1, unsigned int r2,
    unsigned int n, unsigned int cols) {
    __shared__ float xs[32][68];
    __shared__ float ws[32][68];
    Pick m = pick(w0, w1, w2, y0, y1, y2, r0, r1, r2, 64);
    const unsigned char* w = m.w;
    float* y = m.y;
    unsigned int rows = m.rows;
    unsigned int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    unsigned int m0 = blockIdx.y * 64, o0 = m.block * 64;
    unsigned int blocks = cols / 32;
    float acc[4][4] = {};
    for (unsigned int b = 0; b < blocks; ++b) {
        for (unsigned int e = tid; e < 64 * 32; e += 256) {
            unsigned int r = e >> 5, k = e & 31;
            xs[k][r] = m0 + r < n ? x[(size_t)(m0 + r) * cols + b * 32 + k] : 0.f;
        }
        {
            unsigned int o = tid >> 2, k0 = (tid & 3) * 8;
            if (o0 + o < rows) {
                const unsigned char* blk = w + ((size_t)(o0 + o) * blocks + b) * 34;
                unsigned short bits = (unsigned short)(blk[0] | (blk[1] << 8));
                float d = (float)__builtin_bit_cast(_Float16, bits);
                const signed char* q = (const signed char*)(blk + 2);
                for (unsigned int k = 0; k < 8; ++k) ws[k0 + k][o] = d * (float)q[k0 + k];
            } else {
                for (unsigned int k = 0; k < 8; ++k) ws[k0 + k][o] = 0.f;
            }
        }
        __syncthreads();
#pragma unroll 8
        for (unsigned int k = 0; k < 32; ++k) {
            float a[4], c[4];
            for (int i = 0; i < 4; ++i) a[i] = xs[k][ty * 4 + i];
            for (int j = 0; j < 4; ++j) c[j] = ws[k][tx * 4 + j];
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) acc[i][j] += a[i] * c[j];
        }
        __syncthreads();
    }
    for (int i = 0; i < 4; ++i) {
        unsigned int r = m0 + ty * 4 + i;
        if (r >= n) continue;
        for (int j = 0; j < 4; ++j) {
            unsigned int o = o0 + tx * 4 + j;
            if (o < rows) y[(size_t)r * rows + o] = acc[i][j];
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void attention(
    const float* q, const _Float16* keys, const _Float16* values, float* out, float* part,
    unsigned int pos0, unsigned int d, unsigned int heads, unsigned int group,
    unsigned int kv_stride, unsigned int split, float scale) {
    __shared__ float qs[512];
    __shared__ float sc[128];
    __shared__ float red[128];
    unsigned int h = blockIdx.x, r = blockIdx.y, z = blockIdx.z, tid = threadIdx.x;
    unsigned int len = pos0 + r + 1;
    unsigned int begin = z * split;
    unsigned int end = min(len, begin + split);
    unsigned int kv = (h / group) * d;
    const float* qh = q + ((size_t)r * heads + h) * d;
    for (unsigned int i = tid; i < d; i += 128) qs[i] = qh[i];
    __syncthreads();
    float m = -__builtin_inff(), l = 0.f;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (unsigned int c = begin; c < end; c += 128) {
        unsigned int t = c + tid;
        float s = -__builtin_inff();
        if (t < end) {
            const _Float16* k = keys + (size_t)t * kv_stride + kv;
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
                a += sc[u] * (float)values[(size_t)(c + u) * kv_stride + kv + i];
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
        float m = -__builtin_inff();
        for (unsigned int z = tid; z < splits; z += 32) m = fmaxf(m, src[z * (d + 2)]);
        for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor(m, off, 32));
        float l = 0.f;
        for (unsigned int z = tid; z < splits; z += 32) {
            float mz = src[z * (d + 2)];
            float w = mz == -__builtin_inff() ? 0.f : __expf(mz - m);
            wz[z] = w;
            l += src[z * (d + 2) + 1] * w;
        }
        for (int off = 16; off > 0; off >>= 1) l += __shfl_xor(l, off, 32);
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
    const float* q, const _Float16* keys, const _Float16* values, float* out, float* part,
    unsigned int len, unsigned int heads, unsigned int group, unsigned int kv_stride,
    unsigned int split, float scale) {
    constexpr int V = D / 32;
    constexpr int GMAX = 8;
    __shared__ float merge[4][GMAX][D + 2];
    unsigned int kvh = blockIdx.x, z = blockIdx.z, tid = threadIdx.x;
    unsigned int lane = tid & 31, wave = tid >> 5;
    unsigned int begin = z * split, end = min(len, begin + split);
    unsigned int kv = kvh * D + lane * V;
    float qv[GMAX][V], acc[GMAX][V], m[GMAX], l[GMAX];
    for (int g = 0; g < GMAX; ++g) {
        m[g] = -__builtin_inff();
        l[g] = 0.f;
        for (int i = 0; i < V; ++i) {
            acc[g][i] = 0.f;
            qv[g][i] = g < (int)group ? q[(size_t)(kvh * group + g) * D + lane * V + i] * scale : 0.f;
        }
    }
    for (unsigned int t = begin + wave; t < end; t += 4) {
        float k[V], v[V];
        const _Float16* kr = keys + (size_t)t * kv_stride + kv;
        const _Float16* vr = values + (size_t)t * kv_stride + kv;
        for (int i = 0; i < V; ++i) {
            k[i] = (float)kr[i];
            v[i] = (float)vr[i];
        }
        for (int g = 0; g < GMAX; ++g) {
            if (g >= (int)group) break;
            float s = 0.f;
            for (int i = 0; i < V; ++i) s += qv[g][i] * k[i];
            for (int off = 16; off > 0; off >>= 1) s += __shfl_xor(s, off, 32);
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
        float mm = -__builtin_inff();
        for (int w = 0; w < 4; ++w) mm = fmaxf(mm, merge[w][g][0]);
        float ll = 0.f, sc[4];
        for (int w = 0; w < 4; ++w) {
            sc[w] = merge[w][g][0] == -__builtin_inff() ? 0.f : __expf(merge[w][g][0] - mm);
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
    const float* q, const _Float16* keys, const _Float16* values, float* out, float* part,
    unsigned int len, unsigned int heads, unsigned int group, unsigned int kv_stride,
    unsigned int split, float scale) {
    attention_decode<128>(q, keys, values, out, part, len, heads, group, kv_stride, split, scale);
}

extern "C" __global__ __launch_bounds__(128) void attention_decode_256(
    const float* q, const _Float16* keys, const _Float16* values, float* out, float* part,
    unsigned int len, unsigned int heads, unsigned int group, unsigned int kv_stride,
    unsigned int split, float scale) {
    attention_decode<256>(q, keys, values, out, part, len, heads, group, kv_stride, split, scale);
}

#if defined(__GFX12__) && (!defined(__AMDGCN_WAVEFRONT_SIZE__) || __AMDGCN_WAVEFRONT_SIZE__ == 32)
typedef _Float16 h8 __attribute__((ext_vector_type(8)));
typedef float f8 __attribute__((ext_vector_type(8)));

extern "C" __global__ __launch_bounds__(128) void gemm_q8_0_wmma(
    const unsigned char* w0, const unsigned char* w1, const unsigned char* w2, const float* x,
    float* y0, float* y1, float* y2, unsigned int r0, unsigned int r1, unsigned int r2,
    unsigned int n, unsigned int cols) {
    __shared__ _Float16 as[64][40];
    __shared__ _Float16 bs[64][40];
    __shared__ float ds[64];
    Pick m = pick(w0, w1, w2, y0, y1, y2, r0, r1, r2, 64);
    unsigned int rows = m.rows;
    unsigned int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    unsigned int wm = wave >> 1, wn = wave & 1;
    unsigned int m0 = blockIdx.y * 64, o0 = m.block * 64;
    unsigned int blocks = cols / 32;
    unsigned int slot = tid >> 1, k0 = (tid & 1) * 16;
    f8 acc[2][2] = {};
    for (unsigned int b = 0; b < blocks; ++b) {
        if (m0 + slot < n) {
            const float* src = x + (size_t)(m0 + slot) * cols + b * 32 + k0;
            for (int j = 0; j < 16; ++j) as[slot][k0 + j] = (_Float16)src[j];
        } else {
            for (int j = 0; j < 16; ++j) as[slot][k0 + j] = (_Float16)0.f;
        }
        if (o0 + slot < rows) {
            const unsigned char* blk = m.w + ((size_t)(o0 + slot) * blocks + b) * 34;
            if (k0 == 0) {
                unsigned short bits = (unsigned short)(blk[0] | (blk[1] << 8));
                ds[slot] = (float)__builtin_bit_cast(_Float16, bits);
            }
            const signed char* q = (const signed char*)(blk + 2);
            for (int j = 0; j < 16; ++j) bs[slot][k0 + j] = (_Float16)q[k0 + j];
        } else {
            if (k0 == 0) ds[slot] = 0.f;
            for (int j = 0; j < 16; ++j) bs[slot][k0 + j] = (_Float16)0.f;
        }
        __syncthreads();
        for (int i = 0; i < 2; ++i) {
            h8 a0 = *(const h8*)&as[(wm * 2 + i) * 16 + (lane & 15)][(lane >> 4) * 8];
            h8 a1 = *(const h8*)&as[(wm * 2 + i) * 16 + (lane & 15)][16 + (lane >> 4) * 8];
            for (int j = 0; j < 2; ++j) {
                unsigned int o = (wn * 2 + j) * 16 + (lane & 15);
                h8 b0 = *(const h8*)&bs[o][(lane >> 4) * 8];
                h8 b1 = *(const h8*)&bs[o][16 + (lane >> 4) * 8];
                f8 t = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, f8{});
                t = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b1, t);
                acc[i][j] += ds[o] * t;
            }
        }
        __syncthreads();
    }
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) {
            unsigned int col = o0 + (wn * 2 + j) * 16 + (lane & 15);
            if (col >= rows) continue;
            for (int e = 0; e < 8; ++e) {
                unsigned int r = m0 + (wm * 2 + i) * 16 + (lane >> 4) * 8 + e;
                if (r < n) m.y[(size_t)r * rows + col] = acc[i][j][e];
            }
        }
}
template <int D>
__device__ void attention_wmma(
    const float* q, const _Float16* keys, const _Float16* values, float* out, unsigned int pos0,
    unsigned int n, unsigned int heads, unsigned int group, unsigned int kv_stride, float scale) {
    constexpr int F = D / 16;
    __shared__ _Float16 ks[32][D + 8];
    __shared__ _Float16 vt[D][40];
    __shared__ _Float16 ps[4][16][40];
    unsigned int h = blockIdx.x, q0 = blockIdx.y * 64, tid = threadIdx.x;
    unsigned int lane = tid & 31, wave = tid >> 5;
    unsigned int qrow0 = q0 + wave * 16;
    unsigned int kv = (h / group) * D;
    h8 qa[F];
    {
        unsigned int r = qrow0 + (lane & 15);
        for (int f = 0; f < F; ++f) {
            const float* src = q + ((size_t)r * heads + h) * D + f * 16 + (lane >> 4) * 8;
            h8 v = {};
            if (r < n)
                for (int e = 0; e < 8; ++e) v[e] = (_Float16)(src[e] * scale);
            qa[f] = v;
        }
    }
    f8 o[F];
    for (int f = 0; f < F; ++f) o[f] = f8{};
    float mrow[8], lrow[8];
    for (int e = 0; e < 8; ++e) {
        mrow[e] = -__builtin_inff();
        lrow[e] = 0.f;
    }
    unsigned int kend = pos0 + min(q0 + 64, n);
    for (unsigned int c = 0; c < kend; c += 32) {
        __syncthreads();
        for (unsigned int e = tid; e < 32 * D; e += 128) {
            unsigned int t = e / D, j = e % D;
            bool valid = c + t < kend;
            size_t at = (size_t)(c + t) * kv_stride + kv + j;
            ks[t][j] = valid ? keys[at] : (_Float16)0.f;
            vt[j][t] = valid ? values[at] : (_Float16)0.f;
        }
        __syncthreads();
        f8 s[2];
        for (int nf = 0; nf < 2; ++nf) {
            f8 acc = {};
            for (int f = 0; f < F; ++f) {
                h8 b = *(const h8*)&ks[nf * 16 + (lane & 15)][f * 16 + (lane >> 4) * 8];
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(qa[f], b, acc);
            }
            s[nf] = acc;
        }
        float corr[8];
        for (int e = 0; e < 8; ++e) {
            unsigned int rr = (lane >> 4) * 8 + e;
            unsigned int qpos = pos0 + qrow0 + rr;
            float rmax = -__builtin_inff();
            for (int nf = 0; nf < 2; ++nf) {
                unsigned int t = c + nf * 16 + (lane & 15);
                if (t > qpos || t >= kend) s[nf][e] = -__builtin_inff();
                rmax = fmaxf(rmax, s[nf][e]);
            }
            for (int off = 8; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor(rmax, off, 16));
            float mn = fmaxf(mrow[e], rmax);
            float cr = mrow[e] == -__builtin_inff() ? 0.f : __expf(mrow[e] - mn);
            float psum = 0.f;
            for (int nf = 0; nf < 2; ++nf) {
                float p = s[nf][e] == -__builtin_inff() ? 0.f : __expf(s[nf][e] - mn);
                ps[wave][rr][nf * 16 + (lane & 15)] = (_Float16)p;
                psum += p;
            }
            for (int off = 8; off > 0; off >>= 1) psum += __shfl_xor(psum, off, 16);
            lrow[e] = lrow[e] * cr + psum;
            mrow[e] = mn;
            corr[e] = cr;
        }
        for (int f = 0; f < F; ++f)
            for (int e = 0; e < 8; ++e) o[f][e] *= corr[e];
        __syncthreads();
        h8 pa0 = *(const h8*)&ps[wave][lane & 15][(lane >> 4) * 8];
        h8 pa1 = *(const h8*)&ps[wave][lane & 15][16 + (lane >> 4) * 8];
        for (int f = 0; f < F; ++f) {
            h8 v0 = *(const h8*)&vt[f * 16 + (lane & 15)][(lane >> 4) * 8];
            h8 v1 = *(const h8*)&vt[f * 16 + (lane & 15)][16 + (lane >> 4) * 8];
            o[f] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pa0, v0, o[f]);
            o[f] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pa1, v1, o[f]);
        }
    }
    for (int e = 0; e < 8; ++e) {
        unsigned int r = qrow0 + (lane >> 4) * 8 + e;
        if (r >= n) continue;
        float inv = 1.f / lrow[e];
        for (int f = 0; f < F; ++f)
            out[((size_t)r * heads + h) * D + f * 16 + (lane & 15)] = o[f][e] * inv;
    }
}

extern "C" __global__ __launch_bounds__(128) void attention_wmma_128(
    const float* q, const _Float16* keys, const _Float16* values, float* out, unsigned int pos0,
    unsigned int n, unsigned int heads, unsigned int group, unsigned int kv_stride, float scale) {
    attention_wmma<128>(q, keys, values, out, pos0, n, heads, group, kv_stride, scale);
}

extern "C" __global__ __launch_bounds__(128) void attention_wmma_256(
    const float* q, const _Float16* keys, const _Float16* values, float* out, unsigned int pos0,
    unsigned int n, unsigned int heads, unsigned int group, unsigned int kv_stride, float scale) {
    attention_wmma<256>(q, keys, values, out, pos0, n, heads, group, kv_stride, scale);
}
#endif
