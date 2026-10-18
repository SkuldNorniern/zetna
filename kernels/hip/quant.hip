__constant__ signed char IQ4[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                    1,    13,   25,  38,  53,  69,  89,  113};

__device__ __forceinline__ void scale_min_k4(int j, const unsigned char* q, float& sc, float& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

enum { Q8_0 = 8, Q4_K = 12, Q5_K = 13, Q6_K = 14, IQ4_NL = 20, IQ4_XS = 23 };

template <int T> struct Layout;
template <> struct Layout<Q8_0> { static constexpr int E = 32, B = 34; };
template <> struct Layout<IQ4_NL> { static constexpr int E = 32, B = 18; };
template <> struct Layout<Q4_K> { static constexpr int E = 256, B = 144; };
template <> struct Layout<Q5_K> { static constexpr int E = 256, B = 176; };
template <> struct Layout<Q6_K> { static constexpr int E = 256, B = 210; };
template <> struct Layout<IQ4_XS> { static constexpr int E = 256, B = 136; };

template <int T>
__device__ __forceinline__ void chunk(const unsigned char* row, unsigned int c, float* y) {
    constexpr int E = Layout<T>::E, B = Layout<T>::B;
    const unsigned char* b = row + (size_t)(c * 32 / E) * B;
    const int j = (c * 32 % E) / 32;
    if constexpr (T == Q8_0) {
        float d = half_at(b);
        for (int l = 0; l < 32; ++l) y[l] = d * (float)(signed char)b[2 + l];
    } else if constexpr (T == IQ4_NL) {
        float d = half_at(b);
        for (int l = 0; l < 16; ++l) {
            y[l] = d * IQ4[b[2 + l] & 0xF];
            y[l + 16] = d * IQ4[b[2 + l] >> 4];
        }
    } else if constexpr (T == Q4_K) {
        float d = half_at(b), dmin = half_at(b + 2), sc, m;
        scale_min_k4(j, b + 4, sc, m);
        const unsigned char* q = b + 16 + 32 * (j / 2);
        float a = d * sc, o = dmin * m;
        for (int l = 0; l < 32; ++l) y[l] = a * (float)((j & 1) ? (q[l] >> 4) : (q[l] & 0xF)) - o;
    } else if constexpr (T == Q5_K) {
        float d = half_at(b), dmin = half_at(b + 2), sc, m;
        scale_min_k4(j, b + 4, sc, m);
        const unsigned char* qh = b + 16;
        const unsigned char* q = b + 48 + 32 * (j / 2);
        float a = d * sc, o = dmin * m;
        for (int l = 0; l < 32; ++l) {
            int lo = (j & 1) ? (q[l] >> 4) : (q[l] & 0xF);
            int hi = (qh[l] >> j) & 1;
            y[l] = a * (float)(lo + 16 * hi) - o;
        }
    } else if constexpr (T == Q6_K) {
        float d = half_at(b + 208);
        int half = j / 4, part = j % 4;
        const unsigned char* ql = b + half * 64;
        const unsigned char* qh = b + 128 + half * 32;
        const signed char* sc = (const signed char*)(b + 192 + half * 8);
        for (int l = 0; l < 32; ++l) {
            int low = (part & 1) ? ql[l + 32] : ql[l];
            low = (part & 2) ? (low >> 4) : (low & 0xF);
            int hi = (qh[l] >> (2 * part)) & 3;
            y[l] = d * (float)sc[l / 16 + 2 * part] * (float)((low | (hi << 4)) - 32);
        }
    } else if constexpr (T == IQ4_XS) {
        float d = half_at(b);
        unsigned int sh = b[2] | (b[3] << 8);
        int ls = ((b[4 + j / 2] >> (4 * (j % 2))) & 0xF) | (((sh >> (2 * j)) & 3) << 4);
        float dl = d * (float)(ls - 32);
        const unsigned char* q = b + 8 + j * 16;
        for (int l = 0; l < 16; ++l) {
            y[l] = dl * IQ4[q[l] & 0xF];
            y[l + 16] = dl * IQ4[q[l] >> 4];
        }
    }
}

template <int T>
__device__ __forceinline__ const unsigned char* row_ptr(const unsigned char* w, unsigned int row,
                                                        unsigned int cols) {
    return w + (size_t)row * (cols / Layout<T>::E) * Layout<T>::B;
}

template <int T>
__device__ void gemv(const unsigned char* w0, const unsigned char* w1, const unsigned char* w2,
                     const float* x, float* y0, float* y1, float* y2, unsigned int r0,
                     unsigned int r1, unsigned int r2, unsigned int cols) {
    Pick m = pick(w0, w1, w2, y0, y1, y2, r0, r1, r2, 8);
    unsigned int g = threadIdx.x / 32, lane = threadIdx.x & 31;
    unsigned int row = m.block * 8 + g;
    if (row >= m.rows) return;
    const unsigned char* r = row_ptr<T>(m.w, row, cols);
    float sum = 0.f, v[32];
    for (unsigned int c = lane; c < cols / 32; c += 32) {
        chunk<T>(r, c, v);
        const float* xv = x + c * 32;
        for (int l = 0; l < 32; ++l) sum += v[l] * xv[l];
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 32);
    if (lane == 0) m.y[row] = sum;
}

template <int T>
__device__ void gemv_rows(const unsigned char* w0, const unsigned char* w1, const unsigned char* w2,
                          const float* x, float* y0, float* y1, float* y2, unsigned int r0,
                          unsigned int r1, unsigned int r2, unsigned int n, unsigned int cols) {
    constexpr int R = 16;
    Pick m = pick(w0, w1, w2, y0, y1, y2, r0, r1, r2, 8);
    unsigned int g = threadIdx.x / 32, lane = threadIdx.x & 31;
    unsigned int row = m.block * 8 + g;
    if (row >= m.rows) return;
    const unsigned char* r = row_ptr<T>(m.w, row, cols);
    float sum[R] = {}, v[32];
    for (unsigned int c = lane; c < cols / 32; c += 32) {
        chunk<T>(r, c, v);
        for (int i = 0; i < R; ++i) {
            if (i >= (int)n) break;
            const float* xv = x + (size_t)i * cols + c * 32;
            for (int l = 0; l < 32; ++l) sum[i] += v[l] * xv[l];
        }
    }
    for (int i = 0; i < R; ++i) {
        if (i >= (int)n) break;
        float t = sum[i];
        for (int off = 16; off > 0; off >>= 1) t += __shfl_xor(t, off, 32);
        if (lane == 0) m.y[(size_t)i * m.rows + row] = t;
    }
}

template <int T>
__device__ void gemv_silu(const unsigned char* w, const float* gate, const float* up, float* y,
                          unsigned int rows, unsigned int cols) {
    unsigned int g = threadIdx.x / 32, lane = threadIdx.x & 31;
    unsigned int row = blockIdx.x * 8 + g;
    if (row >= rows) return;
    const unsigned char* r = row_ptr<T>(w, row, cols);
    float sum = 0.f, v[32];
    for (unsigned int c = lane; c < cols / 32; c += 32) {
        chunk<T>(r, c, v);
        for (int l = 0; l < 32; ++l) {
            float gv = gate[c * 32 + l];
            sum += v[l] * (gv / (1.f + __expf(-gv)) * up[c * 32 + l]);
        }
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 32);
    if (lane == 0) y[row] = sum;
}

template <int T>
__device__ void gemm(const unsigned char* w0, const unsigned char* w1, const unsigned char* w2,
                     const float* x, float* y0, float* y1, float* y2, unsigned int r0,
                     unsigned int r1, unsigned int r2, unsigned int n, unsigned int cols) {
    __shared__ float xs[32][68];
    __shared__ float ws[32][68];
    Pick m = pick(w0, w1, w2, y0, y1, y2, r0, r1, r2, 64);
    unsigned int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    unsigned int m0 = blockIdx.y * 64, o0 = m.block * 64;
    float acc[4][4] = {};
    for (unsigned int c = 0; c < cols / 32; ++c) {
        if (tid < 64) {
            float v[32];
            if (o0 + tid < m.rows) {
                chunk<T>(row_ptr<T>(m.w, o0 + tid, cols), c, v);
            } else {
                for (int l = 0; l < 32; ++l) v[l] = 0.f;
            }
            for (int l = 0; l < 32; ++l) ws[l][tid] = v[l];
        } else {
            for (unsigned int e = tid - 64; e < 64 * 32; e += 192) {
                unsigned int r = e >> 5, k = e & 31;
                xs[k][r] = m0 + r < n ? x[(size_t)(m0 + r) * cols + c * 32 + k] : 0.f;
            }
        }
        __syncthreads();
        for (unsigned int k = 0; k < 32; ++k) {
            float a[4], b[4];
            for (int i = 0; i < 4; ++i) a[i] = xs[k][ty * 4 + i];
            for (int j = 0; j < 4; ++j) b[j] = ws[k][tx * 4 + j];
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
    for (int i = 0; i < 4; ++i) {
        unsigned int r = m0 + ty * 4 + i;
        if (r >= n) continue;
        for (int j = 0; j < 4; ++j) {
            unsigned int o = o0 + tx * 4 + j;
            if (o < m.rows) m.y[(size_t)r * m.rows + o] = acc[i][j];
        }
    }
}

#if ZETNA_WMMA
template <int T>
__device__ void gemm_wmma(const unsigned char* w0, const unsigned char* w1, const unsigned char* w2,
                          const float* x, float* y0, float* y1, float* y2, unsigned int r0,
                          unsigned int r1, unsigned int r2, unsigned int n, unsigned int cols) {
    __shared__ _Float16 as[64][72];
    __shared__ _Float16 bs[64][72];
    Pick m = pick(w0, w1, w2, y0, y1, y2, r0, r1, r2, 64);
    unsigned int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    unsigned int wm = wave >> 1, wn = wave & 1;
    unsigned int m0 = blockIdx.y * 64, o0 = m.block * 64;
    unsigned int slot = tid & 63, half = tid >> 6;
    unsigned int chunks = cols / 32;
    f8 acc[2][2] = {};
    for (unsigned int c0 = 0; c0 < chunks; c0 += 2) {
        unsigned int c = c0 + half;
        float v[32];
        if (o0 + slot < m.rows && c < chunks) {
            chunk<T>(row_ptr<T>(m.w, o0 + slot, cols), c, v);
        } else {
            for (int l = 0; l < 32; ++l) v[l] = 0.f;
        }
        for (int l = 0; l < 32; ++l) bs[slot][half * 32 + l] = (_Float16)v[l];
        bool live = m0 + slot < n && c < chunks;
        const float* src = x + (size_t)(m0 + slot) * cols + c * 32;
        for (int l = 0; l < 32; ++l) as[slot][half * 32 + l] = live ? (_Float16)src[l] : (_Float16)0.f;
        __syncthreads();
        for (int kk = 0; kk < 4; ++kk) {
            h8 a[2], b[2];
            for (int i = 0; i < 2; ++i)
                a[i] = *(const h8*)&as[(wm * 2 + i) * 16 + (lane & 15)][kk * 16 + (lane >> 4) * 8];
            for (int j = 0; j < 2; ++j)
                b[j] = *(const h8*)&bs[(wn * 2 + j) * 16 + (lane & 15)][kk * 16 + (lane >> 4) * 8];
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) {
            unsigned int col = o0 + (wn * 2 + j) * 16 + (lane & 15);
            if (col >= m.rows) continue;
            for (int e = 0; e < 8; ++e) {
                unsigned int r = m0 + (wm * 2 + i) * 16 + (lane >> 4) * 8 + e;
                if (r < n) m.y[(size_t)r * m.rows + col] = acc[i][j][e];
            }
        }
}
#endif

template <int T>
__device__ void embed(const unsigned char* w, const unsigned int* ids, float* out, unsigned int n,
                      unsigned int hidden) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int per = hidden / 32;
    if (i >= n * per) return;
    unsigned int row = i / per, c = i % per;
    float v[32];
    chunk<T>(row_ptr<T>(w, ids[row], hidden), c, v);
    for (int l = 0; l < 32; ++l) out[(size_t)row * hidden + c * 32 + l] = v[l];
}

template <int T>
__device__ void dequant(const unsigned char* w, _Float16* out, unsigned int rows, unsigned int cols) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int per = cols / 32;
    if (i >= rows * per) return;
    unsigned int row = i / per, c = i % per;
    float v[32];
    chunk<T>(row_ptr<T>(w, row, cols), c, v);
    h8* dst = (h8*)(out + (size_t)row * cols + c * 32);
    for (int q = 0; q < 4; ++q) {
        h8 h;
        for (int e = 0; e < 8; ++e) h[e] = (_Float16)v[q * 8 + e];
        dst[q] = h;
    }
}

#if ZETNA_WMMA
extern "C" __global__ __launch_bounds__(256) void gemm_f16(
    const _Float16* w, const float* x, float* y, unsigned int n, unsigned int rows,
    unsigned int cols) {
    __shared__ _Float16 as[128][72];
    __shared__ _Float16 bs[128][72];
    unsigned int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    unsigned int wm = wave >> 1, wn = wave & 1;
    unsigned int m0 = blockIdx.y * 128, o0 = blockIdx.x * 128;
    unsigned int r = tid >> 1, k0 = (tid & 1) * 32;
    bool a_live = m0 + r < n, b_live = o0 + r < rows;
    const float4* xa = (const float4*)(x + (size_t)min(m0 + r, n - 1) * cols + k0);
    const h8* wb = (const h8*)(w + (size_t)min(o0 + r, rows - 1) * cols + k0);
    float4 ra[8];
    h8 rb[4];
    auto load = [&](unsigned int c) {
        for (int v = 0; v < 8; ++v) ra[v] = a_live ? xa[c / 4 + v] : float4{0.f, 0.f, 0.f, 0.f};
        for (int v = 0; v < 4; ++v) rb[v] = b_live ? wb[c / 8 + v] : h8{};
    };
    f8 acc[2][4] = {};
    load(0);
    for (unsigned int c = 0; c < cols; c += 64) {
        for (int v = 0; v < 4; ++v) {
            float4 p = ra[2 * v], q = ra[2 * v + 1];
            h8 h = {(_Float16)p.x, (_Float16)p.y, (_Float16)p.z, (_Float16)p.w,
                    (_Float16)q.x, (_Float16)q.y, (_Float16)q.z, (_Float16)q.w};
            *(h8*)&as[r][k0 + v * 8] = h;
        }
        for (int v = 0; v < 4; ++v) *(h8*)&bs[r][k0 + v * 8] = rb[v];
        __syncthreads();
        if (c + 64 < cols) load(c + 64);
        for (int kk = 0; kk < 4; ++kk) {
            h8 a[2], b[4];
            for (int i = 0; i < 2; ++i)
                a[i] = *(const h8*)&as[(wm * 2 + i) * 16 + (lane & 15)][kk * 16 + (lane >> 4) * 8];
            for (int j = 0; j < 4; ++j)
                b[j] = *(const h8*)&bs[(wn * 4 + j) * 16 + (lane & 15)][kk * 16 + (lane >> 4) * 8];
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 4; ++j) {
            unsigned int col = o0 + (wn * 4 + j) * 16 + (lane & 15);
            if (col >= rows) continue;
            for (int e = 0; e < 8; ++e) {
                unsigned int row = m0 + (wm * 2 + i) * 16 + (lane >> 4) * 8 + e;
                if (row < n) y[(size_t)row * rows + col] = acc[i][j][e];
            }
        }
}
#endif

#define PICKED_ARGS                                                                               \
    const unsigned char *w0, const unsigned char *w1, const unsigned char *w2, const float *x,    \
        float *y0, float *y1, float *y2, unsigned int r0, unsigned int r1, unsigned int r2
#if ZETNA_WMMA
#define WMMA_ENTRY(NAME, T)                                                                       \
    extern "C" __global__ __launch_bounds__(128) void gemm_wmma_##NAME(PICKED_ARGS, unsigned int n, \
                                                                       unsigned int cols) {       \
        gemm_wmma<T>(w0, w1, w2, x, y0, y1, y2, r0, r1, r2, n, cols);                             \
    }
#else
#define WMMA_ENTRY(NAME, T)
#endif
#define MATMUL(NAME, T) MATMUL_BASE(NAME, T) WMMA_ENTRY(NAME, T)
#define MATMUL_BASE(NAME, T)                                                                      \
    extern "C" __global__ __launch_bounds__(256) void gemv_##NAME(PICKED_ARGS, unsigned int cols) { \
        gemv<T>(w0, w1, w2, x, y0, y1, y2, r0, r1, r2, cols);                                     \
    }                                                                                             \
    extern "C" __global__ __launch_bounds__(256) void gemv_rows_##NAME(PICKED_ARGS, unsigned int n, \
                                                                       unsigned int cols) {       \
        gemv_rows<T>(w0, w1, w2, x, y0, y1, y2, r0, r1, r2, n, cols);                             \
    }                                                                                             \
    extern "C" __global__ __launch_bounds__(256) void gemv_silu_##NAME(                          \
        const unsigned char* w, const float* gate, const float* up, float* y, unsigned int rows,  \
        unsigned int cols) {                                                                      \
        gemv_silu<T>(w, gate, up, y, rows, cols);                                                 \
    }                                                                                             \
    extern "C" __global__ __launch_bounds__(256) void gemm_##NAME(PICKED_ARGS, unsigned int n,    \
                                                                  unsigned int cols) {            \
        gemm<T>(w0, w1, w2, x, y0, y1, y2, r0, r1, r2, n, cols);                                  \
    }                                                                                             \
    extern "C" __global__ __launch_bounds__(256) void embed_##NAME(                              \
        const unsigned char* w, const unsigned int* ids, float* out, unsigned int n,              \
        unsigned int hidden) {                                                                    \
        embed<T>(w, ids, out, n, hidden);                                                         \
    }                                                                                             \
    extern "C" __global__ __launch_bounds__(256) void dequant_##NAME(                            \
        const unsigned char* w, _Float16* out, unsigned int rows, unsigned int cols) {            \
        dequant<T>(w, out, rows, cols);                                                           \
    }
MATMUL_BASE(q8_0, Q8_0)
#if ZETNA_WMMA
extern "C" __global__ __launch_bounds__(128) void gemm_wmma_q8_0(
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
#endif
MATMUL(iq4_nl, IQ4_NL)
MATMUL(q4_k, Q4_K)
MATMUL(q5_k, Q5_K)
MATMUL(q6_k, Q6_K)
MATMUL(iq4_xs, IQ4_XS)
