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
    for (int off = 16; off > 0; off >>= 1) sum += SHFL_XOR(sum, off, 32);
    if (lane == 0) m.y[row] = sum;
}

template <int T, int R, int W>
__device__ void gemv_rows(const unsigned char* w0, const unsigned char* w1, const unsigned char* w2,
                          const float* x, float* y0, float* y1, float* y2, unsigned int r0,
                          unsigned int r1, unsigned int r2, unsigned int n, unsigned int cols) {
    Pick m = pick(w0, w1, w2, y0, y1, y2, r0, r1, r2, 8 * W);
    unsigned int g = threadIdx.x / 32, lane = threadIdx.x & 31;
    unsigned int row0 = m.block * 8 * W + g * W;
    if (row0 >= m.rows) return;
    unsigned int live = min((unsigned int)W, m.rows - row0);
    float acc[W][R] = {}, v[W][32];
    for (unsigned int c = lane; c < cols / 32; c += 32) {
        for (int w = 0; w < W; ++w) {
            if (w < (int)live) {
                chunk<T>(row_ptr<T>(m.w, row0 + w, cols), c, v[w]);
            } else {
                for (int l = 0; l < 32; ++l) v[w][l] = 0.f;
            }
        }
        for (int i = 0; i < R; ++i) {
            if (i >= (int)n) break;
            const float4* xv = (const float4*)(x + (size_t)i * cols + c * 32);
            for (int q = 0; q < 8; ++q) {
                float4 a = xv[q];
                for (int w = 0; w < W; ++w) {
                    float s = acc[w][i];
                    s += v[w][4 * q] * a.x;
                    s += v[w][4 * q + 1] * a.y;
                    s += v[w][4 * q + 2] * a.z;
                    s += v[w][4 * q + 3] * a.w;
                    acc[w][i] = s;
                }
            }
        }
    }
    for (int i = 0; i < R; ++i) {
        if (i >= (int)n) break;
        for (int w = 0; w < W; ++w) {
            float t = acc[w][i];
            for (int off = 16; off > 0; off >>= 1) t += SHFL_XOR(t, off, 32);
            if (lane == 0 && w < (int)live) m.y[(size_t)i * m.rows + row0 + w] = t;
        }
    }
}

__device__ __forceinline__ int dot4(int a, int b, int c) {
#if defined(__CUDACC__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#elif defined(__GFX11__) || defined(__GFX12__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    for (int i = 0; i < 4; ++i) c += (int)(signed char)(a >> 8 * i) * (int)(signed char)(b >> 8 * i);
    return c;
#endif
}

/// Element `i` of `total` into the int8 layout of `quantize_q8`; each wave
/// holds one block of 32 consecutive elements.
__device__ __forceinline__ void q8_store(float v, unsigned int i, signed char* xq, unsigned int total) {
    float a = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) a = fmaxf(a, SHFL_XOR(a, off, 32));
    float d = a / 127.f;
    int q = d > 0.f ? __float2int_rn(v / d) : 0;
    xq[i] = (signed char)q;
    int s = q;
    for (int off = 16; off > 0; off >>= 1) s += SHFL_XOR(s, off, 32);
    if ((threadIdx.x & 31) == 0) ((float2*)(xq + total))[i / 32] = make_float2(d, d * (float)s);
}

/// `x` rows as int8 blocks of 32 at `xq`, then each block's (scale, scale * sum) after
/// the `n * cols` bytes.
extern "C" __global__ __launch_bounds__(256) void quantize_q8(const float* x, signed char* xq, unsigned int n,
                                                              unsigned int cols) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * cols) return;
    q8_store(x[i], i, xq, n * cols);
}

template <int T> struct Q8Unit;
template <> struct Q8Unit<Q8_0> {
    static constexpr int ELEMS = 32;
    int q[8];
    float d;
    __device__ void load(const unsigned char* row, unsigned int u) {
        const unsigned short* b = (const unsigned short*)(row + (size_t)u * 34);
        d = (float)f16_bits(b[0]);
        for (int k = 0; k < 8; ++k) q[k] = (int)(b[1 + 2 * k] | ((unsigned int)b[2 + 2 * k] << 16));
    }
    __device__ float dot(unsigned int u, const signed char* xq, const float2* xd) const {
        const int4* xs = (const int4*)(xq + (size_t)u * 32);
        int4 x0 = xs[0], x1 = xs[1];
        int xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        int s = 0;
        for (int k = 0; k < 8; ++k) s = dot4(q[k], xv[k], s);
        return d * xd[u].x * (float)s;
    }
};
/// Q4_K unit: a superblock quarter, sub-blocks 2q (low nibbles) and 2q + 1 (high).
template <> struct Q8Unit<Q4_K> {
    static constexpr int ELEMS = 64;
    int lo[8], hi[8];
    float a0, a1, b0, b1;
    __device__ void load(const unsigned char* row, unsigned int u) {
        const unsigned char* blk = row + (size_t)(u / 4) * 144;
        unsigned int q = u % 4;
        int4 h = *(const int4*)blk;
        int4 a = *(const int4*)(blk + 16 + 32 * q);
        int4 b = *(const int4*)(blk + 32 + 32 * q);
        int w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        for (int k = 0; k < 8; ++k) {
            lo[k] = w[k] & 0x0F0F0F0F;
            hi[k] = (w[k] >> 4) & 0x0F0F0F0F;
        }
        auto at = [&](unsigned int k) {
            int v = k < 4 ? h.y : k < 8 ? h.z : h.w;
            return (v >> 8 * (k % 4)) & 0xFF;
        };
        auto scale = [&](unsigned int j, float& sc, float& m) {
            if (j < 4) {
                sc = at(j) & 63;
                m = at(j + 4) & 63;
            } else {
                sc = (at(j + 4) & 0xF) | ((at(j - 4) >> 6) << 4);
                m = (at(j + 4) >> 4) | ((at(j) >> 6) << 4);
            }
        };
        float sc0, m0, sc1, m1;
        scale(2 * q, sc0, m0);
        scale(2 * q + 1, sc1, m1);
        unsigned int hd = (unsigned int)h.x;
        float d = (float)f16_bits(hd & 0xFFFF), dmin = (float)f16_bits(hd >> 16);
        a0 = d * sc0; a1 = d * sc1; b0 = dmin * m0; b1 = dmin * m1;
    }
    __device__ float dot(unsigned int u, const signed char* xq, const float2* xd) const {
        const int4* xs = (const int4*)(xq + (size_t)u * 64);
        int4 x0 = xs[0], x1 = xs[1], x2 = xs[2], x3 = xs[3];
        float4 dd = *(const float4*)(xd + (size_t)u * 2);
        int xl[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        int xh[8] = {x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w};
        int s0 = 0, s1 = 0;
        for (int k = 0; k < 8; ++k) {
            s0 = dot4(lo[k], xl[k], s0);
            s1 = dot4(hi[k], xh[k], s1);
        }
        return a0 * dd.x * (float)s0 + a1 * dd.z * (float)s1 - (b0 * dd.y + b1 * dd.w);
    }
};
/// Q6_K unit: 16 elements of each of a superblock half's 4 sub-blocks.
template <> struct Q8Unit<Q6_K> {
    static constexpr int ELEMS = 64;
    int A[4], B[4], H[4], S;
    float d;
    __device__ static int at(const unsigned char* p) {
        const unsigned short* s = (const unsigned short*)p;
        return (int)(s[0] | ((unsigned int)s[1] << 16));
    }
    __device__ void load(const unsigned char* row, unsigned int u) {
        const unsigned char* blk = row + (size_t)(u / 4) * 210;
        unsigned int h = (u % 4) / 2, l0 = (u % 2) * 16;
        const unsigned char* ql = blk + h * 64 + l0;
        const unsigned char* qh = blk + 128 + h * 32 + l0;
        for (int k = 0; k < 4; ++k) {
            A[k] = at(ql + 4 * k);
            B[k] = at(ql + 32 + 4 * k);
            H[k] = at(qh + 4 * k);
        }
        const unsigned char* sc = blk + 192 + h * 8 + (u % 2);
        S = sc[0] | (sc[2] << 8) | (sc[4] << 16) | (sc[6] << 24);
        d = (float)f16_bits(*(const unsigned short*)(blk + 208));
    }
    __device__ float dot(unsigned int u, const signed char* xq, const float2* xd) const {
        unsigned int b = u / 4, h = (u % 4) / 2, l0 = (u % 2) * 16;
        float r = 0.f;
        for (int p = 0; p < 4; ++p) {
            unsigned int j = 4 * h + p;
            int4 x = *(const int4*)(xq + (size_t)b * 256 + j * 32 + l0);
            int xv[4] = {x.x, x.y, x.z, x.w};
            int s = 0;
            for (int k = 0; k < 4; ++k) {
                int lo = p & 1 ? B[k] : A[k];
                lo = p & 2 ? (lo >> 4) & 0x0F0F0F0F : lo & 0x0F0F0F0F;
                int hi = ((H[k] >> (2 * p)) << 4) & 0x30303030;
                int q = (((lo | hi) | 0x80808080) - 0x20202020) ^ 0x80808080;
                s = dot4(q, xv[k], s);
            }
            r += (float)(signed char)(S >> 8 * p) * xd[b * 8 + j].x * (float)s;
        }
        return d * r;
    }
};

/// `gemv_rows` over int8 `xq` from `quantize_q8`, by int8 dot products.
template <int T, int R, int W>
__device__ void gemv_q8(const unsigned char* w0, const unsigned char* w1, const unsigned char* w2,
                        const signed char* xq, float* y0, float* y1, float* y2, unsigned int r0,
                        unsigned int r1, unsigned int r2, unsigned int n, unsigned int cols) {
    unsigned int units = cols / Q8Unit<T>::ELEMS;
    unsigned int span = lane_span(units), per = 32 / span;
    Pick m = pick(w0, w1, w2, y0, y1, y2, r0, r1, r2, 8 * W * per);
    unsigned int g = threadIdx.x / 32, lane = threadIdx.x % span, sub = (threadIdx.x & 31) / span;
    unsigned int row0 = ((m.block * 8 + g) * per + sub) * W;
    if (row0 >= m.rows) return;
    const float2* xd = (const float2*)(xq + (size_t)n * cols);
    float acc[W][R] = {};
    for (unsigned int u = lane; u < units; u += span) {
        Q8Unit<T> wv[W];
        for (int w = 0; w < W; ++w) wv[w].load(row_ptr<T>(m.w, min(row0 + w, m.rows - 1), cols), u);
        for (int i = 0; i < R; ++i) {
            if (i >= (int)n) break;
            for (int w = 0; w < W; ++w)
                acc[w][i] += wv[w].dot(u, xq + (size_t)i * cols, xd + (size_t)i * cols / 32);
        }
    }
    for (int i = 0; i < R; ++i) {
        if (i >= (int)n) break;
        for (int w = 0; w < W; ++w) {
            float t = acc[w][i];
            for (unsigned int off = span / 2; off > 0; off >>= 1) t += SHFL_XOR(t, off, 32);
            if (lane == 0 && row0 + w < m.rows) m.y[(size_t)i * m.rows + row0 + w] = t;
        }
    }
}

#if ZETNA_WMMA
template <int T>
__device__ void gemv_wmma(const unsigned char* w0, const unsigned char* w1, const unsigned char* w2,
                          const float* x, float* y0, float* y1, float* y2, unsigned int r0,
                          unsigned int r1, unsigned int r2, unsigned int n, unsigned int cols) {
    constexpr int TK = 256, P = TK + 8;
    __shared__ f16 xs[16][P];
    __shared__ f16 ws[4][16][P];
    Pick m = pick(w0, w1, w2, y0, y1, y2, r0, r1, r2, 64);
    unsigned int tid = threadIdx.x, g = tid >> 5, lane = tid & 31;
    unsigned int out0 = m.block * 64 + g * 16;
    f8 acc = {};
    float v[32];
    for (unsigned int e = tid; e < (16 - n) * (TK / 8); e += 128)
        *(h8*)&xs[n + e / (TK / 8)][(e % (TK / 8)) * 8] = h8{};
    for (unsigned int k0 = 0; k0 < cols; k0 += TK) {
        for (unsigned int e = tid; e < n * (TK / 8); e += 128) {
            unsigned int i = e / (TK / 8), k = (e % (TK / 8)) * 8;
            h8 h = {};
            if (k0 + k < cols) {
                const float4* src = (const float4*)(x + (size_t)i * cols + k0 + k);
                float4 q0 = src[0], q1 = src[1];
                h = h8{(f16)q0.x, (f16)q0.y, (f16)q0.z, (f16)q0.w,
                       (f16)q1.x, (f16)q1.y, (f16)q1.z, (f16)q1.w};
            }
            *(h8*)&xs[i][k] = h;
        }
        for (int j = 0; j < 4; ++j) {
            unsigned int row = (lane >> 3) + 4 * j, c = (k0 / 32) + (lane & 7);
            unsigned int o = out0 + row;
            if (o < m.rows && c < cols / 32) {
                chunk<T>(row_ptr<T>(m.w, o, cols), c, v);
            } else {
                for (int l = 0; l < 32; ++l) v[l] = 0.f;
            }
            for (int q = 0; q < 4; ++q) {
                h8 h;
                for (int e = 0; e < 8; ++e) h[e] = (f16)v[q * 8 + e];
                *(h8*)&ws[g][row][(lane & 7) * 32 + q * 8] = h;
            }
        }
        __syncthreads();
        for (int kk = 0; kk < TK / 16; ++kk) {
            h8 a = *(const h8*)&xs[lane & 15][kk * 16 + (lane >> 4) * 8];
            h8 b = *(const h8*)&ws[g][lane & 15][kk * 16 + (lane >> 4) * 8];
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc);
        }
        __syncthreads();
    }
    unsigned int o = out0 + (lane & 15);
    if (o >= m.rows) return;
    for (int e = 0; e < 8; ++e) {
        unsigned int i = (lane >> 4) * 8 + e;
        if (i < n) m.y[(size_t)i * m.rows + o] = acc[e];
    }
}
#endif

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
    for (int off = 16; off > 0; off >>= 1) sum += SHFL_XOR(sum, off, 32);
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
    __shared__ f16 as[64][72];
    __shared__ f16 bs[64][72];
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
        for (int l = 0; l < 32; ++l) bs[slot][half * 32 + l] = (f16)v[l];
        bool live = m0 + slot < n && c < chunks;
        const float* src = x + (size_t)(m0 + slot) * cols + c * 32;
        for (int l = 0; l < 32; ++l) as[slot][half * 32 + l] = live ? (f16)src[l] : (f16)0.f;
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

extern "C" __global__ __launch_bounds__(256) void to_f16(const float* x, f16* y, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i * 8 >= n) return;
    const float4* src = (const float4*)(x + (size_t)i * 8);
    float4 p = src[0], q = src[1];
    *(h8*)(y + (size_t)i * 8) = h8{(f16)p.x, (f16)p.y, (f16)p.z, (f16)p.w,
                                  (f16)q.x, (f16)q.y, (f16)q.z, (f16)q.w};
}

#if ZETNA_WMMA
#define GEMM_GROUP 4
template <int T>
struct Raw {
    uint4 v[2];
};
template <>
struct Raw<Q4_K> {
    uint4 h, v[2];
};
template <>
struct Raw<Q6_K> {
    uint4 l[2], v[2];
    unsigned short s, d;
};
struct __attribute__((packed, aligned(2))) U4 {
    uint4 v;
};

template <int T>
__device__ __forceinline__ void raw_load(const unsigned char* row, unsigned int c, Raw<T>& r) {
    const unsigned char* b = row + (size_t)(c / 8) * Layout<T>::B;
    unsigned int j = c % 8;
    if constexpr (T == Q4_K) {
        r.h = *(const uint4*)b;
        const uint4* q = (const uint4*)(b + 16 + 32 * (j / 2));
        r.v[0] = q[0];
        r.v[1] = q[1];
    } else if constexpr (T == Q6_K) {
        unsigned int half = j / 4, part = j % 4;
        const U4* l = (const U4*)(b + half * 64 + (part & 1) * 32);
        const U4* h = (const U4*)(b + 128 + half * 32);
        r.l[0] = l[0].v;
        r.l[1] = l[1].v;
        r.v[0] = h[0].v;
        r.v[1] = h[1].v;
        r.s = *(const unsigned short*)(b + 192 + half * 8 + 2 * part);
        r.d = *(const unsigned short*)(b + 208);
    }
}

template <int T>
__device__ __forceinline__ void raw_decode(const Raw<T>& r, unsigned int c, f16* dst) {
    unsigned int j = c % 8;
    unsigned int q[8] = {r.v[0].x, r.v[0].y, r.v[0].z, r.v[0].w,
                         r.v[1].x, r.v[1].y, r.v[1].z, r.v[1].w};
    if constexpr (T == Q4_K) {
        auto at = [&](unsigned int k) {
            unsigned int w = k < 4 ? r.h.y : k < 8 ? r.h.z : r.h.w;
            return (w >> (8 * (k % 4))) & 0xff;
        };
        float d = (float)f16_bits(r.h.x & 0xffff), dmin = (float)f16_bits(r.h.x >> 16), sc, m;
        if (j < 4) {
            sc = at(j) & 63;
            m = at(j + 4) & 63;
        } else {
            sc = (at(j + 4) & 0xF) | ((at(j - 4) >> 6) << 4);
            m = (at(j + 4) >> 4) | ((at(j) >> 6) << 4);
        }
        typedef _Float16 h2 __attribute__((ext_vector_type(2)));
        h2 a = (h2)(f16)(d * sc), o = (h2)(f16)(dmin * m), base = (h2)(f16)1024.f;
        int sh = (j & 1) * 4;
        for (int g = 0; g < 4; ++g) {
            unsigned int out[4];
            for (int k = 0; k < 2; ++k) {
                unsigned int n = (q[g * 2 + k] >> sh) & 0x0F0F0F0F;
                for (int p = 0; p < 2; ++p) {
                    unsigned int v = __builtin_amdgcn_perm(n, 0x64646464u, p ? 0x00070006u : 0x00050004u);
                    h2 x = __builtin_bit_cast(h2, v) - base;
                    out[k * 2 + p] = __builtin_bit_cast(unsigned int, x * a - o);
                }
            }
            *(uint4*)(dst + g * 8) = uint4{out[0], out[1], out[2], out[3]};
        }
    } else if constexpr (T == Q6_K) {
        unsigned int lw[8] = {r.l[0].x, r.l[0].y, r.l[0].z, r.l[0].w,
                              r.l[1].x, r.l[1].y, r.l[1].z, r.l[1].w};
        unsigned int part = j % 4;
        float d = (float)f16_bits(r.d);
        float s0 = d * (float)(signed char)(r.s & 0xff), s1 = d * (float)(signed char)(r.s >> 8);
        int ls = (part & 2) * 2, hs = 2 * part;
        for (int g = 0; g < 4; ++g) {
            h8 h;
            for (int e = 0; e < 8; ++e) {
                int l = g * 8 + e;
                int lo = (lw[l / 4] >> (8 * (l % 4) + ls)) & 0xF;
                int hi = (q[l / 4] >> (8 * (l % 4) + hs)) & 3;
                h[e] = (f16)((l < 16 ? s0 : s1) * (float)((lo | (hi << 4)) - 32));
            }
            *(h8*)(dst + g * 8) = h;
        }
    }
}

/// Slice `blockIdx.y` of `gridDim.y` equal slices of `cols`; slice 0 goes to
/// `y` and slice `s` to `part[s - 1]`.
template <int T>
__device__ void gemm_q(const unsigned char* w, const f16* x, float* y, float* part,
                       unsigned int n, unsigned int rows, unsigned int cols) {
    constexpr bool PRE = T == Q4_K || T == Q6_K;
    __shared__ f16 as[128][72];
    __shared__ f16 bs[128][72];
    unsigned int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    unsigned int wm = wave >> 1, wn = wave & 1;
    unsigned int mt = (n + 127) / 128, nt = (rows + 127) / 128;
    unsigned int span = GEMM_GROUP * nt, first = blockIdx.x / span * GEMM_GROUP;
    unsigned int size = min(mt - first, (unsigned int)GEMM_GROUP), in = blockIdx.x % span;
    unsigned int m0 = (first + in % size) * 128, o0 = in / size * 128;
    unsigned int r = tid >> 1, k0 = (tid & 1) * 32;
    bool a_live = m0 + r < n;
    const h8* xa = (const h8*)(x + (size_t)min(m0 + r, n - 1) * cols + k0);
    const unsigned char* wr = row_ptr<T>(w, min(o0 + r, rows - 1), cols);
    h8 ra[4];
    Raw<T> rb;
    auto load = [&](unsigned int c) {
        for (int v = 0; v < 4; ++v) ra[v] = a_live ? xa[c / 8 + v] : h8{};
        if constexpr (PRE) raw_load<T>(wr, (c + k0) / 32, rb);
    };
    unsigned int span_k = cols / gridDim.y, kb = blockIdx.y * span_k, ke = kb + span_k;
    if (blockIdx.y > 0) y = part + (size_t)(blockIdx.y - 1) * n * rows;
    f8 acc[2][4] = {};
    load(kb);
    for (unsigned int c = kb; c < ke; c += 64) {
        for (int v = 0; v < 4; ++v) *(h8*)&as[r][k0 + v * 8] = ra[v];
        if constexpr (PRE) {
            raw_decode<T>(rb, (c + k0) / 32, &bs[r][k0]);
        } else {
            float v[32];
            chunk<T>(wr, (c + k0) / 32, v);
            for (int q = 0; q < 4; ++q) {
                h8 h;
                for (int e = 0; e < 8; ++e) h[e] = (f16)v[q * 8 + e];
                *(h8*)&bs[r][k0 + q * 8] = h;
            }
        }
        __syncthreads();
        if (c + 64 < ke) load(c + 64);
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

#define ROWS2_W 1
#define ROWS4_W 4
#define ROWS8_W 4
#define ROWS16_W 2
#define GEMV_ROWS(NAME, T, R, W)                                                                  \
    extern "C" __global__ __launch_bounds__(256) void gemv_rows##R##_##NAME(                      \
        PICKED_ARGS, unsigned int n, unsigned int cols) {                                        \
        gemv_rows<T, R, W>(w0, w1, w2, x, y0, y1, y2, r0, r1, r2, n, cols);                       \
    }
#define PICKED_ARGS                                                                               \
    const unsigned char *w0, const unsigned char *w1, const unsigned char *w2, const float *x,    \
        float *y0, float *y1, float *y2, unsigned int r0, unsigned int r1, unsigned int r2
#if ZETNA_WMMA
#define WMMA_ENTRY(NAME, T)                                                                       \
    extern "C" __global__ __launch_bounds__(128) void gemm_wmma_##NAME(PICKED_ARGS, unsigned int n, \
                                                                       unsigned int cols) {       \
        gemm_wmma<T>(w0, w1, w2, x, y0, y1, y2, r0, r1, r2, n, cols);                             \
    }                                                                                             \
    extern "C" __global__ __launch_bounds__(128) void gemv_wmma_##NAME(PICKED_ARGS, unsigned int n, \
                                                                       unsigned int cols) {       \
        gemv_wmma<T>(w0, w1, w2, x, y0, y1, y2, r0, r1, r2, n, cols);                             \
    }                                                                                             \
    extern "C" __global__ __launch_bounds__(256) void gemm_q_##NAME(                             \
        const unsigned char* w, const f16* x, float* y, float* part, unsigned int n,              \
        unsigned int rows, unsigned int cols) {                                                   \
        gemm_q<T>(w, x, y, part, n, rows, cols);                                                  \
    }
#else
#define WMMA_ENTRY(NAME, T)
#endif
#define MATMUL(NAME, T) MATMUL_BASE(NAME, T) WMMA_ENTRY(NAME, T)
#define MATMUL_BASE(NAME, T)                                                                      \
    extern "C" __global__ __launch_bounds__(256) void gemv_##NAME(PICKED_ARGS, unsigned int cols) { \
        gemv<T>(w0, w1, w2, x, y0, y1, y2, r0, r1, r2, cols);                                     \
    }                                                                                             \
    GEMV_ROWS(NAME, T, 2, ROWS2_W)                                                             \
    GEMV_ROWS(NAME, T, 4, ROWS4_W)                                                             \
    GEMV_ROWS(NAME, T, 8, ROWS8_W)                                                             \
    GEMV_ROWS(NAME, T, 16, ROWS16_W)                                                           \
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
    }
MATMUL_BASE(q8_0, Q8_0)
#if ZETNA_WMMA
extern "C" __global__ __launch_bounds__(128) void gemm_wmma_q8_0(
    const unsigned char* w0, const unsigned char* w1, const unsigned char* w2, const float* x,
    float* y0, float* y1, float* y2, unsigned int r0, unsigned int r1, unsigned int r2,
    unsigned int n, unsigned int cols) {
    __shared__ f16 as[64][40];
    __shared__ f16 bs[64][40];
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
            for (int j = 0; j < 16; ++j) as[slot][k0 + j] = (f16)src[j];
        } else {
            for (int j = 0; j < 16; ++j) as[slot][k0 + j] = (f16)0.f;
        }
        if (o0 + slot < rows) {
            const unsigned char* blk = m.w + ((size_t)(o0 + slot) * blocks + b) * 34;
            if (k0 == 0) {
                unsigned short bits = (unsigned short)(blk[0] | (blk[1] << 8));
                ds[slot] = (float)f16_bits(bits);
            }
            const signed char* q = (const signed char*)(blk + 2);
            for (int j = 0; j < 16; ++j) bs[slot][k0 + j] = (f16)q[k0 + j];
        } else {
            if (k0 == 0) ds[slot] = 0.f;
            for (int j = 0; j < 16; ++j) bs[slot][k0 + j] = (f16)0.f;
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
#if ZETNA_WMMA
extern "C" __global__ __launch_bounds__(128) void gemv_wmma_q8_0(PICKED_ARGS, unsigned int n,
                                                                 unsigned int cols) {
    gemv_wmma<Q8_0>(w0, w1, w2, x, y0, y1, y2, r0, r1, r2, n, cols);
}
#endif
MATMUL(iq4_nl, IQ4_NL)
MATMUL(q4_k, Q4_K)
MATMUL(q5_k, Q5_K)
MATMUL(q6_k, Q6_K)
MATMUL(iq4_xs, IQ4_XS)
#define Q8_W 2
#define GEMV_Q8(NAME, T, R)                                                                       \
    extern "C" __global__ __launch_bounds__(256) void gemv_q8_##R##_##NAME(                       \
        const unsigned char* w0, const unsigned char* w1, const unsigned char* w2,               \
        const signed char* xq, float* y0, float* y1, float* y2, unsigned int r0, unsigned int r1, \
        unsigned int r2, unsigned int n, unsigned int cols) {                                     \
        gemv_q8<T, R, Q8_W>(w0, w1, w2, xq, y0, y1, y2, r0, r1, r2, n, cols);                     \
    }
#define Q8_ENTRY(NAME, T)                                                                         \
    GEMV_Q8(NAME, T, 1) GEMV_Q8(NAME, T, 2) GEMV_Q8(NAME, T, 4) GEMV_Q8(NAME, T, 8) GEMV_Q8(NAME, T, 16)
Q8_ENTRY(q8_0, Q8_0)
Q8_ENTRY(q4_k, Q4_K)
Q8_ENTRY(q6_k, Q6_K)
