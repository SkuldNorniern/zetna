#define MOE_TOP_K 16

/// Router logits: one wave per expert (8 per block, `blockIdx.y` the row),
/// lanes across `h`.
extern "C" __global__ __launch_bounds__(256) void moe_logits(
    const float* x, const float* router, float* logits, unsigned int h, unsigned int experts) {
    unsigned int lane = threadIdx.x & 31, ex = blockIdx.x * 8 + (threadIdx.x >> 5);
    unsigned int row = blockIdx.y;
    if (ex >= experts) return;
    const float* xr = x + (size_t)row * h;
    const float* w = router + (size_t)ex * h;
    float s = 0.f;
    if ((h & 3) == 0) {
        const float4* w4 = (const float4*)w;
        const float4* x4 = (const float4*)xr;
        for (unsigned int i = lane; i < h / 4; i += 32) {
            float4 a = w4[i], b = x4[i];
            s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
    } else {
        for (unsigned int i = lane; i < h; i += 32) s += w[i] * xr[i];
    }
    for (int off = 16; off > 0; off >>= 1) s += SHFL_XOR(s, off, 32);
    if (lane == 0) logits[(size_t)row * experts + ex] = s;
}

/// Softmax over the `experts` router logits of each row (`blockIdx.x`), then
/// the `k` largest picks in order, with their weights renormalized over the
/// picks. A thread per expert; the block may be wider than `experts`.
extern "C" __global__ __launch_bounds__(1024) void moe_route(
    const float* logits, unsigned int* ids, float* wts, unsigned int k, unsigned int experts) {
    __shared__ float wv[32];
    __shared__ unsigned int wi[32];
    unsigned int waves = blockDim.x / 32;
    unsigned int row = blockIdx.x, e = threadIdx.x, lane = e & 31, wave = e >> 5;
    bool real = e < experts;
    float s = real ? logits[(size_t)row * experts + e] : -ZINF;
    float m = s;
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, SHFL_XOR(m, off, 32));
    if (lane == 0) wv[wave] = m;
    __syncthreads();
    float mx = wv[0];
    for (unsigned int w = 1; w < waves; ++w) mx = fmaxf(mx, wv[w]);
    __syncthreads();
    float ex = real ? __expf(s - mx) : 0.f, t = ex;
    for (int off = 16; off > 0; off >>= 1) t += SHFL_XOR(t, off, 32);
    if (lane == 0) wv[wave] = t;
    __syncthreads();
    float sum = 0.f;
    for (unsigned int w = 0; w < waves; ++w) sum += wv[w];
    float p = real ? ex / sum : -2.f;
    __syncthreads();
    bool taken = false;
    float vals[MOE_TOP_K];
    unsigned int picks[MOE_TOP_K];
    for (unsigned int j = 0; j < k; ++j) {
        float v = taken ? -1.f : p;
        unsigned int vi = e;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = SHFL_XOR(v, off, 32);
            unsigned int oi = SHFL_XOR(vi, off, 32);
            if (ov > v || (ov == v && oi < vi)) {
                v = ov;
                vi = oi;
            }
        }
        if (lane == 0) {
            wv[wave] = v;
            wi[wave] = vi;
        }
        __syncthreads();
        float bv = wv[0];
        unsigned int bi = wi[0];
        for (unsigned int w = 1; w < waves; ++w)
            if (wv[w] > bv || (wv[w] == bv && wi[w] < bi)) {
                bv = wv[w];
                bi = wi[w];
            }
        vals[j] = bv;
        picks[j] = bi;
        if (e == bi) taken = true;
        __syncthreads();
    }
    if (e == 0) {
        float total = 0.f;
        for (unsigned int j = 0; j < k; ++j) total += vals[j];
        for (unsigned int j = 0; j < k; ++j) {
            ids[row * k + j] = picks[j];
            wts[row * k + j] = vals[j] / total;
        }
    }
}

/// Counts each of the `p` routed pairs in `tally[expert]`.
extern "C" __global__ __launch_bounds__(256) void moe_tally(
    const unsigned int* ids, unsigned int* tally, unsigned int p) {
    unsigned int i = blockIdx.x * 256 + threadIdx.x;
    if (i < p) atomicAdd(&tally[ids[i]], 1u);
}

/// Copies `n` experts of `bytes` bytes each from expert `from` of `src` to
/// slot `to` of `dst`, 64 bytes per thread. `bytes` is a multiple of 8.
extern "C" __global__ __launch_bounds__(256) void moe_fetch(
    const unsigned long long* src, unsigned long long* dst, unsigned int from, unsigned int to,
    unsigned int n, unsigned int bytes) {
    size_t words = bytes / 8, end = (size_t)n * words;
    size_t i = ((size_t)blockIdx.x * 256 + threadIdx.x) * 8;
    const unsigned long long* s = src + (size_t)from * words;
    unsigned long long* d = dst + (size_t)to * words;
    for (size_t j = i; j < min(i + 8, end); ++j) d[j] = s[j];
}

/// Sorts the `p` pairs by expert: `order` lists pair indices expert by
/// expert, `pos` gives each pair its slot in `order`, and `start[e]` is the
/// first slot of expert `e` (`start[E]` is `p`); `start[E + 1]` counts the
/// experts with pairs and `start[E + 2..]` lists them, for `E` experts. A
/// thread per expert; the block may be wider than `E`.
extern "C" __global__ __launch_bounds__(1024) void moe_group(
    const unsigned int* ids, unsigned int* order, unsigned int* pos, unsigned int* start,
    unsigned int p, unsigned int E) {
    __shared__ unsigned int sc[1024];
    __shared__ unsigned int ac[1024];
    unsigned int e = threadIdx.x, width = blockDim.x;
    unsigned int c = 0;
    if (e < E)
        for (unsigned int i = 0; i < p; ++i) c += ids[i] == e;
    sc[e] = c;
    ac[e] = c > 0;
    __syncthreads();
    for (unsigned int off = 1; off < width; off <<= 1) {
        unsigned int v = e >= off ? sc[e - off] : 0;
        unsigned int a = e >= off ? ac[e - off] : 0;
        __syncthreads();
        sc[e] += v;
        ac[e] += a;
        __syncthreads();
    }
    if (e >= E) return;
    unsigned int s0 = sc[e] - c;
    start[e] = s0;
    if (e == 0) start[E] = p;
    if (e == E - 1) start[E + 1] = ac[e];
    if (c > 0) start[E + 2 + ac[e] - 1] = e;
    unsigned int j = 0;
    for (unsigned int i = 0; i < p; ++i) {
        if (ids[i] == e) {
            order[s0 + j] = i;
            pos[i] = s0 + j;
            ++j;
        }
    }
}

/// Quantizes the normalized row of each sorted pair like `quantize_q8`: row
/// `s` of `xq` is row `order[s] / k` of `x`.
extern "C" __global__ __launch_bounds__(256) void moe_gather_q8(
    const float* x, const unsigned int* order, signed char* xq, unsigned int p, unsigned int k,
    unsigned int h) {
    unsigned int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= p * h) return;
    unsigned int s = i / h, j = i % h;
    q8_store(x[(size_t)(order[s] / k) * h + j], i, xq, p * h);
}

/// `map` entry of an expert that has no slot in `hot`.
#define NO_SLOT 0xFFFFFFFFu

/// Expert `blockIdx.y` over its run of sorted pairs in `xq` (`total` pairs of
/// `cols` int8 values, then their block scales), `R` pairs per pass. With
/// `mapped`, an expert is read from slot `map[expert]` of `hot` when it has one.
template <int T, int R, int W>
__device__ void moe_gemv(const unsigned char* w, const signed char* xq, float* y,
                         const unsigned int* start, const unsigned char* hot,
                         const unsigned int* map, unsigned int rows, unsigned int cols,
                         unsigned int total, unsigned int expert_bytes, unsigned int experts,
                         unsigned int mapped) {
    if (blockIdx.y >= start[experts + 1]) return;
    unsigned int e = start[experts + 2 + blockIdx.y], g = threadIdx.x / 32;
    unsigned int s0 = start[e], c = start[e + 1] - s0;
    if (c == 0) return;
    unsigned int slot = mapped ? map[e] : NO_SLOT;
    const unsigned char* we =
        slot == NO_SLOT ? w + (size_t)e * expert_bytes : hot + (size_t)slot * expert_bytes;
    unsigned int units = cols / Q8Unit<T>::ELEMS;
    unsigned int span = lane_span(units), per = 32 / span;
    unsigned int lane = threadIdx.x % span, sub = (threadIdx.x & 31) / span;
    unsigned int row0 = ((blockIdx.x * 8 + g) * per + sub) * W;
    if ((blockIdx.x * 8 + g) * per * W >= rows) return;
    const float2* xd_all = (const float2*)(xq + (size_t)total * cols);
    for (unsigned int i0 = 0; i0 < c; i0 += R) {
        unsigned int n = min((unsigned int)R, c - i0);
        const signed char* xr = xq + (size_t)(s0 + i0) * cols;
        const float2* xdr = xd_all + (size_t)(s0 + i0) * cols / 32;
        float acc[W][R] = {};
        for (unsigned int u = lane; u < units; u += span) {
            Q8Unit<T> wv[W];
            for (int w2 = 0; w2 < W; ++w2)
                wv[w2].load(row_ptr<T>(we, min(row0 + w2, rows - 1), cols), u);
            for (int i = 0; i < R; ++i) {
                if (i >= (int)n) break;
                for (int w2 = 0; w2 < W; ++w2)
                    acc[w2][i] += wv[w2].dot(u, xr + (size_t)i * cols, xdr + (size_t)i * cols / 32);
            }
        }
        for (int i = 0; i < R; ++i) {
            if (i >= (int)n) break;
            for (int w2 = 0; w2 < W; ++w2) {
                float t = acc[w2][i];
                for (unsigned int off = span / 2; off > 0; off >>= 1) t += SHFL_XOR(t, off, 32);
                if (lane == 0 && row0 + w2 < rows)
                    y[(size_t)(s0 + i0 + i) * rows + row0 + w2] = t;
            }
        }
    }
}

#define MOE_GEMV(NAME, T)                                                                         \
    extern "C" __global__ __launch_bounds__(256) void moe_gemv_##NAME(                            \
        const unsigned char* w, const signed char* xq, float* y, const unsigned int* start,       \
        const unsigned char* hot, const unsigned int* map, unsigned int rows, unsigned int cols,  \
        unsigned int total, unsigned int expert_bytes, unsigned int experts,                      \
        unsigned int mapped) {                                                                    \
        moe_gemv<T, 8, 2>(w, xq, y, start, hot, map, rows, cols, total, expert_bytes, experts,    \
                          mapped);                                                                \
    }
MOE_GEMV(q4_k, Q4_K)
MOE_GEMV(q6_k, Q6_K)
MOE_GEMV(iq3_xxs, IQ3_XXS)
MOE_GEMV(iq3_s, IQ3_S)
MOE_GEMV(iq4_xs, IQ4_XS)

/// Sums each row's `k` expert outputs, `dn` in sorted pair order, weighted by `wts`.
extern "C" __global__ __launch_bounds__(256) void moe_combine(
    const float* dn, const float* wts, const unsigned int* pos, float* out, unsigned int n,
    unsigned int k, unsigned int h) {
    unsigned int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n * h) return;
    unsigned int row = i / h, j = i % h;
    float a = 0.f;
    for (unsigned int kk = 0; kk < k; ++kk)
        a += wts[row * k + kk] * dn[(size_t)pos[row * k + kk] * h + j];
    out[i] = a;
}

/// Gathers the pairs' rows of `x` in sorted order into `y` as f16.
extern "C" __global__ __launch_bounds__(256) void moe_gather_h(
    const float* x, const unsigned int* order, f16* y, unsigned int p, unsigned int k,
    unsigned int h) {
    unsigned int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= p * h) return;
    unsigned int s = i / h, j = i % h;
    y[i] = (f16)x[(size_t)(order[s] / k) * h + j];
}

#if ZETNA_WMMA
/// Active expert `blockIdx.y`, output rows from `blockIdx.x * 64`, over its
/// run of sorted pairs in the f16 rows `x`, 32 pairs per pass.
template <int T>
__device__ void moe_gemm(const unsigned char* w, const f16* x, float* y, const unsigned int* start,
                         unsigned int rows, unsigned int cols, unsigned int expert_bytes,
                         unsigned int experts) {
    __shared__ f16 as[32][72];
    __shared__ f16 bs[64][72];
    if (blockIdx.y >= start[experts + 1]) return;
    unsigned int e = start[experts + 2 + blockIdx.y];
    unsigned int s0 = start[e], c = start[e + 1] - s0;
    if (c == 0) return;
    const unsigned char* we = w + (size_t)e * expert_bytes;
    unsigned int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, o0 = blockIdx.x * 64;
    unsigned int r = tid >> 1, k0 = (tid & 1) * 32, ar = tid >> 2, ak = (tid & 3) * 16;
    const unsigned char* wr = row_ptr<T>(we, min(o0 + r, rows - 1), cols);
    for (unsigned int m0 = 0; m0 < c; m0 += 32) {
        bool live = m0 + ar < c;
        const f16* xa = x + (size_t)(s0 + min(m0 + ar, c - 1)) * cols + ak;
        f8 acc[2] = {};
        Raw<T> rb;
        raw_load<T>(wr, k0 / 32, rb);
        for (unsigned int k = 0; k < cols; k += 64) {
            *(h8*)&as[ar][ak] = live ? *(const h8*)(xa + k) : h8{};
            *(h8*)&as[ar][ak + 8] = live ? *(const h8*)(xa + k + 8) : h8{};
            raw_decode<T>(rb, (k + k0) / 32, &bs[r][k0]);
            __syncthreads();
            if (k + 64 < cols) raw_load<T>(wr, (k + 64 + k0) / 32, rb);
            for (int kk = 0; kk < 4; ++kk) {
                h8 b = *(const h8*)&bs[wave * 16 + (lane & 15)][kk * 16 + (lane >> 4) * 8];
                for (int i = 0; i < 2; ++i) {
                    h8 a = *(const h8*)&as[i * 16 + (lane & 15)][kk * 16 + (lane >> 4) * 8];
                    acc[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc[i]);
                }
            }
            __syncthreads();
        }
        unsigned int col = o0 + wave * 16 + (lane & 15);
        if (col < rows)
            for (int i = 0; i < 2; ++i)
                for (int q = 0; q < 8; ++q) {
                    unsigned int row = m0 + i * 16 + (lane >> 4) * 8 + q;
                    if (row < c) y[(size_t)(s0 + row) * rows + col] = acc[i][q];
                }
    }
}

extern "C" __global__ __launch_bounds__(128) void moe_gemm_q4_k(
    const unsigned char* w, const f16* x, float* y, const unsigned int* start, unsigned int rows,
    unsigned int cols, unsigned int expert_bytes, unsigned int experts) {
    moe_gemm<Q4_K>(w, x, y, start, rows, cols, expert_bytes, experts);
}

extern "C" __global__ __launch_bounds__(128) void moe_gemm_q6_k(
    const unsigned char* w, const f16* x, float* y, const unsigned int* start, unsigned int rows,
    unsigned int cols, unsigned int expert_bytes, unsigned int experts) {
    moe_gemm<Q6_K>(w, x, y, start, rows, cols, expert_bytes, experts);
}
#endif
