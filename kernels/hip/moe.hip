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

/// Softmax over the `E` router logits of each row (`blockIdx.x`), then the
/// `k` largest picks in order, with their weights renormalized over the
/// picks.
template <int E>
__device__ void moe_route(const float* logits, unsigned int* ids, float* wts, unsigned int k) {
    constexpr int WAVES = E / 32;
    __shared__ float wv[WAVES];
    __shared__ unsigned int wi[WAVES];
    unsigned int row = blockIdx.x, e = threadIdx.x, lane = e & 31, wave = e >> 5;
    float s = logits[(size_t)row * E + e];
    float m = s;
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, SHFL_XOR(m, off, 32));
    if (lane == 0) wv[wave] = m;
    __syncthreads();
    float mx = wv[0];
    for (int w = 1; w < WAVES; ++w) mx = fmaxf(mx, wv[w]);
    __syncthreads();
    float ex = __expf(s - mx), t = ex;
    for (int off = 16; off > 0; off >>= 1) t += SHFL_XOR(t, off, 32);
    if (lane == 0) wv[wave] = t;
    __syncthreads();
    float sum = 0.f;
    for (int w = 0; w < WAVES; ++w) sum += wv[w];
    float p = ex / sum;
    __syncthreads();
    bool taken = false;
    float vals[8];
    unsigned int picks[8];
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
        for (int w = 1; w < WAVES; ++w)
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

/// Sorts the `p` pairs by expert: `order` lists pair indices expert by
/// expert, `pos` gives each pair its slot in `order`, and `start[e]` is the
/// first slot of expert `e` (`start[E]` is `p`); `start[E + 1]` counts the
/// experts with pairs and `start[E + 2..]` lists them. One block of `E`
/// threads.
template <int E>
__device__ void moe_group(const unsigned int* ids, unsigned int* order, unsigned int* pos,
                          unsigned int* start, unsigned int p) {
    __shared__ unsigned int sc[E];
    __shared__ unsigned int ac[E];
    unsigned int e = threadIdx.x;
    unsigned int c = 0;
    for (unsigned int i = 0; i < p; ++i) c += ids[i] == e;
    sc[e] = c;
    ac[e] = c > 0;
    __syncthreads();
    for (unsigned int off = 1; off < E; off <<= 1) {
        unsigned int v = e >= off ? sc[e - off] : 0;
        unsigned int a = e >= off ? ac[e - off] : 0;
        __syncthreads();
        sc[e] += v;
        ac[e] += a;
        __syncthreads();
    }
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

extern "C" __global__ __launch_bounds__(128) void moe_route_128(
    const float* logits, unsigned int* ids, float* wts, unsigned int k) {
    moe_route<128>(logits, ids, wts, k);
}

extern "C" __global__ __launch_bounds__(128) void moe_group_128(
    const unsigned int* ids, unsigned int* order, unsigned int* pos, unsigned int* start,
    unsigned int p) {
    moe_group<128>(ids, order, pos, start, p);
}

extern "C" __global__ __launch_bounds__(256) void moe_route_256(
    const float* logits, unsigned int* ids, float* wts, unsigned int k) {
    moe_route<256>(logits, ids, wts, k);
}

extern "C" __global__ __launch_bounds__(256) void moe_group_256(
    const unsigned int* ids, unsigned int* order, unsigned int* pos, unsigned int* start,
    unsigned int p) {
    moe_group<256>(ids, order, pos, start, p);
}

/// Copies the normalized row of each sorted pair: `y[s]` is row `order[s] / k`.
extern "C" __global__ __launch_bounds__(256) void moe_gather(
    const float* x, const unsigned int* order, float* y, unsigned int p, unsigned int k,
    unsigned int h) {
    unsigned int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= p * h) return;
    unsigned int s = i / h, j = i % h;
    y[i] = x[(size_t)(order[s] / k) * h + j];
}

/// Expert `blockIdx.y` over its run of sorted pairs in `xq` (`total` pairs of
/// `cols` int8 values, then their block scales), `R` pairs per pass.
template <int T, int R, int W>
__device__ void moe_gemv(const unsigned char* w, const signed char* xq, float* y,
                         const unsigned int* start, unsigned int rows, unsigned int cols,
                         unsigned int total, unsigned int expert_bytes, unsigned int experts) {
    if (blockIdx.y >= start[experts + 1]) return;
    unsigned int e = start[experts + 2 + blockIdx.y], g = threadIdx.x / 32;
    unsigned int s0 = start[e], c = start[e + 1] - s0;
    if (c == 0) return;
    const unsigned char* we = w + (size_t)e * expert_bytes;
    unsigned int units = cols / Q8Unit<T>::ELEMS;
    unsigned int span = lane_span(units), per = 32 / span;
    unsigned int lane = threadIdx.x % span, sub = (threadIdx.x & 31) / span;
    unsigned int row0 = ((blockIdx.x * 8 + g) * per + sub) * W;
    if (row0 >= rows) return;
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

extern "C" __global__ __launch_bounds__(256) void moe_gemv_q4_k(
    const unsigned char* w, const signed char* xq, float* y, const unsigned int* start,
    unsigned int rows, unsigned int cols, unsigned int total, unsigned int expert_bytes,
    unsigned int experts) {
    moe_gemv<Q4_K, 8, 2>(w, xq, y, start, rows, cols, total, expert_bytes, experts);
}

extern "C" __global__ __launch_bounds__(256) void moe_gemv_q6_k(
    const unsigned char* w, const signed char* xq, float* y, const unsigned int* start,
    unsigned int rows, unsigned int cols, unsigned int total, unsigned int expert_bytes,
    unsigned int experts) {
    moe_gemv<Q6_K, 8, 2>(w, xq, y, start, rows, cols, total, expert_bytes, experts);
}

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
