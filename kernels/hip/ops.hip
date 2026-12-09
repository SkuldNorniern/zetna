__device__ __forceinline__ float gelu_tanh(float x) {
    return 0.5f * x * (1.f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
}

__device__ __forceinline__ float glu_act(float g, unsigned int act) {
    return act ? gelu_tanh(g) : g / (1.f + __expf(-g));
}

extern "C" __global__ __launch_bounds__(256) void glu(const float* gate, const float* up, float* y,
                                                      unsigned int n, unsigned int act) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = glu_act(gate[i], act) * up[i];
}

/// `glu` that also leaves its output quantized like `quantize_q8`.
extern "C" __global__ __launch_bounds__(256) void glu_q8(const float* gate, const float* up, float* y,
                                                         signed char* xq, unsigned int count,
                                                         unsigned int act) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float v = glu_act(gate[i], act) * up[i];
    y[i] = v;
    q8_store(v, i, xq, count);
}

extern "C" __global__ __launch_bounds__(256) void glu_f16(const float* gate, const float* up, f16* y,
                                                          unsigned int n, unsigned int act) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i * 8 >= n) return;
    const float4* g = (const float4*)(gate + (size_t)i * 8);
    const float4* u = (const float4*)(up + (size_t)i * 8);
    float v[8] = {g[0].x, g[0].y, g[0].z, g[0].w, g[1].x, g[1].y, g[1].z, g[1].w};
    float w[8] = {u[0].x, u[0].y, u[0].z, u[0].w, u[1].x, u[1].y, u[1].z, u[1].w};
    h8 h;
    for (int e = 0; e < 8; ++e) h[e] = (f16)(glu_act(v[e], act) * w[e]);
    *(h8*)(y + (size_t)i * 8) = h;
}

/// Per (row, head): rms norm, times `w` when flags & 1, then neox rope over
/// the first `rope` dims at the row's position, angles divided by
/// `factors` when flags & 2.
extern "C" __global__ __launch_bounds__(128) void norm_rope(
    float* x, const float* w, const float* factors, const unsigned int* meta, unsigned int d,
    unsigned int heads, unsigned int rope, float base, float eps, unsigned int flags) {
    __shared__ float t[512];
    __shared__ float red[128];
    unsigned int row = blockIdx.x / heads, tid = threadIdx.x;
    float* hx = x + (size_t)blockIdx.x * d;
    float ss = 0.f;
    for (unsigned int i = tid; i < d; i += 128) {
        float v = hx[i];
        t[i] = v;
        ss += v * v;
    }
    float inv = rsqrtf(block_reduce(ss, red, false) / (float)d + eps);
    for (unsigned int i = tid; i < d; i += 128) t[i] *= (flags & 1) ? inv * w[i] : inv;
    __syncthreads();
    float pos = (float)meta[2 * row];
    unsigned int half = rope / 2;
    for (unsigned int i = tid; i < d; i += 128) {
        float y = t[i];
        if (i < rope) {
            unsigned int pair = i % half;
            float theta = pos * powf(base, -2.f * (float)pair / (float)rope);
            if (flags & 2) theta /= factors[pair];
            float c = cosf(theta), s = sinf(theta);
            y = i < half ? t[i] * c - t[i + half] * s : t[i - half] * s + t[i] * c;
        }
        hx[i] = y;
    }
}

/// Per row: `x = (x + rms(t) * wp) * scale[0]` (scale when flags & 1), then
/// `normed = rms(x) * wn` when flags & 2.
extern "C" __global__ __launch_bounds__(256) void post_add(
    float* x, const float* t, const float* wp, const float* scale, const float* wn, float* normed,
    unsigned int d, float eps, unsigned int flags) {
    __shared__ float red[256];
    size_t base = (size_t)blockIdx.x * d;
    unsigned int tid = threadIdx.x;
    float ss = 0.f;
    for (unsigned int i = tid; i < d; i += 256) {
        float v = t[base + i];
        ss += v * v;
    }
    float inv = rsqrtf(block_reduce(ss, red, false) / (float)d + eps);
    float s = (flags & 1) ? scale[0] : 1.f;
    float xs = 0.f;
    for (unsigned int i = tid; i < d; i += 256) {
        float v = (x[base + i] + t[base + i] * inv * wp[i]) * s;
        x[base + i] = v;
        xs += v * v;
    }
    if (!(flags & 2)) return;
    float xinv = rsqrtf(block_reduce(xs, red, false) / (float)d + eps);
    for (unsigned int i = tid; i < d; i += 256) normed[base + i] = x[base + i] * xinv * wn[i];
}

extern "C" __global__ __launch_bounds__(256) void scale(float* x, float s, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
}

extern "C" __global__ __launch_bounds__(256) void softcap(float* x, float cap, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = tanhf(x[i] / cap) * cap;
}

/// Per group of `n` (`blockIdx.x`): rms norm times row `group % wrap` of
/// `w` into `out`, and the same values quantized like `quantize_q8` into
/// `xq` over `total` elements. With `streams` > 0 the group first adds
/// row `group / streams` of `b`, gated by 2 sigmoid(`inj[group]`), into `x`.
extern "C" __global__ __launch_bounds__(1024) void group_rms_q8(
    float* x, const float* b, const float* inj, const float* w, float* out, signed char* xq,
    unsigned int n, unsigned int wrap, float eps, unsigned int total, unsigned int streams) {
    __shared__ float part[32];
    unsigned int g = blockIdx.x, tid = threadIdx.x;
    size_t base = (size_t)g * n;
    const float* wr = w + (size_t)(g % wrap) * n;
    float ss = 0.f;
    if (streams > 0) {
        const float* br = b + (size_t)(g / streams) * n;
        float gate = 2.f / (1.f + __expf(-inj[g]));
        for (unsigned int i = tid; i < n; i += blockDim.x) {
            float v = x[base + i] + gate * br[i];
            x[base + i] = v;
            ss += v * v;
        }
    } else {
        for (unsigned int i = tid; i < n; i += blockDim.x) {
            float v = x[base + i];
            ss += v * v;
        }
    }
    for (int off = 16; off > 0; off >>= 1) ss += SHFL_XOR(ss, off, 32);
    if ((tid & 31) == 0) part[tid / 32] = ss;
    __syncthreads();
    float t = 0.f;
    for (unsigned int j = 0; j < blockDim.x / 32; j++) t += part[j];
    float inv = rsqrtf(t / (float)n + eps);
    for (unsigned int i = tid; i < n; i += blockDim.x) {
        float v = x[base + i] * inv * wr[i];
        out[base + i] = v;
        q8_store(v, (unsigned int)(base + i), xq, total);
    }
}

/// Splits each row of `rank + k` mix inputs, scaled: silu of the first
/// `rank` into `lo`, also quantized like `quantize_q8` into `xq`, and the
/// last `k` into `inj`. `rank` is a multiple of 32.
extern "C" __global__ __launch_bounds__(256) void hc_split_q8(
    const float* x, float* lo, float* inj, signed char* xq, unsigned int rows, unsigned int rank,
    unsigned int k, float scale) {
    unsigned int i = blockIdx.x * 256 + threadIdx.x, w = rank + k, low = rows * rank;
    if (i < low) {
        unsigned int row = i / rank, j = i % rank;
        float v = x[(size_t)row * w + j] * scale;
        v = v / (1.f + __expf(-v));
        lo[i] = v;
        q8_store(v, i, xq, low);
    } else if (i < low + rows * k) {
        unsigned int t = i - low, row = t / k, j = t % k;
        inj[t] = x[(size_t)row * w + rank + j] * scale;
    }
}
