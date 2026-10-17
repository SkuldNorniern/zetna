extern "C" __global__ __launch_bounds__(256) void gemv_q8_0(
    const unsigned char* w, const float* x, float* y, unsigned int rows, unsigned int cols) {
    unsigned int row = blockIdx.x * 8 + threadIdx.x / 32;
    unsigned int lane = threadIdx.x & 31;
    if (row >= rows) return;
    unsigned int blocks = cols / 32;
    const unsigned char* r = w + (size_t)row * blocks * 34;
    float sum = 0.f;
    for (unsigned int b = lane; b < blocks; b += 32) {
        const unsigned char* blk = r + b * 34;
        unsigned short bits = (unsigned short)(blk[0] | (blk[1] << 8));
        float d = (float)__builtin_bit_cast(_Float16, bits);
        const signed char* q = (const signed char*)(blk + 2);
        const float* xv = x + b * 32;
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < 32; ++j) s += (float)q[j] * xv[j];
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
    const unsigned char* w, const float* x, float* y, unsigned int n, unsigned int rows,
    unsigned int cols) {
    __shared__ float xs[32][68];
    __shared__ float ws[32][68];
    unsigned int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    unsigned int m0 = blockIdx.y * 64, o0 = blockIdx.x * 64;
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
    const float* q, const float* keys, const float* values, float* out, unsigned int pos0,
    unsigned int d, unsigned int heads, unsigned int group, unsigned int kv_stride, float scale) {
    __shared__ float qs[512];
    __shared__ float sc[128];
    __shared__ float red[128];
    unsigned int h = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    unsigned int len = pos0 + r + 1;
    unsigned int kv = (h / group) * d;
    const float* qh = q + ((size_t)r * heads + h) * d;
    for (unsigned int i = tid; i < d; i += 128) qs[i] = qh[i];
    __syncthreads();
    float m = -__builtin_inff(), l = 0.f;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (unsigned int c = 0; c < len; c += 128) {
        unsigned int t = c + tid;
        float s = -__builtin_inff();
        if (t < len) {
            const float* k = keys + (size_t)t * kv_stride + kv;
            s = 0.f;
            for (unsigned int i = 0; i < d; ++i) s += qs[i] * k[i];
            s *= scale;
        }
        float mn = fmaxf(m, block_reduce(s, red, true));
        float p = t < len ? __expf(s - mn) : 0.f;
        sc[tid] = p;
        float corr = __expf(m - mn);
        l = l * corr + block_reduce(p, red, false);
        unsigned int span = min(128u, len - c);
        for (int j = 0; j < 4; ++j) {
            unsigned int i = tid + j * 128;
            if (i >= d) break;
            float a = acc[j] * corr;
            for (unsigned int u = 0; u < span; ++u)
                a += sc[u] * values[(size_t)(c + u) * kv_stride + kv + i];
            acc[j] = a;
        }
        m = mn;
        __syncthreads();
    }
    float inv = 1.f / l;
    for (int j = 0; j < 4; ++j) {
        unsigned int i = tid + j * 128;
        if (i < d) out[((size_t)r * heads + h) * d + i] = acc[j] * inv;
    }
}
