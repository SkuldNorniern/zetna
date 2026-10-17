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

extern "C" __global__ __launch_bounds__(256) void attn_decode(
    const float* q, const float* keys, const float* values, float* out, float* scores,
    unsigned int len, unsigned int d, unsigned int group, unsigned int kv_stride,
    unsigned int ctx, float scale) {
    __shared__ float red[256];
    unsigned int h = blockIdx.x;
    unsigned int kv = (h / group) * d;
    const float* qh = q + h * d;
    float* sc = scores + (size_t)h * ctx;
    float mx = -__builtin_inff();
    for (unsigned int t = threadIdx.x; t < len; t += blockDim.x) {
        const float* k = keys + (size_t)t * kv_stride + kv;
        float s = 0.f;
        for (unsigned int i = 0; i < d; ++i) s += qh[i] * k[i];
        s *= scale;
        sc[t] = s;
        mx = fmaxf(mx, s);
    }
    mx = block_reduce(mx, red, true);
    float sum = 0.f;
    for (unsigned int t = threadIdx.x; t < len; t += blockDim.x) {
        float e = __expf(sc[t] - mx);
        sc[t] = e;
        sum += e;
    }
    sum = block_reduce(sum, red, false);
    float inv = 1.f / sum;
    for (unsigned int i = threadIdx.x; i < d; i += blockDim.x) {
        float acc = 0.f;
        for (unsigned int t = 0; t < len; ++t)
            acc += sc[t] * values[(size_t)t * kv_stride + kv + i];
        out[h * d + i] = acc * inv;
    }
}
