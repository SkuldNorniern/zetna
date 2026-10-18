#if defined(__GFX12__) && (!defined(__AMDGCN_WAVEFRONT_SIZE__) || __AMDGCN_WAVEFRONT_SIZE__ == 32)
#define ZETNA_WMMA 1
#else
#define ZETNA_WMMA 0
#endif

#define KV_PAGE 64
#define KV_ROW(tab, t) ((size_t)(tab)[(t) / KV_PAGE] * KV_PAGE + (t) % KV_PAGE)

typedef _Float16 h8 __attribute__((ext_vector_type(8)));
typedef float f8 __attribute__((ext_vector_type(8)));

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

__device__ __forceinline__ float half_at(const unsigned char* p) {
    unsigned short bits = (unsigned short)(p[0] | (p[1] << 8));
    return (float)__builtin_bit_cast(_Float16, bits);
}
