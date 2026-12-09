#if defined(__CUDACC__)
#define ZETNA_WMMA 0
struct f16 {
    unsigned short x;
    f16() = default;
    __device__ f16(float f) { asm("cvt.rn.f16.f32 %0, %1;" : "=h"(x) : "f"(f)); }
    __device__ operator float() const {
        float f;
        asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(x));
        return f;
    }
};
struct __align__(16) h8 {
    f16 v[8];
    __device__ f16& operator[](int i) { return v[i]; }
    __device__ const f16& operator[](int i) const { return v[i]; }
};
struct __align__(32) f8 {
    float v[8];
    __device__ float& operator[](int i) { return v[i]; }
};
#define SHFL_XOR(v, off, width) __shfl_xor_sync(0xffffffffu, (v), (off), (width))
#define ZINF __int_as_float(0x7f800000)
__device__ __forceinline__ f16 f16_bits(unsigned short b) {
    f16 h;
    h.x = b;
    return h;
}
#else
#if defined(__GFX12__) && (!defined(__AMDGCN_WAVEFRONT_SIZE__) || __AMDGCN_WAVEFRONT_SIZE__ == 32)
#define ZETNA_WMMA 1
#else
#define ZETNA_WMMA 0
#endif
typedef _Float16 f16;
typedef _Float16 h8 __attribute__((ext_vector_type(8)));
typedef float f8 __attribute__((ext_vector_type(8)));
#define SHFL_XOR(v, off, width) __shfl_xor((v), (off), (width))
#define ZINF __builtin_inff()
__device__ __forceinline__ f16 f16_bits(unsigned short b) { return __builtin_bit_cast(_Float16, b); }
#endif

#define KV_PAGE 64
#define KV_ROW(tab, t) ((size_t)(tab)[(t) / KV_PAGE] * KV_PAGE + (t) % KV_PAGE)
#define KV_SLOT(t, ring) ((ring) ? (t) % (ring) : (t))

struct Pick {
    const unsigned char* w;
    float* y;
    unsigned int rows;
    unsigned int block;
};

/// Lanes of a wave that share one weight row of `units` dot units, from 4
/// to 32, so short rows still keep every lane busy.
__device__ __forceinline__ unsigned int lane_span(unsigned int units) {
    return units >= 32 ? 32 : units >= 16 ? 16 : units >= 8 ? 8 : 4;
}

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
    return (float)f16_bits(bits);
}
