/// `y[r] = W x[r]` for a bf16 matrix of `rows` by `cols`: one wave per
/// output, 8 outputs per block, one input row per `blockIdx.y`.
extern "C" __global__ __launch_bounds__(256) void gemv_bf16(
    const unsigned short* w, const float* x, float* y, unsigned int rows, unsigned int cols) {
    unsigned int o = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (o >= rows) return;
    const unsigned short* wr = w + (size_t)o * cols;
    const float* xr = x + (size_t)blockIdx.y * cols;
    float a = 0.f;
    for (unsigned int i = lane; i < cols; i += 32)
        a += __uint_as_float((unsigned int)wr[i] << 16) * xr[i];
    for (int off = 16; off > 0; off >>= 1) a += SHFL_XOR(a, off, 32);
    if (lane == 0) y[(size_t)blockIdx.y * rows + o] = a;
}

/// Writes each row's raw indexer key into its cache slot as f16.
extern "C" __global__ __launch_bounds__(256) void qsa_store(
    const float* raw, f16* cache, const unsigned int* meta, const unsigned int* table,
    unsigned int count, unsigned int dim, unsigned int maxp) {
    unsigned int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= count) return;
    unsigned int row = i / dim, j = i % dim;
    const unsigned int* tab = table + meta[2 * row + 1] * maxp;
    cache[KV_ROW(tab, meta[2 * row]) * dim + j] = (f16)raw[i];
}

/// Score of each full block of four cached keys a row sees: the mean raw
/// key, rms normed by `knorm` and roped at the block's first position,
/// against each normed roped query head, rectified, summed over heads and
/// scaled. One wave per block; dims `lane + 32 j` in each lane, so the
/// rope pairs `(i, i + 32)` of a 64-dim rope sit in one lane. Rows that
/// see at most `top` blocks keep them all and are skipped.
extern "C" __global__ __launch_bounds__(256) void qsa_score(
    const float* q, const f16* cache, const float* knorm, const unsigned int* meta,
    const unsigned int* table, float* score, unsigned int maxp, unsigned int heads,
    unsigned int pools, unsigned int top, float base, float eps) {
    constexpr int DIM = 128, ROPE = 64;
    unsigned int g = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    unsigned int r = blockIdx.y;
    unsigned int nv = (meta[2 * r] + 1) / 4;
    if (nv <= top || g >= nv) return;
    const unsigned int* tab = table + meta[2 * r + 1] * maxp;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    for (unsigned int m = 0; m < 4; ++m) {
        const f16* k = cache + KV_ROW(tab, g * 4 + m) * DIM;
        for (int j = 0; j < 4; ++j) v[j] += (float)k[lane + 32 * j];
    }
    float ss = 0.f;
    for (int j = 0; j < 4; ++j) {
        v[j] *= 0.25f;
        ss += v[j] * v[j];
    }
    for (int off = 16; off > 0; off >>= 1) ss += SHFL_XOR(ss, off, 32);
    float inv = rsqrtf(ss / DIM + eps);
    for (int j = 0; j < 4; ++j) v[j] *= inv * knorm[lane + 32 * j];
    float theta = (float)(g * 4) * powf(base, -2.f * (float)lane / (float)ROPE);
    float c = cosf(theta), s = sinf(theta);
    float a = v[0], b = v[1];
    v[0] = a * c - b * s;
    v[1] = a * s + b * c;
    const float* qr = q + (size_t)r * heads * DIM;
    float total = 0.f;
    for (unsigned int h = 0; h < heads; ++h) {
        float d = 0.f;
        for (int j = 0; j < 4; ++j) d += qr[h * DIM + lane + 32 * j] * v[j];
        for (int off = 16; off > 0; off >>= 1) d += SHFL_XOR(d, off, 32);
        total += fmaxf(d, 0.f);
    }
    if (lane == 0) score[(size_t)r * pools + g] = total * rsqrtf((float)DIM);
}

/// Bit per block of the `top` best scores of each row that sees more than
/// `top` blocks, by radix select over the scores' bits (all non-negative,
/// so their bits order like their values); ties at the threshold go to
/// the first claimants.
extern "C" __global__ __launch_bounds__(256) void qsa_select(
    const float* score, unsigned int* keep, const unsigned int* meta, unsigned int pools,
    unsigned int words, unsigned int top) {
    __shared__ unsigned int hist[256];
    __shared__ unsigned int want, prefix, ties;
    unsigned int r = blockIdx.x, tid = threadIdx.x;
    unsigned int nv = (meta[2 * r] + 1) / 4;
    if (nv <= top) return;
    const unsigned int* sr = (const unsigned int*)(score + (size_t)r * pools);
    unsigned int* kr = keep + (size_t)r * words;
    if (tid == 0) {
        want = top;
        prefix = 0;
        ties = 0;
    }
    unsigned int mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        unsigned int pre = prefix;
        for (unsigned int i = tid; i < nv; i += 256) {
            unsigned int b = sr[i];
            if ((b & mask) == pre) atomicAdd(&hist[(b >> shift) & 255], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            unsigned int above = 0, k = want;
            int bucket = 255;
            for (; bucket > 0; --bucket) {
                if (above + hist[bucket] >= k) break;
                above += hist[bucket];
            }
            prefix = pre | ((unsigned int)bucket << shift);
            want = k - above;
        }
        mask |= 255u << shift;
        __syncthreads();
    }
    for (unsigned int i = tid; i < words; i += 256) kr[i] = 0;
    __syncthreads();
    unsigned int thr = prefix, left = want;
    for (unsigned int i = tid; i < nv; i += 256) {
        unsigned int b = sr[i];
        bool on = b > thr || (b == thr && atomicAdd(&ties, 1u) < left);
        if (on) atomicOr(&kr[i >> 5], 1u << (i & 31));
    }
}
