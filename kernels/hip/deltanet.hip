/// Gated delta rule over each group's tokens for one value head (`blockIdx.x`).
/// `P` threads share a state column: each holds `K / P` of its rows, and their
/// partial dot products meet through lane shuffles.
template <int K, int P>
__device__ void delta_rule(const float* mixed, const float* decay, const float* beta, float* state,
                           float* out, const unsigned int* meta, const unsigned int* groups,
                           float* spec, unsigned int drafts, unsigned int seqs,
                           unsigned int k_heads, unsigned int v_heads, unsigned int channels) {
    constexpr int H = K / P;
    __shared__ float qk[2 * K];
    unsigned int j = blockIdx.x, tid = threadIdx.x;
    unsigned int b = tid / P, a0 = (tid % P) * H;
    unsigned int kh = j % k_heads;
    unsigned int kd = k_heads * K;
    unsigned int t0 = groups[2 * blockIdx.y], n = groups[2 * blockIdx.y + 1] & 0xffffu;
    unsigned int lane = groups[2 * blockIdx.y + 1] >> 16;
    unsigned int slot = meta[2 * t0 + 1];
    unsigned int pick = tid < K ? kh * K + tid : kd + kh * K + (tid - K) % K;
    unsigned int stage = tid < 2 * K;
    float* sj = state + ((size_t)slot * v_heads + j) * K * K;
    float s[H];
    for (int a = 0; a < H; ++a) s[a] = sj[(a0 + a) * K + b];
    const float* row = mixed + (size_t)t0 * channels;
    float nx = stage ? row[pick] : 0.f, nv = row[2 * kd + j * K + b];
    float ng = decay[t0 * v_heads + j], nb = beta[t0 * v_heads + j];
    for (unsigned int t = t0; t < t0 + n; ++t) {
        __syncthreads();
        if (stage) qk[tid] = nx;
        __syncthreads();
        float g = ng, be = nb, v = nv;
        if (t + 1 < t0 + n) {
            row = mixed + (size_t)(t + 1) * channels;
            if (stage) nx = row[pick];
            nv = row[2 * kd + j * K + b];
            ng = decay[(t + 1) * v_heads + j];
            nb = beta[(t + 1) * v_heads + j];
        }
        const float* qs = qk + a0;
        const float* ks = qk + K + a0;
        float sk0 = 0.f, sk1 = 0.f;
        for (int a = 0; a < H; a += 2) {
            s[a] *= g;
            s[a + 1] *= g;
            sk0 += s[a] * ks[a];
            sk1 += s[a + 1] * ks[a + 1];
        }
        float sk = sk0 + sk1;
        for (int m = 1; m < P; m <<= 1) sk += SHFL_XOR(sk, m, 32);
        float d = (v - sk) * be;
        float o0 = 0.f, o1 = 0.f;
        for (int a = 0; a < H; a += 2) {
            s[a] += ks[a] * d;
            s[a + 1] += ks[a + 1] * d;
            o0 += s[a] * qs[a];
            o1 += s[a + 1] * qs[a + 1];
        }
        float o = o0 + o1;
        for (int m = 1; m < P; m <<= 1) o += SHFL_XOR(o, m, 32);
        if (a0 == 0) out[(size_t)t * v_heads * K + j * K + b] = o;
        unsigned int step = t - t0;
        if (t + 1 < t0 + n && (step == 0 || (step < drafts && lane > 0))) {
            size_t at = step == 0 ? slot : seqs + (size_t)(lane - 1) * (drafts - 1) + step - 1;
            float* keep = spec + (at * v_heads + j) * K * K;
            for (int a = 0; a < H; ++a) keep[(a0 + a) * K + b] = s[a];
        }
    }
    for (int a = 0; a < H; ++a) sj[(a0 + a) * K + b] = s[a];
}

extern "C" __global__ __launch_bounds__(256) void delta_rule_128(
    const float* mixed, const float* decay, const float* beta, float* state, float* out,
    const unsigned int* meta, const unsigned int* groups, float* spec, unsigned int drafts,
    unsigned int seqs, unsigned int k_heads, unsigned int v_heads, unsigned int channels) {
    delta_rule<128, 2>(mixed, decay, beta, state, out, meta, groups, spec, drafts, seqs, k_heads,
                    v_heads, channels);
}
