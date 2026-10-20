template <int K>
__device__ void delta_rule(const float* mixed, const float* decay, const float* beta, float* state,
                           float* out, const unsigned int* meta, const unsigned int* groups,
                           float* spec, unsigned int drafts, unsigned int seqs,
                           unsigned int k_heads, unsigned int v_heads, unsigned int channels) {
    __shared__ float qs[K];
    __shared__ float ks[K];
    unsigned int j = blockIdx.x, b = threadIdx.x;
    unsigned int kh = j % k_heads;
    unsigned int kd = k_heads * K;
    unsigned int t0 = groups[2 * blockIdx.y], n = groups[2 * blockIdx.y + 1] & 0xffffu;
    unsigned int lane = groups[2 * blockIdx.y + 1] >> 16;
    unsigned int slot = meta[2 * t0 + 1];
    float* sj = state + ((size_t)slot * v_heads + j) * K * K;
    float s[K];
    for (int a = 0; a < K; ++a) s[a] = sj[a * K + b];
    for (unsigned int t = t0; t < t0 + n; ++t) {
        const float* row = mixed + (size_t)t * channels;
        __syncthreads();
        qs[b] = row[kh * K + b];
        ks[b] = row[kd + kh * K + b];
        __syncthreads();
        float g = decay[t * v_heads + j], be = beta[t * v_heads + j];
        float v = row[2 * kd + j * K + b];
        float sk = 0.f;
        for (int a = 0; a < K; ++a) {
            s[a] *= g;
            sk += s[a] * ks[a];
        }
        float d = (v - sk) * be;
        float o = 0.f;
        for (int a = 0; a < K; ++a) {
            s[a] += ks[a] * d;
            o += s[a] * qs[a];
        }
        out[(size_t)t * v_heads * K + j * K + b] = o;
        unsigned int step = t - t0;
        if (t + 1 < t0 + n && (step == 0 || (step < drafts && lane > 0))) {
            size_t at = step == 0 ? slot : seqs + (size_t)(lane - 1) * (drafts - 1) + step - 1;
            float* keep = spec + (at * v_heads + j) * K * K;
            for (int a = 0; a < K; ++a) keep[a * K + b] = s[a];
        }
    }
    for (int a = 0; a < K; ++a) sj[a * K + b] = s[a];
}

extern "C" __global__ __launch_bounds__(128) void delta_rule_128(
    const float* mixed, const float* decay, const float* beta, float* state, float* out,
    const unsigned int* meta, const unsigned int* groups, float* spec, unsigned int drafts,
    unsigned int seqs, unsigned int k_heads, unsigned int v_heads, unsigned int channels) {
    delta_rule<128>(mixed, decay, beta, state, out, meta, groups, spec, drafts, seqs, k_heads,
                    v_heads, channels);
}
