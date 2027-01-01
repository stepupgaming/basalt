// src/models/zonos3/audio/blocks.cu - norms, attention and the elementwise steps of the audio parts, see kernels.cuh.
#include "kernels.cuh"

#include <limits>

#include <cuda_fp16.h>

namespace basalt::models::zonos3::audio {

namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// one warp a row
template <bool Center>
__global__ void norm_k(const float* x, const float* w, const float* b, float* y, int n, int width, float eps) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (row >= n) return;
    const float* from = x + (size_t) row * width;
    float* to = y + (size_t) row * width;
    float mean = 0.f, square = 0.f;
    if constexpr (Center) {
        for (int c = lane; c < width; c += 32) mean += from[c];
        mean = warp_sum(mean) / width;
    }
    for (int c = lane; c < width; c += 32) square += (from[c] - mean) * (from[c] - mean);
    const float inv = 1.f / sqrtf(warp_sum(square) / width + eps);
    for (int c = lane; c < width; c += 32) to[c] = (from[c] - mean) * inv * w[c] + (Center ? b[c] : 0.f);
}

// one warp a head of q or k
__global__ void head_norm_k(float* g, const float* q_scale, int total, int heads, int dim, float eps) {
    const int i = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (i >= total) return;
    const int t = i / (2 * heads), h = i % (2 * heads);
    float* v = g + ((size_t) t * 3 * heads + h) * dim;
    float square = 0.f;
    for (int c = lane; c < dim; c += 32) square += v[c] * v[c];
    const float f = 1.f / sqrtf(warp_sum(square) / dim + eps) * (h < heads ? q_scale[h] : 1.f);
    for (int c = lane; c < dim; c += 32) v[c] *= f;
}

// Phases in double: a clip's positions grow past what fp32 angles resolve.
__global__ void rope_k(float2* tab, int64_t first, int total, int pairs) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    double s, c;
    sincos((double) (first + i / pairs) * exp(-9.210340371976184 * (i % pairs) / pairs), &s, &c);
    tab[i] = make_float2((float) c, (float) s);
}

__device__ __forceinline__ void put(uint16_t* p, float v) { *reinterpret_cast<__half*>(p) = __float2half_rn(v); }

// one block a token
__global__ void split_k(const float* g, const float2* rope, Rings r, int64_t first, int width, int pairs) {
    const int t = blockIdx.x;
    const float* from = g + (size_t) t * 3 * width;
    const size_t q_row = (size_t) ((first + t) % r.q_cap) * width, row = (size_t) ((first + t) % r.cap) * width;
    for (int i = threadIdx.x; i < width / 2; i += blockDim.x) {
        const float2 cs = rope[(size_t) t * pairs + i % pairs];
        const int a = 2 * i, b = 2 * i + 1;
        const float *q = from, *k = from + width, *v = from + 2 * width;
        put(r.q + q_row + a, q[a] * cs.x - q[b] * cs.y);
        put(r.q + q_row + b, q[a] * cs.y + q[b] * cs.x);
        put(r.k + row + a, k[a] * cs.x - k[b] * cs.y);
        put(r.k + row + b, k[a] * cs.y + k[b] * cs.x);
        put(r.v + row + a, v[a]);
        put(r.v + row + b, v[b]);
    }
}

constexpr int QUERIES = 16, KEYS = 32, LANES = 8;   // queries a block, keys a pass, threads a query
constexpr float NONE = -std::numeric_limits<float>::infinity();

// One head.  The passes start at multiples of KEYS of the clip and a key belongs to the same thread in every block, so
// the running softmax of a query adds up in the same order wherever its block starts.
template <int DIM>
__global__ void __launch_bounds__(QUERIES * LANES)
    attention_k(Rings r, float* out, int64_t first, int n, int64_t end, int heads, int context, int lookahead) {
    constexpr int THREADS = QUERIES * LANES, KT = KEYS / LANES, DT = DIM / LANES;
    __shared__ __half2 sq[QUERIES][DIM / 2], sk[KEYS][DIM / 2], sv[KEYS][DIM / 2];
    __shared__ float sp[QUERIES][KEYS];
    const int tid = threadIdx.x, mine = tid / LANES, lane = tid % LANES, width = heads * DIM, head = blockIdx.y * DIM;
    const int t0 = blockIdx.x * QUERIES, count = min(n - t0, QUERIES);
    const auto row = [&](const uint16_t* ring, int64_t p, int cap) {
        return reinterpret_cast<const __half2*>(ring + (size_t) (p % cap) * width + head);
    };
    for (int i = tid; i < QUERIES * DIM / 2; i += THREADS) {
        const int t = i / (DIM / 2);
        if (t < count) sq[t][i % (DIM / 2)] = row(r.q, first + t0 + t, r.q_cap)[i % (DIM / 2)];
    }
    const int64_t q = first + t0 + mine;
    const int64_t low = max((int64_t) 0, first + t0 - context + 1), high = min(end, first + t0 + count + lookahead);
    const bool live = mine < count;
    float top = NONE, total = 0.f, sum[DT] = {};
    for (int64_t k0 = low / KEYS * KEYS; k0 < high; k0 += KEYS) {
        for (int i = tid; i < KEYS * DIM / 2; i += THREADS) {
            const int k = i / (DIM / 2), c = i % (DIM / 2);
            const bool in = k0 + k >= low && k0 + k < high;
            sk[k][c] = in ? row(r.k, k0 + k, r.cap)[c] : __floats2half2_rn(0.f, 0.f);
            sv[k][c] = in ? row(r.v, k0 + k, r.cap)[c] : __floats2half2_rn(0.f, 0.f);
        }
        __syncthreads();
        float score[KT], best = NONE;
#pragma unroll
        for (int j = 0; j < KT; ++j) {
            const int k = lane * KT + j;
            const int64_t p = k0 + k;
            float v = 0.f;
#pragma unroll 8
            for (int c = 0; c < DIM / 2; ++c) {
                const float2 a = __half22float2(sq[mine][c]), b = __half22float2(sk[k][c]);
                v = fmaf(a.y, b.y, fmaf(a.x, b.x, v));
            }
            const bool seen = live && p < end && q - p < context && p - q <= lookahead;
            score[j] = seen ? v * (DIM == 64 ? 0.125f : 0.08838834764831845f) : NONE;
            best = fmaxf(best, score[j]);
        }
#pragma unroll
        for (int o = LANES / 2; o; o >>= 1) best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, o));
        const bool any = best > NONE;
        const float now = fmaxf(top, best), fade = any ? expf(top - now) : 1.f;
        float part = 0.f;
#pragma unroll
        for (int j = 0; j < KT; ++j) {
            const float e = any ? expf(score[j] - now) : 0.f;
            sp[mine][lane * KT + j] = e;
            part += e;
        }
#pragma unroll
        for (int o = LANES / 2; o; o >>= 1) part += __shfl_xor_sync(0xffffffffu, part, o);
        top = now;
        total = total * fade + part;
        __syncthreads();
#pragma unroll
        for (int d = 0; d < DT; ++d) sum[d] *= fade;
#pragma unroll 8
        for (int k = 0; k < KEYS; ++k) {
            const float e = sp[mine][k];
#pragma unroll
            for (int d = 0; d < DT; d += 2) {
                const float2 v = __half22float2(sv[k][(lane * DT + d) / 2]);
                sum[d] = fmaf(e, v.x, sum[d]);
                sum[d + 1] = fmaf(e, v.y, sum[d + 1]);
            }
        }
        __syncthreads();
    }
    if (live)
        for (int d = 0; d < DT; ++d) out[(size_t) (t0 + mine) * width + head + lane * DT + d] = sum[d] / total;
}

__global__ void gelu_k(float* x, size_t count) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) x[i] = 0.5f * x[i] * (1.f + erff(x[i] * 0.70710678118654752440f));
}

__global__ void gate_k(const float* g, float* y, size_t count, int width) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float* row = g + i / width * 2 * width;
    const float v = row[width + i % width];
    y[i] = row[i % width] * (v / (1.f + expf(-v)));
}

__global__ void add_k(float* x, const float* y, const float* scale, size_t count, int width) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) x[i] += scale ? y[i] * scale[i % width] : y[i];
}

__global__ void depthwise_k(const float* x, const float* past, const float* w, const float* bias, float* y, size_t count,
                            int width, int taps) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int t = (int) (i / width), c = (int) (i % width);
    float v = bias[c];
    for (int j = 0; j < taps; ++j) {
        const int from = t - taps + 1 + j;
        v = fmaf(w[c * taps + j], from < 0 ? past[(from + taps - 1) * width + c] : x[(size_t) from * width + c], v);
    }
    y[i] = v;
}

// wide row t: column c m + j stands for channel c of narrow row t m + j
template <bool Merge>
__global__ void merge_k(const float* x, float* y, size_t count, int width, int m) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const size_t t = i / (width * m);
    const int c = (int) (i % (width * m)) / m, j = (int) (i % (width * m)) % m;
    const size_t narrow = (t * m + j) * width + c;
    if constexpr (Merge) y[i] = x[narrow];
    else y[narrow] = x[i];
}

__global__ void polar_k(float* x, size_t count, int bins, float max_log) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float* re = x + i / bins * 2 * bins + i % bins;
    const float a = expf(fminf(*re, max_log));
    float s, c;
    sincosf(re[bins], &s, &c);
    *re = a * c;
    re[bins] = a * s;
}

unsigned blocks(size_t count, int per_block) { return (unsigned) ((count + per_block - 1) / per_block); }

}  // namespace

void launch_layer_norm(const float* x, const float* w, const float* b, float* y, int n, int width, float eps, cudaStream_t s) {
    norm_k<true><<<blocks(n, 4), 128, 0, s>>>(x, w, b, y, n, width, eps);
}

void launch_rms_norm(const float* x, const float* w, float* y, int n, int width, float eps, cudaStream_t s) {
    norm_k<false><<<blocks(n, 4), 128, 0, s>>>(x, w, nullptr, y, n, width, eps);
}

void launch_head_norm(float* g, const float* q_scale, int n, int heads, int head_dim, float eps, cudaStream_t s) {
    const int total = n * 2 * heads;
    head_norm_k<<<blocks(total, 4), 128, 0, s>>>(g, q_scale, total, heads, head_dim, eps);
}

void launch_rope(float2* tab, int64_t first, int n, int head_dim, cudaStream_t s) {
    const int pairs = head_dim / 2;
    rope_k<<<blocks((size_t) n * pairs, 256), 256, 0, s>>>(tab, first, n * pairs, pairs);
}

void launch_split(const float* g, const float2* rope, const Rings& r, int64_t first, int n, int width, int head_dim,
                  cudaStream_t s) {
    split_k<<<n, 128, 0, s>>>(g, rope, r, first, width, head_dim / 2);
}

void launch_attention(const Rings& r, float* out, int64_t first, int n, int64_t end, int heads, int head_dim, int context,
                      int lookahead, cudaStream_t s) {
    const dim3 grid(blocks(n, QUERIES), heads);
    if (head_dim == 64) attention_k<64><<<grid, QUERIES * LANES, 0, s>>>(r, out, first, n, end, heads, context, lookahead);
    else attention_k<128><<<grid, QUERIES * LANES, 0, s>>>(r, out, first, n, end, heads, context, lookahead);
}

void launch_gelu(float* x, size_t count, cudaStream_t s) { gelu_k<<<blocks(count, 256), 256, 0, s>>>(x, count); }

void launch_gate(const float* g, float* y, int n, int width, cudaStream_t s) {
    const size_t count = (size_t) n * width;
    gate_k<<<blocks(count, 256), 256, 0, s>>>(g, y, count, width);
}

void launch_add(float* x, const float* y, const float* scale, int n, int width, cudaStream_t s) {
    const size_t count = (size_t) n * width;
    add_k<<<blocks(count, 256), 256, 0, s>>>(x, y, scale, count, width);
}

void launch_depthwise(const float* x, const float* past, const float* w, const float* bias, float* y, int n, int width,
                      int taps, cudaStream_t s) {
    const size_t count = (size_t) n * width;
    depthwise_k<<<blocks(count, 256), 256, 0, s>>>(x, past, w, bias, y, count, width, taps);
}

void launch_merge(const float* x, float* y, int n, int width, int m, cudaStream_t s) {
    const size_t count = (size_t) n * width * m;
    merge_k<true><<<blocks(count, 256), 256, 0, s>>>(x, y, count, width, m);
}

void launch_unmerge(const float* x, float* y, int n, int width, int m, cudaStream_t s) {
    const size_t count = (size_t) n * width * m;
    merge_k<false><<<blocks(count, 256), 256, 0, s>>>(x, y, count, width, m);
}

void launch_polar(float* x, int n, int bins, float max_log, cudaStream_t s) {
    const size_t count = (size_t) n * bins;
    polar_k<<<blocks(count, 256), 256, 0, s>>>(x, count, bins, max_log);
}

}  // namespace basalt::models::zonos3::audio
