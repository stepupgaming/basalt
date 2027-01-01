// src/models/zonos3/kernels/ops.cu - ZONOS 3's own kernels (kernels.hpp).
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/zonos3/kernels.hpp"
#include "basalt/throw.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>

namespace basalt::models::zonos3 {
namespace {

using kernels::launch_pdl;
using kernels::pdl_wait;

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kPer = kWidth / kThreads;   // values of a row one thread holds

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw_runtime("zonos3 %s: %s", what, cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// n sums over the block, at most N of them; every thread gets all of them
template <int N>
__device__ __forceinline__ void block_sums(float (&v)[N], int n, float* red) {
    const int w = threadIdx.x >> 5;
    for (int i = 0; i < n; ++i) {
        const float s = warp_sum(v[i]);
        if ((threadIdx.x & 31) == 0) red[i * kWarps + w] = s;
    }
    __syncthreads();
    for (int i = 0; i < n; ++i) {
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < kWarps; ++j) s += red[i * kWarps + j];
        v[i] = s;
    }
}

__global__ void __launch_bounds__(kThreads)
embed_kernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ over, const __nv_bfloat16* __restrict__ a0,
             const __nv_bfloat16* __restrict__ a1, const __nv_bfloat16* __restrict__ text, const float* __restrict__ overrides,
             float eps, float* __restrict__ out) {
    __shared__ float red[kWarps];
    pdl_wait();
    const int t = blockIdx.x, o = over[t];
    float v[kPer], sq[1] = {0.f};
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int c = threadIdx.x + j * kThreads;
        v[j] = o >= 0 ? overrides[(size_t) o * kWidth + c]
                      : __bfloat162float(a0[(size_t) ids[t * kContextIds] * kWidth + c]) +
                            __bfloat162float(a1[(size_t) ids[t * kContextIds + 1] * kWidth + c]) +
                            __bfloat162float(text[(size_t) ids[t * kContextIds + 2] * kWidth + c]);
        sq[0] += v[j] * v[j];
    }
    block_sums(sq, 1, red);
    const float s = rsqrtf(sq[0] / (float) kWidth + eps);
#pragma unroll
    for (int j = 0; j < kPer; ++j) out[(size_t) t * kWidth + threadIdx.x + j * kThreads] = v[j] * s;
}

__global__ void __launch_bounds__(kThreads)
mix_kernel(const float* __restrict__ bank, int64_t stride, int n, const float* __restrict__ partial,
           const float* __restrict__ query, float eps, float* __restrict__ out) {
    constexpr int kSources = kMaxBank + 1;
    __shared__ float red[2 * kSources * kWarps];
    pdl_wait();
    const size_t row = (size_t) blockIdx.x * kWidth;
    float v[kSources][kPer], sums[2 * kSources];
    for (int i = 0; i <= n; ++i) {
        const float* src = i < n ? bank + i * stride + row : partial + row;
        float sq = 0.f, dot = 0.f;
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            const int c = threadIdx.x + j * kThreads;
            const float x = src[c];
            v[i][j] = x;
            sq = fmaf(x, x, sq);
            dot = fmaf(x, query[c], dot);
        }
        sums[2 * i] = sq;
        sums[2 * i + 1] = dot;
    }
    block_sums(sums, 2 * (n + 1), red);
    float score[kSources], top = -INFINITY, total = 0.f;
    for (int i = 0; i <= n; ++i) {
        score[i] = sums[2 * i + 1] * rsqrtf(sums[2 * i] / (float) kWidth + eps);
        top = fmaxf(top, score[i]);
    }
    for (int i = 0; i <= n; ++i) total += score[i] = expf(score[i] - top);
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        float y = 0.f;
        for (int i = 0; i <= n; ++i) y = fmaf(score[i] / total, v[i][j], y);
        out[row + threadIdx.x + j * kThreads] = y;
    }
}

// one block per row and head: the query heads, then the key heads, then the value heads
__global__ void __launch_bounds__(kHeadDim)
attn_prep_kernel(const float* __restrict__ raw, const float* __restrict__ q_scale, float eps, float theta, int64_t pos0,
                 float* __restrict__ q_out, __half* __restrict__ k_cache, __half* __restrict__ v_cache) {
    constexpr int kAll = kHeads + 2 * kKvHeads;
    __shared__ float x[kHeadDim];
    __shared__ float red[kHeadDim / 32];
    pdl_wait();
    const int h = blockIdx.x, t = blockIdx.y, c = threadIdx.x;
    const float in = raw[((size_t) t * kAll + h) * kHeadDim + c];
    const int64_t cell = pos0 + t;
    if (h >= kHeads + kKvHeads) {
        v_cache[(cell * kKvHeads + h - kHeads - kKvHeads) * kHeadDim + c] = __float2half(in);
        return;
    }
    const float s = warp_sum(in * in);
    if ((c & 31) == 0) red[c >> 5] = s;
    __syncthreads();
    float scale = rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) kHeadDim + eps);
    if (h < kHeads) scale *= q_scale[h];
    x[c] = in * scale;
    __syncthreads();
    const float angle = (float) cell * powf(theta, -(float) (c & ~1) / (float) kHeadDim);
    float sn, cs;
    sincosf(angle, &sn, &cs);
    const float y = (c & 1) ? x[c - 1] * sn + x[c] * cs : x[c] * cs - x[c + 1] * sn;
    if (h < kHeads) q_out[((size_t) t * kHeads + h) * kHeadDim + c] = y;
    else k_cache[(cell * kKvHeads + h - kHeads) * kHeadDim + c] = __float2half(y);
}

__global__ void head_gate_kernel(float* __restrict__ y, const float* __restrict__ gate) {
    pdl_wait();
    const int h = blockIdx.x, t = blockIdx.y;
    y[((size_t) t * kHeads + h) * kHeadDim + threadIdx.x] *= 1.f / (1.f + expf(-gate[t * kHeads + h]));
}

__global__ void __launch_bounds__(32)
route_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int32_t* __restrict__ ids,
             float* __restrict__ weights) {
    constexpr int kHeld = kExperts / 32;
    pdl_wait();
    const int t = blockIdx.x, lane = threadIdx.x;
    const float* row = logits + (size_t) t * kExperts;
    float v[kHeld];
#pragma unroll
    for (int j = 0; j < kHeld; ++j) v[j] = row[lane + j * 32] - bias[lane + j * 32];
    float raw[kUsed], top = -INFINITY, total = 0.f;
#pragma unroll
    for (int k = 0; k < kUsed; ++k) {
        float best = -INFINITY;
        int id = kExperts;
#pragma unroll
        for (int j = 0; j < kHeld; ++j)
            if (v[j] > best) best = v[j], id = lane + j * 32;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float b = __shfl_xor_sync(0xffffffffu, best, o);
            const int i = __shfl_xor_sync(0xffffffffu, id, o);
            if (b > best || (b == best && i < id)) best = b, id = i;
        }
        if (id >= kExperts) id = k;   // no finite logit is left: the row is broken already, the ids stay in range
        if ((id & 31) == lane) v[id >> 5] = -INFINITY;
        raw[k] = row[id];
        top = fmaxf(top, raw[k]);
        if (lane == 0) ids[t * kUsed + k] = id;
    }
#pragma unroll
    for (int k = 0; k < kUsed; ++k) total += raw[k] = expf(raw[k] - top);
    if (lane < kUsed) weights[t * kUsed + lane] = raw[lane] / total;
}

__global__ void __launch_bounds__(128)
expert_sum_kernel(const float* __restrict__ y, const float* __restrict__ weights, float* __restrict__ out) {
    pdl_wait();
    const int t = blockIdx.x;
    for (int c = threadIdx.x; c < kLatent; c += 128) {
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < kUsed; ++k) s = fmaf(weights[t * kUsed + k], y[((size_t) t * kUsed + k) * kLatent + c], s);
        out[(size_t) t * kLatent + c] = s;
    }
}

__global__ void softcap_kernel(float* y, float cap, int64_t n) {
    pdl_wait();
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = cap * tanhf(y[i] / cap);
}

}  // namespace

void embed_rows(const int32_t* ids, const int32_t* over, const uint16_t* audio0, const uint16_t* audio1, const uint16_t* text,
                const float* overrides, float eps, float* out, int T, void* stream) {
    const auto bf = [](const uint16_t* p) { return reinterpret_cast<const __nv_bfloat16*>(p); };
    launch_pdl(embed_kernel, dim3(T), dim3(kThreads), 0, (cudaStream_t) stream, ids, over, bf(audio0), bf(audio1), bf(text),
               overrides, eps, out);
    check("embed_rows");
}

void attnres_mix(const float* bank, int64_t stride, int n, const float* partial, const float* query, float eps, float* out,
                 int T, void* stream) {
    if (n < 0 || n > kMaxBank) throw_runtime("zonos3 attnres_mix: too many bank entries");
    launch_pdl(mix_kernel, dim3(T), dim3(kThreads), 0, (cudaStream_t) stream, bank, stride, n, partial, query, eps, out);
    check("attnres_mix");
}

void attn_prep(const float* raw, const float* q_scale, float eps, float theta, int64_t pos0, float* q_out, uint16_t* k_cache,
               uint16_t* v_cache, int T, void* stream) {
    launch_pdl(attn_prep_kernel, dim3(kHeads + 2 * kKvHeads, T), dim3(kHeadDim), 0, (cudaStream_t) stream, raw, q_scale, eps,
               theta, pos0, q_out, reinterpret_cast<__half*>(k_cache), reinterpret_cast<__half*>(v_cache));
    check("attn_prep");
}

void head_gate(float* y, const float* gate, int T, void* stream) {
    launch_pdl(head_gate_kernel, dim3(kHeads, T), dim3(kHeadDim), 0, (cudaStream_t) stream, y, gate);
    check("head_gate");
}

void route(const float* logits, const float* bias, int32_t* ids, float* weights, int T, void* stream) {
    launch_pdl(route_kernel, dim3(T), dim3(32), 0, (cudaStream_t) stream, logits, bias, ids, weights);
    check("route");
}

void expert_sum(const float* y, const float* weights, float* out, int T, void* stream) {
    launch_pdl(expert_sum_kernel, dim3(T), dim3(128), 0, (cudaStream_t) stream, y, weights, out);
    check("expert_sum");
}

void softcap(float* y, float cap, int64_t n, void* stream) {
    const unsigned blocks = (unsigned) ((n + 255) / 256);
    launch_pdl(softcap_kernel, dim3(blocks < 256 ? blocks : 256), dim3(256), 0, (cudaStream_t) stream, y, cap, n);
    check("softcap");
}

}  // namespace basalt::models::zonos3
