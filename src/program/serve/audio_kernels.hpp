#pragma once
// Kernels the audio ear and its adapter share, each file with its own copy. They round to BF16 where PyTorch does.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>

namespace basalt::program::audio {
namespace {

using bf16 = __nv_bfloat16;

unsigned blocks_for(size_t n, int t = 256) { return (unsigned) ((n + t - 1) / t); }

__device__ __forceinline__ float gelu(float a) { return 0.5f * a * (1.0f + erff(a * 0.70710678118654752f)); }
__device__ __forceinline__ float rb(float a) { return __bfloat162float(__float2bfloat16(a)); }
__device__ __forceinline__ float bf(const bf16& v) { return __bfloat162float(v); }

__global__ void k_bias_gelu(const float* y, const bf16* b, bf16* out, size_t n, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = __float2bfloat16(gelu(rb(y[i] + bf(b[i % cols]))));
}
__global__ void k_layernorm(const float* x, const bf16* w, const bf16* b, bf16* y, int cols) {
    const float* r = x + (size_t) blockIdx.x * cols;
    __shared__ float red[32];
    float s = 0;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) s += r[i];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        s = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : 0;
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
        if (threadIdx.x == 0) red[0] = s;
    }
    __syncthreads();
    const float mu = red[0] / cols;
    __syncthreads();
    float v = 0;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) v += (r[i] - mu) * (r[i] - mu);
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        v = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : 0;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    const float rs = rsqrtf(red[0] / cols + 1e-5f);
    for (int i = threadIdx.x; i < cols; i += blockDim.x)
        y[(size_t) blockIdx.x * cols + i] = __float2bfloat16((r[i] - mu) * rs * bf(w[i]) + bf(b[i]));
}

}  // namespace
}  // namespace basalt::program::audio
