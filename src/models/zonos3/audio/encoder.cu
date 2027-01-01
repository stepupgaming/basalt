// src/models/zonos3/audio/encoder.cu - the steps only the codec's encoder has, see kernels.cuh.
#include "kernels.cuh"

namespace basalt::models::zonos3::audio {

namespace {

__global__ void taps_k(const float* x, const float* alpha, float* y, int64_t first, size_t count, int width, int taps,
                       int dilation, int stride) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int column = (int) (i % ((size_t) width * taps)), c = column / taps, j = column % taps;
    const int64_t t = first + (int64_t) (i / ((size_t) width * taps));
    const int64_t from = (t + 1) * stride - 1 - (int64_t) (taps - 1 - j) * dilation;
    float v = from < 0 ? 0.f : x[(size_t) from * width + c];
    if (alpha) {
        const float a = alpha[c], turn = sinf(a * v);
        v += turn * turn / (a + 1e-9f);
    }
    y[i] = v;
}

__global__ void silu_k(float* x, size_t count) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) x[i] = x[i] / (1.f + expf(-x[i]));
}

__global__ void glu_k(const float* g, float* y, size_t count, int width) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float* row = g + i / width * 2 * width;
    y[i] = row[i % width] / (1.f + expf(-row[width + i % width]));
}

constexpr int DIM = 64;

// one block a query and head, one thread a column
__global__ void relative_k(const float* g, const float* places, float* out, int n, int heads, int left, int right) {
    __shared__ float part[RELATIVE_ROWS];
    const int t = blockIdx.x, head = blockIdx.y * DIM, width = heads * DIM, tid = threadIdx.x;
    const float* q = g + (size_t) t * 3 * width + head;
    float top = -1e30f;
    for (int k = tid; k < n; k += DIM) {
        const float *key = g + (size_t) k * 3 * width + width + head, *place = places + (min(max(k - t, -left), right) + left) * DIM;
        float v = 0.f;
#pragma unroll 8
        for (int c = 0; c < DIM; ++c) v = fmaf(q[c], key[c] + place[c], v);
        part[k] = v * 0.125f;
        top = fmaxf(top, part[k]);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
    __shared__ float tops[DIM / 32], sums[DIM / 32];
    if (tid % 32 == 0) tops[tid / 32] = top;
    __syncthreads();
    top = fmaxf(tops[0], tops[1]);
    float total = 0.f;
    for (int k = tid; k < n; k += DIM) total += part[k] = expf(part[k] - top);
#pragma unroll
    for (int o = 16; o; o >>= 1) total += __shfl_xor_sync(0xffffffffu, total, o);
    if (tid % 32 == 0) sums[tid / 32] = total;
    __syncthreads();
    total = sums[0] + sums[1];
    float v = 0.f;
    for (int k = 0; k < n; ++k) v = fmaf(part[k], g[(size_t) k * 3 * width + 2 * width + head + tid], v);
    out[(size_t) t * width + head + tid] = v / total;
}

unsigned blocks(size_t count) { return (unsigned) ((count + 255) / 256); }

}  // namespace

void launch_taps(const float* x, const float* alpha, float* y, int64_t first, int n, int width, int taps, int dilation,
                 int stride, cudaStream_t s) {
    const size_t count = (size_t) n * width * taps;
    taps_k<<<blocks(count), 256, 0, s>>>(x, alpha, y, first, count, width, taps, dilation, stride);
}

void launch_silu(float* x, size_t count, cudaStream_t s) { silu_k<<<blocks(count), 256, 0, s>>>(x, count); }

void launch_glu(const float* g, float* y, int n, int width, cudaStream_t s) {
    const size_t count = (size_t) n * width;
    glu_k<<<blocks(count), 256, 0, s>>>(g, y, count, width);
}

void launch_relative_attention(const float* g, const float* places, float* out, int n, int heads, int left, int right,
                               cudaStream_t s) {
    relative_k<<<dim3(n, heads), DIM, 0, s>>>(g, places, out, n, heads, left, right);
}

}  // namespace basalt::models::zonos3::audio
