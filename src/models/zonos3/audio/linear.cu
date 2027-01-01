// src/models/zonos3/audio/linear.cu - the matrix product of the audio parts and its eight-bit weights, see kernels.cuh.
#include "kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace basalt::models::zonos3::audio {

namespace {

constexpr int ROWS = 16, STEP = 32, QUADS = STEP / 4;   // weight rows a block; columns of a run
constexpr int LANES = 8;                                // runs a pass
constexpr int RT = 4, RR = 4;                           // tokens and weight rows a thread

__device__ __forceinline__ float2 pair(const float* p) { return *reinterpret_cast<const float2*>(p); }
__device__ __forceinline__ float2 pair(const __half* p) { return __half22float2(*reinterpret_cast<const __half2*>(p)); }
__device__ __forceinline__ float2 pair(const __nv_bfloat16* p) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
}

// Four weights as they are stored, and as numbers. Columns past the last give any stored weight: their input is zero.
template <class W>
struct Four {
    float2 a, b;
    __device__ __forceinline__ void load(const W* row, int c, int cols) {
        a = pair(row + min(c, cols - 2));
        b = pair(row + min(c + 2, cols - 2));
    }
    __device__ __forceinline__ float4 value(float) const { return make_float4(a.x, a.y, b.x, b.y); }
};
template <>
struct Four<int8_t> {
    char4 v;
    __device__ __forceinline__ void load(const int8_t* row, int c, int cols) {
        v = *reinterpret_cast<const char4*>(row + min(c, cols - 4));
    }
    __device__ __forceinline__ float4 value(float s) const { return make_float4(v.x * s, v.y * s, v.z * s, v.w * s); }
};

// A block: TOKENS tokens by ROWS weight rows. Each thread sums RT x RR products over the columns of its lane, every
// LANES-th run of STEP, in order; the lanes are added in order at the end, so a sum is the same for every TOKENS.
template <class W, int TOKENS>
__global__ void linear_k(const W* __restrict__ w, const __half* __restrict__ scale, int stride, const float* __restrict__ x,
                         int used, const float* __restrict__ bias, float* __restrict__ y, int n, int rows) {
    constexpr int TEAM = TOKENS / RT * (ROWS / RR), THREADS = TEAM * LANES, WIDE = QUADS * LANES;
    constexpr int XS = TOKENS * WIDE / THREADS, WS = ROWS * WIDE / THREADS;
    __shared__ float4 sx[TOKENS][WIDE], sw[ROWS][WIDE];
    const int tid = threadIdx.x, lane = tid / TEAM, t0 = blockIdx.x * TOKENS, r0 = blockIdx.y * ROWS;
    const int tt = tid % TEAM / (ROWS / RR) * RT, rr = tid % (ROWS / RR) * RR;
    const float2 none = make_float2(0.f, 0.f);
    float acc[RT][RR] = {};
    for (int c0 = 0; c0 < used; c0 += STEP * LANES) {
        // no branches: every load is asked for before the first is waited for
        float2 vx[XS][2];
        Four<W> vw[WS];
        __half vs[WS];
#pragma unroll
        for (int k = 0; k < XS; ++k) {
            const int i = k * THREADS + tid, c = c0 + i % WIDE * 4;
            const float* row = x + (size_t) min(t0 + i / WIDE, n - 1) * used;
            vx[k][0] = pair(row + min(c, used - 2));
            vx[k][1] = pair(row + min(c + 2, used - 2));
        }
#pragma unroll
        for (int k = 0; k < WS; ++k) {
            const int i = k * THREADS + tid, c = c0 + i % WIDE * 4;
            const size_t row = (size_t) min(r0 + i / WIDE, rows - 1) * stride;
            vw[k].load(w + row, c, stride);
            if constexpr (sizeof(W) == 1) vs[k] = scale[(row + min(c, stride - 1)) / STEP];
        }
#pragma unroll
        for (int k = 0; k < XS; ++k) {
            const int i = k * THREADS + tid, c = c0 + i % WIDE * 4;
            const float2 p = c < used ? vx[k][0] : none, q = c + 2 < used ? vx[k][1] : none;
            sx[i / WIDE][i % WIDE] = make_float4(p.x, p.y, q.x, q.y);
        }
#pragma unroll
        for (int k = 0; k < WS; ++k) {
            const int i = k * THREADS + tid;
            sw[i / WIDE][i % WIDE] = vw[k].value(sizeof(W) == 1 ? __half2float(vs[k]) : 1.f);
        }
        __syncthreads();
#pragma unroll
        for (int q = 0; q < QUADS; ++q) {
            float4 a[RT], b[RR];
#pragma unroll
            for (int i = 0; i < RT; ++i) a[i] = sx[tt + i][lane * QUADS + q];
#pragma unroll
            for (int j = 0; j < RR; ++j) b[j] = sw[rr + j][lane * QUADS + q];
#pragma unroll
            for (int i = 0; i < RT; ++i)
#pragma unroll
                for (int j = 0; j < RR; ++j) {
                    float v = acc[i][j];
                    v = fmaf(a[i].x, b[j].x, v);
                    v = fmaf(a[i].y, b[j].y, v);
                    v = fmaf(a[i].z, b[j].z, v);
                    acc[i][j] = fmaf(a[i].w, b[j].w, v);
                }
        }
        __syncthreads();
    }
    // the lanes' sums go where the weights stood
    auto* sums = reinterpret_cast<float(*)[TOKENS][ROWS]>(&sw[0][0]);
    static_assert(sizeof(float) * LANES * TOKENS * ROWS <= sizeof(sw));
#pragma unroll
    for (int i = 0; i < RT; ++i)
#pragma unroll
        for (int j = 0; j < RR; ++j) sums[lane][tt + i][rr + j] = acc[i][j];
    __syncthreads();
    if (lane) return;
    for (int i = 0; i < RT; ++i)
        for (int j = 0; j < RR; ++j) {
            const int t = t0 + tt + i, r = r0 + rr + j;
            if (t >= n || r >= rows) continue;
            float v = acc[i][j];
            for (int l = 1; l < LANES; ++l) v += sums[l][tt + i][rr + j];
            y[(size_t) t * rows + r] = v + (bias ? bias[r] : 0.f);
        }
}

// The scale is rounded first and the codes are chosen for the rounded one.
template <class W>
__global__ void quantize_k(const W* src, int8_t* codes, __half* scale, size_t blocks) {
    const size_t b = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= blocks) return;
    float top = 0.f;
    for (int i = 0; i < STEP; i += 2) {
        const float2 v = pair(src + b * STEP + i);
        top = fmaxf(top, fmaxf(fabsf(v.x), fabsf(v.y)));
    }
    const __half h = __float2half_rn(top / 127.f);
    const float d = __half2float(h), inv = d > 0.f ? 1.f / d : 0.f;
    scale[b] = h;
    for (int i = 0; i < STEP; i += 2) {
        const float2 v = pair(src + b * STEP + i);
        codes[b * STEP + i] = (int8_t) fmaxf(-127.f, fminf(127.f, rintf(v.x * inv)));
        codes[b * STEP + i + 1] = (int8_t) fmaxf(-127.f, fminf(127.f, rintf(v.y * inv)));
    }
}

template <class W>
void linear(const Matrix& m, const float* x, int used, const float* bias, float* y, int n, cudaStream_t s) {
    const auto* w = static_cast<const W*>(m.data);
    const unsigned rows = (unsigned) (m.rows + ROWS - 1) / ROWS;
    const auto launch = [&]<int TOKENS>() {
        linear_k<W, TOKENS><<<dim3((unsigned) (n + TOKENS - 1) / TOKENS, rows), TOKENS / RT * (ROWS / RR) * LANES, 0, s>>>(
            w, reinterpret_cast<const __half*>(m.scale), m.cols, x, used, bias, y, n, m.rows);
    };
    if (n <= 8) launch.template operator()<8>();
    else launch.template operator()<16>();
}

}  // namespace

void launch_linear(const Matrix& m, const float* x, int used, const float* bias, float* y, int n, cudaStream_t s) {
    switch (m.type) {
    case Num::F32: return linear<float>(m, x, used, bias, y, n, s);
    case Num::F16: return linear<__half>(m, x, used, bias, y, n, s);
    case Num::BF16: return linear<__nv_bfloat16>(m, x, used, bias, y, n, s);
    case Num::Q8: return linear<int8_t>(m, x, used, bias, y, n, s);
    }
}

void launch_quantize(Num type, const void* src, int8_t* codes, uint16_t* scales, size_t blocks, cudaStream_t s) {
    auto* scale = reinterpret_cast<__half*>(scales);
    const unsigned grid = (unsigned) ((blocks + 255) / 256);
    if (type == Num::F32) quantize_k<<<grid, 256, 0, s>>>(static_cast<const float*>(src), codes, scale, blocks);
    if (type == Num::F16) quantize_k<<<grid, 256, 0, s>>>(static_cast<const __half*>(src), codes, scale, blocks);
    if (type == Num::BF16) quantize_k<<<grid, 256, 0, s>>>(static_cast<const __nv_bfloat16*>(src), codes, scale, blocks);
}

}  // namespace basalt::models::zonos3::audio
