// src/models/zonos3/audio/kernels.cuh - the device kernels of the audio parts (launchers on a stream).
//
// Activations are fp32 rows [n][width].  Every output row is computed in an order that depends only on its own position
// in the clip, so its bits do not depend on how a clip is split into calls.
#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

namespace basalt::models::zonos3::audio {

enum class Num { F32, F16, BF16, Q8 };

/// A weight matrix on the device, row major.  Q8: int8 codes, and an fp16 scale for each 32 columns in `scale`.
struct Matrix {
    Num type = Num::F32;
    const void* data = nullptr;
    const uint16_t* scale = nullptr;
    int rows = 0, cols = 0;
};

/// y[t][r] = sum over c < used of x[t][c] m[r][c], + bias[r] unless null; x has rows of `used` (even) columns.
void launch_linear(const Matrix& m, const float* x, int used, const float* bias, float* y, int n, cudaStream_t s);
/// Codes and scales of `blocks` runs of 32 values of an F32, F16 or BF16 matrix.
void launch_quantize(Num type, const void* src, int8_t* codes, uint16_t* scale, size_t blocks, cudaStream_t s);

/// y = (x - mean) / sqrt(var + eps) * w + b
void launch_layer_norm(const float* x, const float* w, const float* b, float* y, int n, int width, float eps, cudaStream_t s);
/// y = x / sqrt(mean(x^2) + eps) * w
void launch_rms_norm(const float* x, const float* w, float* y, int n, int width, float eps, cudaStream_t s);
/// The q and k heads of g [n][q | k | v] in place: each divided by its rms, q times q_scale[head].
void launch_head_norm(float* g, const float* q_scale, int n, int heads, int head_dim, float eps, cudaStream_t s);

/// Rows at clip position p stand at row p % cap: q in a ring of q_cap rows, k and v in rings of cap rows.
struct Rings {
    uint16_t *q = nullptr, *k = nullptr, *v = nullptr;
    int q_cap = 0, cap = 0;
};
/// tab[t][j] = (cos, sin) of (first + t) 10000^(-2j / head_dim)
void launch_rope(float2* tab, int64_t first, int n, int head_dim, cudaStream_t s);
/// g [n][q | k | v] into the rings at positions first .. first + n, the interleaved pairs of q and k turned by `rope`.
void launch_split(const float* g, const float2* rope, const Rings& r, int64_t first, int n, int width, int head_dim,
                  cudaStream_t s);
/// Attention of the queries first .. first + n over the keys p < end with -lookahead <= q - p < context.
/// head_dim 64 or 128.
void launch_attention(const Rings& r, float* out, int64_t first, int n, int64_t end, int heads, int head_dim, int context,
                      int lookahead, cudaStream_t s);

/// x = gelu(x), the exact form
void launch_gelu(float* x, size_t count, cudaStream_t s);
/// y[t][c] = g[t][c] silu(g[t][width + c])
void launch_gate(const float* g, float* y, int n, int width, cudaStream_t s);
/// x[t][c] += y[t][c] scale[c]; a null scale is 1
void launch_add(float* x, const float* y, const float* scale, int n, int width, cudaStream_t s);
/// y[t][c] = bias[c] + sum over j < taps of w[c][j] x[t - taps + 1 + j][c]; `past` holds the taps - 1 rows before x.
void launch_depthwise(const float* x, const float* past, const float* w, const float* bias, float* y, int n, int width,
                      int taps, cudaStream_t s);
/// m rows of `width` channels into one row of width m: y[t][c m + j] = x[t m + j][c], for n output rows.
void launch_merge(const float* x, float* y, int n, int width, int m, cudaStream_t s);
/// The inverse: y[t m + j][c] = x[t][c m + j], for n input rows.
void launch_unmerge(const float* x, float* y, int n, int width, int m, cudaStream_t s);
/// [n][log magnitudes | phases] in place to [n][real | imaginary]
void launch_polar(float* x, int n, int bins, float max_log, cudaStream_t s);

// the codec's encoder (encoder.cu)

/// What a causal convolution of `taps` sees, for its output rows first .. first + n, so that launch_linear is the
/// convolution: y[t][c taps + j] = f(x[(t + 1) stride - 1 - (taps - 1 - j) dilation][c]), rows before x being zero, with
/// f(v) = v + sin(alpha[c] v)^2 / alpha[c], or v when alpha is null.
void launch_taps(const float* x, const float* alpha, float* y, int64_t first, int n, int width, int taps, int dilation,
                 int stride, cudaStream_t s);
/// x = x sigmoid(x)
void launch_silu(float* x, size_t count, cudaStream_t s);
/// y[t][c] = g[t][c] sigmoid(g[t][width + c])
void launch_glu(const float* g, float* y, int n, int width, cudaStream_t s);
/// Attention of every row of g [n][q | k | v] over all n <= RELATIVE_ROWS, in heads of 64.  Each key has
/// places[clamp(key - query, -left, right) + left] added for the query it meets.
inline constexpr int RELATIVE_ROWS = 1024;
void launch_relative_attention(const float* g, const float* places, float* out, int n, int heads, int left, int right,
                               cudaStream_t s);

}  // namespace basalt::models::zonos3::audio
