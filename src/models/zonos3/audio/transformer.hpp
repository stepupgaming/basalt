// src/models/zonos3/audio/transformer.hpp - a stack of pre-norm transformer layers with rotary positions and an attention
// window, as the wave encoder, the refcomp and the codec have it.
#pragma once

#include <algorithm>
#include <vector>

#include "store.hpp"

namespace basalt::models::zonos3::audio {

struct Shape {
    int width = 0, heads = 0, hidden = 0;
    int context = 0, lookahead = 0;   ///< a query sees context - 1 positions back and `lookahead` ahead
    float eps = 1e-5f;
    bool gated = false;               ///< RMS norms, normed q and k and a gated SiLU, instead of LayerNorm and GELU
    int head_dim() const { return width / heads; }
    int work_width() const { return std::max(3 * width, (gated ? 2 : 1) * hidden); }
};

/// Null norm biases and layer scales are absent ones.
struct Layer {
    Matrix qkv, out, up, down;
    const float *norm1 = nullptr, *bias1 = nullptr, *norm2 = nullptr, *bias2 = nullptr;
    const float *attention_scale = nullptr, *hidden_scale = nullptr, *q_scale = nullptr;
};

/// The layer of the two encoders whose tensors start with `prefix`; `up` and `down` name its feed-forward matrices.
Layer read_layer(Store& store, const Tensors& t, const std::string& prefix, const std::string& up, const std::string& down,
                 const Shape& shape, Hold hold);

/// Two buffers of `rows` x the widest row of any stack that uses them.
struct Work {
    float *a = nullptr, *b = nullptr;
    int rows = 0;
};

Rings take_rings(Store& store, int width, int q_cap, int cap);

/// x [n][width] in place through one layer, at positions first .. first + n.  `r` holds the layer's keys before `first`
/// that the window reaches, and takes the n new rows.
void run_layer(const Shape& shape, const Layer& layer, const Rings& r, const float2* rope, float* x, int64_t first, int n,
               const Work& work, cudaStream_t s);

}  // namespace basalt::models::zonos3::audio
