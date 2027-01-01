// src/models/zonos3/audio/transformer.cpp - see transformer.hpp.
#include "transformer.hpp"

#include <algorithm>

namespace basalt::models::zonos3::audio {

namespace {

void norm(const Shape& shape, const float* x, const float* w, const float* b, float* y, int n, cudaStream_t s) {
    if (shape.gated) launch_rms_norm(x, w, y, n, shape.width, shape.eps, s);
    else launch_layer_norm(x, w, b, y, n, shape.width, shape.eps, s);
}

}  // namespace

Layer read_layer(Store& store, const Tensors& t, const std::string& p, const std::string& up, const std::string& down,
                 const Shape& shape, Hold hold) {
    const int w = shape.width;
    Layer l;
    l.norm1 = store.vector(t.at(p + "norm1.weight"), w);
    l.bias1 = store.vector(t.at(p + "norm1.bias"), w);
    l.norm2 = store.vector(t.at(p + "norm2.weight"), w);
    l.bias2 = store.vector(t.at(p + "norm2.bias"), w);
    l.attention_scale = store.vector(t.at(p + "attention_scale"), w);
    l.hidden_scale = store.vector(t.at(p + "ffn_scale"), w);
    l.qkv = store.matrix(t.at(p + "qkv.weight"), 3 * w, w, hold);
    l.out = store.matrix(t.at(p + "attention_out.weight"), w, w, hold);
    l.up = store.matrix(t.at(p + up + ".weight"), shape.hidden, w, hold);
    l.down = store.matrix(t.at(p + down + ".weight"), w, shape.hidden, hold);
    return l;
}

Rings take_rings(Store& store, int width, int q_cap, int cap) {
    Rings r;
    r.q = store.take<uint16_t>((size_t) q_cap * width);
    r.k = store.take<uint16_t>((size_t) cap * width);
    r.v = store.take<uint16_t>((size_t) cap * width);
    r.q_cap = q_cap;
    r.cap = cap;
    return r;
}

void run_layer(const Shape& shape, const Layer& layer, const Rings& r, const float2* rope, float* x, int64_t first, int n,
               const Work& work, cudaStream_t s) {
    const int width = shape.width, head_dim = shape.head_dim();
    // every key stands in its ring before the first query looks ahead
    for (int at = 0; at < n; at += work.rows) {
        const int count = std::min(n - at, work.rows);
        norm(shape, x + (size_t) at * width, layer.norm1, layer.bias1, work.a, count, s);
        launch_linear(layer.qkv, work.a, width, nullptr, work.b, count, s);
        if (layer.q_scale) launch_head_norm(work.b, layer.q_scale, count, shape.heads, head_dim, 1e-6f, s);
        launch_split(work.b, rope + (size_t) at * (head_dim / 2), r, first + at, count, width, head_dim, s);
    }
    for (int at = 0; at < n; at += work.rows) {
        const int count = std::min(n - at, work.rows);
        float* rows = x + (size_t) at * width;
        launch_attention(r, work.a, first + at, count, first + n, shape.heads, head_dim, shape.context, shape.lookahead, s);
        launch_linear(layer.out, work.a, width, nullptr, work.b, count, s);
        launch_add(rows, work.b, layer.attention_scale, count, width, s);
        norm(shape, rows, layer.norm2, layer.bias2, work.a, count, s);
        launch_linear(layer.up, work.a, width, nullptr, work.b, count, s);
        float *in = work.b, *out = work.a;
        if (shape.gated) {
            launch_gate(work.b, work.a, count, shape.hidden, s);
            std::swap(in, out);
        } else {
            launch_gelu(work.b, (size_t) count * shape.hidden, s);
        }
        launch_linear(layer.down, in, shape.hidden, nullptr, out, count, s);
        launch_add(rows, out, layer.hidden_scale, count, width, s);
    }
}

}  // namespace basalt::models::zonos3::audio
