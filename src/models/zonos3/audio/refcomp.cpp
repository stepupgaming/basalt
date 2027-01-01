// src/models/zonos3/audio/refcomp.cpp - latents to the reference rows of the prompt: a transformer over the whole clip,
// then groups of frames projected to the language model's width, beside a skip from the latents.
#include "audio.hpp"

#include <algorithm>
#include <stdexcept>

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "transformer.hpp"

namespace basalt::models::zonos3 {

using namespace audio;

namespace {

constexpr int SLICE = 1024;   // rows a layer works on at a time

int number(const GgufFile& file, const std::string& key) {
    const MetaValue* v = file.get("zonos3." + key);
    if (!v || !v->is_num() || v->num() < 1) throw std::runtime_error("no number zonos3." + key);
    return (int) v->num();
}

}  // namespace

struct Refcomp::Impl {
    explicit Impl(cudaStream_t s) : store(s) {}

    Store store;
    Shape shape;
    int latent = 0, group = 0, out = 0;
    Matrix in, proj1, proj2, skip;
    const float *in_norm = nullptr, *out_norm = nullptr, *skip_bias = nullptr;
    std::vector<Layer> layers;

    void load(const GgufFile& file, Hold hold);
    void rows(const float* latents, int frames, int x, std::vector<float>& result);
};

void Refcomp::Impl::load(const GgufFile& file, Hold hold) {
    const Tensors t = pick_gguf(file, "refcomp.");
    const int c = shape.width = number(file, "refcomp.embedding_length");
    latent = number(file, "refcomp.latent_length");
    group = number(file, "refcomp.group_max");
    out = number(file, "embedding_length");
    const int head_dim = number(file, "refcomp.attention.key_length");
    if ((head_dim != 64 && head_dim != 128) || c % head_dim) throw std::runtime_error("heads of an unsupported size");
    shape.heads = c / head_dim;
    shape.gated = true;
    const Tensor& first = t.at("refcomp.blk.0.ffn_down.weight");
    shape.hidden = first.shape.size() == 2 ? (int) first.shape[1] : 0;

    in_norm = store.vector(t.at("refcomp.in_norm.weight"), latent);
    in = store.matrix(t.at("refcomp.in.weight"), c, latent, hold);
    for (int i = 0, n = number(file, "refcomp.block_count"); i < n; ++i) {
        const std::string p = "refcomp.blk." + std::to_string(i) + ".";
        Layer l;
        l.norm1 = store.vector(t.at(p + "attn_norm.weight"), c);
        l.norm2 = store.vector(t.at(p + "ffn_norm.weight"), c);
        l.q_scale = store.vector(t.at(p + "attn_q_scale"), shape.heads);
        l.qkv = store.matrix(t.at(p + "attn_qkv.weight"), 3 * c, c, hold);
        l.out = store.matrix(t.at(p + "attn_output.weight"), c, c, hold);
        l.up = store.matrix(t.at(p + "ffn_up_gate.weight"), 2 * shape.hidden, c, hold);
        l.down = store.matrix(t.at(p + "ffn_down.weight"), c, shape.hidden, hold);
        layers.push_back(l);
    }
    out_norm = store.vector(t.at("refcomp.out_norm.weight"), c);
    proj1 = store.matrix(t.at("refcomp.proj1.weight"), out, group * c, hold);
    proj2 = store.matrix(t.at("refcomp.proj2.weight"), out, out, hold);
    skip = store.matrix(t.at("refcomp.skip.weight"), out, group * latent, hold);
    skip_bias = store.vector(t.at("refcomp.skip.bias"), out);
    finish(store.stream());
}

// Groups of x frames read the leading columns of the projections, the last group filled up with zeros.
void Refcomp::Impl::rows(const float* latents, int frames, int x, std::vector<float>& result) {
    const cudaStream_t s = store.stream();
    const int c = shape.width, groups = (frames + x - 1) / x, padded = groups * x;
    std::vector<float> rounded((size_t) padded * latent);
    for (size_t i = 0; i < (size_t) frames * latent; ++i) rounded[i] = kernels::f32_from_bf16(kernels::bf16_from_f32(latents[i]));

    Store scratch(s);
    const float* z = scratch.upload(rounded);
    auto* h = scratch.take<float>((size_t) padded * c);
    auto* normed = scratch.take<float>((size_t) padded * std::max(c, latent));
    auto* rope = scratch.take<float2>((size_t) frames * (shape.head_dim() / 2));
    const int slice = std::min(frames, SLICE);
    const Work work{scratch.take<float>((size_t) slice * shape.work_width()),
                    scratch.take<float>((size_t) slice * shape.work_width()), slice};
    const Rings rings = take_rings(scratch, c, frames, frames);
    launch_rope(rope, 0, frames, shape.head_dim(), s);
    launch_rms_norm(z, in_norm, normed, frames, latent, shape.eps, s);
    launch_linear(in, normed, latent, nullptr, h, frames, s);
    Shape whole = shape;
    whole.context = frames;
    whole.lookahead = frames;
    for (const Layer& layer : layers) run_layer(whole, layer, rings, rope, h, 0, frames, work, s);

    check(cudaMemsetAsync(normed, 0, (size_t) padded * c * sizeof(float), s), "the padding");
    launch_rms_norm(h, out_norm, normed, frames, c, shape.eps, s);
    auto* wide = scratch.take<float>((size_t) groups * out);
    auto* main = scratch.take<float>((size_t) groups * out);
    auto* side = scratch.take<float>((size_t) groups * out);
    launch_linear(proj1, normed, x * c, nullptr, wide, groups, s);
    launch_gelu(wide, (size_t) groups * out, s);
    launch_linear(proj2, wide, out, nullptr, main, groups, s);
    launch_linear(skip, z, x * latent, skip_bias, side, groups, s);
    launch_add(side, main, nullptr, groups, out, s);
    result.resize((size_t) groups * out);
    check(cudaMemcpyAsync(result.data(), side, result.size() * sizeof(float), cudaMemcpyDeviceToHost, s), "the rows' download");
    finish(s);
}

Refcomp::Refcomp(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Refcomp::~Refcomp() = default;
int Refcomp::row_length() const { return impl_->out; }
int Refcomp::max_group() const { return impl_->group; }
size_t Refcomp::vram_bytes() const { return impl_->store.bytes(); }

std::unique_ptr<Refcomp> Refcomp::load(const GgufFile& file, void* stream, std::string& err, Hold hold) {
    try {
        auto impl = std::make_unique<Impl>(static_cast<cudaStream_t>(stream));
        impl->load(file, hold);
        return std::unique_ptr<Refcomp>(new Refcomp(std::move(impl)));
    } catch (const std::exception& e) {
        err = std::string("zonos3 refcomp: ") + e.what();
        return nullptr;
    }
}

bool Refcomp::rows(const float* latents, int frames, int x, std::vector<float>& rows, std::string& err) {
    rows.clear();
    if (x < 1 || x > impl_->group || frames < 0) {
        err = "zonos3 refcomp: a row takes 1 to " + std::to_string(impl_->group) + " frames";
        return false;
    }
    if (frames == 0) return true;
    try {
        impl_->rows(latents, frames, x, rows);
        return true;
    } catch (const std::exception& e) {
        rows.clear();
        err = std::string("zonos3 refcomp: ") + e.what();
        return false;
    }
}

}  // namespace basalt::models::zonos3
