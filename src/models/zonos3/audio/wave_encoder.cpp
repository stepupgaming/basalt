// src/models/zonos3/audio/wave_encoder.cpp - reference audio to latents: patches of the waveform through transformer
// stages, each of which halves the token rate.
#include "audio.hpp"

#include <algorithm>
#include <stdexcept>

#include "transformer.hpp"
#include "waveform.hpp"

namespace basalt::models::zonos3 {

using namespace audio;

namespace {

constexpr int HEAD_DIM = 64, SLICE = 1024;   // rows a layer works on at a time

struct Stage {
    Shape shape;
    Matrix in, out;   ///< `in.rows` is 0 for a stage that takes the rows as they come
    std::vector<Layer> layers;
    int merge = 1;
};

struct Layout {
    int frame = 0, inner_frame = 0, patch = 0, from = 0, to = 0, width = 0;
    std::vector<float> kernel;
};

int integer(const program::grammar::JsonValue& v, const char* key) {
    int64_t n = 0;
    const auto* m = v.get(key);
    if (!m || !m->parse_int64(n) || n < 0 || n > INT32_MAX) throw std::runtime_error(std::string("the layout has no ") + key);
    return (int) n;
}

int rows_of(const Tensor& t) { return t.shape.size() == 2 ? (int) t.shape[0] : 0; }
int cols_of(const Tensor& t) { return t.shape.size() == 2 ? (int) t.shape[1] : 0; }

Layer read_layer(Store& store, const Tensors& t, const std::string& p, const Shape& shape, Hold hold) {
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
    l.up = store.matrix(t.at(p + "ffn.0.weight"), shape.hidden, w, hold);
    l.down = store.matrix(t.at(p + "ffn.3.weight"), w, shape.hidden, hold);
    return l;
}

Stage read_stage(Store& store, const Tensors& t, const program::grammar::JsonValue& d, int lookahead, int& columns, Hold hold) {
    const auto* name = d.get("prefix");
    if (!name) throw std::runtime_error("a stage of the layout has no prefix");
    const std::string p = name->s + ".";
    Stage s;
    s.shape.heads = integer(d, "heads");
    s.shape.width = s.shape.heads * HEAD_DIM;
    s.shape.context = integer(d, "context");
    s.shape.lookahead = lookahead;
    s.merge = std::max(integer(d, "merge_after"), 1);
    if (t.has(p + "input_proj.weight"))
        s.in = store.matrix(t.at(p + "input_proj.weight"), s.shape.width, columns, hold);
    else if (columns != s.shape.width)
        throw std::runtime_error(p + "input_proj.weight is missing");
    for (int l = 0;; ++l) {
        const std::string at = p + "layers." + std::to_string(l) + ".";
        if (!t.has(at + "qkv.weight")) break;
        s.shape.hidden = rows_of(t.at(at + "ffn.0.weight"));
        s.layers.push_back(read_layer(store, t, at, s.shape, hold));
    }
    const Tensor& out = t.at(p + "output_proj.weight");
    s.out = store.matrix(out, rows_of(out), s.shape.width, hold);
    columns = s.out.rows * s.merge;
    return s;
}

}  // namespace

struct WaveEncoder::Impl {
    explicit Impl(cudaStream_t s) : store(s) {}

    Store store;
    Layout layout;
    std::vector<Stage> stages;
    int latent = 0;

    void load(Bytes file, Hold hold);
    std::vector<float> patches(const float* pcm, int64_t n, int frames) const;
    void encode(const float* pcm, int64_t n, std::vector<float>& latents, int frames);
};

void WaveEncoder::Impl::load(Bytes file, Hold hold) {
    program::grammar::JsonValue metadata, d;
    std::string err;
    const Tensors t = read_safetensors(file, metadata);
    const auto* text = metadata.get("layout");
    if (!text || !program::grammar::JsonReader::parse(text->s, d, err)) throw std::runtime_error("no layout in the metadata " + err);
    layout.frame = integer(d, "frame_samples");
    layout.inner_frame = integer(d, "internal_frame_samples");
    layout.patch = integer(d, "patch_samples");
    const auto *resample = d.get("resample"), *list = d.get("stages");
    if (!resample || !resample->get("rolloff") || !list || list->items.empty() || layout.patch < 2 || layout.frame < 1)
        throw std::runtime_error("the layout is not whole");
    // a frame holds a whole number of the resampler's blocks
    int a = integer(d, "sample_rate"), b = integer(d, "internal_sample_rate");
    const int from = a, to = b;
    while (b) a = std::exchange(b, a % b);
    if (a == 0) throw std::runtime_error("the layout has no sample rate");
    layout.from = from / a;
    layout.to = to / a;
    if (layout.frame % layout.from || layout.frame / layout.from * layout.to != layout.inner_frame || layout.inner_frame % layout.patch)
        throw std::runtime_error("the layout's frame does not match its rates");
    layout.kernel = sinc_kernel(layout.from, layout.to, integer(*resample, "lowpass_filter_width"),
                                resample->get("rolloff")->as_double(), layout.width);
    int columns = layout.patch, rate = layout.inner_frame / layout.patch;
    for (const auto& s : list->items) {
        stages.push_back(read_stage(store, t, s, integer(d, "lookahead"), columns, hold));
        if (rate % stages.back().merge) throw std::runtime_error("the layout's stages do not divide a frame");
        rate /= stages.back().merge;
    }
    if (rate != 1) throw std::runtime_error("the layout's stages do not end at one row a frame");
    latent = columns;
    finish(store.stream());
}

// The clip at the model's own rate, silence on both sides of it for the resampler.
std::vector<float> WaveEncoder::Impl::patches(const float* pcm, int64_t n, int frames) const {
    const int span = 2 * layout.width + layout.from;
    const int64_t blocks = (int64_t) frames * (layout.frame / layout.from);
    std::vector<float> in((size_t) ((int64_t) frames * layout.frame + span)), out((size_t) (blocks * layout.to));
    std::copy(pcm, pcm + n, in.begin() + layout.width);
    for (int64_t b = 0; b < blocks; ++b)
        for (int j = 0; j < layout.to; ++j)
            out[(size_t) (b * layout.to + j)] = dot(layout.kernel.data() + (size_t) j * span, in.data() + b * layout.from, span);
    return out;
}

void WaveEncoder::Impl::encode(const float* pcm, int64_t n, std::vector<float>& latents, int frames) {
    const cudaStream_t s = store.stream();
    const std::vector<float> wave = patches(pcm, n, frames);
    size_t cells = wave.size();
    int tokens = (int) (wave.size() / layout.patch), widest = 0, work = 0;
    for (int at = tokens; const Stage& stage : stages) {
        cells = std::max(cells, (size_t) at * std::max(stage.shape.width, stage.out.rows));
        widest = std::max(widest, stage.shape.width);
        work = std::max(work, stage.shape.work_width());
        at /= stage.merge;
    }
    Store scratch(s);
    float *x = scratch.take<float>(cells), *y = scratch.take<float>(cells);
    auto* rope = scratch.take<float2>((size_t) tokens * HEAD_DIM / 2);
    const Work slice{scratch.take<float>((size_t) SLICE * work), scratch.take<float>((size_t) SLICE * work), SLICE};
    const Rings rings = take_rings(scratch, widest, tokens, tokens);
    launch_rope(rope, 0, tokens, HEAD_DIM, s);
    check(cudaMemcpyAsync(x, wave.data(), wave.size() * sizeof(float), cudaMemcpyHostToDevice, s), "the clip's upload");
    for (const Stage& stage : stages) {
        if (stage.in.rows) {
            launch_linear(stage.in, x, stage.in.cols, nullptr, y, tokens, s);
            std::swap(x, y);
        }
        for (const Layer& layer : stage.layers) run_layer(stage.shape, layer, rings, rope, x, 0, tokens, slice, s);
        launch_linear(stage.out, x, stage.out.cols, nullptr, y, tokens, s);
        std::swap(x, y);
        if (stage.merge > 1) {
            tokens /= stage.merge;
            launch_merge(x, y, tokens, stage.out.rows, stage.merge, s);
            std::swap(x, y);
        }
    }
    latents.resize((size_t) frames * latent);
    check(cudaMemcpyAsync(latents.data(), x, latents.size() * sizeof(float), cudaMemcpyDeviceToHost, s), "the latents' download");
    finish(s);
}

WaveEncoder::WaveEncoder(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
WaveEncoder::~WaveEncoder() = default;
int WaveEncoder::latent_length() const { return impl_->latent; }
size_t WaveEncoder::vram_bytes() const { return impl_->store.bytes(); }

std::unique_ptr<WaveEncoder> WaveEncoder::load(Bytes safetensors, void* stream, std::string& err, Hold hold) {
    try {
        auto impl = std::make_unique<Impl>(static_cast<cudaStream_t>(stream));
        impl->load(safetensors, hold);
        return std::unique_ptr<WaveEncoder>(new WaveEncoder(std::move(impl)));
    } catch (const std::exception& e) {
        err = std::string("zonos3 wave encoder: ") + e.what();
        return nullptr;
    }
}

bool WaveEncoder::encode(const float* pcm, int64_t n, std::vector<float>& latents, int& frames, std::string& err) {
    latents.clear();
    frames = 0;
    if (n <= 0) return true;
    try {
        const int64_t count = (n + impl_->layout.frame - 1) / impl_->layout.frame;
        if (count > INT32_MAX / impl_->layout.inner_frame) throw std::runtime_error("the clip is too long");
        impl_->encode(pcm, n, latents, (int) count);
        frames = (int) count;
        return true;
    } catch (const std::exception& e) {
        latents.clear();
        err = std::string("zonos3 wave encoder: ") + e.what();
        return false;
    }
}

}  // namespace basalt::models::zonos3
