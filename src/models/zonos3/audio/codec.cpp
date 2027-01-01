// src/models/zonos3/audio/codec.cpp - codes to audio: the codebooks' vectors through causal transformer stages, each of
// which multiplies the token rate, to the spectra of two frame lengths, overlapped and mixed on the host.
#include "audio.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numbers>
#include <stdexcept>

#include "transformer.hpp"
#include "waveform.hpp"

namespace basalt::models::zonos3 {

using namespace audio;

namespace {

constexpr int CHUNK = 16;   // most frames that go through the model at a time
constexpr int TAPS = 7;     // of the depthwise convolutions

/// A causal depthwise convolution and a two-layer perceptron around a residual.
struct ConvBlock {
    const float *taps = nullptr, *taps_bias = nullptr, *norm = nullptr, *norm_bias = nullptr;
    const float *up_bias = nullptr, *down_bias = nullptr;
    Matrix up, down;
    float* past = nullptr;   ///< the TAPS - 1 input rows before the next one
};

struct Stage {
    Shape shape;
    Matrix in, out;
    std::vector<Layer> layers;
    std::vector<Rings> rings;
    int patch = 1, rate = 1;   ///< rows a row becomes after the stage; rows a frame within it
};

struct Branch {
    Matrix spectrum, inverse;
    const float* bias = nullptr;
    int length = 0;
};

std::vector<float> values(const Tensor& t, size_t count) {
    size_t n = 1;
    for (int64_t d : t.shape) n *= (size_t) d;
    if (t.type != Stored::F32 || n != count) throw std::runtime_error(t.name + ": expected " + std::to_string(count) + " F32 values");
    std::vector<float> out(count);
    std::memcpy(out.data(), t.data, count * sizeof(float));
    return out;
}

// The inverse real transform of [real | imaginary] of n / 2 + 1 bins, times the window: [n][n + 2].
std::vector<float> inverse_matrix(const std::vector<float>& window) {
    const int n = (int) window.size(), bins = n / 2 + 1;
    std::vector<double> c((size_t) n), s((size_t) n);
    for (int i = 0; i < n; ++i) {
        c[i] = std::cos(2 * std::numbers::pi * i / n);
        s[i] = std::sin(2 * std::numbers::pi * i / n);
    }
    std::vector<float> m((size_t) n * 2 * bins);
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < bins; ++k) {
            const bool real = k == 0 || k == n / 2;
            const double f = (real ? 1.0 : 2.0) * window[i] / n;
            const size_t at = (size_t) ((int64_t) i * k % n), row = (size_t) i * 2 * bins;
            m[row + k] = (float) (f * c[at]);
            m[row + bins + k] = real ? 0.f : (float) (-f * s[at]);
        }
    return m;
}

ConvBlock read_block(Store& store, const Tensors& t, const std::string& p, int width, int hidden, Hold hold) {
    ConvBlock b;
    b.taps = store.vector(t.at(p + "dw.weight"), (size_t) width * TAPS);
    b.taps_bias = store.vector(t.at(p + "dw.bias"), width);
    b.norm = store.vector(t.at(p + "norm.weight"), width);
    b.norm_bias = store.vector(t.at(p + "norm.bias"), width);
    b.up = store.matrix(t.at(p + "pw1.weight"), hidden, width, hold);
    b.up_bias = store.vector(t.at(p + "pw1.bias"), hidden);
    b.down = store.matrix(t.at(p + "pw2.weight"), width, hidden, hold);
    b.down_bias = store.vector(t.at(p + "pw2.bias"), width);
    b.past = store.take<float>((size_t) width * (TAPS - 1));
    return b;
}

Layer read_layer(Store& store, const Tensors& t, const std::string& p, const Shape& shape, Hold hold) {
    const int w = shape.width;
    Layer l;
    l.norm1 = store.vector(t.at(p + "norm1.weight"), w);
    l.bias1 = store.vector(t.at(p + "norm1.bias"), w);
    l.norm2 = store.vector(t.at(p + "norm2.weight"), w);
    l.bias2 = store.vector(t.at(p + "norm2.bias"), w);
    l.attention_scale = store.vector(t.at(p + "attn_scale"), w);
    l.hidden_scale = store.vector(t.at(p + "ffn_scale"), w);
    l.qkv = store.matrix(t.at(p + "qkv.weight"), 3 * w, w, hold);
    l.out = store.matrix(t.at(p + "wo.weight"), w, w, hold);
    l.up = store.matrix(t.at(p + "ffn1.weight"), shape.hidden, w, hold);
    l.down = store.matrix(t.at(p + "ffn2.weight"), w, shape.hidden, hold);
    return l;
}

}  // namespace

struct Codec::Impl {
    explicit Impl(cudaStream_t s) : store(s) {}

    Store store;
    int books = 0, entries = 0, semantic = 0, latent = 0, rate = 0, width = 0, hidden = 0;
    float eps = 0, conv_eps = 0, max_log = 0, gain = 1;
    std::vector<std::vector<float>> tables;   ///< on the host: a frame needs one row of each
    std::vector<float> semantic_bias, residual_bias;
    std::vector<ConvBlock> front, head;
    Matrix front_out;
    const float *front_bias = nullptr, *head_norm = nullptr, *head_bias = nullptr;
    std::vector<Stage> stages;
    std::vector<Branch> branches;
    std::unique_ptr<Synthesis> synthesis;
    float *x = nullptr, *y = nullptr;
    float2* rope = nullptr;
    Work work;
    int64_t frames = 0;

    void load(Bytes file, Hold hold);
    void load_stages(const Tensors& t, const Keys& keys, Hold hold);
    void load_head(const Tensors& t, const Keys& keys, Hold hold);
    void reset();
    void run(const ConvBlock& b, int width, int n);
    void step(const int32_t* codes, int n, std::vector<float>& pcm);
};

void Codec::Impl::load_stages(const Tensors& t, const Keys& keys, Hold hold) {
    const auto ins = keys.ints("stage.in_dim"), outs = keys.ints("stage.out_dim"), widths = keys.ints("stage.d_model"),
               heads = keys.ints("stage.n_head"), hiddens = keys.ints("stage.n_ff"), contexts = keys.ints("stage.context"),
               depths = keys.ints("stage.n_layer"), patches = keys.ints("stage.patch");
    const size_t count = widths.size();
    for (const auto* v : {&ins, &outs, &heads, &hiddens, &contexts, &depths, &patches})
        if (v->size() != count || count == 0) throw std::runtime_error("the stage lists differ in length");
    int rows = 1, columns = latent;
    for (size_t i = 0; i < count; ++i) {
        const std::string p = "stage." + std::to_string(i) + ".";
        Stage s;
        s.shape = {widths[i], heads[i], hiddens[i], contexts[i], 0, eps, false};
        s.patch = patches[i];
        s.rate = rows;
        if (heads[i] < 1 || widths[i] != heads[i] * 64 || patches[i] < 1 || contexts[i] < 1 || ins[i] != columns ||
            outs[i] % patches[i])
            throw std::runtime_error(p + "a shape this codec does not run");
        s.in = store.matrix(t.at(p + "in.weight"), widths[i], ins[i], hold);
        if (outs[i]) s.out = store.matrix(t.at(p + "out.weight"), outs[i], widths[i], hold);
        else if (i + 1 != count || patches[i] != 1) throw std::runtime_error(p + "out is missing");
        for (int l = 0; l < depths[i]; ++l)
            s.layers.push_back(read_layer(store, t, p + "l" + std::to_string(l) + ".", s.shape, hold));
        columns = outs[i] ? outs[i] / patches[i] : widths[i];
        rows *= patches[i];
        stages.push_back(std::move(s));
    }
    width = columns;

    size_t cells = (size_t) CHUNK * std::max(semantic, latent);
    int widest = 0, slice = 0;
    for (const Stage& s : stages) {
        cells = std::max(cells, (size_t) CHUNK * s.rate * std::max(s.shape.width, s.out.rows));
        widest = std::max(widest, s.shape.width);
        slice = std::max(slice, s.shape.work_width());
    }
    for (const Branch& b : branches) cells = std::max(cells, (size_t) CHUNK * rows * (b.length + 2));
    x = store.take<float>(cells);
    y = store.take<float>(cells);
    work.rows = CHUNK * rows;
    work.a = store.take<float>((size_t) work.rows * std::max(slice, hidden));
    work.b = store.take<float>((size_t) work.rows * std::max(slice, hidden));
    rope = store.take<float2>((size_t) work.rows * 32);
    auto* q = store.take<uint16_t>((size_t) work.rows * widest);
    for (Stage& s : stages)
        for (size_t l = 0; l < s.layers.size(); ++l) {
            Rings r{q, nullptr, nullptr, work.rows, s.shape.context - 1 + CHUNK * s.rate};
            r.k = store.take<uint16_t>((size_t) r.cap * s.shape.width);
            r.v = store.take<uint16_t>((size_t) r.cap * s.shape.width);
            s.rings.push_back(r);
        }
}

void Codec::Impl::load_head(const Tensors& t, const Keys& keys, Hold hold) {
    const auto lengths = keys.ints("head.n_fft");
    Synthesis::Setup setup;
    setup.hop = keys.count("head.hop");
    for (size_t i = 0; i < lengths.size(); ++i) {
        const std::string n = std::to_string(i);
        const int length = lengths[i];
        if (length < 2 * setup.hop || length % 2) throw std::runtime_error("a frame length this codec does not run");
        setup.windows.push_back(values(t.at("head.window." + n), length));
        Branch b;
        b.length = length;
        const Tensor& w = t.at("head.out." + n + ".weight");
        b.spectrum = store.matrix(w, length + 2, w.shape.size() == 2 ? (int) w.shape[1] : 0, hold);
        b.bias = store.vector(t.at("head.out." + n + ".bias"), length + 2);
        b.inverse.data = store.upload(inverse_matrix(setup.windows.back()));
        b.inverse.rows = length;
        b.inverse.cols = length + 2;
        finish(store.stream());
        branches.push_back(b);
    }
    setup.mixer = values(t.at("head.mixer.weight"), lengths.size() * keys.count("head.fir_kernel"));
    setup.from = keys.count("resample.orig");
    setup.to = keys.count("resample.new");
    setup.width = keys.count("resample.width");
    setup.kernel = values(t.at("resample.kernel"), (size_t) setup.to * (2 * setup.width + setup.from));
    synthesis = std::make_unique<Synthesis>(std::move(setup));
}

void Codec::Impl::load(Bytes file, Hold hold) {
    Keys keys;
    const Tensors t = read_gguf(file, keys);
    const auto arch = keys.values.find("general.architecture");
    if (arch == keys.values.end() || arch->second.s != "mossdual_istft") throw std::runtime_error("not a ZAC decoder");
    keys.prefix = "mossdual_istft.";
    books = keys.count("n_codebooks");
    entries = keys.count("codebook_size");
    semantic = keys.count("semantic_dim");
    latent = keys.count("latent_dim");
    rate = keys.count("sample_rate");
    hidden = keys.count("head.hidden");
    eps = (float) keys.num("ln_eps");
    conv_eps = (float) keys.num("convnext_eps");
    max_log = (float) keys.num("head.max_log_magnitude");
    gain = (float) std::pow(10.0, -keys.num("headroom_db") / 20);
    if (books < 2 || entries < 1) throw std::runtime_error("no codebooks");

    tables.push_back(values(t.at("sem.table"), (size_t) entries * semantic));
    for (int i = 0; i + 1 < books; ++i)
        tables.push_back(values(t.at("res." + std::to_string(i) + ".table"), (size_t) entries * latent));
    semantic_bias = values(t.at("sem.bias"), semantic);
    residual_bias = values(t.at("res.bias"), latent);
    for (int i = 0, n = keys.count("sem_head.depth"); i < n; ++i)
        front.push_back(read_block(store, t, "sem_head." + std::to_string(i) + ".", semantic, hidden, hold));
    front_out = store.matrix(t.at("sem_head.out.weight"), latent, semantic, hold);
    front_bias = store.vector(t.at("sem_head.out.bias"), latent);
    load_head(t, keys, hold);
    load_stages(t, keys, hold);
    for (const Branch& b : branches)
        if (b.spectrum.cols != width) throw std::runtime_error("the head does not match the last stage");
    for (int i = 0, n = keys.count("head.depth"); i < n; ++i)
        head.push_back(read_block(store, t, "head." + std::to_string(i) + ".", width, hidden, hold));
    head_norm = store.vector(t.at("head.norm.weight"), width);
    head_bias = store.vector(t.at("head.norm.bias"), width);
    reset();
    finish(store.stream());
}

void Codec::Impl::reset() {
    frames = 0;
    synthesis->reset();
    for (const ConvBlock& b : front)
        check(cudaMemsetAsync(b.past, 0, (size_t) semantic * (TAPS - 1) * sizeof(float), store.stream()), "a reset");
    for (const ConvBlock& b : head)
        check(cudaMemsetAsync(b.past, 0, (size_t) width * (TAPS - 1) * sizeof(float), store.stream()), "a reset");
}

// n rows of x in place; the block keeps their last rows for the next call.
void Codec::Impl::run(const ConvBlock& b, int columns, int n) {
    const cudaStream_t s = store.stream();
    const size_t row = columns * sizeof(float);
    const int fresh = std::min(n, TAPS - 1), kept = TAPS - 1 - fresh;
    launch_depthwise(x, b.past, b.taps, b.taps_bias, work.a, n, columns, TAPS, s);
    if (kept) {
        check(cudaMemcpyAsync(work.b, b.past + (size_t) fresh * columns, kept * row, cudaMemcpyDeviceToDevice, s), "a history");
        check(cudaMemcpyAsync(b.past, work.b, kept * row, cudaMemcpyDeviceToDevice, s), "a history");
    }
    check(cudaMemcpyAsync(b.past + (size_t) kept * columns, x + (size_t) (n - fresh) * columns, fresh * row,
                          cudaMemcpyDeviceToDevice, s), "a history");
    launch_layer_norm(work.a, b.norm, b.norm_bias, work.b, n, columns, conv_eps, s);
    launch_linear(b.up, work.b, columns, b.up_bias, work.a, n, s);
    launch_gelu(work.a, (size_t) n * hidden, s);
    launch_linear(b.down, work.a, hidden, b.down_bias, work.b, n, s);
    launch_add(x, work.b, nullptr, n, columns, s);
}

void Codec::Impl::step(const int32_t* codes, int n, std::vector<float>& pcm) {
    const cudaStream_t s = store.stream();
    std::vector<float> first((size_t) n * semantic), rest((size_t) n * latent);
    for (int f = 0; f < n; ++f) {
        const int32_t* code = codes + (size_t) f * books;
        const float* from = tables[0].data() + (size_t) code[0] * semantic;
        for (int c = 0; c < semantic; ++c) first[(size_t) f * semantic + c] = from[c] + semantic_bias[c];
        float* to = rest.data() + (size_t) f * latent;
        for (int b = 1; b < books; ++b) {
            from = tables[b].data() + (size_t) code[b] * latent;
            for (int c = 0; c < latent; ++c) to[c] += from[c];
        }
        for (int c = 0; c < latent; ++c) to[c] += residual_bias[c];
    }
    check(cudaMemcpyAsync(x, first.data(), first.size() * sizeof(float), cudaMemcpyHostToDevice, s), "the codes' upload");
    for (const ConvBlock& b : front) run(b, semantic, n);
    launch_linear(front_out, x, semantic, front_bias, y, n, s);
    check(cudaMemcpyAsync(x, rest.data(), rest.size() * sizeof(float), cudaMemcpyHostToDevice, s), "the codes' upload");
    launch_add(x, y, nullptr, n, latent, s);

    for (const Stage& stage : stages) {
        const int64_t at = frames * stage.rate;
        const int rows = n * stage.rate;
        launch_linear(stage.in, x, stage.in.cols, nullptr, y, rows, s);
        std::swap(x, y);
        launch_rope(rope, at, rows, stage.shape.head_dim(), s);
        for (size_t l = 0; l < stage.layers.size(); ++l)
            run_layer(stage.shape, stage.layers[l], stage.rings[l], rope, x, at, rows, work, s);
        if (!stage.out.rows) continue;
        launch_linear(stage.out, x, stage.out.cols, nullptr, y, rows, s);
        launch_unmerge(y, x, rows, stage.out.rows / stage.patch, stage.patch, s);
    }
    const int rows = n * stages.back().rate * stages.back().patch;
    for (const ConvBlock& b : head) run(b, width, rows);
    launch_layer_norm(x, head_norm, head_bias, work.a, rows, width, conv_eps, s);
    std::vector<std::vector<float>> waves;
    std::vector<const float*> views;
    for (const Branch& b : branches) {
        launch_linear(b.spectrum, work.a, width, b.bias, x, rows, s);
        launch_polar(x, rows, b.length / 2 + 1, max_log, s);
        launch_linear(b.inverse, x, b.inverse.cols, nullptr, y, rows, s);
        waves.emplace_back((size_t) rows * b.length);
        check(cudaMemcpyAsync(waves.back().data(), y, waves.back().size() * sizeof(float), cudaMemcpyDeviceToHost, s),
              "the frames' download");
        views.push_back(waves.back().data());
    }
    finish(s);
    frames += n;
    synthesis->push(views, rows, pcm);
}

Codec::Codec(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Codec::~Codec() = default;
int Codec::codebooks() const { return impl_->books; }
int Codec::sample_rate() const { return impl_->rate; }
float Codec::output_gain() const { return impl_->gain; }
size_t Codec::vram_bytes() const { return impl_->store.bytes(); }

std::unique_ptr<Codec> Codec::load(Bytes gguf, void* stream, std::string& err, Hold hold) {
    try {
        auto impl = std::make_unique<Impl>(static_cast<cudaStream_t>(stream));
        impl->load(gguf, hold);
        return std::unique_ptr<Codec>(new Codec(std::move(impl)));
    } catch (const std::exception& e) {
        err = std::string("zonos3 codec: ") + e.what();
        return nullptr;
    }
}

void Codec::reset() {
    try {
        impl_->reset();
    } catch (const std::exception&) {
        // the stream is broken, and the next push reports it
    }
}

bool Codec::push(const int32_t* codes, int frames, std::vector<float>& pcm, std::string& err) {
    for (int64_t i = 0; i < (int64_t) frames * impl_->books; ++i)
        if (codes[i] < 0 || codes[i] >= impl_->entries) {
            err = "zonos3 codec: code " + std::to_string(codes[i]) + " is not in a codebook";
            return false;
        }
    try {
        for (int f = 0; f < frames; f += CHUNK) impl_->step(codes + (size_t) f * impl_->books, std::min(frames - f, CHUNK), pcm);
        return true;
    } catch (const std::exception& e) {
        err = std::string("zonos3 codec: ") + e.what();
        return false;
    }
}

bool Codec::flush(std::vector<float>& pcm, std::string& err) {
    try {
        impl_->synthesis->flush(pcm);
        impl_->reset();
        return true;
    } catch (const std::exception& e) {
        err = std::string("zonos3 codec: ") + e.what();
        return false;
    }
}

}  // namespace basalt::models::zonos3
