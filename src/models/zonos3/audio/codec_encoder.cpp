// src/models/zonos3/audio/codec_encoder.cpp - a recording to the codec's codes.  The wave goes through convolutions and
// five transformer stages to one latent a frame; the teacher's states give the first code, and nine more take up, one
// after the other, what the first leaves of the latent.
//
// Work goes in lanes of 20 seconds.  Each weight is on the card only while its layer runs.
#include "audio.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "teacher.hpp"
#include "transformer.hpp"
#include "waveform.hpp"

namespace basalt::models::zonos3 {

using namespace audio;

namespace {

constexpr int FRAME = 2940, INNER_FRAME = 2944, FROM = 735, TO = 736;     // samples a frame, and the two rates' ratio
constexpr int LANE = 300, LANE_PAST = 150, BUCKET = 8;                    // frames
constexpr int CHANNELS = 64, PATCH = 23, MERGE = 2, FRAME_ROWS = 16;
constexpr int SEMANTIC = 768, LATENT = 1024, BLOCK_HIDDEN = 2048, BLOCK_TAPS = 7, CODE_DIM = 8;
constexpr int CONTEXT[] = {480, 480, 480, 300, 150};                      // rows a stage looks back over
constexpr int SLICE = 1024, CONV_SLICE = 8192;                            // rows worked on at a time
constexpr size_t WORK = (size_t) CONV_SLICE * 1024;                       // values of the widest slice
constexpr float BLOCK_EPS = 1e-6f;

/// Codes that stand for vectors of `width`: the nearest entry by angle, in a space of CODE_DIM.
struct Quantizer {
    int width = 0, entries = 0;
    std::vector<float> in, in_bias, out, out_bias, book, unit;

    Quantizer(const Tensors& t, const std::string& p, int columns) : width(columns) {
        in = values(t.at(p + "in_proj.weight"), (size_t) CODE_DIM * width);
        in_bias = values(t.at(p + "in_proj.bias"), CODE_DIM);
        out = values(t.at(p + "out_proj.weight"), (size_t) width * CODE_DIM);
        out_bias = values(t.at(p + "out_proj.bias"), width);
        const Tensor& b = t.at(p + "codebook.weight");
        entries = (int) b.shape.at(0);
        book = values(b, (size_t) entries * CODE_DIM);
        unit = book;
        for (int e = 0; e < entries; ++e) normalize(unit.data() + (size_t) e * CODE_DIM);
    }

    static void normalize(float* v) {
        const float inv = 1.f / std::max(std::sqrt(dot(v, v, CODE_DIM)), 1e-12f);
        for (int c = 0; c < CODE_DIM; ++c) v[c] *= inv;
    }

    /// The code of x, and the vector it stands for.
    int32_t encode(const float* x, float* stands) const {
        float q[CODE_DIM];
        for (int c = 0; c < CODE_DIM; ++c) q[c] = dot(in.data() + (size_t) c * width, x, width) + in_bias[c];
        normalize(q);
        int best = 0;
        float top = -2.f;
        for (int e = 0; e < entries; ++e) {
            const float v = dot(unit.data() + (size_t) e * CODE_DIM, q, CODE_DIM);
            if (v > top) top = v, best = e;
        }
        const float* entry = book.data() + (size_t) best * CODE_DIM;
        for (int c = 0; c < width; ++c) stands[c] = dot(out.data() + (size_t) c * CODE_DIM, entry, CODE_DIM) + out_bias[c];
        return best;
    }
};

/// The buffers of one lane.
struct Lane {
    Store store;
    float *x, *y;
    Work work;
    const float* silence;

    Lane(int frames, cudaStream_t s) : store(s) {
        const size_t cells = (size_t) frames * INNER_FRAME * CHANNELS;
        x = store.take<float>(cells);
        y = store.take<float>(cells);
        work = {store.take<float>(WORK), store.take<float>(WORK), SLICE};
        silence = store.upload(std::vector<float>((size_t) SEMANTIC * (BLOCK_TAPS - 1)));
    }
    void put(const std::vector<float>& v) {
        check(cudaMemcpyAsync(x, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice, store.stream()), "an upload");
    }
    std::vector<float> get(size_t count) {
        std::vector<float> v(count);
        check(cudaMemcpyAsync(v.data(), x, count * sizeof(float), cudaMemcpyDeviceToHost, store.stream()), "a download");
        finish(store.stream());
        return v;
    }
};

struct Conv {
    int in = 0, out = 0, taps = 1, dilation = 1, stride = 1;
};

}  // namespace

struct CodecEncoder::Impl {
    cudaStream_t stream = nullptr;
    Tensors net, teacher;
    std::vector<float> inner_kernel, teacher_kernel;
    int inner_width = 0, teacher_width = 0;
    std::vector<Quantizer> quantizers;

    void open(Bytes encoder, Bytes teacher_file);
    void encode(const float* pcm, int64_t n, std::vector<int32_t>& codes, int frames);
    std::vector<int32_t> lane(const std::vector<float>& inner, const std::vector<float>& heard, int frames);
    std::vector<float> latents(Lane& l, const std::vector<float>& inner, int frames);
    void convolve(Lane& l, const Matrix& m, const float* bias, const float* alpha, const Conv& c, const float* from, float* to, int n, bool add);
    void convolve(Lane& l, const std::string& name, const std::string& alpha, const Conv& c, const float* from, float* to, int n, bool add);
    void stage(Lane& l, const std::string& p, int context, int rows, int& columns);
    void block(Lane& l, const std::string& p, int rows);
    void project(Lane& l, const std::string& p, int in, int out, int rows);
};

void CodecEncoder::Impl::open(Bytes encoder, Bytes teacher_file) {
    program::grammar::JsonValue unused;
    net = read_safetensors(encoder, unused);
    teacher = read_safetensors(teacher_file, unused);
    const Tensor& k = net.at("to_internal_kernel");
    const int span = (int) k.shape.back();
    if (span < FROM || (span - FROM) % 2) throw std::runtime_error("a bad resampling kernel");
    inner_width = (span - FROM) / 2;
    inner_kernel = values(k, (size_t) TO * span);
    teacher_kernel = sinc_kernel(441, 160, 6, 0.99, teacher_width);
    quantizers.emplace_back(net, "quantizer.semantic_quantizer.", SEMANTIC);
    for (int i = 0;; ++i) {
        const std::string p = "quantizer.residual_quantizers." + std::to_string(i) + ".";
        if (!net.has(p + "codebook.weight")) break;
        quantizers.emplace_back(net, p, LATENT);
    }
}

// n rows of `to` (added to it with `add`).
void CodecEncoder::Impl::convolve(Lane& l, const Matrix& m, const float* bias, const float* alpha, const Conv& c, const float* from,
                                  float* to, int n, bool add) {
    for (int at = 0; at < n; at += CONV_SLICE) {
        const int count = std::min(n - at, CONV_SLICE);
        float* rows = to + (size_t) at * c.out;
        launch_taps(from, alpha, l.work.a, at, count, c.in, c.taps, c.dilation, c.stride, stream);
        launch_linear(m, l.work.a, c.in * c.taps, bias, add ? l.work.b : rows, count, stream);
        if (add) launch_add(rows, l.work.b, nullptr, count, c.out, stream);
    }
}

void CodecEncoder::Impl::convolve(Lane& l, const std::string& name, const std::string& alpha, const Conv& c, const float* from, float* to,
                                  int n, bool add) {
    Store w(stream);
    convolve(l, w.matrix(net.at(name + ".weight"), c.out, c.in * c.taps, Hold::Half), w.vector(net.at(name + ".bias"), c.out),
             w.vector(net.at(alpha), c.in), c, from, to, n, add);
}

void CodecEncoder::Impl::stage(Lane& l, const std::string& p, int context, int rows, int& columns) {
    Shape shape;
    shape.width = (int) net.at(p + "layers.0.qkv.weight").shape.at(1);
    shape.heads = shape.width / 64;
    shape.hidden = (int) net.at(p + "layers.0.ffn_input.weight").shape.at(0);
    shape.context = context;
    if (net.has(p + "input_proj.weight")) {
        Store w(stream);
        launch_linear(w.matrix(net.at(p + "input_proj.weight"), shape.width, columns, Hold::Half), l.x, columns, nullptr, l.y, rows, stream);
        std::swap(l.x, l.y);
    } else if (columns != shape.width) {
        throw std::runtime_error(p + "input_proj.weight is missing");
    }
    if ((size_t) SLICE * shape.work_width() > WORK) throw std::runtime_error(p + ": its layers are too wide");
    Store own(stream);
    auto* rope = own.take<float2>((size_t) rows * 32);
    const Rings rings = take_rings(own, shape.width, rows, rows);
    launch_rope(rope, 0, rows, 64, stream);
    for (int i = 0;; ++i) {
        const std::string at = p + "layers." + std::to_string(i) + ".";
        if (!net.has(at + "qkv.weight")) break;
        Store w(stream);
        run_layer(shape, read_layer(w, net, at, "ffn_input", "ffn_output", shape, Hold::Half), rings, rope, l.x, 0, rows, l.work, stream);
    }
    Store w(stream);
    const Tensor& out = net.at(p + "output_proj.weight");
    columns = (int) out.shape.at(0);
    launch_linear(w.matrix(out, columns, shape.width, Hold::Half), l.x, shape.width, nullptr, l.y, rows, stream);
    std::swap(l.x, l.y);
}

/// [frames][LATENT] of a lane at the model's own rate.
std::vector<float> CodecEncoder::Impl::latents(Lane& l, const std::vector<float>& inner, int frames) {
    l.put(inner);
    int rows = frames * INNER_FRAME, channels = CHANNELS;
    {
        // one channel and seven taps, and an eighth of zeros: launch_linear takes even rows
        Store w(stream);
        const std::vector<float> narrow = values(net.at("input_conv.weight"), (size_t) CHANNELS * 7);
        std::vector<float> wide((size_t) CHANNELS * 8);
        for (int c = 0; c < CHANNELS; ++c) std::copy_n(narrow.begin() + (ptrdiff_t) c * 7, 7, wide.begin() + (ptrdiff_t) c * 8 + 1);
        const Matrix m{Num::F32, w.upload(wide), nullptr, CHANNELS, 8};
        convolve(l, m, w.vector(net.at("input_conv.bias"), CHANNELS), nullptr, {1, CHANNELS, 8}, l.x, l.y, rows, false);
        finish(stream);
        std::swap(l.x, l.y);
    }
    for (int b = 0; net.has("downsample_blocks." + std::to_string(b) + ".activation.alpha"); ++b) {
        const std::string p = "downsample_blocks." + std::to_string(b) + ".";
        for (int u = 0, dilation = 1; u < 3; ++u, dilation *= 3) {
            const std::string at = p + "residual_units." + std::to_string(u) + ".";
            convolve(l, at + "dilated_conv", at + "input_activation.alpha", {channels, channels, 7, dilation}, l.x, l.y, rows, false);
            convolve(l, at + "pointwise_conv", at + "output_activation.alpha", {channels, channels}, l.y, l.x, rows, true);
        }
        const int taps = (int) net.at(p + "downsample_conv.weight").shape.at(2), stride = taps / 2;
        rows /= stride;
        convolve(l, p + "downsample_conv", p + "activation.alpha", {channels, 2 * channels, taps, 1, stride}, l.x, l.y, rows, false);
        std::swap(l.x, l.y);
        channels *= 2;
    }
    if (rows != frames * FRAME_ROWS * PATCH) throw std::runtime_error("its convolutions do not fit its frame");
    rows = frames * FRAME_ROWS;
    launch_merge(l.x, l.y, rows, channels, PATCH, stream);
    std::swap(l.x, l.y);
    int columns = channels * PATCH;
    for (int i = 0; i < (int) std::size(CONTEXT); ++i) {
        if (i) {
            rows /= MERGE;
            launch_merge(l.x, l.y, rows, columns, MERGE, stream);
            std::swap(l.x, l.y);
            columns *= MERGE;
        }
        stage(l, "transformer_stages." + std::to_string(i) + ".", CONTEXT[i], rows, columns);
    }
    if (rows != frames || columns != LATENT) throw std::runtime_error("its stages do not end at one latent a frame");
    return l.get((size_t) frames * LATENT);
}

/// x in place through a causal ConvNeXt block.
void CodecEncoder::Impl::block(Lane& l, const std::string& p, int rows) {
    Store w(stream);
    launch_depthwise(l.x, l.silence, w.vector(net.at(p + "dwconv.weight"), (size_t) SEMANTIC * BLOCK_TAPS),
                     w.vector(net.at(p + "dwconv.bias"), SEMANTIC), l.work.a, rows, SEMANTIC, BLOCK_TAPS, stream);
    launch_layer_norm(l.work.a, w.vector(net.at(p + "norm.weight"), SEMANTIC), w.vector(net.at(p + "norm.bias"), SEMANTIC), l.work.b, rows,
                      SEMANTIC, BLOCK_EPS, stream);
    launch_linear(w.matrix(net.at(p + "pwconv1.weight"), BLOCK_HIDDEN, SEMANTIC, Hold::Half), l.work.b, SEMANTIC,
                  w.vector(net.at(p + "pwconv1.bias"), BLOCK_HIDDEN), l.work.a, rows, stream);
    launch_gelu(l.work.a, (size_t) rows * BLOCK_HIDDEN, stream);
    launch_linear(w.matrix(net.at(p + "pwconv2.weight"), SEMANTIC, BLOCK_HIDDEN, Hold::Half), l.work.a, BLOCK_HIDDEN,
                  w.vector(net.at(p + "pwconv2.bias"), SEMANTIC), l.work.b, rows, stream);
    launch_add(l.x, l.work.b, nullptr, rows, SEMANTIC, stream);
}

void CodecEncoder::Impl::project(Lane& l, const std::string& p, int in, int out, int rows) {
    Store w(stream);
    launch_linear(w.matrix(net.at(p + ".weight"), out, in, Hold::Half), l.x, in, w.vector(net.at(p + ".bias"), out), l.y, rows, stream);
    finish(stream);
    std::swap(l.x, l.y);
}

/// [frames][codebooks] of a lane.
std::vector<int32_t> CodecEncoder::Impl::lane(const std::vector<float>& inner, const std::vector<float>& heard, int frames) {
    std::vector<float> said = teacher_features(teacher, heard, LANE, stream);
    said.resize((size_t) frames * TEACHER_WIDTH);
    Lane l(frames, stream);
    std::vector<float> latent = latents(l, inner, frames);

    l.put(said);
    project(l, "semantic_encoder.0", TEACHER_WIDTH, SEMANTIC, frames);
    for (int i = 1; net.has("semantic_encoder." + std::to_string(i) + ".norm.weight"); ++i)
        block(l, "semantic_encoder." + std::to_string(i) + ".", frames);
    std::vector<float> states = l.get((size_t) frames * SEMANTIC);

    const size_t books = quantizers.size();
    std::vector<int32_t> codes((size_t) frames * books);
    std::vector<float> first((size_t) frames * SEMANTIC);
    for (int f = 0; f < frames; ++f)
        codes[(size_t) f * books] = quantizers[0].encode(states.data() + (size_t) f * SEMANTIC, first.data() + (size_t) f * SEMANTIC);

    l.put(first);
    const std::string head = "quantizer.semantic_head.";
    int depth = 0;
    for (; net.has(head + std::to_string(depth) + ".norm.weight"); ++depth) block(l, head + std::to_string(depth) + ".", frames);
    project(l, head + std::to_string(depth), SEMANTIC, LATENT, frames);
    const std::vector<float> foretold = l.get((size_t) frames * LATENT);

    std::vector<float> stands(LATENT);
    for (int f = 0; f < frames; ++f) {
        float* rest = latent.data() + (size_t) f * LATENT;
        for (int c = 0; c < LATENT; ++c) rest[c] -= foretold[(size_t) f * LATENT + c];
        for (size_t b = 1; b < books; ++b) {
            codes[(size_t) f * books + b] = quantizers[b].encode(rest, stands.data());
            for (int c = 0; c < LATENT; ++c) rest[c] -= stands[c];
        }
    }
    return codes;
}

void CodecEncoder::Impl::encode(const float* pcm, int64_t n, std::vector<int32_t>& codes, int frames) {
    std::vector<float> inner = resample(pcm, n, inner_kernel, FROM, TO, inner_width, (int64_t) frames * (FRAME / FROM));
    std::fill(inner.begin() + (ptrdiff_t) ((n * TO + FROM - 1) / FROM), inner.end(), 0.f);
    const size_t books = quantizers.size();
    for (int done = 0; done < frames;) {
        const int from = std::max(done - LANE_PAST, 0), to = std::min(frames, from + LANE);
        const int whole = (to - from + BUCKET - 1) / BUCKET * BUCKET;   // LANE is no multiple of BUCKET
        const int rows = std::min(whole, LANE);
        std::vector<float> wave(inner.begin() + (ptrdiff_t) from * INNER_FRAME, inner.begin() + (ptrdiff_t) to * INNER_FRAME);
        wave.resize((size_t) rows * INNER_FRAME);
        const int64_t first = (int64_t) from * FRAME, count = std::min<int64_t>(n, (int64_t) to * FRAME) - first;
        const std::vector<float> heard = resample(pcm + first, count, teacher_kernel, 441, 160, teacher_width, (int64_t) LANE * FRAME / 441);
        const std::vector<int32_t> part = lane(wave, heard, rows);
        codes.insert(codes.end(), part.begin() + (ptrdiff_t) ((done - from) * books), part.begin() + (ptrdiff_t) ((to - from) * books));
        done = to;
    }
}

CodecEncoder::CodecEncoder(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
CodecEncoder::~CodecEncoder() = default;

std::unique_ptr<CodecEncoder> CodecEncoder::open(Bytes encoder, Bytes teacher, void* stream, std::string& err) {
    try {
        auto impl = std::make_unique<Impl>();
        impl->stream = static_cast<cudaStream_t>(stream);
        impl->open(encoder, teacher);
        return std::unique_ptr<CodecEncoder>(new CodecEncoder(std::move(impl)));
    } catch (const std::exception& e) {
        err = std::string("zonos3 codec encoder: ") + e.what();
        return nullptr;
    }
}

bool CodecEncoder::encode(const float* pcm, int64_t n, std::vector<int32_t>& codes, int& frames, std::string& err) {
    codes.clear();
    frames = 0;
    if (n <= 0) return true;
    try {
        const int64_t count = (n + FRAME - 1) / FRAME;
        if (count > INT32_MAX / (INNER_FRAME * CHANNELS)) throw std::runtime_error("the clip is too long");
        impl_->encode(pcm, n, codes, (int) count);
        frames = (int) count;
        return true;
    } catch (const std::exception& e) {
        codes.clear();
        err = std::string("zonos3 codec encoder: ") + e.what();
        return false;
    }
}

}  // namespace basalt::models::zonos3
