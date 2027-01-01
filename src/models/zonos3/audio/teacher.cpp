// src/models/zonos3/audio/teacher.cpp - see teacher.hpp.
#include "teacher.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numbers>
#include <stdexcept>

namespace basalt::models::zonos3::audio {

namespace {

constexpr int WINDOW = 400, HOP = 160, FFT = 512, BINS = FFT / 2 + 1, MELS = 80, PAIR = 2;
constexpr int HEADS = TEACHER_WIDTH / 64, TAPS = 31, LEFT = 64, RIGHT = 8;
constexpr float EPS = 1e-5f;

std::vector<double> doubles(const Tensor& t, size_t count) {
    size_t n = 1;
    for (int64_t d : t.shape) n *= (size_t) d;
    if (t.type != Stored::F64 || n != count) throw std::runtime_error(t.name + ": expected " + std::to_string(count) + " F64 values");
    std::vector<double> out(count);
    std::memcpy(out.data(), t.data, count * sizeof(double));
    return out;
}

/// The teacher's layers over n rows, the weights of one of them on the card at a time.
class Teacher {
public:
    Teacher(const Tensors& t, int n, cudaStream_t s) : t_(t), s_(s), n_(n), store_(s) {
        x = store_.take<float>((size_t) n * TEACHER_WIDTH);
        a_ = store_.take<float>((size_t) n * 4 * TEACHER_WIDTH);
        b_ = store_.take<float>((size_t) n * 4 * TEACHER_WIDTH);
        half_ = store_.upload(std::vector<float>(TEACHER_WIDTH, 0.5f));
        none_ = store_.upload(std::vector<float>((size_t) TEACHER_WIDTH * (TAPS - 1)));
    }

    float* x = nullptr;

    void project(const std::vector<float>& features) {
        Store w(s_);
        const std::string p = "feature_projection.";
        const float* in = w.upload(features);
        launch_layer_norm(in, w.vector(t_.at(p + "layer_norm.weight"), PAIR * MELS), w.vector(t_.at(p + "layer_norm.bias"), PAIR * MELS), a_,
                          n_, PAIR * MELS, EPS, s_);
        dense(w, p + "projection", a_, PAIR * MELS, x, TEACHER_WIDTH);
    }

    void layer(const std::string& p) {
        Store w(s_);
        feed(w, p + "ffn1");
        attend(w, p);
        convolve(w, p + "conv_module.");
        feed(w, p + "ffn2");
        norm(w, p + "final_layer_norm", x, b_);
        check(cudaMemcpyAsync(x, b_, (size_t) n_ * TEACHER_WIDTH * sizeof(float), cudaMemcpyDeviceToDevice, s_), "a copy");
    }

private:
    void norm(Store& w, const std::string& p, const float* from, float* to) {
        launch_layer_norm(from, w.vector(t_.at(p + ".weight"), TEACHER_WIDTH), w.vector(t_.at(p + ".bias"), TEACHER_WIDTH), to, n_,
                          TEACHER_WIDTH, EPS, s_);
    }
    void dense(Store& w, const std::string& p, const float* from, int in, float* to, int out, bool bias = true) {
        launch_linear(w.matrix(t_.at(p + ".weight"), out, in, Hold::Half), from, in, bias ? w.vector(t_.at(p + ".bias"), out) : nullptr, to,
                      n_, s_);
    }
    void feed(Store& w, const std::string& p) {
        norm(w, p + "_layer_norm", x, a_);
        dense(w, p + ".intermediate_dense", a_, TEACHER_WIDTH, b_, 4 * TEACHER_WIDTH);
        launch_silu(b_, (size_t) n_ * 4 * TEACHER_WIDTH, s_);
        dense(w, p + ".output_dense", b_, 4 * TEACHER_WIDTH, a_, TEACHER_WIDTH);
        launch_add(x, a_, half_, n_, TEACHER_WIDTH, s_);
    }
    void attend(Store& w, const std::string& p) {
        norm(w, p + "self_attn_layer_norm", x, a_);
        const std::string at = p + "self_attn.";
        launch_linear(w.matrix(t_.at(at + "query_key_value_weight"), 3 * TEACHER_WIDTH, TEACHER_WIDTH, Hold::Half), a_, TEACHER_WIDTH,
                      w.vector(t_.at(at + "query_key_value_bias"), 3 * TEACHER_WIDTH), b_, n_, s_);
        const float* places = w.vector(t_.at(at + "distance_embedding.weight"), (size_t) (LEFT + RIGHT + 1) * 64);
        launch_relative_attention(b_, places, a_, n_, HEADS, LEFT, RIGHT, s_);
        dense(w, at + "linear_out", a_, TEACHER_WIDTH, b_, TEACHER_WIDTH);
        launch_add(x, b_, nullptr, n_, TEACHER_WIDTH, s_);
    }
    void convolve(Store& w, const std::string& p) {
        norm(w, p + "layer_norm", x, a_);
        dense(w, p + "pointwise_conv1", a_, TEACHER_WIDTH, b_, 2 * TEACHER_WIDTH, false);
        launch_glu(b_, a_, n_, TEACHER_WIDTH, s_);
        launch_depthwise(a_, none_, w.vector(t_.at(p + "depthwise_conv.weight"), (size_t) TEACHER_WIDTH * TAPS), none_, b_, n_,
                         TEACHER_WIDTH, TAPS, s_);
        norm(w, p + "depthwise_layer_norm", b_, a_);
        launch_silu(a_, (size_t) n_ * TEACHER_WIDTH, s_);
        dense(w, p + "pointwise_conv2", a_, TEACHER_WIDTH, b_, TEACHER_WIDTH, false);
        launch_add(x, b_, nullptr, n_, TEACHER_WIDTH, s_);
    }

    const Tensors& t_;
    cudaStream_t s_;
    int n_;
    Store store_;
    float *a_, *b_;
    const float *half_, *none_;   // none_: zeros, for a filter's past and for a bias that is not there
};

}  // namespace

// In double but for the spectrum and the logarithm, which the reference rounds to fp32.
std::vector<float> filterbank(const Tensors& t, const std::vector<float>& wave) {
    const std::vector<double> window = doubles(t.at("fbank.window"), WINDOW), mel = doubles(t.at("fbank.mel_filters"), (size_t) BINS * MELS);
    if (wave.size() < WINDOW + HOP) throw std::runtime_error("too little sound for the filterbank");
    const int rows = (int) ((wave.size() - WINDOW) / HOP + 1) / PAIR * PAIR;
    std::vector<double> wheel(FFT), basis((size_t) WINDOW * 2 * BINS);
    for (int i = 0; i < FFT; ++i) wheel[i] = std::cos(2 * std::numbers::pi * i / FFT);
    for (int i = 0; i < WINDOW; ++i)
        for (int k = 0; k < BINS; ++k) {
            basis[(size_t) i * 2 * BINS + k] = window[i] * wheel[i * k % FFT];
            basis[(size_t) i * 2 * BINS + BINS + k] = window[i] * wheel[(i * k + FFT / 4) % FFT];
        }
    std::vector<float> out((size_t) rows * MELS);
    std::vector<double> in(WINDOW), bins(2 * BINS);
    for (int r = 0; r < rows; ++r) {
        double mean = 0;
        for (int i = 0; i < WINDOW; ++i) mean += in[i] = (double) wave[(size_t) r * HOP + i] * 32768;
        mean /= WINDOW;
        for (double& v : in) v -= mean;
        for (int i = WINDOW - 1; i > 0; --i) in[i] -= 0.97 * in[i - 1];
        in[0] *= 1 - 0.97;
        std::fill(bins.begin(), bins.end(), 0.0);
        for (int i = 0; i < WINDOW; ++i) {
            const double v = in[i], *from = basis.data() + (size_t) i * 2 * BINS;
            for (int k = 0; k < 2 * BINS; ++k) bins[k] += v * from[k];
        }
        double sums[MELS] = {};
        for (int k = 0; k < BINS; ++k) {
            const double re = (float) bins[k], im = (float) bins[BINS + k], power = re * re + im * im;
            for (int m = 0; m < MELS; ++m) sums[m] += power * mel[(size_t) k * MELS + m];
        }
        for (int m = 0; m < MELS; ++m) out[(size_t) r * MELS + m] = (float) std::log(std::max(sums[m], 1.192092955078125e-07));
    }
    for (int m = 0; m < MELS; ++m) {
        double mean = 0, square = 0;
        for (int r = 0; r < rows; ++r) mean += out[(size_t) r * MELS + m];
        mean /= rows;
        for (int r = 0; r < rows; ++r) square += (out[(size_t) r * MELS + m] - mean) * (out[(size_t) r * MELS + m] - mean);
        const double scale = 1 / std::sqrt(square / (rows - 1) + 1e-7);
        for (int r = 0; r < rows; ++r) out[(size_t) r * MELS + m] = (float) ((out[(size_t) r * MELS + m] - mean) * scale);
    }
    return out;
}

std::vector<float> teacher_features(const Tensors& t, const std::vector<float>& wave, int frames, cudaStream_t s) {
    const std::vector<float> features = filterbank(t, wave);
    const int n = (int) (features.size() / (PAIR * MELS));
    if (n > RELATIVE_ROWS) throw std::runtime_error("too much sound for the teacher at once");
    std::vector<float> states((size_t) n * TEACHER_WIDTH);
    {
        Teacher teacher(t, n, s);
        teacher.project(features);
        for (int l = 0;; ++l) {
            const std::string p = "encoder.layers." + std::to_string(l) + ".";
            if (!t.has(p + "ffn1_layer_norm.weight")) break;
            teacher.layer(p);
        }
        check(cudaMemcpyAsync(states.data(), teacher.x, states.size() * sizeof(float), cudaMemcpyDeviceToHost, s), "the states' download");
        finish(s);
    }
    // a frame's edges fall between states: those count for the part that is inside
    std::vector<double> sums((size_t) (n + 1) * TEACHER_WIDTH);
    for (int i = 0; i < n; ++i)
        for (int c = 0; c < TEACHER_WIDTH; ++c)
            sums[(size_t) (i + 1) * TEACHER_WIDTH + c] = sums[(size_t) i * TEACHER_WIDTH + c] + states[(size_t) i * TEACHER_WIDTH + c];
    std::vector<float> out((size_t) frames * TEACHER_WIDTH);
    const double ratio = (double) n / frames;
    const auto upto = [&](double edge, int c) {
        const int i = (int) edge;
        return sums[(size_t) i * TEACHER_WIDTH + c] + states[(size_t) std::min(i, n - 1) * TEACHER_WIDTH + c] * (edge - i);
    };
    for (int f = 0; f < frames; ++f) {
        const double low = std::max((f - 0.5) * ratio, 0.0), high = std::min((f + 1.5) * ratio, (double) n);
        for (int c = 0; c < TEACHER_WIDTH; ++c) out[(size_t) f * TEACHER_WIDTH + c] = (float) ((upto(high, c) - upto(low, c)) / (high - low));
    }
    return out;
}

}  // namespace basalt::models::zonos3::audio
