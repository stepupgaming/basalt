// tests/models/zonos3/audio/kernel_parity.cpp - the device kernels of the ZONOS3 audio parts against plain double
// loops, and the promise that a row's bits do not depend on the call it is computed in.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "models/zonos3/audio/store.hpp"

using namespace basalt;
using namespace basalt::models::zonos3::audio;

namespace {

int failures = 0;
cudaStream_t stream = nullptr;

void expect(bool ok, const char* what) {
    if (!ok) ++failures;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
}

using Values = std::vector<float>;
using Reference = std::vector<double>;

Values noise(size_t n, float scale = 1.f) {
    static std::mt19937 gen(7);
    std::normal_distribution<float> d(0.f, scale);
    Values v(n);
    for (float& x : v) x = d(gen);
    return v;
}

template <class T>
std::vector<T> host(const T* p, size_t n) {
    std::vector<T> v(n);
    finish(stream);
    check(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "a download");
    return v;
}

template <class T>
T* device(Store& s, const std::vector<T>& v) {
    T* p = s.take<T>(v.size());
    check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "an upload");
    return p;
}

// the largest error, as a part of the reference's rms
void near(const char* what, const Values& got, const Reference& want, double gate) {
    double square = 0, worst = 0;
    bool whole = got.size() == want.size();
    for (size_t i = 0; whole && i < got.size(); ++i) {
        square += want[i] * want[i];
        const double e = std::fabs(got[i] - want[i]);
        if (!(e <= worst)) worst = e;
    }
    const double part = worst / std::sqrt(square / want.size());
    char line[160];
    std::snprintf(line, sizeof line, "%-34s max error %.2e, of the rms %.2e (gate %.0e)", what, worst, part, gate);
    expect(whole && part <= gate, line);
}

bool same(const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * sizeof(float)) == 0; }

void test_linear() {
    constexpr int ROWS = 150, COLS = 608, N = 41;
    const Values w = noise((size_t) ROWS * COLS, 0.1f), bias = noise(ROWS);
    for (const Num type : {Num::F32, Num::F16, Num::BF16, Num::Q8}) {
        Store s(stream);
        Matrix m{type, nullptr, nullptr, ROWS, COLS};
        Values held = w;
        std::vector<uint16_t> bits(w.size());
        if (type == Num::F32) {
            m.data = device(s, w);
        } else if (type != Num::Q8) {
            for (size_t i = 0; i < w.size(); ++i) {
                bits[i] = type == Num::F16 ? kernels::f16_from_f32(w[i]) : kernels::bf16_from_f32(w[i]);
                held[i] = type == Num::F16 ? kernels::f32_from_f16(bits[i]) : kernels::f32_from_bf16(bits[i]);
            }
            m.data = device(s, bits);
        } else {
            auto* codes = s.take<int8_t>(w.size());
            auto* scale = s.take<uint16_t>(w.size() / 32);
            launch_quantize(Num::F32, device(s, w), codes, scale, w.size() / 32, stream);
            const auto c = host(codes, w.size());
            const auto d = host(scale, w.size() / 32);
            double worst = 0;
            for (size_t i = 0; i < w.size(); ++i) {
                const float step = kernels::f32_from_f16(d[i / 32]);
                held[i] = c[i] * step;
                worst = std::max(worst, std::fabs((double) held[i] - w[i]) / step);
            }
            expect(worst <= 0.57, "quantize: within a half step, and the scale's own rounding at the top code");
            m.data = codes;
            m.scale = scale;
        }
        for (const int used : {COLS, 414}) {
            const Values x = noise((size_t) N * used);
            const float *dx = device(s, x), *db = device(s, bias);
            auto* y = s.take<float>((size_t) N * ROWS);
            launch_linear(m, dx, used, db, y, N, stream);
            const Values got = host(y, (size_t) N * ROWS);
            Reference want(got.size());
            for (int t = 0; t < N; ++t)
                for (int r = 0; r < ROWS; ++r) {
                    double v = bias[r];
                    for (int c = 0; c < used; ++c) v += (double) x[(size_t) t * used + c] * held[(size_t) r * COLS + c];
                    want[(size_t) t * ROWS + r] = v;
                }
            static const char* names[] = {"linear F32", "linear F16", "linear BF16", "linear Q8"};
            near(names[(int) type], got, want, 2e-6);
            bool equal = true;
            for (const int n : {1, 7, 19}) {
                launch_linear(m, dx + (size_t) 5 * used, used, db, y, n, stream);
                equal = equal && same(host(y, (size_t) n * ROWS).data(), got.data() + 5 * ROWS, (size_t) n * ROWS);
            }
            expect(equal, "  the same bits at another place of a narrower call");
        }
    }
}

void test_norms() {
    constexpr int N = 9, WIDTH = 200, HEADS = 3, DIM = 64;
    Store s(stream);
    const Values x = noise((size_t) N * WIDTH, 3.f), w = noise(WIDTH), b = noise(WIDTH);
    auto* y = s.take<float>(x.size());
    for (const bool center : {true, false}) {
        if (center) launch_layer_norm(device(s, x), device(s, w), device(s, b), y, N, WIDTH, 1e-5f, stream);
        else launch_rms_norm(device(s, x), device(s, w), y, N, WIDTH, 1e-5f, stream);
        Reference want(x.size());
        for (int t = 0; t < N; ++t) {
            const float* row = x.data() + (size_t) t * WIDTH;
            double mean = 0, square = 0;
            for (int c = 0; center && c < WIDTH; ++c) mean += row[c];
            mean /= WIDTH;
            for (int c = 0; c < WIDTH; ++c) square += (row[c] - mean) * (row[c] - mean);
            for (int c = 0; c < WIDTH; ++c)
                want[(size_t) t * WIDTH + c] = (row[c] - mean) / std::sqrt(square / WIDTH + (double) 1e-5f) * w[c] + (center ? b[c] : 0);
        }
        near(center ? "layer norm" : "rms norm", host(y, x.size()), want, 2e-6);
    }
    const Values g = noise((size_t) N * 3 * HEADS * DIM, 2.f), scale{1.5f, 0.25f, 3.f};
    float* d = device(s, g);
    launch_head_norm(d, device(s, scale), N, HEADS, DIM, 1e-6f, stream);
    Reference want(g.begin(), g.end());
    for (int t = 0; t < N; ++t)
        for (int h = 0; h < 2 * HEADS; ++h) {
            double* row = want.data() + ((size_t) t * 3 * HEADS + h) * DIM;
            double square = 0;
            for (int c = 0; c < DIM; ++c) square += row[c] * row[c];
            for (int c = 0; c < DIM; ++c) row[c] *= (h < HEADS ? scale[h] : 1.f) / std::sqrt(square / DIM + (double) 1e-6f);
        }
    near("head norm", host(d, g.size()), want, 2e-6);
}

// q, k and v through the rings, a clip at once and in pieces that wrap the rings
void test_attention(int dim, int heads, int context, int lookahead) {
    constexpr int N = 150;
    const int width = heads * dim;
    Store s(stream);
    const Values g = noise((size_t) N * 3 * width);
    const float* d = device(s, g);
    Rings r{s.take<uint16_t>((size_t) N * width), s.take<uint16_t>((size_t) N * width), s.take<uint16_t>((size_t) N * width), N, N};
    auto* rope = s.take<float2>((size_t) N * dim / 2);
    auto* out = s.take<float>((size_t) N * width);
    launch_rope(rope, 0, N, dim, stream);
    launch_split(d, rope, r, 0, N, width, dim, stream);
    launch_attention(r, out, 0, N, N, heads, dim, context, lookahead, stream);
    const Values got = host(out, (size_t) N * width);

    const auto half = [](double v) { return (double) kernels::f32_from_f16(kernels::f16_from_f32((float) v)); };
    Reference want(got.size()), q((size_t) N * width), k(q.size()), v(q.size());
    for (int t = 0; t < N; ++t)
        for (int c = 0; c < width; c += 2) {
            const double a = t * std::pow(10000.0, -(double) (c % dim) / dim), co = std::cos(a), si = std::sin(a);
            const float* row = g.data() + (size_t) t * 3 * width;
            const size_t at = (size_t) t * width + c;
            q[at] = half(row[c] * co - row[c + 1] * si);
            q[at + 1] = half(row[c] * si + row[c + 1] * co);
            k[at] = half(row[width + c] * co - row[width + c + 1] * si);
            k[at + 1] = half(row[width + c] * si + row[width + c + 1] * co);
            v[at] = half(row[2 * width + c]);
            v[at + 1] = half(row[2 * width + c + 1]);
        }
    for (int t = 0; t < N; ++t)
        for (int h = 0; h < heads; ++h) {
            double total = 0;
            for (int p = std::max(0, t - context + 1); p <= std::min(N - 1, t + lookahead); ++p) {
                double score = 0;
                for (int c = h * dim; c < (h + 1) * dim; ++c) score += q[(size_t) t * width + c] * k[(size_t) p * width + c];
                const double e = std::exp(score / std::sqrt((double) dim));
                total += e;
                for (int c = h * dim; c < (h + 1) * dim; ++c) want[(size_t) t * width + c] += e * v[(size_t) p * width + c];
            }
            for (int c = h * dim; c < (h + 1) * dim; ++c) want[(size_t) t * width + c] /= total;
        }
    char line[80];
    std::snprintf(line, sizeof line, "attention %dx%d -%d +%d", heads, dim, context, lookahead);
    near(line, got, want, 2e-3);   // a rounding of fp16 that falls the other way is most of this
    if (lookahead) return;
    bool equal = true;
    for (const int piece : {1, 5, 16, 37}) {
        r.q_cap = piece;
        r.cap = std::min(context - 1 + piece, N);
        for (int at = 0; at < N; at += piece) {
            const int n = std::min(piece, N - at);
            launch_rope(rope, at, n, dim, stream);
            launch_split(d + (size_t) at * 3 * width, rope, r, at, n, width, dim, stream);
            launch_attention(r, out + (size_t) at * width, at, n, at + n, heads, dim, context, 0, stream);
        }
        equal = equal && same(host(out, got.size()).data(), got.data(), got.size());
    }
    expect(equal, "  the same bits in pieces of 1, 5, 16 and 37");
}

void test_elements() {
    constexpr int N = 11, WIDTH = 70, TAPS = 7, M = 2;
    const size_t count = (size_t) N * WIDTH;
    Store s(stream);
    const Values x = noise(count, 2.f), g = noise(2 * count, 2.f), scale = noise(WIDTH), bias = noise(WIDTH),
                 w = noise((size_t) WIDTH * TAPS), past = noise((size_t) WIDTH * (TAPS - 1));
    Reference want(count);
    float* d = device(s, x);
    launch_gelu(d, count, stream);
    for (size_t i = 0; i < count; ++i) want[i] = 0.5 * x[i] * std::erfc(-x[i] / std::sqrt(2.0));
    near("gelu", host(d, count), want, 1e-6);

    auto* y = s.take<float>(count);
    launch_gate(device(s, g), y, N, WIDTH, stream);
    for (size_t i = 0; i < count; ++i) {
        const size_t row = i / WIDTH * 2 * WIDTH, c = i % WIDTH;
        want[i] = (double) g[row + c] * g[row + WIDTH + c] / (1 + std::exp(-(double) g[row + WIDTH + c]));
    }
    near("gate", host(y, count), want, 2e-6);

    const Values more = noise(count);
    d = device(s, x);
    launch_add(d, device(s, more), device(s, scale), N, WIDTH, stream);
    for (size_t i = 0; i < count; ++i) want[i] = x[i] + (double) more[i] * scale[i % WIDTH];
    near("add", host(d, count), want, 1e-6);

    launch_depthwise(device(s, x), device(s, past), device(s, w), device(s, bias), y, N, WIDTH, TAPS, stream);
    for (int t = 0; t < N; ++t)
        for (int c = 0; c < WIDTH; ++c) {
            double v = bias[c];
            for (int j = 0; j < TAPS; ++j) {
                const int from = t - TAPS + 1 + j;
                v += (double) w[(size_t) c * TAPS + j] * (from < 0 ? past[(size_t) (from + TAPS - 1) * WIDTH + c] : x[(size_t) from * WIDTH + c]);
            }
            want[(size_t) t * WIDTH + c] = v;
        }
    near("depthwise", host(y, count), want, 2e-6);

    const Values rows = noise((size_t) N * M * WIDTH);
    auto *wide = s.take<float>(rows.size()), *narrow = s.take<float>(rows.size());
    launch_merge(device(s, rows), wide, N, WIDTH, M, stream);
    launch_unmerge(wide, narrow, N, WIDTH, M, stream);
    const Values merged = host(wide, rows.size());
    bool right = same(host(narrow, rows.size()).data(), rows.data(), rows.size());
    for (int t = 0; t < N; ++t)
        for (int c = 0; c < WIDTH; ++c)
            for (int j = 0; j < M; ++j)
                right = right && merged[((size_t) t * WIDTH + c) * M + j] == rows[((size_t) t * M + j) * WIDTH + c];
    expect(right, "merge, and unmerge back");

    d = device(s, x);
    launch_polar(d, N, WIDTH / 2, 1.5f, stream);
    for (int t = 0; t < N; ++t)
        for (int k = 0; k < WIDTH / 2; ++k) {
            const size_t at = (size_t) t * WIDTH + k;
            const double a = std::exp(std::min((double) x[at], 1.5)), p = x[at + WIDTH / 2];
            want[at] = a * std::cos(p);
            want[at + WIDTH / 2] = a * std::sin(p);
        }
    near("polar", host(d, count), want, 2e-6);
}

}  // namespace

namespace {

void test_taps(int taps, int dilation, int stride, bool snake) {
    constexpr int WIDTH = 6, ROWS = 90;
    const int n = ROWS / stride;
    const Values x = noise((size_t) ROWS * WIDTH);
    Values alpha = noise(WIDTH);
    Reference want((size_t) n * WIDTH * taps);
    for (int t = 0; t < n; ++t)
        for (int c = 0; c < WIDTH; ++c)
            for (int j = 0; j < taps; ++j) {
                const int from = t * stride + stride - 1 - (taps - 1 - j) * dilation;
                double v = from < 0 ? 0 : x[(size_t) from * WIDTH + c];
                if (snake) v += std::pow(std::sin(alpha[c] * v), 2) / (alpha[c] + 1e-9);
                want[((size_t) t * WIDTH + c) * taps + j] = v;
            }
    Store s(stream);
    const float *in = device(s, x), *a = snake ? device(s, alpha) : nullptr;
    float* out = s.take<float>(want.size());
    const int first = n / 3;
    launch_taps(in, a, out, 0, first, WIDTH, taps, dilation, stride, stream);
    launch_taps(in, a, out + (size_t) first * WIDTH * taps, first, n - first, WIDTH, taps, dilation, stride, stream);
    near(snake ? "taps behind a snake" : "taps", host(out, want.size()), want, 1e-5);
}

void test_gates() {
    constexpr int WIDTH = 96, ROWS = 37;
    const Values g = noise((size_t) ROWS * 2 * WIDTH, 3.f);
    Reference glu((size_t) ROWS * WIDTH), silu(g.size());
    for (int t = 0; t < ROWS; ++t)
        for (int c = 0; c < WIDTH; ++c)
            glu[(size_t) t * WIDTH + c] = g[(size_t) t * 2 * WIDTH + c] / (1 + std::exp(-(double) g[(size_t) t * 2 * WIDTH + WIDTH + c]));
    for (size_t i = 0; i < g.size(); ++i) silu[i] = g[i] / (1 + std::exp(-(double) g[i]));
    Store s(stream);
    float *in = device(s, g), *out = s.take<float>(glu.size());
    launch_glu(in, out, ROWS, WIDTH, stream);
    near("gated linear unit", host(out, glu.size()), glu, 1e-5);
    launch_silu(in, g.size(), stream);
    near("sigmoid linear unit", host(in, g.size()), silu, 1e-5);
}

void test_relative_attention(int n) {
    constexpr int HEADS = 2, DIM = 64, WIDTH = HEADS * DIM, LEFT = 5, RIGHT = 2;
    const Values g = noise((size_t) n * 3 * WIDTH, 0.7f), places = noise((size_t) (LEFT + RIGHT + 1) * DIM, 0.5f);
    Reference want((size_t) n * WIDTH);
    const auto at = [&](int t, int part, int h, int c) { return (double) g[((size_t) t * 3 + part) * WIDTH + h * DIM + c]; };
    std::vector<double> score((size_t) n);
    for (int h = 0; h < HEADS; ++h)
        for (int t = 0; t < n; ++t) {
            double total = 0;
            for (int k = 0; k < n; ++k) {
                const int place = std::clamp(k - t, -LEFT, RIGHT) + LEFT;
                double v = 0;
                for (int c = 0; c < DIM; ++c) v += at(t, 0, h, c) * (at(k, 1, h, c) + places[(size_t) place * DIM + c]);
                total += score[k] = std::exp(v / 8);
            }
            for (int k = 0; k < n; ++k)
                for (int c = 0; c < DIM; ++c) want[(size_t) t * WIDTH + h * DIM + c] += score[k] / total * at(k, 2, h, c);
        }
    Store s(stream);
    float* out = s.take<float>(want.size());
    launch_relative_attention(device(s, g), device(s, places), out, n, HEADS, LEFT, RIGHT, stream);
    near("relative attention", host(out, want.size()), want, 1e-4);
}

}  // namespace

int main() {
    try {
        check(cudaStreamCreate(&stream), "a stream");
        test_linear();
        test_norms();
        test_attention(64, 3, 1000, 1000);
        test_attention(128, 2, 1000, 1000);
        test_attention(64, 3, 40, 4);
        test_attention(64, 3, 40, 0);
        test_attention(64, 2, 33, 0);
        test_elements();
        test_taps(7, 9, 1, true);
        test_taps(8, 1, 4, true);
        test_taps(8, 1, 1, false);
        test_gates();
        test_relative_attention(7);
        test_relative_attention(301);
    } catch (const std::exception& e) {
        expect(false, e.what());
    }
    std::printf("%d failed\n", failures);
    return failures ? 1 : 0;
}
