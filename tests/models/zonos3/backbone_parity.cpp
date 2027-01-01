// tests/models/zonos3/backbone_parity.cpp - the language model against the reference implementation's logits, and its own
// rows read one at a time against the same rows read together; prints the time of a step.
//
//   zonos3_backbone_parity <pack> <goldens>
//
// The goldens: int32 T and L, then ids int32 [T][3], then logits float [T][L], little-endian.
#include "basalt/platform/clock.hpp"
#include "models/zonos3/backbone.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using namespace basalt;

namespace {

struct Score {
    double worst = 1, mean = 0;
    int64_t same = 0, clear = 0, clear_same = 0, n = 0;
};

/// Cosine and top token per row and codebook (`part` logits); a token is clear when the reference leads by one logit in a
/// row of `ids` that speech is drawn from. No code is drawn while the text is read, and the model is not trained there.
Score compare(const std::vector<int32_t>& ids, const float* ref, const float* got, int64_t T, int64_t L, int64_t part) {
    Score s;
    for (int64_t at = 0; at < T * L; at += part, ++s.n) {
        const float *a = ref + at, *b = got + at;
        double ab = 0, aa = 0, bb = 0;
        for (int64_t i = 0; i < part; ++i) ab += (double) a[i] * b[i], aa += (double) a[i] * a[i], bb += (double) b[i] * b[i];
        const double c = ab / std::sqrt(aa * bb);
        s.worst = !(c >= s.worst) ? c : s.worst;   // a NaN stays
        s.mean += c;
        const int64_t top = std::max_element(a, a + part) - a, mine = std::max_element(b, b + part) - b;
        float second = -INFINITY;
        for (int64_t i = 0; i < part; ++i)
            if (i != top) second = std::max(second, a[i]);
        s.same += top == mine;
        const int64_t t = at / L;
        const bool drawn = t + 1 == T || ids[(size_t) (t + 1) * 3] < part - 2;
        if (!drawn || a[top] - second < 1.0f) continue;
        ++s.clear, s.clear_same += top == mine;
        if (top != mine)
            std::printf("  row %lld, codebook %lld: token %lld leads by %.2f, %lld is ahead by %.2f here, cosine %.5f\n", (long long) (at / L),
                        (long long) (at % L / part), (long long) top, a[top] - a[mine], (long long) mine, b[mine] - b[top], c);
    }
    s.mean /= (double) s.n;
    return s;
}

void print(const char* what, const Score& s) {
    std::printf("%-28s cosine min %.5f mean %.5f, top token %lld of %lld, where clear %lld of %lld\n", what, s.worst, s.mean,
                (long long) s.same, (long long) s.n, (long long) s.clear_same, (long long) s.clear);
}

double seconds(const std::chrono::steady_clock::time_point& from) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) return std::fprintf(stderr, "usage: zonos3_backbone_parity <pack> <goldens>\n"), 2;
    std::ifstream in(argv[2], std::ios::binary);
    int32_t head[2] = {};
    in.read((char*) head, sizeof(head));
    const int64_t T = head[0], L = head[1];
    std::vector<int32_t> ids((size_t) T * 3);
    std::vector<float> want((size_t) (T * L)), got(want.size()), single(want.size());
    in.read((char*) ids.data(), (std::streamsize) (ids.size() * 4));
    in.read((char*) want.data(), (std::streamsize) (want.size() * 4));
    if (!in) return std::fprintf(stderr, "could not read %s\n", argv[2]), 1;

    std::string err;
    core::ModelFile file;
    models::zonos3::Backbone model;
    models::zonos3::BackboneOptions options;
    options.count_experts = true;
    auto start = std::chrono::steady_clock::now();
    if (!file.open(argv[1], err) || !file.load_meta(err) || !file.register_gguf_view(err) || !model.load(file, options, err))
        return std::fprintf(stderr, "%s\n", err.c_str()), 1;
    std::printf("loaded in %.1f s: %lld experts on the card, %.1f GiB in RAM\n", seconds(start), (long long) model.experts_on_card(),
                (double) model.host_bytes() / (1ull << 30));
    if (model.logits() != L) return std::fprintf(stderr, "the goldens have %lld logits a row\n", (long long) L), 1;

    models::zonos3::RowBatch rows;
    rows.ids = ids.data();
    rows.T = T;
    for (int i = 0; i < 2; ++i) {   // the second read is timed: the first loads kernels
        model.reset();
        start = std::chrono::steady_clock::now();
        if (!model.forward(rows, got.data(), err, true)) return std::fprintf(stderr, "%s\n", err.c_str()), 1;
    }
    std::printf("%lld rows together in %.0f ms\n", (long long) T, seconds(start) * 1e3);
    model.reset();
    std::vector<double> ms;
    for (int64_t t = 0; t < T; ++t) {
        models::zonos3::RowBatch one;
        one.ids = ids.data() + t * 3;
        one.T = 1;
        start = std::chrono::steady_clock::now();
        if (!model.forward(one, single.data() + t * L, err)) return std::fprintf(stderr, "%s\n", err.c_str()), 1;
        ms.push_back(seconds(start) * 1e3);
    }
    std::sort(ms.begin(), ms.end());
    std::printf("one row: %.1f ms in the middle case, %.1f at the 95th percentile\n", ms[ms.size() / 2], ms[ms.size() * 95 / 100]);

    const int64_t part = L / 10;
    const Score together = compare(ids, want.data(), got.data(), T, L, part), alone = compare(ids, want.data(), single.data(), T, L, part);
    print("together, reference", together);
    print("one at a time, reference", alone);
    print("one at a time, together", compare(ids, got.data(), single.data(), T, L, part));
    const bool ok = together.worst > 0.97 && alone.worst > 0.97 && together.clear == together.clear_same && alone.clear == alone.clear_same;
    std::printf("%s\n", ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
}
