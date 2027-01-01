// src/models/zonos3/audio/waveform.cpp - see waveform.hpp.
#include "waveform.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <utility>

namespace basalt::models::zonos3::audio {

float dot(const float* a, const float* b, int n) {
    constexpr int LANES = 16;
    float sum[LANES] = {};
    int i = 0;
    for (; i + LANES <= n; i += LANES)
        for (int j = 0; j < LANES; ++j) sum[j] += a[i + j] * b[i + j];
    float total = 0.f;
    for (; i < n; ++i) total += a[i] * b[i];
    for (float v : sum) total += v;
    return total;
}

std::vector<float> sinc_kernel(int from, int to, double lobes, double rolloff, int& width) {
    const double base = std::min(from, to) * rolloff;
    width = (int) std::ceil(lobes * from / base);
    const int taps = 2 * width + from;
    std::vector<float> out((size_t) to * taps);
    for (int j = 0; j < to; ++j)
        for (int k = 0; k < taps; ++k) {
            // the phase is rounded to fp32, as the reference has it
            const double x = ((double) (-(float) j / (float) to) + (double) (k - width) / from) * base;
            const double t = std::clamp(x, -lobes, lobes), window = std::cos(t * std::numbers::pi / lobes / 2);
            const double p = t * std::numbers::pi;
            out[(size_t) j * taps + k] = (float) ((p == 0 ? 1.0 : std::sin(p) / p) * window * window * base / from);
        }
    return out;
}

std::vector<float> resample(const float* pcm, int64_t n, const std::vector<float>& kernel, int from, int to, int width, int64_t blocks) {
    const int span = 2 * width + from;
    std::vector<float> in((size_t) (std::max(blocks * from, n) + span)), out((size_t) (blocks * to));
    std::copy(pcm, pcm + n, in.begin() + width);
    for (int64_t b = 0; b < blocks; ++b)
        for (int j = 0; j < to; ++j) out[(size_t) (b * to + j)] = dot(kernel.data() + (size_t) j * span, in.data() + b * from, span);
    return out;
}

void Signal::drop(int64_t i) {
    const int64_t n = std::min(i, size()) - at_;
    if (n <= 0) return;
    v_.erase(v_.begin(), v_.begin() + (ptrdiff_t) n);
    at_ += n;
}

Synthesis::Synthesis(Setup setup)
    : setup_(std::move(setup)), taps_((int) (setup_.mixer.size() / setup_.windows.size())), sums_(setup_.windows.size()),
      squares_(setup_.windows.size()), lines_(setup_.windows.size()) {
    reset();
}

// The lines begin with the half filter and the mix with the half kernel of silence that stand before a clip.
void Synthesis::reset() {
    frames_ = mixed_ = block_ = 0;
    for (auto* group : {&sums_, &squares_, &lines_})
        for (Signal& s : *group) s.clear();
    for (Signal& s : lines_) s.grow(taps_ / 2);
    mix_.clear();
    mix_.grow(setup_.width);
}

void Synthesis::push(const std::vector<const float*>& frames, int n, std::vector<float>& pcm) {
    for (size_t b = 0; b < frames.size(); ++b) {
        const std::vector<float>& window = setup_.windows[b];
        const int length = (int) window.size();
        for (int f = 0; f < n; ++f) {
            const int64_t at = (frames_ + f) * setup_.hop;
            const float* from = frames[b] + (size_t) f * length;
            sums_[b].grow(at + length);
            squares_[b].grow(at + length);
            float *sum = sums_[b].from(at), *square = squares_[b].from(at);
            for (int i = 0; i < length; ++i) {
                sum[i] += from[i];
                square[i] += window[i] * window[i];
            }
        }
    }
    frames_ += n;
    advance(frames_ * setup_.hop, false, pcm);
}

void Synthesis::flush(std::vector<float>& pcm) {
    if (frames_ > 0) advance(frames_ * setup_.hop, true, pcm);
    reset();
}

// A branch's sample i stands half a frame into its overlapped frames, so a stream holds the last half frame back.
void Synthesis::advance(int64_t ready, bool last, std::vector<float>& pcm) {
    const int side = taps_ / 2;
    int64_t filled = INT64_MAX;
    for (size_t b = 0; b < lines_.size(); ++b) {
        const int half = (int) setup_.windows[b].size() / 2;
        const int64_t end = last ? ready + half : ready;
        for (int64_t p = lines_[b].size() - side + half; p < end; ++p) lines_[b].push(*sums_[b].from(p) / *squares_[b].from(p));
        sums_[b].drop(end);
        squares_[b].drop(end);
        if (last) lines_[b].grow(lines_[b].size() + side);
        filled = std::min(filled, lines_[b].size());
    }
    for (; mixed_ + taps_ <= filled; ++mixed_) {
        float v = 0.f;
        for (size_t b = 0; b < lines_.size(); ++b) v += dot(setup_.mixer.data() + b * taps_, lines_[b].from(mixed_), taps_);
        mix_.push(v);
    }
    for (Signal& s : lines_) s.drop(mixed_);

    const int span = 2 * setup_.width + setup_.from;
    int64_t keep = INT64_MAX;
    if (last) {
        keep = (mixed_ * setup_.to + setup_.from - 1) / setup_.from;
        mix_.grow(mix_.size() + setup_.width + setup_.from);
    }
    for (; block_ * setup_.from + span <= mix_.size(); ++block_)
        for (int j = 0; j < setup_.to && block_ * setup_.to + j < keep; ++j)
            pcm.push_back(dot(setup_.kernel.data() + (size_t) j * span, mix_.from(block_ * setup_.from), span));
    mix_.drop(block_ * setup_.from);
}

}  // namespace basalt::models::zonos3::audio
