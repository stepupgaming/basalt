// src/models/zonos3/audio/waveform.hpp - the host's half of the codec: overlapped frames to samples, as a stream; and the
// resampling kernel of the wave encoder.
#pragma once

#include <cstdint>
#include <vector>

namespace basalt::models::zonos3::audio {

/// Summed in a fixed order, so a sample's bits depend only on its inputs.
float dot(const float* a, const float* b, int n);

/// A windowed-sinc kernel [to][2 * width + from] from rate `from` to rate `to` (divided by their common factor).
std::vector<float> sinc_kernel(int from, int to, double lobes, double rolloff, int& width);

/// `blocks` x `to` samples of the clip through such a kernel, silence standing on both sides of it.
std::vector<float> resample(const float* pcm, int64_t n, const std::vector<float>& kernel, int from, int to, int width, int64_t blocks);

/// A signal that is appended at the end and dropped at the front; index 0 is its first sample ever.
class Signal {
public:
    void clear() { at_ = 0; v_.clear(); }
    int64_t size() const { return at_ + (int64_t) v_.size(); }
    /// Zeros up to `size` samples.
    void grow(int64_t size) { if (size > this->size()) v_.resize((size_t) (size - at_)); }
    void push(float v) { v_.push_back(v); }
    float* from(int64_t i) { return v_.data() + (i - at_); }
    /// Forgets the samples before `i`.
    void drop(int64_t i);

private:
    int64_t at_ = 0;
    std::vector<float> v_;
};

/// Windowed frames of each branch, overlapped and divided by the summed squared window, mixed by one FIR filter a
/// branch, then resampled.
class Synthesis {
public:
    struct Setup {
        int hop = 0;
        std::vector<std::vector<float>> windows;   ///< a branch each; its length is the branch's frame length
        std::vector<float> mixer;                  ///< [branches][taps], taps odd
        std::vector<float> kernel;                 ///< [to][2 * width + from]
        int from = 1, to = 1, width = 0;
    };
    explicit Synthesis(Setup setup);
    void reset();
    /// `frames[b]` holds n rows of the branch's frame length; the samples they make final go to `pcm`.
    void push(const std::vector<const float*>& frames, int n, std::vector<float>& pcm);
    void flush(std::vector<float>& pcm);

private:
    void advance(int64_t ready, bool last, std::vector<float>& pcm);

    Setup setup_;
    int taps_ = 0;
    int64_t frames_ = 0, mixed_ = 0, block_ = 0;
    std::vector<Signal> sums_, squares_, lines_;   ///< overlapped frames and windows, and the finished branches
    Signal mix_;
};

}  // namespace basalt::models::zonos3::audio
