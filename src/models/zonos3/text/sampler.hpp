// src/models/zonos3/text/sampler.hpp - samples ZONOS 3's ten audio codes from a row's soft-capped logits on the host.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "prompt.hpp"

namespace basalt::models::zonos3 {

struct Sampling {
    float temperature = 0.75f;         ///< <= 0: the largest logit (the lowest id on a tie)
    int top_k = 80;                    ///< 0 = no limit; never more than kMaxCandidates
    float top_p = 0.69f;               ///< 1 = off; an id is kept while the mass before it is within top_p
    float repetition_penalty = 2.4f;   ///< codebooks 0..5, over the last kPenaltyWindow sampled rows
};

inline constexpr int kMaxCandidates = 128;
inline constexpr int kPenaltyWindow = 96;
inline constexpr int kPenaltyCodebooks = 6;

/// One seed's uniform draws, (mt19937() >> 8) * 2^-24: eleven a step whatever is sampled (the codebooks, then a text draw
/// that speech leaves unused).
class Uniforms {
public:
    explicit Uniforms(uint32_t seed);
    ~Uniforms();
    std::array<float, kCodebooks + 1> next();

private:
    struct Engine;
    std::unique_ptr<Engine> engine_;
};

class AudioSampler {
public:
    explicit AudioSampler(const Sampling& sampling);
    /// logits [10][4098], u: ten uniforms, out: ten codes. The pad id is never sampled, EOA only where the controls allow
    /// it, and a forced code is taken as it is.
    void sample(const float* logits, const float* u, const AudioControls& controls, int32_t* out);
    /// Puts a sampled row into the repetition window.
    void push(const int32_t* row);

private:
    Sampling sampling_;
    std::vector<int32_t> window_;   // [kPenaltyWindow][kPenaltyCodebooks], -1 = empty
    std::vector<float> scratch_;
    std::vector<int> candidates_;
    std::vector<uint32_t> seen_;
    uint32_t seen_generation_ = 0;
};

/// The same candidate rules on one column x[0..n), without the penalty.
int32_t sample_column(const float* x, int n, const Sampling& sampling, float u);

}  // namespace basalt::models::zonos3
