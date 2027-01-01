// src/models/zonos3/engine.hpp - ZONOS 3 whole: a request's text and voices in, sound out.
#pragma once

#include "basalt/core/model_file.hpp"
#include "models/zonos3/text/speech.hpp"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::zonos3 {

inline constexpr int kSampleRate = 44100;

struct EngineOptions {
    int64_t context = kMaxRows;
    uint64_t keep_free = 0;             ///< card memory left free beyond what the model works in
    std::string expert_profile;         ///< which experts are on the card (empty: the first of every layer)
    std::string expert_profile_save;    ///< nonempty: count the routed experts for save_profile()
};

/// The sound of a voice, one channel at kSampleRate, and what is said in it (may be empty).
struct VoiceSound {
    std::vector<float> pcm;
    std::string transcript;
};

class SpeechEngine {
public:
    SpeechEngine();
    ~SpeechEngine();

    bool load(core::ModelFile& file, const EngineOptions& o, std::string& err);

    /// Takes finished samples, in order; false ends the request.
    using Sound = std::function<bool(const float* pcm, size_t n)>;
    /// Speaks `request` with `voices` (its own `voices` are replaced by their latents).
    SpeechResult speak(SpeechRequest request, const std::vector<VoiceSound>& voices, const Sound& sound,
                       const std::function<bool()>& cancelled);

    /// Seconds the last request spent in the language model and in making its sound.
    struct Times {
        double model = 0, sound = 0;
    };
    Times times() const;

    /// Writes what the requests so far used as an expert profile.
    bool save_profile(std::string& err) const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace basalt::models::zonos3
