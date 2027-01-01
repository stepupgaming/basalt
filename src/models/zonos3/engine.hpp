// src/models/zonos3/engine.hpp - ZONOS 3 whole: a request's text and voices in, sound out.
#pragma once

#include "basalt/core/model_file.hpp"
#include "models/zonos3/text/speech.hpp"
#include "models/zonos3/text/write.hpp"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::zonos3 {

inline constexpr int kSampleRate = 44100;
inline constexpr int kFrameSamples = kSampleRate / kFrameRate;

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
    /// A sound of a conversation: parts[part] of turns[turn]; of a speech request, history[turn]'s.
    struct TurnSound {
        size_t turn = 0, part = 0;
        std::vector<float> pcm;
    };
    /// Speaks `request` with `voices` (its own `voices` are replaced by their latents), after what was said in `said`.
    /// Continue goes on from the end of `recording`. `more` gives a live request its text: what came since the last call
    /// (when told to wait, once there is some), and whether that was the end.
    using MoreText = std::function<bool(bool wait, std::string& text)>;
    SpeechResult speak(SpeechRequest request, const std::vector<VoiceSound>& voices, const std::vector<float>& recording,
                       const std::vector<TurnSound>& said, const Sound& sound, const std::function<bool()>& cancelled,
                       const MoreText& more = {});

    /// Takes the answer as it is written; false ends the request.
    using Words = std::function<bool(const TextPiece&)>;
    /// Waits for the next stretch of a live recording, in whole frames of kFrameSamples but for the last; true with the last.
    using MoreSound = std::function<bool(std::vector<float>& pcm)>;
    /// Answers `request` in text about `recording` (Transcribe, of any length) or the conversation's `sounds`.
    WriteResult write(WriteRequest request, const std::vector<float>& recording, const std::vector<TurnSound>& sounds, const Words& words,
                      const std::function<bool()>& cancelled, const MoreSound& more = {});

    /// Seconds the last request spent in the language model, and in making its sound or hearing what it was given.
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
