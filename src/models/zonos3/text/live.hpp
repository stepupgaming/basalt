// src/models/zonos3/text/live.hpp - speech from a text that is still being written: its words are spoken a chunk at a time
// in one stream of sound.
#pragma once

#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "prompt.hpp"
#include "spoken.hpp"

namespace basalt::models::zonos3 {

inline constexpr int kMaxLookahead = 3;

struct LiveOptions {
    std::optional<int> speaker;   ///< the voice that speaks, 1..16
    int lookahead = 1;            ///< words shown to the model before they are spoken, 0..kMaxLookahead
    Speller prepare;              ///< what is done to the words of a chunk before the model reads them
};

class LiveSpeech final : public Program {
public:
    /// A follower is a guidance twin: it is given the chunks the request's own program takes.
    LiveSpeech(const TextTokenizer& tokenizer, const LiveOptions& options, bool follower);
    /// More of the text; `end`: none follows. A word is spoken once the space after it has come.
    void write(const std::string& text, bool end);
    void follow(LiveSpeech* twin, bool bare) { followers_.emplace_back(twin, bare); }

    Mode mode() override;
    AudioControls audio_controls() const override { return span_->controls(); }
    void on_audio(const int32_t* codes, ProgramEvents& events) override;

private:
    struct Chunk {
        std::string text, ahead;
    };
    std::optional<Chunk> take_chunk();
    void start_chunk(const Chunk& chunk, bool last, int frames);

    const TextTokenizer& tokenizer_;
    LiveOptions options_;
    bool follower_;
    std::vector<std::pair<LiveSpeech*, bool>> followers_;
    std::optional<AudioSpan> span_;
    std::string held_;      ///< text not spoken yet
    size_t shown_ = 0;      ///< words of it the model has seen already
    bool ended_ = false, started_ = false, last_ = false, done_ = false;
};

/// The prompt, its program a LiveSpeech, then its guidance twins as in tts_prompts().
std::vector<Prompt> live_prompts(const TextTokenizer& tokenizer, const std::vector<Reference>& voices,
                                 const std::vector<std::string>& instructions, bool pauses, const LiveOptions& options, int x_tts,
                                 const Guidance& guidance);

}  // namespace basalt::models::zonos3
