// src/models/zonos3/text/write.hpp - one request answered in text: what was said in a sound, a translation, a caption, a chat
// about sounds, or the rest of a text, over a backend that runs the model.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "prompt.hpp"
#include "sampler.hpp"
#include "tokenizer.hpp"

namespace basalt::models::zonos3 {

inline constexpr int kTextVocab = kTextPad;             ///< text logits of a row
inline constexpr int kHeardLatentsPerRow = 4;           ///< latent frames the compressor folds into a row of heard sound
inline constexpr int kInstructionTokens = 256;          ///< of a transcription, its earlier text included
inline constexpr int kSystemTokens = 4096;              ///< of a chat's system text
inline constexpr int kWindowSeconds = 300;              ///< a longer recording is heard in parts of at most this
inline constexpr int kMaxTopLogprobs = 100;

enum class WriteTask { Transcribe, TranscribeStream, Chat, Caption, Complete };

/// A piece of a user's turn: a sound, or text when `frames` is 0.
struct WritePart {
    std::string text;
    ContextAudio sound;
};

struct WriteTurn {
    bool user = true;
    std::vector<WritePart> parts;   ///< an answer's are text
};

inline Sampling text_sampling() { return Sampling{0.0f, 0, 1.0f, 1.0f}; }

struct WriteRequest {
    WriteTask task = WriteTask::Transcribe;
    /// Transcribe: the recording, in parts that follow each other; each later one is told what was said before it.
    std::vector<ContextAudio> windows;
    std::vector<std::string> instructions;   ///< Transcribe, TranscribeStream
    std::string context;                     ///< Transcribe: what was said before the recording
    bool speaker_labels = false;             ///< Transcribe: a [speaker:k] before every turn
    bool pauses = false;                     ///< Transcribe: a [pause:x] for every long silence; not with speaker_labels
    std::string system;                      ///< Chat
    std::vector<WriteTurn> turns;            ///< Chat, Caption: the last one is the user's
    std::string text;                        ///< Complete: what the answer goes on from
    std::optional<int> max_tokens;           ///< of each window or the answer
    std::optional<int> top_logprobs;         ///< set: every token's log-probability, and this many of the likeliest
    Sampling sampling = text_sampling();
    uint32_t seed = 0;
};

/// The instruction that makes a transcription a translation into `language` ("English").
std::string translate_instruction(const std::string& language);

/// Where a recording is cut into windows: [begin, end) sample ranges of at most kWindowSeconds, cut in the quietest half
/// second of each window's last thirty.
std::vector<std::pair<size_t, size_t>> split_windows(const float* pcm, size_t n, int rate);

struct TokenLogprob {
    int32_t id = 0;
    std::string bytes;   ///< what the token writes; may end inside a character
    float logprob = 0.0f;
};

struct TextPiece {
    std::string text;    ///< whole characters; may be empty
    std::optional<TokenLogprob> token;
    std::vector<TokenLogprob> top;
};

/// What the driver needs of the model. A call that fails sets `err` and returns false, which ends the request. Logits are
/// soft-capped, [kTextVocab], of the last row fed.
class TextBackend {
public:
    virtual ~TextBackend() = default;
    /// Starts a new sequence with these rows. No more than `max_rows` rows are fed to it, these included.
    virtual bool begin(const Rows& prompt, int max_rows, float* logits, std::string& err) = 0;
    virtual bool step(const Rows& rows, float* logits, std::string& err) = 0;
    virtual bool on_text(const TextPiece& piece, std::string& err) = 0;
    /// TranscribeStream: waits for the next stretch of sound. `last`: none follows; its sound may then be empty.
    virtual bool next_sound(ContextAudio& sound, bool& last, std::string& err) = 0;
    /// Asked before every sampled token.
    virtual bool cancelled() = 0;
};

enum class WriteStatus { Done, BadRequest, Failed, Cancelled };

struct WriteResult {
    WriteStatus status = WriteStatus::Done;
    std::string error;
    bool length_stop = false;
    std::string text;
    int prompt_rows = 0;
    int tokens = 0;
};

/// Whether an answer under `mask` may take `id`.
bool mask_allows(TextMask mask, int32_t id);

/// Model ids to text: BPE bytes, held back while a character is incomplete, and the typed form of speaker and pause ids.
class StreamDecoder {
public:
    explicit StreamDecoder(const TextTokenizer& tokenizer) : tokenizer_(tokenizer) {}
    std::string push(int32_t id);
    std::string flush();

private:
    const TextTokenizer& tokenizer_;
    std::string held_;
};

/// One answer in text, ended by `stop` or its budget.
class TextOnce final : public Program {
public:
    TextOnce(const TextTokenizer& tokenizer, TextMask mask, int32_t stop, int max_tokens);
    Mode mode() override { return done_ ? Mode::Done : Mode::Text; }
    TextMask text_mask() const override { return mask_; }
    void on_text(int32_t id, ProgramEvents& events) override;

private:
    StreamDecoder decoder_;
    TextMask mask_;
    int32_t stop_;
    int left_;
    bool done_ = false;
};

/// Text written while the sound still comes: a stretch of sound, the words it gave, the next stretch.
class StreamedTranscript final : public Program {
public:
    StreamedTranscript(const TextTokenizer& tokenizer, int max_rows);
    Mode mode() override;
    TextMask text_mask() const override { return TextMask::Stream; }
    void on_text(int32_t id, ProgramEvents& events) override;
    /// In Mode::Wait: the next stretch. An empty one only ends the request.
    void hear(ContextAudio sound, bool last);

private:
    StreamDecoder decoder_;
    bool waiting_ = true, closing_ = false, done_ = false;
    int chunks_ = 0, left_ = 0;
};

/// The prompt of one window or of the whole request. Throws std::invalid_argument on a request the model has no form for.
Prompt write_prompt(const TextTokenizer& tokenizer, const WriteRequest& request, const ContextAudio* window, const std::string& context);

WriteResult write(const TextTokenizer& tokenizer, const WriteRequest& request, TextBackend& backend);

}  // namespace basalt::models::zonos3
