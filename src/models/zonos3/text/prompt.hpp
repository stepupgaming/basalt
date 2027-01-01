// src/models/zonos3/text/prompt.hpp - ZONOS 3's chat format: the rows of a speech prompt and the programs that say what to
// sample next. A row is ten audio codes (one per codebook, each codebook a row later than the one before) and a text id.
#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "tokenizer.hpp"

namespace basalt::models::zonos3 {

inline constexpr int32_t kBpeOffset = 4;       ///< a model id is a tokenizer id plus this
inline constexpr int32_t kSystem = 40964;
inline constexpr int32_t kUser = 40965;
inline constexpr int32_t kAssistant = 40966;
inline constexpr int32_t kEnd = 40967;
inline constexpr int32_t kAudio = 40968;
inline constexpr int32_t kTaskTts = 40969;
inline constexpr int32_t kPauses = 41022;
constexpr int32_t speaker_id(int k) { return 40974 + k; }       ///< k = 1..16
constexpr int32_t backchannel_id(int k) { return 40995 + k; }   ///< k = 1..16
constexpr int32_t pause_id(int k) { return 41011 + k; }         ///< k = 1..10

inline constexpr int kCodebooks = 10;
inline constexpr int kCodebookSize = 4096;
inline constexpr int32_t kEoa = 4096;       ///< ends a codebook's span
inline constexpr int32_t kAudioPad = 4097;
inline constexpr int kAudioVocab = 4098;
inline constexpr int32_t kTextPad = 41088;
inline constexpr int kRowWidth = kCodebooks + 1;
inline constexpr int kMaxRows = 16384;      ///< prompt and answer together

using Row = std::array<int32_t, kRowWidth>;

// --- text. Every function here throws std::invalid_argument on text that is not UTF-8.

/// Pause bucket 1..10 of a gap in seconds, 0 under the smallest edge.
int pause_bucket(double seconds);
/// The typed form of pause bucket k: "[pause:<lower edge>]".
std::string pause_surface(int k);
/// Removes [pause:x] tags too short for a bucket, and then collapses runs of spaces.
std::string drop_short_pauses(const std::string& text);
/// Strips the text and removes an opening quotation mark, with its closing mark at the end.
std::string drop_enclosing_quote(const std::string& text);
/// The frame budget of a span that speaks `text`.
int chunk_max_frames(const std::string& text);
/// Model ids of free text.
std::vector<int32_t> text_ids(const TextTokenizer& tokenizer, const std::string& text);
/// Model ids with [speaker:k], [backchannel:speaker:k] and [pause:x] as their single ids.
std::vector<int32_t> chat_text_ids(const TextTokenizer& tokenizer, const std::string& text);
/// `transform` applied to the text between those tags.
std::string map_outside_special_surfaces(const std::string& text,
                                         const std::function<std::string(const std::string&)>& transform);
/// Whether the text has a [speaker:k] or [backchannel:speaker:k] tag.
bool has_speaker_tags(const std::string& text);

// --- rows

/// Latents of a sound from the wave encoder, [frames][latent width].
struct ContextAudio {
    std::vector<float> latents;
    int frames = 0;
};

struct Op {
    enum class Kind { Text, Ctx, Span };
    Kind kind = Kind::Text;
    std::vector<int32_t> ids;     ///< Text: one row per id
    std::vector<float> latents;   ///< Ctx: [frames][latent width]
    std::vector<int32_t> codes;   ///< Span: undelayed [frames][10]
    int frames = 0;
    int x = 0;                    ///< Ctx: frames per row
    bool closed = true;           ///< Span: ends with the EOA rows (frames + 10 rows), else frames rows
};
Op text_op(std::vector<int32_t> ids);
Op ctx_op(ContextAudio audio, int x);
Op span_op(std::vector<int32_t> codes, bool closed);

/// Rows [row, row + rows) take their embedding from the reference compressor, fed these latents x frames a row.
struct CtxSegment {
    int row = 0;
    int rows = 0;
    int x = 0;
    std::vector<float> latents;   ///< [frames][latent width]
    int frames = 0;
};

struct Rows {
    std::vector<int32_t> tokens;   ///< [n][11]
    int n = 0;
    std::vector<CtxSegment> ctx;
};

int count_rows(const std::vector<Op>& ops);
/// Throws std::invalid_argument when the prompt has more than `max_rows` rows.
Rows build_rows(const std::vector<Op>& ops, int max_rows = kMaxRows);
/// The delayed rows [frames (+ 10)][10] of undelayed codes.
std::vector<int32_t> shear(const int32_t* codes, int frames, bool closed);

// --- programs

enum class Mode { Audio, Done };

struct AudioControls {
    std::array<int32_t, kCodebooks> force{};   ///< -1 = sample
    std::array<uint8_t, kCodebooks> allow_eoa{};
};

struct ProgramEvents {
    std::vector<int32_t> frames;           ///< undelayed [n][10] codes that became complete
    std::optional<std::string> finished;   ///< "stop" or "length"
};

/// What one answer samples: the caller feeds `pending`, samples the last fed row under audio_controls() and reports the
/// codes with on_audio(), which may queue more rows, until mode() is Done.
class Program {
public:
    virtual ~Program() = default;
    virtual Mode mode() const = 0;
    virtual AudioControls audio_controls() const = 0;
    virtual void on_audio(const int32_t* codes, ProgramEvents& events) = 0;

    std::deque<Row> pending;
    int max_rows = 0;   ///< rows the program may need after the prompt
};

/// One run of audio rows: undoes the delay, and ends where a codebook samples EOA or at the frame budget. `prefix` holds
/// frames [f][10] that the rows are made to repeat first.
class AudioSpan {
public:
    explicit AudioSpan(int max_frames, std::vector<int32_t> prefix = {});
    bool complete() const;
    AudioControls controls() const;
    /// Records a sampled row and appends the frames that became complete to `frames`.
    void push(const int32_t* codes, std::vector<int32_t>& frames);
    int end() const { return end_; }
    bool length_stop() const { return length_stop_; }

private:
    std::vector<int32_t> prefix_;
    int f0_ = 0;
    int max_frames_ = 0;
    int j_ = 0;
    std::vector<int32_t> rows_;   // sampled rows [j_ - f0_][10]
    int end_ = -1;
    bool length_stop_ = false;
    int emitted_ = 0;
};

class AudioOnce final : public Program {
public:
    explicit AudioOnce(int max_frames, std::vector<int32_t> prefix = {});
    Mode mode() const override;
    AudioControls audio_controls() const override;
    void on_audio(const int32_t* codes, ProgramEvents& events) override;

private:
    AudioSpan span_;
};

/// The speaker turns of a dialogue with pauses, each its own exchange. Keeps a reference to the tokenizer.
class TurnsTts final : public Program {
public:
    TurnsTts(const TextTokenizer& tokenizer, std::vector<std::pair<int, std::string>> turns, std::optional<int> max_frames);
    Mode mode() const override;
    AudioControls audio_controls() const override;
    void on_audio(const int32_t* codes, ProgramEvents& events) override;

private:
    AudioSpan next_span(const std::string& text) const;
    const TextTokenizer& tokenizer_;
    std::vector<std::pair<int, std::string>> turns_;
    std::optional<int> left_;
    size_t index_ = 0;
    bool done_ = false;
    AudioSpan span_;
};

// --- the speech prompt

struct Reference : ContextAudio {
    std::string transcript;   ///< may be empty
};

struct HistoryTurn {
    std::string text;
    int speaker = 1;
    std::vector<int32_t> codes;   ///< the turn's sound, undelayed [frames][10]; may be empty
    int frames = 0;
};

struct Prompt {
    std::vector<Op> ops;
    std::unique_ptr<Program> program;
    int cut = 0;   ///< leading ops that only depend on the voices
};

/// Speakers are renumbered by first appearance. `max_frames` is the span's frame budget, or the cap on all turns together
/// in a dialogue with pauses; unset, each span gets chunk_max_frames() of its text. `x_tts`: latent frames per voice row.
Prompt tts_prompt(const TextTokenizer& tokenizer, const std::string& text, const std::vector<Reference>& voices,
                  const std::vector<std::string>& instructions, bool pauses, const std::vector<HistoryTurn>& history,
                  std::optional<int> max_frames, int x_tts);

}  // namespace basalt::models::zonos3
