// src/models/zonos3/text/speech.hpp - one speech request from text to audio codes, over a backend that runs the model.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "live.hpp"
#include "prompt.hpp"
#include "sampler.hpp"
#include "spoken.hpp"
#include "tokenizer.hpp"

namespace basalt::models::zonos3 {

inline constexpr int kFrameRate = 15;                   ///< audio frames a second
inline constexpr int kLatentDim = 1024;
inline constexpr int kLatentsPerRow = 2;                ///< latent frames the compressor folds into a voice row
inline constexpr int kMaxFrames = 9000;
inline constexpr int kMaxReferenceSeconds = 240;        ///< a voice's sound is cut to this before it is encoded
// A join can be heard, so a chunk is as long as is safe. In takes of over four minutes (5000 letters) the model ended early or
// said the same sentences again and again; 3000 letters in one take were all said. Slow voices need the room between.
inline constexpr int kDefaultChunkSize = 2500;          ///< letters of an alphabet; fewer of CJK text (spoken_budget)
inline constexpr int kGuidedChunkSize = 1000;           ///< with guidance, whose twins share the context

inline constexpr int kGenerateFrames = 30 * kFrameRate; ///< of a described or continued sound, when the request names no length

/// Speak: the text in words. Live: text that comes while it is spoken (Backend::more_text). Generate: the sound the text
/// describes, or any sound when it is empty. Continue: what follows the sound of `prefix`.
enum class SpeechTask { Speak, Live, Generate, Continue };

struct SpeechRequest {
    SpeechTask task = SpeechTask::Speak;
    std::string text;
    std::vector<Reference> voices;            ///< [speaker:k] speaks as voices[k - 1]; latents [frames][kLatentDim]
    std::vector<std::string> instructions;
    bool pauses = false;                      ///< lets the model place pauses (pause tags in the text turn it on)
    std::vector<HistoryTurn> history;
    std::optional<int> max_frames;            ///< of each chunk, 1..kMaxFrames; unset, from the length of its text
    uint32_t seed = 0;                        ///< chunk i draws from seed + i
    Sampling sampling;
    std::optional<int> chunk_size;            ///< code points; unset, kDefaultChunkSize or kGuidedChunkSize
    Speller spell;                            ///< of the text and the history: numbers and dates in words
    std::vector<int32_t> prefix;              ///< Continue: codes [frames][kCodebooks]; only what follows them is given out
    Guidance guidance;                        ///< Speak, Live
    LiveOptions live;                         ///< Live
};

/// What the driver needs of the model. A call that fails sets `err` and returns false, which ends the request. Logits are
/// soft-capped, [kCodebooks][kAudioVocab], of the last row fed.
class Backend {
public:
    virtual ~Backend() = default;
    /// Starts sequence `lane` of `lanes` with these rows; lane 0 comes first and ends the sequences before. A request with
    /// guidance reads its twins on the other lanes. No more than `max_rows` rows are fed to it, these included.
    virtual bool begin(int lane, int lanes, const Rows& prompt, int max_rows, float* logits, std::string& err) = 0;
    /// Feeds a lane more rows (one, or a few where a dialogue changes speaker or a text goes on).
    virtual bool step(int lane, const Rows& rows, float* logits, std::string& err) = 0;
    /// Live: the text that came since the last call, `end` once none follows. With `wait` it returns only when something
    /// came, the text ended or the request was cancelled.
    virtual bool more_text(bool wait, std::string& text, bool& end, std::string& err) {
        (void) wait, (void) text, (void) err;
        end = true;
        return true;
    }
    /// Finished frames [n][kCodebooks] of the current chunk, in order, undelayed, every code under kCodebookSize.
    virtual bool on_frames(const int32_t* codes, int n, std::string& err) = 0;
    /// The chunk has all its frames (maybe none). The codec's stream ends here: the next chunk's sound starts afresh.
    virtual bool on_chunk_end(int chunk, int chunks, std::string& err) = 0;
    /// The latents [frames][kLatentDim] of the sound these codes decode to: the voice of the chunks that follow.
    virtual bool encode_latents(const std::vector<int32_t>& codes, int frames, ContextAudio& latents, std::string& err) = 0;
    /// Asked before every sampled row.
    virtual bool cancelled() = 0;
};

enum class SpeechStatus { Done, BadRequest, Failed, Cancelled };

struct SpeechResult {
    SpeechStatus status = SpeechStatus::Done;
    std::string error;           ///< of BadRequest and Failed
    bool length_stop = false;    ///< a chunk ended at its frame budget rather than by itself
    int frames = 0;
    int chunks = 0;              ///< chunks spoken
};

/// The chunks a request's text is spoken in, after tags, pauses and quotation marks are cleaned up. Throws
/// std::invalid_argument when nothing is left to speak.
std::vector<std::string> speech_chunks(const SpeechRequest& request);

/// Speaks the request. Without a voice, a text of several chunks takes the first one's sound as the voice of the rest.
SpeechResult speak(const TextTokenizer& tokenizer, const SpeechRequest& request, Backend& backend);

}  // namespace basalt::models::zonos3
