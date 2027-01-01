// src/models/zonos3/text/speech.cpp - request checks, the text's preparation, and the loop that feeds and samples rows.
#include "speech.hpp"

#include <algorithm>
#include <exception>
#include <stdexcept>
#include <utility>

#include "basalt/throw.hpp"
#include "chunks.hpp"
#include "tags.hpp"

namespace basalt::models::zonos3 {
namespace {

void check(const SpeechRequest& r) {
    const Sampling& s = r.sampling;
    if (r.max_frames && (*r.max_frames < 1 || *r.max_frames > kMaxFrames))
        throw_invalid("max_frames must be from 1 to %d", kMaxFrames);
    if (!(s.temperature >= 0.0f)) throw_invalid("temperature must be at least 0");
    if (s.top_k < 0) throw_invalid("top_k must be at least 0");
    if (!(s.top_p >= 0.0f && s.top_p <= 1.0f)) throw_invalid("top_p must be from 0 to 1");
    if (!(s.repetition_penalty >= 1.0f)) throw_invalid("repetition_penalty must be at least 1");
    for (const Reference& voice : r.voices) {
        if (voice.frames < 1 || voice.latents.size() != (size_t) voice.frames * kLatentDim)
            throw_invalid("a voice has no sound, or latents of the wrong width");
    }
    for (const HistoryTurn& turn : r.history) {
        if (turn.frames < 0 || turn.codes.size() != (size_t) turn.frames * kCodebooks)
            throw_invalid("a history turn's codes are not [frames][%d]", kCodebooks);
    }
}

std::string prepare(const std::string& text, bool collapse) {
    std::string out = normalize_tags(text);
    if (collapse) out = map_outside_special_surfaces(out, collapse_line_breaks);
    return drop_short_pauses(out);
}

bool names_language(const SpeechRequest& r) {
    if (r.language.empty() || r.language == "auto") return false;
    (void) language_code(r.language);   // refuses an unknown one
    return true;
}

class Speaker {
public:
    Speaker(const TextTokenizer& tokenizer, const SpeechRequest& request, Backend& backend, SpeechResult& result)
        : tokenizer_(tokenizer), request_(request), backend_(backend), result_(result), voices_(request.voices),
          history_(request.history), logits_((size_t) kCodebooks * kAudioVocab) {}

    bool run(std::string& err) {
        check(request_);
        for (HistoryTurn& turn : history_) turn.text = prepare(turn.text, names_language(request_));
        const std::vector<std::string> chunks = speech_chunks(request_);
        for (size_t i = 0; i < chunks.size(); ++i) {
            // the first chunk that speaks gives the others their voice
            const bool anchor = voices_.empty() && i + 1 < chunks.size();
            std::vector<int32_t> codes;
            if (!speak_chunk(chunks[i], request_.seed + (uint32_t) i, anchor ? &codes : nullptr, err)) return false;
            if (!backend_.on_chunk_end((int) i, (int) chunks.size(), err)) return false;
            if (!codes.empty() && !take_voice(std::move(codes), chunks[i], err)) return false;
        }
        if (result_.chunks == 0) {
            err = "the model produced no audio";
            return false;
        }
        return true;
    }

private:
    bool speak_chunk(const std::string& text, uint32_t seed, std::vector<int32_t>* keep, std::string& err) {
        const Prompt prompt = tts_prompt(tokenizer_, text, voices_, request_.instructions, request_.pauses, history_,
                                         request_.max_frames.value_or(chunk_max_frames(text)), kLatentsPerRow);
        const Rows rows = build_rows(prompt.ops);
        Program& program = *prompt.program;
        const int budget = std::min(program.max_rows, kMaxRows - rows.n);
        if (budget < 1) throw_invalid("the prompt leaves no room for speech");
        const int max_rows = rows.n + budget;
        if (!backend_.begin(rows, max_rows, logits_.data(), err)) return false;

        Uniforms uniforms(seed);
        AudioSampler sampler(request_.sampling);
        std::vector<int32_t> next;
        int position = rows.n, frames = 0;
        while (program.mode() != Mode::Done) {
            if (backend_.cancelled()) {
                result_.status = SpeechStatus::Cancelled;
                return false;
            }
            int32_t codes[kCodebooks];
            sampler.sample(logits_.data(), uniforms.next().data(), program.audio_controls(), codes);
            sampler.push(codes);
            ProgramEvents events;
            program.on_audio(codes, events);
            if (!events.frames.empty()) {
                const int n = (int) (events.frames.size() / kCodebooks);
                frames += n;
                if (keep) keep->insert(keep->end(), events.frames.begin(), events.frames.end());
                if (!backend_.on_frames(events.frames.data(), n, err)) return false;
            }
            if (events.finished && *events.finished == "length") result_.length_stop = true;
            if (program.mode() == Mode::Done) break;
            const int n = (int) program.pending.size();
            if (position + n > max_rows) {
                result_.length_stop = true;
                break;
            }
            next.clear();
            for (const Row& row : program.pending) next.insert(next.end(), row.begin(), row.end());
            program.pending.clear();
            if (!backend_.step(next.data(), n, logits_.data(), err)) return false;
            position += n;
        }
        result_.frames += frames;
        result_.chunks += frames > 0;
        return true;
    }

    // The transcript goes with the sound only when the whole chunk fits the reference.
    bool take_voice(std::vector<int32_t> codes, const std::string& text, std::string& err) {
        const int spoken = (int) (codes.size() / kCodebooks);
        const int kept = std::min(spoken, kMaxReferenceSeconds * kFrameRate);
        codes.resize((size_t) kept * kCodebooks);
        Reference voice;
        if (!backend_.encode_latents(codes, kept, voice, err)) return false;
        if (voice.frames < 1 || voice.latents.size() != (size_t) voice.frames * kLatentDim) {
            err = "the first chunk's sound gave no latents";
            return false;
        }
        if (kept == spoken) voice.transcript = text;
        voices_.push_back(std::move(voice));
        return true;
    }

    const TextTokenizer& tokenizer_;
    const SpeechRequest& request_;
    Backend& backend_;
    SpeechResult& result_;
    std::vector<Reference> voices_;
    std::vector<HistoryTurn> history_;
    std::vector<float> logits_;
};

}  // namespace

std::vector<std::string> speech_chunks(const SpeechRequest& request) {
    const std::string text = drop_enclosing_quote(prepare(request.text, names_language(request)));
    if (text.empty()) throw_invalid("the input has no text to speak once markup is removed");
    if (request.chunk_size < 1) throw_invalid("the chunk size must be at least 1");
    // a dialogue's turns cannot be split at sentence ends
    if (has_speaker_tags(text)) return {text};
    std::vector<std::string> chunks = split_text(text, request.chunk_size);
    if (chunks.empty()) chunks.push_back(text);
    return chunks;
}

SpeechResult speak(const TextTokenizer& tokenizer, const SpeechRequest& request, Backend& backend) {
    SpeechResult result;
    try {
        if (!Speaker(tokenizer, request, backend, result).run(result.error) && result.status == SpeechStatus::Done)
            result.status = SpeechStatus::Failed;
    } catch (const std::invalid_argument& e) {
        result.status = SpeechStatus::BadRequest;
        result.error = e.what();
    } catch (const std::exception& e) {
        result.status = SpeechStatus::Failed;
        result.error = e.what();
    }
    return result;
}

}  // namespace basalt::models::zonos3
