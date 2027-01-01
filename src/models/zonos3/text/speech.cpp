// src/models/zonos3/text/speech.cpp - request checks, the text's preparation, and the loop that feeds and samples rows.
#include "speech.hpp"

#include <algorithm>
#include <exception>
#include <stdexcept>
#include <utility>

#include "basalt/throw.hpp"
#include "chunks.hpp"
#include "tags.hpp"
#include "unicode.hpp"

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
    if (r.task == SpeechTask::Continue && (r.prefix.empty() || r.prefix.size() % kCodebooks != 0))
        throw_invalid("there is no sound to go on from");
}

std::string prepare(const std::string& text, const Speller& spell) {
    const std::string out = normalize_tags(text);
    return drop_short_pauses(spell ? spell(out) : out);
}

Prompt generate_prompt(const TextTokenizer& tokenizer, const std::string& text, int max_frames) {
    const std::string what = to_utf8(strip(to_utf32(text)));
    Prompt prompt;
    if (what.empty()) {
        prompt.ops.push_back(text_op({kBos, kEos}));   // a document of sound alone
    } else {
        prompt.ops.push_back(text_op({kSystem, kTaskGenerate}));
        prompt.ops.push_back(text_op(chat_text_ids(tokenizer, " " + what)));
        prompt.ops.push_back(text_op({kAssistant, kAudio}));
    }
    prompt.program = std::make_unique<AudioOnce>(max_frames);
    return prompt;
}

Prompt continue_prompt(const std::vector<int32_t>& prefix, int max_frames) {
    Prompt prompt;
    prompt.ops.push_back(text_op({kBos, kEos}));
    prompt.ops.push_back(span_op(prefix, false));
    prompt.program = std::make_unique<AudioOnce>(max_frames, prefix);
    return prompt;
}

class Speaker {
public:
    Speaker(const TextTokenizer& tokenizer, const SpeechRequest& request, Backend& backend, SpeechResult& result)
        : tokenizer_(tokenizer), request_(request), backend_(backend), result_(result), voices_(request.voices),
          history_(request.history), logits_((size_t) kCodebooks * kAudioVocab) {}

    bool run(std::string& err) {
        check(request_);
        if (request_.task != SpeechTask::Speak) {
            std::vector<Prompt> prompts;
            const int most = request_.max_frames.value_or(kGenerateFrames);
            if (request_.task == SpeechTask::Live) {
                LiveOptions live = request_.live;
                live.prepare = [this](const std::string& text) { return prepare(text, request_.spell); };
                prompts = live_prompts(tokenizer_, voices_, request_.instructions, request_.pauses, live, kLatentsPerRow, request_.guidance);
            } else {
                prompts.push_back(request_.task == SpeechTask::Continue ? continue_prompt(request_.prefix, most)
                                                                        : generate_prompt(tokenizer_, request_.text, most));
            }
            if (!sample_sound(prompts, request_.seed, nullptr, err) || !backend_.on_chunk_end(0, 1, err)) return false;
            return spoke(err);
        }
        for (HistoryTurn& turn : history_) turn.text = prepare(turn.text, request_.spell);
        const std::vector<std::string> chunks = speech_chunks(request_);
        for (size_t i = 0; i < chunks.size(); ++i) {
            // the first chunk that speaks gives the others their voice
            const bool anchor = voices_.empty() && i + 1 < chunks.size();
            std::vector<int32_t> codes;
            std::vector<Prompt> prompts =
                tts_prompts(tokenizer_, chunks[i], voices_, request_.instructions, request_.pauses, history_,
                            request_.max_frames.value_or(chunk_max_frames(chunks[i])), kLatentsPerRow, request_.guidance);
            if (!sample_sound(prompts, request_.seed + (uint32_t) i, anchor ? &codes : nullptr, err)) return false;
            if (!backend_.on_chunk_end((int) i, (int) chunks.size(), err)) return false;
            if (!codes.empty() && !take_voice(std::move(codes), chunks[i], err)) return false;
        }
        return spoke(err);
    }

private:
    bool spoke(std::string& err) const {
        if (result_.chunks == 0) err = "the model produced no audio";
        return result_.chunks != 0;
    }

    // Every word that came goes to the program; `wait` for some when it has nothing left to say.
    bool hear_text(LiveSpeech& program, bool wait, std::string& err) {
        if (text_ended_) return true;
        std::string text;
        if (!backend_.more_text(wait, text, text_ended_, err)) return false;
        program.write(text, text_ended_);
        return true;
    }

    // The first prompt's sound; the others are its guidance twins, fed the same codes.
    bool sample_sound(std::vector<Prompt>& prompts, uint32_t seed, std::vector<int32_t>* keep, std::string& err) {
        const int lanes = (int) prompts.size();
        Program& program = *prompts.front().program;
        LiveSpeech* live = request_.task == SpeechTask::Live ? static_cast<LiveSpeech*>(&program) : nullptr;
        struct Lane {
            int position = 0, max_rows = 0;
            std::vector<float> logits;
        };
        std::vector<Lane> lane((size_t) lanes);
        // nothing is fed before there is something to say
        while (live && program.mode() == Mode::Wait) {
            if (!hear_text(*live, true, err)) return false;
            if (stopped()) return false;
        }
        if (program.mode() == Mode::Done) return true;
        for (int i = 0; i < lanes; ++i) {
            const Rows rows = build_rows(prompts[(size_t) i].ops);
            const int budget = std::min(prompts[(size_t) i].program->max_rows, kMaxRows / lanes - rows.n);
            if (budget < 1) throw_invalid("the prompt leaves no room for speech");
            Lane& l = lane[(size_t) i];
            l.position = rows.n;
            l.max_rows = rows.n + budget;
            l.logits.resize(logits_.size());
            if (!backend_.begin(i, lanes, rows, l.max_rows, l.logits.data(), err)) return false;
        }
        bool full = false;
        const auto feed = [&] {
            for (int i = 0; i < lanes; ++i) {
                const Rows rows = prompts[(size_t) i].program->take_pending();
                Lane& l = lane[(size_t) i];
                if (rows.n == 0) continue;
                if (l.position + rows.n > l.max_rows) {
                    result_.length_stop = full = true;
                    return true;
                }
                if (!backend_.step(i, rows, l.logits.data(), err)) return false;
                l.position += rows.n;
            }
            return true;
        };
        if (live && !feed()) return false;   // the first words

        Uniforms uniforms(seed);
        AudioSampler sampler(request_.sampling);
        int frames = 0;
        while (!full && program.mode() != Mode::Done) {
            if (stopped()) return false;
            logits_ = lane.front().logits;
            for (int i = 1; i < lanes; ++i) {
                const float w = prompts[(size_t) i].weight;
                for (size_t j = 0; j < logits_.size(); ++j) logits_[j] += w * (lane.front().logits[j] - lane[(size_t) i].logits[j]);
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
            for (int i = 1; i < lanes; ++i) {
                ProgramEvents heard;   // a twin's frames are the request's own
                prompts[(size_t) i].program->on_audio(codes, heard);
            }
            if (live && !hear_text(*live, false, err)) return false;
            while (live && program.mode() == Mode::Wait) {
                if (!hear_text(*live, true, err)) return false;
                if (stopped()) return false;
            }
            if (program.mode() == Mode::Done) break;
            if (!feed()) return false;
        }
        result_.frames += frames;
        result_.chunks += frames > 0;
        return true;
    }

    bool stopped() {
        if (!backend_.cancelled()) return false;
        result_.status = SpeechStatus::Cancelled;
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
    bool text_ended_ = false;
};

}  // namespace

std::vector<std::string> speech_chunks(const SpeechRequest& request) {
    const std::string text = drop_enclosing_quote(prepare(request.text, request.spell));
    if (text.empty()) throw_invalid("the input has no text to speak once markup is removed");
    if (request.chunk_size && *request.chunk_size < 1) throw_invalid("the chunk size must be at least 1");
    // a dialogue's turns cannot be split at sentence ends
    if (has_speaker_tags(text)) return {text};
    const Guidance& g = request.guidance;
    const bool guided = g.reference != 1.0f || g.instruction != 1.0f || g.tag != 1.0f;
    std::vector<std::string> chunks = split_text(
        text, request.chunk_size ? *request.chunk_size : spoken_budget(text, guided ? kGuidedChunkSize : kDefaultChunkSize));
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
