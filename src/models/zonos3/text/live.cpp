// src/models/zonos3/text/live.cpp - the chunks of a text that still comes, and their rows.
#include "live.hpp"

#include <algorithm>
#include <memory>

#include "basalt/throw.hpp"
#include "unicode.hpp"

namespace basalt::models::zonos3 {
namespace {

constexpr size_t kFirstWords = 3;   // the first chunk has at least this many, unless the text ends before

std::vector<std::string> split_words(std::u32string_view s) {
    std::vector<std::string> words;
    for (size_t i = 0; i < s.size();) {
        if (is_space(s[i])) {
            ++i;
            continue;
        }
        size_t end = i;
        while (end < s.size() && !is_space(s[end])) ++end;
        words.push_back(to_utf8(s.substr(i, end - i)));
        i = end;
    }
    return words;
}

std::string join(const std::vector<std::string>& words, size_t from, size_t to) {
    std::string out;
    for (size_t i = from; i < to; ++i) out += (i > from ? " " : "") + words[i];
    return out;
}

}  // namespace

LiveSpeech::LiveSpeech(const TextTokenizer& tokenizer, const LiveOptions& options, bool follower)
    : tokenizer_(tokenizer), options_(options), follower_(follower) {
    max_rows = kMaxRows;
}

void LiveSpeech::write(const std::string& text, bool end) {
    held_ += text;
    ended_ = ended_ || end;
}

std::optional<LiveSpeech::Chunk> LiveSpeech::take_chunk() {
    const U32 s = to_utf32(held_);
    size_t cut = s.size();   // what follows the last space may be half a word
    if (!ended_)
        while (cut > 0 && !is_space(s[cut - 1])) --cut;
    const std::vector<std::string> words = split_words(std::u32string_view(s).substr(0, cut));
    const size_t hold = ended_ ? 0 : (size_t) options_.lookahead;
    const size_t spoken = words.size() > hold ? words.size() - hold : 0;
    if (spoken < std::max<size_t>(1, shown_) || (!started_ && !ended_ && spoken < kFirstWords)) return std::nullopt;
    Chunk chunk{join(words, 0, spoken), join(words, spoken, words.size())};
    const std::string rest = to_utf8(std::u32string_view(s).substr(cut));
    shown_ = words.size() - spoken;
    held_ = chunk.ahead.empty() ? rest : chunk.ahead + " " + rest;
    return chunk;
}

Mode LiveSpeech::mode() {
    if (done_) return Mode::Done;
    if (span_) return Mode::Audio;
    if (follower_) return Mode::Wait;
    std::optional<Chunk> chunk = take_chunk();
    if (!chunk) {
        if (!ended_) return Mode::Wait;
        done_ = true;
        pending.clear();
        return Mode::Done;
    }
    if (options_.prepare) {
        chunk->text = options_.prepare(chunk->text);
        if (!chunk->ahead.empty()) chunk->ahead = options_.prepare(chunk->ahead);
    }
    const int frames = chunk_max_frames(chunk->text);
    start_chunk(*chunk, ended_, frames);
    for (const auto& [twin, bare] : followers_)
        twin->start_chunk(bare ? Chunk{without_tags(chunk->text), without_tags(chunk->ahead)} : *chunk, ended_, frames);
    return Mode::Audio;
}

void LiveSpeech::start_chunk(const Chunk& chunk, bool last, int frames) {
    const auto put = [&](int32_t id) { pending.push_back(text_row(id)); };
    const auto words = [&](const std::string& text) {
        for (const int32_t id : chat_text_ids(tokenizer_, text)) put(id);
    };
    const bool first = !started_;
    if (first) {
        put(kUser);
        if (options_.speaker) put(speaker_id(*options_.speaker));
        words(chunk.text);
    } else {
        put(kMore);
        words(" " + chunk.text);
    }
    if (!chunk.ahead.empty() && !last) {
        put(kAhead);
        words(" " + chunk.ahead);
    }
    if (last) put(kEot);
    if (first) put(kAssistant);
    put(kAudio);
    started_ = true;
    last_ = last;
    span_.emplace(frames);
}

void LiveSpeech::on_audio(const int32_t* codes, ProgramEvents& events) {
    span_->push(codes, events.frames);
    if (!span_->complete()) {
        pending.push_back(audio_row(codes));
        return;
    }
    span_.reset();
    if (last_) {
        done_ = true;
        events.finished = "stop";
        return;
    }
    pending.push_back(audio_row(codes));   // the span's last row, before the next chunk's rows
}

std::vector<Prompt> live_prompts(const TextTokenizer& tokenizer, const std::vector<Reference>& voices,
                                 const std::vector<std::string>& instructions, bool pauses, const LiveOptions& options, int x_tts,
                                 const Guidance& guidance) {
    if (options.lookahead < 0 || options.lookahead > kMaxLookahead) throw_invalid("lookahead must be from 0 to %d", kMaxLookahead);
    if (options.speaker && (*options.speaker < 1 || *options.speaker > 16)) throw_invalid("a speaker's number is from 1 to 16");
    if (voices.size() > 16) throw_invalid("at most 16 voices");
    for (const float scale : {guidance.reference, guidance.instruction, guidance.tag})
        if (!(scale >= 1.0f && scale <= kMaxGuidance)) throw_invalid("a guidance scale must be from 1 (off) to 5");
    std::vector<Prompt> out;
    const auto add = [&](bool with_voices, bool with_instructions, float scale, bool bare) {
        Prompt p;
        p.ops.push_back(text_op({kSystem, kTaskTts, kStream}));
        if (pauses) p.ops.push_back(text_op({kPauses}));
        for (size_t k = 0; with_voices && k < voices.size(); ++k) {
            p.ops.push_back(text_op({speaker_id((int) k + 1)}));
            if (!voices[k].transcript.empty()) p.ops.push_back(text_op(chat_text_ids(tokenizer, " " + voices[k].transcript)));
            p.ops.push_back(text_op({kAudio}));
            p.ops.push_back(ctx_op(voices[k], x_tts));
        }
        for (size_t i = 0; with_instructions && i < instructions.size(); ++i)
            p.ops.push_back(text_op(chat_text_ids(tokenizer, " " + instructions[i])));
        auto program = std::make_unique<LiveSpeech>(tokenizer, options, !out.empty());
        if (!out.empty()) {
            static_cast<LiveSpeech&>(*out.front().program).follow(program.get(), bare);
            p.weight = scale - 1.0f;
        }
        p.program = std::move(program);
        out.push_back(std::move(p));
    };
    add(true, true, 1.0f, false);
    if (guidance.reference > 1.0f && !voices.empty()) add(false, true, guidance.reference, false);
    if (guidance.instruction > 1.0f && !instructions.empty()) add(true, false, guidance.instruction, false);
    if (guidance.tag > 1.0f) add(true, true, guidance.tag, true);   // the text is not known yet
    return out;
}

}  // namespace basalt::models::zonos3
