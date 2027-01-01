// src/models/zonos3/text/write.cpp - the text tasks' prompts, what an answer may hold, and the loop that samples it.
#include "write.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>

#include "basalt/throw.hpp"
#include "unicode.hpp"

namespace basalt::models::zonos3 {
namespace {

constexpr const char* kLabelSpeakers = "Label each speaker turn as [speaker:k].";
constexpr const char* kEarlier[2] = {"Earlier in this recording: \xE2\x80\x9C", "\xE2\x80\x9D"};
constexpr int32_t kTextEnd = kSystem;               // one past the last BPE id
constexpr int32_t kFirstText = kBpeOffset + 2;      // the tokenizer's own end and pad ids are never written
constexpr float kNegInf = -std::numeric_limits<float>::infinity();

bool is_cjk(char32_t c) {
    return (c >= 0x3040 && c <= 0x30FF) || (c >= 0x3400 && c <= 0x9FFF) || (c >= 0xAC00 && c <= 0xD7AF) || (c >= 0xF900 && c <= 0xFAFF);
}

std::string stripped(const std::string& text) { return to_utf8(strip(to_utf32(text))); }

void add_ids(std::vector<Op>& ops, std::vector<int32_t> ids) {
    if (!ids.empty()) ops.push_back(text_op(std::move(ids)));
}

// The longest tail of `text`, from the start of a word or any CJK character, of at most `limit` tokens.
std::string recent_words(const TextTokenizer& tokenizer, const std::string& text, int limit) {
    U32 s;
    for (const char32_t c : strip(to_utf32(text))) {   // a run of blanks is one space
        if (!is_space(c)) s += c;
        else if (s.back() != U' ') s += U' ';
    }
    if (limit < 1 || s.empty()) return "";
    const size_t lo = s.size() > (size_t) limit * 32 ? s.size() - (size_t) limit * 32 : 0;   // no token is longer than 32 characters
    std::vector<size_t> cuts;
    for (size_t i = lo; i < s.size(); ++i) {
        if (s[i] != U' ' && (i == 0 || s[i - 1] == U' ' || is_cjk(s[i]) || is_cjk(s[i - 1]))) cuts.push_back(i);
    }
    const auto cut = std::partition_point(cuts.begin(), cuts.end(), [&](size_t i) {
        return chat_text_ids(tokenizer, " " + to_utf8(std::u32string_view(s).substr(i))).size() > (size_t) limit;
    });
    return cut == cuts.end() ? "" : to_utf8(std::u32string_view(s).substr(*cut));
}

std::vector<std::string> instructions_of(const TextTokenizer& tokenizer, const WriteRequest& r, const std::string& context) {
    if (r.pauses && r.speaker_labels) throw_invalid("pauses and speaker_labels cannot be combined: the model learned to mark pauses only without speaker labels");
    std::vector<std::string> out;
    if (r.speaker_labels) out.push_back(kLabelSpeakers);
    for (const std::string& text : r.instructions) {
        std::string s = stripped(text);
        if (!s.empty()) out.push_back(std::move(s));
    }
    const auto length = [&](const std::string& text) { return (int) chat_text_ids(tokenizer, " " + text).size(); };
    int used = 0;
    for (const std::string& text : out) used += length(text);
    if (used > kInstructionTokens) throw_invalid("the instructions take %d tokens; a transcription takes at most %d", used, kInstructionTokens);
    const std::string recent = recent_words(tokenizer, context, kInstructionTokens - used - length(std::string(kEarlier[0]) + kEarlier[1]) - 2);
    if (!recent.empty()) out.push_back(kEarlier[0] + recent + kEarlier[1]);
    return out;
}

void check(const WriteRequest& r) {
    const Sampling& s = r.sampling;
    if (!(s.temperature >= 0.0f)) throw_invalid("temperature must be at least 0");
    if (s.top_k < 0) throw_invalid("top_k must be at least 0");
    if (!(s.top_p >= 0.0f && s.top_p <= 1.0f)) throw_invalid("top_p must be from 0 to 1");
    if (r.max_tokens && (*r.max_tokens < 1 || *r.max_tokens > kMaxRows)) throw_invalid("max_tokens must be from 1 to %d", kMaxRows);
    if (r.top_logprobs && (*r.top_logprobs < 0 || *r.top_logprobs > kMaxTopLogprobs)) throw_invalid("top_logprobs must be from 0 to %d", kMaxTopLogprobs);
    if (r.task == WriteTask::Transcribe && r.windows.empty()) throw_invalid("there is no sound to transcribe");
    if (r.task == WriteTask::TranscribeStream && (r.speaker_labels || r.pauses || !r.context.empty()))
        throw_invalid("a transcript written while the sound comes takes no speaker labels, pauses or earlier text");
}

class Writer {
public:
    Writer(const TextTokenizer& tokenizer, const WriteRequest& request, TextBackend& backend, WriteResult& result)
        : tokenizer_(tokenizer), request_(request), backend_(backend), result_(result), logits_(kTextVocab), masked_(kTextVocab) {}

    bool run(std::string& err) {
        check(request_);
        if (request_.task != WriteTask::Transcribe) return answer(write_prompt(tokenizer_, request_, nullptr, ""), 0, err);
        for (size_t i = 0; i < request_.windows.size(); ++i) {
            if (i > 0) {
                TextPiece space;
                space.text = " ";
                if (!give(space, err)) return false;
            }
            // each part is told what was said before it
            const std::string before = request_.context.empty() ? result_.text : request_.context + " " + result_.text;
            if (!answer(write_prompt(tokenizer_, request_, &request_.windows[i], before), (uint32_t) i, err)) return false;
        }
        return true;
    }

private:
    bool give(const TextPiece& piece, std::string& err) {
        result_.text += piece.text;
        return backend_.on_text(piece, err);
    }

    bool answer(Prompt prompt, uint32_t nth, std::string& err) {
        Program& program = *prompt.program;
        Rows rows = build_rows(prompt.ops);
        const int max_rows = rows.n + std::min(program.max_rows, kMaxRows - rows.n);
        if (max_rows <= rows.n) throw_invalid("the prompt leaves no room for an answer");
        result_.prompt_rows += rows.n;
        if (!backend_.begin(rows, max_rows, logits_.data(), err)) return false;
        Uniforms uniforms(request_.seed + nth);
        int position = rows.n;
        for (;;) {
            if (backend_.cancelled()) {
                result_.status = WriteStatus::Cancelled;
                return false;
            }
            Mode mode = program.mode();
            if (mode == Mode::Done) return true;
            if (mode == Mode::Wait) {
                ContextAudio sound;
                bool last = false;
                if (!backend_.next_sound(sound, last, err)) return false;
                static_cast<StreamedTranscript&>(program).hear(std::move(sound), last);
            } else {
                TextPiece piece;
                const int32_t id = sample(program.text_mask(), uniforms.next()[kCodebooks], piece);
                ProgramEvents events;
                program.on_text(id, events);
                ++result_.tokens;
                piece.text = std::move(events.text);
                if ((!piece.text.empty() || piece.token) && !give(piece, err)) return false;
                if (events.finished && *events.finished == "length") result_.length_stop = true;
                mode = program.mode();
                if (mode == Mode::Done) return true;
                if (mode == Mode::Wait) continue;   // what is queued is fed with the next sound
            }
            if (program.pending.empty()) continue;
            rows = program.take_pending();
            if (position + rows.n > max_rows) {
                result_.length_stop = true;
                return true;
            }
            if (!backend_.step(rows, logits_.data(), err)) return false;
            position += rows.n;
        }
    }

    int32_t sample(TextMask mask, float u, TextPiece& piece) {
        for (int32_t i = 0; i < kTextVocab; ++i) masked_[(size_t) i] = mask_allows(mask, i) ? logits_[(size_t) i] : kNegInf;
        const int32_t id = sample_column(masked_.data(), kTextVocab, request_.sampling, u);
        if (!request_.top_logprobs) return id;
        const float top = *std::max_element(masked_.begin(), masked_.end());
        double sum = 0.0;
        for (const float v : masked_) sum += std::exp((double) v - top);
        const double log_sum = std::log(sum) + top;
        const auto entry = [&](int32_t i) {
            TokenLogprob t;
            t.id = i;
            t.bytes = i >= kBpeOffset && i < kTextEnd ? tokenizer_.bytes(i - kBpeOffset) : special_surface(i);
            t.logprob = (float) (masked_[(size_t) i] - log_sum);
            return t;
        };
        piece.token = entry(id);
        std::vector<int32_t> order((size_t) kTextVocab);
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + *request_.top_logprobs, order.end(), [&](int32_t a, int32_t b) {
            return masked_[(size_t) a] > masked_[(size_t) b] || (masked_[(size_t) a] == masked_[(size_t) b] && a < b);
        });
        for (int i = 0; i < *request_.top_logprobs; ++i) piece.top.push_back(entry(order[(size_t) i]));
        return id;
    }

    const TextTokenizer& tokenizer_;
    const WriteRequest& request_;
    TextBackend& backend_;
    WriteResult& result_;
    std::vector<float> logits_, masked_;
};

}  // namespace

std::string translate_instruction(const std::string& language) { return "Translate the speech into " + language + "."; }

std::vector<std::pair<size_t, size_t>> split_windows(const float* pcm, size_t n, int rate) {
    const size_t window = (size_t) kWindowSeconds * (size_t) rate, tail = (size_t) 30 * (size_t) rate, hop = (size_t) rate / 2;
    std::vector<std::pair<size_t, size_t>> out;
    size_t begin = 0;
    while (n - begin > window) {
        const size_t lo = begin + window - tail;
        size_t quietest = 0;
        double least = std::numeric_limits<double>::infinity();
        for (size_t k = 0; k < tail / hop; ++k) {
            double energy = 0.0;
            for (size_t i = lo + k * hop; i < lo + (k + 1) * hop; ++i) energy += (double) pcm[i] * pcm[i];
            if (energy < least) {
                least = energy;
                quietest = k;
            }
        }
        const size_t cut = lo + quietest * hop + hop / 2;
        out.emplace_back(begin, cut);
        begin = cut;
    }
    out.emplace_back(begin, n);
    return out;
}

bool mask_allows(TextMask mask, int32_t id) {
    if (id >= kFirstText && id < kTextEnd) return true;
    switch (mask) {
        case TextMask::Plain: return id == kEnd;
        case TextMask::Raw: return id == kEos;
        case TextMask::Stream: return id == kEnd || id == kMore;
        case TextMask::Transcript: return id == kEnd || !special_surface(id).empty();
    }
    return false;
}

// --- decoding
std::string StreamDecoder::push(int32_t id) {
    if (id < kBpeOffset || id >= kTextEnd) {
        const std::string surface = special_surface(id);
        return surface.empty() ? "" : flush() + surface;
    }
    held_ += tokenizer_.bytes(id - kBpeOffset);
    size_t cut = held_.size();
    for (size_t back = 1; back <= std::min<size_t>(4, held_.size()); ++back) {
        const unsigned char b = (unsigned char) held_[held_.size() - back];
        if ((b & 0xC0) == 0x80) continue;
        const size_t need = b < 0x80 ? 1 : b >> 5 == 0b110 ? 2 : b >> 4 == 0b1110 ? 3 : b >> 3 == 0b11110 ? 4 : 1;
        if (need > back) cut = held_.size() - back;
        break;
    }
    std::string whole = held_.substr(0, cut);
    held_.erase(0, cut);
    return replace_bad_utf8(whole);
}

std::string StreamDecoder::flush() {
    std::string rest;
    rest.swap(held_);
    return replace_bad_utf8(rest);
}

// --- programs
TextOnce::TextOnce(const TextTokenizer& tokenizer, TextMask mask, int32_t stop, int max_tokens)
    : decoder_(tokenizer), mask_(mask), stop_(stop), left_(max_tokens) {
    max_rows = max_tokens;
}

void TextOnce::on_text(int32_t id, ProgramEvents& events) {
    if (id == stop_) {
        events.text = decoder_.flush();
        events.finished = "stop";
        done_ = true;
        return;
    }
    events.text = decoder_.push(id);
    if (--left_ < 1) {
        events.text += decoder_.flush();
        events.finished = "length";
        done_ = true;
        return;
    }
    pending.push_back(text_row(id));
}

StreamedTranscript::StreamedTranscript(const TextTokenizer& tokenizer, int rows) : decoder_(tokenizer) { max_rows = rows; }

Mode StreamedTranscript::mode() { return done_ ? Mode::Done : waiting_ ? Mode::Wait : Mode::Text; }

void StreamedTranscript::hear(ContextAudio sound, bool last) {
    if (sound.frames < 1) {
        if (!last) return;
        if (chunks_ == 0) {   // nothing was ever heard
            done_ = true;
            return;
        }
        pending.push_back(text_row(kMore));
        pending.push_back(text_row(kEot));
        left_ = 64;
    } else {
        if (chunks_ > 0) pending.push_back(text_row(kMore));
        pending.push_back(text_row(kAudio));
        CtxSegment c;
        c.row = (int) pending.size();
        c.x = kHeardLatentsPerRow;
        c.rows = (sound.frames + c.x - 1) / c.x;
        c.frames = sound.frames;
        c.latents = std::move(sound.latents);
        for (int i = 0; i < c.rows; ++i) pending.push_back(text_row(kTextPad));
        left_ = 64 + (12 * c.frames + 14) / 15;
        pending_ctx.push_back(std::move(c));
        if (last) pending.push_back(text_row(kEot));
        if (chunks_++ == 0) pending.push_back(text_row(kAssistant));
    }
    closing_ = last;
    waiting_ = false;
}

void StreamedTranscript::on_text(int32_t id, ProgramEvents& events) {
    --left_;
    const bool stop = id == kEnd || id == kMore;
    if (!stop) {
        events.text = decoder_.push(id);
        pending.push_back(text_row(id));   // fed even when the budget is out: the next sound follows it
        if (left_ > 0) return;
    }
    if (!closing_) {
        waiting_ = true;
        return;
    }
    events.text += decoder_.flush();
    events.finished = stop ? "stop" : "length";
    pending.clear();
    done_ = true;
}

// --- prompts
Prompt write_prompt(const TextTokenizer& tokenizer, const WriteRequest& r, const ContextAudio* window, const std::string& context) {
    Prompt prompt;
    auto& ops = prompt.ops;
    const auto words = [&](const std::string& text) { add_ids(ops, chat_text_ids(tokenizer, " " + text)); };
    switch (r.task) {
        case WriteTask::Transcribe: {
            if (!window) throw_invalid("there is no sound to transcribe");
            ops.push_back(text_op({kSystem, kTaskAsr}));
            if (r.pauses) ops.push_back(text_op({kPauses}));
            for (const std::string& text : instructions_of(tokenizer, r, context)) words(text);
            ops.push_back(text_op({kUser, kAudio}));
            ops.push_back(ctx_op(*window, kHeardLatentsPerRow));
            ops.push_back(text_op({kAssistant}));
            const int budget = 64 + (12 * window->frames + 14) / 15;   // twelve tokens a second of sound
            prompt.program = std::make_unique<TextOnce>(tokenizer, TextMask::Transcript, kEnd, r.max_tokens.value_or(budget));
            return prompt;
        }
        case WriteTask::TranscribeStream:
            ops.push_back(text_op({kSystem, kTaskAsr, kStream}));
            for (const std::string& text : instructions_of(tokenizer, r, "")) words(text);
            ops.push_back(text_op({kUser}));
            prompt.program = std::make_unique<StreamedTranscript>(tokenizer, kMaxRows);
            return prompt;
        case WriteTask::Chat:
        case WriteTask::Caption: {
            if (r.turns.empty() || !r.turns.back().user) throw_invalid("the last turn must be the user's");
            ops.push_back(text_op({kSystem, r.task == WriteTask::Chat ? kTaskChat : kTaskCaption}));
            const std::string system = stripped(r.system);
            if (!system.empty()) {
                if (r.task != WriteTask::Chat) throw_invalid("a caption takes no system text");
                std::vector<int32_t> ids = chat_text_ids(tokenizer, " " + system);
                if (ids.size() > (size_t) kSystemTokens) throw_invalid("the system text takes %zu tokens; at most %d", ids.size(), kSystemTokens);
                add_ids(ops, std::move(ids));
            }
            for (const WriteTurn& turn : r.turns) {
                ops.push_back(text_op({turn.user ? kUser : kAssistant}));
                std::string said;
                for (const WritePart& part : turn.parts) {
                    if (!turn.user) {
                        if (part.sound.frames > 0) throw_invalid("an answer in the conversation is text");
                        said += part.text;
                    } else if (part.sound.frames > 0) {
                        ops.push_back(text_op({kAudio}));
                        ops.push_back(ctx_op(part.sound, kHeardLatentsPerRow));
                    } else {
                        words(stripped(part.text));
                    }
                }
                if (turn.user) continue;
                add_ids(ops, chat_text_ids(tokenizer, stripped(said)));
                ops.push_back(text_op({kEnd}));
            }
            ops.push_back(text_op({kAssistant}));
            prompt.program = std::make_unique<TextOnce>(tokenizer, TextMask::Plain, kEnd, r.max_tokens.value_or(1024));
            return prompt;
        }
        case WriteTask::Complete:
            ops.push_back(text_op({kBos}));
            add_ids(ops, text_ids(tokenizer, r.text));
            prompt.program = std::make_unique<TextOnce>(tokenizer, TextMask::Raw, kEos, r.max_tokens.value_or(256));
            return prompt;
    }
    throw_invalid("an unknown text task");
}

WriteResult write(const TextTokenizer& tokenizer, const WriteRequest& request, TextBackend& backend) {
    WriteResult result;
    try {
        if (!Writer(tokenizer, request, backend, result).run(result.error) && result.status == WriteStatus::Done)
            result.status = WriteStatus::Failed;
    } catch (const std::invalid_argument& e) {
        result.status = WriteStatus::BadRequest;
        result.error = e.what();
    } catch (const std::exception& e) {
        result.status = WriteStatus::Failed;
        result.error = e.what();
    }
    return result;
}

}  // namespace basalt::models::zonos3
