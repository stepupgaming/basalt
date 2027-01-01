// src/models/zonos3/request.cpp - the requests of --serve as they come over stdin (request.hpp).
#include "models/zonos3/request.hpp"

#include "basalt/log.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <optional>
#include <stdexcept>

namespace basalt::models::zonos3 {
namespace {

using core::Json;

[[noreturn]] void refuse(const std::string& why) { throw std::invalid_argument(why); }

double number(const Json& v, const std::string& key, double low, double high, bool whole = false) {
    const double x = v.is_number() ? v.num() : NAN;
    if (!(x >= low && x <= high) || (whole && x != std::floor(x))) refuse(key + " is out of range");
    return x;
}
const std::string& text(const Json& v, const std::string& key) {
    if (!v.is_string()) refuse(key + " is not text");
    return v.s;
}
bool flag(const Json& v, const std::string& key) {
    if (v.type != Json::Type::Bool) refuse(key + " is not true or false");
    return v.b;
}
const std::vector<Json>& items(const Json& v, const std::string& key) {
    if (!v.is_array()) refuse(key + " is not a list");
    if (v.count > v.items.size()) refuse(key + " has more than " + std::to_string(v.items.size()) + " entries");
    return v.items;
}
std::vector<std::string> texts(const Json& v, const std::string& key) {
    std::vector<std::string> out;
    for (const Json& one : items(v, key)) out.push_back(text(one, key));
    return out;
}
/// A member that is there and not null.
const Json* member(const Json& j, const char* key) {
    const Json* v = j.get(key);
    return v && v->type != Json::Type::Null ? v : nullptr;
}

/// The samples sent with a request, handed out one sound after another.
class Samples {
public:
    explicit Samples(const std::vector<float>& all) : all_(all) {}
    std::vector<float> take(const Json& count) {
        const size_t n = (size_t) number(count, "samples", 1, (double) (all_.size() - taken_), true);
        const auto from = all_.begin() + (std::ptrdiff_t) taken_;
        taken_ += n;
        return {from, from + (std::ptrdiff_t) n};
    }
    void done() const {
        if (taken_ != all_.size()) refuse("the sounds do not add up to the samples sent");
    }

private:
    const std::vector<float>& all_;
    size_t taken_ = 0;
};

bool read_sampling(const std::string& key, const Json& v, Sampling& s, uint32_t& seed) {
    if (key == "seed") seed = (uint32_t) number(v, key, 0, 4294967295.0, true);
    else if (key == "temperature") s.temperature = (float) number(v, key, 0, 10);
    else if (key == "top_k") s.top_k = (int) number(v, key, 0, 1e9, true);
    else if (key == "top_p") s.top_p = (float) number(v, key, 0, 1);
    else if (key == "repetition_penalty") s.repetition_penalty = (float) number(v, key, 0.01, 100);
    else return false;
    return true;
}

}  // namespace

Sampling speech_sampling(const Options& o) {
    Sampling s;
    s.temperature = o.greedy ? 0.0f : o.temperature;
    s.top_k = o.top_k;
    s.top_p = o.top_p;
    return s;
}

void read_speech(const Json& j, const std::vector<float>& samples, Ask& ask) {
    if (!j.is_object()) refuse("the request is not an object");
    SpeechRequest& r = ask.speech;
    Samples sounds(samples);
    // The members come sorted by name, the samples with the voices first: so the voices are read before the rest.
    if (const Json* voices = member(j, "voices"))
        for (const Json& one : items(*voices, "voices")) {
            const Json* n = member(one, "samples");
            if (!n) refuse("a voice has no samples");
            VoiceSound sound;
            sound.pcm = sounds.take(*n);
            if (const Json* said = member(one, "transcript")) sound.transcript = text(*said, "transcript");
            ask.voices.push_back(std::move(sound));
        }
    for (const auto& [key, v] : j.members) {
        if (v.type == Json::Type::Null || key == "voices" || read_sampling(key, v, r.sampling, r.seed)) continue;
        if (key == "task") {
            const std::string& task = text(v, key);
            if (task == "live") r.task = SpeechTask::Live;
            else if (task == "generate") r.task = SpeechTask::Generate;
            else if (task == "continue") r.task = SpeechTask::Continue;
            else if (task != "speak") refuse("unknown task " + task);
        } else if (key == "text") r.text = text(v, key);
        else if (key == "language") r.spell = speller(text(v, key));
        else if (key == "samples") ask.recording = sounds.take(v);
        else if (key == "pauses") r.pauses = flag(v, key);
        else if (key == "max_frames") r.max_frames = (int) number(v, key, 1, kMaxFrames, true);
        else if (key == "chunk_size") r.chunk_size = (int) number(v, key, 1, 1e6, true);
        else if (key == "instructions") r.instructions = texts(v, key);
        else if (key == "reference_cfg") r.guidance.reference = (float) number(v, key, 1, 5);
        else if (key == "instruction_cfg") r.guidance.instruction = (float) number(v, key, 1, 5);
        else if (key == "tag_cfg") r.guidance.tag = (float) number(v, key, 1, 5);
        else if (key == "lookahead") r.live.lookahead = (int) number(v, key, 0, kMaxLookahead, true);
        else if (key == "speaker") r.live.speaker = (int) number(v, key, 1, 16, true);
        else if (key == "history") {
            for (const Json& one : items(v, key)) {
                HistoryTurn turn;
                if (const Json* said = member(one, "text")) turn.text = text(*said, "history.text");
                if (const Json* who = member(one, "speaker")) turn.speaker = (int) number(*who, "history.speaker", 1, 16, true);
                if (const Json* n = member(one, "samples")) ask.sounds.push_back({r.history.size(), 0, sounds.take(*n)});
                r.history.push_back(std::move(turn));
            }
        } else refuse("unknown field " + key);
    }
    sounds.done();
}

void read_words(const Json& j, const std::vector<float>& samples, Ask& ask) {
    if (!j.is_object()) refuse("the request is not an object");
    WriteRequest& r = ask.words;
    Samples sounds(samples);
    std::string translate;
    for (const auto& [key, v] : j.members) {
        if (v.type == Json::Type::Null || read_sampling(key, v, r.sampling, r.seed)) continue;
        if (key == "task") {
            const std::string& task = text(v, key);
            if (task == "transcribe") r.task = WriteTask::Transcribe;
            else if (task == "transcribe_stream") r.task = WriteTask::TranscribeStream;
            else if (task == "chat") r.task = WriteTask::Chat;
            else if (task == "caption") r.task = WriteTask::Caption;
            else if (task == "complete") r.task = WriteTask::Complete;
            else refuse("unknown task " + task);
        } else if (key == "samples") ask.recording = sounds.take(v);
        else if (key == "instructions") r.instructions = texts(v, key);
        else if (key == "translate") translate = text(v, key);
        else if (key == "context") r.context = text(v, key);
        else if (key == "speaker_labels") r.speaker_labels = flag(v, key);
        else if (key == "pauses") r.pauses = flag(v, key);
        else if (key == "system") r.system = text(v, key);
        else if (key == "text") r.text = text(v, key);
        else if (key == "max_tokens") r.max_tokens = (int) number(v, key, 1, kMaxRows, true);
        else if (key == "top_logprobs") r.top_logprobs = (int) number(v, key, 0, kMaxTopLogprobs, true);
        else if (key == "turns") {
            for (const Json& one : items(v, key)) {
                WriteTurn turn;
                if (const Json* user = member(one, "user")) turn.user = flag(*user, "user");
                if (const Json* parts = member(one, "parts"))
                    for (const Json& p : items(*parts, "parts")) {
                        WritePart part;
                        if (const Json* said = member(p, "text")) part.text = text(*said, "part.text");
                        else if (const Json* n = member(p, "samples")) ask.sounds.push_back({r.turns.size(), turn.parts.size(), sounds.take(*n)});
                        else refuse("a part is neither text nor sound");
                        turn.parts.push_back(std::move(part));
                    }
                r.turns.push_back(std::move(turn));
            }
        } else refuse("unknown field " + key);
    }
    if (!translate.empty()) r.instructions.push_back(translate_instruction(translate));
    sounds.done();
}

// ---- the inbox

bool Inbox::next(Ask& out) {
    std::unique_lock lock(m_);
    arrived_.wait(lock, [&] { return closed_ || !asks_.empty(); });
    if (asks_.empty()) return false;
    out = std::move(asks_.front());
    asks_.pop_front();
    return true;
}

bool Inbox::text(uint64_t number, bool wait, std::string& out) {
    std::unique_lock lock(m_);
    const auto over = [&] { return stopped(number) || number != number_; };
    if (wait) arrived_.wait(lock, [&] { return over() || fed_.end || !fed_.text.empty(); });
    if (over()) return true;
    out.append(fed_.text);
    fed_.text.clear();
    return fed_.end;
}

bool Inbox::sound(uint64_t number, std::vector<float>& out) {
    std::unique_lock lock(m_);
    const auto over = [&] { return stopped(number) || number != number_; };
    arrived_.wait(lock, [&] { return over() || fed_.end || !fed_.sounds.empty(); });
    if (over()) return true;
    if (!fed_.sounds.empty()) {
        out = std::move(fed_.sounds.front());
        fed_.sounds.pop_front();
    }
    return fed_.end && fed_.sounds.empty();
}

void Inbox::feed(const Json& j, std::vector<float> samples) {
    std::lock_guard lock(m_);
    if (const Json* more = member(j, "text"); more && more->is_string()) fed_.text += more->s;
    if (!samples.empty()) fed_.sounds.push_back(std::move(samples));
    if (const Json* end = member(j, "end"); end && end->b) fed_.end = true;
    arrived_.notify_all();
}

void Inbox::read() {
    constexpr uint64_t kMostBytes = 1ull << 30;
    const auto line = [](std::string& out) {
        out.clear();
        for (int c; (c = std::getchar()) != EOF; out.push_back((char) c))
            if (c == '\n') return true;
        return false;
    };
    for (std::string l; line(l);) {
        if (!l.empty() && l.back() == '\r') l.pop_back();
        if (l == "QUIT") break;
        if (l == "STOP") {
            std::lock_guard lock(m_);
            stopped_ = number_;
            arrived_.notify_all();
            continue;
        }
        const size_t space = l.find(' ');
        const std::string verb = l.substr(0, space);
        char* json = nullptr;
        uint64_t bytes = 0;
        if (space != std::string::npos && (verb == "SPEAK" || verb == "WRITE" || verb == "FEED")) bytes = std::strtoull(l.c_str() + space + 1, &json, 10);
        if (!json || *json != ' ' || bytes % sizeof(float) != 0 || bytes > kMostBytes) {
            log::error("basalt zonos3", "the input is not a request: %.80s", l.c_str());
            break;   // where the next request starts is unknown
        }
        std::vector<float> samples((size_t) bytes / sizeof(float));
        if (std::fread(samples.data(), 1, (size_t) bytes, stdin) != bytes) break;
        for (float& v : samples)
            if (!std::isfinite(v)) v = 0.0f;
        Ask ask;
        ask.writes = verb == "WRITE";
        ask.speech.sampling = speech_sampling(defaults_);
        ask.speech.seed = ask.words.seed = (uint32_t) defaults_.seed;
        Json j;
        const bool parsed = core::parse_json(json, l.size() - (size_t) (json - l.c_str()), j, ask.bad);
        if (verb == "FEED") {
            feed(j, std::move(samples));
            continue;
        }
        try {
            if (parsed) ask.writes ? read_words(j, samples, ask) : read_speech(j, samples, ask);
        } catch (const std::invalid_argument& e) {
            ask.bad = e.what();
        }
        std::lock_guard lock(m_);
        ask.number = ++number_;
        fed_ = {};
        asks_.push_back(std::move(ask));
        arrived_.notify_all();
    }
    std::lock_guard lock(m_);
    stopped_ = UINT64_MAX;   // nobody is left to hear it
    closed_ = true;
    arrived_.notify_all();
}

std::string json_text(const std::string& s) {
    std::string out = "\"";
    for (const char c : s) {
        if (c == '"' || c == '\\') (out += '\\') += c;
        else if ((unsigned char) c < 0x20) {
            char code[8];
            std::snprintf(code, sizeof(code), "\\u%04x", (unsigned) c);
            out += code;
        } else out += c;
    }
    return out += '"';
}

}  // namespace basalt::models::zonos3
