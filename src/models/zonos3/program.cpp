// src/models/zonos3/program.cpp - ZONOS 3 on the command line and behind the server.
//
// --serve reads requests from stdin, one at a time:
//   SPEAK <bytes> <json>\n   <bytes> bytes follow: the voices' samples one after another, 44.1 kHz mono f32.
//       {"text", "voices": [{"samples", "transcript"}], "instructions": [..], "pauses", "seed", "temperature", "top_k",
//        "top_p", "repetition_penalty", "max_frames", "chunk_size", "language"}; all but the text may be left out
//   STOP\n                   ends the requests sent so far
//   QUIT\n                   or the end of the input: no more requests
// and answers on stdout: READY <context> once; for a request AUDIO <bytes>\n and that much 16-bit PCM any number of times,
// then DONE {"frames", "chunks", "reason": "stop"|"length"|"cancelled"}, or BAD <why> (the request) or ERR <why>.
#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"
#include "basalt/model/shipped_profile.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "models/zonos3/adapter.hpp"
#include "models/zonos3/engine.hpp"
#include "models/zonos3/options.hpp"
#include "models/zonos3/wav.hpp"

#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace basalt::models::zonos3 {
namespace {

constexpr const char* kArea = "basalt zonos3";
using Clock = std::chrono::steady_clock;

double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

struct Ask {
    SpeechRequest request;
    std::vector<VoiceSound> voices;
    std::string bad;       ///< why it cannot be spoken
    uint64_t number = 0;
};

Sampling sampling_of(const Options& o) {
    Sampling s;
    s.temperature = o.greedy ? 0.0f : o.temperature;
    s.top_k = o.top_k;
    s.top_p = o.top_p;
    return s;
}

bool read_file(const std::string& path, std::vector<uint8_t>& out) {
    std::FILE* f = platform::open_file_utf8(path, "rb");
    if (!f) return false;
    uint8_t part[65536];
    for (size_t n; (n = std::fread(part, 1, sizeof(part), f)) > 0;) out.insert(out.end(), part, part + n);
    const bool ok = !std::ferror(f);
    std::fclose(f);
    return ok;
}

/// Speaks and logs the request's speed.
SpeechResult timed(SpeechEngine& engine, const Ask& ask, const SpeechEngine::Sound& sound, const std::function<bool()>& cancelled) {
    const auto t0 = Clock::now();
    double first = 0;
    const SpeechResult r = engine.speak(ask.request, ask.voices, [&](const float* pcm, size_t n) {
        if (first == 0) first = since(t0);
        return sound(pcm, n);
    }, cancelled);
    const double s = since(t0), spoken = (double) r.frames / kFrameRate;
    if (r.frames > 0)
        log::info(kArea, "%.1f s of speech in %.1f s (%.1f times real time), first sound after %.2f s; model %.1f s, sound %.1f s", spoken, s,
                  spoken / s, first, engine.times().model, engine.times().sound);
    return r;
}

int speak_once(SpeechEngine& engine, const Options& o) {
    Ask ask;
    ask.request.sampling = sampling_of(o);
    ask.request.seed = (uint32_t) o.seed;
    ask.request.instructions = o.instructions;
    ask.request.text = o.text;
    if (!o.text_file.empty()) {
        std::vector<uint8_t> text;
        if (!read_file(o.text_file, text)) {
            log::error("basalt", "cannot read %s", o.text_file.c_str());
            return 2;
        }
        ask.request.text.assign(text.begin(), text.end());
    }
    for (const Options::Voice& v : o.voices) {
        std::vector<uint8_t> file;
        VoiceSound sound;
        std::string err = "cannot be read";
        if (!read_file(v.path, file) || !parse_wav(file, sound.pcm, err)) {
            log::error("basalt", "--voice %s: %s", v.path.c_str(), err.c_str());
            return 2;
        }
        sound.transcript = v.transcript;
        ask.voices.push_back(std::move(sound));
    }
    std::vector<uint8_t> spoken;
    const SpeechResult r = timed(engine, ask, [&](const float* pcm, size_t n) {
        const auto part = to_pcm16(pcm, n);
        spoken.insert(spoken.end(), part.begin(), part.end());
        return true;
    }, [] { return false; });
    if (r.status != SpeechStatus::Done) {
        log::error("basalt", "%s", r.error.c_str());
        return r.status == SpeechStatus::BadRequest ? 2 : 1;
    }
    if (r.length_stop) log::warn(kArea, "the speech was cut at its longest length");
    const std::vector<uint8_t> wav = make_wav(spoken);
    std::FILE* f = platform::open_file_utf8(o.out, "wb");
    const bool written = f && std::fwrite(wav.data(), 1, wav.size(), f) == wav.size();
    if ((f && std::fclose(f) != 0) || !written) {
        log::error("basalt", "cannot write %s", o.out.c_str());
        return 1;
    }
    return 0;
}

// ---- serving

std::string one_line(std::string s) {
    for (char& c : s)
        if (c == '\n' || c == '\r') c = ' ';
    return s;
}

/// The request's own fields over the start's defaults; throws std::invalid_argument.
void read_request(const core::Json& j, const std::vector<float>& samples, Ask& ask) {
    const auto refuse = [](const std::string& why) { throw std::invalid_argument(why); };
    if (!j.is_object()) refuse("the request is not an object");
    const auto number = [&](const core::Json& v, const std::string& key, double low, double high, bool whole) {
        const double x = v.is_number() ? v.num() : NAN;
        if (!(x >= low && x <= high) || (whole && x != std::floor(x))) refuse(key + " is out of range");
        return x;
    };
    const auto text = [&](const core::Json& v, const std::string& key) {
        if (!v.is_string()) refuse(key + " is not text");
        return v.s;
    };
    const auto items = [&](const core::Json& v, const std::string& key) -> const std::vector<core::Json>& {
        if (!v.is_array()) refuse(key + " is not a list");
        if (v.count > v.items.size()) refuse(key + " has too many entries");
        return v.items;
    };
    SpeechRequest& r = ask.request;
    size_t taken = 0;
    for (const auto& [key, v] : j.members) {
        if (v.type == core::Json::Type::Null) continue;
        if (key == "text") r.text = text(v, key);
        else if (key == "language") r.language = text(v, key);
        else if (key == "pauses") r.pauses = v.b;
        else if (key == "seed") r.seed = (uint32_t) number(v, key, 0, 4294967295.0, true);
        else if (key == "temperature") r.sampling.temperature = (float) number(v, key, 0, 10, false);
        else if (key == "top_k") r.sampling.top_k = (int) number(v, key, 0, 1e9, true);
        else if (key == "top_p") r.sampling.top_p = (float) number(v, key, 0, 1, false);
        else if (key == "repetition_penalty") r.sampling.repetition_penalty = (float) number(v, key, 0.01, 100, false);
        else if (key == "max_frames") r.max_frames = (int) number(v, key, 1, kMaxFrames, true);
        else if (key == "chunk_size") r.chunk_size = (int) number(v, key, 1, 1e6, true);
        else if (key == "instructions") {
            for (const core::Json& one : items(v, key)) r.instructions.push_back(text(one, key));
        } else if (key == "voices") {
            for (const core::Json& one : items(v, key)) {
                const core::Json* n = one.get("samples");
                if (!n) refuse("a voice has no samples");
                const size_t count = (size_t) number(*n, "samples", 1, (double) (samples.size() - taken), true);
                VoiceSound sound;
                sound.pcm.assign(samples.begin() + (ptrdiff_t) taken, samples.begin() + (ptrdiff_t) (taken + count));
                taken += count;
                if (const core::Json* said = one.get("transcript"); said && said->type != core::Json::Type::Null)
                    sound.transcript = text(*said, "transcript");
                ask.voices.push_back(std::move(sound));
            }
        } else {
            refuse("unknown field " + key);
        }
    }
    if (taken != samples.size()) refuse("the voices do not add up to the samples sent");
}

/// Reads the requests while one is being spoken, so that STOP reaches it.
class Inbox {
public:
    explicit Inbox(const Options& o) : defaults_(o), reader_([this] { read(); }) {}
    ~Inbox() { reader_.join(); }

    bool next(Ask& out) {
        std::unique_lock lock(m_);
        arrived_.wait(lock, [&] { return closed_ || !asks_.empty(); });
        if (asks_.empty()) return false;
        out = std::move(asks_.front());
        asks_.pop_front();
        return true;
    }
    bool stopped(uint64_t number) const { return number <= stopped_.load(); }

private:
    static bool line(std::string& out) {
        out.clear();
        for (int c; (c = std::getchar()) != EOF; out.push_back((char) c))
            if (c == '\n') return true;
        return false;
    }
    void read() {
        constexpr uint64_t kMostBytes = 1ull << 30;
        uint64_t number = 0;
        for (std::string l; line(l);) {
            if (!l.empty() && l.back() == '\r') l.pop_back();
            if (l == "QUIT") break;
            if (l == "STOP") {
                stopped_ = number;
                continue;
            }
            char* json = nullptr;
            const uint64_t bytes = l.rfind("SPEAK ", 0) == 0 ? std::strtoull(l.c_str() + 6, &json, 10) : 0;
            if (!json || *json != ' ' || bytes % sizeof(float) != 0 || bytes > kMostBytes) {
                log::error(kArea, "the input is not a request: %.80s", l.c_str());
                break;   // where the next request starts is unknown
            }
            std::vector<float> samples((size_t) bytes / sizeof(float));
            if (std::fread(samples.data(), 1, (size_t) bytes, stdin) != bytes) break;
            Ask ask;
            ask.number = ++number;
            ask.request.sampling = sampling_of(defaults_);
            ask.request.seed = (uint32_t) defaults_.seed;
            core::Json j;
            try {
                if (core::parse_json(json, l.size() - (size_t) (json - l.c_str()), j, ask.bad)) read_request(j, samples, ask);
            } catch (const std::invalid_argument& e) {
                ask.bad = e.what();
            }
            std::lock_guard lock(m_);
            asks_.push_back(std::move(ask));
            arrived_.notify_one();
        }
        stopped_ = UINT64_MAX;   // nobody is left to hear it
        std::lock_guard lock(m_);
        closed_ = true;
        arrived_.notify_one();
    }

    const Options& defaults_;
    std::mutex m_;
    std::condition_variable arrived_;
    std::deque<Ask> asks_;
    bool closed_ = false;
    std::atomic<uint64_t> stopped_{0};
    std::thread reader_;
};

int serve(SpeechEngine& engine, const Options& o) {
    platform::stop_memory_watchdog();
    std::printf("READY %lld\n", (long long) o.max_context);
    std::fflush(stdout);
    Inbox inbox(o);
    for (Ask ask; inbox.next(ask); ask = {}, std::fflush(stdout)) {
        if (!ask.bad.empty()) {
            std::printf("BAD %s\n", one_line(ask.bad).c_str());
            continue;
        }
        const SpeechResult r = timed(engine, ask, [](const float* pcm, size_t n) {
            const auto part = to_pcm16(pcm, n);
            return std::printf("AUDIO %zu\n", part.size()) > 0 && std::fwrite(part.data(), 1, part.size(), stdout) == part.size() &&
                   std::fflush(stdout) == 0;
        }, [&] { return inbox.stopped(ask.number); });
        if (r.status == SpeechStatus::BadRequest) std::printf("BAD %s\n", one_line(r.error).c_str());
        else if (r.status == SpeechStatus::Failed) std::printf("ERR %s\n", one_line(r.error).c_str());
        else
            std::printf("DONE {\"frames\": %d, \"chunks\": %d, \"reason\": \"%s\"}\n", r.frames, r.chunks,
                        r.status == SpeechStatus::Cancelled ? "cancelled" : r.length_stop ? "length" : "stop");
    }
    return 0;
}

}  // namespace

int run_speech(const Options& o) {
    if (o.gpu_plan) {
        log::error("basalt", "--gpu-plan: a speech model has no plan");
        return 2;
    }
    core::ModelFile file;
    std::string err;
    EngineOptions e;
    e.context = o.max_context;
    e.keep_free = (uint64_t) std::max(0, o.vram_reserve_mib) << 20;
    e.expert_profile = o.expert_profile;
    e.expert_profile_save = o.expert_profile_save;
    SpeechEngine engine;
    bool ok = file.open(o.model, err) && file.load_meta(err) &&
              model::resolve_shipped_profile(file.meta(), *make_adapter(), platform::install_root() + "/data/profiles", e.expert_profile, err);
    if (ok) {
        log::info(kArea, "expert profile: %s", e.expert_profile.empty() ? "none" : e.expert_profile.c_str());
        ok = engine.load(file, e, err);
    }
    if (!ok) {
        log::error("basalt", "%s", err.c_str());
        return 1;
    }
    const int code = o.serve ? serve(engine, o) : speak_once(engine, o);
    if (!o.expert_profile_save.empty()) {
        if (engine.save_profile(err)) log::info(kArea, "expert profile saved to %s", o.expert_profile_save.c_str());
        else log::warn(kArea, "the expert profile was not saved: %s", err.c_str());
    }
    return code;
}

}  // namespace basalt::models::zonos3
