// src/models/zonos3/program.cpp - ZONOS 3 on the command line and behind the server.
//
// --serve reads requests from stdin, one at a time. Each is a line, then <bytes> bytes: the request's sounds one after
// another, 44.1 kHz mono f32. Fields but a request's text or sounds may be left out; request.cpp reads them.
//   SPEAK <bytes> <json>\n   answered in sound: {"task": "speak"|"live"|"generate"|"continue", "text", "samples" (of the
//                            recording to continue), "voices": [{"samples", "transcript"}], "instructions": [..],
//                            "history": [{"text", "speaker", "samples"}], "pauses", "language", "max_frames", "chunk_size",
//                            "reference_cfg", "instruction_cfg", "tag_cfg", "lookahead", "speaker", "seed", "temperature",
//                            "top_k", "top_p", "repetition_penalty"}
//   WRITE <bytes> <json>\n   answered in text: {"task": "transcribe"|"transcribe_stream"|"chat"|"caption"|"complete",
//                            "samples", "instructions": [..], "translate", "context", "speaker_labels", "pauses", "system",
//                            "turns": [{"user", "parts": [{"text"} or {"samples"}]}], "text", "max_tokens", "top_logprobs",
//                            and the sampling as above}
//   FEED <bytes> <json>\n    more for the request sent last: {"text"} to speak for a live one, a stretch of sound for a
//                            transcribe_stream; "end": true with or after the last
//   STOP\n                   ends the requests sent so far
//   QUIT\n                   or the end of the input: no more requests
// and answers on stdout: READY <context> once; for a request any number of AUDIO <bytes>\n and that much 16-bit PCM, or of
// TEXT {"text", "token": {"bytes", "logprob"}, "top": [..]}, then DONE {"reason": "stop"|"length"|"cancelled", and "frames",
// "chunks" or "prompt_rows", "tokens"}, or BAD <why> (the request) or ERR <why>. A token's bytes are in hex.
#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"
#include "basalt/model/shipped_profile.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "models/zonos3/adapter.hpp"
#include "models/zonos3/engine.hpp"
#include "models/zonos3/options.hpp"
#include "models/zonos3/request.hpp"
#include "models/zonos3/wav.hpp"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace basalt::models::zonos3 {
namespace {

constexpr const char* kArea = "basalt zonos3";
using Clock = std::chrono::steady_clock;

double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

bool read_file(const std::string& path, std::vector<uint8_t>& out) {
    std::FILE* f = platform::open_file_utf8(path, "rb");
    if (!f) return false;
    uint8_t part[65536];
    for (size_t n; (n = std::fread(part, 1, sizeof(part), f)) > 0;) out.insert(out.end(), part, part + n);
    const bool ok = !std::ferror(f);
    std::fclose(f);
    return ok;
}
bool read_sound(const char* flag, const std::string& path, std::vector<float>& pcm) {
    std::vector<uint8_t> file;
    std::string err = "cannot be read";
    if (read_file(path, file) && parse_wav(file, pcm, err)) return true;
    log::error("basalt", "%s %s: %s", flag, path.c_str(), err.c_str());
    return false;
}

/// Speaks and logs the request's speed.
SpeechResult timed(SpeechEngine& engine, const Ask& ask, const SpeechEngine::Sound& sound, const std::function<bool()>& cancelled,
                   const SpeechEngine::MoreText& more = {}) {
    const auto t0 = Clock::now();
    double first = 0;
    const SpeechResult r = engine.speak(ask.speech, ask.voices, ask.recording, ask.sounds, [&](const float* pcm, size_t n) {
        if (first == 0) first = since(t0);
        return sound(pcm, n);
    }, cancelled, more);
    const double s = since(t0), spoken = (double) r.frames / kFrameRate;
    if (r.frames > 0)
        log::info(kArea, "%.1f s of sound in %.1f s (%.1f times real time), first sound after %.2f s; model %.1f s, sound %.1f s", spoken, s,
                  spoken / s, first, engine.times().model, engine.times().sound);
    return r;
}

/// Writes and logs the request's speed.
WriteResult timed(SpeechEngine& engine, const Ask& ask, const SpeechEngine::Words& words, const std::function<bool()>& cancelled,
                  const SpeechEngine::MoreSound& more = {}) {
    const auto t0 = Clock::now();
    double first = 0;
    const WriteResult r = engine.write(ask.words, ask.recording, ask.sounds, [&](const TextPiece& piece) {
        if (first == 0) first = since(t0);
        return words(piece);
    }, cancelled, more);
    const double s = since(t0);
    if (r.tokens > 0)
        log::info(kArea, "%d tokens in %.1f s, the first after %.2f s; %d rows read, model %.1f s, hearing %.1f s", r.tokens, s, first,
                  r.prompt_rows, engine.times().model, engine.times().sound);
    if (!ask.recording.empty())
        log::info(kArea, "%.1f s of sound heard %.1f times faster than it lasts", (double) ask.recording.size() / kSampleRate,
                  (double) ask.recording.size() / kSampleRate / s);
    return r;
}

int write_once(SpeechEngine& engine, const Options& o) {
    Ask ask;
    if (!read_sound("--hear", o.hear, ask.recording)) return 2;
    ask.words.instructions = o.instructions;
    ask.words.seed = (uint32_t) o.seed;
    if (!o.translate.empty()) ask.words.instructions.push_back(translate_instruction(o.translate));
    if (!o.text.empty()) {
        ask.words.task = WriteTask::Chat;
        ask.words.turns = {{true, {WritePart{}, WritePart{o.text, {}}}}};
        ask.sounds.push_back({0, 0, std::move(ask.recording)});
        ask.recording.clear();
    }
    const WriteResult r = timed(engine, ask, [](const TextPiece& piece) {
        return std::fwrite(piece.text.data(), 1, piece.text.size(), stdout) == piece.text.size() && std::fflush(stdout) == 0;
    }, [] { return false; });
    std::printf("\n");
    if (r.status != WriteStatus::Done) {
        log::error("basalt", "%s", r.error.c_str());
        return r.status == WriteStatus::BadRequest ? 2 : 1;
    }
    if (r.length_stop) log::warn(kArea, "the text was cut at its longest length");
    return 0;
}

int speak_once(SpeechEngine& engine, const Options& o) {
    Ask ask;
    ask.speech.sampling = speech_sampling(o);
    ask.speech.seed = (uint32_t) o.seed;
    ask.speech.instructions = o.instructions;
    ask.speech.text = o.text;
    if (!o.text_file.empty()) {
        std::vector<uint8_t> text;
        if (!read_file(o.text_file, text)) {
            log::error("basalt", "cannot read %s", o.text_file.c_str());
            return 2;
        }
        ask.speech.text.assign(text.begin(), text.end());
    }
    if (!o.extend.empty()) {
        if (!read_sound("--extend", o.extend, ask.recording)) return 2;
        ask.speech.task = SpeechTask::Continue;
    }
    try {
        ask.speech.spell = speller(o.language);
    } catch (const std::invalid_argument& e) {
        log::error("basalt", "--language: %s", e.what());
        return 2;
    }
    for (const Options::Voice& v : o.voices) {
        VoiceSound sound;
        if (!read_sound("--voice", v.path, sound.pcm)) return 2;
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

std::string token_json(const TokenLogprob& t) {
    std::string out = "{\"bytes\": \"";
    char part[48];
    for (const char c : t.bytes) {
        std::snprintf(part, sizeof(part), "%02x", (unsigned) (unsigned char) c);
        out += part;
    }
    std::snprintf(part, sizeof(part), "\", \"logprob\": %.6f}", std::max(t.logprob, -9999.0f));   // JSON has no infinity
    return out += part;
}
bool send_text(const TextPiece& piece) {
    if (piece.text.empty() && !piece.token) return true;
    std::string line = "TEXT {\"text\": " + json_text(piece.text);
    if (piece.token) {
        line += ", \"token\": " + token_json(*piece.token) + ", \"top\": [";
        for (size_t i = 0; i < piece.top.size(); ++i) line += (i ? ", " : "") + token_json(piece.top[i]);
        line += "]";
    }
    line += "}\n";
    return std::fwrite(line.data(), 1, line.size(), stdout) == line.size() && std::fflush(stdout) == 0;
}
bool send_sound(const float* pcm, size_t n) {
    const auto part = to_pcm16(pcm, n);
    return std::printf("AUDIO %zu\n", part.size()) > 0 && std::fwrite(part.data(), 1, part.size(), stdout) == part.size() &&
           std::fflush(stdout) == 0;
}

/// Ends the answer; `done` is what DONE says besides the reason.
template <class Status>
void send_end(Status status, const std::string& error, bool length_stop, const std::string& done) {
    if (status == Status::BadRequest) std::printf("BAD %s\n", one_line(error).c_str());
    else if (status == Status::Failed) std::printf("ERR %s\n", one_line(error).c_str());
    else std::printf("DONE {\"reason\": \"%s\", %s}\n", status == Status::Cancelled ? "cancelled" : length_stop ? "length" : "stop", done.c_str());
}

int serve(SpeechEngine& engine, const Options& o) {
    platform::stop_memory_watchdog();
    std::printf("READY %lld\n", (long long) o.max_context);
    std::fflush(stdout);
    Inbox inbox(o);
    for (Ask ask; inbox.next(ask); ask = {}, std::fflush(stdout)) {
        const uint64_t n = ask.number;
        const auto stopped = [&] { return inbox.stopped(n); };
        if (!ask.bad.empty()) {
            std::printf("BAD %s\n", one_line(ask.bad).c_str());
        } else if (ask.writes) {
            const WriteResult r = timed(engine, ask, send_text, stopped, [&](std::vector<float>& pcm) { return inbox.sound(n, pcm); });
            send_end(r.status, r.error, r.length_stop, "\"prompt_rows\": " + std::to_string(r.prompt_rows) + ", \"tokens\": " + std::to_string(r.tokens));
        } else {
            const SpeechResult r = timed(engine, ask, send_sound, stopped, [&](bool wait, std::string& text) { return inbox.text(n, wait, text); });
            send_end(r.status, r.error, r.length_stop, "\"frames\": " + std::to_string(r.frames) + ", \"chunks\": " + std::to_string(r.chunks));
        }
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
    const int code = o.serve ? serve(engine, o) : o.hear.empty() ? speak_once(engine, o) : write_once(engine, o);
    if (!o.expert_profile_save.empty()) {
        if (engine.save_profile(err)) log::info(kArea, "expert profile saved to %s", o.expert_profile_save.c_str());
        else log::warn(kArea, "the expert profile was not saved: %s", err.c_str());
    }
    return code;
}

}  // namespace basalt::models::zonos3
