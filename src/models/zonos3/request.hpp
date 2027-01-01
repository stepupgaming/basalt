// src/models/zonos3/request.hpp - the requests of --serve as they come over stdin (program.cpp has the protocol).
#pragma once

#include "basalt/core/model_file.hpp"
#include "models/zonos3/engine.hpp"
#include "models/zonos3/options.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace basalt::models::zonos3 {

/// A request to speak or to write, and the sounds that came with it.
struct Ask {
    bool writes = false;
    std::string bad;                                 ///< why it cannot be answered
    uint64_t number = 0;
    // speaks
    SpeechRequest speech;
    std::vector<VoiceSound> voices;
    // writes
    WriteRequest words;
    // both
    std::vector<float> recording;                    ///< to write down, or to go on from
    std::vector<SpeechEngine::TurnSound> sounds;     ///< of a conversation, or of a speech's history
};

/// The start's own sampling for speech.
Sampling speech_sampling(const Options& o);

/// The request's own fields over the defaults `ask` has; throws std::invalid_argument.
void read_speech(const core::Json& j, const std::vector<float>& samples, Ask& ask);
void read_words(const core::Json& j, const std::vector<float>& samples, Ask& ask);

/// Reads stdin while a request is being answered, so that STOP and FEED reach it.
class Inbox {
public:
    explicit Inbox(const Options& o) : defaults_(o), reader_([this] { read(); }) {}
    ~Inbox() { reader_.join(); }

    /// Waits for the next request; false when none will come.
    bool next(Ask& out);
    bool stopped(uint64_t number) const { return number <= stopped_.load(); }

    /// What was fed to a request since the last call. Both return true once nothing follows, or the request was stopped.
    bool text(uint64_t number, bool wait, std::string& out);
    bool sound(uint64_t number, std::vector<float>& out);   ///< waits for one stretch

private:
    struct Fed {
        std::string text;
        std::deque<std::vector<float>> sounds;
        bool end = false;
    };
    void read();
    void feed(const core::Json& j, std::vector<float> samples);

    const Options& defaults_;
    std::mutex m_;
    std::condition_variable arrived_;
    std::deque<Ask> asks_;
    Fed fed_;               ///< to the newest request
    uint64_t number_ = 0;   ///< of the newest request
    bool closed_ = false;
    std::atomic<uint64_t> stopped_{0};
    std::thread reader_;
};

/// `s` as a JSON string, its quotation marks included.
std::string json_text(const std::string& s);

}  // namespace basalt::models::zonos3
