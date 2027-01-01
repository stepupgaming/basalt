// The requests of --serve: which samples go to which sound. Needs no GPU.
#include "models/zonos3/request.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>

using namespace basalt;
using namespace basalt::models::zonos3;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) { ++failures; std::printf("FAILED: %s\n", what); }
}
Ask read(const std::string& line, const std::vector<float>& samples) {
    core::Json j;
    std::string err;
    if (!core::parse_json(line.data(), line.size(), j, err)) throw std::runtime_error(err);
    Ask ask;
    read_speech(j, samples, ask);
    return ask;
}
}  // namespace

int main() {
    using Sound = std::vector<float>;
    // the voices' samples come first, then the turns', whatever the order of the fields
    const Sound samples = {1, 1, 2, 3, 3, 3, 4};
    const std::string voices = R"("voices": [{"samples": 2, "transcript": "one"}, {"samples": 1}])";
    const std::string history = R"("history": [{"text": "a", "samples": 3}, {"text": "b", "speaker": 2}, {"text": "c", "samples": 1}])";
    for (const std::string& line : {"{\"text\": \"x\", " + voices + ", " + history + "}", "{" + history + ", " + voices + ", \"text\": \"x\"}"}) {
        const Ask ask = read(line, samples);
        check(ask.voices.size() == 2 && ask.voices[0].pcm == Sound{1, 1} && ask.voices[1].pcm == Sound{2}, "the voices' sounds");
        check(ask.voices.size() == 2 && ask.voices[0].transcript == "one" && ask.voices[1].transcript.empty(), "the voices' words");
        check(ask.speech.history.size() == 3 && ask.speech.history[1].speaker == 2, "the turns");
        check(ask.sounds.size() == 2 && ask.sounds[0].turn == 0 && ask.sounds[0].pcm == Sound{3, 3, 3} && ask.sounds[1].turn == 2 &&
                  ask.sounds[1].pcm == Sound{4}, "the turns' sounds");
    }
    for (const Sound& wrong : {Sound{1, 1}, Sound{1, 1, 2, 3}}) {
        bool refused = false;
        try { read("{\"text\": \"x\", " + voices + "}", wrong); } catch (const std::invalid_argument&) { refused = true; }
        check(refused, "too few or too many samples are refused");
    }
    std::printf("%d failures\n", failures);
    return failures != 0;
}
