// WAV reading and writing of the speech model: a round trip, two channels of floats, an extra chunk, and what is refused.
#include "models/zonos3/wav.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>

using namespace basalt::models::zonos3;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) { ++failures; std::printf("FAILED: %s\n", what); }
}
template <typename T> void put(std::vector<uint8_t>& f, size_t at, T v) { std::memcpy(f.data() + at, &v, sizeof(T)); }
}  // namespace

int main() {
    const float in[] = {0.0f, 0.5f, -0.5f, 2.0f, -2.0f};
    std::vector<uint8_t> wav = make_wav(to_pcm16(in, 5));
    std::vector<float> out;
    std::string err;
    check(wav.size() == 54 && parse_wav(wav, out, err) && out.size() == 5, "round trip");
    for (size_t i = 0; i < out.size(); ++i) check(std::fabs(out[i] - std::fmax(-1.0f, std::fmin(1.0f, in[i]))) < 1e-4f, "sample");

    std::vector<uint8_t> floats(wav.begin(), wav.begin() + 44);
    put<uint16_t>(floats, 20, 3);
    put<uint16_t>(floats, 22, 2);
    put<uint16_t>(floats, 34, 32);
    const uint8_t extra[] = {'L', 'I', 'S', 'T', 3, 0, 0, 0, 1, 2, 3, 0};   // an odd chunk is padded
    floats.insert(floats.begin() + 36, extra, extra + sizeof(extra));
    const float two[] = {0.25f, 0.75f, -1.0f, 0.0f};
    floats.insert(floats.end(), (const uint8_t*) two, (const uint8_t*) two + sizeof(two));
    put<uint32_t>(floats, 52, 0xFFFFFFFFu);   // a stream's length
    check(parse_wav(floats, out, err) && out.size() == 2 && out[0] == 0.5f && out[1] == -0.5f, "two channels of floats");

    std::vector<uint8_t> slow = wav;
    put<uint32_t>(slow, 24, 16000);
    check(!parse_wav(slow, out, err) && err.find("44.1 kHz") != std::string::npos, "another rate is refused");
    check(!parse_wav({1, 2, 3}, out, err), "no WAV");
    wav.resize(36);
    check(!parse_wav(wav, out, err), "no samples");
    std::printf("%d failures\n", failures);
    return failures != 0;
}
