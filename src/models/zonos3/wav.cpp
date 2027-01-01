// src/models/zonos3/wav.cpp - WAV files of a voice and of finished speech (wav.hpp).
#include "models/zonos3/wav.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace basalt::models::zonos3 {
namespace {

constexpr uint32_t kRate = 44100;

template <typename T>
T get(const uint8_t* p) {
    T v;
    std::memcpy(&v, p, sizeof(T));
    return v;
}

template <typename T>
void put(std::vector<uint8_t>& out, T v) {
    const auto* p = (const uint8_t*) &v;
    out.insert(out.end(), p, p + sizeof(T));
}

}  // namespace

bool parse_wav(const std::vector<uint8_t>& f, std::vector<float>& pcm, std::string& err) {
    pcm.clear();
    if (f.size() < 12 || std::memcmp(f.data(), "RIFF", 4) != 0 || std::memcmp(f.data() + 8, "WAVE", 4) != 0) {
        err = "not a WAV file";
        return false;
    }
    int kind = 0, channels = 0, bits = 0;
    uint32_t rate = 0;
    for (size_t at = 12; at + 8 <= f.size();) {
        const uint8_t* body = f.data() + at + 8;
        // a stream's WAV may state more than it holds
        const size_t n = std::min<size_t>(get<uint32_t>(f.data() + at + 4), f.size() - at - 8);
        if (std::memcmp(f.data() + at, "fmt ", 4) == 0 && n >= 16) {
            kind = get<uint16_t>(body);
            channels = get<uint16_t>(body + 2);
            rate = get<uint32_t>(body + 4);
            bits = get<uint16_t>(body + 14);
            if (kind == 0xFFFE && n >= 26) kind = get<uint16_t>(body + 24);
        } else if (std::memcmp(f.data() + at, "data", 4) == 0) {
            const bool ints = kind == 1 && bits == 16, floats = kind == 3 && bits == 32;
            if (rate != kRate || channels < 1 || !(ints || floats)) {
                err = "needs a 44.1 kHz WAV of 16-bit integers or 32-bit floats (ffmpeg -i IN -ar 44100 -ac 1 OUT.wav)";
                return false;
            }
            const size_t width = (size_t) bits / 8, frames = n / (width * channels);
            pcm.resize(frames);
            for (size_t i = 0; i < frames; ++i) {
                float sum = 0;
                for (int c = 0; c < channels; ++c) {
                    const uint8_t* p = body + (i * channels + c) * width;
                    sum += ints ? get<int16_t>(p) / 32768.0f : get<float>(p);
                }
                pcm[i] = sum / (float) channels;
            }
            return true;
        }
        at += 8 + n + (n & 1);
    }
    err = "the WAV file holds no sound";
    return false;
}

std::vector<uint8_t> to_pcm16(const float* pcm, size_t n) {
    std::vector<uint8_t> out;
    out.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) put(out, (int16_t) std::lround(std::clamp(pcm[i], -1.0f, 1.0f) * 32767.0f));
    return out;
}

std::vector<uint8_t> make_wav(const std::vector<uint8_t>& pcm16) {
    std::vector<uint8_t> out;
    out.reserve(44 + pcm16.size());
    const auto tag = [&](const char* t) { out.insert(out.end(), t, t + 4); };
    tag("RIFF");
    put(out, (uint32_t) (36 + pcm16.size()));
    tag("WAVE");
    tag("fmt ");
    put(out, (uint32_t) 16);
    put(out, (uint16_t) 1);
    put(out, (uint16_t) 1);
    put(out, kRate);
    put(out, kRate * 2);
    put(out, (uint16_t) 2);
    put(out, (uint16_t) 16);
    tag("data");
    put(out, (uint32_t) pcm16.size());
    out.insert(out.end(), pcm16.begin(), pcm16.end());
    return out;
}

}  // namespace basalt::models::zonos3
