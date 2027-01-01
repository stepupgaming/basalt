// src/models/zonos3/wav.hpp - WAV files of a voice and of finished speech.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::zonos3 {

/// The samples of a 44.1 kHz WAV of 16-bit integers or 32-bit floats, its channels averaged to one.
bool parse_wav(const std::vector<uint8_t>& file, std::vector<float>& pcm, std::string& err);

/// Clipped to 16 bits, little-endian.
std::vector<uint8_t> to_pcm16(const float* pcm, size_t n);

/// A 44.1 kHz WAV of one channel around these 16-bit samples.
std::vector<uint8_t> make_wav(const std::vector<uint8_t>& pcm16);

}  // namespace basalt::models::zonos3
