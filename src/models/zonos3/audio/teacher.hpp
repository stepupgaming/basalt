// src/models/zonos3/audio/teacher.hpp - what the codec's encoder hears of speech itself: a Wav2Vec2-BERT over 20 seconds
// of 16 kHz sound, whose states are averaged to the codec's frames.
#pragma once

#include <vector>

#include "store.hpp"

namespace basalt::models::zonos3::audio {

inline constexpr int TEACHER_RATE = 16000, TEACHER_WIDTH = 1024;

/// [n][160] features of a 16 kHz wave, n stacked pairs of filterbank frames.
std::vector<float> filterbank(const Tensors& t, const std::vector<float>& wave);

/// [frames][TEACHER_WIDTH]: each frame is the mean of the teacher's states over twice its own length.
std::vector<float> teacher_features(const Tensors& t, const std::vector<float>& wave, int frames, cudaStream_t s);

}  // namespace basalt::models::zonos3::audio
