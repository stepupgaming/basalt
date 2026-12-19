#pragma once
// The audio ear: Qwen3-Omni-30B-A3B-Instruct's audio encoder and its thinker's layers 0..4 on the GPU. Two parts:
//  - the audio encoder, streamed: Whisper log-mel (n_fft 400, hop 160, 128 Slaney mels, centered, floored at the loudest
//    frame less 8), then every 320 ms of audio the window of at most 8 s that starts on a second boundary is encoded
//    again (per 100-frame chunk three stride-2 conv2d + GELU, conv_out, sinusoidal positions within the chunk; 32 pre-LN
//    layers attending across the window; ln_post, proj1, GELU, proj2), and a row is kept the first time 2 newer rows
//    follow it; the clip's end keeps the rest. 13 rows per second.
//  - the thinker's layers 0..4 (full attention with q/k norm and RoPE, 128 routed experts top 8, FP8 E4M3 rows with a
//    scale each) over
//      <|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<|audio_start|> rows <|audio_end|>
//    The prompt up to <|audio_start|> is read once at load and its K/V kept; a clip appends its rows after it. The output
//    is the residual after layer 4 at <|audio_start|> .. <|audio_end|>: the adapter's input.
#include "basalt/core/model_file.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::program::audio {

class Ear {
public:
    Ear();
    ~Ear();
    Ear(const Ear&) = delete;
    Ear& operator=(const Ear&) = delete;

    /// Loads the weights (a safetensors file, or a section holding one) onto the current device and reads the fixed prompt.
    bool init(const core::FileRange& safetensors, std::string& err);
    /// A clip's streamed encoder rows [n][2048] (row-major, BF16 values) and the rows of each 1 s block.
    bool encode(const std::vector<float>& wav16k, std::vector<float>& rows, std::vector<int>& per_second, std::string& err);
    /// The thinker over n encoder rows: out [n + 2][2048] BF16, the states of <|audio_start|>, the rows, <|audio_end|>.
    bool states(const float* rows, int n, std::vector<uint16_t>& out, std::string& err);
    size_t device_bytes() const;
    /// Streaming, one utterance at a time: stream_begin() starts one; stream_push() takes its next samples (16 kHz mono)
    /// and gives the thinker states of the rows that became final, [m][2048] BF16 (the first push leads with
    /// <|audio_start|>'s). `last`: the utterance ends here, and the held rows and <|audio_end|>'s state come out too.
    /// Rows match encode() + states() except for the mel's floor (the loudest frame so far, not the clip's).
    /// Clips (encode, states) may run between its calls: the thinker keeps a cache for each.
    bool stream_begin(std::string& err);
    bool stream_push(const float* pcm, size_t n, bool last, std::vector<uint16_t>& states, std::string& err);
    /// What stream_push(last) would give now (the held rows and <|audio_end|>'s state), but the stream goes on as if
    /// it had not been called: the next push continues from the samples so far.
    bool stream_peek(std::vector<uint16_t>& states, std::string& err);
    /// The last calls' times in ms: encoder, thinker.
    double enc_ms = 0, thinker_ms = 0;

    struct Impl;

private:
    std::unique_ptr<Impl> p_;
};

}  // namespace basalt::program::audio
