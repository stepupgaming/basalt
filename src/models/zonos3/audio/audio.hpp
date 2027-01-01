// src/models/zonos3/audio/audio.hpp - the audio half of ZONOS3: reference audio to latents, latents to the reference
// rows of the language model, and codes to audio.
//
// Each part is loaded on the current CUDA device with the stream its work runs on, and is used by one thread at a time.
// A call returns when its result is on the host; on false, `err` says why.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt {
class GgufFile;
}

namespace basalt::models::zonos3 {

/// A section of the model file, mapped; read during load only.
struct Bytes {
    const uint8_t* data = nullptr;
    size_t size = 0;
};

/// How the large matrices are held: eight bits with a scale for 32 columns, or 16-bit floats.
enum class Hold { Q8, Half };

/// Mono 44.1 kHz audio to latents at 15 frames a second.
class WaveEncoder {
public:
    static std::unique_ptr<WaveEncoder> load(Bytes safetensors, void* stream, std::string& err, Hold hold = Hold::Q8);
    ~WaveEncoder();
    /// `latents` becomes [frames][latent_length()], frames = ceil(n / 2940).
    bool encode(const float* pcm, int64_t n, std::vector<float>& latents, int& frames, std::string& err);
    int latent_length() const;
    size_t vram_bytes() const;   ///< held between calls; a call takes more for its clip and frees it

private:
    struct Impl;
    explicit WaveEncoder(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

/// Mono 44.1 kHz audio to the codes of the Codec below.  Its weights stay where they are mapped: a call takes them to
/// the card a layer at a time, so that nothing is held between calls.
class CodecEncoder {
public:
    /// Both sections must outlive the encoder.
    static std::unique_ptr<CodecEncoder> open(Bytes encoder, Bytes teacher, void* stream, std::string& err);
    ~CodecEncoder();
    /// `codes` becomes [frames][codebooks], frames = ceil(n / 2940).
    bool encode(const float* pcm, int64_t n, std::vector<int32_t>& codes, int& frames, std::string& err);

private:
    struct Impl;
    explicit CodecEncoder(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

/// Latents to the rows that stand for a reference in the prompt.
class Refcomp {
public:
    /// Reads the `refcomp.*` tensors and the `zonos3.refcomp.*` keys.
    static std::unique_ptr<Refcomp> load(const GgufFile& file, void* stream, std::string& err, Hold hold = Hold::Q8);
    ~Refcomp();
    /// `rows` becomes [ceil(frames / x)][row_length()]: x frames a row, 1 to max_group().
    bool rows(const float* latents, int frames, int x, std::vector<float>& rows, std::string& err);
    int row_length() const;
    int max_group() const;
    size_t vram_bytes() const;   ///< held between calls; a call takes more for its clip and frees it

private:
    struct Impl;
    explicit Refcomp(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

/// Codes at 15 frames a second to mono 44.1 kHz audio, 2940 samples a frame.  The samples do not depend on how the
/// frames are split over push() calls.
class Codec {
public:
    static std::unique_ptr<Codec> load(Bytes gguf, void* stream, std::string& err, Hold hold = Hold::Q8);
    ~Codec();
    /// Starts a new clip.
    void reset();
    /// Appends to `pcm` the samples that `codes` [frames][codebooks()] make final.
    bool push(const int32_t* codes, int frames, std::vector<float>& pcm, std::string& err);
    /// Appends the clip's remaining samples and starts a new clip.
    bool flush(std::vector<float>& pcm, std::string& err);
    int codebooks() const;
    int sample_rate() const;
    /// The gain the codec's makers give its output against clipping, 10^(-headroom / 20).  The caller applies it.
    float output_gain() const;
    size_t vram_bytes() const;

private:
    struct Impl;
    explicit Codec(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::models::zonos3
