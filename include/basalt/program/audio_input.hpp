#pragma once
// Sound as prompt input. The ear (audio_ear.hpp) and its adapter turn 16 kHz sound into rows of the model's residual
// after an early layer; the model reads them at the prompt's <|audio_pad|> tokens, where its own layers up to that one
// have written a placeholder. One row per pad token, about 13 per second of sound.
//
// Two ways in: a whole clip, or one live stream whose rows can be read while the sound still arrives. Both give a handle
// a request names (`audio=`), and the rows stay in host memory behind it, the oldest leaving when the cache is full.
//
// The weights can leave the GPU and come back while the engine runs. The rows stay, so a conversation that holds sounds
// goes on without them; only new sound needs the weights.
#include "basalt/core/model_file.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::program::audio {

/// The rows behind a handle. A stream's last rows may still change (`tail`): each read of them has a key of its own, so a
/// cached conversation is continued up to them and they are read again.
struct Sound {
    uint64_t key = 0;        ///< what the settled rows are, for the prompt cache
    uint64_t tail_key = 0;
    int settled = 0, tail = 0;
    std::shared_ptr<const std::vector<uint16_t>> settled_rows, tail_rows;   ///< [rows][width] BF16
    int rows() const { return settled + tail; }
};

class Input {
public:
    struct Sources {
        core::FileRange ear, adapter, pause;   ///< `pause` may be empty
        bool empty() const { return ear.empty() && adapter.empty(); }
    };
    Input();
    ~Input();
    Input(const Input&) = delete;
    Input& operator=(const Input&) = delete;

    /// Takes the files and reads all but the weights. The current device is the one they go on. `n_embd`, `lanes`: the
    /// model's residual, whose rows the adapter must give.
    bool open(const Sources& s, int n_embd, int lanes, std::string& err);
    /// The weights onto the device, or off it. unload() also drops a stream that is still open.
    bool load(std::string& err);
    void unload();
    bool loaded() const;
    size_t device_bytes() const;   ///< held now
    size_t room_bytes() const;     ///< what must be free for load()
    int width() const;   ///< values per row
    int layer() const;   ///< the rows replace the residual after this layer

    /// A whole clip, 16 kHz mono. A clip that is still in the cache is not read again.
    bool clip(const std::vector<float>& pcm, std::string& handle, int& rows, std::string& err);
    /// The live stream, one at a time: `stream_begin` drops one that is still open. `rows` counts what the handle holds.
    bool stream_begin(std::string& err);
    std::string stream_handle() const;   ///< of the open stream, or the last one
    bool stream_push(const std::vector<float>& pcm, int& rows, std::string& err);
    /// Every sound so far as rows, the last of them provisional: the next push takes those back. `handle` is this read's
    /// own: its rows stay as they are while the stream goes on (the last 16 reads are kept).
    bool stream_peek(std::string& handle, int& rows, std::string& err);
    bool stream_end(int& rows, std::string& err);
    bool find(const std::string& handle, Sound& out) const;

    /// The pause detector: how likely the speaker is done, from the model's residual after `pause_layer()` at the last row.
    bool has_pause() const;
    int pause_layer() const;
    float pause(const std::vector<float>& residual) const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

/// Where the ear comes from. `flag` is --audio: empty (the model file's own when it has one), on (the same, but an error
/// without one), off, or another .basalt file with the audio/ sections. False: `err` says what is wrong.
bool sources(const std::string& flag, const core::ModelSources& model, Input::Sources& out, std::string& err);

/// `AUDIO CLIP <pcm>`, `AUDIO BEGIN`, `AUDIO PUSH <pcm>`, `AUDIO PEEK`, `AUDIO END` (pcm: base64 of 16-bit little-endian
/// samples): the one reply line, `AUDIO OK <handle> <rows> <ms>` or `AUDIO ERR <message>`. `in` may be null (no ear).
/// `AUDIO LOAD` and `AUDIO UNLOAD` are the session's (it moves the model's own VRAM around them).
std::string input_command(Input* in, const std::string& line);

}  // namespace basalt::program::audio
