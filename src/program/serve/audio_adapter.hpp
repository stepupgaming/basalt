#pragma once
// The audio adapter on the GPU: the ear's states [n][2048] to rows of the model's residual [n][out], BF16 both ways.
//   y = Linear(x) + down(GELU(up(LayerNorm(x))))
#include "basalt/core/model_file.hpp"

#include <cstdint>
#include <memory>
#include <string>

namespace basalt::program::audio {

class Adapter {
public:
    Adapter();
    ~Adapter();
    Adapter(const Adapter&) = delete;
    Adapter& operator=(const Adapter&) = delete;

    /// Loads an adapter file (or the section holding one) onto the current device. The file, little endian: int32 magic
    /// "FAD2", in, out, hidden, layer; float32 cap; then float32 linear weight [out][in], bias [out], norm weight [in],
    /// bias [in], up weight [hidden][in], bias [hidden], down weight [out][hidden], bias [out].
    bool init(const core::FileRange& file, std::string& err);
    /// What out() and layer() will be, from the file's header alone.
    static bool shape(const core::FileRange& file, int& out, int& layer, std::string& err);
    /// x [n][2048] -> y [n][out()]. Each input row's norm is first limited to the file's cap (`x` is changed).
    bool run(uint16_t* x, int n, uint16_t* y, std::string& err);
    int out() const;     ///< the width of a row: the model's whole residual
    int layer() const;   ///< the rows stand for the residual after this layer
    size_t device_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace basalt::program::audio
