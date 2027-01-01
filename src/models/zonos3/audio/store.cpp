// src/models/zonos3/audio/store.cpp - see store.hpp.
#include "store.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "basalt/core/cuda_error.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/kernels/f16_bits.hpp"

namespace basalt::models::zonos3::audio {

namespace {

constexpr int RUN = 32;                    // columns under one Q8 scale
constexpr size_t PIECE = (size_t) 4 << 20; // values quantized at a time, a multiple of RUN

size_t width_of(Stored t) { return t == Stored::F32 ? 4 : 2; }
Num num_of(Stored t) { return t == Stored::F32 ? Num::F32 : t == Stored::F16 ? Num::F16 : Num::BF16; }

}  // namespace

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + core::cuda_error_text(e));
}

void finish(cudaStream_t s) {
    check(cudaGetLastError(), "a kernel launch");
    check(cudaStreamSynchronize(s), "the audio stream");
}

Store::~Store() {
    if (!owned_.empty()) (void) cudaStreamSynchronize(stream_);
    for (void* p : owned_) (void) cudaFree(p);
}

void* Store::take_bytes(size_t bytes) {
    bool ok = true;
    void* p = core::device_take(owned_, bytes, ok);
    if (!ok) {
        (void) cudaGetLastError();
        throw std::runtime_error("no device memory for " + std::to_string(bytes) + " bytes");
    }
    bytes_ += bytes;
    return p;
}

const float* Store::upload(const std::vector<float>& v) {
    float* to = take<float>(v.size());
    check(cudaMemcpyAsync(to, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice, stream_), "an upload");
    return to;
}

const float* Store::vector(const Tensor& t, size_t count) {
    size_t n = 1;
    for (int64_t d : t.shape) n *= (size_t) d;
    if (t.type != Stored::F32 || n != count)
        throw std::runtime_error(t.name + ": expected " + std::to_string(count) + " F32 values");
    float* to = take<float>(count);
    check(cudaMemcpyAsync(to, t.data, count * sizeof(float), cudaMemcpyHostToDevice, stream_), "an upload");
    return to;
}

Matrix Store::matrix(const Tensor& t, int rows, int cols, Hold hold) {
    if (t.shape != std::vector<int64_t>{rows, cols})
        throw std::runtime_error(t.name + ": expected " + std::to_string(rows) + " x " + std::to_string(cols));
    const size_t count = (size_t) rows * cols;
    Matrix m;
    m.rows = rows;
    m.cols = cols;
    const auto copy = [&](void* to, const void* from, size_t bytes) {
        check(cudaMemcpyAsync(to, from, bytes, cudaMemcpyHostToDevice, stream_), "an upload");
    };
    if (t.type == Stored::Q8_0) {
        struct Block { uint16_t scale; int8_t code[RUN]; };
        static_assert(sizeof(Block) == 34);
        std::vector<int8_t> codes(count);
        std::vector<uint16_t> scales(count / RUN);
        for (size_t b = 0; b < scales.size(); ++b) {
            Block block;
            std::memcpy(&block, t.data + b * sizeof(Block), sizeof(Block));
            scales[b] = block.scale;
            std::memcpy(codes.data() + b * RUN, block.code, RUN);
        }
        auto* data = take<int8_t>(count);
        auto* scale = take<uint16_t>(scales.size());
        copy(data, codes.data(), count);
        copy(scale, scales.data(), scales.size() * 2);
        m.type = Num::Q8;
        m.data = data;
        m.scale = scale;
        return m;
    }
    if (hold == Hold::Q8 && cols % RUN == 0) {
        auto* codes = take<int8_t>(count);
        auto* scale = take<uint16_t>(count / RUN);
        Store staging(stream_);
        void* from = staging.take<uint8_t>(std::min(count, PIECE) * width_of(t.type));
        for (size_t at = 0; at < count; at += PIECE) {
            const size_t n = std::min(count - at, PIECE);
            copy(from, t.data + at * width_of(t.type), n * width_of(t.type));
            launch_quantize(num_of(t.type), from, codes + at, scale + at / RUN, n / RUN, stream_);
        }
        m.type = Num::Q8;
        m.data = codes;
        m.scale = scale;
        return m;
    }
    void* to = take<uint16_t>(count);
    m.type = t.type == Stored::BF16 ? Num::BF16 : Num::F16;
    m.data = to;
    if (t.type == Stored::F32) {
        std::vector<uint16_t> half(count);
        for (size_t i = 0; i < count; ++i) {
            float v;
            std::memcpy(&v, t.data + i * 4, 4);
            half[i] = kernels::f16_from_f32(v);
        }
        copy(to, half.data(), count * 2);
    } else {
        copy(to, t.data, count * 2);
    }
    return m;
}

}  // namespace basalt::models::zonos3::audio
