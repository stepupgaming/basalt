// src/models/zonos3/audio/store.hpp - device memory with one owner, and weights put into it.
#pragma once

#include <cstddef>
#include <vector>

#include "kernels.cuh"
#include "tensors.hpp"

namespace basalt::models::zonos3::audio {

/// Throws std::runtime_error with CUDA's text for a call that failed.
void check(cudaError_t e, const char* what);
/// Waits for the stream; throws when a launch or a copy on it failed.
void finish(cudaStream_t s);

/// Frees what was taken from it when it goes.  The functions throw std::runtime_error.
class Store {
public:
    explicit Store(cudaStream_t s) : stream_(s) {}
    ~Store();
    Store(const Store&) = delete;
    Store& operator=(const Store&) = delete;

    template <class T>
    T* take(size_t count) { return static_cast<T*>(take_bytes(count * sizeof(T))); }
    /// An F32 or BF16 tensor of `count` values.
    const float* vector(const Tensor& t, size_t count);
    /// A matrix of rows x cols, where a convolution's channels and taps together are the columns.  Under Hold::Q8 one whose columns are no multiple of 32 stays in 16 bits.
    Matrix matrix(const Tensor& t, int rows, int cols, Hold hold);
    const float* upload(const std::vector<float>& v);
    size_t bytes() const { return bytes_; }
    cudaStream_t stream() const { return stream_; }

private:
    void* take_bytes(size_t bytes);

    cudaStream_t stream_;
    std::vector<void*> owned_;
    size_t bytes_ = 0;
};

}  // namespace basalt::models::zonos3::audio
