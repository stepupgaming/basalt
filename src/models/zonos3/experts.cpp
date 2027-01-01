#include "models/zonos3/experts.hpp"

#include <cuda_runtime.h>

#include <algorithm>

namespace basalt::models::zonos3 {

ExpertHomes::~ExpertHomes() {
    if (card_) cudaFree(card_);
    if (table_) cudaFree(table_);
    for (uint8_t* p : host_)
        if (p) cudaFreeHost(p);
}

bool ExpertHomes::plan(const core::FileRange& experts, int n_layers, int n_expert, uint64_t blob, uint64_t card_bytes,
                       const std::vector<std::pair<int32_t, int32_t>>& rank, core::LoadPlan& reads, std::string& err) {
    const int64_t all = (int64_t) n_layers * n_expert;
    if (experts.bytes != (uint64_t) all * blob || blob % 16 != 0) {
        err = "the pack's experts section does not hold " + std::to_string(all) + " experts of this model";
        return false;
    }
    n_expert_ = n_expert;
    on_card_ = std::min<int64_t>(all, (int64_t) (card_bytes / blob));
    std::vector<uint8_t> hot((size_t) all, 0);
    int64_t left = on_card_;
    const auto take = [&](int64_t i) {
        if (left > 0 && !hot[(size_t) i]) hot[(size_t) i] = 1, --left;
    };
    for (const auto& [l, e] : rank)
        if (l >= 0 && l < n_layers && e >= 0 && e < n_expert) take((int64_t) l * n_expert + e);
    for (int e = 0; e < n_expert; ++e)
        for (int l = 0; l < n_layers; ++l) take((int64_t) l * n_expert + e);

    if (on_card_ > 0 && cudaMalloc((void**) &card_, (size_t) on_card_ * blob) != cudaSuccess) {
        err = "out of card memory for the experts";
        return false;
    }
    std::vector<unsigned long long> table((size_t) all);
    const int file = reads.file(experts);
    host_.assign((size_t) n_layers, nullptr);
    int64_t next = 0;
    for (int l = 0; l < n_layers; ++l) {
        const auto first = hot.begin() + (int64_t) l * n_expert;
        const int64_t cold = std::count(first, first + n_expert, 0);
        uint8_t*& home = host_[(size_t) l];
        uint8_t* seen = nullptr;   // the same memory as the card addresses it
        if (cold > 0) {
            if (cudaHostAlloc((void**) &home, (size_t) cold * blob, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                cudaHostGetDevicePointer((void**) &seen, home, 0) != cudaSuccess) {
                err = "could not page-lock host memory for the experts (" + std::to_string(host_bytes_ >> 30) + " GiB held so far)";
                return false;
            }
            host_bytes_ += (uint64_t) cold * blob;
        }
        int64_t at = 0;
        for (int e = 0; e < n_expert; ++e) {
            const size_t i = (size_t) l * n_expert + e;
            core::LoadItem it;
            it.file = file;
            it.off = experts.offset + i * blob;
            it.bytes = blob;
            if (hot[i]) {
                it.dev = card_ + next++ * blob;
                table[i] = (unsigned long long) it.dev;
            } else {
                it.host = home + at * blob;
                table[i] = (unsigned long long) (seen + at++ * blob);
            }
            reads.add(it);
        }
    }
    if (cudaMalloc((void**) &table_, table.size() * 8) != cudaSuccess ||
        cudaMemcpy(table_, table.data(), table.size() * 8, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "out of card memory for the experts' addresses";
        return false;
    }
    return true;
}

}  // namespace basalt::models::zonos3
