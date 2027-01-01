// src/models/zonos3/experts.hpp - where the routed experts live: the most used ones on the card, the rest in page-locked
// host memory the card reads over the bus. Every expert keeps one address, so a layer needs no copy and no wait.
#pragma once

#include "basalt/core/loader.hpp"
#include "basalt/core/model_file.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::zonos3 {

class ExpertHomes {
public:
    ExpertHomes() = default;
    ~ExpertHomes();
    ExpertHomes(const ExpertHomes&) = delete;
    ExpertHomes& operator=(const ExpertHomes&) = delete;

    /// Places the `n_layers` x `n_expert` blobs of `experts` (`blob` bytes each, layer by layer): the first of `rank` (layer, expert)
    /// on the card until `card_bytes` are used, the rest in host memory; an empty rank takes every layer's first experts.
    /// The reads are queued in `reads`.
    bool plan(const core::FileRange& experts, int n_layers, int n_expert, uint64_t blob, uint64_t card_bytes,
              const std::vector<std::pair<int32_t, int32_t>>& rank, core::LoadPlan& reads, std::string& err);

    /// The layer's blob addresses [n_expert], on the card.
    const unsigned long long* table(int layer) const { return table_ + (size_t) layer * n_expert_; }
    int64_t on_card() const { return on_card_; }
    uint64_t host_bytes() const { return host_bytes_; }

private:
    int n_expert_ = 0;
    int64_t on_card_ = 0;
    uint64_t host_bytes_ = 0;
    uint8_t* card_ = nullptr;
    unsigned long long* table_ = nullptr;
    std::vector<uint8_t*> host_;   // a layer's experts that are not on the card
};

}  // namespace basalt::models::zonos3
