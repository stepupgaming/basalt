// src/models/zonos3/backbone.hpp - ZONOS 3's language model on one card: rows of two audio codes and a text token in, the
// next row's audio or text logits out. A few sequences can be held side by side (guidance); they are read one at a time.
#pragma once

#include "basalt/core/model_file.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::zonos3 {

struct BackboneOptions {
    int64_t context = 16384;              ///< rows the caches hold
    uint64_t keep_free = 1ull << 30;      ///< card memory left for everything loaded after the backbone
    std::vector<std::pair<int32_t, int32_t>> rank;   ///< (layer, expert), most used first
    bool count_experts = false;           ///< count how often each expert is routed to (expert_counts)
    int lanes = 1;                        ///< most sequences held at once (reset)
};

/// Which of the model's two heads reads the last row.
enum class Head { Audio, Text };

/// Rows to read: ids [T][3] (two audio codes, the text token). Where `over` is set, row t's embedding is
/// overrides[over[t]] (rows of the model's width) if over[t] >= 0.
struct RowBatch {
    const int32_t* ids = nullptr;
    int64_t T = 0;
    const int32_t* over = nullptr;
    const float* overrides = nullptr;
    int64_t n_overrides = 0;
    int lane = 0;                         ///< the sequence they belong to
};

class Backbone {
public:
    Backbone();
    ~Backbone();
    Backbone(const Backbone&) = delete;
    Backbone& operator=(const Backbone&) = delete;

    /// `file` stays open only for the call; its GGUF view is registered (ModelFile::register_gguf_view).
    bool load(const core::ModelFile& file, const BackboneOptions& o, std::string& err);

    int64_t width() const;
    int64_t logits() const;      ///< audio logits a row gives: codebooks x (codes + 2)
    int64_t text_logits() const; ///< text logits a row gives: one per model id
    int64_t logits(Head head) const { return head == Head::Text ? text_logits() : logits(); }
    int64_t position(int lane = 0) const;    ///< rows the sequence has read since reset()
    int64_t context() const;                 ///< rows a sequence may have: the caches' rows shared out by reset()
    int64_t cache_rows() const;
    int64_t experts_on_card() const;
    uint64_t host_bytes() const;

    /// Forgets every sequence. The next ones, `lanes` of them, get the same share of the caches each.
    void reset(int lanes = 1);
    /// Reads the rows after those before in their sequence; with `logits` the last row's logits of `head`, soft-capped, or
    /// every row's [T][logits(head)] with `every_row`. Throws on a failed launch.
    bool forward(const RowBatch& rows, float* logits, std::string& err, bool every_row = false, Head head = Head::Audio);

    /// Routed rows per (layer, expert) since the load, layer 0 (which has none) left out.
    std::vector<uint32_t> expert_counts() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace basalt::models::zonos3
