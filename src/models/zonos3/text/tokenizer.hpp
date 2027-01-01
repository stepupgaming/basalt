// src/models/zonos3/text/tokenizer.hpp - ZONOS 3's SuperBPE text tokenizer over the engine's byte-level BPE.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "basalt/program/tokenizer.hpp"

namespace basalt::models::zonos3 {

/// The split rule \p{N}{1,3}| ?[^\s\p{L}\p{N}]{2,}[\r\n/]*| +(?!\S), the text between matches being pieces too: byte
/// offsets of the pieces' ends. `text` is valid UTF-8.
void split_pieces(const char* text, size_t size, std::vector<size_t>& ends);

class TextTokenizer {
public:
    /// `json` is the checkpoint's tokenizer.json. False with `err` if it is not such a BPE.
    bool load(std::string_view json, std::string& err);
    size_t vocab_size() const { return bpe_.vocab_size(); }
    /// The tokenizer's ids, without the model's offset. Added tokens in the text become their id. Throws
    /// std::invalid_argument on text that is not UTF-8. One thread encodes at a time.
    std::vector<int32_t> encode(std::string_view text) const;
    /// What one of its ids writes; may end inside a character. Nothing for an id it does not have.
    std::string bytes(int32_t id) const { return id >= 0 && (size_t) id < vocab_size() ? bpe_.token_bytes(id) : std::string(); }

private:
    mutable program::Tokenizer bpe_;   // encoding fills its cache
};

}  // namespace basalt::models::zonos3
