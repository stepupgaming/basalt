// src/models/zonos3/text/chunks.hpp - long text cut into pieces that are spoken one after the other.
#pragma once

#include <string>
#include <vector>

namespace basalt::models::zonos3 {

/// Pieces of at most `budget` code points, each ending at the last sentence end that fits, else the last clause end, else
/// the last word. A longer word is a piece of its own, but a run of CJK letters is cut between two of them. Text without
/// any words gives no piece. Throws std::invalid_argument on text that is not UTF-8.
std::vector<std::string> split_text(const std::string& text, int budget);

/// Each run of white space with anything but plain spaces in it becomes one space.
std::string collapse_line_breaks(const std::string& text);

/// The language code of a name such as "en_us" or its alias "en"; throws std::invalid_argument for an unknown one.
std::string language_code(const std::string& language);

}  // namespace basalt::models::zonos3
