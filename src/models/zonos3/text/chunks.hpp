// src/models/zonos3/text/chunks.hpp - long text cut into pieces that are spoken one after the other.
#pragma once

#include <string>
#include <vector>

namespace basalt::models::zonos3 {

/// Pieces of at most `budget` code points, each ending at the last sentence end that fits, else the last clause end, else
/// the last word. A longer word is a piece of its own, but a run of CJK letters is cut between two of them. Text without
/// any words gives no piece. Throws std::invalid_argument on text that is not UTF-8.
std::vector<std::string> split_text(const std::string& text, int budget);

/// The budget in code points that takes as long to say as `budget` letters of an alphabet: a CJK letter says 2.5 times as
/// much, so text of those alone gets 2/5 of it. Throws like split_text.
int spoken_budget(const std::string& text, int budget);

}  // namespace basalt::models::zonos3
