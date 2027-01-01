// src/models/zonos3/text/tags.hpp - request text cleaned of markup, with its bracket tags left as written.
#pragma once

#include <string>

namespace basalt::models::zonos3 {

/// Removes markup (HTML, bold, furigana, colours). [laughs] stays as typed; <laugh> -> [Laughter], <um> -> um and
/// [Speaker 2] -> [speaker 2].
/// Throws std::invalid_argument on text that is not UTF-8.
std::string normalize_tags(const std::string& text);

}  // namespace basalt::models::zonos3
