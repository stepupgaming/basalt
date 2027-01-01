// src/models/zonos3/text/unicode.hpp - code points and the Unicode classes and case mappings Python's str and re use.
#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace basalt::models::zonos3 {

using U32 = std::u32string;

/// The code points of `text`; throws std::invalid_argument unless it is strict UTF-8.
U32 to_utf32(std::string_view text);
std::string to_utf8(std::u32string_view s);
/// `text` with U+FFFD for every byte that is not part of a character.
std::string replace_bad_utf8(std::string_view text);

bool is_letter(char32_t c);    ///< \p{L}, str.isalpha
bool is_number(char32_t c);    ///< \p{N}
bool is_decimal(char32_t c);   ///< \p{Nd}, \d
bool is_alnum(char32_t c);     ///< str.isalnum
bool is_white(char32_t c);     ///< \s of the tokenizer's split rule (White_Space)
bool is_space(char32_t c);     ///< str.isspace and \s of Python: White_Space and U+001C..U+001F

U32 casefold(std::u32string_view s);   ///< str.casefold
U32 upper(char32_t c);                 ///< str.upper of one character

U32 strip(std::u32string_view s);      ///< str.strip
bool starts_at(const U32& s, size_t i, std::u32string_view literal);
/// s[i], or 0 past the end.
inline char32_t at(const U32& s, size_t i) { return i < s.size() ? s[i] : 0; }

/// Length of the run of characters satisfying `in` from i, at most `limit` + 1, so callers can refuse longer runs.
template <class In>
size_t run_length(const U32& s, size_t i, size_t limit, In in) {
    size_t n = 0;
    while (i + n < s.size() && n <= limit && in(s[i + n])) ++n;
    return n;
}

}  // namespace basalt::models::zonos3
