// src/models/zonos3/text/unicode.cpp - strict UTF-8, and lookups in the generated class and case tables.
#include "unicode.hpp"

#include <algorithm>
#include <cstdint>
#include <iterator>

#include "basalt/program/json_scan.hpp"
#include "basalt/throw.hpp"
#include "program/tokenizer/unicode_flags.hpp"

namespace basalt::models::zonos3 {
namespace {

using namespace program::tokenizer;

// Every `step`-th code point of [lo, hi].
struct Run {
    uint32_t lo, hi;
    uint32_t step;
};
// A Run whose characters map to themselves plus `delta`.
struct Shift {
    uint32_t lo, hi;
    uint32_t step;
    int32_t delta;
};
// A character that maps to two or three.
struct Expansion {
    uint32_t from;
    char32_t to[3];
};

#include "unicode_tables.inc"

template <class T, size_t N>
const T* find_run(const T (&table)[N], uint32_t c) {
    const T* it = std::lower_bound(std::begin(table), std::end(table), c, [](const T& r, uint32_t v) { return r.hi < v; });
    return it != std::end(table) && c >= it->lo && (c - it->lo) % it->step == 0 ? it : nullptr;
}

template <size_t N, size_t M>
void map_case(const Shift (&one)[N], const Expansion (&many)[M], char32_t c, U32& out) {
    if (const Shift* r = find_run(one, c)) {
        out.push_back((char32_t) ((int32_t) c + r->delta));
        return;
    }
    const auto* e = std::lower_bound(std::begin(many), std::end(many), (uint32_t) c,
                                     [](const Expansion& x, uint32_t v) { return x.from < v; });
    if (e == std::end(many) || e->from != c) {
        out.push_back(c);
        return;
    }
    for (const char32_t x : e->to) {
        if (x != 0) out.push_back(x);
    }
}

}  // namespace

U32 to_utf32(std::string_view text) {
    U32 out;
    out.reserve(text.size());
    const auto* s = (const uint8_t*) text.data();
    for (size_t i = 0; i < text.size();) {
        size_t len = 1;
        const uint32_t c = s[i] < 0x80 ? s[i] : decode_cp(s, text.size(), i, len);
        // a bad byte decodes as U+FFFD of one byte; the character itself has three
        if ((c == 0xFFFD && len == 1) || (c >= 0xD800 && c < 0xE000) || c > 0x10FFFF)
            throw_invalid("the text is not valid UTF-8 at byte %zu", i);
        out.push_back((char32_t) c);
        i += len;
    }
    return out;
}

std::string replace_bad_utf8(std::string_view text) {
    U32 out;
    const auto* s = (const uint8_t*) text.data();
    for (size_t i = 0; i < text.size();) {
        size_t len = 1;
        uint32_t c = s[i] < 0x80 ? s[i] : decode_cp(s, text.size(), i, len);
        if ((c >= 0xD800 && c < 0xE000) || c > 0x10FFFF) c = 0xFFFD;
        out.push_back((char32_t) c);
        i += len;
    }
    return to_utf8(out);
}

std::string to_utf8(std::u32string_view s) {
    std::string out;
    out.reserve(s.size());
    for (const char32_t c : s) program::json::put_utf8(out, (uint32_t) c);
    return out;
}

bool is_letter(char32_t c) { return (cpt_flag_table()[c] & kLetter) != 0; }
bool is_number(char32_t c) { return (cpt_flag_table()[c] & kNumber) != 0; }
bool is_decimal(char32_t c) { return find_run(kDecimal, c) != nullptr; }
bool is_alnum(char32_t c) { return (cpt_flag_table()[c] & (kLetter | kNumber)) != 0; }

bool is_white(char32_t c) {
    return (c >= 0x09 && c <= 0x0D) || c == 0x20 || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
           c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}
bool is_space(char32_t c) { return is_white(c) || (c >= 0x1C && c <= 0x1F); }

U32 casefold(std::u32string_view s) {
    U32 out;
    out.reserve(s.size());
    for (const char32_t c : s) map_case(kFold, kFoldLong, c, out);
    return out;
}

U32 upper(char32_t c) {
    U32 out;
    map_case(kUpper, kUpperLong, c, out);
    return out;
}

U32 strip(std::u32string_view s) {
    size_t a = 0, b = s.size();
    while (a < b && is_space(s[a])) ++a;
    while (b > a && is_space(s[b - 1])) --b;
    return U32(s.substr(a, b - a));
}

bool starts_at(const U32& s, size_t i, std::u32string_view literal) {
    return s.size() >= i + literal.size() && std::u32string_view(s).substr(i, literal.size()) == literal;
}

}  // namespace basalt::models::zonos3
