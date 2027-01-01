// src/models/zonos3/text/chunks.cpp - words with their break strength, packed into pieces under a code point budget.
#include "chunks.hpp"

#include <algorithm>
#include <iterator>
#include <string_view>

#include "basalt/throw.hpp"
#include "unicode.hpp"

namespace basalt::models::zonos3 {
namespace {

bool is_ascii_space(char32_t c) { return c == U' ' || (c >= 0x09 && c <= 0x0D); }

bool is_sentence_break(char32_t c) {
    return c == U'.' || c == U'!' || c == U'?' || c == U'\u3002' || c == U'\uFF01' || c == U'\uFF1F';
}

bool is_clause_break(char32_t c) {
    return c == U',' || c == U';' || c == U':' || c == U'\uFF0C' || c == U'\u3001' || c == U'\uFF1B' || c == U'\uFF1A';
}

// Full-width punctuation separates words without a space; ASCII punctuation stays with its word.
bool is_cjk_delimiter(char32_t c) { return c >= 0x80 && (is_sentence_break(c) || is_clause_break(c)); }

bool is_cjk_letter(char32_t c) {
    return (c >= 0x3040 && c <= 0x30FF) || (c >= 0x3400 && c <= 0x4DBF) || (c >= 0x4E00 && c <= 0x9FFF) ||
           (c >= 0xAC00 && c <= 0xD7A3);
}

// Code points [begin, end) and what the last of them ends.
struct Word {
    size_t begin, end;
    bool sentence, clause;
};

std::vector<Word> split_words(const U32& s) {
    std::vector<Word> words;
    for (size_t i = 0; i < s.size();) {
        if (is_ascii_space(s[i])) {
            ++i;
            continue;
        }
        size_t end = i + 1;
        if (!is_cjk_delimiter(s[i])) {
            while (end < s.size() && !is_ascii_space(s[end]) && !is_cjk_delimiter(s[end])) ++end;
        }
        words.push_back({i, end, is_sentence_break(s[end - 1]), is_clause_break(s[end - 1])});
        i = end;
    }
    return words;
}

// Cuts words over the budget into about equal pieces, only between two CJK letters.
std::vector<Word> fit_cjk_runs(const U32& s, const std::vector<Word>& words, size_t budget) {
    std::vector<Word> out;
    out.reserve(words.size());
    for (const Word& word : words) {
        const size_t length = word.end - word.begin;
        std::vector<size_t> cuts;
        if (length > budget) {
            for (size_t i = word.begin + 1; i < word.end; ++i) {
                if (is_cjk_letter(s[i - 1]) && is_cjk_letter(s[i])) cuts.push_back(i);
            }
        }
        if (cuts.empty()) {
            out.push_back(word);
            continue;
        }
        const size_t pieces = (length + budget - 1) / budget;
        size_t start = word.begin;
        for (size_t i = 1; i < pieces; ++i) {
            // the allowed cut nearest to the equal-piece position, after the previous cut
            const size_t ideal = word.begin + length * i / pieces;
            const auto next = std::lower_bound(cuts.begin(), cuts.end(), ideal);
            size_t cut = next != cuts.end() && *next > start ? *next : 0;
            if (next != cuts.begin()) {
                const size_t before = *std::prev(next);
                if (before > start && (cut == 0 || ideal - before < cut - ideal)) cut = before;
            }
            if (cut == 0) continue;
            out.push_back({start, cut, false, false});
            start = cut;
        }
        out.push_back({start, word.end, word.sentence, word.clause});
    }
    return out;
}

// The word after the piece that starts at `first`.
size_t piece_end(const std::vector<Word>& words, size_t first, size_t budget) {
    size_t hard_end = first;
    while (hard_end < words.size() && words[hard_end].end - words[first].begin <= budget) ++hard_end;
    hard_end = std::max(hard_end, first + 1);
    if (hard_end == words.size()) return hard_end;
    for (size_t i = hard_end; i > first + 1; --i) {
        if (words[i - 1].sentence) return i;
    }
    for (size_t i = hard_end; i > first + 1; --i) {
        if (words[i - 1].clause) return i;
    }
    return hard_end;
}

}  // namespace

std::vector<std::string> split_text(const std::string& text, int budget) {
    if (budget < 1) throw_invalid("the chunk size must be at least 1");
    U32 s = to_utf32(text);
    while (!s.empty() && is_ascii_space(s.back())) s.pop_back();
    s.erase(s.begin(), std::find_if_not(s.begin(), s.end(), is_ascii_space));
    if (s.empty()) return {};
    if (s.size() <= (size_t) budget) return {to_utf8(s)};

    const std::vector<Word> words = fit_cjk_runs(s, split_words(s), (size_t) budget);
    std::vector<std::string> out;
    for (size_t first = 0; first < words.size();) {
        const size_t end = piece_end(words, first, (size_t) budget);
        const size_t begin = words[first].begin;
        out.push_back(to_utf8(std::u32string_view(s).substr(begin, words[end - 1].end - begin)));
        first = end;
    }
    return out;
}

std::string collapse_line_breaks(const std::string& text) {
    const U32 s = to_utf32(text);
    U32 out;
    size_t content = 0;   // the end of what is written but for trailing spaces
    bool pending = false;
    for (const char32_t c : s) {
        if (is_space(c)) {
            if (c != U' ' && !pending) {
                out.resize(content);
                pending = true;
            }
            if (!pending) out.push_back(U' ');
            continue;
        }
        if (pending) out.push_back(U' ');
        pending = false;
        out.push_back(c);
        content = out.size();
    }
    if (pending) out.push_back(U' ');
    return to_utf8(out);
}

std::string language_code(const std::string& language) {
    static constexpr std::string_view kCodes[] = {"en_us", "en_gb", "fr_fr", "de", "es", "it", "pt_br", "ja", "cmn", "ko"};
    static constexpr std::string_view kAliases[][2] = {{"en", "en_us"}, {"fr", "fr_fr"}, {"pt", "pt_br"}, {"zh", "cmn"}};
    for (const auto& [alias, code] : kAliases) {
        if (language == alias) return std::string(code);
    }
    if (std::find(std::begin(kCodes), std::end(kCodes), language) == std::end(kCodes))
        throw_invalid("the language must be one of en_us, en_gb, fr_fr, de, es, it, pt_br, ja, cmn, ko (or en, fr, pt, zh)");
    return language;
}

}  // namespace basalt::models::zonos3
