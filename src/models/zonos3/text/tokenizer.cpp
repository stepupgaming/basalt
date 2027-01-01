// src/models/zonos3/text/tokenizer.cpp - reads the checkpoint's tokenizer.json and splits text into the pieces BPE merges.
#include "tokenizer.hpp"

#include "basalt/throw.hpp"
#include "program/grammar/json_value.hpp"
#include "program/tokenizer/unicode_flags.hpp"
#include "unicode.hpp"

namespace basalt::models::zonos3 {
namespace {

using program::grammar::JsonReader;
using program::grammar::JsonValue;
using Type = JsonValue::Type;

// neither white space, a letter nor a number
bool is_other(char32_t c) { return !is_white(c) && !is_letter(c) && !is_number(c); }

// The end of the split rule's match at i, or i when there is none.
size_t match_at(const U32& s, size_t i) {
    const size_t n = s.size();
    if (is_number(s[i])) {
        size_t j = i;
        while (j < n && j - i < 3 && is_number(s[j])) ++j;
        return j;
    }
    const size_t j = i + (s[i] == U' ' ? 1 : 0);
    size_t k = j;
    while (k < n && is_other(s[k])) ++k;
    if (k - j >= 2) {
        while (k < n && (s[k] == U'\r' || s[k] == U'\n' || s[k] == U'/')) ++k;
        return k;
    }
    if (s[i] == U' ') {
        size_t e = i;
        while (e < n && s[e] == U' ') ++e;
        if (e == n || is_white(s[e])) return e;
        if (e - i >= 2) return e - 1;
    }
    return i;
}

}  // namespace

void split_pieces(const char* text, size_t size, std::vector<size_t>& ends) {
    ends.clear();
    U32 s;
    std::vector<size_t> offsets;
    s.reserve(size);
    offsets.reserve(size + 1);
    for (size_t i = 0; i < size;) {
        size_t len = 1;
        s.push_back((char32_t) program::tokenizer::decode_cp((const uint8_t*) text, size, i, len));
        offsets.push_back(i);
        i += len;
    }
    offsets.push_back(size);
    size_t gap = 0;
    for (size_t i = 0; i < s.size();) {
        const size_t e = match_at(s, i);
        if (e == i) {
            ++i;
            continue;
        }
        if (gap < i) ends.push_back(offsets[i]);
        ends.push_back(offsets[e]);
        i = gap = e;
    }
    if (gap < s.size()) ends.push_back(size);
}

bool TextTokenizer::load(std::string_view json, std::string& err) {
    JsonValue root;
    if (!JsonReader::parse(std::string(json), root, err)) {
        err = "tokenizer.json: " + err;
        return false;
    }
    const auto fail = [&](const char* what) {
        err = std::string("tokenizer.json: ") + what;
        return false;
    };
    const JsonValue* model = root.get("model");
    const JsonValue* type = model ? model->get("type") : nullptr;
    const JsonValue* vocab = model ? model->get("vocab") : nullptr;
    const JsonValue* merges = model ? model->get("merges") : nullptr;
    if (!type || type->s != "BPE" || !vocab || !vocab->is(Type::Object) || !merges || !merges->is(Type::Array))
        return fail("not a BPE model with a vocabulary and merges");

    const size_t n = vocab->members.size();
    std::vector<const std::string*> tokens(n);
    std::string vocab_json = "{";
    for (const auto& [token, value] : vocab->members) {
        int64_t id = -1;
        if (!value.parse_int64(id) || id < 0 || (size_t) id >= n || tokens[(size_t) id])
            return fail("the ids are not 0..n-1");
        tokens[(size_t) id] = &token;
        if (vocab_json.size() > 1) vocab_json += ',';
        vocab_json += JsonValue::quote(token) + ":" + std::to_string(id);
    }
    vocab_json += '}';

    std::string merges_txt;
    for (const JsonValue& pair : merges->items) {
        if (pair.items.size() != 2) return fail("a merge is not a pair");
        merges_txt += pair.items[0].s + " " + pair.items[1].s + "\n";
    }

    std::vector<char> control(n, 0);
    if (const JsonValue* added = root.get("added_tokens")) {
        for (const JsonValue& token : added->items) {
            const JsonValue* id_value = token.get("id");
            const JsonValue* content = token.get("content");
            int64_t id = -1;
            if (!id_value || !content || !id_value->parse_int64(id) || id < 0 || (size_t) id >= n ||
                *tokens[(size_t) id] != content->s)
                return fail("an added token is not in the vocabulary");
            control[(size_t) id] = 1;
        }
    }
    std::string types_json = "[";
    for (size_t id = 0; id < n; ++id) {
        if (id > 0) types_json += ',';
        types_json += control[id] ? '3' : '1';
    }
    types_json += ']';

    const JsonValue* ignore = model->get("ignore_merges");
    bpe_.set_pretokenize(split_pieces);
    bpe_.set_ignore_merges(ignore && ignore->is_true());
    return bpe_.load(vocab_json, merges_txt, types_json, err);
}

std::vector<int32_t> TextTokenizer::encode(std::string_view text) const {
    (void) to_utf32(text);   // refuses what is not UTF-8
    std::vector<int32_t> out;
    std::string err;
    if (!bpe_.encode(text, true, {}, {}, out, err)) throw_invalid("the text cannot be tokenized: %s", err.c_str());
    return out;
}

}  // namespace basalt::models::zonos3
