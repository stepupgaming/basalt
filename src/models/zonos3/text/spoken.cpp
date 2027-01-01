// src/models/zonos3/text/spoken.cpp - languages by name, and the text normalisation library behind them (spoken.hpp).
#include "spoken.hpp"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <string_view>

#include "basalt/platform/dynlib.hpp"
#include "basalt/throw.hpp"
#include "prompt.hpp"
#include "unicode.hpp"

namespace basalt::models::zonos3 {
namespace {

#if defined(_WIN32)
constexpr const char* kLibrary = "zyphra_textnorm.dll";
#else
constexpr const char* kLibrary = "libzyphra_textnorm.so";
#endif

constexpr std::string_view kNames[][2] = {
    {"english", "en"}, {"german", "de"}, {"spanish", "es"}, {"french", "fr"}, {"italian", "it"}, {"portuguese", "pt"},
    {"japanese", "ja"}, {"chinese", "zh"}, {"mandarin", "zh"}, {"korean", "ko"}, {"dutch", "nl"}, {"polish", "pl"},
    {"turkish", "tr"}, {"ukrainian", "uk"}, {"czech", "cs"}, {"danish", "da"}, {"finnish", "fi"}, {"greek", "el"},
    {"norwegian", "nb"}, {"bokm\xC3\xA5l", "nb"}, {"norwegian bokm\xC3\xA5l", "nb"}, {"romanian", "ro"}, {"slovak", "sk"},
    {"bulgarian", "bg"}, {"hebrew", "he"}, {"thai", "th"}, {"tagalog", "tl"}, {"filipino", "tl"}, {"malay", "ms"},
    {"georgian", "ka"}, {"tamil", "ta"}, {"gujarati", "gu"}, {"kannada", "kn"}, {"malayalam", "ml"}, {"punjabi", "pa"},
    {"odia", "or"}, {"oriya", "or"}, {"russian", "ru"}, {"swedish", "sv"}, {"hungarian", "hu"}, {"arabic", "ar"},
    {"vietnamese", "vi"}, {"indonesian", "id"}, {"hindi", "hi"}, {"bengali", "bn"}, {"telugu", "te"}, {"marathi", "mr"},
    {"urdu", "ur"}};

constexpr char32_t kKeep = 0xE000, kKept = 0xE001;   // the library leaves what stands between these as typed

/// The C functions of zyphra-textnorm 0.3, built as a shared library with its `capi` feature.
struct Library {
    using Make = void* (*) (const char* tags, size_t n);
    using Normalize = char* (*) (const void* self, const char* text, size_t n, const char* language, size_t language_n);
    using Supported = int (*)(const char* language, size_t n);
    using Free = void (*)(char* text);

    platform::DynLib file = platform::DynLib::open_app(kLibrary);
    Normalize normalize = nullptr;
    Supported supported = nullptr;
    Free free = nullptr;
    void* self = nullptr;   // kept until the program ends; any thread may use it

    Library() {
        if (!file) return;
        const auto make = file.sym<Make>("zyphra_textnorm_new");
        normalize = file.sym<Normalize>("zyphra_textnorm_normalize");
        supported = file.sym<Supported>("zyphra_textnorm_supported");
        free = file.sym<Free>("zyphra_textnorm_free");
        if (make && normalize && supported && free) self = make(nullptr, 0);
    }
};

const Library& library() {
    static const Library one;
    if (!one.self) throw_invalid("naming a language spells numbers and dates out, which needs %s beside the program", kLibrary);
    return one;
}

}  // namespace

Speller speller(const std::string& language) {
    U32 key = casefold(strip(to_utf32(language)));
    std::replace(key.begin(), key.end(), U'_', U'-');
    const std::string name = to_utf8(key);
    if (name.empty() || name == "auto") return {};
    const auto* known = std::find_if(std::begin(kNames), std::end(kNames), [&](const auto& n) { return n[0] == name; });
    const std::string code(known != std::end(kNames) ? (*known)[1] : std::string_view(name).substr(0, name.find('-')));
    const Library& lib = library();
    if (!lib.supported(code.data(), code.size()))
        throw_invalid("unsupported language \"%s\": give a code such as en, de or pt-BR, or an English name", language.c_str());
    return [&lib, code](const std::string& text) {
        const std::string marked = mark_special_surfaces(text, kKeep, kKept);
        char* said = lib.normalize(lib.self, marked.data(), marked.size(), code.data(), code.size());
        U32 out = to_utf32(said);
        lib.free(said);
        std::erase_if(out, [](char32_t c) { return c == kKeep || c == kKept; });
        return to_utf8(out);
    };
}

}  // namespace basalt::models::zonos3
