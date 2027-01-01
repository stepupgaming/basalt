// src/models/zonos3/text/spoken.hpp - text as it is read out: "It costs $5.32." -> "It costs five dollars thirty two
// cents.". The rules are Zyphra's text normalisation library's, loaded at run time from beside the program.
#pragma once

#include <functional>
#include <string>

namespace basalt::models::zonos3 {

/// Text to its spoken form; an empty one leaves text as typed.
using Speller = std::function<std::string(const std::string&)>;

/// The speller of a language given as a code ("de"), a locale ("pt-BR") or an English name ("German"); empty for "" and
/// "auto". It leaves [speaker:k], [backchannel:speaker:k] and [pause:x] as typed. Throws std::invalid_argument for a
/// language the library does not have, and for any language when the library is not there.
Speller speller(const std::string& language);

}  // namespace basalt::models::zonos3
