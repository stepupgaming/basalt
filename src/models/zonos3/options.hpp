// src/models/zonos3/options.hpp - the flags ZONOS 3 takes on top of the common ones.
#pragma once

#include "basalt/program/options.hpp"
#include "models/zonos3/text/speech.hpp"

#include <string>
#include <vector>

namespace basalt::models::zonos3 {

struct Options final : program::CommonOptions {
    Options() {
        const Sampling s;
        greedy = false;
        temperature = s.temperature;
        top_k = s.top_k;
        top_p = s.top_p;
        max_context = kMaxRows;
        generates = false;   // no reply of text: nothing to end it with
    }
    struct Voice {
        std::string path, transcript;
    };
    std::string text, text_file, out;
    std::string hear, translate;   ///< a recording to write down, and the language to write it in
    std::string extend;            ///< a recording to go on from
    std::string language;          ///< of the text, whose numbers and dates are then spelled out
    std::vector<Voice> voices;
    std::vector<std::string> instructions;
};

/// Speaks --text (or goes on from --extend) to --out, writes down --hear (or answers --text about it), or serves requests on
/// stdin and stdout (program.cpp says how); the exit code.
int run_speech(const Options& o);

}  // namespace basalt::models::zonos3
