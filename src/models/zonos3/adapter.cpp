// ZONOS 3 adapter: a speech model, which has its own start and serving (program.cpp) and no chat.
#include "models/zonos3/adapter.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flag_table.hpp"
#include "basalt/model/flags.hpp"
#include "models/zonos3/options.hpp"

namespace basalt::models::zonos3 {
namespace {

constexpr const char* kArch = "zonos3";

uint64_t key_u(const GgufFile& g, const char* suffix) {
    const MetaValue* v = g.get(std::string(kArch) + "." + suffix);
    return v ? v->u : 0;
}

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::vector<std::string> shipped_profiles(const std::string& key) const override {
        if (key != "zonos3-48x256") return {};
        return {key + ".prof"};
    }
    std::string validate(const GgufFile& g) const override {
        const MetaValue* arch = g.get("general.architecture");
        if (!arch) return "missing general.architecture";
        if (arch->s != kArch) return "architecture is '" + arch->s + "', this adapter requires '" + kArch + "'";
        for (const char* k : {"block_count", "embedding_length", "expert_count", "expert_used_count"})
            if (key_u(g, k) == 0) return std::string("missing or zero ") + kArch + "." + k;
        return {};
    }
    model::ModelDesc describe(const GgufFile& g) const override {
        model::ModelDesc d;
        d.arch = kArch;
        d.n_layers = (int64_t) key_u(g, "block_count");
        d.n_embd = (int64_t) key_u(g, "embedding_length");
        d.n_expert = (int64_t) key_u(g, "expert_count");
        d.n_expert_used = (int64_t) key_u(g, "expert_used_count");
        d.context_length = kMaxRows;
        return d;
    }
    std::optional<int> run(program::CommonOptions& o, std::vector<program::GpuCard>&) const override {
        return run_speech(static_cast<const Options&>(o));
    }
    std::unique_ptr<program::CommonOptions> make_options() const override { return std::make_unique<Options>(); }
    bool apply_flag(const model::FlagRow& row, const model::FlagValue& value, model::FlagArgs&, program::CommonOptions& common,
                    int& code) const override {
        using model::Flag;
        Options& o = static_cast<Options&>(common);
        const std::string text = value.text != nullptr ? value.text : "";
        switch (row.id) {
        case Flag::text: o.text = text; break;
        case Flag::text_file: o.text_file = text; break;
        case Flag::voice: o.voices.push_back({text, ""}); break;
        case Flag::voice_text:
            if (o.voices.empty()) {
                basalt::log::error("basalt", "--voice-text follows the --voice it belongs to");
                code = 2;
            } else {
                o.voices.back().transcript = text;
            }
            break;
        case Flag::instructions: o.instructions.push_back(text); break;
        case Flag::out: o.out = text; break;
        case Flag::hear: o.hear = text; break;
        case Flag::translate: o.translate = text; break;
        case Flag::extend: o.extend = text; break;
        case Flag::language: o.language = text; break;
        default: return false;
        }
        return true;
    }
    std::optional<int> finish_flags(program::CommonOptions& common) const override {
        const Options& o = static_cast<const Options&>(common);
        if (o.serve || o.gpu_plan) return std::nullopt;
        if (!o.hear.empty()) {
            const bool speaks = !o.text_file.empty() || !o.out.empty() || !o.voices.empty() || !o.extend.empty() || !o.language.empty();
            if (!speaks && (o.translate.empty() || o.text.empty())) return std::nullopt;
            basalt::log::error("basalt", "--hear writes its answer out: it takes --instructions, and --translate or a question in --text");
            return 2;
        }
        if (!o.translate.empty()) {
            basalt::log::error("basalt", "--translate needs the recording: --hear FILE.wav");
            return 2;
        }
        if (!o.extend.empty()) {
            if (!o.text.empty() || !o.text_file.empty() || !o.voices.empty() || !o.instructions.empty() || !o.language.empty()) {
                basalt::log::error("basalt", "--extend goes on from the recording alone: it takes no words, voice or instructions");
                return 2;
            }
        } else if (o.text.empty() == o.text_file.empty()) {
            basalt::log::error("basalt", "give the words to speak with --text or --text-file, or a recording with --hear or --extend (or --serve)");
            return 2;
        }
        if (o.out.empty()) {
            basalt::log::error("basalt", "--out FILE.wav is required");
            return 2;
        }
        return std::nullopt;
    }
    model::TokenizerSpec tokenizer_spec() const override { return {"", ""}; }
    model::TokenNames token_names() const override { return {}; }
    PreTokenizer pretokenizer() const override { return {}; }
    program::grammar::ToolForm tool_form() const override { return {}; }
    program::GpuModes gpu_modes() const override { return {0, 0, 0, false, false}; }
    int max_slots() const override { return 1; }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::zonos3
