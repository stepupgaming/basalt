// tests/models/zonos3/text/text_test.cpp - ZONOS 3's text half against values from its Python: tags, pauses, token ids,
// prompt rows, the delay pattern, the programs and the sampler. CPU only.
//   zonos3_text_test <goldens.json> [tokenizer.json]
// The cases on the checkpoint's own tokenizer run when its file is given.
#include <cstdio>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>

#include "models/zonos3/text/chunks.hpp"
#include "models/zonos3/text/prompt.hpp"
#include "models/zonos3/text/sampler.hpp"
#include "models/zonos3/text/spoken.hpp"
#include "models/zonos3/text/tags.hpp"
#include "models/zonos3/text/tokenizer.hpp"
#include "program/grammar/json_value.hpp"

using namespace basalt::models::zonos3;
using basalt::program::grammar::JsonReader;
using basalt::program::grammar::JsonValue;

namespace {

int checks = 0, failures = 0;
constexpr int kTestLatentDim = 16;   // of the generator; the rows depend only on the frame count

void expect(bool ok, const std::string& what) {
    ++checks;
    if (ok) return;
    if (++failures <= 40) std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

const JsonValue& at(const JsonValue& v, const char* key) {
    const JsonValue* found = v.get(key);
    if (!found) throw std::runtime_error(std::string("the goldens have no ") + key);
    return *found;
}

std::vector<int32_t> ints(const JsonValue& v) {
    std::vector<int32_t> out;
    for (const JsonValue& x : v.items) out.push_back((int32_t) x.as_int());
    return out;
}

std::vector<std::string> strings(const JsonValue& v) {
    std::vector<std::string> out;
    for (const JsonValue& x : v.items) out.push_back(x.s);
    return out;
}

std::string join(const std::vector<int32_t>& ids) {
    std::string out;
    for (const int32_t id : ids) out += std::to_string(id) + " ";
    return out;
}

void expect_ids(const std::vector<int32_t>& got, const std::vector<int32_t>& want, const std::string& what) {
    expect(got == want, what + ": got " + join(got) + "| expected " + join(want));
}

template <class Action>
bool rejected(Action action) {
    try {
        action();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

std::string read_file(const char* path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error(std::string("cannot read ") + path);
    return {std::istreambuf_iterator<char>(in), {}};
}

// --- rows

std::vector<Op> ops_of(const JsonValue& list) {
    std::vector<Op> ops;
    for (const JsonValue& op : list.items) {
        const auto& a = op.items;
        if (a[0].s == "t") {
            ops.push_back(text_op(ints(a[1])));
        } else if (a[0].s == "l") {
            const int frames = (int) a[1].as_int();
            ops.push_back(ctx_op({std::vector<float>((size_t) (frames * a[2].as_int())), frames}, (int) a[3].as_int()));
        } else {
            ops.push_back(span_op(ints(a[1]), a[2].as_int() != 0));
        }
    }
    return ops;
}

void expect_segments(const Rows& rows, const JsonValue& ctx, const std::string& what) {
    expect(rows.ctx.size() == ctx.items.size(), what + " segment count");
    for (size_t i = 0; i < ctx.items.size() && i < rows.ctx.size(); ++i) {
        const CtxSegment& s = rows.ctx[i];
        expect_ids({s.row, s.rows, s.x, s.frames}, ints(ctx.items[i]), what + " segment");
    }
}

std::vector<int32_t> flat(const JsonValue& rows) {
    std::vector<int32_t> out;
    for (const JsonValue& r : rows.items) {
        if (!r.is(JsonValue::Type::Array)) return ints(rows);
        for (const JsonValue& x : r.items) out.push_back((int32_t) x.as_int());
    }
    return out;
}

void check_rows(const JsonValue& cases) {
    for (const JsonValue& r : at(cases, "rows").items) {
        const auto ops = ops_of(at(r, "ops"));
        const Rows rows = build_rows(ops);
        expect(count_rows(ops) == rows.n && rows.tokens.size() == (size_t) rows.n * kRowWidth, "row count");
        expect_ids(rows.tokens, flat(at(r, "tokens")), "rows");
        expect_segments(rows, at(r, "ctx"), "rows");
    }
    const JsonValue& too_long = at(cases, "rows_too_long");
    expect(rejected([&] { build_rows(ops_of(at(too_long, "ops")), (int) at(too_long, "max_rows").as_int()); }),
           "too many rows");
    for (const JsonValue& r : at(cases, "shear").items) {
        const auto codes = flat(at(r, "codes"));
        expect_ids(shear(codes.data(), (int) codes.size() / kCodebooks, at(r, "closed").as_int() != 0), flat(at(r, "out")),
                   "shear");
    }
    expect(rejected([] { build_rows({span_op({1, 2, 3}, true)}); }), "a span of a broken frame");
    expect(rejected([] { build_rows({ctx_op({}, 2)}); }), "a reference without latents");
}

// --- programs

void check_programs(const TextTokenizer& tokenizer, const JsonValue& cases) {
    int n = 0;
    for (const JsonValue& r : at(cases, "programs").items) {
        const std::string kind = at(r, "kind").s;
        const std::string what = kind + " case " + std::to_string(n++);
        const JsonValue& limit = at(r, "max_frames");
        const std::optional<int> max_frames = limit.is(JsonValue::Type::Null) ?
            std::nullopt : std::optional<int>((int) limit.as_int());
        std::unique_ptr<Program> program;
        if (kind == "audio_once") {
            program = std::make_unique<AudioOnce>(*max_frames, flat(at(r, "prefix")));
        } else {
            std::vector<std::pair<int, std::string>> turns;
            for (const JsonValue& t : at(r, "turns").items) turns.emplace_back((int) t.items[0].as_int(), t.items[1].s);
            program = std::make_unique<TurnsTts>(tokenizer, std::move(turns), max_frames);
        }
        expect(program->max_rows == at(r, "max_rows").as_int(), what + " max_rows");
        for (const JsonValue& step : at(r, "steps").items) {
            expect(program->mode() == Mode::Audio, what + " ended early");
            const AudioControls controls = program->audio_controls();
            expect_ids({controls.force.begin(), controls.force.end()}, ints(at(step, "force")), what + " force");
            expect_ids({controls.allow_eoa.begin(), controls.allow_eoa.end()}, ints(at(step, "allow")), what + " allow");
            ProgramEvents events;
            program->on_audio(ints(at(step, "row")).data(), events);
            expect_ids(events.frames, flat(at(step, "frames")), what + " frames");
            const JsonValue& finished = at(step, "finished");
            expect(events.finished.value_or("") == (finished.is(JsonValue::Type::Null) ? "" : finished.s), what + " ending");
            std::vector<int32_t> pending;
            for (const Row& row : program->pending) pending.insert(pending.end(), row.begin(), row.end());
            expect_ids(pending, flat(at(step, "pending")), what + " queued rows");
            program->pending.clear();
        }
        expect(program->mode() == Mode::Done, what + " not done");
    }
    expect(rejected([] { AudioOnce program(0); }), "a budget of no frames");
    expect(rejected([&] { TurnsTts program(tokenizer, {{17, "x"}}, std::nullopt); }), "speaker 17");
}

// --- text

void check_text(const JsonValue& cases) {
    for (const JsonValue& c : at(cases, "tags").items) {
        const std::string got = normalize_tags(c.items[0].s);
        expect(got == c.items[1].s,
               "normalize_tags \"" + c.items[0].s + "\": \"" + got + "\" expected \"" + c.items[1].s + "\"");
    }
    for (const JsonValue& c : at(cases, "pause_bucket").items)
        expect(pause_bucket(c.items[0].as_double()) == c.items[1].as_int(), "pause_bucket " + c.items[0].s);
    const auto surfaces = strings(at(cases, "pause_surface"));
    for (int k = 1; k <= 10; ++k) expect(pause_surface(k) == surfaces[(size_t) k - 1], "pause_surface");
    for (const JsonValue& c : at(cases, "drop_short_pauses").items)
        expect(drop_short_pauses(c.items[0].s) == c.items[1].s, "drop_short_pauses \"" + c.items[0].s + "\"");
    for (const JsonValue& c : at(cases, "drop_enclosing_quote").items)
        expect(drop_enclosing_quote(c.items[0].s) == c.items[1].s, "drop_enclosing_quote \"" + c.items[0].s + "\"");
    for (const JsonValue& c : at(cases, "chunk_max_frames").items)
        expect(chunk_max_frames(c.items[0].s) == c.items[1].as_int(), "chunk_max_frames");

    expect(mark_special_surfaces("[speaker:2] a [pause:0.5s]b [laughs]", U'<', U'>') == "<[speaker:2]> a <[pause:0.5s]>b [laughs]", "marks");
    expect(mark_special_surfaces("no tags", U'<', U'>') == "no tags" && mark_special_surfaces("", U'<', U'>').empty(), "no marks");
    for (const char* bad : {"\xC3", "a\xFF", "\xED\xA0\x80", "\xC0\x80", "\xF4\x90\x80\x80", "\xE2\x82"})
        expect(rejected([&] { normalize_tags(bad); }), "broken UTF-8");
    expect(normalize_tags("<sp\u212A:1>x") == "x", "the Kelvin sign is a k to a caseless match");
    expect(normalize_tags("[laughs] [door slams]") == "[laughs] [door slams]", "a bracket tag stays as typed");
    expect(normalize_tags("a\xEF\xBF\xBD" "b") == "ab", "U+FFFD is a character to drop, not broken UTF-8");
}

void check_speller() {
    expect(!speller("") && !speller(" Auto "), "no language, no speller");
    expect(rejected([] { speller("xx"); }), "an unknown language");
    Speller english;
    try {
        english = speller("English");
    } catch (const std::invalid_argument& e) {
        std::printf("the speller was not tested: %s\n", e.what());
        return;
    }
    const auto says = [](const char* language, const std::string& text, const std::string& want) {
        const std::string got = speller(language)(text);
        expect(got == want, std::string(language) + " \"" + text + "\": " + got);
    };
    says("en", "It costs $5.32.", "It costs five dollars thirty two cents.");
    says("en_US", "[speaker:1] It costs $5. [pause:0.5s] Bye, Dr. Smith! [backchannel:speaker:2] Yes.",
         "[speaker:1] It costs five dollars. [pause:0.5s] Bye, doctor Smith! [backchannel:speaker:2] Yes.");
    expect(english("").empty(), "nothing to spell");
    for (const char* name : {"German", "pt-BR", "zh_CN", "Norwegian Bokm\u00E5l", "ja"})
        expect(!rejected([&] { speller(name)("12"); }), name);
    expect(speller("German")("12") == speller("de")("12") && speller("de")("12") != english("12"), "a language by its name");
}

using Pieces = std::vector<std::string>;

void check_split(const std::string& text, int budget, const Pieces& want) {
    const Pieces got = split_text(text, budget);
    std::string line;
    for (const std::string& piece : got) line += "[" + piece + "]";
    expect(got == want, "split_text at " + std::to_string(budget) + " \"" + text + "\": " + line);
}

void check_chunks() {
    check_split("  \n ", 10, {});
    check_split("  short \n", 10, {"short"});
    check_split("One two. Three four five.", 12, {"One two.", "Three four", "five."});
    check_split("One, two three four", 14, {"One, two three", "four"});   // never back to the first word alone
    check_split("One two, three four", 15, {"One two,", "three four"});
    check_split("First one. Second, third fourth", 24, {"First one.", "Second, third fourth"});
    check_split("a supercalifragilistic b", 5, {"a", "supercalifragilistic", "b"});
    check_split("\u4F60\u597D\u3002\u518D\u89C1\u3002", 4, {"\u4F60\u597D\u3002", "\u518D\u89C1\u3002"});
    check_split("\u4E00\u4E8C\u4E09\u56DB\u4E94\u516D\u4E03", 3, {"\u4E00\u4E8C", "\u4E09\u56DB", "\u4E94\u516D\u4E03"});
    expect(rejected([] { split_text("x", 0); }), "a chunk size of 0");
}

// --- token ids and prompts

void check_split_rule() {
    const std::string text = "Hi  there 12345!!\n";
    std::vector<size_t> ends;
    split_pieces(text.data(), text.size(), ends);
    Pieces got;
    size_t from = 0;
    for (const size_t end : ends) {
        got.push_back(text.substr(from, end - from));
        from = end;
    }
    expect(got == Pieces{"Hi", " ", " there ", "123", "45", "!!\n"}, "the split rule");
}

void check_tts(const TextTokenizer& tokenizer, const JsonValue& section) {
    for (const JsonValue& c : at(section, "chat_ids").items)
        expect_ids(chat_text_ids(tokenizer, c.items[0].s), ints(c.items[1]), "chat_text_ids \"" + c.items[0].s + "\"");
    const auto voice_frames = ints(at(section, "voice_frames"));
    const auto history_codes = flat(at(section, "history_codes"));
    for (const JsonValue& r : at(section, "tts").items) {
        const std::string what = "tts \"" + at(r, "text").s + "\"";
        std::vector<Reference> voices;
        for (const JsonValue& v : at(r, "voices").items) {
            Reference voice;
            voice.frames = voice_frames[(size_t) v.items[0].as_int()];
            voice.latents.resize((size_t) voice.frames * kTestLatentDim);
            voice.transcript = v.items[1].s;
            voices.push_back(std::move(voice));
        }
        std::vector<HistoryTurn> history;
        for (const JsonValue& h : at(r, "history").items) {
            HistoryTurn turn;
            turn.text = h.items[0].s;
            turn.speaker = (int) h.items[1].as_int();
            if (h.items[2].is_true() || h.items[2].as_int() != 0) turn.codes = history_codes;
            turn.frames = (int) turn.codes.size() / kCodebooks;
            history.push_back(std::move(turn));
        }
        const JsonValue* limit = r.get("max_frames");
        std::optional<int> max_frames;
        if (limit && !limit->is(JsonValue::Type::Null)) max_frames = (int) limit->as_int();
        const auto build = [&] {
            return tts_prompt(tokenizer, at(r, "text").s, voices, strings(at(r, "instructions")), at(r, "pauses").is_true(),
                              history, max_frames, (int) at(r, "x_tts").as_int());
        };
        if (const JsonValue* error = r.get("error"); error && error->is_true()) {
            expect(rejected(build), what + " was accepted");
            continue;
        }
        const Prompt prompt = build();
        const Rows rows = build_rows(prompt.ops);
        expect_ids(rows.tokens, flat(at(r, "tokens")), what);
        expect_segments(rows, at(r, "ctx"), what);
        expect(prompt.cut == at(r, "cut").as_int(), what + " cut");
        expect((dynamic_cast<TurnsTts*>(prompt.program.get()) ? "turns" : "audio_once") == at(r, "program").s,
               what + " program");
        if (const JsonValue* max_rows = r.get("max_rows"))
            expect(prompt.program->max_rows == max_rows->as_int(), what + " max_rows");
    }
}

// --- sampler

uint64_t splitmix(uint64_t seed, uint64_t i) {
    uint64_t z = (seed << 20) + i + 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

std::vector<float> logits_of(const JsonValue& r, int n) {
    const uint64_t seed = (uint64_t) at(r, "seed").as_int();
    const bool coarse = at(r, "coarse").is_true();   // few values: many ties
    std::vector<float> out((size_t) n);
    for (int i = 0; i < n; ++i) {
        const uint64_t z = splitmix(seed, (uint64_t) i);
        out[(size_t) i] = (float) (coarse ? (double) ((int64_t) (z % 9) - 4) * 1.5
                                 : (double) ((int64_t) (z % 24001) - 12000) / 1000.0);
    }
    return out;
}

Sampling sampling_of(const JsonValue& v) {
    const auto f = [&](size_t i) { return std::strtof(v.items[i].s.c_str(), nullptr); };
    return {f(0), (int) v.items[1].as_int(), f(2), v.items.size() > 3 ? f(3) : 1.0f};
}

void check_sampler(const JsonValue& cases) {
    for (const JsonValue& r : at(at(cases, "sampler"), "audio").items) {
        AudioSampler sampler(sampling_of(at(r, "sampling")));
        for (const JsonValue& row : at(r, "window").items) sampler.push(ints(row).data());
        const auto logits = logits_of(r, kCodebooks * kAudioVocab);
        const auto force = ints(at(r, "force")), allow = ints(at(r, "allow"));
        AudioControls controls;
        for (size_t c = 0; c < (size_t) kCodebooks; ++c) {
            controls.force[c] = force[c];
            controls.allow_eoa[c] = (uint8_t) allow[c];
        }
        std::vector<float> u;
        for (const JsonValue& x : at(r, "u").items) u.push_back(std::strtof(x.s.c_str(), nullptr));
        std::vector<int32_t> out((size_t) kCodebooks);
        sampler.sample(logits.data(), u.data(), controls, out.data());
        expect_ids(out, ints(at(r, "out")), "sampled codes");
    }
    for (const JsonValue& r : at(at(cases, "sampler"), "column").items) {
        const int n = (int) at(r, "n").as_int();
        const auto x = logits_of(r, n);
        const float u = std::strtof(at(r, "u").s.c_str(), nullptr);
        expect(sample_column(x.data(), n, sampling_of(at(r, "sampling")), u) == at(r, "out").as_int(), "sample_column");
    }
    const JsonValue& uniforms = at(cases, "uniforms");
    Uniforms stream((uint32_t) at(uniforms, "seed").as_int());
    std::vector<float> got;
    for (int step = 0; step < 2; ++step) {
        for (const float u : stream.next()) got.push_back(u);
    }
    const auto& want = at(uniforms, "values").items;
    for (size_t i = 0; i < want.size(); ++i) expect(got[i] == std::strtof(want[i].s.c_str(), nullptr), "uniform draw");
}

void check_bad_tokenizers() {
    for (const char* json : {"", "{}", R"({"model":{"type":"WordLevel","vocab":{},"merges":[]}})",
                             R"({"model":{"type":"BPE","vocab":{"a":5},"merges":[]}})",
                             R"({"model":{"type":"BPE","vocab":{"a":0,"b":0},"merges":[]}})",
                             R"({"model":{"type":"BPE","vocab":{"a":0},"merges":[["a"]]}})"}) {
        TextTokenizer tokenizer;
        std::string err;
        expect(!tokenizer.load(json, err) && !err.empty(), std::string("a broken tokenizer was accepted: ") + json);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: zonos3_text_test goldens.json [tokenizer.json]\n");
        return 2;
    }
    try {
        JsonValue cases;
        std::string err;
        if (!JsonReader::parse(read_file(argv[1]), cases, err)) throw std::runtime_error(err);
        TextTokenizer tokenizer;
        if (!tokenizer.load(at(cases, "tokenizer_json").s, err)) throw std::runtime_error(err);
        check_text(cases);
        check_speller();
        check_chunks();
        check_split_rule();
        check_rows(cases);
        check_programs(tokenizer, cases);
        check_tts(tokenizer, cases);
        check_sampler(cases);
        check_bad_tokenizers();
        if (argc > 2) {
            TextTokenizer real;
            if (!real.load(read_file(argv[2]), err)) throw std::runtime_error(err);
            expect(real.vocab_size() == 40960, "the vocabulary's size");
            const JsonValue& section = at(cases, "real");
            for (const JsonValue& c : at(section, "ids").items)
                expect_ids(real.encode(c.items[0].s), ints(c.items[1]), "token ids of \"" + c.items[0].s + "\"");
            check_tts(real, section);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        ++failures;
    }
    std::printf("%d checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}
