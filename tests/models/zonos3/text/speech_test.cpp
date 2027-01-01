// tests/models/zonos3/text/speech_test.cpp - the speech driver over a backend that plays the model: endings, chunks and the
// voice the later ones take, seeds, dialogue turns, cancelling and failures. CPU only, no files.
#include <algorithm>
#include <cstdio>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "models/zonos3/text/speech.hpp"

using namespace basalt::models::zonos3;

namespace {

int failures = 0;
#define CHECK(c)                                                       \
    do {                                                               \
        if (!(c)) {                                                    \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c);  \
            ++failures;                                                \
        }                                                              \
    } while (0)

// Code c of the j-th row sampled in a chunk.
int32_t code_of(int j, int c) { return (j * 37 + c * 401) % kCodebookSize; }

// A model whose spans end after the lengths in `spans`, one after the other; a length of -1 never ends.
struct FakeModel : Backend {
    std::vector<int> spans;
    bool flat = false;            // every logit the same, so that only the draws decide
    int cancel_after = -1;        // rows
    std::string fail;             // the call that fails

    std::vector<Rows> prompts;
    std::vector<int> limits;
    std::vector<std::vector<int32_t>> fed;      // per chunk
    std::vector<std::vector<int32_t>> frames;   // per chunk
    std::vector<std::string> calls;
    std::vector<int> encoded;
    int span = -1, row = 0, sampled = 0, asked = 0, widest = 0;

    void logits(float* out) {
        const int end = spans[(size_t) span];
        std::fill(out, out + (size_t) kCodebooks * kAudioVocab, 0.0f);
        if (flat) {
            if (end >= 0 && row >= end) out[kEoa] = 1000.0f;
            return;
        }
        for (int c = 0; c < kCodebooks; ++c) out[c * kAudioVocab + code_of(sampled, c)] = 10.0f;
        if (end >= 0 && row == end) out[kEoa] = 40.0f;
    }
    std::vector<std::vector<int32_t>> twins;    // rows fed to each lane after the first
    std::vector<std::pair<std::string, bool>> words;   // what more_text() gives, and whether it is the end
    size_t word = 0;

    bool more_text(bool, std::string& text, bool& end, std::string&) override {
        if (word < words.size()) std::tie(text, end) = words[word++];
        return true;
    }
    bool begin(int lane, int, const Rows& prompt, int max_rows, float* out, std::string& err) override {
        calls.push_back(lane ? "twin" : "begin");
        if (fail == "begin") { err = "no memory"; return false; }
        if (lane) {   // a twin that likes another code: guidance pushes the request away from it
            twins.emplace_back(prompt.tokens);
            std::fill(out, out + (size_t) kCodebooks * kAudioVocab, 0.0f);
            return true;
        }
        prompts.push_back(prompt);
        limits.push_back(max_rows);
        fed.emplace_back();
        frames.emplace_back();
        ++span;
        row = sampled = 0;
        logits(out);
        return true;
    }
    bool step(int lane, const Rows& rows, float* out, std::string& err) override {
        if (fail == "step") { err = "the card is gone"; return false; }
        if (lane) {
            auto& twin = twins[(size_t) lane - 1];
            twin.insert(twin.end(), rows.tokens.begin(), rows.tokens.end());
            std::fill(out, out + (size_t) kCodebooks * kAudioVocab, 0.0f);
            return true;
        }
        const int n = rows.n;
        fed.back().insert(fed.back().end(), rows.tokens.begin(), rows.tokens.end());
        if (!words.empty() && fed.back().size() == rows.tokens.size()) {   // a live text's first words
            logits(out);
            return true;
        }
        widest = std::max(widest, n);
        ++sampled;
        ++row;
        if (n > 1) {   // the next speaker's turn
            ++span;
            row = 0;
        }
        logits(out);
        return true;
    }
    bool on_frames(const int32_t* codes, int n, std::string& err) override {
        if (fail == "on_frames") { err = "closed"; return false; }
        frames.back().insert(frames.back().end(), codes, codes + (size_t) n * kCodebooks);
        return true;
    }
    bool on_chunk_end(int chunk, int chunks, std::string&) override {
        calls.push_back("end " + std::to_string(chunk) + "/" + std::to_string(chunks));
        return true;
    }
    bool encode_latents(const std::vector<int32_t>& codes, int n, ContextAudio& out, std::string& err) override {
        calls.push_back("encode");
        if (fail == "encode") { err = "no encoder"; return false; }
        CHECK(codes.size() == (size_t) n * kCodebooks);
        encoded.push_back(n);
        out.frames = 2 * n;
        out.latents.assign((size_t) out.frames * kLatentDim, 0.25f);
        return true;
    }
    bool cancelled() override { return cancel_after >= 0 && asked++ >= cancel_after; }
};

using Calls = std::vector<std::string>;

TextTokenizer make_tokenizer() {
    // one token per printable ASCII character, the space as the byte alphabet spells it
    std::string vocab = "\"\xC4\xA0\":0";
    int id = 1;
    for (char c = '!'; c <= '~'; ++c) {
        const std::string text = c == '"' || c == '\\' ? std::string("\\") + c : std::string(1, c);
        vocab += ",\"" + text + "\":" + std::to_string(id++);
    }
    TextTokenizer tokenizer;
    std::string err;
    CHECK(tokenizer.load("{\"model\":{\"type\":\"BPE\",\"vocab\":{" + vocab + "},\"merges\":[]}}", err));
    return tokenizer;
}

SpeechRequest request_of(const std::string& text) {
    SpeechRequest r;
    r.text = text;
    r.sampling.temperature = 0.0f;
    return r;
}

Reference voice_of(int frames) {
    Reference voice;
    voice.frames = frames;
    voice.latents.assign((size_t) frames * kLatentDim, 0.5f);
    return voice;
}

void check_frames(const std::vector<int32_t>& got, int n) {
    CHECK(got.size() == (size_t) n * kCodebooks);
    for (size_t i = 0; i < got.size(); ++i) {
        const int f = (int) i / kCodebooks, c = (int) i % kCodebooks;
        if (got[i] == code_of(f + c, c)) continue;
        CHECK(!"a frame's codes come from the rows the delay puts them in");
        return;
    }
}

void one_chunk(const TextTokenizer& tokenizer) {
    FakeModel model;
    model.spans = {20};
    const SpeechRequest request = request_of("Hello there.");
    const SpeechResult result = speak(tokenizer, request, model);
    CHECK(result.status == SpeechStatus::Done && result.error.empty());
    CHECK(!result.length_stop && result.frames == 20 && result.chunks == 1);
    CHECK((model.calls == Calls{"begin", "end 0/1"}));
    check_frames(model.frames[0], 20);
    // the last sampled row ends the chunk and is not fed
    CHECK(model.fed[0].size() == (size_t) (20 + kCodebooks - 1) * kRowWidth);
    for (size_t j = 0; j < 20; ++j) {
        CHECK(model.fed[0][j * kRowWidth + 9] == code_of((int) j, 9));
        CHECK(model.fed[0][j * kRowWidth + kCodebooks] == kTextPad);
    }
    CHECK(model.limits[0] == model.prompts[0].n + chunk_max_frames("Hello there.") + kCodebooks);
    CHECK(model.prompts[0].ctx.empty());
}

void length_stop(const TextTokenizer& tokenizer) {
    FakeModel model;
    model.spans = {-1};
    SpeechRequest request = request_of("Hello there.");
    request.max_frames = 15;
    const SpeechResult result = speak(tokenizer, request, model);
    CHECK(result.status == SpeechStatus::Done && result.length_stop && result.frames == 15);
    check_frames(model.frames[0], 15);
}

void first_chunk_is_the_voice(const TextTokenizer& tokenizer) {
    FakeModel model;
    model.spans = {12, 14, 16};
    SpeechRequest request = request_of("First one. Second one. Third one.");
    request.chunk_size = 12;
    CHECK((speech_chunks(request) == std::vector<std::string>{"First one.", "Second one.", "Third one."}));
    const SpeechResult result = speak(tokenizer, request, model);
    CHECK(result.status == SpeechStatus::Done && result.chunks == 3 && result.frames == 42);
    CHECK((model.calls == Calls{"begin", "end 0/3", "encode", "begin", "end 1/3", "begin", "end 2/3"}));
    CHECK((model.encoded == std::vector<int>{12}));
    CHECK(model.prompts[0].ctx.empty());
    for (size_t i = 1; i < 3; ++i) {
        CHECK(model.prompts[i].ctx.size() == 1);
        CHECK(model.prompts[i].ctx[0].frames == 24 && model.prompts[i].ctx[0].rows == 12);
        // system, task, speaker 1, " First one." and the audio mark come before the voice
        CHECK(model.prompts[i].ctx[0].row == 2 + 1 + 11 + 1);
    }

    FakeModel voiced;
    voiced.spans = {12, 14, 16};
    request.voices = {voice_of(7)};
    CHECK(speak(tokenizer, request, voiced).status == SpeechStatus::Done);
    CHECK(voiced.encoded.empty());
    for (const Rows& prompt : voiced.prompts)
        CHECK(prompt.ctx.size() == 1 && prompt.ctx[0].frames == 7 && prompt.ctx[0].rows == 4);
}

void long_first_chunk(const TextTokenizer& tokenizer) {
    const int longest = kMaxReferenceSeconds * kFrameRate;
    FakeModel model;
    model.spans = {longest + 5, 10};
    SpeechRequest request = request_of("First one. Second one.");
    request.chunk_size = 12;
    request.max_frames = kMaxFrames;
    CHECK(speak(tokenizer, request, model).status == SpeechStatus::Done);
    CHECK((model.encoded == std::vector<int>{longest}));
    CHECK(model.prompts[1].ctx[0].row == 2 + 1 + 1);   // no transcript: the sound was cut
}

void silent_chunk(const TextTokenizer& tokenizer) {
    FakeModel model;
    model.spans = {1, -1};
    SpeechRequest request = request_of("One. Two.");
    request.chunk_size = 5;
    request.max_frames = 1;
    const SpeechResult result = speak(tokenizer, request, model);
    CHECK(result.status == SpeechStatus::Done && result.chunks == 2 && result.frames == 2 && result.length_stop);
}

void seeds(const TextTokenizer& tokenizer) {
    SpeechRequest request = request_of("First one. Second one.");
    request.chunk_size = 12;
    request.sampling = Sampling{};
    request.seed = 41;
    const auto run = [&] {
        FakeModel model;
        model.flat = true;
        model.spans = {20, 20};
        CHECK(speak(tokenizer, request, model).status == SpeechStatus::Done);
        return model.frames;
    };
    const auto a = run(), b = run();
    CHECK(a == b && a[0] != a[1]);
    request.seed = 42;
    const auto c = run();
    CHECK(c[0] == a[1] && c[1] != a[1]);   // chunk i draws from seed + i
}

void dialogue(const TextTokenizer& tokenizer) {
    FakeModel model;
    model.spans = {12, 15};
    SpeechRequest request = request_of("[speaker:1] Hi. [speaker:2] Yes.");
    request.pauses = true;
    request.chunk_size = 5;   // a dialogue stays whole
    const SpeechResult result = speak(tokenizer, request, model);
    CHECK(result.status == SpeechStatus::Done && result.frames == 27 && result.chunks == 1 && !result.length_stop);
    CHECK(model.calls.size() == 2 && model.widest == 1 + 3 + 4 + 2);   // span end, turn marks, "Yes.", turn marks
    CHECK((int) model.fed[0].size() / kRowWidth + model.prompts[0].n <= model.limits[0]);

    FakeModel capped;
    capped.spans = {12, 15};
    request.max_frames = 12;   // all turns together
    const SpeechResult cut = speak(tokenizer, request, capped);
    CHECK(cut.status == SpeechStatus::Done && cut.frames == 12 && cut.length_stop);
}

void default_chunks() {
    const auto chunks = [](const char* sentence, int n, float guidance = 1.0f) {
        SpeechRequest request;
        for (int i = 0; i < n; ++i) request.text += sentence;
        request.guidance.tag = guidance;
        return speech_chunks(request).size();
    };
    const char* ten = "Ten chars. ";                         // 11 code points, the last one's space is no part of a chunk
    CHECK(chunks(ten, 227) == 1 && chunks(ten, 228) == 2);   // 2496 and 2507
    CHECK(chunks(ten, 90, 2.0f) == 1 && chunks(ten, 92, 2.0f) == 2);
    const char* chinese = "\xE4\xBD\xA0\xE5\xA5\xBD\xE5\x90\x97\xE5\xA5\xBD";   // four letters, no break
    CHECK(chunks(chinese, 250) == 1 && chunks(chinese, 251) == 2);
}

std::string seven(const std::string& text) {
    std::string out = text;
    if (const size_t at = out.find('7'); at != std::string::npos) out.replace(at, 1, "seven");
    return out;
}

void prepared_text(const TextTokenizer& tokenizer) {
    SpeechRequest request = request_of("\"Hello [pause:0.1] there\"");
    CHECK((speech_chunks(request) == std::vector<std::string>{"Hello there"}));
    request.text = "a <b>7</b> [pause:0.1] b";
    request.spell = seven;   // after the tags, before the short pauses are dropped
    CHECK((speech_chunks(request) == std::vector<std::string>{"a seven b"}));

    FakeModel model;
    model.spans = {10};
    request = request_of("Hi.");
    HistoryTurn turn;
    turn.text = "So";
    turn.frames = 3;
    turn.codes.assign(3 * kCodebooks, 5);
    request.history = {turn};
    CHECK(speak(tokenizer, request, model).status == SpeechStatus::Done);
    // system, task | user, speaker, "So", assistant, audio, span, end | user, "Hi.", assistant, audio
    CHECK(model.prompts[0].n == 2 + 2 + 2 + 2 + 3 + kCodebooks + 1 + 1 + 3 + 2);
}

void refusals(const TextTokenizer& tokenizer) {
    const auto refused = [&](auto change) {
        SpeechRequest request = request_of("Hello.");
        change(request);
        FakeModel model;
        model.spans = {10};
        const SpeechResult result = speak(tokenizer, request, model);
        return result.status == SpeechStatus::BadRequest && !result.error.empty() && model.calls.empty();
    };
    CHECK(refused([](SpeechRequest& r) { r.text = ""; }));
    CHECK(refused([](SpeechRequest& r) { r.text = " <b></b> "; }));
    CHECK(refused([](SpeechRequest& r) { r.text = "a\xFF"; }));
    CHECK(refused([](SpeechRequest& r) { r.max_frames = 0; }));
    CHECK(refused([](SpeechRequest& r) { r.max_frames = kMaxFrames + 1; }));
    CHECK(refused([](SpeechRequest& r) { r.sampling.temperature = -1.0f; }));
    CHECK(refused([](SpeechRequest& r) { r.sampling.top_p = 1.5f; }));
    CHECK(refused([](SpeechRequest& r) { r.sampling.top_k = -1; }));
    CHECK(refused([](SpeechRequest& r) { r.sampling.repetition_penalty = 0.5f; }));
    CHECK(refused([](SpeechRequest& r) { r.chunk_size = 0; }));
    CHECK(refused([](SpeechRequest& r) { r.task = SpeechTask::Continue; }));
    CHECK(refused([](SpeechRequest& r) { r.task = SpeechTask::Continue, r.prefix.assign(kCodebooks + 1, 5); }));
    CHECK(refused([](SpeechRequest& r) { r.voices = {Reference{}}; }));
    CHECK(refused([](SpeechRequest& r) { r.voices = {voice_of(2 * kMaxRows)}; }));   // longer than the model's rows
}

void endings(const TextTokenizer& tokenizer) {
    for (const char* call : {"begin", "step", "on_frames", "encode"}) {
        FakeModel model;
        model.spans = {12, 12};
        model.fail = call;
        SpeechRequest request = request_of("First one. Second one.");
        request.chunk_size = 12;
        const SpeechResult result = speak(tokenizer, request, model);
        CHECK(result.status == SpeechStatus::Failed && !result.error.empty());
        CHECK(model.prompts.size() <= 1);
    }
    FakeModel model;
    model.spans = {-1};
    model.cancel_after = 5;
    const SpeechResult result = speak(tokenizer, request_of("Hello."), model);
    CHECK(result.status == SpeechStatus::Cancelled && result.error.empty() && model.fed[0].size() == 5 * (size_t) kRowWidth);
}

// The twins are fed the request's own codes, and only the request's frames are heard.
void guidance(const TextTokenizer& tokenizer) {
    FakeModel model;
    model.spans = {20};
    SpeechRequest request = request_of("Hello there.");
    request.voices = {voice_of(4)};
    request.instructions = {"A calm voice."};
    request.guidance = {1.4f, 2.0f, 1.5f};   // no tag in the text: no twin for it
    const SpeechResult result = speak(tokenizer, request, model);
    CHECK(result.status == SpeechStatus::Done && result.frames == 20);
    CHECK((model.calls == Calls{"begin", "twin", "twin", "end 0/1"}));
    check_frames(model.frames[0], 20);
    for (const auto& twin : model.twins) {
        CHECK(twin.size() > model.fed[0].size());
        CHECK(std::equal(model.fed[0].rbegin(), model.fed[0].rend(), twin.rbegin()));
    }
    FakeModel off;
    off.spans = {20};
    request.guidance = {};
    (void) speak(tokenizer, request, off);
    CHECK((off.calls == Calls{"begin", "end 0/1"}));
    request.guidance.tag = 0.5f;
    CHECK(speak(tokenizer, request, off).status == SpeechStatus::BadRequest);
}

void generated_sound(const TextTokenizer& tokenizer) {
    for (const char* text : {" Rain on a tin roof. ", ""}) {
        FakeModel model;
        model.spans = {12};
        SpeechRequest request = request_of(text);
        request.task = SpeechTask::Generate;
        const SpeechResult result = speak(tokenizer, request, model);
        CHECK(result.status == SpeechStatus::Done && result.frames == 12);
        const Rows& prompt = model.prompts[0];
        CHECK(prompt.tokens[kCodebooks] == (*text ? kSystem : kBos));
        CHECK(prompt.tokens[(size_t) prompt.n * kRowWidth - 1] == (*text ? kAudio : kEos));
    }
}

// The prompt ends in the recording's codes, and only what the model adds is given out.
void continued_sound(const TextTokenizer& tokenizer) {
    FakeModel model;
    model.spans = {12};
    SpeechRequest request = request_of("");
    request.task = SpeechTask::Continue;
    request.prefix.assign(4 * kCodebooks, 5);
    const SpeechResult result = speak(tokenizer, request, model);
    CHECK(result.status == SpeechStatus::Done && result.frames == 12 && result.chunks == 1);
    CHECK((model.calls == Calls{"begin", "end 0/1"}));
    const Rows& prompt = model.prompts[0];
    CHECK(prompt.n == 2 + 4);
    CHECK(prompt.tokens[kCodebooks] == kBos && prompt.tokens[kRowWidth + kCodebooks] == kEos);
    CHECK(prompt.tokens[2 * kRowWidth] == 5);
    CHECK(model.frames[0].size() == 12 * (size_t) kCodebooks);
}

std::vector<int32_t> text_column(const std::vector<int32_t>& rows) {
    std::vector<int32_t> out;
    for (size_t i = kCodebooks; i < rows.size(); i += kRowWidth) out.push_back(rows[i]);
    return out;
}

// Words that come while others are spoken: one sequence, its chunks joined by <more>, the last one marked.
void live_text(const TextTokenizer& tokenizer) {
    FakeModel model;
    model.spans = {15, 18};
    model.words = {{"One two", false}, {" three ", false}, {"four", false}, {" five.", true}};
    SpeechRequest request = request_of("");
    request.task = SpeechTask::Live;
    request.live.lookahead = 0;
    const SpeechResult result = speak(tokenizer, request, model);
    CHECK(result.status == SpeechStatus::Done && result.error.empty() && result.chunks == 1);
    CHECK((model.calls == Calls{"begin", "end 0/1"}));
    const std::vector<int32_t> fed = text_column(model.fed[0]);
    CHECK(fed.front() == kUser);
    CHECK(std::count(fed.begin(), fed.end(), kMore) == 1);
    CHECK(std::count(fed.begin(), fed.end(), kAudio) == 2);
    CHECK(std::count(fed.begin(), fed.end(), kEot) == 1);
    CHECK(std::count(fed.begin(), fed.end(), kAssistant) == 1);
    CHECK(result.frames == 15 + 18);

    const auto spoken = [&](const char* text, const Speller& spell) {
        FakeModel m;
        m.spans = {15};
        m.words = {{text, true}};
        request.spell = spell;
        CHECK(speak(tokenizer, request, m).status == SpeechStatus::Done);
        return m.fed[0];
    };
    CHECK(spoken("One of 7.", seven) == spoken("One of seven.", {}));
    CHECK(spoken("One of 7.", {}) != spoken("One of seven.", {}));

    FakeModel silent;
    silent.spans = {5};
    silent.words = {{"  ", true}};
    CHECK(speak(tokenizer, request, silent).status == SpeechStatus::Failed && silent.calls.size() == 1);
}

}  // namespace

int main() {
    const TextTokenizer tokenizer = make_tokenizer();
    guidance(tokenizer);
    generated_sound(tokenizer);
    continued_sound(tokenizer);
    live_text(tokenizer);
    one_chunk(tokenizer);
    length_stop(tokenizer);
    first_chunk_is_the_voice(tokenizer);
    long_first_chunk(tokenizer);
    silent_chunk(tokenizer);
    seeds(tokenizer);
    dialogue(tokenizer);
    default_chunks();
    prepared_text(tokenizer);
    refusals(tokenizer);
    endings(tokenizer);
    std::printf("%s (%d failures)\n", failures ? "FAILED" : "all passed", failures);
    return failures ? 1 : 0;
}
