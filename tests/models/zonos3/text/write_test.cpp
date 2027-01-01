// tests/models/zonos3/text/write_test.cpp - the text driver over a backend that plays the model: prompts, masks, decoding,
// windows, earlier text, streamed sound, log-probabilities and refusals. CPU only, no files.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "models/zonos3/text/write.hpp"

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

constexpr int kDim = 1024;

// A model that says the ids in `script`, one after the other, whatever it is fed.
struct FakeModel : TextBackend {
    std::vector<int32_t> script;
    std::vector<std::pair<int, bool>> sounds;   // frames of each stretch, and whether it is the last
    size_t said = 0, heard = 0;
    std::vector<Rows> prompts;
    std::vector<int32_t> fed;
    std::string text;
    std::vector<TextPiece> pieces;
    int ctx_rows = 0;

    void logits(float* out) {
        std::fill(out, out + kTextVocab, 0.0f);
        out[kSystem] = 30.0f;   // never allowed
        if (said < script.size()) out[script[said++]] = 12.0f;
    }
    bool begin(const Rows& prompt, int, float* out, std::string&) override {
        prompts.push_back(prompt);
        logits(out);
        return true;
    }
    bool step(const Rows& rows, float* out, std::string&) override {
        for (int i = 0; i < rows.n; ++i) fed.push_back(rows.tokens[(size_t) i * kRowWidth + kCodebooks]);
        for (const CtxSegment& c : rows.ctx) ctx_rows += c.rows;
        logits(out);
        return true;
    }
    bool on_text(const TextPiece& piece, std::string&) override {
        text += piece.text;
        pieces.push_back(piece);
        return true;
    }
    bool next_sound(ContextAudio& sound, bool& last, std::string&) override {
        sound.frames = sounds[heard].first;
        sound.latents.assign((size_t) sound.frames * kDim, 0.5f);
        last = sounds[heard++].second;
        return true;
    }
    bool cancelled() override { return false; }
};

// One token per printable ASCII character from id 2 on, the space, and the three bytes of the euro sign.
TextTokenizer make_tokenizer() {
    std::string vocab = "\"<e>\":0,\"<p>\":1,\"\xC4\xA0\":2";
    int id = 3;
    for (char c = '!'; c <= '~'; ++c) {
        const std::string text = c == '"' || c == '\\' ? std::string("\\") + c : std::string(1, c);
        vocab += ",\"" + text + "\":" + std::to_string(id++);
    }
    vocab += ",\"\xC3\xA2\":97,\"\xC4\xA4\":98,\"\xC2\xAC\":99";   // E2 82 AC
    vocab += ",\"\xC4\xA2\":100,\"\xC4\xBE\":101,\"\xC4\xBF\":102";       // 80, 9C and 9D, for the curly quotes
    TextTokenizer tokenizer;
    std::string err;
    CHECK(tokenizer.load("{\"model\":{\"type\":\"BPE\",\"vocab\":{" + vocab + "},\"merges\":[]}}", err));
    return tokenizer;
}

std::vector<int32_t> ids_of(const TextTokenizer& tokenizer, const std::string& text) { return chat_text_ids(tokenizer, text); }

std::vector<int32_t> script_of(const TextTokenizer& tokenizer, const std::string& text, int32_t stop) {
    std::vector<int32_t> out = ids_of(tokenizer, text);
    out.push_back(stop);
    return out;
}

ContextAudio sound_of(int frames) {
    ContextAudio s;
    s.frames = frames;
    s.latents.assign((size_t) frames * kDim, 0.5f);
    return s;
}

std::vector<int32_t> text_column(const Rows& rows) {
    std::vector<int32_t> out;
    for (int i = 0; i < rows.n; ++i) out.push_back(rows.tokens[(size_t) i * kRowWidth + kCodebooks]);
    return out;
}

void add(std::vector<int32_t>& to, const std::vector<int32_t>& ids) { to.insert(to.end(), ids.begin(), ids.end()); }

void transcript(const TextTokenizer& tokenizer) {
    FakeModel model;
    model.script = script_of(tokenizer, "Hi you.", kEnd);
    WriteRequest request;
    request.windows = {sound_of(30)};
    request.speaker_labels = true;
    request.instructions = {" Write it in capitals. "};
    const WriteResult result = write(tokenizer, request, model);
    CHECK(result.status == WriteStatus::Done && result.text == "Hi you." && model.text == result.text && !result.length_stop);
    std::vector<int32_t> want = {kSystem, kTaskAsr};
    add(want, ids_of(tokenizer, " Label each speaker turn as [speaker:k]."));
    add(want, ids_of(tokenizer, " Write it in capitals."));
    add(want, {kUser, kAudio});
    want.insert(want.end(), 8, kTextPad);   // 30 latent frames, four a row
    want.push_back(kAssistant);
    CHECK(text_column(model.prompts[0]) == want);
    CHECK(model.prompts[0].ctx.size() == 1 && model.prompts[0].ctx[0].x == 4 && model.prompts[0].ctx[0].rows == 8);
}

void windows(const TextTokenizer& tokenizer) {
    FakeModel model;
    model.script = script_of(tokenizer, "One.", kEnd);
    add(model.script, script_of(tokenizer, "Two.", kEnd));
    WriteRequest request;
    request.windows = {sound_of(30), sound_of(30)};
    request.context = "Before.";
    const WriteResult result = write(tokenizer, request, model);
    CHECK(result.text == "One. Two." && model.prompts.size() == 2);
    CHECK(model.prompts[1].n - model.prompts[0].n == (int) ids_of(tokenizer, " One. ").size() - 1);

    std::vector<float> pcm(700 * 100, 1.0f);
    std::fill(pcm.begin() + 280 * 100, pcm.begin() + 281 * 100, 0.0f);
    const auto cuts = split_windows(pcm.data(), pcm.size(), 100);
    CHECK(cuts.size() == 3 && cuts[0].first == 0 && cuts[0].second == 28025 && cuts[1].first == 28025);
    CHECK(cuts.back().second == pcm.size());
    for (const auto& [a, b] : cuts) CHECK(b - a <= 30000);
    CHECK(split_windows(pcm.data(), 30000, 100).size() == 1);
}

void decoding(const TextTokenizer& tokenizer) {
    StreamDecoder d(tokenizer);
    CHECK(d.push(kBpeOffset + 97).empty() && d.push(kBpeOffset + 98).empty());
    CHECK(d.push(kBpeOffset + 99) == "\xE2\x82\xAC");
    CHECK(d.push(kBpeOffset + 97).empty());
    CHECK(d.push(speaker_id(2)) == "\xEF\xBF\xBD[speaker:2]");
    CHECK(d.push(kMore).empty() && d.flush().empty());
    CHECK(!mask_allows(TextMask::Plain, speaker_id(1)) && mask_allows(TextMask::Transcript, speaker_id(1)));
    CHECK(!mask_allows(TextMask::Plain, kBpeOffset) && !mask_allows(TextMask::Plain, kBpeOffset + 1));
    CHECK(mask_allows(TextMask::Stream, kMore) && !mask_allows(TextMask::Plain, kMore));
    CHECK(mask_allows(TextMask::Raw, kEos) && !mask_allows(TextMask::Raw, kEnd));
    CHECK(!mask_allows(TextMask::Transcript, kSystem) && !mask_allows(TextMask::Transcript, kAudio));
}

void chat(const TextTokenizer& tokenizer) {
    FakeModel model;
    model.script = script_of(tokenizer, "A dog.", kEnd);
    WriteRequest request;
    request.task = WriteTask::Chat;
    request.system = "Be short.";
    request.top_logprobs = 2;
    WritePart sound;
    sound.sound = sound_of(8);
    WritePart question;
    question.text = " What is it? ";
    WritePart answer;
    answer.text = "A cat.";
    request.turns = {{true, {question}}, {false, {answer}}, {true, {sound, question}}};
    const WriteResult result = write(tokenizer, request, model);
    CHECK(result.status == WriteStatus::Done && result.text == "A dog.");
    std::vector<int32_t> want = {kSystem, kTaskChat};
    add(want, ids_of(tokenizer, " Be short."));
    want.push_back(kUser);
    add(want, ids_of(tokenizer, " What is it?"));
    want.push_back(kAssistant);
    add(want, ids_of(tokenizer, "A cat."));
    add(want, {kEnd, kUser, kAudio, kTextPad, kTextPad});
    add(want, ids_of(tokenizer, " What is it?"));
    want.push_back(kAssistant);
    CHECK(text_column(model.prompts[0]) == want);
    CHECK(model.pieces[0].token && model.pieces[0].token->bytes == "A" && model.pieces[0].top.size() == 2);
    const double others = 40959.0;   // the allowed ids besides the one it says
    CHECK(std::abs(model.pieces[0].token->logprob - (12.0 - std::log(std::exp(12.0) + others))) < 1e-3);

    FakeModel cut;
    cut.script = script_of(tokenizer, "A dog.", kEnd);
    request.max_tokens = 3;
    const WriteResult three = write(tokenizer, request, cut);
    CHECK(three.length_stop && three.text == "A d" && three.tokens == 3);

    FakeModel rest;
    rest.script = script_of(tokenizer, " time", kEos);
    WriteRequest complete;
    complete.task = WriteTask::Complete;
    complete.text = "Once upon a";
    CHECK(write(tokenizer, complete, rest).text == " time" && text_column(rest.prompts[0])[0] == kBos);
}

void streamed(const TextTokenizer& tokenizer) {
    FakeModel model;
    model.script = script_of(tokenizer, "One", kMore);
    add(model.script, script_of(tokenizer, " two.", kEnd));
    model.script.insert(model.script.begin(), kMore);   // the prompt's own logits are not sampled
    model.sounds = {{8, false}, {6, true}};
    WriteRequest request;
    request.task = WriteTask::TranscribeStream;
    const WriteResult result = write(tokenizer, request, model);
    CHECK(result.status == WriteStatus::Done && result.text == "One two." && model.ctx_rows == 4);
    std::vector<int32_t> want = {kAudio, kTextPad, kTextPad, kAssistant};
    add(want, ids_of(tokenizer, "One"));
    add(want, {kMore, kAudio, kTextPad, kTextPad, kEot});
    add(want, ids_of(tokenizer, " two."));
    CHECK(model.fed == want);
    CHECK((text_column(model.prompts[0]) == std::vector<int32_t>{kSystem, kTaskAsr, kStream, kUser}));

    FakeModel nothing;
    nothing.sounds = {{0, true}};
    const WriteResult none = write(tokenizer, request, nothing);
    CHECK(none.status == WriteStatus::Done && none.text.empty());
}

void refusals(const TextTokenizer& tokenizer) {
    const auto refused = [&](auto change) {
        WriteRequest r;
        r.windows = {sound_of(4)};
        change(r);
        FakeModel model;
        model.script = {kEnd};
        const WriteResult result = write(tokenizer, r, model);
        return result.status == WriteStatus::BadRequest && !result.error.empty() && model.prompts.empty();
    };
    CHECK(!refused([](WriteRequest&) {}));
    CHECK(refused([](WriteRequest& r) { r.windows.clear(); }));
    CHECK(refused([](WriteRequest& r) { r.pauses = r.speaker_labels = true; }));
    CHECK(refused([](WriteRequest& r) { r.instructions = {std::string(300, 'x')}; }));
    CHECK(refused([](WriteRequest& r) { r.sampling.top_p = 2.0f; }));
    CHECK(refused([](WriteRequest& r) { r.top_logprobs = 101; }));
    CHECK(refused([](WriteRequest& r) { r.max_tokens = 0; }));
    CHECK(refused([](WriteRequest& r) { r.task = WriteTask::Chat; }));
    CHECK(refused([](WriteRequest& r) { r.task = WriteTask::Chat; r.turns = {{false, {}}}; }));
    CHECK(refused([](WriteRequest& r) { r.task = WriteTask::TranscribeStream; r.speaker_labels = true; }));
}

}  // namespace

int main() {
    const TextTokenizer tokenizer = make_tokenizer();
    transcript(tokenizer);
    windows(tokenizer);
    decoding(tokenizer);
    chat(tokenizer);
    streamed(tokenizer);
    refusals(tokenizer);
    std::printf("%s (%d failures)\n", failures ? "FAILED" : "all passed", failures);
    return failures ? 1 : 0;
}
