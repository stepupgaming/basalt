// src/models/zonos3/text/prompt.cpp - the chat format's rows, tags and generation programs. Text positions and lengths are
// code points.
#include "prompt.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iterator>
#include <stdexcept>
#include <string_view>

#include "unicode.hpp"

namespace basalt::models::zonos3 {
namespace {

constexpr double kPauseEdges[10] = {0.35, 0.5, 0.65, 0.85, 1.15, 1.5, 2.0, 2.8, 3.7, 5.0};

// Value of a decimal digit: Unicode digits come in runs of ten starting at zero.
int digit_value(char32_t c) {
    if (c >= U'0' && c <= U'9') return (int) (c - U'0');
    char32_t zero = c;
    while (zero > 0 && is_decimal(zero - 1)) --zero;
    return (int) ((c - zero) % 10);
}

size_t digits(const U32& s, size_t i, size_t limit) {
    return run_length(s, i, limit, is_decimal);
}

// A match of SPECIAL_SURFACE:
// \[(?P<bc>backchannel:)?speaker[: ](?P<k>\d{1,2})\]|\[pause:(?P<p>\d+(?:\.\d+)?)s?\]
struct Surface {
    size_t begin = 0;
    size_t end = 0;
    bool pause = false;
    bool backchannel = false;
    int k = 0;         // speaker / backchannel
    double p = 0.0;    // pause seconds
};

bool surface_at(const U32& s, size_t i, Surface& m) {
    if (s[i] != U'[') return false;
    const bool bc = starts_at(s, i + 1, U"backchannel:");
    const size_t p = i + 1 + (bc ? 12 : 0);
    if (starts_at(s, p, U"speaker") && (at(s, p + 7) == U':' || at(s, p + 7) == U' ')) {
        const size_t n = digits(s, p + 8, 2);
        if (n >= 1 && n <= 2 && at(s, p + 8 + n) == U']') {
            m = Surface{i, p + 9 + n, false, bc, 0, 0.0};
            for (size_t d = 0; d < n; ++d) m.k = 10 * m.k + digit_value(s[p + 8 + d]);
            return true;
        }
    }
    if (starts_at(s, i + 1, U"pause:")) {
        size_t q = i + 7;
        const size_t n = digits(s, q, s.size());
        if (n == 0) return false;
        q += n;
        if (at(s, q) == U'.' && is_decimal(at(s, q + 1))) q += 1 + digits(s, q + 1, s.size());
        const size_t number_end = q;
        if (at(s, q) == U's') ++q;
        if (at(s, q) != U']') return false;
        // Python float(): the digits as one integer over a power of ten (correctly rounded for typed pause lengths).
        double mantissa = 0.0;
        double scale = 1.0;
        bool fraction = false;
        for (size_t d = i + 7; d < number_end; ++d) {
            if (s[d] == U'.') {
                fraction = true;
                continue;
            }
            mantissa = 10.0 * mantissa + digit_value(s[d]);
            if (fraction) scale *= 10.0;
        }
        m = Surface{i, q + 1, true, false, 0, mantissa / scale};
        return true;
    }
    return false;
}

std::vector<Surface> surfaces(const U32& s) {  // SPECIAL_SURFACE.finditer
    std::vector<Surface> out;
    Surface m;
    for (size_t i = 0; i < s.size();) {
        if (surface_at(s, i, m)) {
            out.push_back(m);
            i = m.end;
        } else {
            ++i;
        }
    }
    return out;
}

void check_speaker(int k) {
    if (k < 1 || k > 16) {
        throw std::invalid_argument("speaker " + std::to_string(k) + " is out of range: speakers are 1..16");
    }
}

void push_text(std::vector<Op>& ops, std::vector<int32_t> ids) {  // _text
    if (!ids.empty()) ops.push_back(text_op(std::move(ids)));
}

// _by_appearance: speakers renumbered by first appearance (history turns, then tags of the text); voices listed in
// that order.
struct Appearance {
    std::string text;
    std::vector<size_t> voices;                       // indices into the request's voices
    std::vector<std::pair<int, std::string>> history; // (speaker, text) of each history turn
};

Appearance by_appearance(const std::string& text, size_t n_voices, const std::vector<HistoryTurn>& history) {
    Appearance out{text, {}, {}};
    for (size_t v = 0; v < n_voices; ++v) out.voices.push_back(v);
    for (const auto& h : history) out.history.emplace_back(h.speaker, h.text);
    const U32 body = to_utf32(text);
    std::vector<U32> history_bodies;
    std::vector<int> order;
    auto note = [&](int k) {
        if (std::find(order.begin(), order.end(), k) == order.end()) order.push_back(k);
    };
    auto note_tags = [&](const U32& s) {
        for (const auto& m : surfaces(s)) {
            if (!m.pause) note(m.k);
        }
    };
    for (const auto& h : history) {
        history_bodies.push_back(to_utf32(h.text));
        note(h.speaker);
        note_tags(history_bodies.back());
    }
    note_tags(body);
    const int n = (int) n_voices;
    if (n < 2 || std::any_of(order.begin(), order.end(), [&](int k) { return k < 1 || k > n; })) return out;
    std::vector<int> perm = order;
    for (int k = 1; k <= n; ++k) {
        if (std::find(order.begin(), order.end(), k) == order.end()) perm.push_back(k);
    }
    std::vector<int> renumbered((size_t) n + 1);
    bool identity = true;
    for (int i = 0; i < n; ++i) {
        renumbered[(size_t) perm[(size_t) i]] = i + 1;
        identity = identity && perm[(size_t) i] == i + 1;
    }
    if (identity) return out;
    auto renumber = [&](const U32& s) {
        std::string result;
        size_t pos = 0;
        for (const auto& m : surfaces(s)) {
            if (m.pause) continue;
            result += to_utf8(std::u32string_view(s).substr(pos, m.begin - pos));
            result += std::string("[") + (m.backchannel ? "backchannel:" : "") + "speaker:" +
                std::to_string(renumbered[(size_t) m.k]) + "]";
            pos = m.end;
        }
        return result + to_utf8(std::u32string_view(s).substr(pos));
    };
    out.text = renumber(body);
    for (size_t v = 0; v < n_voices; ++v) out.voices[v] = (size_t) (perm[v] - 1);
    for (size_t i = 0; i < history.size(); ++i) {
        out.history[i] = {renumbered[(size_t) history[i].speaker], renumber(history_bodies[i])};
    }
    return out;
}

// _speaker_turns: [(k, turn text)] when the text opens with a [speaker:k] tag and every turn has text.
std::optional<std::vector<std::pair<int, std::string>>> speaker_turns(const U32& s, const std::vector<Surface>& marks) {
    std::vector<const Surface*> tags;
    for (const auto& m : marks) {
        if (!m.pause && !m.backchannel) tags.push_back(&m);
    }
    if (tags.empty() || !strip(std::u32string_view(s).substr(0, tags[0]->begin)).empty()) return std::nullopt;
    std::vector<std::pair<int, std::string>> turns;
    for (size_t t = 0; t < tags.size(); ++t) {
        const size_t end = t + 1 < tags.size() ? tags[t + 1]->begin : s.size();
        const U32 turn = strip(std::u32string_view(s).substr(tags[t]->end, end - tags[t]->end));
        if (turn.empty()) return std::nullopt;
        turns.emplace_back(tags[t]->k, to_utf8(turn));
    }
    return turns;
}

}  // namespace

Row text_row(int32_t id) {
    Row row;
    row.fill(kAudioPad);
    row[kCodebooks] = id;
    return row;
}

Row audio_row(const int32_t* codes) {
    Row row;
    std::copy(codes, codes + kCodebooks, row.begin());
    row[kCodebooks] = kTextPad;
    return row;
}

// --- text preparation
int pause_bucket(double seconds) {  // bisect_right(PAUSE_EDGES, seconds + 1e-9)
    const double x = seconds + 1e-9;
    return (int) (std::upper_bound(std::begin(kPauseEdges), std::end(kPauseEdges), x) - std::begin(kPauseEdges));
}

std::string pause_surface(int k) {
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "[pause:%g]", kPauseEdges[k - 1]);
    return buffer;
}

std::string drop_short_pauses(const std::string& text) {
    const U32 s = to_utf32(text);
    U32 out;
    size_t pos = 0;
    bool removed = false;
    for (const auto& m : surfaces(s)) {
        if (!m.pause || pause_bucket(m.p) != 0) continue;
        out.append(s, pos, m.begin - pos);
        pos = m.end;
        removed = true;
    }
    if (!removed) return text;
    out.append(s, pos);
    U32 collapsed;  // re.sub(r"[ \t]{2,}", " ", out)
    for (size_t i = 0; i < out.size();) {
        size_t n = 0;
        while (i + n < out.size() && (out[i + n] == U' ' || out[i + n] == U'\t')) ++n;
        if (n >= 2) {
            collapsed.push_back(U' ');
            i += n;
        } else {
            collapsed.push_back(out[i++]);
        }
    }
    return to_utf8(strip(collapsed));
}

std::string drop_enclosing_quote(const std::string& text) {
    static constexpr std::pair<char32_t, char32_t> pairs[] = {
        {U'\u201C', U'\u201D'}, {U'\u201E', U'\u201C'}, {U'\u00AB', U'\u00BB'}, {U'\u2039', U'\u203A'},
        {U'\u300C', U'\u300D'}, {U'\u300E', U'\u300F'}, {U'\u2018', U'\u2019'}, {U'"', U'"'}};
    const U32 s = strip(to_utf32(text));
    if (s.empty()) return {};
    for (const auto& [open, close] : pairs) {
        if (s[0] != open) continue;
        const bool closed = s.size() > 1 && s.back() == close;
        return to_utf8(strip(std::u32string_view(s).substr(1, s.size() - (closed ? 2 : 1))));
    }
    return to_utf8(s);
}

int chunk_max_frames(const std::string& text) {
    const double n = (double) to_utf32(text).size();
    return std::min(600 * 15, (int) std::ceil(15 * (5 + 0.3 * n)));
}

std::vector<int32_t> text_ids(const TextTokenizer& tokenizer, const std::string& text) {
    auto ids = tokenizer.encode(text);
    for (auto& id : ids) id += kBpeOffset;
    return ids;
}

std::vector<int32_t> chat_text_ids(const TextTokenizer& tokenizer, const std::string& text) {
    const U32 s = to_utf32(text);
    std::vector<int32_t> out;
    size_t pos = 0;
    auto append = [&](size_t end) {
        const auto ids = text_ids(tokenizer, to_utf8(std::u32string_view(s).substr(pos, end - pos)));
        out.insert(out.end(), ids.begin(), ids.end());
    };
    for (const auto& m : surfaces(s)) {
        int32_t special = 0;
        if (m.pause) {
            const int k = pause_bucket(m.p);
            if (k == 0) continue;
            special = pause_id(k);
        } else {
            if (m.k < 1 || m.k > 16) continue;
            special = m.backchannel ? backchannel_id(m.k) : speaker_id(m.k);
        }
        if (m.begin > pos) append(m.begin);
        out.push_back(special);
        pos = m.end;
    }
    if (pos < s.size()) append(s.size());
    return out;
}

std::string map_outside_special_surfaces(const std::string& text,
                                         const std::function<std::string(const std::string&)>& transform) {
    const U32 s = to_utf32(text);
    std::string out;
    size_t pos = 0;
    for (const auto& m : surfaces(s)) {
        if (m.begin > pos) out += transform(to_utf8(std::u32string_view(s).substr(pos, m.begin - pos)));
        out += to_utf8(std::u32string_view(s).substr(m.begin, m.end - m.begin));
        pos = m.end;
    }
    if (pos < s.size()) out += transform(to_utf8(std::u32string_view(s).substr(pos)));
    return out;
}

bool has_speaker_tags(const std::string& text) {
    const auto found = surfaces(to_utf32(text));
    return std::any_of(found.begin(), found.end(), [](const Surface& m) { return !m.pause; });
}

namespace {

// Calls fn(begin, end, acting tag) for each match of \[[^\[\]\n]{1,60}\]; a tag with an id of its own is no acting tag.
template <class Fn>
void bracket_tags(const U32& s, Fn fn) {
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] != U'[') continue;
        const size_t n = run_length(s, i + 1, 60, [](char32_t c) { return c != U'[' && c != U']' && c != U'\n'; });
        if (n < 1 || n > 60 || at(s, i + 1 + n) != U']') continue;
        Surface m;
        const size_t end = i + n + 2;
        fn(i, end, !(surface_at(s, i, m) && m.end == end));
        i = end - 1;
    }
}

}  // namespace

std::string without_tags(const std::string& text) {
    const U32 s = to_utf32(text);
    U32 bare, out;
    size_t pos = 0;
    bracket_tags(s, [&](size_t begin, size_t end, bool acting) {
        if (!acting) return;
        bare.append(s, pos, begin - pos);
        bare += U' ';
        pos = end;
    });
    bare.append(s, pos);
    for (size_t i = 0; i < bare.size();) {   // a run of blanks is one space, and none before a punctuation mark
        const size_t n = run_length(bare, i, bare.size(), [](char32_t c) { return c == U' ' || c == U'\t'; });
        if (n == 0) {
            const char32_t c = bare[i++];
            if (std::u32string_view(U",.!?;:").find(c) != std::u32string_view::npos)
                while (!out.empty() && out.back() == U' ') out.pop_back();
            out += c;
            continue;
        }
        if (n > 1) out += U' ';
        else out += bare[i];
        i += n;
    }
    return to_utf8(strip(out));
}

bool has_tags(const std::string& text) {
    bool found = false;
    bracket_tags(to_utf32(text), [&](size_t, size_t, bool acting) { found = found || acting; });
    return found;
}

std::string special_surface(int32_t id) {
    if (id >= speaker_id(1) && id <= speaker_id(16)) return "[speaker:" + std::to_string(id - speaker_id(0)) + "]";
    if (id >= backchannel_id(1) && id <= backchannel_id(16)) return "[backchannel:speaker:" + std::to_string(id - backchannel_id(0)) + "]";
    if (id >= pause_id(1) && id <= pause_id(10)) return pause_surface(id - pause_id(0));
    return "";
}

// --- prompt rows
Op text_op(std::vector<int32_t> ids) {
    Op op;
    op.kind = Op::Kind::Text;
    op.ids = std::move(ids);
    return op;
}

Op ctx_op(ContextAudio audio, int x) {
    Op op;
    op.kind = Op::Kind::Ctx;
    op.frames = audio.frames;
    op.latents = std::move(audio.latents);
    op.x = x;
    return op;
}

Op span_op(std::vector<int32_t> codes, bool closed) {
    Op op;
    op.kind = Op::Kind::Span;
    op.frames = (int) (codes.size() / kCodebooks);
    op.codes = std::move(codes);
    op.closed = closed;
    return op;
}

namespace {

int op_rows(const Op& op) {
    switch (op.kind) {
    case Op::Kind::Text: return (int) op.ids.size();
    case Op::Kind::Ctx: return (op.frames + op.x - 1) / op.x;
    case Op::Kind::Span: return op.frames + (op.closed ? kCodebooks : 0);
    }
    return 0;
}

void check_codes(const Op& op) {
    if (op.frames < 1 || op.codes.size() != (size_t) op.frames * kCodebooks) {
        throw std::invalid_argument("expected non-empty audio codes [frames, 10]");
    }
}

}  // namespace

int count_rows(const std::vector<Op>& ops) {
    int n = 0;
    for (const auto& op : ops) n += op_rows(op);
    return n;
}

std::vector<int32_t> shear(const int32_t* codes, int frames, bool closed) {
    const int n = frames + (closed ? kCodebooks : 0);
    std::vector<int32_t> out((size_t) n * kCodebooks, kAudioPad);
    for (int j = 0; j < n; ++j) {
        for (int c = 0; c < kCodebooks; ++c) {
            const int f = j - c;
            if (f >= 0 && f < frames) {
                out[(size_t) j * kCodebooks + c] = codes[(size_t) f * kCodebooks + c];
            } else if (f == frames) {
                out[(size_t) j * kCodebooks + c] = kEoa;
            }
        }
    }
    return out;
}

Rows build_rows(const std::vector<Op>& ops, int max_rows) {
    const int n = count_rows(ops);
    if (n > max_rows) {
        throw std::invalid_argument("the prompt has " + std::to_string(n) + " rows, more than " + std::to_string(max_rows));
    }
    Rows rows;
    rows.n = n;
    rows.tokens.assign((size_t) n * kRowWidth, kAudioPad);
    for (int r = 0; r < n; ++r) rows.tokens[(size_t) r * kRowWidth + kCodebooks] = kTextPad;
    int r = 0;
    for (const auto& op : ops) {
        const int k = op_rows(op);
        if (op.kind == Op::Kind::Text) {
            for (int t = 0; t < k; ++t) {
                rows.tokens[(size_t) (r + t) * kRowWidth + kCodebooks] = op.ids[(size_t) t];
            }
        } else if (op.kind == Op::Kind::Ctx) {
            if (op.frames < 1 || op.latents.empty() || op.latents.size() % (size_t) op.frames != 0) {
                throw std::invalid_argument("expected non-empty latents [frames, latent_dim]");
            }
            rows.ctx.push_back(CtxSegment{r, k, op.x, op.latents, op.frames});
        } else {
            check_codes(op);
            const auto sheared = shear(op.codes.data(), op.frames, op.closed);
            for (int t = 0; t < k; ++t) {
                std::copy_n(sheared.begin() + (std::ptrdiff_t) t * kCodebooks, kCodebooks,
                            rows.tokens.begin() + (std::ptrdiff_t) (r + t) * kRowWidth);
            }
        }
        r += k;
    }
    return rows;
}

// --- programs
AudioControls Program::audio_controls() const { throw std::logic_error("the program samples no sound"); }
void Program::on_audio(const int32_t*, ProgramEvents&) { throw std::logic_error("the program samples no sound"); }
TextMask Program::text_mask() const { throw std::logic_error("the program samples no text"); }
void Program::on_text(int32_t, ProgramEvents&) { throw std::logic_error("the program samples no text"); }

Rows Program::take_pending() {
    Rows rows;
    rows.n = (int) pending.size();
    rows.tokens.reserve((size_t) rows.n * kRowWidth);
    for (const Row& row : pending) rows.tokens.insert(rows.tokens.end(), row.begin(), row.end());
    rows.ctx = std::move(pending_ctx);
    pending.clear();
    pending_ctx.clear();
    return rows;
}

AudioSpan::AudioSpan(int max_frames, std::vector<int32_t> prefix)
    : prefix_(std::move(prefix)), f0_((int) (prefix_.size() / kCodebooks)) {
    if (max_frames < 1) throw std::invalid_argument("max_frames must be >= 1");
    max_frames_ = f0_ + max_frames;
    j_ = f0_;
    emitted_ = f0_;
}

bool AudioSpan::complete() const { return end_ >= 0 && j_ > end_ + kCodebooks - 1; }

AudioControls AudioSpan::controls() const {
    AudioControls out;
    out.force.fill(-1);
    for (int c = 0; c < kCodebooks; ++c) {
        const int f = j_ - c;
        if (f >= 0 && f < f0_) {
            out.force[(size_t) c] = prefix_[(size_t) f * kCodebooks + c];
        } else {
            out.allow_eoa[(size_t) c] = f >= std::max(f0_, 1);
        }
    }
    if (end_ < 0 && j_ == max_frames_) out.force[0] = kEoa;
    return out;
}

void AudioSpan::push(const int32_t* codes, std::vector<int32_t>& frames) {
    const int j = j_;
    rows_.insert(rows_.end(), codes, codes + kCodebooks);
    if (end_ < 0) {
        for (int c = kCodebooks - 1; c >= 0; --c) {
            if (codes[c] != kEoa) continue;
            end_ = std::max(j - c, 0);
            length_stop_ = j == max_frames_ && c == 0;
            break;
        }
    }
    ++j_;
    const int last = j - (kCodebooks - 1);  // the frame whose codebook 9 this row holds
    const int stop = end_ < 0 ? last + 1 : std::min(last + 1, end_);
    for (int f = emitted_; f < stop; ++f) {
        for (int c = 0; c < kCodebooks; ++c) {
            const int32_t code = rows_[(size_t) (f + c - f0_) * kCodebooks + c];
            frames.push_back(std::min(code, kCodebookSize - 1));
        }
    }
    emitted_ = std::max(emitted_, stop);
}

AudioOnce::AudioOnce(int max_frames, std::vector<int32_t> prefix) : span_(max_frames, std::move(prefix)) {
    max_rows = max_frames + kCodebooks;
}

Mode AudioOnce::mode() { return span_.complete() ? Mode::Done : Mode::Audio; }

AudioControls AudioOnce::audio_controls() const { return span_.controls(); }

void AudioOnce::on_audio(const int32_t* codes, ProgramEvents& events) {
    span_.push(codes, events.frames);
    if (span_.complete()) {
        events.finished = span_.length_stop() ? "length" : "stop";
    } else {
        pending.push_back(audio_row(codes));
    }
}

namespace {

std::vector<std::pair<int, std::string>> checked_turns(std::vector<std::pair<int, std::string>> turns) {
    if (turns.empty()) throw std::invalid_argument("no speaker turns");
    for (const auto& turn : turns) check_speaker(turn.first);
    return turns;
}

}  // namespace

TurnsTts::TurnsTts(const TextTokenizer& tokenizer, std::vector<std::pair<int, std::string>> turns,
                   std::optional<int> max_frames, std::vector<int> frames)
    : tokenizer_(tokenizer), turns_(checked_turns(std::move(turns))), frames_(std::move(frames)), left_(max_frames), span_(1) {
    if (frames_.empty())
        for (const auto& turn : turns_) frames_.push_back(chunk_max_frames(turn.second));
    if (frames_.size() != turns_.size()) throw std::invalid_argument("a frame budget for each turn is needed");
    span_ = next_span();
    // every turn's span, plus the rows written for the turns after the first
    for (size_t i = 0; i < turns_.size(); ++i)
        max_rows += frames_[i] + kCodebooks + (int) chat_text_ids(tokenizer_, turns_[i].second).size() + 5;
}

AudioSpan TurnsTts::next_span() const {
    const int budget = frames_[index_];
    return AudioSpan(left_ ? std::min(budget, *left_) : budget);
}

Mode TurnsTts::mode() { return done_ ? Mode::Done : Mode::Audio; }

AudioControls TurnsTts::audio_controls() const { return span_.controls(); }

void TurnsTts::on_audio(const int32_t* codes, ProgramEvents& events) {
    span_.push(codes, events.frames);
    if (!span_.complete()) {
        pending.push_back(audio_row(codes));
        return;
    }
    if (left_) *left_ -= span_.end();
    ++index_;
    const bool last = index_ == turns_.size();
    if (last || (left_ && *left_ < 1)) {
        done_ = true;
        events.finished = span_.length_stop() || !last ? "length" : "stop";
        return;
    }
    const auto& [k, text] = turns_[index_];
    pending.push_back(audio_row(codes));  // the span's last row, before the next turn's rows
    pending.push_back(text_row(kEnd));
    pending.push_back(text_row(kUser));
    pending.push_back(text_row(speaker_id(k)));
    for (const auto id : chat_text_ids(tokenizer_, text)) pending.push_back(text_row(id));
    pending.push_back(text_row(kAssistant));
    pending.push_back(text_row(kAudio));
    span_ = next_span();
}

// --- the speech prompts
namespace {

using Turns = std::optional<std::vector<std::pair<int, std::string>>>;

Prompt one_prompt(const TextTokenizer& tokenizer, const Appearance& order, const std::string& text, const Turns& turns,
                  const std::vector<int>& turn_frames, const std::vector<Reference>& voices, bool with_voices,
                  const std::vector<std::string>& instructions, bool pauses, const std::vector<HistoryTurn>& history,
                  std::optional<int> max_frames, int x_tts) {
    Prompt prompt;
    auto& ops = prompt.ops;
    ops.push_back(text_op({kSystem, kTaskTts}));
    if (pauses) ops.push_back(text_op({kPauses}));
    for (size_t k = 1; with_voices && k <= order.voices.size(); ++k) {
        const auto& voice = voices[order.voices[k - 1]];
        check_speaker((int) k);
        ops.push_back(text_op({speaker_id((int) k)}));
        if (!voice.transcript.empty()) push_text(ops, chat_text_ids(tokenizer, " " + voice.transcript));
        ops.push_back(text_op({kAudio}));
        ops.push_back(ctx_op(voice, x_tts));
    }
    prompt.cut = voices.empty() || !with_voices ? 0 : (int) ops.size();
    for (const auto& instruction : instructions) push_text(ops, chat_text_ids(tokenizer, " " + instruction));
    for (size_t i = 0; i < history.size(); ++i) {
        const auto& [speaker, turn_text] = order.history[i];
        check_speaker(speaker);
        ops.push_back(text_op({kUser, speaker_id(speaker)}));
        push_text(ops, chat_text_ids(tokenizer, turn_text));
        if (history[i].frames > 0) {
            ops.push_back(text_op({kAssistant, kAudio}));
            ops.push_back(span_op(history[i].codes, true));
            ops.push_back(text_op({kEnd}));
        }
    }
    if (turns) {
        const auto& [k, first] = turns->front();
        check_speaker(k);
        ops.push_back(text_op({kUser, speaker_id(k)}));
        push_text(ops, chat_text_ids(tokenizer, first));
        ops.push_back(text_op({kAssistant, kAudio}));
        prompt.program = std::make_unique<TurnsTts>(tokenizer, *turns, max_frames, turn_frames);
        return prompt;
    }
    ops.push_back(text_op({kUser}));
    push_text(ops, chat_text_ids(tokenizer, text));
    ops.push_back(text_op({kAssistant, kAudio}));
    prompt.program = std::make_unique<AudioOnce>(max_frames && *max_frames ? *max_frames : chunk_max_frames(text));
    return prompt;
}

}  // namespace

Prompt tts_prompt(const TextTokenizer& tokenizer, const std::string& text, const std::vector<Reference>& voices,
                  const std::vector<std::string>& instructions, bool pauses, const std::vector<HistoryTurn>& history,
                  std::optional<int> max_frames, int x_tts) {
    return std::move(tts_prompts(tokenizer, text, voices, instructions, pauses, history, max_frames, x_tts, {}).front());
}

std::vector<Prompt> tts_prompts(const TextTokenizer& tokenizer, const std::string& text, const std::vector<Reference>& voices,
                                const std::vector<std::string>& instructions, bool pauses, const std::vector<HistoryTurn>& history,
                                std::optional<int> max_frames, int x_tts, const Guidance& guidance) {
    const Appearance order = by_appearance(text, voices.size(), history);
    const U32 body = to_utf32(order.text);
    const auto marks = surfaces(body);
    pauses = pauses || std::any_of(marks.begin(), marks.end(), [](const Surface& m) {
        return m.pause && pause_bucket(m.p) != 0;
    });
    std::optional<std::vector<std::pair<int, std::string>>> turns;
    if (pauses && std::any_of(marks.begin(), marks.end(), [](const Surface& m) { return !m.pause && !m.backchannel; })) {
        turns = speaker_turns(body, marks);
        if (!turns) {
            throw std::invalid_argument(
                "with pause tags or pauses on, text with speaker tags must open with a speaker tag and give every "
                "turn some text");
        }
    }
    std::vector<int> turn_frames;
    if (turns)
        for (const auto& turn : *turns) turn_frames.push_back(chunk_max_frames(turn.second));
    const std::optional<int> frames = max_frames && *max_frames ? max_frames : std::nullopt;
    const auto prompt = [&](const std::string& words, const Turns& said, bool with_voices, const std::vector<std::string>& how) {
        return one_prompt(tokenizer, order, words, said, turn_frames, voices, with_voices, how, pauses, history,
                          turns ? max_frames : frames.value_or(chunk_max_frames(order.text)), x_tts);
    };
    std::vector<Prompt> out;
    out.push_back(prompt(order.text, turns, true, instructions));
    const auto twin = [&](float scale, Prompt p) {
        p.weight = scale - 1.0f;
        out.push_back(std::move(p));
    };
    for (const float scale : {guidance.reference, guidance.instruction, guidance.tag})
        if (!(scale >= 1.0f && scale <= kMaxGuidance)) throw std::invalid_argument("a guidance scale must be from 1 (off) to 5");
    if (guidance.reference > 1.0f && !voices.empty()) twin(guidance.reference, prompt(order.text, turns, false, instructions));
    if (guidance.instruction > 1.0f && !instructions.empty()) twin(guidance.instruction, prompt(order.text, turns, true, {}));
    if (guidance.tag > 1.0f && has_tags(order.text)) {
        const std::string bare = without_tags(order.text);
        Turns bare_turns;
        if (turns) {
            const U32 words = to_utf32(bare);
            bare_turns = speaker_turns(words, surfaces(words));
        }
        // a turn that was nothing but a tag leaves no twin that stays beside the request
        if (!bare.empty() && (!turns || (bare_turns && bare_turns->size() == turns->size())))
            twin(guidance.tag, prompt(bare, bare_turns, true, instructions));
    }
    return out;
}

}  // namespace basalt::models::zonos3
