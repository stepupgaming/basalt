// src/program/serve/audio_input.cpp - clips, the live stream and the rows behind their handles. See audio_input.hpp.
#include "basalt/program/audio_input.hpp"

#include "audio_adapter.hpp"
#include "audio_ear.hpp"
#include "basalt/core/on_device.hpp"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>

namespace basalt::program::audio {
namespace {

constexpr size_t kEarWidth = 2048;
constexpr size_t kCacheBytes = 256ull << 20;   // about 20 minutes of sound
constexpr size_t kReads = 16;
constexpr size_t kWorkBytes = 384ull << 20;    // the ear's and the adapter's buffers, beside their weights
using Clock = std::chrono::steady_clock;

uint64_t hash_of(const std::vector<float>& v) {
    uint64_t h = 1469598103934665603ull;
    const uint8_t* p = (const uint8_t*) v.data();
    for (size_t i = 0; i < v.size() * sizeof(float); ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h | 1;
}

uint64_t new_key() {   // never 0, and not one of an earlier run's: a conversation on disk may hold those
    static uint64_t k = (uint64_t) std::chrono::system_clock::now().time_since_epoch().count() * 0x9E3779B97F4A7C15ull;
    k = k * 6364136223846793005ull + 1442695040888963407ull;
    return k | 1;
}

std::string spell(uint64_t key) {
    char t[24];
    std::snprintf(t, sizeof t, "%016" PRIx64, key);
    return t;
}

/// The pause detector's file: a safetensors with `weight` [n] and `bias` [1], both F32, its layer in the metadata.
bool read_pause(const core::FileRange& f, int width, std::vector<float>& w, float& bias, int& layer, std::string& err) {
    uint64_t hlen = 0;
    std::vector<uint8_t> all;
    core::Json j;
    if (!core::read_range(f, all, err)) return false;
    if (all.size() > 8) std::memcpy(&hlen, all.data(), 8);
    const size_t base = 8 + (size_t) std::min<uint64_t>(hlen, all.size());
    const auto tensor = [&](const char* name, float* to, size_t n) {
        const core::Json* t = j.get(name);
        const core::Json* at = t != nullptr ? t->get("data_offsets") : nullptr;
        if (at == nullptr || at->items.size() != 2 || at->items[1].u64() - at->items[0].u64() != n * 4 ||
            base + at->items[1].u64() > all.size()) return false;
        std::memcpy(to, all.data() + base + at->items[0].u64(), n * 4);
        return true;
    };
    w.resize((size_t) width);
    if (base >= all.size() || !core::parse_json((const char*) all.data() + 8, (size_t) hlen, j, err) ||
        !tensor("weight", w.data(), w.size()) || !tensor("bias", &bias, 1)) {
        err = "audio pause detector: " + f.path + " holds none this engine reads";
        return false;
    }
    const core::Json* meta = j.get("__metadata__");
    const core::Json* at = meta != nullptr ? meta->get("read_after_layer") : nullptr;
    layer = at != nullptr && at->is_string() ? std::atoi(at->s.c_str()) : 14;
    return true;
}

}  // namespace

struct Input::Impl {
    Sources files;
    std::unique_ptr<Ear> ear;           // null while unloaded, as the adapter
    std::unique_ptr<Adapter> adapter;
    int width = 0, layer = 0;           // the adapter's, known without its weights
    int device = 0, n_embd = 0, lanes = 1;
    std::vector<float> pause_w;
    float pause_bias = 0;
    int pause_layer = -1;

    std::list<Sound> kept;   // newest first
    size_t bytes = 0;

    // the live stream. Its settled rows grow in a vector with room ahead, so a request that still reads them keeps its own
    // copy of the pointer when the stream outgrows it.
    Sound live;
    std::shared_ptr<std::vector<uint16_t>> live_rows;
    std::list<Sound> reads;   // what the last peeks returned, newest first: a request may still be on its way to one
    bool open = false, clean = false;   // clean: no samples since the last peek

    static size_t size_of(const Sound& s) {
        return ((s.settled_rows ? s.settled_rows->size() : 0) + (s.tail_rows ? s.tail_rows->size() : 0)) * 2;
    }
    void keep(const Sound& s) {
        bytes += size_of(s);
        kept.push_front(s);
        while (bytes > kCacheBytes && kept.size() > 1) {
            bytes -= size_of(kept.back());
            kept.pop_back();
        }
    }
    bool adapt(std::vector<uint16_t>& states, std::vector<uint16_t>& out, std::string& err) {
        const int n = (int) (states.size() / kEarWidth);
        out.resize((size_t) n * width);
        return n == 0 || adapter->run(states.data(), n, out.data(), err);
    }
    bool ready(std::string& err) const {
        if (ear) return true;
        err = "the ear is not loaded";
        return false;
    }
};

Input::Input() : p_(std::make_unique<Impl>()) {}
Input::~Input() = default;
bool Input::loaded() const { return p_->ear != nullptr; }
size_t Input::device_bytes() const { return loaded() ? p_->ear->device_bytes() + p_->adapter->device_bytes() : 0; }
size_t Input::room_bytes() const { return (size_t) (p_->files.ear.size() + p_->files.adapter.size()) + kWorkBytes; }
int Input::width() const { return p_->width; }
int Input::layer() const { return p_->layer; }
bool Input::has_pause() const { return p_->pause_layer >= 0; }
int Input::pause_layer() const { return p_->pause_layer; }

bool Input::open(const Sources& s, int n_embd, int lanes, std::string& err) {
    Impl& P = *p_;
    if (s.ear.empty() || s.adapter.empty()) {
        err = s.ear.empty() ? "the audio adapter has no ear beside it" : "the audio ear has no adapter beside it";
        return false;
    }
    if (cudaGetDevice(&P.device) != cudaSuccess) { err = "no current GPU"; return false; }
    P.files = s;
    P.n_embd = n_embd;
    P.lanes = lanes;
    if (!Adapter::shape(s.adapter, P.width, P.layer, err)) return false;
    if (P.width != n_embd * lanes) {
        err = "the audio adapter writes rows of " + std::to_string(P.width) + " values, this model's residual has " +
              std::to_string(n_embd * lanes);
        return false;
    }
    return s.pause.empty() || read_pause(s.pause, n_embd, P.pause_w, P.pause_bias, P.pause_layer, err);
}

bool Input::load(std::string& err) {
    Impl& P = *p_;
    if (P.ear) return true;
    const core::OnDevice on(P.device);
    auto ear = std::make_unique<Ear>();
    auto adapter = std::make_unique<Adapter>();
    if (!adapter->init(P.files.adapter, err) || !ear->init(P.files.ear, err)) return false;
    P.ear = std::move(ear);
    P.adapter = std::move(adapter);
    return true;
}

void Input::unload() {
    Impl& P = *p_;
    const core::OnDevice on(P.device);
    P.open = false;
    P.ear.reset();
    P.adapter.reset();
}

bool sources(const std::string& flag, const core::ModelSources& model, Input::Sources& out, std::string& err) {
    out = {};
    if (flag == "off") return true;
    if (flag.empty() || flag == "on") {
        out = {model.audio_ear, model.audio_adapter, model.audio_pause};
        if (flag.empty() || !out.empty()) return true;
        err = "--audio on: the model file has no ear (name one: --audio FILE)";
        return false;
    }
    core::ModelFile f;
    if (!f.open(flag, err)) { err = "--audio: " + err; return false; }
    out = {f.range("audio/ear"), f.range("audio/adapter"), f.range("audio/pause")};
    if (out.empty()) err = "--audio: " + flag + " has no ear in it";
    return !out.empty();
}

bool Input::clip(const std::vector<float>& pcm, std::string& handle, int& rows, std::string& err) {
    Impl& P = *p_;
    const core::OnDevice on(P.device);
    Sound s;
    s.key = hash_of(pcm);
    handle = spell(s.key);
    for (auto it = P.kept.begin(); it != P.kept.end(); ++it)
        if (it->key == s.key) {
            P.kept.splice(P.kept.begin(), P.kept, it);
            rows = it->rows();
            return true;
        }
    if (!P.ready(err)) return false;
    std::vector<float> enc;
    std::vector<int> per_second;
    std::vector<uint16_t> states, out;
    if (!P.ear->encode(pcm, enc, per_second, err) || !P.ear->states(enc.data(), (int) (enc.size() / kEarWidth), states, err) ||
        !P.adapt(states, out, err)) return false;
    s.settled = rows = (int) (states.size() / kEarWidth);
    s.settled_rows = std::make_shared<const std::vector<uint16_t>>(std::move(out));
    P.keep(s);
    return true;
}

bool Input::stream_begin(std::string& err) {
    Impl& P = *p_;
    if (!P.ready(err)) return false;
    P.live = {};
    P.live.key = new_key();
    P.live_rows.reset();
    const core::OnDevice on(P.device);
    P.open = P.ear->stream_begin(err);
    P.clean = false;
    return P.open;
}

std::string Input::stream_handle() const { return spell(p_->live.key); }

bool Input::stream_push(const std::vector<float>& pcm, int& rows, std::string& err) {
    Impl& P = *p_;
    if (!P.open) { err = "no open stream"; return false; }
    const core::OnDevice on(P.device);
    std::vector<uint16_t> states, out;
    if (!P.ear->stream_push(pcm.data(), pcm.size(), false, states, err) || !P.adapt(states, out, err)) return false;
    if (!pcm.empty()) {
        P.live.tail = 0;
        P.live.tail_rows.reset();
        P.clean = false;
    }
    if (!out.empty()) {
        const size_t have = P.live_rows ? P.live_rows->size() : 0;
        if (!P.live_rows || have + out.size() > P.live_rows->capacity()) {
            auto more = std::make_shared<std::vector<uint16_t>>();
            more->reserve(std::max(2 * (have + out.size()), (size_t) 256 * P.width));
            if (P.live_rows) more->insert(more->end(), P.live_rows->begin(), P.live_rows->end());
            P.live_rows = std::move(more);
        }
        P.live_rows->insert(P.live_rows->end(), out.begin(), out.end());
        P.live.settled_rows = P.live_rows;
        P.live.settled = (int) (P.live_rows->size() / (size_t) P.width);
    }
    rows = P.live.rows();
    return true;
}

bool Input::stream_peek(std::string& handle, int& rows, std::string& err) {
    Impl& P = *p_;
    if (!P.open) { err = "no open stream"; return false; }
    if (!P.clean) {
        const core::OnDevice on(P.device);
        std::vector<uint16_t> states, out;
        if (!P.ear->stream_peek(states, err) || !P.adapt(states, out, err)) return false;
        P.live.tail = (int) (states.size() / kEarWidth);
        P.live.tail_rows = std::make_shared<const std::vector<uint16_t>>(std::move(out));
        P.live.tail_key = new_key();
        P.clean = true;
        P.reads.push_front(P.live);
        if (P.reads.size() > kReads) P.reads.pop_back();
    }
    handle = spell(P.live.tail_key);
    rows = P.live.rows();
    return true;
}

// The last peek's rows are the stream's last ones, with the key the model read them under: the next turn of a conversation
// whose reply came from that read continues it.
bool Input::stream_end(int& rows, std::string& err) {
    Impl& P = *p_;
    std::string last;
    if (!stream_peek(last, rows, err)) return false;
    P.open = false;
    P.keep(P.live);
    return true;
}

bool Input::find(const std::string& handle, Sound& out) const {
    const Impl& P = *p_;
    if (P.open && handle == spell(P.live.key)) { out = P.live; return true; }
    for (const Sound& s : P.reads)
        if (handle == spell(s.tail_key)) { out = s; return true; }
    for (const Sound& s : P.kept)
        if (handle == spell(s.key)) { out = s; return true; }
    return false;
}

float Input::pause(const std::vector<float>& residual) const {
    const Impl& P = *p_;
    double z = P.pause_bias;
    for (int l = 0; l < P.lanes; ++l)
        for (int c = 0; c < P.n_embd; ++c) z += (double) residual[(size_t) l * P.n_embd + c] / P.lanes * P.pause_w[(size_t) c];
    return (float) (1.0 / (1.0 + std::exp(-z)));
}

namespace {

/// Base64 of 16-bit little-endian samples, as floats in -1..1.
bool read_pcm(const char* p, std::vector<float>& out) {
    uint32_t acc = 0;
    int bits = 0;
    std::vector<uint8_t> b;
    b.reserve(std::strlen(p) * 3 / 4);
    for (; *p != '\0' && *p != '='; ++p) {
        const char c = *p;
        const int v = c >= 'A' && c <= 'Z' ? c - 'A' : c >= 'a' && c <= 'z' ? c - 'a' + 26 : c >= '0' && c <= '9' ? c - '0' + 52
                    : c == '+' ? 62 : c == '/' ? 63 : -1;
        if (v < 0) return false;
        acc = acc << 6 | (uint32_t) v;
        if ((bits += 6) >= 8) b.push_back((uint8_t) (acc >> (bits -= 8)));
    }
    if (b.size() % 2 != 0) return false;
    out.resize(b.size() / 2);
    for (size_t i = 0; i < out.size(); ++i) out[i] = (float) (int16_t) (b[2 * i] | b[2 * i + 1] << 8) / 32768.0f;
    return true;
}

}  // namespace

std::string input_command(Input* in, const std::string& line) {
    const auto t0 = Clock::now();
    const size_t at = line.find(' ', 6);
    const std::string word = line.substr(6, at == std::string::npos ? std::string::npos : at - 6);
    std::vector<float> pcm;
    std::string handle, err;
    int rows = 0;
    bool ok = false;
    if (in == nullptr) err = "this model file has no ear";
    else if (at != std::string::npos && !read_pcm(line.c_str() + at + 1, pcm)) err = "the samples are not base64 of 16-bit PCM";
    else if (word == "CLIP") ok = in->clip(pcm, handle, rows, err);
    else if (word == "BEGIN") ok = in->stream_begin(err);
    else if (word == "PUSH") ok = in->stream_push(pcm, rows, err);
    else if (word == "PEEK") ok = in->stream_peek(handle, rows, err);
    else if (word == "END") ok = in->stream_end(rows, err);
    else err = "expected: AUDIO CLIP|BEGIN|PUSH|PEEK|END|LOAD|UNLOAD";
    if (!ok) return "AUDIO ERR " + err;
    if (handle.empty()) handle = in->stream_handle();
    char ms[32];
    std::snprintf(ms, sizeof ms, " %.1f", std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    return "AUDIO OK " + handle + " " + std::to_string(rows) + ms;
}

}  // namespace basalt::program::audio
