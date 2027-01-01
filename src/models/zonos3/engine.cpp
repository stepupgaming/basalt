// src/models/zonos3/engine.cpp - the parts of ZONOS 3 on one card (engine.hpp).
#include "models/zonos3/engine.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/expert_cache.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "models/zonos3/audio/audio.hpp"
#include "models/zonos3/backbone.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <deque>
#include <numeric>
#include <stdexcept>

namespace basalt::models::zonos3 {
namespace {

constexpr const char* kArea = "basalt zonos3";
constexpr uint64_t kAudioWork = 1ull << 30;   // what encoding a long voice takes for the length of the call
constexpr size_t kVoicesKept = 16, kSaidKept = 64;
constexpr size_t kTail = 8 * (size_t) kSampleRate;    // heard after a recording that is gone on from
constexpr size_t kShortestSound = kSampleRate / 10;   // less of it has no words in it
constexpr int kLanes = 4;                             // a request and its three guidance twins

double seconds_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

}  // namespace

struct SpeechEngine::Impl {
    Times times;
    EngineOptions options;
    std::string model_path;
    cudaStream_t stream = nullptr;
    TextTokenizer tokenizer;
    std::unique_ptr<WaveEncoder> encoder;
    std::unique_ptr<Refcomp> refcomp;
    std::unique_ptr<Codec> codec;
    platform::MappedFile codes_file, teacher_file;   // where codes_encoder takes its weights from, a layer at a time
    std::unique_ptr<CodecEncoder> codes_encoder;     // null in a pack without these sections
    Backbone backbone;
    int moe_layers = 0;
    /// The latents of the voices heard last: a voice is spoken with many times.
    struct Known {
        std::vector<float> pcm;
        ContextAudio audio;
    };
    std::deque<Known> known;
    /// The codes of the sounds heard last: a conversation brings its history again with every turn.
    struct Coded {
        std::vector<float> pcm;
        std::vector<int32_t> codes;
        int frames = 0;
    };
    std::deque<Coded> coded;

    ~Impl() {
        encoder.reset();
        refcomp.reset();
        codec.reset();
        codes_encoder.reset();
        if (stream) cudaStreamDestroy(stream);
    }

    bool encode(const std::vector<float>& pcm, ContextAudio& out, std::string& err) {
        return encoder->encode(pcm.data(), (int64_t) pcm.size(), out.latents, out.frames, err);
    }
    bool voice(const VoiceSound& sound, Reference& out, std::string& err) {
        auto it = std::find_if(known.begin(), known.end(), [&](const Known& k) { return k.pcm == sound.pcm; });
        if (it == known.end()) {
            ContextAudio audio;
            const size_t most = (size_t) kMaxReferenceSeconds * kSampleRate;
            if (!encode(sound.pcm.size() > most ? std::vector<float>(sound.pcm.begin(), sound.pcm.begin() + (ptrdiff_t) most) : sound.pcm, audio, err))
                return false;
            if (known.size() == kVoicesKept) known.pop_back();
            known.push_front({sound.pcm, std::move(audio)});
            it = known.begin();
        }
        static_cast<ContextAudio&>(out) = it->audio;
        out.transcript = sound.transcript;
        return true;
    }
    bool encode_codes(const std::vector<float>& pcm, std::vector<int32_t>& codes, int& frames, std::string& err) {
        if (!codes_encoder) throw std::invalid_argument("this pack has no encoder for a recording to go on from, or for the sound of a history turn");
        auto it = std::find_if(coded.begin(), coded.end(), [&](const Coded& c) { return c.pcm == pcm; });
        if (it == coded.end()) {
            Coded one{pcm, {}, 0};
            if (!codes_encoder->encode(pcm.data(), (int64_t) pcm.size(), one.codes, one.frames, err)) return false;
            if (coded.size() == kSaidKept) coded.pop_back();
            coded.push_front(std::move(one));
            it = coded.begin();
        }
        codes = it->codes;
        frames = it->frames;
        return true;
    }
    /// The codes of a recording's whole frames. The encoder hears it mirrored after its end: silence there would be in the
    /// last codes, and what follows would begin with it.
    bool encode_prefix(const std::vector<float>& pcm, std::vector<int32_t>& codes, std::string& err) {
        const size_t whole = std::max<size_t>(pcm.size() / kFrameSamples, 1);
        if (whole >= (size_t) options.context) throw std::invalid_argument("the recording is too long to go on from");
        std::vector<float> heard = pcm;
        heard.reserve(pcm.size() + kTail);
        for (size_t i = 0; i < kTail; ++i) heard.push_back(pcm[pcm.size() - 1 - i % pcm.size()]);
        int frames = 0;
        if (!encode_codes(heard, codes, frames, err)) return false;
        codes.resize(whole * kCodebooks);
        return true;
    }
};

namespace {

using Encode = std::function<bool(const std::vector<float>&, ContextAudio&, std::string&)>;

/// Rows on the language model, the sounds among them compressed on the way.
class Feeder {
public:
    Feeder(Backbone& backbone, Refcomp& refcomp, Head head) : backbone_(backbone), refcomp_(refcomp), head_(head) {}

    bool begin(int lane, int lanes, const Rows& prompt, int max_rows, float* logits, std::string& err) {
        if (lane == 0) backbone_.reset(lanes);
        if (max_rows > backbone_.context()) {
            err = "the text and its sounds need " + std::to_string(max_rows) + " rows, the context holds " + std::to_string(backbone_.context());
            return false;
        }
        return feed(lane, prompt, logits, err);
    }
    bool feed(int lane, const Rows& rows, float* logits, std::string& err) {
        over_.assign((size_t) rows.n, -1);
        given_.clear();
        const size_t width = (size_t) refcomp_.row_length();
        for (const CtxSegment& c : rows.ctx) {
            if (!refcomp_.rows(c.latents.data(), c.frames, c.x, one_, err)) return false;
            if (one_.size() != (size_t) c.rows * width) {
                err = "a sound's rows do not fill its place in the prompt";
                return false;
            }
            std::iota(over_.begin() + c.row, over_.begin() + c.row + c.rows, (int32_t) (given_.size() / width));
            given_.insert(given_.end(), one_.begin(), one_.end());
        }
        ids_.resize((size_t) rows.n * 3);   // the model hears the first two codebooks of a row, and its text
        for (int t = 0; t < rows.n; ++t) {
            const int32_t* r = rows.tokens.data() + (size_t) t * kRowWidth;
            ids_[(size_t) t * 3] = r[0];
            ids_[(size_t) t * 3 + 1] = r[1];
            ids_[(size_t) t * 3 + 2] = r[kCodebooks];
        }
        RowBatch b;
        b.ids = ids_.data();
        b.T = rows.n;
        b.lane = lane;
        b.over = given_.empty() ? nullptr : over_.data();
        b.overrides = given_.data();
        b.n_overrides = (int64_t) (given_.size() / width);
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = backbone_.forward(b, logits, err, false, head_);
        seconds += seconds_since(t0);
        return ok;
    }
    double seconds = 0;

private:
    Backbone& backbone_;
    Refcomp& refcomp_;
    Head head_;
    std::vector<int32_t> ids_, over_;
    std::vector<float> given_, one_;
};

/// One spoken request on the engine's parts.
class Run final : public Backend {
public:
    Run(Feeder rows, Codec& codec, Encode encode, const SpeechEngine::Sound& sound, const std::function<bool()>& cancelled,
        const SpeechEngine::MoreText& more)
        : rows_(std::move(rows)), codec_(codec), encode_(std::move(encode)), sound_(sound), cancelled_(cancelled), more_(more) {
        codec_.reset();
    }

    bool begin(int lane, int lanes, const Rows& prompt, int max_rows, float* logits, std::string& err) override {
        return rows_.begin(lane, lanes, prompt, max_rows, logits, err);
    }
    bool step(int lane, const Rows& rows, float* logits, std::string& err) override { return rows_.feed(lane, rows, logits, err); }
    bool more_text(bool wait, std::string& text, bool& end, std::string&) override {
        end = true;
        if (more_) end = more_(wait, text);
        return true;
    }

    bool on_frames(const int32_t* codes, int n, std::string& err) override {
        const auto t0 = std::chrono::steady_clock::now();
        pcm_.clear();
        const bool ok = codec_.push(codes, n, pcm_, err);
        sound_seconds_ += seconds_since(t0);
        return ok && give(err);
    }
    bool on_chunk_end(int, int, std::string& err) override {
        pcm_.clear();
        return codec_.flush(pcm_, err) && give(err);
    }
    bool encode_latents(const std::vector<int32_t>& codes, int frames, ContextAudio& latents, std::string& err) override {
        pcm_.clear();
        codec_.reset();
        if (!codec_.push(codes.data(), frames, pcm_, err) || !codec_.flush(pcm_, err)) return false;
        for (float& v : pcm_) v *= codec_.output_gain();
        return encode_(pcm_, latents, err);
    }
    bool cancelled() override { return stopped_ || cancelled_(); }
    SpeechEngine::Times times() const { return {rows_.seconds, sound_seconds_}; }

private:
    bool give(std::string&) {
        for (float& v : pcm_) v *= codec_.output_gain();
        if (!pcm_.empty() && !sound_(pcm_.data(), pcm_.size())) stopped_ = true;
        return true;
    }

    Feeder rows_;
    Codec& codec_;
    Encode encode_;
    const SpeechEngine::Sound& sound_;
    const std::function<bool()>& cancelled_;
    const SpeechEngine::MoreText& more_;
    std::vector<float> pcm_;
    double sound_seconds_ = 0;
    bool stopped_ = false;
};

/// One request answered in text.
class TextRun final : public TextBackend {
public:
    TextRun(Feeder rows, Encode encode, const SpeechEngine::Words& words, const std::function<bool()>& cancelled,
            const SpeechEngine::MoreSound& more)
        : rows_(std::move(rows)), encode_(std::move(encode)), words_(words), cancelled_(cancelled), more_(more) {}

    bool begin(const Rows& prompt, int max_rows, float* logits, std::string& err) override {
        return rows_.begin(0, 1, prompt, max_rows, logits, err);
    }
    bool step(const Rows& rows, float* logits, std::string& err) override { return rows_.feed(0, rows, logits, err); }
    bool on_text(const TextPiece& piece, std::string&) override {
        if (!words_(piece)) stopped_ = true;
        return true;
    }
    bool next_sound(ContextAudio& sound, bool& last, std::string& err) override {
        std::vector<float> pcm;
        last = !more_ || more_(pcm);
        return pcm.size() < kShortestSound || encode_(pcm, sound, err);
    }
    bool cancelled() override { return stopped_ || cancelled_(); }
    double seconds() const { return rows_.seconds; }

private:
    Feeder rows_;
    Encode encode_;
    const SpeechEngine::Words& words_;
    const std::function<bool()>& cancelled_;
    const SpeechEngine::MoreSound& more_;
    bool stopped_ = false;
};

/// A section of the pack.
platform::MappedFile map_section(const core::ModelFile& file, const char* name) {
    const core::FileRange r = file.range(name);
    if (r.empty()) throw std::runtime_error(std::string("the pack has no section ") + name);
    std::string err;
    platform::MapOptions o;
    o.offset = r.offset;
    o.bytes = r.bytes;
    auto m = platform::MappedFile::open_ro(r.path, &err, o);
    if (!m) throw std::runtime_error(err);
    return std::move(*m);
}

}  // namespace

SpeechEngine::SpeechEngine() = default;
SpeechEngine::~SpeechEngine() = default;

bool SpeechEngine::load(core::ModelFile& file, const EngineOptions& o, std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    p_ = std::make_unique<Impl>();
    Impl& m = *p_;
    m.options = o;
    m.model_path = file.path();
    try {
        if (!file.load_meta(err) || !file.register_gguf_view(err)) throw std::runtime_error(err);
        std::vector<uint8_t> words;
        if (!file.read("tokenizer/superbpe.json", words, err) || !m.tokenizer.load({(const char*) words.data(), words.size()}, err))
            throw std::runtime_error(err);
        if (cudaStreamCreate(&m.stream) != cudaSuccess) throw std::runtime_error("no CUDA stream");

        // the sound's parts first: the experts then take what the card has left
        const GgufFile g(file.path());
        {
            const platform::MappedFile wave = map_section(file, "audio/encoder"), codec = map_section(file, "audio/decoder");
            if (!(m.encoder = WaveEncoder::load({wave.data(), (size_t) wave.size()}, m.stream, err))) throw std::runtime_error(err);
            if (!(m.refcomp = Refcomp::load(g, m.stream, err))) throw std::runtime_error(err);
            // eight bits would be heard here: the codec's output is the sound itself
            if (!(m.codec = Codec::load({codec.data(), (size_t) codec.size()}, m.stream, err, Hold::Half))) throw std::runtime_error(err);
        }
        if (m.encoder->latent_length() != kLatentDim || m.codec->codebooks() != kCodebooks || m.codec->sample_rate() != kSampleRate)
            throw std::runtime_error("the pack's sound parts do not fit its language model");
        if (!file.range("audio/codec_encoder").empty()) {
            m.codes_file = map_section(file, "audio/codec_encoder");
            m.teacher_file = map_section(file, "audio/teacher");
            m.codes_encoder = CodecEncoder::open({m.codes_file.data(), (size_t) m.codes_file.size()},
                                                 {m.teacher_file.data(), (size_t) m.teacher_file.size()}, m.stream, err);
            if (!m.codes_encoder) throw std::runtime_error(err);
        }

        BackboneOptions b;
        b.context = std::min<int64_t>(o.context, kMaxRows);
        b.lanes = kLanes;
        b.keep_free = kAudioWork + o.keep_free;
        b.count_experts = !o.expert_profile_save.empty();
        m.moe_layers = (int) g.get("zonos3.block_count")->u - 1;
        const int n_expert = (int) g.get("zonos3.expert_count")->u;
        if (!o.expert_profile.empty()) {
            uint64_t bytes = 0;
            int64_t slots = 0;
            if (!platform::file_size(o.expert_profile, bytes)) throw std::runtime_error("cannot read the expert profile " + o.expert_profile);
            if (!core::read_expert_profile(core::FileRange{o.expert_profile, 0, bytes}, m.moe_layers, n_expert, b.rank, slots, err))
                throw std::runtime_error(err);
        }
        if (!m.backbone.load(file, b, err)) throw std::runtime_error(err);
        if (m.backbone.logits() != (int64_t) kCodebooks * kAudioVocab || m.backbone.text_logits() != kTextVocab || m.refcomp->row_length() != m.backbone.width())
            throw std::runtime_error("the pack's parts do not fit together");
        log::info(kArea, "loaded in %.1f s: %lld of %d experts on the card, %.1f GiB of them in RAM, sound parts %.0f MiB", seconds_since(t0),
                  (long long) m.backbone.experts_on_card(), m.moe_layers * n_expert, (double) m.backbone.host_bytes() / 1073741824.0,
                  (double) (m.encoder->vram_bytes() + m.refcomp->vram_bytes() + m.codec->vram_bytes()) / 1048576.0);
    } catch (const std::exception& e) {
        err = e.what();
        p_.reset();
        return false;
    }
    return true;
}

SpeechResult SpeechEngine::speak(SpeechRequest request, const std::vector<VoiceSound>& voices, const std::vector<float>& recording,
                                 const std::vector<TurnSound>& said, const Sound& sound, const std::function<bool()>& cancelled,
                                 const MoreText& more) {
    Impl& m = *p_;
    const auto failed = [](SpeechStatus s, std::string why) {
        SpeechResult r;
        r.status = s;
        r.error = std::move(why);
        return r;
    };
    try {
        std::string err;
        const auto t0 = std::chrono::steady_clock::now();
        request.voices.clear();
        for (const VoiceSound& v : voices) {
            if (v.pcm.size() < (size_t) kSampleRate) return failed(SpeechStatus::BadRequest, "a voice needs at least one second of sound");
            Reference r;
            if (!m.voice(v, r, err)) return failed(SpeechStatus::Failed, err);
            request.voices.push_back(std::move(r));
        }
        for (const TurnSound& s : said) {
            HistoryTurn& turn = request.history.at(s.turn);
            if (!m.encode_codes(s.pcm, turn.codes, turn.frames, err)) return failed(SpeechStatus::Failed, err);
        }
        if (request.task == SpeechTask::Continue && !recording.empty() && !m.encode_prefix(recording, request.prefix, err))
            return failed(SpeechStatus::Failed, err);
        const double heard = seconds_since(t0);
        Run run(Feeder(m.backbone, *m.refcomp, Head::Audio), *m.codec,
                [&m](const std::vector<float>& pcm, ContextAudio& out, std::string& err) { return m.encode(pcm, out, err); }, sound, cancelled, more);
        const SpeechResult r = zonos3::speak(m.tokenizer, request, run);
        m.times = run.times();
        m.times.sound += heard;
        return r;
    } catch (const std::invalid_argument& e) {
        return failed(SpeechStatus::BadRequest, e.what());
    } catch (const std::exception& e) {
        return failed(SpeechStatus::Failed, e.what());
    }
}

WriteResult SpeechEngine::write(WriteRequest request, const std::vector<float>& recording, const std::vector<TurnSound>& sounds,
                                const Words& words, const std::function<bool()>& cancelled, const MoreSound& more) {
    Impl& m = *p_;
    const auto failed = [](WriteStatus s, std::string why) {
        WriteResult r;
        r.status = s;
        r.error = std::move(why);
        return r;
    };
    try {
        std::string err;
        const auto t0 = std::chrono::steady_clock::now();
        if (request.task == WriteTask::Transcribe) {
            if (recording.size() < kShortestSound) return failed(WriteStatus::BadRequest, "the recording is shorter than a tenth of a second");
            request.windows.clear();
            for (const auto& [from, to] : split_windows(recording.data(), recording.size(), kSampleRate)) {
                ContextAudio part;
                if (!m.encode({recording.begin() + (ptrdiff_t) from, recording.begin() + (ptrdiff_t) to}, part, err))
                    return failed(WriteStatus::Failed, err);
                request.windows.push_back(std::move(part));
                if (cancelled()) return failed(WriteStatus::Cancelled, "");
            }
        }
        for (const TurnSound& s : sounds) {
            if (s.pcm.size() < kShortestSound) return failed(WriteStatus::BadRequest, "a sound is shorter than a tenth of a second");
            if (s.pcm.size() > (size_t) kWindowSeconds * kSampleRate)
                return failed(WriteStatus::BadRequest, "a sound in a conversation is at most " + std::to_string(kWindowSeconds) + " seconds long");
            if (!m.encode(s.pcm, request.turns.at(s.turn).parts.at(s.part).sound, err)) return failed(WriteStatus::Failed, err);
        }
        m.times.sound = seconds_since(t0);
        TextRun run(Feeder(m.backbone, *m.refcomp, Head::Text),
                    [&m](const std::vector<float>& pcm, ContextAudio& out, std::string& e) { return m.encode(pcm, out, e); }, words, cancelled, more);
        const WriteResult r = zonos3::write(m.tokenizer, request, run);
        m.times.model = run.seconds();
        return r;
    } catch (const std::invalid_argument& e) {
        return failed(WriteStatus::BadRequest, e.what());
    } catch (const std::exception& e) {
        return failed(WriteStatus::Failed, e.what());
    }
}

SpeechEngine::Times SpeechEngine::times() const { return p_->times; }

bool SpeechEngine::save_profile(std::string& err) const {
    const Impl& m = *p_;
    const std::vector<uint32_t> n = m.backbone.expert_counts();
    const int n_expert = m.moe_layers ? (int) (n.size() / (size_t) m.moe_layers) : 0;
    std::vector<std::pair<int32_t, int32_t>> rank;
    for (int i = 0; i < (int) n.size(); ++i) rank.emplace_back(i / n_expert, i % n_expert);
    std::stable_sort(rank.begin(), rank.end(), [&](const auto& a, const auto& b) {
        return n[(size_t) a.first * n_expert + a.second] > n[(size_t) b.first * n_expert + b.second];
    });
    return core::write_expert_profile(m.options.expert_profile_save, m.model_path, m.moe_layers, n_expert, rank, err);
}

}  // namespace basalt::models::zonos3
