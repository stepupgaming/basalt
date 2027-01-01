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
constexpr size_t kVoicesKept = 16;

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
    Backbone backbone;
    int moe_layers = 0;
    /// The latents of the voices heard last: a voice is spoken with many times.
    struct Known {
        std::vector<float> pcm;
        ContextAudio audio;
    };
    std::deque<Known> known;

    ~Impl() {
        encoder.reset();
        refcomp.reset();
        codec.reset();
        if (stream) cudaStreamDestroy(stream);
    }

    bool encode(const std::vector<float>& pcm, ContextAudio& out, std::string& err) {
        const int64_t n = std::min<int64_t>((int64_t) pcm.size(), (int64_t) kMaxReferenceSeconds * kSampleRate);
        return encoder->encode(pcm.data(), n, out.latents, out.frames, err);
    }
    bool voice(const VoiceSound& sound, Reference& out, std::string& err) {
        auto it = std::find_if(known.begin(), known.end(), [&](const Known& k) { return k.pcm == sound.pcm; });
        if (it == known.end()) {
            ContextAudio audio;
            if (!encode(sound.pcm, audio, err)) return false;
            if (known.size() == kVoicesKept) known.pop_back();
            known.push_front({sound.pcm, std::move(audio)});
            it = known.begin();
        }
        static_cast<ContextAudio&>(out) = it->audio;
        out.transcript = sound.transcript;
        return true;
    }
};

namespace {

/// One request on the engine's parts.
class Run final : public Backend {
public:
    Run(Backbone& backbone, Refcomp& refcomp, Codec& codec, std::function<bool(const std::vector<float>&, ContextAudio&, std::string&)> encode,
        const SpeechEngine::Sound& sound, const std::function<bool()>& cancelled)
        : backbone_(backbone), refcomp_(refcomp), codec_(codec), encode_(std::move(encode)), sound_(sound), cancelled_(cancelled) {
        codec_.reset();
    }

    bool begin(const Rows& prompt, int max_rows, float* logits, std::string& err) override {
        if (max_rows > backbone_.context()) {
            err = "the text and its voices need " + std::to_string(max_rows) + " rows, the context holds " + std::to_string(backbone_.context());
            return false;
        }
        std::vector<int32_t> over((size_t) prompt.n, -1);
        std::vector<float> rows, one;
        const int width = refcomp_.row_length();
        for (const CtxSegment& c : prompt.ctx) {
            if (!refcomp_.rows(c.latents.data(), c.frames, c.x, one, err)) return false;
            if (one.size() != (size_t) c.rows * width) {
                err = "a voice's rows do not fill its place in the prompt";
                return false;
            }
            const int first = (int) (rows.size() / width);
            std::iota(over.begin() + c.row, over.begin() + c.row + c.rows, first);
            rows.insert(rows.end(), one.begin(), one.end());
        }
        backbone_.reset();
        return feed(prompt.tokens.data(), prompt.n, over.data(), rows.data(), (int64_t) (rows.size() / width), logits, err);
    }
    bool step(const int32_t* rows, int n, float* logits, std::string& err) override { return feed(rows, n, nullptr, nullptr, 0, logits, err); }

    bool on_frames(const int32_t* codes, int n, std::string& err) override {
        const auto t0 = std::chrono::steady_clock::now();
        pcm_.clear();
        const bool ok = codec_.push(codes, n, pcm_, err);
        times.sound += seconds_since(t0);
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
    SpeechEngine::Times times;

private:
    bool feed(const int32_t* rows, int n, const int32_t* over, const float* given, int64_t n_given, float* logits, std::string& err) {
        ids_.resize((size_t) n * 3);   // the model hears the first two codebooks of a row, and its text
        for (int t = 0; t < n; ++t) {
            const int32_t* r = rows + (size_t) t * kRowWidth;
            ids_[(size_t) t * 3] = r[0];
            ids_[(size_t) t * 3 + 1] = r[1];
            ids_[(size_t) t * 3 + 2] = r[kCodebooks];
        }
        RowBatch b;
        b.ids = ids_.data();
        b.T = n;
        b.over = n_given ? over : nullptr;
        b.overrides = given;
        b.n_overrides = n_given;
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = backbone_.forward(b, logits, err);
        times.model += seconds_since(t0);
        return ok;
    }
    bool give(std::string&) {
        for (float& v : pcm_) v *= codec_.output_gain();
        if (!pcm_.empty() && !sound_(pcm_.data(), pcm_.size())) stopped_ = true;
        return true;
    }

    Backbone& backbone_;
    Refcomp& refcomp_;
    Codec& codec_;
    std::function<bool(const std::vector<float>&, ContextAudio&, std::string&)> encode_;
    const SpeechEngine::Sound& sound_;
    const std::function<bool()>& cancelled_;
    std::vector<int32_t> ids_;
    std::vector<float> pcm_;
    bool stopped_ = false;
};

/// A section of the pack, mapped for the length of a load.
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

        BackboneOptions b;
        b.context = std::min<int64_t>(o.context, kMaxRows);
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
        if (m.backbone.logits() != (int64_t) kCodebooks * kAudioVocab || m.refcomp->row_length() != m.backbone.width())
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

SpeechResult SpeechEngine::speak(SpeechRequest request, const std::vector<VoiceSound>& voices, const Sound& sound,
                                 const std::function<bool()>& cancelled) {
    Impl& m = *p_;
    const auto failed = [](SpeechStatus s, std::string why) {
        SpeechResult r;
        r.status = s;
        r.error = std::move(why);
        return r;
    };
    try {
        request.voices.clear();
        for (const VoiceSound& v : voices) {
            if (v.pcm.size() < (size_t) kSampleRate) return failed(SpeechStatus::BadRequest, "a voice needs at least one second of sound");
            std::string err;
            Reference r;
            if (!m.voice(v, r, err)) return failed(SpeechStatus::Failed, err);
            request.voices.push_back(std::move(r));
        }
        Run run(m.backbone, *m.refcomp, *m.codec,
                [&m](const std::vector<float>& pcm, ContextAudio& out, std::string& err) { return m.encode(pcm, out, err); }, sound, cancelled);
        const SpeechResult r = zonos3::speak(m.tokenizer, request, run);
        m.times = run.times;
        return r;
    } catch (const std::invalid_argument& e) {
        return failed(SpeechStatus::BadRequest, e.what());
    } catch (const std::exception& e) {
        return failed(SpeechStatus::Failed, e.what());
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
