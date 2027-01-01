// src/models/zonos3/backbone.cpp - ZONOS 3's language model (backbone.hpp).
//
// A chunk of rows goes through the layers together; the recurrent mixers take it in parts of kDecMaxT rows, each from the
// state the part before left. The residual bank is the chunk's own: slot 0 is the embedding, and every kBlockLayers layers
// the running sum stays behind as an entry and a new sum starts in the next slot.
#include "models/zonos3/backbone.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/models/zonos3/kernels.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/throw.hpp"
#include "models/zonos3/experts.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <sstream>
#include <stdexcept>

namespace basalt::models::zonos3 {
namespace {

namespace k = kernels;
namespace wg = kernels::wgemm;

constexpr int kChunk = 128;        // rows read at once: an attention launch's most
constexpr int kHeadRows = 16;      // rows whose logits are made at once
constexpr int kKeyHeads = 12, kValueHeads = 24;
constexpr int kState = 128;        // a recurrent head's width
constexpr int kConv = (2 * kKeyHeads + kValueHeads) * kState;
constexpr int kInner = kValueHeads * kState;
constexpr int kAttnRows = (kHeads + 2 * kKvHeads) * kHeadDim;
constexpr int kAttnOut = kHeads * kHeadDim;
constexpr int kDenseFf = 5120, kExpertFf = 2560;
constexpr size_t kStateFloats = (size_t) kState * kValueHeads * kState + (size_t) kConv * 3;
constexpr uint64_t kHostSpare = 2ull << 30;   // RAM left to the system beside the page-locked experts
constexpr uint32_t kF32 = 0, kQ8 = 8, kNvfp4 = 40, kBf16 = 30;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw_runtime("zonos3 %s: %s", what, cudaGetErrorString(e));
}

struct Layer {
    bool attention = false;
    const float *attn_norm = nullptr, *ffn_norm = nullptr;
    const uint8_t *qkv = nullptr, *gate = nullptr, *mix_out = nullptr;
    // attention
    const uint16_t* head_gate = nullptr;
    const float* q_scale = nullptr;
    uint16_t *k_cache = nullptr, *v_cache = nullptr;
    // recurrent
    const uint16_t *alpha = nullptr, *beta = nullptr;
    const float *dt = nullptr, *ssm_a = nullptr, *conv = nullptr, *gamma = nullptr;
    std::vector<float*> state;   // lane i's after the rows so far is state[i]; the last is where the next one goes
    // feed-forward: dense, or the routed experts' projections
    const uint8_t *ff_gate = nullptr, *ff_up = nullptr, *ff_down = nullptr;
    const uint8_t *latent_down = nullptr, *latent_up = nullptr;
    const uint16_t* router = nullptr;
    const float* bias = nullptr;
};

}  // namespace

struct Backbone::Impl {
    std::vector<void*> device, pinned;
    ExpertHomes experts;
    k::NativeExpertLayout expert;
    cudaStream_t stream = nullptr;

    int n_layers = 0, full_every = 0;
    int64_t context = 0, n_logits = 0, n_text = 0;
    int64_t share = 0;             // the rows of `context` each lane has
    std::vector<int64_t> pos;      // of each lane
    int lanes = 1, lane = 0;       // the most, and the one whose rows are being read
    float eps = 0, theta = 0, cap = 0;

    const uint16_t *audio0 = nullptr, *audio1 = nullptr, *text = nullptr;
    const float *queries = nullptr, *out_norm = nullptr;
    const uint8_t *head = nullptr, *text_head = nullptr;
    std::vector<Layer> layers;

    // a chunk's rows
    int32_t *ids = nullptr, *over = nullptr;
    float *given = nullptr, *bank = nullptr, *x = nullptr, *normed = nullptr, *ones = nullptr;
    float *wide = nullptr, *wide2 = nullptr, *attn = nullptr, *attn_scratch = nullptr, *small = nullptr;
    float *conv_out = nullptr, *rec_gate = nullptr, *rec_beta = nullptr;
    void *act = nullptr, *act2 = nullptr, *rec_q8 = nullptr;
    wg::Workspace ws;
    // routing
    int32_t *chosen = nullptr, *start = nullptr, *groups = nullptr, *dst = nullptr, *tok = nullptr;
    unsigned long long* blobs = nullptr;
    float *weights = nullptr, *latent = nullptr, *expert_y = nullptr, *logits = nullptr;
    uint16_t *expert_x = nullptr, *expert_h = nullptr;
    uint32_t* tally = nullptr;
    // the host's side of a chunk
    int32_t *h_ids = nullptr, *h_over = nullptr;
    float *h_given = nullptr, *h_logits = nullptr;

    ~Impl() {
        if (stream) {
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
        }
        for (void* p : device) cudaFree(p);
        for (void* p : pinned) cudaFreeHost(p);
    }

    template <typename T>
    T* make(size_t n) {
        void* p = nullptr;
        check(cudaMalloc(&p, n * sizeof(T)), "allocation");
        device.push_back(p);
        return static_cast<T*>(p);
    }
    template <typename T>
    T* make_host(size_t n) {
        void* p = nullptr;
        check(cudaHostAlloc(&p, n * sizeof(T), cudaHostAllocDefault), "host allocation");
        pinned.push_back(p);
        return static_cast<T*>(p);
    }

    void load(const core::ModelFile& file, const BackboneOptions& o);
    void make_buffers(bool count);
    void gemm(wg::Call c, const void* rows, int T);
    void product(const uint8_t* w, int64_t rows, int64_t K, const void* in, float* y, int T, wg::Epilogue e = wg::Epilogue::Store);
    void attention(const Layer& l, int T, float* y, wg::Epilogue e);
    void recurrent(Layer& l, int T, float* y, wg::Epilogue e);
    void feed_forward(const Layer& l, int index, int T, float* y);
    void chunk(const RowBatch& r, int64_t from, int T, float* out, bool every_row, Head which);
};

namespace {

/// The pack's tensors on their way to the card: each checked against the shape and type the model needs. Q8_0 blocks are
/// read where their planes will be and turned in place after the reads.
struct Tensors {
    const GgufFile& g;
    core::LoadPlan& plan;
    int file;
    struct Q8 {
        uint8_t* at;
        int64_t rows, K;
        size_t bytes;
    };
    std::vector<Q8> q8;

    const TensorInfo& want(const std::string& name, uint32_t type, std::vector<uint64_t> shape) const {
        const TensorInfo* t = g.find(name);
        if (!t) throw std::runtime_error("the pack has no tensor " + name);
        while (shape.size() > 1 && shape.back() == 1) shape.pop_back();
        std::vector<uint64_t> have = t->shape;
        while (have.size() > 1 && have.back() == 1) have.pop_back();
        if (t->type != type || have != shape) throw std::runtime_error("tensor " + name + " has another shape or type than this model's");
        return *t;
    }
    void* read(const TensorInfo& t, void* dev) {
        core::LoadItem it;
        it.file = file;
        it.off = g.data_start() + t.offset;
        it.bytes = tensor_payload_bytes(t);
        it.dev = dev;
        plan.add(it);
        return dev;
    }
};

}  // namespace

void Backbone::Impl::load(const core::ModelFile& file, const BackboneOptions& o) {
    std::string err;
    GgufFile g(file.path());
    const auto num = [&](const char* key) {
        const MetaValue* v = g.get(std::string("zonos3.") + key);
        if (!v) throw std::runtime_error(std::string("the pack has no key zonos3.") + key);
        return v->num();
    };
    const auto fixed = [&](const char* key, double value) {
        if (num(key) != value) throw std::runtime_error(std::string("zonos3.") + key + " is not the value this build is made for");
    };
    fixed("embedding_length", kWidth);
    fixed("feed_forward_length", kDenseFf);
    fixed("leading_dense_block_count", 1);
    fixed("attention.head_count", kHeads);
    fixed("attention.head_count_kv", kKvHeads);
    fixed("attention.key_length", kHeadDim);
    fixed("gdn.key_head_count", kKeyHeads);
    fixed("gdn.value_head_count", kValueHeads);
    fixed("gdn.head_length", kState);
    fixed("attn_res.block_size", 2 * kBlockLayers);   // counted in mixers and feed-forwards
    fixed("expert_count", kExperts);
    fixed("expert_used_count", kUsed);
    fixed("expert_latent_length", kLatent);
    fixed("expert_feed_forward_length", kExpertFf);
    fixed("audio.context_codebook_count", kContextIds - 1);
    n_layers = (int) num("block_count");
    full_every = (int) num("attention.full_attention_interval");
    if (n_layers < 2 || (n_layers + kBlockLayers - 1) / kBlockLayers > kMaxBank || full_every < 1)
        throw std::runtime_error("the pack's layer count is not one this build is made for");
    eps = (float) num("attention.layer_norm_rms_epsilon");
    theta = (float) num("rope.freq_base");
    cap = (float) num("final_logit_softcapping");
    context = std::min<int64_t>(o.context, (int64_t) num("context_length"));
    const uint64_t audio_ids = (uint64_t) num("audio.codebook_size") + 2, text_ids = (uint64_t) num("vocab_size") + 1;   // and the padding id
    n_logits = (int64_t) (num("audio.codebook_count") * (double) audio_ids);
    n_text = (int64_t) text_ids - 1;
    lanes = std::max(1, o.lanes);

    check(cudaStreamCreate(&stream), "stream");
    core::Loader loader;
    if (!loader.prepare({-1}, err)) throw std::runtime_error(err);
    core::LoadPlan plan;
    Tensors t{g, plan, g.file() ? plan.file(g.path(), g.file()) : plan.file(g.path()), {}};
    const auto placed = [&](const TensorInfo& info) { return t.read(info, make<uint8_t>(tensor_payload_bytes(info))); };
    const auto f32 = [&](const std::string& n, std::vector<uint64_t> s) { return (const float*) placed(t.want(n, kF32, s)); };
    const auto bf16 = [&](const std::string& n, std::vector<uint64_t> s) { return (const uint16_t*) placed(t.want(n, kBf16, s)); };
    const auto q8 = [&](const std::string& n, int64_t rows, int64_t K) {
        const TensorInfo& info = t.want(n, kQ8, {(uint64_t) K, (uint64_t) rows});
        uint8_t* at = (uint8_t*) placed(info);
        t.q8.push_back({at, rows, K, (size_t) tensor_payload_bytes(info)});
        return (const uint8_t*) at;
    };

    audio0 = bf16("audio_embd.0.weight", {kWidth, audio_ids});
    audio1 = bf16("audio_embd.1.weight", {kWidth, audio_ids});
    text = bf16("token_embd.weight", {kWidth, text_ids});
    queries = f32("attn_res_query.weight", {kWidth, (uint64_t) (2 * n_layers + 1)});
    out_norm = f32("output_norm.weight", {kWidth});
    head = q8("output.weight", n_logits, kWidth);
    text_head = q8("output_text.weight", n_text, kWidth);
    layers.resize((size_t) n_layers);
    for (int i = 0; i < n_layers; ++i) {
        Layer& l = layers[(size_t) i];
        const std::string p = "blk." + std::to_string(i) + ".";
        l.attention = i % full_every == full_every - 1;
        l.attn_norm = f32(p + "attn_norm.weight", {kWidth});
        l.ffn_norm = f32(p + "ffn_norm.weight", {kWidth});
        if (l.attention) {
            l.qkv = q8(p + "attn_qkv.weight", kAttnRows, kWidth);
            l.mix_out = q8(p + "attn_output.weight", kWidth, kAttnOut);
            l.head_gate = bf16(p + "attn_head_gate.weight", {kWidth, kHeads});
            l.q_scale = f32(p + "attn_q_scale", {kHeads});
            l.k_cache = make<uint16_t>((size_t) context * kKvHeads * kHeadDim);
            l.v_cache = make<uint16_t>((size_t) context * kKvHeads * kHeadDim);
        } else {
            l.qkv = q8(p + "attn_qkv.weight", kConv, kWidth);
            l.gate = q8(p + "attn_gate.weight", kInner, kWidth);
            l.mix_out = q8(p + "ssm_out.weight", kWidth, kInner);
            l.alpha = bf16(p + "ssm_alpha.weight", {kWidth, kValueHeads});
            l.beta = bf16(p + "ssm_beta.weight", {kWidth, kValueHeads});
            l.dt = f32(p + "ssm_dt.bias", {kValueHeads});
            l.ssm_a = f32(p + "ssm_a", {kValueHeads});
            l.conv = f32(p + "ssm_conv1d.weight", {4, kConv});
            l.gamma = f32(p + "ssm_norm.weight", {kState});
            for (int s = 0; s <= lanes; ++s) l.state.push_back(make<float>(kStateFloats));
        }
        if (i == 0) {
            l.ff_gate = q8(p + "ffn_gate.weight", kDenseFf, kWidth);
            l.ff_up = q8(p + "ffn_up.weight", kDenseFf, kWidth);
            l.ff_down = q8(p + "ffn_down.weight", kWidth, kDenseFf);
        } else {
            l.latent_down = q8(p + "ffn_latent_down.weight", kLatent, kWidth);
            l.latent_up = q8(p + "ffn_latent_up.weight", kWidth, kLatent);
            l.router = bf16(p + "ffn_gate_inp.weight", {kWidth, kExperts});
            l.bias = f32(p + "exp_probs_b.bias", {kExperts});
        }
    }
    make_buffers(o.count_experts);

    // the experts take what is left: first the card, then page-locked memory
    expert = k::native_expert_layout((int) kNvfp4, (int) kNvfp4, kLatent, kExpertFf);
    if (!k::moe::tile_layout_ok(expert)) throw std::runtime_error("this build has no kernel for the model's experts");
    std::vector<uint8_t> index;
    if (!file.read("experts.layout", index, err)) throw std::runtime_error(err);
    std::istringstream lines(std::string(index.begin(), index.end()));
    for (std::string heading; lines.peek() == '#';) std::getline(lines, heading);
    long long layer = 0, gu = 0, down = 0;
    unsigned long long offset = 0, bytes = 0;
    int seen = 0;
    for (; lines >> layer >> gu >> down >> offset >> bytes; ++seen)
        if (layer != seen + 1 || gu != (long long) kNvfp4 || down != (long long) kNvfp4 || bytes != expert.bytes ||
            offset != (unsigned long long) seen * kExperts * expert.bytes)
            throw std::runtime_error("the pack's experts are laid out in another way than this build reads");
    if (seen != n_layers - 1) throw std::runtime_error("the pack does not list the experts of every layer");

    size_t free_bytes = 0, total = 0;
    check(cudaMemGetInfo(&free_bytes, &total), "memory query");
    const uint64_t all = (uint64_t) seen * kExperts * expert.bytes;
    const uint64_t card = std::min<uint64_t>(all, free_bytes > o.keep_free ? free_bytes - o.keep_free : 0);
    const uint64_t ram = platform::available_memory();
    if (ram != 0 && all - card + kHostSpare > ram)
        throw std::runtime_error("the experts need " + std::to_string((all - card) >> 30) + " GiB of free RAM beside the card, " +
                                 std::to_string(ram >> 30) + " GiB are free");
    if (!experts.plan(file.range("experts"), seen, kExperts, expert.bytes, card, o.rank, plan, err)) throw std::runtime_error(err);
    if (!core::place_start(loader, plan, err)) throw std::runtime_error(err);

    size_t largest = 0;
    for (const auto& w : t.q8) largest = std::max(largest, w.bytes);
    void* blocks = nullptr;
    check(cudaMalloc(&blocks, largest), "allocation");
    try {
        for (const auto& w : t.q8) {
            check(cudaMemcpyAsync(blocks, w.at, w.bytes, cudaMemcpyDeviceToDevice, stream), "copy");
            wg::q8_planes(blocks, w.rows, w.K, w.at, stream);
        }
        check(cudaStreamSynchronize(stream), "weights");
    } catch (...) {
        cudaFree(blocks);
        throw;
    }
    cudaFree(blocks);
    k::moe_plan_warm(kExperts);
}

void Backbone::Impl::make_buffers(bool count) {
    constexpr size_t T = kChunk, pairs = T * kUsed;
    ids = make<int32_t>(T * kContextIds);
    over = make<int32_t>(T);
    given = make<float>(T * kWidth);
    bank = make<float>((kMaxBank + 1) * T * kWidth);
    x = make<float>(T * kWidth);
    normed = make<float>(T * kWidth);
    wide = make<float>(T * kConv);
    wide2 = make<float>(T * kDenseFf);
    attn = make<float>(T * kAttnOut);
    attn_scratch = make<float>(k::gqa_decode_scratch_floats(context, kChunk, kHeads, kHeadDim));
    small = make<float>(T * kExperts);
    conv_out = make<float>((size_t) k::kDecMaxT * kConv);
    rec_gate = make<float>((size_t) k::kDecMaxT * kValueHeads);
    rec_beta = make<float>((size_t) k::kDecMaxT * kValueHeads);
    rec_q8 = make<uint8_t>((size_t) k::kDecMaxT * kInner / 32 * 36);
    act = make<uint16_t>(T * kDenseFf);
    act2 = make<uint16_t>(T * kDenseFf);
    chosen = make<int32_t>(pairs);
    weights = make<float>(pairs);
    blobs = make<unsigned long long>(pairs);
    start = make<int32_t>(pairs + 2);
    groups = make<int32_t>(1);
    dst = make<int32_t>(pairs);
    tok = make<int32_t>(pairs);
    latent = make<float>(T * kLatent);
    expert_x = make<uint16_t>(T * kLatent);
    expert_h = make<uint16_t>(pairs * kExpertFf);
    expert_y = make<float>(pairs * kLatent);
    logits = make<float>((size_t) kHeadRows * std::max(n_logits, n_text));
    if (count) {
        const size_t n = (size_t) (n_layers - 1) * kExperts;
        tally = make<uint32_t>(n);
        check(cudaMemset(tally, 0, n * 4), "memset");
    }
    ones = make<float>(kWidth);
    const std::vector<float> one(kWidth, 1.0f);
    check(cudaMemcpy(ones, one.data(), kWidth * 4, cudaMemcpyHostToDevice), "copy");

    h_ids = make_host<int32_t>(T * kContextIds);
    h_over = make_host<int32_t>(T);
    h_given = make_host<float>(T * kWidth);
    h_logits = make_host<float>((size_t) kHeadRows * std::max(n_logits, n_text));

    // every product's shape once, for the workspace they share
    const auto need = [&](int64_t K, std::initializer_list<int64_t> rows) {
        wg::Call c;
        c.fmt = wg::Format::Q8;
        c.K = K;
        c.n = 0;
        for (int64_t r : rows) c.m[c.n++].rows = r;
        size_t floats = 0, tickets = 0;
        wg::workspace_need(c, floats, tickets);
        ws.partial_floats = std::max(ws.partial_floats, floats);
        ws.tickets_n = std::max(ws.tickets_n, tickets);
    };
    need(kWidth, {kAttnRows});
    need(kWidth, {kConv, kInner});
    need(kAttnOut, {kWidth});
    need(kInner, {kWidth});
    need(kWidth, {kDenseFf, kDenseFf});
    need(kDenseFf, {kWidth});
    need(kWidth, {kLatent});
    need(kLatent, {kWidth});
    need(kWidth, {n_logits});
    need(kWidth, {n_text});
    constexpr size_t parts = (kChunk + wg::kRows - 1) / wg::kRows;
    ws.partial_floats *= parts;
    ws.tickets_n *= parts;
    ws.partial = make<float>(std::max<size_t>(1, ws.partial_floats));
    ws.tickets = make<int32_t>(std::max<size_t>(1, ws.tickets_n));
    check(cudaMemset(ws.tickets, 0, std::max<size_t>(1, ws.tickets_n) * 4), "memset");
}

void Backbone::Impl::gemm(wg::Call c, const void* rows, int T) {
    c.fmt = wg::Format::Q8;
    wg::gemm(c, rows, T, ws, stream);
}

void Backbone::Impl::product(const uint8_t* w, int64_t rows, int64_t K, const void* in, float* y, int T, wg::Epilogue e) {
    wg::Call c;
    c.K = K;
    c.m[0].w = w;
    c.m[0].rows = rows;
    c.m[0].y = y;
    c.m[0].ld_y = rows;
    c.epi = e;
    gemm(c, in, T);
}

void Backbone::Impl::attention(const Layer& l, int T, float* y, wg::Epilogue e) {
    product(l.qkv, kAttnRows, kWidth, act, wide, T);
    k::bf16_rows_dot(normed, l.head_gate, small, T, kHeads, kWidth, stream);
    const int64_t at = pos[(size_t) lane];
    const size_t first = (size_t) (lane * share) * kKvHeads * kHeadDim;   // a cell holds every head's row
    attn_prep(wide, l.q_scale, 1e-6f, theta, at, wide2, l.k_cache + first, l.v_cache + first, T, stream);
    k::GqaWindowSeg s;
    s.k_cache = l.k_cache + first;
    s.v_cache = l.v_cache + first;
    s.pos0 = at;
    s.T = T;
    s.hi = at + T;
    s.window = share;
    s.cap = share;
    s.causal = true;
    k::gqa_window_attn_segs(wide2, kHeads, kKvHeads, kHeadDim, &s, 1, attn_scratch, context, attn, stream);
    head_gate(attn, small, T, stream);
    wg::pack(attn, kAttnOut, kAttnOut, T, act2, stream);
    product(l.mix_out, kWidth, kAttnOut, act2, y, T, e);
}

void Backbone::Impl::recurrent(Layer& l, int T, float* y, wg::Epilogue e) {
    wg::Call c;
    c.K = kWidth;
    c.n = 2;
    c.m[0].w = l.qkv;
    c.m[0].rows = c.m[0].ld_y = kConv;
    c.m[0].y = wide;
    c.m[1].w = l.gate;
    c.m[1].rows = c.m[1].ld_y = kInner;
    c.m[1].y = wide2;
    gemm(c, act, T);
    for (int t = 0; t < T; t += k::kDecMaxT) {
        k::DecRecArgs a;
        a.state = l.state[(size_t) lane];
        a.state_out = l.state.back();
        a.qkv = wide + (size_t) t * kConv;
        a.conv_w = l.conv;
        a.x = normed + (size_t) t * kWidth;
        a.w_alpha = l.alpha;
        a.w_beta = l.beta;
        a.dt = l.dt;
        a.ssm_a = l.ssm_a;
        a.z = wide2 + (size_t) t * kInner;
        a.gamma = l.gamma;
        a.h = conv_out;
        a.gate = rec_gate;
        a.beta = rec_beta;
        a.y16 = (uint16_t*) act2 + (size_t) t * kInner;
        a.yq = rec_q8;
        a.C = kConv;
        a.n_embd = kWidth;
        a.h_k = kKeyHeads;
        a.h_v = kValueHeads;
        a.eps = 1e-6f;
        a.norm_eps = eps;
        a.gate_act = k::GdnGate::Silu;
        k::dec_gdn_rec(a, std::min(T - t, k::kDecMaxT), stream);
        std::swap(l.state[(size_t) lane], l.state.back());
    }
    product(l.mix_out, kWidth, kInner, act2, y, T, e);
}

void Backbone::Impl::feed_forward(const Layer& l, int index, int T, float* y) {
    if (l.ff_gate) {
        wg::Call c;
        c.K = kWidth;
        c.n = 2;
        c.m[0].w = l.ff_gate;
        c.m[1].w = l.ff_up;
        c.m[0].rows = c.m[1].rows = c.m[0].ld_y = c.m[1].ld_y = kDenseFf;
        c.m[0].y = wide;
        c.m[1].y = wide2;
        gemm(c, act, T);
        k::swiglu_bf16(wide, wide2, act2, T, kDenseFf, kDenseFf, stream);
        product(l.ff_down, kWidth, kDenseFf, act2, y, T, wg::Epilogue::Add);
        return;
    }
    k::rms_norm_rows(normed, ones, x, T, kWidth, eps, stream);
    k::bf16_rows_dot(x, l.router, small, T, kExperts, kWidth, stream);
    route(small, l.bias, chosen, weights, T, stream);
    product(l.latent_down, kLatent, kWidth, act, latent, T);
    k::moe::rows_xh(expert, latent, T, expert_x, nullptr, nullptr, 0, stream);
    k::moe_plan(chosen, T, kUsed, kExperts, experts.table(index - 1), blobs, start, groups, dst, tok, stream,
                tally ? tally + (size_t) (index - 1) * kExperts : nullptr);
    const k::moe::TilePlan p{blobs, start, groups, dst, tok, T * kUsed};
    k::moe::gate_up_layout(expert, kExperts, p, expert_x, expert_h, stream);
    k::moe::down_layout(expert, kExperts, p, expert_h, expert_y, stream);
    expert_sum(expert_y, weights, latent, T, stream);
    wg::pack(latent, kLatent, kLatent, T, act2, stream);
    product(l.latent_up, kWidth, kLatent, act2, y, T, wg::Epilogue::Add);
}

void Backbone::Impl::chunk(const RowBatch& r, int64_t from, int T, float* out, bool every_row, Head which) {
    std::memcpy(h_ids, r.ids + from * kContextIds, (size_t) T * kContextIds * 4);
    int n_given = 0;
    for (int t = 0; t < T; ++t) {
        const int32_t o = r.over ? r.over[from + t] : -1;
        h_over[t] = o >= 0 ? n_given : -1;
        if (o >= 0) std::memcpy(h_given + (size_t) n_given++ * kWidth, r.overrides + (size_t) o * kWidth, kWidth * 4);
    }
    check(cudaMemcpyAsync(ids, h_ids, (size_t) T * kContextIds * 4, cudaMemcpyHostToDevice, stream), "copy");
    check(cudaMemcpyAsync(over, h_over, (size_t) T * 4, cudaMemcpyHostToDevice, stream), "copy");
    if (n_given)
        check(cudaMemcpyAsync(given, h_given, (size_t) n_given * kWidth * 4, cudaMemcpyHostToDevice, stream), "copy");

    constexpr int64_t slot = (int64_t) kChunk * kWidth;
    embed_rows(ids, over, audio0, audio1, text, given, eps, bank, T, stream);
    int entries = 0;   // the bank's; the running sum is in the slot after them
    const auto mixed = [&](int q) {
        attnres_mix(bank, slot, entries, bank + entries * slot, queries + (size_t) q * kWidth, eps, x, T, stream);
    };
    for (int i = 0; i < n_layers; ++i) {
        Layer& l = layers[(size_t) i];
        mixed(2 * i);
        wg::norm_pack(x, l.attn_norm, eps, kWidth, T, act, normed, stream);
        const bool starts = i % kBlockLayers == 0;
        if (starts) ++entries;
        float* sum = bank + entries * slot;
        const wg::Epilogue e = starts ? wg::Epilogue::Store : wg::Epilogue::Add;
        if (l.attention) attention(l, T, sum, e);
        else recurrent(l, T, sum, e);
        mixed(2 * i + 1);
        wg::norm_pack(x, l.ffn_norm, eps, kWidth, T, act, normed, stream);
        feed_forward(l, i, T, sum);
    }
    if (out) {
        mixed(2 * n_layers);
        const int64_t wide_head = which == Head::Text ? n_text : n_logits;
        for (int t = every_row ? 0 : T - 1; t < T; t += kHeadRows) {
            const int n = std::min(T - t, kHeadRows);
            wg::norm_pack(x + (size_t) t * kWidth, out_norm, eps, kWidth, n, act, nullptr, stream);
            product(which == Head::Text ? text_head : head, wide_head, kWidth, act, logits, n);
            softcap(logits, cap, n * wide_head, stream);
            check(cudaMemcpyAsync(h_logits, logits, (size_t) n * wide_head * 4, cudaMemcpyDeviceToHost, stream), "copy");
            check(cudaStreamSynchronize(stream), "forward");
            std::memcpy(out + (every_row ? (from + t) * wide_head : 0), h_logits, (size_t) n * wide_head * 4);
        }
    }
    check(cudaStreamSynchronize(stream), "forward");
}

Backbone::Backbone() = default;
Backbone::~Backbone() = default;

bool Backbone::load(const core::ModelFile& file, const BackboneOptions& o, std::string& err) {
    p_ = std::make_unique<Impl>();
    try {
        p_->load(file, o);
        reset();
    } catch (const std::exception& e) {
        err = e.what();
        p_.reset();
        return false;
    }
    return true;
}

int64_t Backbone::width() const { return kWidth; }
int64_t Backbone::logits() const { return p_->n_logits; }
int64_t Backbone::text_logits() const { return p_->n_text; }
int64_t Backbone::position(int lane) const { return p_->pos.at((size_t) lane); }
int64_t Backbone::context() const { return p_->share; }
int64_t Backbone::cache_rows() const { return p_->context; }
int64_t Backbone::experts_on_card() const { return p_->experts.on_card(); }
uint64_t Backbone::host_bytes() const { return p_->experts.host_bytes(); }

void Backbone::reset(int lanes) {
    Impl& m = *p_;
    if (lanes < 1 || lanes > m.lanes) throw std::invalid_argument("zonos3: more sequences than the load made room for");
    m.pos.assign((size_t) lanes, 0);
    m.share = m.context / lanes;
    for (Layer& l : m.layers)
        for (int i = 0; !l.attention && i < lanes; ++i)
            check(cudaMemsetAsync(l.state[(size_t) i], 0, kStateFloats * 4, m.stream), "reset");
}

bool Backbone::forward(const RowBatch& rows, float* logits, std::string& err, bool every_row, Head head) {
    Impl& m = *p_;
    if (rows.lane < 0 || (size_t) rows.lane >= m.pos.size()) {
        err = "rows of a sequence that was not started";
        return false;
    }
    m.lane = rows.lane;
    int64_t& pos = m.pos[(size_t) m.lane];
    if (rows.T < 1 || rows.T > m.share - pos) {
        err = "the rows do not fit in the model's " + std::to_string(m.share) + " rows of context";
        return false;
    }
    for (int64_t t = 0; rows.over && t < rows.T; ++t)
        if (rows.over[t] >= rows.n_overrides) {
            err = "a row names an embedding that was not given";
            return false;
        }
    for (int64_t at = 0; at < rows.T; at += kChunk) {
        const int T = (int) std::min<int64_t>(rows.T - at, kChunk);
        m.chunk(rows, at, T, every_row || at + T == rows.T ? logits : nullptr, every_row, head);
        pos += T;
    }
    return true;
}

std::vector<uint32_t> Backbone::expert_counts() const {
    std::vector<uint32_t> n;
    if (!p_->tally) return n;
    n.resize((size_t) (p_->n_layers - 1) * kExperts);
    check(cudaMemcpy(n.data(), p_->tally, n.size() * 4, cudaMemcpyDeviceToHost), "copy");
    return n;
}

}  // namespace basalt::models::zonos3
