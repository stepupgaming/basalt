// src/program/serve/audio_ear.cu - Qwen3-Omni's ear on the GPU: the streamed audio encoder and thinker layers 0..4.
// See audio_ear.hpp. Values are rounded to BF16 where the PyTorch model (BF16 weights and
// activations) rounds them, so the states are the ones the adapter expects.
#include "audio_ear.hpp"
#include "audio_kernels.hpp"

#include "basalt/platform/file.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <numeric>
#include <regex>

namespace basalt::program::audio {
namespace {

// encoder
constexpr int kD = 1280, kHeads = 20, kDh = 64, kFF = 5120, kLayers = 32, kOut = 2048, kMel = 128, kCh = 480;
constexpr int kChunk = 100, kRowsPerChunk = 13, kWinChunks = 8, kHop = 32, kHold = 2;
constexpr int kMaxN = 1040;                  // encoder rows per pass (10 windows of 104)
constexpr int kFFT = 400, kStep = 160, kBins = 201;
constexpr int kFeat = kCh * 16;
// thinker
constexpr int kH = 2048, kQH = 32, kKVH = 4, kHD = 128, kTL = 5, kExp = 128, kTop = 8, kEF = 768;
constexpr int kQ = kQH * kHD, kKV = kKVH * kHD;
constexpr int kMaxPos = 4096, kMaxT = 1024;  // K/V cells; tokens per thinker pass
constexpr int kPrefix = 15;                  // PREFIX + <|audio_start|>
constexpr int kStreamFrames = 32000;         // a stream's longest utterance (320 s; the thinker's cache holds ~313 s)
constexpr int kPushFrames = 4000;            // frames one push may add (40 s)
constexpr float kEps = 1e-6f, kTheta = 1000000.0f;

int out_len(int L) { return ((((L + 1) / 2) + 1) / 2 + 1) / 2; }
int nrows(int L) { return (L / kChunk) * kRowsPerChunk + (L % kChunk ? out_len(L % kChunk) : 0); }

// ---------------------------------------------------------------- mel
__global__ void k_frames(const float* wav, const float* win, float* fr, int F) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) F * kFFT) return;
    const int f = (int) (i / kFFT), n = (int) (i % kFFT);
    fr[i] = wav[(size_t) f * kStep + n] * win[n];
}
__global__ void k_power(const float* spec, float* pw, int F) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) F * kBins) return;
    const size_t f = i / kBins, k = i % kBins;
    const float re = spec[f * 2 * kBins + k], im = spec[f * 2 * kBins + kBins + k];
    pw[i] = re * re + im * im;
}
__global__ void k_log10(float* m, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) m[i] = log10f(fmaxf(m[i], 1e-10f));
}
__global__ void k_floor(float* m, size_t n, float lo) {   // Whisper: max(v, max - 8), (v + 4) / 4, read in bf16
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) m[i] = rb((fmaxf(m[i], lo) + 4.0f) * 0.25f);
}
__global__ void k_floor2(const float* raw, float* m, size_t n, float lo) {   // the same, raw log10 kept (streaming)
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) m[i] = rb((fmaxf(raw[i], lo) + 4.0f) * 0.25f);
}

// ---------------------------------------------------------------- encoder
__global__ void k_conv1(const float* mel, int t0, int len, const bf16* w, const bf16* b, bf16* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 64 * 50 * kCh) return;
    const int oc = i % kCh, ow = (i / kCh) % 50, oh = i / (kCh * 50);
    float a = bf(b[oc]);
    for (int kh = 0; kh < 3; ++kh)
        for (int kw = 0; kw < 3; ++kw) {
            const int ih = 2 * oh - 1 + kh, iw = 2 * ow - 1 + kw;
            if (ih < 0 || ih >= kMel || iw < 0 || iw >= len) continue;
            a += bf(w[oc * 9 + kh * 3 + kw]) * mel[(size_t) (t0 + iw) * kMel + ih];
        }
    out[i] = __float2bfloat16(gelu(rb(a)));
}
__global__ void k_im2col(const bf16* in, int IH, int IW, int OH, int OW, bf16* col) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) OH * OW * kCh * 9) return;
    const int c = (int) (i % (kCh * 9)), p = (int) (i / (kCh * 9));
    const int ic = c / 9, kh = (c % 9) / 3, kw = c % 3, oh = p / OW, ow = p % OW;
    const int ih = 2 * oh - 1 + kh, iw = 2 * ow - 1 + kw;
    col[i] = (ih >= 0 && ih < IH && iw >= 0 && iw < IW) ? in[((size_t) ih * IW + iw) * kCh + ic] : __float2bfloat16(0.0f);
}
__global__ void k_feat(const bf16* c3, int keep, bf16* feat) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= keep * kFeat) return;
    const int t = i / kFeat, j = i % kFeat, ch = j / 16, f = j % 16;
    feat[i] = c3[((size_t) f * 13 + t) * kCh + ch];
}
// conv_out's rows (bf16) plus the sinusoid of the row's place in its chunk
__global__ void k_addpos(float* x, const int* pos, int n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) n * kD) return;
    const int r = (int) (i / kD), c = (int) (i % kD), j = c % (kD / 2);
    const float inc = logf(10000.0f) / (float) (kD / 2 - 1);
    const float t = (float) pos[r] * expf(-inc * (float) j);
    x[i] = rb(rb(x[i]) + rb(c < kD / 2 ? sinf(t) : cosf(t)));
}
__global__ void k_bias_round(float* y, const bf16* b, size_t n, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = rb(y[i] + bf(b[i % cols]));
}
// one warp per (row, head): the keys of the row's window segment (at most 104 rows), both directions
__global__ void k_attn_seg(const float* q, const float* k, const float* v, const int* seg0, const int* segn, bf16* out) {
    const int r = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    const int lo = seg0[r], nk = segn[r];
    __shared__ float sc[128];
    __shared__ float qs[kDh];
    qs[lane] = q[(size_t) r * kD + h * kDh + lane];
    qs[lane + 32] = q[(size_t) r * kD + h * kDh + lane + 32];
    __syncwarp();
    float mx = -1e30f;
    for (int j = lane; j < nk; j += 32) {
        const float* kk = k + (size_t) (lo + j) * kD + h * kDh;
        float s = 0;
        for (int d = 0; d < kDh; ++d) s += qs[d] * kk[d];
        s *= 0.125f;
        sc[j] = s;
        mx = fmaxf(mx, s);
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
    float sum = 0;
    for (int j = lane; j < nk; j += 32) {
        const float e = __expf(sc[j] - mx);
        sc[j] = e;
        sum += e;
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
    __syncwarp();
    float o0 = 0, o1 = 0;
    for (int j = 0; j < nk; ++j) {
        const float* vv = v + (size_t) (lo + j) * kD + h * kDh;
        o0 += sc[j] * vv[lane];
        o1 += sc[j] * vv[lane + 32];
    }
    out[(size_t) r * kD + h * kDh + lane] = __float2bfloat16(o0 / sum);
    out[(size_t) r * kD + h * kDh + lane + 32] = __float2bfloat16(o1 / sum);
}
__global__ void k_bias_residual(float* x, const float* y, const bf16* b, size_t n, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = rb(x[i] + rb(y[i] + bf(b[i % cols])));
}

// ---------------------------------------------------------------- thinker
// RMS norm: one block per row; y = w * bf16(x / rms)
__global__ void k_rmsnorm(const float* x, const bf16* w, bf16* y, int cols) {
    const float* r = x + (size_t) blockIdx.x * cols;
    __shared__ float red[32];
    float s = 0;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) s += r[i] * r[i];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        s = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : 0;
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
        if (threadIdx.x == 0) red[0] = s;
    }
    __syncthreads();
    const float rs = rsqrtf(red[0] / cols + kEps);
    for (int i = threadIdx.x; i < cols; i += blockDim.x)
        y[(size_t) blockIdx.x * cols + i] = __float2bfloat16(bf(w[i]) * rb(r[i] * rs));
}
// per (row, head) of q (heads 0..31) and k (32..35): bf16 projection, head RMS norm, RoPE (rotate-half);
// q to qo, k and v (bf16) into the layer's cache at the row's position. 128 threads, one per dimension.
__global__ void k_qk(const float* q, const float* k, const float* v, const bf16* qn, const bf16* kn, const float* inv, int64_t p0,
                     float* qo, bf16* kc, bf16* vc) {
    const int r = blockIdx.x, hh = blockIdx.y, d = threadIdx.x;
    const bool isq = hh < kQH;
    const int h = isq ? hh : hh - kQH;
    const float val = rb(isq ? q[(size_t) r * kQ + h * kHD + d] : k[(size_t) r * kKV + h * kHD + d]);
    __shared__ float red[4];
    __shared__ float nv[kHD];
    float s = val * val;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
    if ((d & 31) == 0) red[d >> 5] = s;
    __syncthreads();
    const float rs = rsqrtf((red[0] + red[1] + red[2] + red[3]) / kHD + kEps);
    nv[d] = rb(bf((isq ? qn : kn)[d]) * rb(val * rs));
    __syncthreads();
    const int64_t pos = p0 + r;
    const float ang = (float) pos * inv[d % (kHD / 2)];
    const float c = rb(cosf(ang)), sn = rb(sinf(ang));
    const float rot = d < kHD / 2 ? -nv[d + kHD / 2] : nv[d - kHD / 2];
    const float o = rb(rb(nv[d] * c) + rb(rot * sn));
    if (isq) {
        qo[(size_t) r * kQ + h * kHD + d] = o;
    } else {
        kc[(size_t) pos * kKV + h * kHD + d] = __float2bfloat16(o);
        vc[(size_t) pos * kKV + h * kHD + d] = __float2bfloat16(v[(size_t) r * kKV + h * kHD + d]);
    }
}
// causal attention: one warp per (row, q head), keys 0..pos from the cache; scores in dynamic shared memory
__global__ void k_attn_causal(const float* q, const bf16* kc, const bf16* vc, int64_t p0, bf16* out) {
    extern __shared__ float sm[];
    float* qs = sm;
    float* sc = sm + kHD;
    const int r = blockIdx.x, h = blockIdx.y, lane = threadIdx.x, g = h / (kQH / kKVH);
    const int nk = (int) (p0 + r + 1);
    for (int d = lane; d < kHD; d += 32) qs[d] = q[(size_t) r * kQ + h * kHD + d];
    __syncwarp();
    const float scale = 0.08838834764831845f;   // 1 / sqrt(128)
    float mx = -1e30f;
    for (int j = lane; j < nk; j += 32) {
        const __nv_bfloat162* kk = (const __nv_bfloat162*) (kc + (size_t) j * kKV + g * kHD);
        float s = 0;
        for (int d = 0; d < kHD / 2; ++d) {
            const float2 f = __bfloat1622float2(kk[d]);
            s += qs[2 * d] * f.x + qs[2 * d + 1] * f.y;
        }
        s *= scale;
        sc[j] = s;
        mx = fmaxf(mx, s);
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
    float sum = 0;
    for (int j = lane; j < nk; j += 32) {
        const float e = __expf(sc[j] - mx);
        sc[j] = e;
        sum += e;
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
    __syncwarp();
    float acc[4] = {0, 0, 0, 0};
    for (int j = 0; j < nk; ++j) {
        const bf16* vv = vc + (size_t) j * kKV + g * kHD;
        const float p = sc[j];
        for (int t = 0; t < 4; ++t) acc[t] += p * bf(vv[lane + 32 * t]);
    }
    for (int t = 0; t < 4; ++t) out[(size_t) r * kQ + h * kHD + lane + 32 * t] = __float2bfloat16(acc[t] / sum);
}
__global__ void k_residual(float* x, const float* y, size_t n) {   // bf16 residual stream
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = rb(x[i] + rb(y[i]));
}
__global__ void k_gather(const bf16* h, const int* tok, int m, bf16* xe) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) m * kH) return;
    xe[i] = h[(size_t) tok[i / kH] * kH + i % kH];
}
__global__ void k_dequant(const uint8_t* q, const float* s, int cols, size_t n, bf16* w) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    __nv_fp8_e4m3 v;
    v.__x = q[i];
    w[i] = __float2bfloat16((float) v * s[i / cols]);
}
__global__ void k_swiglu(const float* gu, int m, bf16* a) {   // gu [m][2 kEF]: gate then up
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) m * kEF) return;
    const size_t r = i / kEF, c = i % kEF;
    const float g = rb(gu[r * 2 * kEF + c]), u = rb(gu[r * 2 * kEF + kEF + c]);
    a[i] = __float2bfloat16(rb(rb(g / (1.0f + __expf(-g))) * u));
}
__global__ void k_scatter(const float* y, const int* tok, const float* wt, int m, float* acc) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) m * kH) return;
    const size_t r = i / kH, c = i % kH;
    float* a = acc + (size_t) tok[r] * kH + c;
    *a = rb(*a + rb(rb(y[i]) * wt[r]));
}

struct EncLayer {
    const bf16 *ln1_w, *ln1_b, *q_w, *q_b, *k_w, *k_b, *v_w, *v_b, *o_w, *o_b, *ln2_w, *ln2_b, *fc1_w, *fc1_b, *fc2_w, *fc2_b;
};
struct ThLayer {
    const bf16 *in_norm, *post_norm, *q_norm, *k_norm, *q, *k, *v, *o, *router;
    const uint8_t *gu, *dn;
    const float *gu_s, *dn_s;
    bf16 *kc[2], *vc[2];   // K/V caches [kMaxPos][kKV]: a clip's, the stream's
};

}  // namespace

struct Ear::Impl {
    cudaStream_t s = nullptr;
    cublasHandle_t blas = nullptr;
    void* wdev = nullptr;
    size_t wbytes = 0, abytes = 0;
    struct T { const void* p; std::string dtype; uint64_t bytes; };
    std::map<std::string, T> t;
    std::vector<void*> owned;
    // encoder
    const bf16 *c1_w, *c1_b, *c2_w, *c2_b, *c3_w, *c3_b, *co_w, *lnp_w, *lnp_b, *p1_w, *p1_b, *p2_w, *p2_b;
    EncLayer L[kLayers];
    float *win, *basis, *fb;
    bf16 *c1, *col, *c2, *c3, *feat, *h, *att, *ffh;
    float *g, *x, *q, *k, *v, *y, *ff;
    int *seg0, *segn, *posi;
    float *wav = nullptr, *frames = nullptr, *spec = nullptr, *pw = nullptr, *mel = nullptr;
    bf16* cache = nullptr;   // full chunks' conv features [chunks][13][kFeat]
    int cap_frames = 0, cap_chunks = 0;
    std::vector<uint8_t> cache_ok;
    // thinker
    const bf16* emb;
    ThLayer TL[kTL];
    float *inv, *tx, *tq, *tk, *tv, *to, *tlog, *tacc, *tgu, *ty, *twt;
    bf16 *th, *tatt, *txe, *tact, *wgu, *wdn;
    int* ttok;
    std::vector<uint16_t> as_state;

    ~Impl() {
        if (blas) cublasDestroy(blas);
        if (s) cudaStreamDestroy(s);
        for (void* p : owned) cudaFree(p);
        for (void* p : {(void*) wav, (void*) frames, (void*) spec, (void*) pw, (void*) mel, (void*) cache}) cudaFree(p);
    }
    template <class U> bool alloc(U*& p, size_t n) {
        if (cudaMalloc((void**) &p, n * sizeof(U)) != cudaSuccess) return false;
        owned.push_back(p);
        abytes += n * sizeof(U);
        return true;
    }
    bool gemm(const bf16* W, const bf16* X, float* Y, int n, int out, int in) {
        const float one = 1, zero = 0;
        return cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, out, n, in, &one, W, CUDA_R_16BF, in, X, CUDA_R_16BF, in, &zero, Y,
                            CUDA_R_32F, out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
    }
    bool sgemm(const float* W, const float* X, float* Y, int n, int out, int in) {
        const float one = 1, zero = 0;
        return cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, out, n, in, &one, W, in, X, in, &zero, Y, out) == CUBLAS_STATUS_SUCCESS;
    }
    template <class U> const U* need(const std::string& name, const char* dtype, std::string& err) {
        auto it = t.find(name);
        if (it == t.end() || it->second.dtype != dtype) {
            if (err.empty()) err = "audio ear: no " + std::string(dtype) + " tensor " + name;
            return nullptr;
        }
        return (const U*) it->second.p;
    }
    bool thinker(const float* xin, int n, int64_t p0, float* xout_host, int cache);
    bool encode_pass(const std::vector<std::array<int, 4>>& wins, std::vector<float>& rows, const float* melp, bf16* cachep,
                     std::vector<uint8_t>& okv);
    bool mel_new(const float* w, int F, float* out);   // log10 mel of F frames of the padded samples w (device out)
    // streaming (stream_begin / stream_push)
    struct Stream {
        std::vector<float> pcm;
        int frames = 0, have = 0, next_t = kHop;
        float mx = -1e30f;
        int64_t pos = kPrefix;
        bool started = false, ended = true;
        std::vector<uint8_t> ok;
    } st;
    float *s_raw = nullptr, *s_mel = nullptr, *sw = nullptr, *sfr = nullptr, *ssp = nullptr, *spw = nullptr;
    bf16* s_cache = nullptr;
};

Ear::Ear() : p_(std::make_unique<Impl>()) {}
Ear::~Ear() = default;
size_t Ear::device_bytes() const { return p_->wbytes + p_->abytes; }

bool Ear::init(const core::FileRange& file, std::string& err) {
    Impl& P = *p_;
    const uint64_t size = file.size();
    uint64_t hlen = 0;
    std::string hdr;
    bool ok = size > 8 && core::read_range_at(file, 0, &hlen, 8, err) && hlen < (64u << 20) && 8 + hlen < size;
    if (ok) {
        hdr.resize(hlen);
        ok = core::read_range_at(file, 8, hdr.data(), hlen, err);
    }
    if (!ok) { err = "audio ear: cannot read " + file.path; return false; }
    P.wbytes = (size_t) (size - 8 - hlen);
    if (cudaStreamCreateWithFlags(&P.s, cudaStreamNonBlocking) != cudaSuccess || cublasCreate(&P.blas) != CUBLAS_STATUS_SUCCESS ||
        cublasSetStream(P.blas, P.s) != CUBLAS_STATUS_SUCCESS || cudaMalloc(&P.wdev, P.wbytes) != cudaSuccess) {
        err = "audio ear: not enough free VRAM for its weights";
        return false;
    }
    P.owned.push_back(P.wdev);
    const int fd = platform::open_fd_utf8(file.path);
    std::vector<char> buf(64u << 20);
    for (size_t done = 0; ok && done < P.wbytes;) {
        const size_t n = std::min(buf.size(), P.wbytes - done);
        ok = platform::pread_all(fd, buf.data(), n, file.offset + 8 + hlen + done) &&
             cudaMemcpy((char*) P.wdev + done, buf.data(), n, cudaMemcpyHostToDevice) == cudaSuccess;
        done += n;
    }
    if (fd >= 0) platform::close_fd(fd);
    if (!ok) { err = "audio ear: reading the weights failed"; return false; }
    static const std::regex re(R"re("([^"]+)"\s*:\s*\{\s*"dtype"\s*:\s*"([A-Z0-9_]+)"\s*,\s*"shape"\s*:\s*\[[0-9,\s]*\]\s*,\s*"data_offsets"\s*:\s*\[\s*([0-9]+)\s*,\s*([0-9]+)\s*\]\s*\})re");
    for (auto it = std::sregex_iterator(hdr.begin(), hdr.end(), re); it != std::sregex_iterator(); ++it)
        if (const uint64_t lo = std::stoull((*it)[3]), hi = std::stoull((*it)[4]); lo <= hi && hi <= P.wbytes)
            P.t[(*it)[1]] = {(const char*) P.wdev + lo, (*it)[2], hi - lo};
    err.clear();
    auto B = [&](const std::string& n) { return P.need<bf16>(n, "BF16", err); };
    P.c1_w = B("enc.conv2d1.weight"); P.c1_b = B("enc.conv2d1.bias");
    P.c2_w = B("enc.conv2d2.weight"); P.c2_b = B("enc.conv2d2.bias");
    P.c3_w = B("enc.conv2d3.weight"); P.c3_b = B("enc.conv2d3.bias");
    P.co_w = B("enc.conv_out.weight");
    P.lnp_w = B("enc.ln_post.weight"); P.lnp_b = B("enc.ln_post.bias");
    P.p1_w = B("enc.proj1.weight"); P.p1_b = B("enc.proj1.bias");
    P.p2_w = B("enc.proj2.weight"); P.p2_b = B("enc.proj2.bias");
    for (int i = 0; i < kLayers; ++i) {
        const std::string p = "enc.layers." + std::to_string(i) + ".";
        EncLayer& l = P.L[i];
        l.ln1_w = B(p + "self_attn_layer_norm.weight"); l.ln1_b = B(p + "self_attn_layer_norm.bias");
        l.q_w = B(p + "self_attn.q_proj.weight"); l.q_b = B(p + "self_attn.q_proj.bias");
        l.k_w = B(p + "self_attn.k_proj.weight"); l.k_b = B(p + "self_attn.k_proj.bias");
        l.v_w = B(p + "self_attn.v_proj.weight"); l.v_b = B(p + "self_attn.v_proj.bias");
        l.o_w = B(p + "self_attn.out_proj.weight"); l.o_b = B(p + "self_attn.out_proj.bias");
        l.ln2_w = B(p + "final_layer_norm.weight"); l.ln2_b = B(p + "final_layer_norm.bias");
        l.fc1_w = B(p + "fc1.weight"); l.fc1_b = B(p + "fc1.bias");
        l.fc2_w = B(p + "fc2.weight"); l.fc2_b = B(p + "fc2.bias");
    }
    P.emb = B("emb");
    for (int i = 0; i < kTL; ++i) {
        const std::string p = "l" + std::to_string(i) + ".";
        ThLayer& l = P.TL[i];
        l.in_norm = B(p + "in_norm"); l.post_norm = B(p + "post_norm"); l.q_norm = B(p + "q_norm"); l.k_norm = B(p + "k_norm");
        l.q = B(p + "q"); l.k = B(p + "k"); l.v = B(p + "v"); l.o = B(p + "o"); l.router = B(p + "router");
        l.gu = P.need<uint8_t>(p + "gu", "F8_E4M3", err); l.dn = P.need<uint8_t>(p + "dn", "F8_E4M3", err);
        l.gu_s = P.need<float>(p + "gu_s", "F32", err); l.dn_s = P.need<float>(p + "dn_s", "F32", err);
    }
    if (!err.empty()) return false;
    // the mel front end's tables: periodic Hann window, DFT basis (cos rows then sin rows), Slaney filterbank [128][201]
    std::vector<float> win(kFFT), basis((size_t) 2 * kBins * kFFT), fb((size_t) kMel * kBins, 0.0f);
    const double pi = 3.14159265358979323846;
    for (int n = 0; n < kFFT; ++n) win[n] = (float) (0.5 - 0.5 * std::cos(2 * pi * n / kFFT));
    for (int k = 0; k < kBins; ++k)
        for (int n = 0; n < kFFT; ++n) {
            const double a = 2 * pi * (double) ((int64_t) k * n % kFFT) / kFFT;
            basis[(size_t) k * kFFT + n] = (float) std::cos(a);
            basis[(size_t) (kBins + k) * kFFT + n] = (float) -std::sin(a);
        }
    {
        const double f_sp = 200.0 / 3.0, min_log_hz = 1000.0, min_log_mel = min_log_hz / f_sp, logstep = std::log(6.4) / 27.0;
        auto hz_to_mel = [&](double hz) { return hz >= min_log_hz ? min_log_mel + std::log(hz / min_log_hz) / logstep : hz / f_sp; };
        std::vector<double> fp(kMel + 2);
        const double m0 = hz_to_mel(0.0), m1 = hz_to_mel(8000.0);
        for (int i = 0; i < kMel + 2; ++i) {
            const double m = m0 + (m1 - m0) * i / (kMel + 1);
            fp[i] = m >= min_log_mel ? min_log_hz * std::exp(logstep * (m - min_log_mel)) : f_sp * m;
        }
        for (int k = 0; k < kBins; ++k) {
            const double fr = 8000.0 * k / (kBins - 1);
            for (int m = 0; m < kMel; ++m) {
                const double down = -(fp[m] - fr) / (fp[m + 1] - fp[m]), up = (fp[m + 2] - fr) / (fp[m + 2] - fp[m + 1]);
                fb[(size_t) m * kBins + k] = (float) (std::max(0.0, std::min(down, up)) * 2.0 / (fp[m + 2] - fp[m]));
            }
        }
    }
    std::vector<float> inv(kHD / 2);
    for (int i = 0; i < kHD / 2; ++i) inv[i] = (float) (1.0 / std::pow((double) kTheta, (double) (2 * i) / kHD));
    const size_t kvc = (size_t) kMaxPos * kKV;
    ok = P.alloc(P.win, kFFT) && P.alloc(P.basis, basis.size()) && P.alloc(P.fb, fb.size()) && P.alloc(P.c1, (size_t) 64 * 50 * kCh) &&
         P.alloc(P.col, (size_t) 32 * 25 * kCh * 9) && P.alloc(P.c2, (size_t) 32 * 25 * kCh) && P.alloc(P.c3, (size_t) 16 * 13 * kCh) &&
         P.alloc(P.g, (size_t) 32 * 25 * kCh) && P.alloc(P.feat, (size_t) kMaxN * kFeat) && P.alloc(P.h, (size_t) kMaxN * kD) &&
         P.alloc(P.att, (size_t) kMaxN * kD) && P.alloc(P.ffh, (size_t) kMaxN * kFF) && P.alloc(P.x, (size_t) kMaxN * kD) &&
         P.alloc(P.q, (size_t) kMaxN * kD) && P.alloc(P.k, (size_t) kMaxN * kD) && P.alloc(P.v, (size_t) kMaxN * kD) &&
         P.alloc(P.y, (size_t) kMaxN * kOut) && P.alloc(P.ff, (size_t) kMaxN * kFF) && P.alloc(P.seg0, kMaxN) &&
         P.alloc(P.segn, kMaxN) && P.alloc(P.posi, kMaxN) &&
         P.alloc(P.inv, kHD / 2) && P.alloc(P.tx, (size_t) kMaxT * kH) && P.alloc(P.tq, (size_t) kMaxT * kQ) &&
         P.alloc(P.tk, (size_t) kMaxT * kKV) && P.alloc(P.tv, (size_t) kMaxT * kKV) && P.alloc(P.to, (size_t) kMaxT * kH) &&
         P.alloc(P.tlog, (size_t) kMaxT * kExp) && P.alloc(P.tacc, (size_t) kMaxT * kH) && P.alloc(P.tgu, (size_t) kMaxT * 2 * kEF) &&
         P.alloc(P.ty, (size_t) kMaxT * kH) && P.alloc(P.twt, (size_t) kMaxT * kTop) && P.alloc(P.th, (size_t) kMaxT * kH) &&
         P.alloc(P.tatt, (size_t) kMaxT * kQ) && P.alloc(P.txe, (size_t) kMaxT * kH) && P.alloc(P.tact, (size_t) kMaxT * kEF) &&
         P.alloc(P.wgu, (size_t) 2 * kEF * kH) && P.alloc(P.wdn, (size_t) kH * kEF) && P.alloc(P.ttok, (size_t) kMaxT * kTop);
    for (int i = 0; i < kTL && ok; ++i)
        for (int c = 0; c < 2 && ok; ++c) ok = P.alloc(P.TL[i].kc[c], kvc) && P.alloc(P.TL[i].vc[c], kvc);
    ok = ok && P.alloc(P.s_raw, (size_t) kStreamFrames * kMel) && P.alloc(P.s_mel, (size_t) kStreamFrames * kMel) &&
         P.alloc(P.s_cache, (size_t) (kStreamFrames / kChunk) * kRowsPerChunk * kFeat) && P.alloc(P.sw, (size_t) kPushFrames * kStep + kFFT) &&
         P.alloc(P.sfr, (size_t) kPushFrames * kFFT) && P.alloc(P.ssp, (size_t) kPushFrames * 2 * kBins) && P.alloc(P.spw, (size_t) kPushFrames * kBins);
    if (!ok || cudaMemcpy(P.win, win.data(), win.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(P.basis, basis.data(), basis.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(P.fb, fb.data(), fb.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(P.inv, inv.data(), inv.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "audio ear: out of device memory";
        return false;
    }
    // the fixed prompt up to <|audio_start|>: its K/V stay in the cache, its last state is the span's first row
    std::vector<uint16_t> e16((size_t) kPrefix * kH);
    std::vector<float> xin((size_t) kPrefix * kH), xo((size_t) kPrefix * kH);
    if (cudaMemcpy(e16.data(), P.emb, e16.size() * 2, cudaMemcpyDeviceToHost) != cudaSuccess) { err = "audio ear: device copy failed"; return false; }
    for (size_t i = 0; i < xin.size(); ++i) { const uint32_t u = (uint32_t) e16[i] << 16; std::memcpy(&xin[i], &u, 4); }
    if (!P.thinker(xin.data(), kPrefix, 0, xo.data(), 0) || !P.thinker(xin.data(), kPrefix, 0, xo.data(), 1)) { err = "audio ear: the prompt's thinker pass failed"; return false; }
    P.as_state.resize(kH);
    for (int c = 0; c < kH; ++c) {
        uint32_t u;
        std::memcpy(&u, &xo[(size_t) (kPrefix - 1) * kH + c], 4);
        P.as_state[c] = (uint16_t) (u >> 16);   // already a bf16 value
    }
    return true;
}

// The thinker's layers 0..4 over n rows at positions p0.. (the cache holds 0..p0-1); the residual after layer 4 to xout.
bool Ear::Impl::thinker(const float* xin, int n, int64_t p0, float* xout, int cache) {
    if (n < 1 || n > kMaxT || p0 + n > kMaxPos) return false;
    bool ok = cudaMemcpyAsync(tx, xin, (size_t) n * kH * 4, cudaMemcpyHostToDevice, s) == cudaSuccess;
    const size_t nh = (size_t) n * kH;
    std::vector<float> lg((size_t) n * kExp);
    std::vector<int> cnt(kExp), off(kExp + 1), tok((size_t) n * kTop);
    std::vector<float> wt((size_t) n * kTop);
    std::vector<std::array<float, kTop>> rw(n);
    std::vector<std::array<int, kTop>> ri(n);
    for (int il = 0; il < kTL && ok; ++il) {
        const ThLayer& l = TL[il];
        k_rmsnorm<<<n, 256, 0, s>>>(tx, l.in_norm, th, kH);
        ok = gemm(l.q, th, tq, n, kQ, kH) && gemm(l.k, th, tk, n, kKV, kH) && gemm(l.v, th, tv, n, kKV, kH);
        k_qk<<<dim3(n, kQH + kKVH), kHD, 0, s>>>(tq, tk, tv, l.q_norm, l.k_norm, inv, p0, tq, l.kc[cache], l.vc[cache]);
        const int nk = (int) (p0 + n);
        k_attn_causal<<<dim3(n, kQH), 32, (size_t) (kHD + nk) * 4, s>>>(tq, l.kc[cache], l.vc[cache], p0, tatt);
        ok = ok && gemm(l.o, tatt, to, n, kH, kQ);
        k_residual<<<blocks_for(nh), 256, 0, s>>>(tx, to, nh);
        k_rmsnorm<<<n, 256, 0, s>>>(tx, l.post_norm, th, kH);
        ok = ok && gemm(l.router, th, tlog, n, kExp, kH) &&
             cudaMemcpyAsync(lg.data(), tlog, lg.size() * 4, cudaMemcpyDeviceToHost, s) == cudaSuccess && cudaStreamSynchronize(s) == cudaSuccess;
        if (!ok) break;
        // router: bf16 logits, softmax in fp32, top 8, renormalized, weights in bf16
        std::fill(cnt.begin(), cnt.end(), 0);
        for (int r = 0; r < n; ++r) {
            float pr[kExp], mx = -1e30f, sum = 0;
            for (int e = 0; e < kExp; ++e) {
                uint32_t u;
                std::memcpy(&u, &lg[(size_t) r * kExp + e], 4);
                u = (u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000u;
                std::memcpy(&pr[e], &u, 4);
                mx = std::max(mx, pr[e]);
            }
            for (int e = 0; e < kExp; ++e) { pr[e] = std::exp(pr[e] - mx); sum += pr[e]; }
            int idx[kExp];
            std::iota(idx, idx + kExp, 0);
            std::partial_sort(idx, idx + kTop, idx + kExp, [&](int a, int b) { return pr[a] > pr[b] || (pr[a] == pr[b] && a < b); });
            float ts = 0;
            for (int j = 0; j < kTop; ++j) ts += pr[idx[j]] / sum;
            for (int j = 0; j < kTop; ++j) {
                float w = pr[idx[j]] / sum / ts;
                uint32_t u;
                std::memcpy(&u, &w, 4);
                u = (u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000u;
                std::memcpy(&w, &u, 4);
                rw[r][j] = w;
                ri[r][j] = idx[j];
                ++cnt[idx[j]];
            }
        }
        off[0] = 0;
        for (int e = 0; e < kExp; ++e) off[e + 1] = off[e] + cnt[e];
        {
            std::vector<int> at(off.begin(), off.end() - 1);
            for (int r = 0; r < n; ++r)   // tokens in order within each expert, as PyTorch's index lists
                for (int j = 0; j < kTop; ++j) {
                    const int e = ri[r][j], k = at[e]++;
                    tok[k] = r;
                    wt[k] = rw[r][j];
                }
        }
        ok = cudaMemcpyAsync(ttok, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice, s) == cudaSuccess &&
             cudaMemcpyAsync(twt, wt.data(), wt.size() * 4, cudaMemcpyHostToDevice, s) == cudaSuccess &&
             cudaMemsetAsync(tacc, 0, nh * 4, s) == cudaSuccess;
        for (int e = 0; e < kExp && ok; ++e) {
            const int m = cnt[e];
            if (m == 0) continue;
            const int* et = ttok + off[e];
            k_gather<<<blocks_for((size_t) m * kH), 256, 0, s>>>(th, et, m, txe);
            const size_t ngu = (size_t) 2 * kEF * kH, ndn = (size_t) kH * kEF;
            k_dequant<<<blocks_for(ngu), 256, 0, s>>>(l.gu + (size_t) e * ngu, l.gu_s + (size_t) e * 2 * kEF, kH, ngu, wgu);
            ok = gemm(wgu, txe, tgu, m, 2 * kEF, kH);
            k_swiglu<<<blocks_for((size_t) m * kEF), 256, 0, s>>>(tgu, m, tact);
            k_dequant<<<blocks_for(ndn), 256, 0, s>>>(l.dn + (size_t) e * ndn, l.dn_s + (size_t) e * kH, kEF, ndn, wdn);
            ok = ok && gemm(wdn, tact, ty, m, kH, kEF);
            k_scatter<<<blocks_for((size_t) m * kH), 256, 0, s>>>(ty, et, twt + off[e], m, tacc);
        }
        k_residual<<<blocks_for(nh), 256, 0, s>>>(tx, tacc, nh);
    }
    ok = ok && cudaMemcpyAsync(xout, tx, nh * 4, cudaMemcpyDeviceToHost, s) == cudaSuccess && cudaStreamSynchronize(s) == cudaSuccess &&
         cudaGetLastError() == cudaSuccess;
    return ok;
}

bool Ear::states(const float* rows, int n, std::vector<uint16_t>& out, std::string& err) {
    Impl& P = *p_;
    if (kPrefix + n + 1 > kMaxPos) { err = "audio ear: the audio passes the thinker's 4096 positions"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    out.assign((size_t) (n + 2) * kH, 0);
    std::copy(P.as_state.begin(), P.as_state.end(), out.begin());
    std::vector<float> xo((size_t) kMaxT * kH);
    auto put = [&](int row, int m) {
        for (size_t i = 0; i < (size_t) m * kH; ++i) {
            uint32_t u;
            std::memcpy(&u, &xo[i], 4);
            out[(size_t) row * kH + i] = (uint16_t) (u >> 16);
        }
    };
    for (int a = 0; a < n; a += kMaxT) {
        const int m = std::min(kMaxT, n - a);
        if (!P.thinker(rows + (size_t) a * kH, m, kPrefix + a, xo.data(), 0)) { err = "audio ear: a thinker pass failed"; return false; }
        put(1 + a, m);
    }
    std::vector<float> ae(kH);
    {
        std::vector<uint16_t> e16(kH);
        if (cudaMemcpy(e16.data(), P.emb + (size_t) kPrefix * kH, kH * 2, cudaMemcpyDeviceToHost) != cudaSuccess) { err = "audio ear: device copy failed"; return false; }
        for (int c = 0; c < kH; ++c) { const uint32_t u = (uint32_t) e16[c] << 16; std::memcpy(&ae[c], &u, 4); }
    }
    if (!P.thinker(ae.data(), 1, kPrefix + n, xo.data(), 0)) { err = "audio ear: the thinker pass at <|audio_end|> failed"; return false; }
    put(n + 1, 1);
    thinker_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

// One encoder pass over windows {first frame, last frame (excl.), keep from, keep to} (row indices within the window);
// the kept rows go to `rows` in order.
bool Ear::Impl::encode_pass(const std::vector<std::array<int, 4>>& wins, std::vector<float>& rows, const float* melp, bf16* cachep,
                                std::vector<uint8_t>& okv) {
    const int ncache = (int) okv.size();
    std::vector<int> s0, sn, pos;
    int n = 0;
    bool ok = true;
    for (const auto& w : wins) {
        const int a = w[0], t = w[1], start = n;
        for (int c = a / kChunk; c * kChunk < t && ok; ++c) {
            const int len = std::min(kChunk, t - c * kChunk), keep = out_len(len);
            bf16* dst = feat + (size_t) n * kFeat;
            if (len == kChunk && c < ncache && okv[c]) {
                ok = cudaMemcpyAsync(dst, cachep + (size_t) c * kRowsPerChunk * kFeat, (size_t) keep * kFeat * 2, cudaMemcpyDeviceToDevice, s) == cudaSuccess;
            } else {
                k_conv1<<<blocks_for((size_t) 64 * 50 * kCh), 256, 0, s>>>(melp, c * kChunk, len, c1_w, c1_b, c1);
                k_im2col<<<blocks_for((size_t) 32 * 25 * kCh * 9), 256, 0, s>>>(c1, 64, 50, 32, 25, col);
                ok = gemm(c2_w, col, g, 32 * 25, kCh, kCh * 9);
                k_bias_gelu<<<blocks_for((size_t) 32 * 25 * kCh), 256, 0, s>>>(g, c2_b, c2, (size_t) 32 * 25 * kCh, kCh);
                k_im2col<<<blocks_for((size_t) 16 * 13 * kCh * 9), 256, 0, s>>>(c2, 32, 25, 16, 13, col);
                ok = ok && gemm(c3_w, col, g, 16 * 13, kCh, kCh * 9);
                k_bias_gelu<<<blocks_for((size_t) 16 * 13 * kCh), 256, 0, s>>>(g, c3_b, c3, (size_t) 16 * 13 * kCh, kCh);
                k_feat<<<blocks_for((size_t) keep * kFeat), 256, 0, s>>>(c3, keep, dst);
                if (len == kChunk && c < ncache) {
                    ok = ok && cudaMemcpyAsync(cachep + (size_t) c * kRowsPerChunk * kFeat, dst, (size_t) keep * kFeat * 2, cudaMemcpyDeviceToDevice, s) == cudaSuccess;
                    okv[c] = 1;
                }
            }
            for (int j = 0; j < keep; ++j) pos.push_back(j);
            n += keep;
        }
        for (int j = start; j < n; ++j) { s0.push_back(start); sn.push_back(n - start); }
    }
    if (n > kMaxN) return false;
    ok = ok && cudaMemcpyAsync(seg0, s0.data(), n * 4, cudaMemcpyHostToDevice, s) == cudaSuccess &&
         cudaMemcpyAsync(segn, sn.data(), n * 4, cudaMemcpyHostToDevice, s) == cudaSuccess &&
         cudaMemcpyAsync(posi, pos.data(), n * 4, cudaMemcpyHostToDevice, s) == cudaSuccess;
    ok = ok && gemm(co_w, feat, x, n, kD, kFeat);
    k_addpos<<<blocks_for((size_t) n * kD), 256, 0, s>>>(x, posi, n);
    const size_t nd = (size_t) n * kD, nf = (size_t) n * kFF;
    for (int i = 0; i < kLayers && ok; ++i) {
        const EncLayer& l = L[i];
        k_layernorm<<<n, 256, 0, s>>>(x, l.ln1_w, l.ln1_b, h, kD);
        ok = gemm(l.q_w, h, q, n, kD, kD) && gemm(l.k_w, h, k, n, kD, kD) && gemm(l.v_w, h, v, n, kD, kD);
        k_bias_round<<<blocks_for(nd), 256, 0, s>>>(q, l.q_b, nd, kD);
        k_bias_round<<<blocks_for(nd), 256, 0, s>>>(k, l.k_b, nd, kD);
        k_bias_round<<<blocks_for(nd), 256, 0, s>>>(v, l.v_b, nd, kD);
        k_attn_seg<<<dim3(n, kHeads), 32, 0, s>>>(q, k, v, seg0, segn, att);
        ok = ok && gemm(l.o_w, att, q, n, kD, kD);
        k_bias_residual<<<blocks_for(nd), 256, 0, s>>>(x, q, l.o_b, nd, kD);
        k_layernorm<<<n, 256, 0, s>>>(x, l.ln2_w, l.ln2_b, h, kD);
        ok = ok && gemm(l.fc1_w, h, ff, n, kFF, kD);
        k_bias_gelu<<<blocks_for(nf), 256, 0, s>>>(ff, l.fc1_b, ffh, nf, kFF);
        ok = ok && gemm(l.fc2_w, ffh, q, n, kD, kFF);
        k_bias_residual<<<blocks_for(nd), 256, 0, s>>>(x, q, l.fc2_b, nd, kD);
    }
    k_layernorm<<<n, 256, 0, s>>>(x, lnp_w, lnp_b, h, kD);
    ok = ok && gemm(p1_w, h, q, n, kD, kD);
    k_bias_gelu<<<blocks_for(nd), 256, 0, s>>>(q, p1_b, att, nd, kD);
    ok = ok && gemm(p2_w, att, y, n, kOut, kD);
    k_bias_round<<<blocks_for((size_t) n * kOut), 256, 0, s>>>(y, p2_b, (size_t) n * kOut, kOut);
    std::vector<float> out((size_t) n * kOut);
    ok = ok && cudaMemcpyAsync(out.data(), y, out.size() * 4, cudaMemcpyDeviceToHost, s) == cudaSuccess && cudaStreamSynchronize(s) == cudaSuccess;
    if (!ok) return false;
    int at = 0;
    for (const auto& w : wins) {
        const int wn = nrows(w[1] - w[0]);
        rows.insert(rows.end(), out.begin() + (size_t) (at + w[2]) * kOut, out.begin() + (size_t) (at + w[3]) * kOut);
        at += wn;
    }
    return true;
}

bool Ear::encode(const std::vector<float>& wav16k, std::vector<float>& rows, std::vector<int>& per_second, std::string& err) {
    Impl& P = *p_;
    rows.clear();
    per_second.clear();
    const auto t0 = std::chrono::steady_clock::now();
    const int N = (int) wav16k.size(), F = N / kStep;   // centered STFT, the last frame dropped
    if (N <= kFFT / 2 || F < 1) { err = "audio ear: the clip is too short"; return false; }
    // reflect-pad by n_fft / 2 on both sides
    std::vector<float> w((size_t) N + kFFT);
    for (int i = 0; i < N + kFFT; ++i) {
        int j = i - kFFT / 2;
        if (j < 0) j = -j;
        if (j >= N) j = 2 * N - 2 - j;
        w[i] = wav16k[(size_t) j];
    }
    if (F > P.cap_frames) {
        for (float** p : {&P.wav, &P.frames, &P.spec, &P.pw, &P.mel}) { cudaFree(*p); *p = nullptr; }
        cudaFree(P.cache);
        P.cache = nullptr;
        const int c = F + 1024;
        if (cudaMalloc(&P.wav, ((size_t) c * kStep + kFFT) * 4) != cudaSuccess || cudaMalloc(&P.frames, (size_t) c * kFFT * 4) != cudaSuccess ||
            cudaMalloc(&P.spec, (size_t) c * 2 * kBins * 4) != cudaSuccess || cudaMalloc(&P.pw, (size_t) c * kBins * 4) != cudaSuccess ||
            cudaMalloc(&P.mel, (size_t) c * kMel * 4) != cudaSuccess ||
            cudaMalloc(&P.cache, (size_t) (c / kChunk + 1) * kRowsPerChunk * kFeat * 2) != cudaSuccess) {
            err = "audio ear: out of device memory for the clip";
            P.cap_frames = 0;
            return false;
        }
        P.cap_frames = c;
    }
    P.cap_chunks = F / kChunk;
    P.cache_ok.assign((size_t) P.cap_chunks, 0);
    cudaStream_t s = P.s;
    bool ok = cudaMemcpyAsync(P.wav, w.data(), w.size() * 4, cudaMemcpyHostToDevice, s) == cudaSuccess;
    k_frames<<<blocks_for((size_t) F * kFFT), 256, 0, s>>>(P.wav, P.win, P.frames, F);
    ok = ok && P.sgemm(P.basis, P.frames, P.spec, F, 2 * kBins, kFFT);
    k_power<<<blocks_for((size_t) F * kBins), 256, 0, s>>>(P.spec, P.pw, F);
    ok = ok && P.sgemm(P.fb, P.pw, P.mel, F, kMel, kBins);
    const size_t nm = (size_t) F * kMel;
    k_log10<<<blocks_for(nm), 256, 0, s>>>(P.mel, nm);
    std::vector<float> m(nm);
    ok = ok && cudaMemcpyAsync(m.data(), P.mel, nm * 4, cudaMemcpyDeviceToHost, s) == cudaSuccess && cudaStreamSynchronize(s) == cudaSuccess;
    if (!ok) { err = "audio ear: the mel front end failed"; return false; }
    k_floor<<<blocks_for(nm), 256, 0, s>>>(P.mel, nm, *std::max_element(m.begin(), m.end()) - 8.0f);
    // the stream's windows: at t = 32, 64, ... frames (and the clip's end) the <= 8 s from a second boundary
    std::vector<int> ts;
    for (int t = kHop; t < F; t += kHop) ts.push_back(t);
    ts.push_back(F);
    std::vector<std::array<int, 4>> pass;
    int have = 0, pass_rows = 0;
    for (size_t i = 0; i < ts.size() && ok; ++i) {
        const int t = ts[i], a = std::max(0, (t + kChunk - 1) / kChunk - kWinChunks) * kChunk;
        const int base = a / kChunk * kRowsPerChunk, wn = nrows(t - a), hold = t == F ? 0 : kHold;
        const int lo = std::max(base, have) - base, hi = wn - hold;
        if (hi <= lo) continue;
        if (pass_rows + wn > kMaxN) {
            ok = P.encode_pass(pass, rows, P.mel, P.cache, P.cache_ok);
            pass.clear();
            pass_rows = 0;
        }
        pass.push_back({a, t, lo, hi});
        pass_rows += wn;
        have = base + hi;
    }
    if (ok && !pass.empty()) ok = P.encode_pass(pass, rows, P.mel, P.cache, P.cache_ok);
    if (!ok || cudaGetLastError() != cudaSuccess) { err = "audio ear: an encoder step failed"; return false; }
    if ((int) (rows.size() / kOut) != nrows(F)) { err = "audio ear: the stream kept the wrong number of rows"; return false; }
    for (int c = 0; c * kChunk < F; ++c) per_second.push_back(out_len(std::min(kChunk, F - c * kChunk)));
    enc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool Ear::Impl::mel_new(const float* w, int F, float* out) {
    bool ok = cudaMemcpyAsync(sw, w, ((size_t) (F - 1) * kStep + kFFT) * 4, cudaMemcpyHostToDevice, s) == cudaSuccess;
    k_frames<<<blocks_for((size_t) F * kFFT), 256, 0, s>>>(sw, win, sfr, F);
    ok = ok && sgemm(basis, sfr, ssp, F, 2 * kBins, kFFT);
    k_power<<<blocks_for((size_t) F * kBins), 256, 0, s>>>(ssp, spw, F);
    ok = ok && sgemm(fb, spw, out, F, kMel, kBins);
    k_log10<<<blocks_for((size_t) F * kMel), 256, 0, s>>>(out, (size_t) F * kMel);
    return ok;
}

bool Ear::stream_begin(std::string& err) {
    Impl& P = *p_;
    P.st = Impl::Stream{};
    P.st.ended = false;
    P.st.ok.assign(kStreamFrames / kChunk, 0);
    (void) err;
    return true;
}

// Encoder steps at every 32 frames, each the <= 8 s from a second boundary, rows kept to 2 before its end (all at the
// last step). The mel's floor is the loudest frame so far less 8.
bool Ear::stream_push(const float* pcm, size_t n, bool last, std::vector<uint16_t>& out, std::string& err) {
    Impl& P = *p_;
    Impl::Stream& S = P.st;
    out.clear();
    if (S.ended) { err = "audio ear: no stream"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    S.pcm.insert(S.pcm.end(), pcm, pcm + n);
    const int N = (int) S.pcm.size();
    int fe = N / kStep;   // frames this push can finish (the last one needs n_fft / 2 samples past its centre)
    if (!last) fe = N >= kFFT / 2 ? std::min(fe, (N - kFFT / 2) / kStep + 1) : 0;
    if (fe > kStreamFrames) { err = "audio ear: the utterance passes 320 s"; return false; }
    bool ok = true;
    for (int f0 = S.frames; f0 < fe && ok; f0 += kPushFrames) {
        const int F = std::min(kPushFrames, fe - f0);
        std::vector<float> w((size_t) (F - 1) * kStep + kFFT);
        for (size_t k = 0; k < w.size(); ++k) {
            int j = f0 * kStep + (int) k - kFFT / 2;
            if (j < 0) j = -j;
            if (j >= N) j = 2 * N - 2 - j;
            w[k] = S.pcm[(size_t) std::max(0, j)];
        }
        float* dst = P.s_raw + (size_t) f0 * kMel;
        std::vector<float> m((size_t) F * kMel);
        ok = P.mel_new(w.data(), F, dst) && cudaMemcpyAsync(m.data(), dst, m.size() * 4, cudaMemcpyDeviceToHost, P.s) == cudaSuccess &&
             cudaStreamSynchronize(P.s) == cudaSuccess;
        if (ok) S.mx = std::max(S.mx, *std::max_element(m.begin(), m.end()));
    }
    if (!ok) { err = "audio ear: the mel front end failed"; return false; }
    S.frames = std::max(S.frames, fe);
    std::vector<int> ts;
    for (; S.next_t <= fe && (S.next_t < fe || !last); S.next_t += kHop) ts.push_back(S.next_t);
    if (last && fe > 0) ts.push_back(fe);
    std::vector<float> rows;
    std::vector<std::array<int, 4>> pass;
    int pass_rows = 0;
    const auto flush = [&] {
        if (pass.empty()) return true;
        const int lo = pass.front()[0], hi = pass.back()[1];   // floor the frames the pass reads
        k_floor2<<<blocks_for((size_t) (hi - lo) * kMel), 256, 0, P.s>>>(P.s_raw + (size_t) lo * kMel, P.s_mel + (size_t) lo * kMel,
                                                                        (size_t) (hi - lo) * kMel, S.mx - 8.0f);
        const bool r = P.encode_pass(pass, rows, P.s_mel, P.s_cache, S.ok);
        pass.clear();
        pass_rows = 0;
        return r;
    };
    for (int t : ts) {
        const int a = std::max(0, (t + kChunk - 1) / kChunk - kWinChunks) * kChunk;
        const int base = a / kChunk * kRowsPerChunk, wn = nrows(t - a), hold = last && t == fe ? 0 : kHold;
        const int lo = std::max(base, S.have) - base, hi = wn - hold;
        if (hi <= lo) continue;
        if (pass_rows + wn > kMaxN && !flush()) { err = "audio ear: an encoder step failed"; return false; }
        pass.push_back({a, t, lo, hi});
        pass_rows += wn;
        S.have = base + hi;
    }
    if (!flush() || cudaGetLastError() != cudaSuccess) { err = "audio ear: an encoder step failed"; return false; }
    enc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const auto t1 = std::chrono::steady_clock::now();
    const int m = (int) (rows.size() / kOut);
    if (S.pos + m + 1 > kMaxPos) { err = "audio ear: the utterance passes the thinker's 4096 positions"; return false; }
    const auto put = [&](const std::vector<float>& x, int k) {
        for (size_t i = 0; i < (size_t) k * kH; ++i) {
            uint32_t u;
            std::memcpy(&u, &x[i], 4);
            out.push_back((uint16_t) (u >> 16));
        }
    };
    if (!S.started) {
        out.insert(out.end(), P.as_state.begin(), P.as_state.end());
        S.started = true;
    }
    std::vector<float> xo((size_t) kMaxT * kH);
    for (int a = 0; a < m; a += kMaxT) {
        const int k = std::min(kMaxT, m - a);
        if (!P.thinker(rows.data() + (size_t) a * kH, k, S.pos, xo.data(), 1)) { err = "audio ear: a thinker pass failed"; return false; }
        S.pos += k;
        put(xo, k);
    }
    if (last) {
        std::vector<uint16_t> e16(kH);
        std::vector<float> ae(kH);
        if (cudaMemcpy(e16.data(), P.emb + (size_t) kPrefix * kH, kH * 2, cudaMemcpyDeviceToHost) != cudaSuccess) { err = "audio ear: device copy failed"; return false; }
        for (int c = 0; c < kH; ++c) { const uint32_t u = (uint32_t) e16[c] << 16; std::memcpy(&ae[c], &u, 4); }
        if (!P.thinker(ae.data(), 1, S.pos, xo.data(), 1)) { err = "audio ear: the thinker pass at <|audio_end|> failed"; return false; }
        put(xo, 1);
        S.ended = true;
    }
    thinker_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    return true;
}

// A flush on a copy of the stream's state. The thinker's cache past the restored position is written over by the next
// push; chunks the peek cached (from mirrored samples at the end) are marked not done again, so they are encoded anew.
bool Ear::stream_peek(std::vector<uint16_t>& out, std::string& err) {
    Impl& P = *p_;
    if (P.st.ended) { err = "audio ear: no stream"; return false; }
    const Impl::Stream keep = P.st;
    const bool ok = stream_push(nullptr, 0, true, out, err);
    P.st = keep;
    return ok;
}

}  // namespace basalt::program::audio
