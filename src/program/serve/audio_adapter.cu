// src/program/serve/audio_adapter.cu - the audio adapter's load and pass. See audio_adapter.hpp.
#include "audio_adapter.hpp"
#include "audio_kernels.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace basalt::program::audio {
namespace {

constexpr int kIn = 2048;         // the ear's width
constexpr int kPassRows = 512;    // rows per pass
constexpr int32_t kMagic = 0x32444146;   // "FAD2"

struct Header { int32_t magic, in, out, hidden, layer; float cap; };

uint16_t to_bf16(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    u += 0x7fff + ((u >> 16) & 1);   // round to nearest even
    return (uint16_t) (u >> 16);
}
float from_bf16(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float v;
    std::memcpy(&v, &u, 4);
    return v;
}

__global__ void k_bf_to_f32(const bf16* x, float* y, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = bf(x[i]);
}
__global__ void k_adapter_out(const float* y, const bf16* b1, const bf16* b2, bf16* out, size_t n, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16(y[i] + bf(b1[i % cols]) + bf(b2[i % cols]));
}

}  // namespace

struct Adapter::Impl {
    cudaStream_t s = nullptr;
    cublasHandle_t blas = nullptr;
    Header h{};
    size_t bytes = 0;
    bf16 *lin_w, *lin_b, *norm_w, *norm_b, *up_w, *up_b, *down_w, *down_b, *xb, *xn, *ub, *yb;
    float *xf, *u, *y;
    std::vector<void*> owned;

    ~Impl() {
        if (blas) cublasDestroy(blas);
        if (s) cudaStreamDestroy(s);
        for (void* p : owned) cudaFree(p);
    }
    template <class T> bool alloc(T*& p, size_t n) {
        if (cudaMalloc((void**) &p, n * sizeof(T)) != cudaSuccess) return false;
        owned.push_back(p);
        bytes += n * sizeof(T);
        return true;
    }
    bool weight(bf16*& d, const core::FileRange& file, uint64_t& at, size_t n, std::string& err) {
        std::vector<float> v(n);
        if (!core::read_range_at(file, at, v.data(), n * 4, err)) return false;
        at += n * 4;
        std::vector<uint16_t> t(n);
        for (size_t i = 0; i < n; ++i) t[i] = to_bf16(v[i]);
        if (alloc(d, n) && cudaMemcpy(d, t.data(), n * 2, cudaMemcpyHostToDevice) == cudaSuccess) return true;
        err = "audio adapter: not enough free VRAM";
        return false;
    }
    bool gemm(const bf16* W, const bf16* X, float* Y, int n, int o, int i, float beta) {
        const float one = 1;
        return cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, o, n, i, &one, W, CUDA_R_16BF, i, X, CUDA_R_16BF, i, &beta, Y,
                            CUDA_R_32F, o, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
    }
};

Adapter::Adapter() : p_(std::make_unique<Impl>()) {}
Adapter::~Adapter() = default;
int Adapter::out() const { return p_->h.out; }
int Adapter::layer() const { return p_->h.layer; }
size_t Adapter::device_bytes() const { return p_->bytes; }

static bool read_header(const core::FileRange& file, Header& h, std::string& err) {
    if (!core::read_range_at(file, 0, &h, sizeof h, err)) return false;
    const uint64_t in = kIn, o = (uint64_t) std::max(h.out, 0), hid = (uint64_t) std::max(h.hidden, 0);
    if (h.magic != kMagic || h.in != kIn || h.out < 1 || h.out > 1 << 16 || h.hidden < 1 || h.hidden > 1 << 16 || h.layer < 0 ||
        file.size() != sizeof h + 4 * (o * in + o + 2 * in + hid * in + hid + o * hid + o)) {
        err = "audio adapter: " + file.path + " holds no adapter this engine reads";
        return false;
    }
    return true;
}

bool Adapter::shape(const core::FileRange& file, int& out, int& layer, std::string& err) {
    Header h;
    if (!read_header(file, h, err)) return false;
    out = h.out;
    layer = h.layer;
    return true;
}

bool Adapter::init(const core::FileRange& file, std::string& err) {
    Impl& P = *p_;
    Header& h = P.h;
    if (!read_header(file, h, err)) return false;
    const uint64_t in = kIn, o = (uint64_t) h.out, hid = (uint64_t) h.hidden;
    uint64_t at = sizeof h;
    const size_t r = kPassRows;
    if (!P.weight(P.lin_w, file, at, o * in, err) || !P.weight(P.lin_b, file, at, o, err) || !P.weight(P.norm_w, file, at, in, err) ||
        !P.weight(P.norm_b, file, at, in, err) || !P.weight(P.up_w, file, at, hid * in, err) || !P.weight(P.up_b, file, at, hid, err) ||
        !P.weight(P.down_w, file, at, o * hid, err) || !P.weight(P.down_b, file, at, o, err)) return false;
    if (cudaStreamCreateWithFlags(&P.s, cudaStreamNonBlocking) != cudaSuccess || cublasCreate(&P.blas) != CUBLAS_STATUS_SUCCESS ||
        cublasSetStream(P.blas, P.s) != CUBLAS_STATUS_SUCCESS || !P.alloc(P.xb, r * in) || !P.alloc(P.xn, r * in) ||
        !P.alloc(P.ub, r * hid) || !P.alloc(P.yb, r * o) || !P.alloc(P.xf, r * in) || !P.alloc(P.u, r * hid) || !P.alloc(P.y, r * o)) {
        err = "audio adapter: not enough free VRAM";
        return false;
    }
    return true;
}

bool Adapter::run(uint16_t* x, int n, uint16_t* y, std::string& err) {
    Impl& P = *p_;
    const int out = P.h.out, hidden = P.h.hidden;
    if (const float cap = P.h.cap; cap > 0)   // the limit on a row's norm the adapter was trained with
        for (int r = 0; r < n; ++r) {
            uint16_t* v = x + (size_t) r * kIn;
            double ss = 0;
            for (int c = 0; c < kIn; ++c) ss += (double) from_bf16(v[c]) * from_bf16(v[c]);
            const double norm = std::sqrt(ss);
            if (norm > cap)
                for (int c = 0; c < kIn; ++c) v[c] = to_bf16((float) (from_bf16(v[c]) * (cap / norm)));
        }
    for (int a = 0; a < n; a += kPassRows) {
        const int m = std::min(kPassRows, n - a);
        const size_t ni = (size_t) m * kIn, nh = (size_t) m * hidden, no = (size_t) m * out;
        bool ok = cudaMemcpyAsync(P.xb, x + (size_t) a * kIn, ni * 2, cudaMemcpyHostToDevice, P.s) == cudaSuccess;
        k_bf_to_f32<<<blocks_for(ni), 256, 0, P.s>>>(P.xb, P.xf, ni);
        k_layernorm<<<m, 256, 0, P.s>>>(P.xf, P.norm_w, P.norm_b, P.xn, kIn);
        ok = ok && P.gemm(P.up_w, P.xn, P.u, m, hidden, kIn, 0.0f);
        k_bias_gelu<<<blocks_for(nh), 256, 0, P.s>>>(P.u, P.up_b, P.ub, nh, hidden);
        ok = ok && P.gemm(P.lin_w, P.xb, P.y, m, out, kIn, 0.0f) && P.gemm(P.down_w, P.ub, P.y, m, out, hidden, 1.0f);
        k_adapter_out<<<blocks_for(no), 256, 0, P.s>>>(P.y, P.lin_b, P.down_b, P.yb, no, out);
        ok = ok && cudaMemcpyAsync(y + (size_t) a * out, P.yb, no * 2, cudaMemcpyDeviceToHost, P.s) == cudaSuccess &&
             cudaStreamSynchronize(P.s) == cudaSuccess && cudaGetLastError() == cudaSuccess;
        if (!ok) {
            err = "audio adapter: a device step failed";
            return false;
        }
    }
    return true;
}

}  // namespace basalt::program::audio
