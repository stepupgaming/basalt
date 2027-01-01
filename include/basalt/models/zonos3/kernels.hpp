// include/basalt/models/zonos3/kernels.hpp - the kernels only ZONOS 3 needs: its summed input embedding, block attention
// residuals, attention preparation and head gate, router, expert sum and softcap. Rows are FP32, [T][width], packed.
#pragma once

#include <cstdint>

namespace basalt::models::zonos3 {

constexpr int kWidth = 2560;
constexpr int kHeadDim = 128;
constexpr int kHeads = 32, kKvHeads = 4;
constexpr int kExperts = 256, kUsed = 8, kLatent = 640;
constexpr int kBlockLayers = 4;    ///< layers between two entries of the residual bank
constexpr int kMaxBank = 12;
constexpr int kContextIds = 3;     ///< ids a row's embedding sums: two audio codes, then the text token

/// out[t] = rms_norm(audio[0][ids[t][0]] + audio[1][ids[t][1]] + text[ids[t][2]]), or of overrides[over[t]] where
/// over[t] >= 0. The tables are BF16 [n][kWidth].
void embed_rows(const int32_t* ids, const int32_t* over, const uint16_t* audio0, const uint16_t* audio1, const uint16_t* text,
                const float* overrides, float eps, float* out, int T, void* stream);

/// out[t] = the sum of the bank's n entries (bank + i * stride, rows [T][kWidth]) and `partial`, weighted by the softmax
/// of <rms_norm(source), query>; n = 0 copies `partial`.
void attnres_mix(const float* bank, int64_t stride, int n, const float* partial, const float* query, float eps, float* out,
                 int T, void* stream);

/// The attention's q, k and v from raw [T][(kHeads + 2 kKvHeads) kHeadDim] (q | k | v): q and k RMS-normed (eps), q times
/// its head's scale, both rotated at positions pos0 + t (pairs of neighbours); q into q_out [T][kHeads][kHeadDim], k and v
/// as FP16 into the caches [cell][kKvHeads][kHeadDim].
void attn_prep(const float* raw, const float* q_scale, float eps, float theta, int64_t pos0, float* q_out, uint16_t* k_cache,
               uint16_t* v_cache, int T, void* stream);
/// y[t][h][c] *= sigmoid(gate[t][h]).
void head_gate(float* y, const float* gate, int T, void* stream);

/// Each row's kUsed experts with the largest logits[t][e] - bias[e] (the lower id first on a tie) and the softmax of their
/// logits without the bias.
void route(const float* logits, const float* bias, int32_t* ids, float* weights, int T, void* stream);
/// out[t] = sum_k weights[t][k] y[t * kUsed + k]  over rows of kLatent.
void expert_sum(const float* y, const float* weights, float* out, int T, void* stream);

/// y[i] = cap * tanh(y[i] / cap).
void softcap(float* y, float cap, int64_t n, void* stream);

}  // namespace basalt::models::zonos3
