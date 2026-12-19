// src/models/qwen4exp/load/variant.hpp - BASALT_VARIANT_DIR: a second copy of the int8 projections (dense_i8.bin) and
// of a few BF16 dense tensors (dense.bin + dense_changed.txt), byte for byte the pack's sections with a LoRA merged.
// Both versions wait in pinned RAM; a switch copies one over the same device memory, so every pointer and CUDA
// graph stays valid and no VRAM is added. One card only.
#pragma once

#include "dense_i8.hpp"

#include <cstdint>
#include <string>

namespace basalt::core {
class ModelFile;
class WeightTable;
}  // namespace basalt::core

namespace basalt::models::qwen4exp::variant {

/// BASALT_VARIANT_DIR may name several folders, separated by ';'. The one whose merge.json "pack" has the file name of
/// `pack_path` is the one for this pack, or that of `joined_from`, the pack a file with an ear was made from (empty for
/// none); empty when none is (`why` says so, for the log and for requests).
std::string pick_dir(const std::string& list, const std::string& pack_path, const std::string& joined_from, std::string& why);

bool prepare(const std::string& dir, const DenseI8& i8, const basalt::core::ModelFile& mf, const basalt::core::WeightTable& wt,
             uint8_t* block, uint64_t bytes, int64_t lb, int64_t le, bool outside, std::string& err);

}  // namespace basalt::models::qwen4exp::variant
