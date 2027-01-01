// src/models/zonos3/audio/tensors.hpp - named tensors of a mapped safetensors or GGUF section.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "audio.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "program/grammar/json_value.hpp"

namespace basalt::models::zonos3::audio {

enum class Stored { F32, F16, BF16, Q8_0, F64 };

struct Tensor {
    std::string name;
    Stored type = Stored::F32;
    std::vector<int64_t> shape;   ///< row major: the last dimension varies fastest
    const uint8_t* data = nullptr;
};

/// The `count` values of an F32 or BF16 tensor; throws std::runtime_error, naming it, for any other.
std::vector<float> values(const Tensor& t, size_t count);

/// Throws std::runtime_error, naming the tensor, for one that is missing.
class Tensors {
public:
    const Tensor& at(const std::string& name) const;
    bool has(const std::string& name) const { return by_name_.count(name) != 0; }
    void add(Tensor t) { by_name_[t.name] = std::move(t); }

private:
    std::map<std::string, Tensor> by_name_;
};

/// The metadata of a GGUF section.
struct Keys {
    std::map<std::string, MetaValue> values;
    std::string prefix;
    double num(const std::string& key) const;
    std::vector<int> ints(const std::string& key) const;
    int count(const std::string& key) const { return (int) num(key); }
};

/// The readers throw std::runtime_error for a section that is not whole.
Tensors read_safetensors(Bytes section, program::grammar::JsonValue& metadata);
Tensors read_gguf(Bytes section, Keys& keys);
/// The tensors of an open file whose names start with `prefix`.
Tensors pick_gguf(const GgufFile& file, const std::string& prefix);

}  // namespace basalt::models::zonos3::audio
