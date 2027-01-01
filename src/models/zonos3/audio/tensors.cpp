// src/models/zonos3/audio/tensors.cpp - see tensors.hpp.
#include "tensors.hpp"

#include <cstring>
#include <stdexcept>

namespace basalt::models::zonos3::audio {

namespace {

using Json = program::grammar::JsonValue;

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

Tensor from_directory(const TensorInfo& t, const uint8_t* data, uint64_t room) {
    Tensor out;
    out.name = t.name;
    switch (t.type) {
    case 0: out.type = Stored::F32; break;
    case 1: out.type = Stored::F16; break;
    case 8: out.type = Stored::Q8_0; break;
    case 30: out.type = Stored::BF16; break;
    default: throw std::runtime_error(t.name + ": type " + t.type_name() + " is not supported here");
    }
    const uint64_t bytes = tensor_payload_bytes(t);
    require(bytes != 0 && bytes <= room, t.name + ": past the end of the file");
    out.shape.assign(t.shape.rbegin(), t.shape.rend());
    out.data = data;
    return out;
}

Tensor from_header(const std::string& name, const Json& d, Bytes data) {
    const Json *type = d.get("dtype"), *shape = d.get("shape"), *at = d.get("data_offsets");
    require(type && shape && at && at->items.size() == 2, name + ": a bad entry");
    Tensor t;
    t.name = name;
    uint64_t bytes = 0;
    if (type->s == "F64") t.type = Stored::F64, bytes = 8;
    else if (type->s == "F32") t.type = Stored::F32, bytes = 4;
    else if (type->s == "F16") t.type = Stored::F16, bytes = 2;
    else if (type->s == "BF16") t.type = Stored::BF16, bytes = 2;
    require(bytes != 0, name + ": type " + type->s + " is not supported here");
    for (const Json& v : shape->items) {
        int64_t n = 0;
        require(v.parse_int64(n) && n > 0 && bytes <= data.size / (uint64_t) n, name + ": a bad shape");
        bytes *= (uint64_t) n;
        t.shape.push_back(n);
    }
    int64_t lo = 0, hi = 0;
    require(at->items[0].parse_int64(lo) && at->items[1].parse_int64(hi) && lo >= 0 && hi >= lo && (uint64_t) hi <= data.size &&
                (uint64_t) (hi - lo) == bytes, name + ": a bad place in the file");
    t.data = data.data + lo;
    return t;
}

}  // namespace

std::vector<float> values(const Tensor& t, size_t count) {
    size_t n = 1;
    for (int64_t d : t.shape) n *= (size_t) d;
    require((t.type == Stored::F32 || t.type == Stored::BF16) && n == count,
            t.name + ": expected " + std::to_string(count) + " F32 or BF16 values");
    std::vector<float> out(count);
    if (t.type == Stored::F32) std::memcpy(out.data(), t.data, count * sizeof(float));
    else
        for (size_t i = 0; i < count; ++i) {
            uint16_t half;
            std::memcpy(&half, t.data + 2 * i, 2);
            const uint32_t bits = (uint32_t) half << 16;
            std::memcpy(&out[i], &bits, 4);
        }
    return out;
}

const Tensor& Tensors::at(const std::string& name) const {
    const auto it = by_name_.find(name);
    require(it != by_name_.end(), "no tensor " + name);
    return it->second;
}

double Keys::num(const std::string& key) const {
    const auto it = values.find(prefix + key);
    require(it != values.end() && it->second.is_num(), "no number " + prefix + key);
    return it->second.num();
}

std::vector<int> Keys::ints(const std::string& key) const {
    const auto it = values.find(prefix + key);
    require(it != values.end() && it->second.type == MetaType::ARRAY, "no list " + prefix + key);
    std::vector<int> out;
    for (const MetaValue& v : it->second.items) out.push_back((int) v.num());
    return out;
}

Tensors read_safetensors(Bytes section, Json& metadata) {
    uint64_t n = 0;
    require(section.size > 8, "too short for a safetensors file");
    std::memcpy(&n, section.data, 8);
    require(n >= 2 && n <= section.size - 8, "a bad safetensors header");
    Json header;
    std::string err;
    require(program::grammar::JsonReader::parse(std::string((const char*) section.data + 8, (size_t) n), header, err), err);
    const Bytes data{section.data + 8 + n, section.size - 8 - (size_t) n};
    Tensors out;
    for (const auto& [name, d] : header.members) {
        if (name == "__metadata__") metadata = d;
        else out.add(from_header(name, d, data));
    }
    return out;
}

Tensors read_gguf(Bytes section, Keys& keys) {
    Cursor c(section.data, section.size);
    require(c.read<uint32_t>() == 0x46554747u && c.read<uint32_t>() == 3, "not a GGUF v3 section");
    const uint64_t tensors = c.read<uint64_t>(), values = c.read<uint64_t>();
    for (uint64_t i = 0; i < values; ++i) {
        std::string key = c.str();
        const auto type = (MetaType) c.read<uint32_t>();
        keys.values[std::move(key)] = read_value(c, type);
    }
    std::vector<TensorInfo> infos;
    for (uint64_t i = 0; i < tensors; ++i) {
        TensorInfo t;
        t.name = c.str();
        const uint32_t dims = c.read<uint32_t>();
        require(dims >= 1 && dims <= 4, t.name + ": a bad shape");
        for (uint32_t d = 0; d < dims; ++d) t.shape.push_back(c.read<uint64_t>());
        t.type = c.read<uint32_t>();
        t.offset = c.read<uint64_t>();
        infos.push_back(std::move(t));
    }
    uint64_t align = 32;
    if (const auto it = keys.values.find("general.alignment"); it != keys.values.end() && it->second.u) align = it->second.u;
    const uint64_t start = (c.pos() + align - 1) / align * align;
    Tensors out;
    for (const TensorInfo& t : infos) {
        require(start <= section.size && t.offset <= section.size - start, t.name + ": past the end of the file");
        out.add(from_directory(t, section.data + start + t.offset, section.size - start - t.offset));
    }
    return out;
}

Tensors pick_gguf(const GgufFile& file, const std::string& prefix) {
    Tensors out;
    for (const TensorInfo& t : file.tensors()) {
        if (t.name.rfind(prefix, 0) != 0) continue;
        const uint64_t at = file.data_start() + t.offset;
        require(at <= file.file_size(), t.name + ": past the end of the file");
        out.add(from_directory(t, file.tensor_data(t), file.file_size() - at));
    }
    return out;
}

}  // namespace basalt::models::zonos3::audio
