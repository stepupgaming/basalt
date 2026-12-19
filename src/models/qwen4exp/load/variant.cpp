// src/models/qwen4exp/load/variant.cpp - see variant.hpp.
#include "variant.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/core/variant_hook.hpp"
#include "basalt/core/weights.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <iterator>
#include <cstring>
#include <fstream>
#include <sstream>
#include <vector>

namespace basalt::models::qwen4exp::variant {
namespace {

struct Piece {
    void* dev = nullptr;
    uint64_t bytes = 0, at = 0;   ///< `at`: its place in each host copy of the small tensors
};

struct State {
    uint8_t* block = nullptr;
    uint64_t bytes = 0;
    uint8_t* host[2] = {nullptr, nullptr};        ///< the block as the pack has it, and as the variant has it
    std::vector<Piece> pieces;
    uint8_t* small[2] = {nullptr, nullptr};
    uint64_t small_bytes = 0;
    int current = 0;
    bool captured = false;
    std::vector<std::pair<uint64_t, uint64_t>> placed;   ///< (at, bytes) of every tensor the variant file fills
};

State& state() {
    static State s;
    return s;
}

bool select(int which, std::string& err) {
    State& s = state();
    if (which != 0 && which != 1) { err = "variant: 0 (the pack's weights) or 1"; return false; }
    if (which == s.current) return true;
    const auto t0 = std::chrono::steady_clock::now();
    cudaError_t e = cudaDeviceSynchronize();
    if (e == cudaSuccess && !s.captured) {
        // the stock copy is what the card holds now, byte for byte: the pack's bytes may be rearranged by the load, and
        // the block may hold bytes no tensor in the plan owns. Report how far the pack's own bytes differ from it.
        std::vector<uint8_t> dev(s.bytes);
        e = cudaMemcpy(dev.data(), s.block, s.bytes, cudaMemcpyDeviceToHost);
        std::vector<uint8_t> sm(s.small_bytes);
        for (const Piece& p : s.pieces)
            if (e == cudaSuccess) e = cudaMemcpy(sm.data() + p.at, p.dev, p.bytes, cudaMemcpyDeviceToHost);
        if (e == cudaSuccess) {
            uint64_t in_placed = 0, gaps = 0, gap_bytes = 0;
            std::vector<uint8_t> mask(s.bytes, 0);
            for (const auto& [at, n] : s.placed) std::memset(mask.data() + at, 1, n);
            for (uint64_t i = 0; i < s.bytes; ++i) {
                if (dev[i] != s.host[0][i]) (mask[i] ? in_placed : gaps)++;
                if (!mask[i]) { ++gap_bytes; s.host[1][i] = dev[i]; }
            }
            uint64_t small_diff = 0;
            for (uint64_t i = 0; i < s.small_bytes; ++i) small_diff += sm[i] != s.small[0][i];
            basalt::log::info("basalt serve", "variant check: block %llu bytes differ from the pack inside tensors, %llu in "
                              "%llu bytes outside them; small tensors %llu bytes differ", (unsigned long long) in_placed,
                              (unsigned long long) gaps, (unsigned long long) gap_bytes, (unsigned long long) small_diff);
            std::memcpy(s.host[0], dev.data(), s.bytes);
            std::memcpy(s.small[0], sm.data(), s.small_bytes);
            s.captured = true;
        }
    }
    if (e == cudaSuccess) e = cudaMemcpy(s.block, s.host[which], s.bytes, cudaMemcpyHostToDevice);
    for (const Piece& p : s.pieces)
        if (e == cudaSuccess) e = cudaMemcpy(p.dev, s.small[which] + p.at, p.bytes, cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        err = std::string("variant: the copy failed: ") + cudaGetErrorString(e);
        return false;
    }
    s.current = which;
    basalt::log::info("basalt serve", "variant %d in place in %.0f ms", which,
                      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    return true;
}

int current() { return state().current; }

bool host_alloc(uint8_t*& p, uint64_t n, std::string& err) {
    if (cudaHostAlloc((void**) &p, n ? n : 1, cudaHostAllocDefault) != cudaSuccess) {
        err = "variant: no room for " + std::to_string(n >> 20) + " MiB of pinned RAM";
        return false;
    }
    std::memset(p, 0, n);
    return true;
}

/// The file name of a path, either slash, lower case (Windows names ignore case).
std::string file_key(const std::string& path) {
    const size_t cut = path.find_last_of("/\\");
    std::string name = cut == std::string::npos ? path : path.substr(cut + 1);
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    return name;
}

std::string trim(const std::string& s) {
    const size_t a = s.find_first_not_of(" \t\r\n\""), b = s.find_last_not_of(" \t\r\n\"");
    return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
}

}  // namespace

std::string pick_dir(const std::string& list, const std::string& pack_path, const std::string& joined_from, std::string& why) {
    const std::string want = file_key(pack_path), from_pack = file_key(joined_from);
    std::string seen;
    size_t from = 0;
    while (from <= list.size()) {
        const size_t to = std::min(list.find(';', from), list.size());
        const std::string dir = trim(list.substr(from, to - from));
        from = to + 1;
        if (dir.empty()) continue;
        std::ifstream f(dir + "/merge.json", std::ios::binary);
        if (!f) { seen += (seen.empty() ? "" : ", ") + dir + " (no merge.json)"; continue; }
        const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        basalt::core::Json j;
        std::string perr;
        const basalt::core::Json* pack = basalt::core::parse_json(text.data(), text.size(), j, perr) ? j.get("pack") : nullptr;
        const std::string made_for = pack != nullptr ? pack->s : std::string();
        if (!made_for.empty() && (file_key(made_for) == want || file_key(made_for) == from_pack)) return dir;
        seen += (seen.empty() ? "" : ", ") + dir + " (for " + (made_for.empty() ? std::string("no pack named") : file_key(made_for)) + ")";
    }
    why = "no folder in BASALT_VARIANT_DIR is made for " + want + ": " + (seen.empty() ? std::string("none given") : seen);
    return std::string();
}

bool prepare(const std::string& dir, const DenseI8& i8, const basalt::core::ModelFile& mf, const basalt::core::WeightTable& wt,
             uint8_t* block, uint64_t bytes, int64_t lb, int64_t le, bool outside, std::string& err) {
    State& s = state();
    const auto t0 = std::chrono::steady_clock::now();
    const basalt::core::FileRange pack_i8 = mf.range(i8.section());
    const basalt::core::FileRange var_i8{dir + "/dense_i8.bin", 0, 0};
    uint64_t var_size = 0;
    {
        std::ifstream f(var_i8.path, std::ios::binary | std::ios::ate);
        if (!f) { err = "variant: no " + var_i8.path; return false; }
        var_size = (uint64_t) f.tellg();
    }
    if (var_size != pack_i8.bytes) {
        err = "variant: " + var_i8.path + " is " + std::to_string(var_size) + " bytes, the pack's " + i8.section() + " " +
              std::to_string(pack_i8.bytes);
        return false;
    }
    if (!host_alloc(s.host[0], bytes, err) || !host_alloc(s.host[1], bytes, err)) return false;
    // each placed tensor's codes and scales, from the pack and from the variant, where place() put them in the block
    for (const DenseI8::Placed& p : i8.place_plan(lb, le, outside)) {
        const DenseI8::Tensor& t = *p.t;
        const uint64_t cb = t.in * t.out, sb = t.out * 4;
        if (p.at + t.codes_bytes() + sb > bytes) { err = "variant: " + t.name + " lies outside the block"; return false; }
        s.placed.emplace_back(p.at, t.codes_bytes() + sb);
        for (int v = 0; v < 2; ++v) {
            const basalt::core::FileRange& r = v == 0 ? pack_i8 : var_i8;
            uint8_t* h = s.host[v] + p.at;
            if (!basalt::core::read_range_at(r, t.offset, h, cb, err) ||
                !basalt::core::read_range_at(r, t.scales_offset, h + t.codes_bytes(), sb, err))
                return false;
        }
    }
    // the BF16 tensors the variant changes in the dense section (dense_changed.txt: name offset bytes)
    const basalt::core::FileRange pack_dense = mf.range("dense");
    const basalt::core::FileRange var_dense{dir + "/dense.bin", 0, 0};
    std::ifstream list(dir + "/dense_changed.txt");
    if (!list) { err = "variant: no " + dir + "/dense_changed.txt"; return false; }
    struct Want { std::string name; uint64_t off, n; };
    std::vector<Want> want;
    for (std::string line; std::getline(list, line);) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        Want w;
        if (!(ls >> w.name >> w.off >> w.n)) { err = "variant: dense_changed.txt: bad line: " + line; return false; }
        const basalt::core::WeightRef* ref = wt.find(w.name);
        if (ref == nullptr || ref->data == nullptr) { err = "variant: " + w.name + " is not in the weight table"; return false; }
        if (ref->bytes != w.n) {
            err = "variant: " + w.name + " is " + std::to_string(ref->bytes) + " bytes on the card, " + std::to_string(w.n) +
                  " in dense_changed.txt";
            return false;
        }
        s.pieces.push_back({const_cast<void*>(ref->data), w.n, s.small_bytes});
        s.small_bytes += w.n;
        want.push_back(std::move(w));
    }
    if (!host_alloc(s.small[0], s.small_bytes, err) || !host_alloc(s.small[1], s.small_bytes, err)) return false;
    for (size_t i = 0; i < want.size(); ++i) {
        if (!basalt::core::read_range_at(pack_dense, want[i].off, s.small[0] + s.pieces[i].at, want[i].n, err) ||
            !basalt::core::read_range_at(var_dense, want[i].off, s.small[1] + s.pieces[i].at, want[i].n, err))
            return false;
    }
    s.block = block;
    s.bytes = bytes;
    s.current = 0;
    basalt::core::variant_hook().select = &select;
    basalt::core::variant_hook().current = &current;
    basalt::log::info("basalt generate", "variant %s: %.0f MiB of int8 projections + %zu dense tensors kept twice in RAM, "
                      "in %.1f s", dir.c_str(), (double) bytes / 1048576.0, s.pieces.size(),
                      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return true;
}

}  // namespace basalt::models::qwen4exp::variant
