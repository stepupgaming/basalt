// tests/models/zonos3/audio/codec_encoder_parity.cpp - the codec's encoder on the real weights against the codes of a
// reference run in fp32 on the processor, with its time and the device memory it takes.
//
//   codec_encoder_parity <codec_encoder.safetensors> <teacher.safetensors> <folder> <clip>...
//
// The folder holds, for each clip, <clip>.f32 (mono at 44.1 kHz) and <clip>.codes ([frames][codebooks] of int32).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

#include "basalt/platform/mapped_file.hpp"
#include "models/zonos3/audio/audio.hpp"

using namespace basalt;
using namespace basalt::models::zonos3;

namespace {

// The reference must run in fp32, like this encoder.  In bf16, as Zyphra serves it, it agrees with its own fp32 run on
// 31 to 52 % of these codes: each is the nearest of 4096, and the later codebooks take up what the earlier ones left.
constexpr double FIRST_GATE = 0.99, ALL_GATE = 0.98;
constexpr double MOST_MEMORY = 1024;   // MiB: what the engine keeps free for its audio parts

template <class T>
std::vector<T> read(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot read " + path);
    std::vector<T> v((size_t) f.tellg() / sizeof(T));
    f.seekg(0);
    f.read((char*) v.data(), (std::streamsize) (v.size() * sizeof(T)));
    return v;
}

size_t free_memory() {
    size_t free = 0, total = 0;
    (void) cudaMemGetInfo(&free, &total);
    return free;
}

bool check_clip(CodecEncoder& encoder, const std::string& at) {
    const auto pcm = read<float>(at + ".f32");
    const auto want = read<int32_t>(at + ".codes");
    std::vector<int32_t> codes;
    int frames = 0;
    std::string err;
    const size_t before = free_memory();
    std::atomic<size_t> least = before;
    std::atomic<bool> done = false;
    std::thread poll([&] {
        while (!done) {
            least = std::min(least.load(), free_memory());
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    });
    const auto start = std::chrono::steady_clock::now();
    const bool ok = encoder.encode(pcm.data(), (int64_t) pcm.size(), codes, frames, err);
    const double time = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    done = true;
    poll.join();
    if (!ok || codes.size() != want.size() || !frames) {
        std::printf("FAIL %s: %s, %zu codes, %zu expected\n", at.c_str(), err.c_str(), codes.size(), want.size());
        return false;
    }
    const size_t books = codes.size() / (size_t) frames;
    const double memory = (double) (before - least) / 1048576;
    double all = 0, first = 0;
    std::printf("     same codes a codebook:");
    for (size_t b = 0; b < books; ++b) {
        int same = 0;
        for (size_t f = 0; f < (size_t) frames; ++f) same += codes[f * books + b] == want[f * books + b];
        if (!b) first = (double) same / frames;
        all += (double) same / frames / (double) books;
        std::printf(" %.3f", (double) same / frames);
    }
    const bool good = first >= FIRST_GATE && all >= ALL_GATE && memory <= MOST_MEMORY;
    std::printf("\n%s %s: %d frames, %.3f of the codes the same, %.2f s, %.0f MiB of the card\n", good ? "ok  " : "FAIL", at.c_str(), frames,
                all, time, memory);
    return good;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::printf("usage: %s <codec_encoder.safetensors> <teacher.safetensors> <folder> <clip>...\n", argv[0]);
        return 2;
    }
    try {
        std::string err;
        const auto net = platform::MappedFile::open_ro(argv[1], &err), teacher = platform::MappedFile::open_ro(argv[2], &err);
        if (!net || !teacher) throw std::runtime_error(err);
        const auto encoder =
            CodecEncoder::open({net->data(), (size_t) net->size()}, {teacher->data(), (size_t) teacher->size()}, nullptr, err);
        if (!encoder) throw std::runtime_error(err);
        int failures = 0;
        for (int i = 4; i < argc; ++i) failures += !check_clip(*encoder, std::string(argv[3]) + "/" + argv[i]);
        return failures != 0;
    } catch (const std::exception& e) {
        std::printf("FAIL %s\n", e.what());
        return 1;
    }
}
