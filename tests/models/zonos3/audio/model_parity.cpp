// tests/models/zonos3/audio/model_parity.cpp - the ZONOS3 audio parts on the real weights against a reference run in
// fp32, the codec's stream against its whole clip, and the time and device memory of each.
//
//   model_parity <wave_encoder.safetensors> <zac.gguf> <file with refcomp.*> <folder> [out folder]
//
// The folder holds raw little-endian arrays: a.pcm, b.pcm with a.latents, b.latents; rows1, rows2, rows4, rows8 of
// a.latents; speech.codes, random.codes with speech.pcm, random.pcm.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "models/zonos3/audio/audio.hpp"

using namespace basalt;
using namespace basalt::models::zonos3;

namespace {

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) ++failures;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
}

template <class T>
std::vector<T> read(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot read " + path);
    std::vector<T> v((size_t) f.tellg() / sizeof(T));
    f.seekg(0);
    f.read((char*) v.data(), (std::streamsize) (v.size() * sizeof(T)));
    return v;
}

struct Distance {
    double cosine = 0, worst = 0, rms = 0, snr = 0;
};

Distance distance(const std::vector<float>& a, const std::vector<float>& b) {
    double aa = 0, bb = 0, ab = 0, ee = 0;
    Distance d;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        const double e = (double) a[i] - b[i];
        aa += (double) a[i] * a[i];
        bb += (double) b[i] * b[i];
        ab += (double) a[i] * b[i];
        ee += e * e;
        d.worst = std::max(d.worst, std::fabs(e));
    }
    d.cosine = ab / std::sqrt(aa * bb);
    d.rms = std::sqrt(bb / std::max<size_t>(b.size(), 1));
    d.snr = 10 * std::log10(bb / ee);
    return d;
}

void near(const std::string& what, const std::vector<float>& got, const std::vector<float>& want, double gate) {
    const Distance d = distance(got, want);
    char line[256];
    std::snprintf(line, sizeof line, "%-30s cosine %.8f, max error %.3g of rms %.3g, %.1f dB (gate %.5f)", what.c_str(), d.cosine,
                  d.worst, d.rms, d.snr, gate);
    expect(got.size() == want.size() && d.cosine >= gate, line);
}

double seconds(const std::function<void()>& f) {
    const auto t = std::chrono::steady_clock::now();
    f();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

size_t free_memory() {
    size_t free = 0, total = 0;
    (void) cudaMemGetInfo(&free, &total);
    return free;
}

// the most device memory a call takes on top of what was held, polled: another program on the card shows in it
size_t peak(const std::function<void()>& f) {
    const size_t before = free_memory();
    std::atomic<size_t> least = before;
    std::atomic<bool> done = false;
    std::thread poll([&] {
        while (!done) least = std::min(least.load(), free_memory());
    });
    f();
    done = true;
    poll.join();
    return before - least;
}

void speed(const char* what, double audio, double time, size_t vram) {
    std::printf("     %s: %.2f s of audio in %.3f s, %.0f times real time; %.0f MiB held\n", what, audio, time, audio / time,
                vram / 1048576.0);
}

void test_encoder(Bytes file, const std::string& dir, Hold hold, double gate) {
    std::string err;
    const auto model = WaveEncoder::load(file, nullptr, err, hold);
    if (!model) return expect(false, err);
    for (const char* clip : {"a", "b"}) {
        const auto pcm = read<float>(dir + clip + ".pcm");
        std::vector<float> latents, again;
        int frames = 0;
        const bool ok = model->encode(pcm.data(), (int64_t) pcm.size(), latents, frames, err);
        const double t = seconds([&] { (void) model->encode(pcm.data(), (int64_t) pcm.size(), again, frames, err); });
        if (!ok) return expect(false, err);
        near(std::string("encoder ") + clip, latents, read<float>(dir + clip + ".latents"), gate);
        expect(again == latents, "  the same bits a second time");
        speed("encoder", pcm.size() / 44100.0, t, model->vram_bytes());
        std::printf("     encoder: %.0f MiB more during the call\n",
                    peak([&] { (void) model->encode(pcm.data(), (int64_t) pcm.size(), again, frames, err); }) / 1048576.0);
    }
    std::vector<float> none;
    int frames = 1;
    expect(model->encode(nullptr, 0, none, frames, err) && frames == 0 && none.empty(), "encoder: no audio, no frames");
}

void test_refcomp(const std::string& path, const std::string& dir, Hold hold, double gate) {
    std::string err;
    const GgufFile file(path);
    const auto model = Refcomp::load(file, nullptr, err, hold);
    if (!model) return expect(false, err);
    const auto latents = read<float>(dir + "a.latents");
    const int frames = (int) (latents.size() / 1024);
    std::vector<float> rows;
    for (const int x : {1, 2, 4, 8}) {
        bool ok = false;
        const double t = seconds([&] { ok = model->rows(latents.data(), frames, x, rows, err); });
        if (!ok) return expect(false, err);
        near("refcomp, groups of " + std::to_string(x), rows, read<float>(dir + "rows" + std::to_string(x)), gate);
        if (x == 8) speed("refcomp", frames / 15.0, t, model->vram_bytes());
    }
    std::printf("     refcomp: %.0f MiB more during the call\n",
                peak([&] { (void) model->rows(latents.data(), frames, 1, rows, err); }) / 1048576.0);
    expect(!model->rows(latents.data(), frames, 9, rows, err), "refcomp: a group past the largest is refused");
}

void test_codec(Bytes file, const std::string& dir, const std::string& out, Hold hold, double gate) {
    std::string err;
    std::unique_ptr<Codec> model;
    const size_t before = free_memory();
    const double load = seconds([&] { model = Codec::load(file, nullptr, err, hold); });
    if (!model) return expect(false, err);
    std::printf("     codec: loaded in %.2f s, %.0f MiB of the card\n", load, (before - free_memory()) / 1048576.0);
    const int books = model->codebooks();
    for (const char* clip : {"random", "speech"}) {
        const auto codes = read<int32_t>(dir + clip + ".codes");
        const int frames = (int) codes.size() / books;
        std::vector<float> whole;
        const double t = seconds([&] {
            if (!model->push(codes.data(), frames, whole, err) || !model->flush(whole, err)) whole.clear();
        });
        if (whole.empty()) return expect(false, err);
        near(std::string("codec ") + clip, whole, read<float>(dir + clip + ".pcm"), gate);
        expect(whole.size() == (size_t) frames * 2940, "  2940 samples a frame");
        speed("codec", frames / 15.0, t, model->vram_bytes());
        for (const std::vector<int>& sizes : {std::vector<int>{1}, {3, 1, 7, 2}, {19, 5}}) {
            std::vector<float> stream;
            size_t first = 0;
            double slowest = 0;
            bool ok = true;
            for (int at = 0, i = 0; at < frames && ok; ++i) {
                const int n = std::min(sizes[i % sizes.size()], frames - at);
                slowest = std::max(slowest, seconds([&] { ok = model->push(codes.data() + (size_t) at * books, n, stream, err); }));
                at += n;
                if (at == n) first = stream.size();
            }
            ok = ok && model->flush(stream, err);
            char line[160];
            std::snprintf(line, sizeof line, "  streamed from %d frames a push: the same bits (first push %zu samples, slowest %.1f ms)",
                          sizes[0], first, slowest * 1e3);
            expect(ok && stream.size() == whole.size() && std::memcmp(stream.data(), whole.data(), whole.size() * 4) == 0, line);
        }
        if (!out.empty())
            std::ofstream(out + "codec_" + clip + (hold == Hold::Q8 ? ".q8" : ".half"), std::ios::binary)
                .write((const char*) whole.data(), (std::streamsize) (whole.size() * 4));
    }
    std::vector<float> pcm;
    const std::vector<int32_t> bad((size_t) books, 4096);
    expect(!model->push(bad.data(), 1, pcm, err) && pcm.empty(), "codec: a code outside the codebook is refused");
    expect(model->flush(pcm, err) && pcm.empty(), "codec: an empty clip has no samples");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::printf("usage: model_parity <wave_encoder.safetensors> <zac.gguf> <file with refcomp.*> <folder> [out folder]\n");
        return 2;
    }
    try {
        std::string err;
        const auto encoder = platform::MappedFile::open_ro(argv[1], &err), codec = platform::MappedFile::open_ro(argv[2], &err);
        if (!encoder || !codec) throw std::runtime_error(err);
        const std::string dir = std::string(argv[4]) + "/", out = argc > 5 ? std::string(argv[5]) + "/" : "";
        for (const Hold hold : {Hold::Half, Hold::Q8}) {
            const bool half = hold == Hold::Half;
            std::printf("-- %s\n", half ? "16-bit weights" : "8-bit weights");
            test_encoder({encoder->data(), (size_t) encoder->size()}, dir, hold, half ? 0.99999 : 0.999);
            test_refcomp(argv[3], dir, hold, half ? 0.99999 : 0.999);
            test_codec({codec->data(), (size_t) codec->size()}, dir, out, hold, half ? 0.9999 : 0.99);
        }
    } catch (const std::exception& e) {
        expect(false, e.what());
    }
    std::printf("%d failed\n", failures);
    return failures ? 1 : 0;
}
