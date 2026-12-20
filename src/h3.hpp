#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <filesystem>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
namespace fs = std::filesystem;
using B = __nv_bfloat16;
using std::vector, std::string, std::to_string;
constexpr size_t MiB = 1 << 20;
inline void require(bool ok, string msg) {
    if (!ok)
        throw std::runtime_error(msg);
}
inline void gpu(cudaError_t e) {
    if (e != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(e));
}
inline size_t align256(size_t n) { return (n + 255) & ~size_t(255); }
struct Timer {
    using Clock = std::chrono::steady_clock;
    Clock::time_point start = Clock::now();
    double ms() const { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); }
    void log(string name) {
        gpu(cudaDeviceSynchronize());
        std::cerr << name << "_ms=" << ms() << '\n';
        start = Clock::now();
    }
};
struct Buffer {
    void *ptr = nullptr;
    size_t bytes = 0;
    explicit Buffer(size_t n = 0) : bytes(n) {
        if (n)
            gpu(cudaMalloc(&ptr, n));
    }
    ~Buffer() {
        if (ptr)
            cudaFree(ptr);
    }
    Buffer(const Buffer &) = delete;
    Buffer(Buffer &&o) noexcept : ptr(o.ptr), bytes(o.bytes) { o.ptr = nullptr; }
    template <class T = B> T *at(size_t offset = 0) const { return (T *)((char *)ptr + offset); }
};
struct Tensor {
    const char *data;
    size_t bytes;
    string dtype;
    vector<int> shape;
};
struct File {
    int fd = -1;
    const char *base = nullptr;
    size_t len = 0;
    std::map<string, Tensor> tensors;
    vector<float> sigmas;
    // Private tensor namespace keeps offline-swizzled scales out of standard readers.
    static constexpr std::string_view layout_v1 = "h3.sm120.v1.";
    static constexpr const char *fold_key = "h3.folded_lora";
    string folded_lora;
    bool prepacked = false;
    explicit File(const fs::path &);
    ~File();
    File(const File &) = delete;
    const Tensor &get(const string &, size_t bytes = 0) const;
    float scalar(const string &) const;
    void warm(const string &) const;
};
struct Weights {
    const File &file;
    Buffer mem;
    size_t pos = 0;
    std::map<string, void *> map;
    explicit Weights(const File &f, size_t capacity) : file(f), mem(capacity) {}
    void reset() {
        map.clear();
        pos = 0;
    }
    void *alloc(size_t n) {
        size_t off = pos;
        pos += align256(n);
        require(pos <= mem.bytes, "weight slot exceeded");
        return mem.at<void>(off);
    }
    const char *stage_block(const string &prefix, bool upload);
    void *load(const string &, size_t bytes);
    B *b(const string &, size_t count);
};
struct Mod {
    const float *ada = nullptr;
    const int *tags = nullptr;
};
void norm(B *out, const B *x, const B *w, int m, int d, float eps = 1e-5f, Mod mod = {},
          const B *bias = nullptr);
void add(B *x, const B *y, int m, int d, Mod mod = {}, const B *scale = nullptr);
void bias(B *x, const B *b, int m, int d, bool gelu = false);
void glu(B *out, const B *x, int m, int d);
void qkv(B *out, const B *x, const B *qn, const B *kn, const float2 *rope, int n, int h, int kv, int d,
         int pairs, float eps, bool interleaved = false);
void attention(void *, void *, void *, void *, int, int, int, int, int, bool);
void convert(B *out, const void *in, int n, bool half);
void swizzle(void *out, const void *in, int n, int k);
struct Correction {
    const B *low = nullptr;
    const B *up = nullptr;
};
void quant(void *out, void *sc, const B *in, const B *smooth, int m, int k, B *activated,
           Correction extra = {});
// Keep small residual scales representable in E4M3. Undo this factor in GEMM.
constexpr float residual_scale = 16.f;
void quant_residual(void *out, void *sc, const B *raw, const B *smooth, int m, int k);
void gemm(B *out, const B *x, const B *w, int m, int n, int k, float beta = 0);
void linear(Weights &, const string &, B *out, const B *x, int m, int n, int k, bool has_bias = false);
void project_video_ada(float *, const B *, const B *, const float *, int, int);
// Optional acceleration LoRA, separate from the rank-32 quantization residual.
struct Adapter {
    const B *down = nullptr, *up = nullptr;
    int k = 0, n = 0, rank = 0;
    float scale = 1;
    Adapter() = default;
    Adapter(Weights &, const File *, const string &, int, int);
    void apply(B *, const B *, int, B *) const;
};
struct FP4 {
    Adapter adapter;
    bool prefer_wide_tile = false;
    int k, n;
    void *weight, *scales;
    float alpha;
    B *smooth = nullptr, *up = nullptr, *down = nullptr;
    FP4(Weights &, const string &, int k, int n, bool dit);
    Correction project_norm(B *dst, const B *hidden, const B *norm_weight, Mod mod, int m, void *scratch,
                            B *raw, B *low, bool refine = false) const;
    Correction run(B *dst, const B *src, int rows, void *scratch, B *activated = nullptr, B *defer = nullptr,
                   Correction extra = {}, bool refine = false) const;
};
struct Image {
    int w, h;
    vector<unsigned char> rgb;
};
enum class AttentionMode { Auto, FP8, FP4 };
constexpr bool use_fp4(AttentionMode mode, int rows, int block) {
    if (mode == AttentionMode::FP4)
        return true;
    return mode == AttentionMode::Auto && rows >= 4096 && block >= 3 && block < 43;
}
struct Options {
    AttentionMode attention = AttentionMode::Auto;
    fs::path models, out;
    string prompt;
    vector<fs::path> refs;
    int width = 1920, height = 1088, count = 4;
    uint64_t seed = 0;
    bool profile = false;
    bool fast = false;
    bool philox = false;
    int crop_y = 0;
};
struct Prompt {
    vector<int> ids, tags;
    vector<std::array<float, 3>> pos;
    vector<int> starts;
};
Prompt tokenize(const Options &, const vector<Image> &);
struct Conditioning {
    vector<B> text;
    vector<int> tags;
    vector<vector<B>> refs;
};
vector<B> encode_text(const Options &, const Prompt &, const vector<Image> &,
                      const vector<vector<unsigned char>> &second = {});
vector<B> encode_image(const File &, const Image &);
using ImageSink = std::function<void(int, Image)>;
void generate(const Options &, const Conditioning &, const vector<Image> &, const File &vae, const ImageSink &);
constexpr size_t decoder_weights = 780 * MiB;
size_t decode_extra_bytes(int w, int h, size_t reusable);
Image decode(Weights &, const vector<float> &, int w, int h, const Buffer *reuse = nullptr);
template <class T> Buffer upload(const vector<T> &v) {
    Buffer b(v.size() * sizeof(T));
    gpu(cudaMemcpy(b.ptr, v.data(), b.bytes, cudaMemcpyHostToDevice));
    return b;
}
template <class T> vector<T> download(const T *src, size_t n) {
    vector<T> v(n);
    gpu(cudaMemcpy(v.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}
inline float2 rotation(float angle) { return {std::cos(angle), std::sin(angle)}; }
void gated_product(B *, const B *, const B *, int);
void project_ada(float *, const void *, const B *, const float *, int, int);
void expand(B *, const FP4 &);

void transfer(void *, const char *, size_t);
void prepare_dit_qkv(B *, const B *, const B *, const B *, const float2 *, int, int, int, Correction);
void attend_dit_qkv(B *, B *, B *, int, bool);
size_t fp4_workspace_bytes(int);
void dit_attn(B *, B *, B *, const B *, const B *, const float2 *, int, Correction extra = {},
              bool fp4 = false);
Image read_image(const fs::path &);
vector<float> initial_noise(int, int, uint64_t, bool);
void skip(B *, const B *, Mod, Correction, int);
void norm_pack(B *, void *, void *, const B *, const B *, const B *, Mod, int);
