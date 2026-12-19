#include "h3.hpp"
#include <barrier>
#include <fcntl.h>
#include <nlohmann/json.hpp>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
// A bounded pinned ring lets NVMe reads and PCIe DMA run concurrently.
// Each worker services one contiguous stripe, keeping readahead local.
namespace {
struct Uploader {
    static constexpr size_t chunk = 32 * MiB;
    static constexpr int lanes = 6, slots = 3;
    struct Stage {
        char *ptr;
        cudaEvent_t done;
        Stage() {
            gpu(cudaMallocHost(&ptr, chunk));
            gpu(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
        }
        ~Stage() {
            cudaEventDestroy(done);
            cudaFreeHost(ptr);
        }
    } stage[slots];
    int next = 0;
    std::barrier<> barrier{lanes + 1};
    vector<std::thread> threads;
    size_t size = 0;
    const char *from;
    char *to;
    Uploader() {
        for (int i = 0; i < lanes; i++)
            threads.emplace_back([this, i] {
                while (true) {
                    barrier.arrive_and_wait();
                    if (!size)
                        return;
                    size_t first = size * i / lanes, last = size * (i + 1) / lanes;
                    memcpy(to + first, from + first, last - first);
                    barrier.arrive_and_wait();
                }
            });
    }
    ~Uploader() {
        size = 0;
        barrier.arrive_and_wait();
        for (auto &t : threads)
            t.join();
    }
    void send(void *dst, const char *src, size_t bytes) {
        for (size_t off = 0; off < bytes; off += chunk) {
            auto &s = stage[next++ % slots];
            gpu(cudaEventSynchronize(s.done));
            size = std::min(chunk, bytes - off);
            from = src + off;
            to = s.ptr;
            barrier.arrive_and_wait();
            barrier.arrive_and_wait();
            gpu(cudaMemcpyAsync((char *)dst + off, s.ptr, size, cudaMemcpyHostToDevice));
            gpu(cudaEventRecord(s.done));
        }
    }
};
} // namespace
void transfer(void *dst, const char *src, size_t bytes) {
    if (bytes < MiB) {
        gpu(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice));
        return;
    }
    static Uploader uploader;
    uploader.send(dst, src, bytes);
}

using json = nlohmann::json;
File::File(const fs::path &p) {
    len = fs::file_size(p);
    fd = open(p.c_str(), O_RDONLY | O_CLOEXEC);
    require(fd >= 0 && len >= 8, "cannot open " + p.string());
    base = (const char *)mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        throw std::runtime_error("mmap failed");
    }
    try {
        uint64_t header;
        memcpy(&header, base, 8);
        require(header <= len - 8 && header < 64 * MiB, "bad safetensors header");
        auto j = json::parse(base + 8, base + 8 + header);
        prepacked = j.contains(string(layout_v1) + "adaln_t_table");
        for (auto &[name, t] : j.items()) {
            if (name == "__metadata__") {
                if (t.contains(fold_key))
                    folded_lora = t.at(fold_key).get<string>();
                if (t.contains("config") && t["config"].is_string()) {
                    auto cfg = json::parse(t.at("config").get<string>(), nullptr, false);
                    if (cfg.contains("transformer") && cfg.at("transformer").contains("pdd_sigmas"))
                        sigmas = cfg.at("transformer").at("pdd_sigmas").get<vector<float>>();
                }
                if (t.value("format", string{}) == "nvfp4")
                    require(t.value("hadamard", string{"none"}) == "none", "unsupported NVFP4 Hadamard layout");
                continue;
            }
            auto off = t.at("data_offsets").get<std::array<size_t, 2>>();
            require(off[0] <= off[1] && off[1] <= len - header - 8, "bad offset " + name);
            const std::string_view prefix = prepacked ? layout_v1 : "model.diffusion_model.";
            require(!prepacked || name.starts_with(prefix), "mixed SM120 weight layouts");
            string key = name.starts_with(prefix) ? name.substr(prefix.size()) : name;
            tensors.emplace(key,
                            Tensor{base + 8 + header + off[0], off[1] - off[0], t.at("dtype"), t.at("shape")});
        }
    } catch (...) {
        munmap((void *)base, len);
        close(fd);
        throw;
    }
}
File::~File() {
    munmap((void *)base, len);
    close(fd);
}
const Tensor &File::get(const string &key, size_t bytes) const {
    auto it = tensors.find(key);
    if (it == tensors.end() || (bytes && it->second.bytes != bytes))
        throw std::runtime_error("missing or incompatible tensor " + key);
    return it->second;
}
float File::scalar(const string &key) const {
    float x;
    memcpy(&x, get(key, 4).data, 4);
    return x;
}
const char *Weights::stage_block(const string &prefix, bool upload) {
    const char *start = nullptr;
    for (auto it = file.tensors.lower_bound(prefix); it != file.tensors.end() && it->first.starts_with(prefix);
         ++it) {
        auto &[key, t] = *it;
        if (key.ends_with(".weight_scale_2"))
            continue;
        if (!start)
            start = t.data;
        require(t.data - start == ptrdiff_t(pos) && align256(t.bytes) == t.bytes,
                "unexpected packed tensor order: " + key);
        map[key] = alloc(t.bytes);
    }
    require(start && pos, "empty packed block");
    if (upload)
        transfer(mem.ptr, start, pos);
    return start;
}

void *Weights::load(const string &key, size_t n) {
    if (auto i = map.find(key); i != map.end())
        return i->second;
    auto &t = file.get(key, n);
    auto ptr = alloc(n);
    transfer(ptr, t.data, n);
    return map[key] = ptr;
}
B *Weights::b(const string &key, size_t n) {
    if (auto i = map.find(key); i != map.end())
        return (B *)i->second;
    auto &t = file.get(key);
    if (t.dtype == "BF16")
        return (B *)load(key, n * 2);
    bool half = t.dtype == "F16";
    require((half || t.dtype == "F32") && t.bytes == n * (half ? 2 : 4), "incompatible " + key);
    auto *dst = (B *)alloc(n * 2);
    if (half) {
        transfer(dst, t.data, t.bytes);
        convert(dst, dst, n, true);
    } else {
        Buffer tmp(t.bytes);
        transfer(tmp.ptr, t.data, t.bytes);
        convert(dst, tmp.ptr, n, false);
    }
    map[key] = dst;
    return dst;
}
// Queue file reads a few layers ahead of the GPU without retaining extra copies.
void File::warm(const string &prefix) const {
    for (auto it = tensors.lower_bound(prefix); it != tensors.end() && it->first.starts_with(prefix); ++it) {
        const auto &t = it->second;
        if (t.bytes < 512 * 1024)
            continue;
        size_t off = t.data - base;
        for (size_t i = 0; i < t.bytes; i += 8 * MiB)
            posix_fadvise(fd, off + i, std::min(8 * MiB, t.bytes - i), POSIX_FADV_WILLNEED);
    }
}
