#include "h3.hpp"
#include <fcntl.h>
#include <nlohmann/json.hpp>
#include <sys/mman.h>
#include <unistd.h>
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
        for (auto &[name, t] : j.items()) {
            if (name == "__metadata__") {
                if (t.contains("config"))
                    sigmas = json::parse(t.at("config").get<string>())
                                 .at("transformer")
                                 .at("pdd_sigmas")
                                 .get<vector<float>>();
                continue;
            }
            auto off = t.at("data_offsets").get<std::array<size_t, 2>>();
            require(off[0] <= off[1] && off[1] <= len - header - 8, "bad offset " + name);
            constexpr std::string_view prefix = "model.diffusion_model.";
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
void *Weights::load(const string &key, size_t n) {
    if (auto i = map.find(key); i != map.end())
        return i->second;
    auto &t = file.get(key, n);
    auto ptr = alloc(n);
    gpu(cudaMemcpyAsync(ptr, t.data, n, cudaMemcpyHostToDevice));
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
    Buffer tmp(t.bytes);
    gpu(cudaMemcpy(tmp.ptr, t.data, t.bytes, cudaMemcpyHostToDevice));
    convert(dst, tmp.ptr, n, half);
    map[key] = dst;
    return dst;
}
