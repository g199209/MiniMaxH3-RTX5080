#include "h3.hpp"
#include "latent.hpp"
#include <fstream>
#include <nlohmann/json.hpp>
#include <unistd.h>

namespace {
void near(float actual, float expected, float tol) {
    if (!(std::abs(actual - expected) <= tol))
        throw std::runtime_error("expected " + to_string(expected) + " got " + to_string(actual));
}

void test_noise() {
    // Philox4x32-10 zero key/counter vector after Box-Muller and patch packing.
    auto z = initial_noise(240, 136, 0, true);
    near(z.at(0), .99113748f, 1e-6f);
    near(z.at(1), -.92466278f, 1e-6f);
    near(z.at(96), -.61760905f, 1e-6f);
    near(z.at(97), -.48206835f, 1e-6f);
    require(z != initial_noise(240, 136, 1, true), "duplicate Philox stream");
}
void test_decoder_heads() {
    // Head-major QKV inside each row, with weightless RMS on Q and K only.
    constexpr int heads = 16, d = 64, width = d * heads;
    vector<B> input(3 * width);
    for (int h = 0; h < heads; h++)
        for (int i = 0; i < d; i++) {
            input[(3 * h + 0) * d + i] = float(i < 16 ? 3 : 1);
            input[(3 * h + 1) * d + i] = float(1 + h);
            input[(3 * h + 2) * d + i] = float(2 + h);
        }
    vector<float2> angles(16, make_float2(0, 1));
    Buffer result(input.size() * 2);
    qkv(result.at(), upload(input).at(), nullptr, nullptr, upload(angles).at<float2>(), 1, heads, heads, d, 16,
        1e-5, true);
    auto y = download(result.at(), input.size());
    for (int h = 0; h < heads; h++) {
        near(y[h * d], -1 / std::sqrt(3.f), .005);
        near(y[h * d + 16], std::sqrt(3.f), .005);
        near(y[width + h * d], -1, .005);
        near(y[2 * width + h * d], 2 + h, 0);
    }
}
void test_sdpa() {
    for (auto [n, h, kv, d] :
         {std::array{23, 64, 8, 128}, {2077, 56, 56, 128}, {261, 16, 16, 64}, {1024, 16, 16, 72}}) {
        Buffer a(n * h * d * 2), b(a.bytes);
        gpu(cudaMemset(a.ptr, 0, a.bytes));
        auto v = upload(vector<B>(n * kv * d, B(.25f)));
        attention(a.ptr, a.ptr, v.ptr, b.ptr, 1, n, h, kv, d, h != kv);
        auto result = download(b.at(), n * h * d);
        for (auto value : result)
            near(value, .25f, .004f);
    }
}
void test_dit_attention() {
    constexpr int rows = 129, d = 128, h = 56, a = d * h;
    vector<B> input(3 * rows * a, B(1));
    for (int j = 0; j < rows; j++)
        for (int i = 0; i < a; i++)
            input[(3 * j + 2) * a + i] = float((i / d) % 4) * .25f;
    auto src = upload(input), weights = upload(vector<B>(128, B(1)));
    auto rope = upload(vector<float2>(48 * rows, make_float2(1, 0)));
    Buffer work(src.bytes), out(rows * a * 2);
    dit_attn(out.at(), src.at(), work.at(), weights.at(), weights.at(), rope.at<float2>(), rows);
    auto y = download(out.at(), rows * a);
    for (int j = 0; j < rows * a; j++)
        near(y[j], float((j / d) % 4) * .25f, .04f);
}
void test_nvfp4() {
    // Synthetic unit-scale matrices distinguish the two 4-bit storage orders.
    constexpr int n = 128, k = 128, m = 17;
    nlohmann::json metadata;
    string data;
    auto append = [&](string name, string type, const void *src, size_t bytes, vector<int> shape) {
        metadata[name] = {
            {"dtype", type}, {"data_offsets", {data.size(), data.size() + bytes}}, {"shape", shape}};
        data.append((const char *)src, bytes);
    };
    vector<unsigned char> codes(n * k / 2, 0x42), scales(n * k / 16, 0x38);
    vector<B> ones(k, B(1)), zeros(32 * k, B(0));
    float alpha = 1;
    append("layer.weight", "U8", codes.data(), codes.size(), {n, k / 2});
    append("layer.weight_scale", "F8_E4M3", scales.data(), scales.size(), {n, k / 16});
    append("layer.weight_scale_2", "F32", &alpha, 4, {1});
    append("layer.smooth_scale", "BF16", ones.data(), k * 2, {k});
    append("layer.lora_down", "BF16", zeros.data(), zeros.size() * 2, {32, k});
    append("layer.lora_up", "BF16", zeros.data(), zeros.size() * 2, {n, 32});
    auto path = fs::temp_directory_path() / ("h3-test-" + to_string(getpid()) + ".safetensors");
    auto header = metadata.dump();
    uint64_t len = header.size();
    std::ofstream(path, std::ios::binary).write((char *)&len, 8) << header << data;
    File file(path);
    fs::remove(path);
    Weights slot(file, MiB);
    FP4 qwen(slot, "layer", k, n, false);
    Buffer buf(MiB), dst(MiB);
    expand(buf.at(), qwen);
    auto pair = download(buf.at(), 2);
    near(pair[0], 2, 0);
    near(pair[1], 1, 0);
    slot.reset();
    FP4 dit(slot, "layer", k, n, true);
    vector<B> input(k * m, B(0));
    for (int j = 0; j < m; j++)
        input[j * k + j] = 6.f;
    dit.run(dst.at(), upload(input).at(), m, buf.ptr);
    auto y = download(dst.at(), m * n);
    for (int j = 0; j < m * n; j++)
        near(y[j], j / n % 2 ? 12 : 6, 0);

    vector<B> gated(k * 2 * m, B(0));
    for (int j = 0; j < m; j++) {
        gated[j * k * 2 + j] = 8.f;
        gated[j * k * 2 + j + k] = .75f;
    }
    auto g = upload(gated);
    Buffer activated(m * k * 2);
    dit.run(g.at(), g.at(), m, buf.ptr, activated.at());
    auto z = download(g.at(), m * n);
    for (int j = 0; j < m * n; j++)
        near(z[j], y[j], 0);
}
void test_tiles() {
    for (auto [w, h] : {std::pair{120, 68}, {16, 16}, {84, 48}, {128, 128}}) {
        vector<bool> used(w * h * 24);
        for (auto t : tiles(w, h))
            for (int i = 0; i < 256; i++)
                for (int c = 0; c < 24; c++)
                    used.at(patchIndex(t.y + i / 16, t.x + i % 16, c, w)) = true;
        require(std::ranges::all_of(used, [](bool v) { return v; }), "tile hole");
    }
}
} // namespace
int main() {
    test_noise();
    test_tiles();
    test_decoder_heads();
    test_sdpa();
    test_dit_attention();
    test_nvfp4();
    gpu(cudaDeviceSynchronize());
}
