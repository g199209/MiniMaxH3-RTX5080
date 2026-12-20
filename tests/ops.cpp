#include "h3.hpp"
#include "latent.hpp"
#include <fstream>
#include <nlohmann/json.hpp>
#include <random>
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
void test_flash4() {
    constexpr int d = 128, heads = 56, a = d * heads;
    auto weights = upload(vector<B>(d, B(1)));
    // 512 and 513 exercise both TMA slots over multiple parity wraps,
    // with a full last tile and a single valid key respectively.
    for (int n : {64, 65, 127, 129, 257, 512, 513}) {
        vector<B> x(3 * n * a, B(0));
        auto rope = upload(vector<float2>(n * 48, make_float2(1, 0)));
        Buffer work(n * a * 3), out(n * a * 2);
        auto run = [&]() {
            auto src = upload(x);
            dit_attn(out.at(), src.at(), work.at(), weights.at(), weights.at(), rope.at<float2>(), n, {}, true);
            return download(out.at(), n * a);
        };
        // With uniform logits the result must be the mean over *valid*
        // tokens. A final impulse catches missing keys and padded mass.
        std::fill_n(x.end() - a, a, B(1));
        auto mean = run();
        for (auto v : mean)
            near(float(v) * n, 1.f, .055f);

        // Independent scalar reference. Sample rows on both sides of
        // the online softmax tile boundary and several independent heads.
        std::mt19937 rng(1234);
        std::normal_distribution<float> normal;
        for (auto &v : x)
            v = normal(rng);
        auto got = run();
        // A tail chunk still writes into the complete K and V planes.
        auto raw = upload(x);
        Buffer packed(fp4_workspace_bytes(n));
        for (int start = 0; start < n; start += 64) {
            auto *tile = raw.at() + 3 * start * a;
            prepare_dit_qkv(work.at(), tile, weights.at(), weights.at(), rope.at<float2>(),
                            std::min(n - start, 64), n, start, {});
        }
        attend_dit_qkv(out.at(), packed.at(), work.at(), n, true);
        auto tiled = download(out.at(), n * a);
        require(std::memcmp(got.data(), tiled.data(), out.bytes) == 0, "tiled QKV changed dense attention");
        auto at = [&](int row, int part, int h) { return x.data() + (row * 3 + part) * a + h * d; };
        auto inv = [](const B *row) {
            float sum = 0;
            for (int c = 0; c < d; c++)
                sum += float(row[c]) * float(row[c]);
            return 1.f / std::sqrt(sum / d + 1e-5f);
        };
        double norm = 0, err = 0;
        for (int h : {0, 11, 55})
            for (int row : {0, 7, 8, 15, 16, 63, n - 1}) {
                float den = 0, expected[d] = {};
                auto q = at(row, 0, h);
                for (int i = 0; i < n; i++) {
                    auto k = at(i, 1, h), v = at(i, 2, h);
                    float dot = 0;
                    for (int c = 0; c < d; c++)
                        dot += float(q[c]) * float(k[c]);
                    float p = std::exp(dot * inv(q) * inv(k) / std::sqrt(float(d)));
                    den += p;
                    for (int c = 0; c < d; c++)
                        expected[c] += p * float(v[c]);
                }
                for (int c = 0; c < d; c++) {
                    double ref = expected[c] / den;
                    double delta = ref - float(got[row * a + h * d + c]);
                    norm += ref * ref;
                    err += delta * delta;
                }
            }
        std::cerr << "NVFP4 n=" << n << " relative L2=" << std::sqrt(err / norm) << "\n";
        require(err < .25 * .25 * norm, "NVFP4 attention diverged from scalar SDPA");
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
// A nonzero rank-32 correction, partial last tile and nonconstant gains
// exercise the same MMA lane exchange used by the 4K transformer.
void test_correction() {
    constexpr int rows = 19, d = 5376, ff = 256;
    auto pattern = [](int n, int salt) {
        vector<B> v(n);
        for (int i = 0; i < n; i++)
            v[i] = float((i * salt + i / 19) % 17 - 8) / 16;
        return v;
    };
    {
        // Check every Q/K/V head and the last three rows of a partial tile.
        constexpr int a = 56 * 128;
        auto left = upload(pattern(rows * 32, 5)), right = upload(pattern(3 * a * 32, 7));
        auto input = upload(pattern(rows * 3 * a, 9)), ref = upload(pattern(rows * 3 * a, 9));
        auto ones = upload(vector<B>(128, B(1.f)));
        auto rope = upload(vector<float2>(48 * rows, rotation(.3f)));
        Buffer work(input.bytes), y(rows * a * 2), expected(y.bytes);
        gemm(ref.at(), left.at(), right.at(), rows, 3 * a, 32, 1);
        dit_attn(expected.at(), ref.at(), work.at(), ones.at(), ones.at(), rope.at<float2>(), rows);
        dit_attn(y.at(), input.at(), work.at(), ones.at(), ones.at(), rope.at<float2>(), rows,
                 {left.at(), right.at()});
        require(download(y.at<unsigned>(), rows * a / 2) == download(expected.at<unsigned>(), rows * a / 2),
                "QKV correction mismatch");
    }
    auto low = upload(pattern(rows * 32, 7)), up = upload(pattern(d * 32, 3));
    Correction c{low.at(), up.at()};
    auto x = upload(pattern(rows * d, 13)), y = upload(pattern(rows * d, 11));
    auto raw = upload(pattern(rows * d, 11)), ref = upload(pattern(rows * d, 13));
    vector<float> table(6 * d);
    for (int i = 0; i < d; i++)
        table[i] = (i % 7 - 3) * .25f;
    auto a = upload(table), tags = upload(vector<int>(rows, 0));
    Mod mod{a.at<float>(), tags.at<int>()};
    gemm(raw.at(), low.at(), up.at(), rows, d, 32, 1);
    add(ref.at(), raw.at(), rows, d, mod);
    skip(x.at(), y.at(), mod, c, rows);
    auto expected = download(ref.at(), rows * d), actual = download(x.at(), rows * d);
    for (int j = 0; j < rows * d; j++)
        near(actual[j], expected[j], 0);

    auto input = upload(pattern(rows * ff * 2, 9)), corrected = upload(pattern(rows * ff * 2, 9));
    gemm(corrected.at(), low.at(), up.at(), rows, 2 * ff, 32, 1);
    auto scale = upload(vector<B>(ff, B(1.f)));
    Buffer u(MiB), v(MiB), act(MiB), want(MiB);
    gpu(cudaMemset(u.ptr, 0, u.bytes));
    gpu(cudaMemset(v.ptr, 0, v.bytes));
    quant(u.ptr, u.at<unsigned char>(65536), input.at(), scale.at(), rows, ff, act.at(), c);
    quant(v.ptr, v.at<unsigned char>(65536), corrected.at(), scale.at(), rows, ff, want.at());
    require(download(u.at<unsigned>(), 20000) == download(v.at<unsigned>(), 20000), "SwiGLU FP4 mismatch");
    require(download(act.at<unsigned>(), rows * ff / 2) == download(want.at<unsigned>(), rows * ff / 2),
            "SwiGLU BF16 mismatch");
}

void test_norm_pack() {
    constexpr int n = 5, d = 5376;
    vector<B> data(n * d);
    for (int i = 0; i < n * d; i++)
        data[i] = float((i % 9) - 4) * .25f;
    // Distinct features expose lane permutations in the vectorized loads.
    vector<B> weights(d), scales(d);
    vector<float> table(3 * 6 * d, 0);
    for (int j = 0; j < d; j++) {
        weights[j] = 1.f + (j % 17) * .03125f;
        scales[j] = .5f + (j % 13) * .125f;
        for (int group = 0; group < 3; group++) {
            table[group * 6 * d + j] = group * .125f + (j % 7) * .0625f;
            table[group * 6 * d + d + j] = (j % 11 - group) * .03125f;
        }
    }
    auto x = upload(data), w = upload(weights), smooth = upload(scales);
    auto a = upload(table), t = upload(vector<int>{1, 2, 0, 2, 1});
    Mod mod{a.at<float>(), t.at<int>()};
    Buffer raw(x.bytes), ref(x.bytes), packed(MiB), expected(MiB);
    gpu(cudaMemset(packed.ptr, 0, MiB));
    gpu(cudaMemset(expected.ptr, 0, MiB));
    norm_pack(raw.at(), packed.ptr, packed.at<unsigned char>(65536), x.at(), w.at(), smooth.at(), mod, n);
    norm(ref.at(), x.at(), w.at(), n, d, 1e-5f, mod);
    quant(expected.ptr, expected.at<unsigned char>(65536), ref.at(), smooth.at(), n, d, nullptr);
    require(download(raw.at<unsigned>(), n * d / 2) == download(ref.at<unsigned>(), n * d / 2),
            "RMS modulation");
    require(download(packed.at<unsigned>(), 32768) == download(expected.at<unsigned>(), 32768),
            "packed RMS scales");
}
void test_video_modulation() {
    // Distinguish all three AV modalities and four independent time rows.
    constexpr int d = 5376, rows = 18 * d, times = 4;
    vector<B> matrix(rows * 8, B(0)), bias(rows, B(0));
    vector<float> curves(times * 8);
    for (int i = 0; i < rows; ++i) {
        matrix[i * 8 + i % 8] = .5f;
        bias[i] = float(i / (6 * d));
    }
    for (int i = 0; i < times * 8; ++i)
        curves[i] = float(i);
    Buffer dst(size_t(times) * rows * 4);
    project_video_ada(dst.at<float>(), upload(matrix).at(), upload(bias).at(), upload(curves).at<float>(),
                      times, rows);
    auto result = download(dst.at<float>(), times * rows);
    for (int t = 0; t < times; ++t)
        for (int i = 0; i < rows; ++i)
            near(result[t * rows + i], float(i / (6 * d)) + .5f * curves[t * 8 + i % 8], 0);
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
    // Runtime LoRA augments the separate rank-32 error correction.
    vector<B> a(128 * k, B(0)), b(n * 128, B(0));
    a[0] = 1.f;
    for (int i = 0; i < n; ++i)
        b[i * 128] = 1.f;
    float strength = 8.f;
    append("diffusion_model.layer.lora_A.weight", "BF16", a.data(), a.size() * 2, {128, k});
    append("diffusion_model.layer.lora_B.weight", "BF16", b.data(), b.size() * 2, {n, 128});
    append("diffusion_model.layer.alpha", "F32", &strength, 4, {});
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

    // The 6 fixes the group scale at 1. A value of 1.25 rounds to 1
    // and its residual is exactly representable in the second pass.
    // Include a nonzero rank-32 branch to catch double accumulation.
    vector<B> down(32 * k, B(0)), up(n * 32, B(0));
    down[0] = .5f;
    for (int j = 0; j < n; j++)
        up[j * 32] = 1.f;
    gpu(cudaMemcpy(dit.down, down.data(), down.size() * sizeof(B), cudaMemcpyHostToDevice));
    gpu(cudaMemcpy(dit.up, up.data(), up.size() * sizeof(B), cudaMemcpyHostToDevice));
    std::fill(input.begin(), input.end(), B(0));
    for (int j = 0; j < m; j++) {
        input[j * k] = 6.f;
        input[j * k + 1] = 1.25f;
    }
    auto src = upload(input);
    for (bool refine : {false, true}) {
        dit.run(dst.at(), src.at(), m, buf.ptr, nullptr, nullptr, {}, refine);
        for (auto value : download(dst.at(), m * n))
            near(value, refine ? 11.5f : 11.f, .0625f);
    }
    dit.adapter = Adapter(slot, &file, "layer", k, n);
    dit.run(dst.at(), src.at(), m, buf.ptr);
    for (auto value : download(dst.at(), m * n))
        near(value, 11.f + 6.f * 8 / 128, .0625f);
    dit.adapter = {};
    gpu(cudaMemset(dit.down, 0, down.size() * sizeof(B)));

    vector<B> gated(k * 2 * m, B(0));
    for (int j = 0; j < m; j++) {
        gated[j * k * 2 + j] = 8.f;
        gated[j * k * 2 + j + k] = .75f;
    }
    auto g = upload(gated);
    Buffer activated(m * k * 2);
    dit.run(g.at(), g.at(), m, buf.ptr, activated.at(), nullptr, {}, true);
    auto z = download(g.at(), m * n);
    for (int j = 0; j < m * n; j++)
        near(z[j], y[j], 0);
}
void test_tiles() {
    for (auto [w, h] : {std::pair{342, 192}, {240, 136}, {120, 68}, {16, 16}, {84, 48}, {128, 128}}) {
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
    require(Options{}.count == 4, "default generation count");
    auto own = decode_extra_bytes(3840, 2176, 0);
    auto shared = decode_extra_bytes(3840, 2176, 448 * MiB);
    require(own > shared + 390 * MiB && shared > decoder_weights, "UHD decode workspace budget");
    test_noise();
    static_assert(!use_fp4(AttentionMode::Auto, 2048, 20));
    static_assert(use_fp4(AttentionMode::Auto, 8239, 3));
    static_assert(!use_fp4(AttentionMode::Auto, 8239, 43));
    static_assert(!use_fp4(AttentionMode::FP8, 8239, 30));
    static_assert(use_fp4(AttentionMode::FP4, 8239, 49));
    test_flash4();
    test_tiles();
    test_correction();
    test_norm_pack();
    test_decoder_heads();
    test_sdpa();
    test_dit_attention();
    test_video_modulation();
    test_nvfp4();
    gpu(cudaDeviceSynchronize());
}
