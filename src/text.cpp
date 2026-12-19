#include "h3.hpp"
#include "prefetch.hpp"
namespace {
constexpr int dim = 5120, ff = 25600;
void vision(Weights &w, const Image &img, const uint8_t *second, B *output, B *deep, int stride) {
    const int W = img.w / 16, H = img.h / 16, n = W * H, d = 1152, m = n / 4;
    vector<B> pixels(n * 1536), pos(n * d);
    vector<float2> rope(n * 36);
    auto *table = w.b("visual.pos_embed.weight", 2304 * d);
    auto grid = download(table, 2304 * d);
    for (int i = 0; i < n; i++) {
        int y = i / (2 * W) * 2 + i % 4 / 2, x = (i / 4 % (W / 2)) * 2 + i % 2;
        for (int k = 0; k < 1536; k++) {
            int a = y * 16 + k / 16 % 16, b = x * 16 + k % 16;
            auto *pixels_in = second && (k / 256) % 2 ? second : img.rgb.data();
            pixels[i * 1536 + k] = pixels_in[(a * img.w + b) * 3 + k / 512] * (2.f / 255) - 1;
        }
        for (int j = 0; j < 36; j++)
            rope[i * 36 + j] = rotation((j < 18 ? y : x) * std::pow(10000.f, -(j % 18) / 18.f));
        float fy = y * 47.f / (H - 1), fx = x * 47.f / (W - 1);
        int u = fy, v = fx;
        for (int j = 0; j < d; j++) {
            auto get = [&](int a, int b) {
                return float(grid[(std::min(a, 47) * 48 + std::min(b, 47)) * d + j]);
            };
            pos[i * d + j] = std::lerp(std::lerp(get(u, v), get(u, v + 1), fx - v),
                                       std::lerp(get(u + 1, v), get(u + 1, v + 1), fx - v), fy - u);
        }
    }
    Buffer x(2 * n * d), a(2 * n * 4304), b(2 * n * 4304), c(2 * n * 3456), r = upload(rope);
    linear(w, "visual.patch_embed.proj", x.at(), upload(pixels).at(), n, d, 1536, true);
    add(x.at(), upload(pos).at(), n, d);
    auto merger = [&](int tap) {
        string p = tap == 3 ? "visual.merger." : "visual.deepstack_merger_list." + to_string(tap) + ".";
        int k = tap == 3 ? d : 4 * d;
        norm(a.at(), x.at(), w.b(p + "norm.weight", k), n * d / k, k, 1e-6, {}, w.b(p + "norm.bias", k));
        linear(w, p + "linear_fc1", b.at(), a.at(), m, 4608, 4608, true);
        bias(b.at(), nullptr, m, 4608, true);
        linear(w, p + "linear_fc2", tap == 3 ? output : deep + tap * stride, b.at(), m, dim, 4608, true);
    };
    for (int i = 0; i < 27; i++) {
        string p = "visual.blocks." + to_string(i) + ".";
        auto ln = [&](string name) {
            norm(a.at(), x.at(), w.b(p + name + ".weight", d), n, d, 1e-6, {}, w.b(p + name + ".bias", d));
        };
        ln("norm1");
        linear(w, p + "attn.qkv", b.at(), a.at(), n, d * 3, d, true);
        qkv(c.at(), b.at(), nullptr, nullptr, r.at<float2>(), n, 16, 16, 72, 36, 0);
        attention(c.at(), c.at() + n * d, c.at() + 2 * n * d, b.at(), 1, n, 16, 16, 72, false);
        linear(w, p + "attn.proj", a.at(), b.at(), n, d, d, true);
        add(x.at(), a.at(), n, d);
        ln("norm2");
        linear(w, p + "mlp.linear_fc1", b.at(), a.at(), n, 4304, d, true);
        bias(b.at(), nullptr, n, 4304, true);
        linear(w, p + "mlp.linear_fc2", a.at(), b.at(), n, d, 4304, true);
        add(x.at(), a.at(), n, d);
        if (i == 8 || i == 16 || i == 24)
            merger(i / 8 - 1);
    }
    merger(3);
}
} // namespace
vector<B> encode_text(const Options &o, const Prompt &p, const vector<Image> &imgs,
                      const vector<vector<unsigned char>> &second) {
    File f(o.models / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors");
    Prefetch prefetch(f, "model.layers.", 50);
    int n = p.ids.size(), m = (n + 127) / 128 * 128;
    auto *emb = (const int8_t *)f.get("model.embed_tokens.weight", 151936 * dim).data;
    auto *scale = f.get("model.embed_tokens.weight_scale", 151936 * 4).data;
    vector<B> host(n * dim);
    vector<float2> rope(n * 64);
    for (int i = 0; i < n; i++) {
        int id = p.ids[i];
        require(id >= 0 && id < 151936, "invalid token");
        float s;
        memcpy(&s, scale + 4 * id, 4);
        for (int j = 0; j < dim; j++)
            host[i * dim + j] = s * emb[id * dim + j];
        for (int j = 0; j < 64; j++)
            rope[i * 64 + j] = rotation(p.pos[i][j < 60 ? j % 3 : 0] * std::pow(5e6f, -j / 64.f));
    }
    Buffer x = upload(host), r = upload(rope), depth(imgs.empty() ? 0 : size_t(n) * dim * 6);
    if (!imgs.empty()) {
        Weights v(f, 1920 * MiB);
        for (size_t j = 0; j < imgs.size(); j++)
            vision(v, imgs[j], second.empty() || second.at(j).empty() ? nullptr : second[j].data(),
                   x.at() + p.starts[j] * dim, depth.at() + p.starts[j] * dim, n * dim);
    }
    Buffer deq(256 * MiB);
    Weights w(f, 264 * MiB);
    Buffer a(size_t(m) * ff * 2), b(a.bytes), tmp(a.bytes);
    for (int i = 0; i < 50; i++) {
        w.reset();
        prefetch.advance(i);
        string base = "model.layers." + to_string(i) + ".", att = base + "self_attn.";
        auto fp = [&](string key, int k, int d, B *out, const B *in) {
            FP4 mat(w, base + key, k, d, false);
            expand(deq.at(), mat);
            gemm(out, in, deq.at(), n, d, k);
        };
        norm(a.at(), x.at(), w.b(base + "input_layernorm.weight", dim), n, dim, 1e-6);
        fp("self_attn.q_proj", dim, 8192, b.at(), a.at());
        fp("self_attn.k_proj", dim, 1024, b.at() + m * 8192, a.at());
        fp("self_attn.v_proj", dim, 1024, b.at() + m * 9216, a.at());
        for (auto [offset, d] : {std::pair{0, 8192}, {8192, 1024}, {9216, 1024}})
            gpu(cudaMemcpy2DAsync(a.at() + offset, 10240 * 2, b.at() + m * offset, d * 2, d * 2, n,
                                  cudaMemcpyDeviceToDevice));
        qkv(b.at(), a.at(), w.b(att + "q_norm.weight", 128), w.b(att + "k_norm.weight", 128), r.at<float2>(), n,
            64, 8, 128, 64, 1e-6);
        attention(b.at(), b.at() + n * 8192, b.at() + n * 9216, a.at(), 1, n, 64, 8, 128, true);
        fp("self_attn.o_proj", 8192, dim, b.at(), a.at());
        add(x.at(), b.at(), n, dim);
        norm(a.at(), x.at(), w.b(base + "post_attention_layernorm.weight", dim), n, dim, 1e-6);
        fp("mlp.gate_proj", dim, ff, b.at(), a.at());
        fp("mlp.up_proj", dim, ff, tmp.at(), a.at());
        gated_product(a.at(), b.at(), tmp.at(), n * ff);
        fp("mlp.down_proj", ff, dim, b.at(), a.at());
        add(x.at(), b.at(), n, dim);
        if (i < 3)
            for (size_t j = 0; j < imgs.size(); j++) {
                int off = p.starts[j] * dim;
                add(x.at() + off, depth.at() + i * n * dim + off, imgs[j].w * imgs[j].h / 1024, dim);
            }
    }
    return download(x.at(), n * dim);
}
