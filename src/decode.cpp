#include "h3.hpp"
#include "latent.hpp"
namespace {
constexpr int d = 1024, seq = 261;
void forward(Weights &w, B *x, B *a, B *b, float2 *r, int batch) {
    int n = batch * seq;
    for (int layer = 0; layer < 24; layer++) {
        string p = "decoder.transformer_blocks." + to_string(layer) + ".";
        norm(a, x, w.b(p + "norm1.weight", d), n, d);
        linear(w, p + "attn.to_qkv", b, a, n, d * 3, d, true);
        qkv(a, b, nullptr, nullptr, r, n, 16, 16, 64, 16, 0, true);
        attention(a, a + n * d, a + 2 * n * d, b, batch, seq, 16, 16, 64, false);
        linear(w, p + "attn.to_out", a, b, n, d, d, true);
        add(x, a, n, d, {}, w.b(p + "scale1", d));
        norm(b, x, w.b(p + "norm2.weight", d), n, d);
        linear(w, p + "ff.w1", a, b, n, 8192, d, true);
        glu(b, a, n, 4096);
        linear(w, p + "ff.w2", a, b, n, d, 4096, true);
        add(x, a, n, d, {}, w.b(p + "scale2", d));
    }
    norm(a, x, w.b("decoder.norm_out.weight", d), n, d, 1e-5, {}, w.b("decoder.norm_out.bias", d));
    linear(w, "decoder.proj_out", b, a, n, 768, d, true);
}
} // namespace
Image decode(const File &f, const vector<float> &z, int W, int H) {
    int w = W / 16, h = H / 16;
    auto ts = tiles(w, h);
    int batch = std::min(64, int(ts.size())), rows = batch * seq;
    Weights weights(f, 780 * MiB);
    Buffer x(rows * d * 2), a(rows * 8192 * 2), b(rows * 4096 * 2);
    vector<float2> rope(rows * 16);
    for (int i = 0; i < rows; i++) {
        int p = i % seq;
        for (int j = 0; j < 16; j++) {
            float coord = p >= 256 ? 0 : ((j < 8 ? p / 16 : p % 16) + .5f) / 8 - 1;
            rope[i * 16 + j] = rotation(6.2831853f * coord * std::pow(100.f, -(j % 8) / 8.f));
        }
    }
    auto r = upload(rope);
    vector<float> sum(W * H * 3), den(W * H);
    for (int from = 0; from < ts.size(); from += batch) {
        int count = std::min(batch, int(ts.size()) - from), n = count * seq;
        vector<B> patches(n * 24);
        for (int i = 0; i < count; i++)
            for (int p = 0; p < 256; p++)
                for (int c = 0; c < 24; c++) {
                    auto [u, v] = ts[from + i];
                    patches[(i * seq + p) * 24 + c] =
                        z[patchIndex(v + p / 16, u + p % 16, c, w)] * stdZ[c] + meanZ[c];
                }
        linear(weights, "post_quant_conv", a.at(), upload(patches).at(), n, 24, 24, true);
        linear(weights, "decoder.x_embedder", x.at(), a.at(), n, d, 24, true);
        auto *reg = weights.b("decoder.register_tokens", 4 * d);
        for (int i = 0; i < count; i++) {
            B *end = x.at() + (i * seq + 256) * d;
            gpu(cudaMemcpyAsync(end, reg, 4 * d * 2, cudaMemcpyDeviceToDevice));
            gpu(cudaMemsetAsync(end + 4 * d, 0, d * 2));
        }
        forward(weights, x.at(), a.at(), b.at(), r.at<float2>(), count);
        auto out = download(b.at(), n * 768);
        for (int i = 0; i < count; i++) {
            auto [u, v] = ts[from + i];
            for (int y = 0; y < 256; y++)
                for (int x = 0; x < 256; x++) {
                    int dst = (v * 16 + y) * W + u * 16 + x;
                    float wt = std::min({x + 1, 256 - x, 64}) * std::min({y + 1, 256 - y, 64});
                    int idx = (i * seq + y / 16 * 16 + x / 16) * 768 + y % 16 * 16 + x % 16;
                    for (int c = 0; c < 3; c++)
                        sum[3 * dst + c] += wt * float(out[idx + c * 256]);
                    den[dst] += wt;
                }
        }
    }
    Image img{W, H, vector<unsigned char>(sum.size())};
    for (size_t j = 0; j < sum.size(); j++) {
        float v = sum[j] / den[j / 3] * stdRGB[j % 3] + meanRGB[j % 3];
        if (!std::isfinite(v))
            throw std::runtime_error("non-finite VAE output");
        img.rgb[j] = std::clamp(v, 0.f, 1.f) * 255 + .5f;
    }
    return img;
}
