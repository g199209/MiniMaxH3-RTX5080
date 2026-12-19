#include "h3.hpp"
#include "latent.hpp"
namespace {
constexpr int d = 1024, seq = 261, max_tiles = 60;
void forward(Weights &w, B *x, B *a, B *b, float2 *r, int batch) {
    int n = batch * seq;
    for (int layer = 0; layer < 24; layer++) {
        string p = "decoder.transformer_blocks." + to_string(layer) + ".";
        norm(a, x, w.b(p + "norm1.weight", d), n, d);
        linear(w, p + "attn.to_qkv", b, a, n, d * 3, d, true);
        qkv(a, b, nullptr, nullptr, r, n, 16, 16, 64, 16, 1e-5, true);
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
// Keep patch unpacking and overlap blending on the device. Each pixel has
// one writer per covering tile, including when the last stride is shorter.
struct Statistics {
    float mean[24], scale[24];
};
__global__ void gather(B *rows, const float *z, const Tile *tiles, int width, Statistics stats) {
    int tile = blockIdx.x / 256, p = blockIdx.x % 256;
    int x = tiles[tile].x + p % 16, y = tiles[tile].y + p / 16, c = threadIdx.x;
    int j = ((y / 2) * (width / 2) + x / 2) * 96 + 4 * c + (y % 2) * 2 + x % 2;
    rows[(tile * seq + p) * 24 + c] = fmaf(z[j], stats.scale[c], stats.mean[c]);
}
__global__ void suffix(B *x, const B *reg) {
    int k = threadIdx.x + blockIdx.y * 256;
    x[(blockIdx.x * seq + 256) * d + k] = k < 4 * d ? reg[k] : B(0.f);
}
__global__ void blend(float4 *canvas, const B *pixels, const Tile *origins, int W) {
    int t = blockIdx.y, px = threadIdx.x, y = blockIdx.x;
    int start = (origins[t].y * 16 + y) * W + origins[t].x * 16;
    int index = (t * seq + (y / 16) * 16 + px / 16) * 768 + (y % 16) * 16 + px % 16;
    float wt = min(64, min(px + 1, 256 - px)) * min(64, min(y + 1, 256 - y));
    atomicAdd(canvas + start + px, make_float4(wt * float(pixels[index]), wt * float(pixels[index + 256]),
                                               wt * float(pixels[index + 512]), wt));
}
__device__ unsigned char to_rgb(float v) { return (unsigned char)(fminf(1.f, fmaxf(0.f, v)) * 255.f + .5f); }
__global__ void finish(uchar3 *rgb, const float4 *canvas, int n, int *bad, float3 scale, float3 mean) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        auto p = canvas[i];
        if (!isfinite(p.x + p.y + p.z) || p.w <= 0)
            atomicExch(bad, 1);
        rgb[i] = make_uchar3(to_rgb(p.x / p.w * scale.x + mean.x), to_rgb(p.y / p.w * scale.y + mean.y),
                             to_rgb(p.z / p.w * scale.z + mean.z));
    }
}

size_t intermediate_bytes(int rows) { return size_t(rows) * (d + 8192 + 4096) * sizeof(B); }
} // namespace

size_t decode_extra_bytes(int W, int H, size_t reusable) {
    int rows = seq * std::min(max_tiles, int(tiles(W / 16, H / 16).size()));
    size_t bytes = intermediate_bytes(rows);
    // RGB, float4 accumulation, latent, tile metadata and cuDNN headroom.
    return decoder_weights + size_t(W) * H * 20 + 64 * MiB + (bytes > reusable ? bytes : 0);
}
Image decode(Weights &weights, const vector<float> &z, int W, int H, const Buffer *reuse) {
    int w = W / 16, h = H / 16;
    auto ts = tiles(w, h);
    int batch = std::min(max_tiles, int(ts.size())), rows = batch * seq;

    // The DiT MLP workspace is idle between seeds. Its contents are
    // overwritten by the next projection, so no save/restore is needed.
    size_t bytes = intermediate_bytes(rows);
    Buffer separate(reuse && reuse->bytes >= bytes ? 0 : bytes);
    B *x = separate.ptr ? separate.at() : reuse->at();
    B *a = x + rows * d;
    B *b = a + rows * 8192;
    vector<float2> rope(rows * 16);
    for (int i = 0; i < rows; i++) {
        int p = i % seq;
        for (int j = 0; j < 16; j++) {
            float coord = p >= 256 ? 0 : ((j < 8 ? p / 16 : p % 16) + .5f) / 8 - 1;
            rope[i * 16 + j] = rotation(6.2831853f * coord * std::pow(100.f, -(j % 8) / 8.f));
        }
    }
    auto r = upload(rope);
    auto raw = upload(z), origins = upload(ts);
    Buffer canvas(size_t(W) * H * sizeof(float4)), pixels(W * H * 3), bad(4), patches(rows * 24 * 2);
    gpu(cudaMemset(canvas.ptr, 0, canvas.bytes));
    gpu(cudaMemset(bad.ptr, 0, 4));
    Statistics stats;
    std::copy_n(meanZ, 24, stats.mean);
    std::copy_n(stdZ, 24, stats.scale);
    for (int from = 0; from < int(ts.size()); from += batch) {
        int count = std::min(batch, int(ts.size()) - from), n = count * seq;
        gpu(cudaMemsetAsync(patches.ptr, 0, patches.bytes));
        gather<<<count * 256, 24>>>(patches.at(), raw.at<float>(), origins.at<Tile>() + from, w, stats);
        linear(weights, "post_quant_conv", a, patches.at(), n, 24, 24, true);
        linear(weights, "decoder.x_embedder", x, a, n, d, 24, true);
        auto *reg = weights.b("decoder.register_tokens", 4 * d);
        suffix<<<dim3(count, 20), 256>>>(x, reg);
        forward(weights, x, a, b, r.at<float2>(), count);
        blend<<<dim3(256, count), 256>>>(canvas.at<float4>(), b, origins.at<Tile>() + from, W);
    }
    finish<<<(W * H + 255) / 256, 256>>>(pixels.at<uchar3>(), canvas.at<float4>(), W * H, bad.at<int>(),
                                         {stdRGB[0], stdRGB[1], stdRGB[2]},
                                         {meanRGB[0], meanRGB[1], meanRGB[2]});
    gpu(cudaGetLastError());
    require(download(bad.at<int>(), 1).front() == 0, "invalid VAE output");
    return {W, H, download(pixels.at<unsigned char>(), W * H * 3)};
}
