#include "h3.hpp"
#include "latent.hpp"
#include <cudnn.h>
namespace {
void ck(cudnnStatus_t s) {
    if (s != CUDNN_STATUS_SUCCESS)
        throw std::runtime_error(cudnnGetErrorString(s));
}
// A causal Conv3d sees only the last temporal slice on a single frame.
__global__ void filter(B *dst, const __half *src, int ch, int side, int count) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < count) {
        int plane = side * side, idx = i / ch;
        dst[i] = float(src[((idx / plane * ch + i % ch) * side + side - 1) * plane + idx % plane]);
    }
}
__global__ void normalize_silu(B *y, const B *x, const B *gamma, const B *beta, int area, int ch) {
    int group = blockIdx.x % 32, n = blockIdx.x / 32, width = ch / 32;
    int base = n * area * ch + group * width;
    float a = 0, b = 0;
    for (int i = threadIdx.x; i < area * width; i += 256) {
        float v = x[base + (i / width) * ch + i % width];
        a += v;
        b += v * v;
    }
    __shared__ float2 tmp[256];
    tmp[threadIdx.x] = {a, b};
    __syncthreads();
    for (int t = 128; t > 0; t /= 2) {
        if (threadIdx.x < t) {
            tmp[threadIdx.x].x += tmp[threadIdx.x + t].x;
            tmp[threadIdx.x].y += tmp[threadIdx.x + t].y;
        }
        __syncthreads();
    }
    float mean = tmp[0].x / (area * width),
          inv = rsqrtf(fmaxf(0, tmp[0].y / (area * width) - mean * mean) + 1e-6f);
    for (int i = threadIdx.x; i < area * width; i += 256) {
        int j = base + (i / width) * ch + i % width, k = group * width + i % width;
        float v = (float(x[j]) - mean) * inv * float(gamma[k]) + float(beta[k]);
        y[j] = v / (1 + __expf(-v));
    }
}
__global__ void pad_right(B *y, const B *x, int s, int ch, int count) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < count) {
        int r = i / ch, u = r % (s + 1), v = r / (s + 1) % (s + 1), b = r / ((s + 1) * (s + 1));
        y[i] = (u == s || v == s) ? B(0.f) : x[((b * s + v) * s + u) * ch + i % ch];
    }
}
struct Conv {
    cudnnHandle_t handle;
    cudnnTensorDescriptor_t input, output;
    cudnnFilterDescriptor_t kernel;
    cudnnConvolutionDescriptor_t op;
    Buffer scratch{64 * MiB};
    Weights store;
    Conv(const File &f) : store(f, 160 * MiB) {
        ck(cudnnCreate(&handle));
        ck(cudnnCreateTensorDescriptor(&input));
        ck(cudnnCreateTensorDescriptor(&output));
        ck(cudnnCreateFilterDescriptor(&kernel));
        ck(cudnnCreateConvolutionDescriptor(&op));
    }
    ~Conv() {
        cudnnDestroyConvolutionDescriptor(op);
        cudnnDestroyFilterDescriptor(kernel);
        cudnnDestroyTensorDescriptor(output);
        cudnnDestroyTensorDescriptor(input);
        cudnnDestroy(handle);
    }
    void call(string p, B *y, const B *x, int batch, int size, int ch, int k, int side = 3, int stride = 1) {
        int n = size + (stride == 2), m = size / stride, pad = stride == 2 ? 0 : side / 2;
        auto key = p + ".weight";
        if (!store.map.contains(key)) {
            int count = k * ch * side * side;
            B *data = (B *)store.alloc(count * 2);
            size_t bytes = size_t(count) * 2 * side;
            Buffer src(bytes);
            gpu(cudaMemcpy(src.ptr, store.file.get(key, bytes).data, bytes, cudaMemcpyHostToDevice));
            filter<<<(count + 255) / 256, 256>>>(data, src.at<__half>(), ch, side, count);
            store.map[key] = data;
        }
        ck(cudnnSetTensor4dDescriptor(input, CUDNN_TENSOR_NHWC, CUDNN_DATA_BFLOAT16, batch, ch, n, n));
        ck(cudnnSetTensor4dDescriptor(output, CUDNN_TENSOR_NHWC, CUDNN_DATA_BFLOAT16, batch, k, m, m));
        ck(cudnnSetFilter4dDescriptor(kernel, CUDNN_DATA_BFLOAT16, CUDNN_TENSOR_NHWC, k, ch, side, side));
        ck(cudnnSetConvolution2dDescriptor(op, pad, pad, stride, stride, 1, 1, CUDNN_CROSS_CORRELATION,
                                           CUDNN_DATA_FLOAT));
        ck(cudnnSetConvolutionMathType(op, CUDNN_TENSOR_OP_MATH));
        float one = 1, zero = 0;
        ck(cudnnConvolutionForward(handle, &one, input, x, kernel, store.map.at(key), op,
                                   CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM, scratch.ptr, scratch.bytes,
                                   &zero, output, y));
        bias(y, store.b(p + ".bias", k), batch * m * m, k);
    }
    void run(B *x, B *mid, B *prep, B *skip, int batch) {
        int s = 256, ch = 128;
        auto normalize = [&](B *src, string p, int d) {
            auto *g = store.b(p + ".weight", d);
            auto *b = store.b(p + ".bias", d);
            normalize_silu<<<batch * 32, 256>>>(prep, src, g, b, s * s, d);
        };
        call("encoder.conv_in", x, mid, batch, s, 3, 128);
        constexpr int channels[] = {128, 256, 256, 512, 512, 1024};
        for (int l = 0; l < 6; l++) {
            string layer = "encoder.down." + to_string(l) + ".";
            int k = channels[l];
            for (int j = 0; j < 2; j++) {
                string p = layer + "block." + to_string(j) + ".";
                normalize(x, p + "norm1", ch);
                call(p + "conv1", mid, prep, batch, s, ch, k);
                B *res = x;
                if (ch != k) {
                    call(p + "nin_shortcut", skip, x, batch, s, ch, k, 1);
                    res = skip;
                }
                normalize(mid, p + "norm2", k);
                call(p + "conv2", mid, prep, batch, s, k, k);
                add(mid, res, batch * s * s, k);
                std::swap(x, mid);
                ch = k;
            }
            if (l < 4) {
                int count = batch * (s + 1) * (s + 1) * k;
                pad_right<<<(count + 255) / 256, 256>>>(prep, x, s, k, count);
                call(layer + "downsample.conv", mid, prep, batch, s, k, k, 3, 2);
                std::swap(x, mid);
                s /= 2;
            }
        }
        normalize(x, "encoder.norm_out", ch);
        call("encoder.conv_out", mid, prep, batch, s, ch, 48);
        call("quant_conv", x, mid, batch, s, 48, 48, 1);
    }
};
} // namespace
vector<B> encode_image(const File &f, const Image &img) {
    int w = img.w / 16, h = img.h / 16;
    auto list = tiles(w, h);
    constexpr int maxBatch = 12;
    Conv conv(f);
    Buffer x(maxBatch * 256 * 256 * 128 * 2), tmp(x.bytes), prep(maxBatch * 257 * 257 * 128 * 2),
        skip(x.bytes / 2);
    vector<float> sum(w * h * 24), den(w * h);
    for (int off = 0; off < int(list.size()); off += maxBatch) {
        int count = std::min(maxBatch, int(list.size()) - off);
        vector<B> src(count * 256 * 256 * 3);
        for (int t = 0; t < count; t++) {
            auto [u, v] = list[off + t];
            for (int y = 0; y < 256; y++)
                for (int x = 0; x < 256; x++)
                    for (int c = 0; c < 3; c++) {
                        float a = img.rgb[((v * 16 + y) * img.w + u * 16 + x) * 3 + c] / 255.f;
                        src[((t * 256 + y) * 256 + x) * 3 + c] = (a - meanRGB[c]) / stdRGB[c];
                    }
        }
        gpu(cudaMemcpy(tmp.ptr, src.data(), src.size() * 2, cudaMemcpyHostToDevice));
        conv.run(x.at(), tmp.at(), prep.at(), skip.at(), count);
        auto z = download(x.at(), count * 256 * 48);
        for (int t = 0; t < count; t++) {
            auto [u, v] = list[off + t];
            for (int i = 0; i < 256; i++) {
                int a = i / 16, b = i % 16, idx = (v + a) * w + u + b;
                float wt = std::min({a + 1, 16 - a, 4}) * std::min({b + 1, 16 - b, 4});
                den[idx] += wt;
                for (int c = 0; c < 24; c++)
                    sum[idx * 24 + c] += wt * float(z[(t * 256 + i) * 48 + c]);
            }
        }
    }
    vector<B> result(sum.size());
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            for (int c = 0; c < 24; c++) {
                int i = y * w + x;
                result[patchIndex(y, x, c, w)] = (sum[i * 24 + c] / den[i] - meanZ[c]) / stdZ[c];
            }
    return result;
}
