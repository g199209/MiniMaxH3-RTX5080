#include "kernels.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace video::nr {
namespace {
__global__ void grayscale(const uchar4 *pixels, int w, int h, uint8_t *dst, int stride) {
    int x = blockIdx.x * 32 + threadIdx.x, y = blockIdx.y * 8 + threadIdx.y;
    if (x >= w || y >= h)
        return;
    auto p = pixels[y * w + x];
    dst[y * stride + x] = (77 * p.x + 150 * p.y + 29 * p.z + 128) >> 8;
}

__global__ void inputs(const uchar4 *pixels, float4 *current, float4 *history, float4 *motion, int w, int h,
                       int grid_w, int grid_h, const uint8_t *flow, int stride, __half *blend) {
    int x = blockIdx.x * 32 + threadIdx.x, y = blockIdx.y * 8 + threadIdx.y;
    if (x >= w || y >= h)
        return;
    int k = y * w + x;
    uchar4 c = pixels[k];
    current[k] = make_float4(c.x / 255.f, c.y / 255.f, c.z / 255.f, 1.f);
    if (!k)
        *blend = __float2half(flow ? 1.f : 0.f);
    if (!flow) {
        history[k] = current[k];
        motion[k] = {};
        return;
    }

    // Bilinear interpolation between NVOFA grid centers. A grid cell covers
    // 2x2 input pixels and each S10.5 vector is in units of 1/32 input pixel.
    float u = (x + .5f) * grid_w / w - .5f, v = (y + .5f) * grid_h / h - .5f;
    int i = __float2int_rd(u), j = __float2int_rd(v);
    u -= i;
    v -= j;
    float sx = 0, sy = 0;
#pragma unroll
    for (int b = 0; b < 2; b++) {
        auto row = reinterpret_cast<const short2 *>(flow + min(grid_h - 1, max(j + b, 0)) * stride);
#pragma unroll
        for (int a = 0; a < 2; a++) {
            short2 q = row[min(grid_w - 1, max(i + a, 0))];
            float weight = (a ? u : 1 - u) * (b ? v : 1 - v);
            sx += weight * q.x;
            sy += weight * q.y;
        }
    }
    motion[k] = make_float4(sx * w / (64.f * grid_w), sy * h / (64.f * grid_h), 0, 0);
}

__global__ void display(uchar4 *dst, const float4 *src, float4 *history, int w, int h, int pitch) {
    int x = blockIdx.x * 32 + threadIdx.x, y = blockIdx.y * 8 + threadIdx.y;
    if (x >= w || y >= h)
        return;
    auto p = src[y * pitch + x];
    // Preserve the full precision result across both frame and VAE chunk boundaries.
    history[y * w + x] = p;
    dst[y * w + x] =
        make_uchar4(__float2int_rn(255.f * __saturatef(p.x)), __float2int_rn(255.f * __saturatef(p.y)),
                    __float2int_rn(255.f * __saturatef(p.z)), 255);
}

dim3 grid(int w, int h) { return dim3((w + 31) / 32, (h + 7) / 8); }
} // namespace
void luminance(const uint8_t *rgba, int w, int h, uint8_t *dst, int stride, cudaStream_t stream) {
    grayscale<<<grid(w, h), dim3(32, 8), 0, stream>>>(reinterpret_cast<const uchar4 *>(rgba), w, h, dst,
                                                      stride);
}
void prepare(const uint8_t *rgba, float *current, float *history, float *motion, int w, int h, int grid_w,
             int grid_h, const uint8_t *flow, int stride, uint8_t *blend, cudaStream_t stream) {
    inputs<<<grid(w, h), dim3(32, 8), 0, stream>>>(
        reinterpret_cast<const uchar4 *>(rgba), reinterpret_cast<float4 *>(current),
        reinterpret_cast<float4 *>(history), reinterpret_cast<float4 *>(motion), w, h, grid_w, grid_h, flow,
        stride, reinterpret_cast<__half *>(blend));
}
void publish(uint8_t *rgba, const float *output, float *history, int w, int h, int pitch, cudaStream_t stream) {
    display<<<grid(w, h), dim3(32, 8), 0, stream>>>(reinterpret_cast<uchar4 *>(rgba),
                                                    reinterpret_cast<const float4 *>(output),
                                                    reinterpret_cast<float4 *>(history), w, h, pitch);
}
} // namespace video::nr
