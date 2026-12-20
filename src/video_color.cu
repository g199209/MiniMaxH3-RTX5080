#include "video_color.hpp"
#include <cuda_runtime.h>

namespace video {
namespace {
// BT.601 limited range. Each thread writes four luma samples and one
// interleaved chroma pair. Accumulate chroma before rounding.
template <typename Pixel>
__global__ void convert(const Pixel *rgb, int w, int h, uint8_t *y, int sy, uint8_t *uv, int suv) {
    int x = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    int row = (blockIdx.y * blockDim.y + threadIdx.y) * 2;
    if (x >= w || row >= h)
        return;
    int r = 0, g = 0, b = 0;
#pragma unroll
    for (int j = 0; j < 2; j++) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            Pixel p = rgb[(row + j) * w + x + i];
            r += p.x;
            g += p.y;
            b += p.z;
            y[(row + j) * sy + x + i] = 16 + ((8414 * p.x + 16519 * p.y + 3208 * p.z + 16384) >> 15);
        }
    }
    uv += (row / 2) * suv + x;
    uv[0] = 128 + ((-4857 * r - 9535 * g + 14392 * b + 65536) >> 17);
    uv[1] = 128 + ((14392 * r - 12052 * g - 2340 * b + 65536) >> 17);
}
__global__ void pack_rgba(const uchar3 *src, int pitch, uchar4 *dst, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < w && y < h) {
        uchar3 p = src[y * pitch + x];
        dst[y * w + x] = make_uchar4(p.x, p.y, p.z, 255);
    }
}
} // namespace
void crop_rgba(const uint8_t *rgb, int width, int height, uint8_t *rgba, int w, int h, cudaStream_t stream) {
    int origin = (height - h) / 2 * width + (width - w) / 2;
    pack_rgba<<<dim3((w + 31) / 32, (h + 7) / 8), dim3(32, 8), 0, stream>>>(
        reinterpret_cast<const uchar3 *>(rgb) + origin, width, reinterpret_cast<uchar4 *>(rgba), w, h);
}
void rgba_to_nv12(const uint8_t *rgba, int width, int height, uint8_t *y, int pitch_y, uint8_t *uv,
                  int pitch_uv, cudaStream_t stream) {
    convert<<<dim3((width + 63) / 64, (height + 15) / 16), dim3(32, 8), 0, stream>>>(
        reinterpret_cast<const uchar4 *>(rgba), width, height, y, pitch_y, uv, pitch_uv);
}
void rgb_to_nv12(const uint8_t *rgb, int width, int height, uint8_t *y, int pitch_y, uint8_t *uv, int pitch_uv,
                 cudaStream_t stream) {
    convert<<<dim3((width + 63) / 64, (height + 15) / 16), dim3(32, 8), 0, stream>>>(
        reinterpret_cast<const uchar3 *>(rgb), width, height, y, pitch_y, uv, pitch_uv);
}
} // namespace video
