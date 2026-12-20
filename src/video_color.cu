#include "video_color.hpp"
#include <cuda_runtime.h>

namespace video {
namespace {
// BT.601 limited range. Each thread writes four luma samples and one
// interleaved chroma pair. Accumulate chroma before rounding.
__global__ void convert(const uchar3 *rgb, int w, int h, uint8_t *y, int sy, uint8_t *uv, int suv) {
    int x = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    int row = (blockIdx.y * blockDim.y + threadIdx.y) * 2;
    if (x >= w || row >= h)
        return;
    int r = 0, g = 0, b = 0;
#pragma unroll
    for (int j = 0; j < 2; j++) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            uchar3 p = rgb[(row + j) * w + x + i];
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
} // namespace
void rgb_to_nv12(const uint8_t *rgb, int width, int height, uint8_t *y, int pitch_y, uint8_t *uv, int pitch_uv,
                 cudaStream_t stream) {
    convert<<<dim3((width + 63) / 64, (height + 15) / 16), dim3(32, 8), 0, stream>>>(
        reinterpret_cast<const uchar3 *>(rgb), width, height, y, pitch_y, uv, pitch_uv);
}
} // namespace video
