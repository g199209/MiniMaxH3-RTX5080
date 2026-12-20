#pragma once
#include <cstdint>
#include <cuda_runtime_api.h>

namespace video {
void rgb_to_nv12(const uint8_t *rgb, int width, int height, uint8_t *y, int pitch_y, uint8_t *uv, int pitch_uv,
                 cudaStream_t stream);
}
