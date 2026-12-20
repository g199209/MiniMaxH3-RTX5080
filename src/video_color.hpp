#pragma once
#include <cstdint>
#include <cuda_runtime_api.h>

namespace video {
void crop_rgba(const uint8_t *rgb, int width, int height, uint8_t *rgba, int crop_width, int crop_height,
               cudaStream_t stream);
void rgba_to_nv12(const uint8_t *rgba, int width, int height, uint8_t *y, int pitch_y, uint8_t *uv,
                  int pitch_uv, cudaStream_t stream);
void rgb_to_nv12(const uint8_t *rgb, int width, int height, uint8_t *y, int pitch_y, uint8_t *uv, int pitch_uv,
                 cudaStream_t stream);
} // namespace video
