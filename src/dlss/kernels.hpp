#pragma once
#include <cstdint>
#include <cuda_runtime_api.h>

namespace video::nr {
void luminance(const uint8_t *rgba, int w, int h, uint8_t *dst, int stride, cudaStream_t stream);
void prepare(const uint8_t *rgba, float *current, float *history, float *motion, int w, int h, int grid_w,
             int grid_h, const uint8_t *flow, int stride, uint8_t *blend, cudaStream_t stream);
void publish(uint8_t *rgba, const float *output, float *history, int w, int h, int pitch, cudaStream_t stream);
} // namespace video::nr
