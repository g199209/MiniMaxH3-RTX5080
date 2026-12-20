#pragma once
#include <cstdint>
#include <cuda_runtime_api.h>

namespace video {
// One instance per clip, on the same stream as VSR and NV12 conversion.
struct Dlss {
    virtual ~Dlss() = default;
    virtual void render(const uint8_t *cropped, uint8_t *upscaled) = 0;
};
extern "C" Dlss *h3_create_dlss(const char *weights, int width, int height, int out_width, int out_height,
                                cudaStream_t stream);
} // namespace video
