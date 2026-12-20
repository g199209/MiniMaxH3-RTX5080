#pragma once
#include <cstdint>
#include <cuda_runtime_api.h>

namespace h3media {
// Decoder::decode emits on the calling thread. Device RGB is borrowed only
// for the duration of submit, on the supplied CUDA stream.
struct FrameSink {
    virtual void submit(const std::uint8_t *rgb, int first, int count, int total, int width, int height,
                        cudaStream_t stream) = 0;
};
inline thread_local FrameSink *sink = nullptr;

struct Scope {
    FrameSink *previous = sink;
    explicit Scope(FrameSink *current) { sink = current; }
    ~Scope() { sink = previous; }
    Scope(const Scope &) = delete;
    Scope &operator=(const Scope &) = delete;
};
} // namespace h3media
