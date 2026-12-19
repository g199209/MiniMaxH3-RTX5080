// Isolate the complete dense attention stage, including FP8 -> NVFP4 packing.
#include "h3.hpp"
#include <cuda_fp8.h>

namespace {
constexpr int width = 56 * 128;

__global__ void fill(__nv_fp8_e4m3 *qkv, size_t count) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    // Deterministic, nonuniform logits exercise the online softmax update.
    unsigned x = unsigned(i) * 1664525u + 1013904223u;
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    x ^= x >> 16;
    qkv[i] = __nv_fp8_e4m3(float(int(x)) * 0x1p-30f);
}

void measure(int rows, int iterations) {
    Buffer qkv(3ull * rows * width), scratch(fp4_workspace_bytes(rows)), output(2ull * rows * width);
    fill<<<(qkv.bytes + 255) / 256, 256>>>(qkv.at<__nv_fp8_e4m3>(), qkv.bytes);
    gpu(cudaGetLastError());
    auto run = [&] { attend_dit_qkv(output.at(), scratch.at(), qkv.at(), rows, true); };
    cudaEvent_t start, finish;
    gpu(cudaEventCreate(&start));
    gpu(cudaEventCreate(&finish));
    for (int i = 0; i < iterations; ++i)
        run();
    vector<float> times;
    for (int trial = 0; trial < 5; ++trial) {
        gpu(cudaEventRecord(start));
        for (int i = 0; i < iterations; ++i)
            run();
        gpu(cudaEventRecord(finish));
        gpu(cudaEventSynchronize(finish));
        float ms;
        gpu(cudaEventElapsedTime(&ms, start, finish));
        times.push_back(ms / iterations);
    }
    gpu(cudaEventDestroy(finish));
    gpu(cudaEventDestroy(start));
    std::sort(times.begin(), times.end());
    std::cout << "rows=" << rows << " median_ms=" << times[2] << " min_ms=" << times.front()
              << " max_ms=" << times.back() << '\n';
}
} // namespace

int main(int argc, char **argv) try {
    require(argc <= 2, "usage: bench_attention [rows]");
    if (argc == 1) {
        measure(4988, 64);
        measure(39932, 5);
    } else {
        int n = std::stoi(argv[1]);
        require(n >= 64 && n <= 131072, "expected 64..131072 rows");
        measure(n, n < 8192 ? 64 : 5);
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
