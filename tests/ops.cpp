#include "h3.hpp"
int main() {
    for (auto [n, h, kv, d] :
         {std::array{23, 64, 8, 128}, {2077, 56, 56, 128}, {261, 16, 16, 64}, {1024, 16, 16, 72}}) {
        Buffer a(n * h * d * 2), b(a.bytes);
        gpu(cudaMemset(a.ptr, 0, a.bytes));
        attention(a.ptr, a.ptr, a.ptr, b.ptr, 1, n, h, kv, d, h != kv);
        gpu(cudaDeviceSynchronize());
        std::cerr << "SDPA n=" << n << " ok\n";
    }
}
