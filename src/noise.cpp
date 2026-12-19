#include "h3.hpp"
#include "latent.hpp"
#include <numbers>
#include <random>
namespace {
// Random123 Philox4x32-10. The counter counts groups of four samples in
// channel-major order, independent of the DiT's 2x2 patch storage.
std::array<unsigned, 4> philox(unsigned counter, uint64_t seed) {
    std::array<unsigned, 4> v{counter, 0, 0, 0};
    unsigned lo = seed, hi = seed >> 32;
    for (int i = 0; i < 10; i++) {
        uint64_t left = 0xd2511f53ull * v[0], right = 0xcd9e8d57ull * v[2];
        v = {unsigned(right >> 32) ^ lo ^ v[1], unsigned(right), unsigned(left >> 32) ^ hi ^ v[3],
             unsigned(left)};
        lo += 0x9e3779b9u;
        hi += 0xbb67ae85u;
    }
    return v;
}
} // namespace
vector<float> initial_noise(int w, int h, uint64_t seed, bool use_philox) {
    vector<float> z(w * h * 24);
    if (!use_philox) {
        std::mt19937_64 gen(seed);
        std::normal_distribution<float> normal;
        for (auto &x : z)
            x = normal(gen);
        return z;
    }
    auto set = [&](int index, float val) { z[patchIndex(index / w % h, index % w, index / (w * h), w)] = val; };
    for (unsigned i = 0; i < z.size(); i += 4) {
        auto words = philox(i / 4, seed);
        for (int j : {0, 2}) {
            float u = (float(words[j] >> 9) + .5f) * 0x1p-23f;
            float theta = float(words[j + 1] >> 8) * 0x1p-24f * (2 * std::numbers::pi_v<float>);
            float magnitude = std::sqrt(-2.f * std::log(u));
            set(i + j, magnitude * std::cos(theta));
            set(i + j + 1, magnitude * std::sin(theta));
        }
    }
    return z;
}
