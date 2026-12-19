#include "h3.hpp"
#include <cuda_fp4.h>
#include <cuda_fp8.h>
namespace {
__device__ float sum32(float v) {
    for (int t = 16; t; t /= 2)
        v += __shfl_xor_sync(0xffffffff, v, t);
    return v;
}
__device__ float sum256(float a) {
    __shared__ float sums[8];
    a = sum32(a);
    __syncthreads();
    if (threadIdx.x % 32 == 0)
        sums[threadIdx.x / 32] = a;
    __syncthreads();
    return sum32(threadIdx.x % 32 < 8 ? sums[threadIdx.x % 32] : 0);
}
__global__ void normalize(B *y, const B *x, const B *w, int d, float eps, Mod mod, const B *bias) {
    int row = blockIdx.x;
    x += row * d;
    y += row * d;
    float a = 0, b = 0;
    for (int c = threadIdx.x; c < d; c += 256) {
        float f = x[c];
        a += f * f;
        if (bias)
            b += f;
    }
    float mean = bias ? sum256(b) / d : 0;
    float inv = rsqrtf(fmaxf(0, sum256(a) / d - mean * mean) + eps);
    const float *delta = mod.ada ? mod.ada + mod.tags[row] * 6 * d : nullptr;
    for (int c = threadIdx.x; c < d; c += 256) {
        float v = (float(x[c]) - mean) * inv * float(w[c]);
        if (bias)
            v += float(bias[c]);
        if (delta)
            v = v * (1 + delta[d + c]) + delta[c];
        y[c] = v;
    }
}
__global__ void residual(B *x, const B *y, int n, int d, Mod mod, const B *scale) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        int c = i % d;
        float s = mod.ada ? mod.ada[mod.tags[i / d] * 6 * d + c] : (scale ? float(scale[c]) : 1.f);
        x[i] = fmaf(s, float(y[i]), float(x[i]));
    }
}
__global__ void offset(B *x, const B *b, int n, int d, bool gelu) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        float a = float(x[i]) + (b ? float(b[i % d]) : 0);
        x[i] = gelu ? 0.5f * a * (1 + tanhf(.79788456f * a * (1 + .044715f * a * a))) : a;
    }
}
__global__ void swiglu(B *y, const B *x, int n, int d) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        int j = i + (i / d) * d;
        float a = x[j];
        y[i] = a * float(x[j + d]) / (1 + __expf(-a));
    }
}
__global__ void transpose_heads(B *out, const B *input, const B *qn, const B *kn, const float2 *rope, int n,
                                int h, int kv, int d, int pairs, float eps, bool interleaved) {
    int j = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    int heads = h + 2 * kv, r = j / heads, u = j % heads;
    if (r >= n)
        return;
    int t = (u >= h) + (u >= h + kv), local = u - (t ? h : 0) - (t == 2 ? kv : 0);
    int head = interleaved ? local * 3 + t : u;
    const B *x = input + (r * heads + head) * d;
    B *y = out + ((t == 0 ? r * h : (h + (t - 1) * kv) * n + r * kv) + local) * d;
    const B *w = t == 0 ? qn : kn;
    if (t == 2) {
        for (int c = lane; c < d; c += 32)
            y[c] = x[c];
        return;
    }
    float f = 0;
    if (w || eps > 0)
        for (int c = lane; c < d; c += 32)
            f += float(x[c]) * float(x[c]);
    float inv = (w || eps > 0) ? rsqrtf(sum32(f) / d + eps) : 1;
    for (int c = lane; c < pairs; c += 32) {
        float a = float(x[c]) * inv * (w ? float(w[c]) : 1),
              b = float(x[c + pairs]) * inv * (w ? float(w[c + pairs]) : 1);
        float2 cs = rope[r * pairs + c];
        y[c] = cs.x * a - cs.y * b;
        y[c + pairs] = cs.y * a + cs.x * b;
    }
    for (int c = 2 * pairs + lane; c < d; c += 32)
        y[c] = float(x[c]) * inv * (w ? float(w[c]) : 1);
}
__global__ void castbf(B *out, const void *x, int n, bool half) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n)
        out[i] = half ? float(((const __half *)x)[i]) : ((const float *)x)[i];
}
// cuBLASLt VEC16_UE4M3 uses 128-row x 4-scale tiles.
__device__ int sfindex(int r, int s, int cols) {
    return (r / 128) * 128 * cols + (s / 4) * 512 + (r % 32) * 16 + ((r / 32) % 4) * 4 + s % 4;
}
__global__ void pack_scales(unsigned char *out, const unsigned char *in, int n, int cols) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n)
        out[sfindex(i / cols, i % cols, cols)] = in[i];
}
template <bool gated>
__global__ void pack4(uint64_t *out, unsigned char *sf, const B *x, const B *smooth, int n, int cols, B *raw) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n)
        return;
    int c = i % cols;
    alignas(16) B vals[16], sc[16], up[16];
    int index = gated ? i + i / cols * cols : i;
#pragma unroll
    for (int j = 0; j < 2; j++) {
        ((uint4 *)vals)[j] = ((const uint4 *)x)[2 * index + j];
        ((uint4 *)sc)[j] = ((const uint4 *)smooth)[2 * c + j];
        if constexpr (gated)
            ((uint4 *)up)[j] = ((const uint4 *)x)[2 * (index + cols) + j];
    }
    float v[16], peak = 0;
#pragma unroll
    for (int j = 0; j < 16; j++) {
        float a = vals[j];
        if constexpr (gated) {
            vals[j] = a * float(up[j]) / (1.f + __expf(-a));
            a = vals[j];
        }
        v[j] = __fdividef(a, float(sc[j]));
        peak = fmaxf(peak, fabsf(v[j]));
    }
    if constexpr (gated) {
        ((uint4 *)raw)[i * 2] = ((uint4 *)vals)[0];
        ((uint4 *)raw)[i * 2 + 1] = ((uint4 *)vals)[1];
    }
    __nv_fp8_e4m3 scale(fmaxf(peak * (1.f / 6), 1.f / 512));
    sf[sfindex(i / cols, c, cols)] = scale.__x;
    float inv = 1.f / float(scale);
    uint64_t bits = 0;
#pragma unroll
    for (int j = 0; j < 16; j += 2)
        bits |= uint64_t(__nv_cvt_float2_to_fp4x2(make_float2(v[j] * inv, v[j + 1] * inv), __NV_E2M1,
                                                  cudaRoundNearest))
                << (j * 4);
    out[i] = bits;
}
__global__ void fold(B *x, const B *s, int n, int k) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n)
        x[i] = float(x[i]) / float(s[i % k]);
}
} // namespace
void fold_down(B *x, const B *s, int k) { fold<<<k / 8, 256>>>(x, s, 32 * k, k); }
void norm(B *y, const B *x, const B *w, int m, int d, float eps, Mod mod, const B *b) {
    normalize<<<m, 256>>>(y, x, w, d, eps, mod, b);
}
void add(B *x, const B *y, int m, int d, Mod mod, const B *s) {
    residual<<<(m * d + 255) / 256, 256>>>(x, y, m * d, d, mod, s);
}
void bias(B *x, const B *b, int m, int d, bool g) { offset<<<(m * d + 255) / 256, 256>>>(x, b, m * d, d, g); }
void glu(B *y, const B *x, int m, int d) { swiglu<<<(m * d + 255) / 256, 256>>>(y, x, m * d, d); }
void qkv(B *y, const B *x, const B *q, const B *k, const float2 *r, int n, int h, int kv, int d, int p,
         float eps, bool inter) {
    transpose_heads<<<(n * (h + kv * 2) + 3) / 4, 128>>>(y, x, q, k, r, n, h, kv, d, p, eps, inter);
}
void convert(B *y, const void *x, int n, bool h) { castbf<<<(n + 255) / 256, 256>>>(y, x, n, h); }
void swizzle(void *y, const void *x, int n, int k) {
    pack_scales<<<(n * k / 16 + 255) / 256, 256>>>((unsigned char *)y, (const unsigned char *)x, n * k / 16,
                                                   k / 16);
}
void quant(void *out, void *sc, const B *x, const B *s, int m, int k, B *raw) {
    int blocks = (m * k / 16 + 255) / 256;
    if (raw)
        pack4<true><<<blocks, 256>>>((uint64_t *)out, (unsigned char *)sc, x, s, m * k / 16, k / 16, raw);
    else
        pack4<false><<<blocks, 256>>>((uint64_t *)out, (unsigned char *)sc, x, s, m * k / 16, k / 16, nullptr);
}
__global__ void product_kernel(B *y, const B *a, const B *b, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        float v = a[i];
        y[i] = float(b[i]) * v / (1 + __expf(-v));
    }
}
void gated_product(B *y, const B *a, const B *b, int n) {
    product_kernel<<<(n + 255) / 256, 256>>>(y, a, b, n);
}
__global__ void ada_kernel(float *out, const __half *w, const B *b, const float *curve, int groups, int step) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int j = groups == 1 ? i : i % (12 * 5376);
    float v = b[j];
    for (int k = 0; k < 8; k++)
        v += float(w[j * 8 + k]) * curve[k + (i >= 12 * 5376 ? (6 - step) * 8 : 0)];
    out[i] = v;
}
void project_ada(float *out, const void *w, const B *b, const float *curve, int groups, int step) {
    ada_kernel<<<(groups == 1 ? 2 : 18) * 5376 / 256, 256>>>(out, (const __half *)w, b, curve, groups, step);
}
__global__ void expand_kernel(B *out, const unsigned char *codes, const unsigned char *scales, const B *pre,
                              int k, int count, float alpha) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= count)
        return;
    int c = i % k;
    __nv_fp8_e4m3 sf;
    sf.__x = scales[sfindex(i / k, c / 16, k / 16)];
    constexpr float levels[] = {0, .5, 1, 1.5, 2, 3, 4, 6};
    int code = (codes[i / 2] >> (4 * (1 - i % 2))) & 15;
    out[i] = alpha * float(sf) * levels[code & 7] * (code & 8 ? -1.f : 1.f) * (pre ? float(pre[c]) : 1.f);
}
void expand(B *out, const FP4 &f) {
    expand_kernel<<<f.k * f.n / 256, 256>>>(out, (const unsigned char *)f.weight,
                                            (const unsigned char *)f.scales, f.smooth, f.k, f.k * f.n, f.alpha);
}
namespace {
// One warp owns a 128-d head. The first 96 components of the vector form
// 48 complex pairs, the remaining 32 pass through the rotation unchanged.
__global__ void prepare8(unsigned *dst, const B *src, const B *qn, const B *kn, const float2 *rope, int n) {
    int warp = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    int row = warp / 168, which = warp / 56 % 3, h = warp % 56;
    if (row >= n)
        return;
    uint2 raw = ((const uint2 *)src)[warp * 32 + lane];
    auto data = (B *)&raw;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; j++)
        v[j] = data[j];
    if (which != 2) {
        float ss = 0;
#pragma unroll
        for (int j = 0; j < 4; j++)
            ss += v[j] * v[j];
        float scale = rsqrtf(sum32(ss) * (1.f / 128) + 1e-5f);
        uint2 coeff = ((const uint2 *)(which ? kn : qn))[lane];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float a = v[j] * scale * float(((B *)&coeff)[j]);
            float other = __shfl_sync(0xffffffff, a, lane < 12 ? lane + 12 : lane - 12);
            if (lane < 24) {
                auto z = rope[row * 48 + lane % 12 * 4 + j];
                a = a * z.x + (lane < 12 ? -other : other) * z.y;
            }
            v[j] = a;
        }
    }
    dst[((which * n + row) * 56 + h) * 32 + lane] = __nv_fp8x4_e4m3(make_float4(v[0], v[1], v[2], v[3])).__x;
}
__global__ void widen8(B *out, const __nv_fp8x4_e4m3 *in, int count) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < count) {
        float4 v = in[i].operator float4();
        uint2 packed;
        B *d = (B *)&packed;
        d[0] = v.x;
        d[1] = v.y;
        d[2] = v.z;
        d[3] = v.w;
        ((uint2 *)out)[i] = packed;
    }
}
} // namespace
void attn8(void *, void *, void *, void *, int);
void dit_attn(B *out, B *src, B *buf, const B *qn, const B *kn, const float2 *r, int n) {
    auto *p = (unsigned char *)buf;
    prepare8<<<n * 42, 128>>>((unsigned *)p, src, qn, kn, r, n);
    int size = n * 7168;
    attn8(p, p + size, p + 2 * size, src, n);
    widen8<<<size / 1024, 256>>>(out, (const __nv_fp8x4_e4m3 *)src, size / 4);
}
