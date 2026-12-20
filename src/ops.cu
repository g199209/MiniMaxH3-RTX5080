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
// A warp covers a 16x32 subtile of the head. Producer and consumer
// have different lane layouts, so exchange the FP32 residual in shared memory.
__device__ unsigned rank_word(const B *p, int row, int slice) {
    return ((const unsigned *)p)[16 * row + slice * 4 + threadIdx.x % 4];
}
__device__ void head_correction(float *tile, const B *low, const B *up, int rows) {
    int row = (threadIdx.x / 4) % 8;
    int warp = threadIdx.x / 32;
    int r = blockIdx.y * 16 + row;
    unsigned a[2][4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
        a[k / 2][(k % 2) * 2] = rank_word(low, min(rows - 1, r), k);
        a[k / 2][(k % 2) * 2 + 1] = rank_word(low, min(rows - 1, r + 8), k);
    }
#pragma unroll
    for (int sub = 0; sub < 4; sub++) {
        int col = warp * 32 + sub * 8;
        float accum[4] = {};
#pragma unroll
        for (int k = 0; k < 2; k++) {
            unsigned b0 = rank_word(up, col + row, k * 2);
            unsigned b1 = rank_word(up, col + row, k * 2 + 1);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                         "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                         : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
                         : "r"(a[k][0]), "r"(a[k][1]), "r"(a[k][2]), "r"(a[k][3]), "r"(b0), "r"(b1));
        }
        int offset = row * 128 + (col ^ (row * 8)) + (threadIdx.x % 4) * 2;
        *reinterpret_cast<float2 *>(tile + offset) = make_float2(accum[0], accum[1]);
        *reinterpret_cast<float2 *>(tile + offset + 8 * 128) = make_float2(accum[2], accum[3]);
    }
}

__global__ void gated_skip(B *hidden, const B *delta, Mod mod, Correction branch, int n) {
    __shared__ float corr[16 * 128];
    head_correction(corr, branch.low, branch.up + blockIdx.x * 128 * 32, n);
    __syncthreads();
    constexpr int d = 5376;
    int row = threadIdx.x / 8;
    int r = blockIdx.y * 16 + row;
    if (r >= n)
        return;
    auto gate = mod.ada + mod.tags[r] * 6 * d;
#pragma unroll
    for (int half = 0; half < 2; half++) {
        int c = 16 * (threadIdx.x % 8) + 8 * half;
        int col = blockIdx.x * 128 + c;
        int i = r * d + col;
        uint4 u = *(const uint4 *)(delta + i), v = *(const uint4 *)(hidden + i);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float a = float(((B *)&u)[j]) + corr[row * 128 + (c ^ (row % 8 * 8)) + j];
            ((B *)&v)[j] = fmaf(float(B(a)), gate[col + j], float(((B *)&v)[j]));
        }
        *(uint4 *)(hidden + i) = v;
    }
}

__device__ void encode16(uint64_t *out, unsigned char *sf, const float (&v)[16], float peak) {
    __nv_fp8_e4m3 scale(fmaxf(peak * (1.f / 6), 1.f / 512));
    *sf = scale.__x;
    float inv = 1.f / float(scale);
    uint64_t bits = 0;
#pragma unroll
    for (int j = 0; j < 16; j += 2)
        bits |= uint64_t(__nv_cvt_float2_to_fp4x2(make_float2(v[j] * inv, v[j + 1] * inv), __NV_E2M1,
                                                  cudaRoundNearest))
                << (j * 4);
    *out = bits;
}
// 5376 features = 336 FP4 groups. Keep the 16 features in registers
// through the RMS reduction, then emit both operands required by SVDQuant.
__global__ void norm_pack_kernel(B *dst, uint64_t *codes, unsigned char *sf, const B *x, const B *w,
                                 const B *smooth, Mod mod) {
    constexpr int d = 5376;
    int row = blockIdx.x, group = threadIdx.x;
    int offset = group * 16;
    auto index = row * d + offset;
    __shared__ float squares[11];
    alignas(16) B a[16];
    float ss = 0;
    if (group < 336) {
#pragma unroll
        for (int i = 0; i < 2; i++)
            ((uint4 *)a)[i] = ((const uint4 *)(x + index))[i];
#pragma unroll
        for (int i = 0; i < 16; i++)
            ss = fmaf(float(a[i]), float(a[i]), ss);
    }
    ss = sum32(ss);
    if (group % 32 == 0)
        squares[group / 32] = ss;
    __syncthreads();
    float inv = rsqrtf(sum32(group % 32 < 11 ? squares[group % 32] : 0.f) / d + 1e-5f);
    if (group >= 336)
        return;
    auto params = mod.ada + mod.tags[row] * 6 * d + offset;
    // Each lane consumes one aligned group of 16 contiguous features.
    alignas(16) B weights[16], scales[16];
    alignas(16) float shift[16], gain[16];
#pragma unroll
    for (int j = 0; j < 2; j++) {
        ((uint4 *)weights)[j] = ((const uint4 *)(w + offset))[j];
        ((uint4 *)scales)[j] = ((const uint4 *)(smooth + offset))[j];
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
        ((float4 *)shift)[j] = ((const float4 *)params)[j];
        ((float4 *)gain)[j] = ((const float4 *)(params + d))[j];
    }
    float values[16], peak = 0;
#pragma unroll
    for (int i = 0; i < 16; i++) {
        float base = float(a[i]) * inv * float(weights[i]);
        a[i] = fmaf(base, 1 + gain[i], shift[i]);
        values[i] = __fdividef(float(a[i]), float(scales[i]));
        peak = fmaxf(peak, fabsf(values[i]));
    }
#pragma unroll
    for (int j = 0; j < 2; j++)
        ((uint4 *)(dst + index))[j] = ((uint4 *)a)[j];
    encode16(codes + index / 16, sf + sfindex(row, group, 336), values, peak);
}
template <bool gated, bool correct = false>
__global__ void pack4(uint64_t *out, unsigned char *sf, const B *x, const B *smooth, int n, int cols, B *raw,
                      Correction extra = {}) {
    __shared__ float corr[correct ? 4096 : 1];
    int i = blockIdx.x * 256 + threadIdx.x;
    int row = threadIdx.x / 8;
    if constexpr (correct) {
        auto weight = extra.up + blockIdx.x * 128 * 32;
        head_correction(corr, extra.low, weight, n / cols);
        head_correction(corr + 2048, extra.low, weight + cols * 16 * 32, n / cols);
        __syncthreads();
        i = (blockIdx.y * 16 + row) * cols + blockIdx.x * 8 + threadIdx.x % 8;
    }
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
        if constexpr (correct) {
            int ix = row * 128 + ((threadIdx.x % 8 * 16 + j) ^ ((row % 8) * 8));
            vals[j] = float(vals[j]) + corr[ix];
            up[j] = float(up[j]) + corr[2048 + ix];
        }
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
    encode16(out + i, sf + sfindex(i / cols, c, cols), v, peak);
}
__global__ void pack_residual(uint64_t *codes, unsigned char *sf, const B *raw, const B *smooth, int count,
                              int cols) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= count)
        return;
    int c = i % cols;
    auto *scale = sf + sfindex(i / cols, c, cols);
    __nv_fp8_e4m3 s;
    s.__x = *scale;
    uint64_t bits = codes[i];
    alignas(16) B values[16], factors[16];
#pragma unroll
    for (int j = 0; j < 2; j++) {
        ((uint4 *)values)[j] = ((const uint4 *)raw)[2 * i + j];
        ((uint4 *)factors)[j] = ((const uint4 *)smooth)[2 * c + j];
    }
    float diff[16], peak = 0;
#pragma unroll
    for (int j = 0; j < 16; j += 2) {
        __nv_fp4x2_e2m1 code;
        code.__x = bits >> (4 * j);
        float2 pair = code.operator float2();
#pragma unroll
        for (int t = 0; t < 2; t++) {
            float x = __fdividef(float(values[j + t]), float(factors[j + t]));
            diff[j + t] = residual_scale * (x - (t ? pair.y : pair.x) * float(s));
            peak = fmaxf(peak, fabsf(diff[j + t]));
        }
    }
    encode16(codes + i, scale, diff, peak);
}
__global__ void fold(B *x, const B *s, int n, int k) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n)
        x[i] = float(x[i]) / float(s[i % k]);
}
} // namespace
void quant_residual(void *out, void *sc, const B *raw, const B *smooth, int m, int k) {
    int count = m * k / 16;
    pack_residual<<<(count + 255) / 256, 256>>>((uint64_t *)out, (unsigned char *)sc, raw, smooth, count,
                                                k / 16);
}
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
void quant(void *out, void *sc, const B *x, const B *s, int m, int k, B *raw, Correction extra) {
    if (extra.low) {
        pack4<true, true><<<dim3(k / 128, (m + 15) / 16), 128>>>((uint64_t *)out, (unsigned char *)sc, x, s,
                                                                 m * k / 16, k / 16, raw, extra);
        return;
    }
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
__global__ void prepare8(unsigned *dst, const B *src, const B *qn, const B *kn, const float2 *rope, int n,
                         const B *low, const B *up, int stride) {
    __shared__ float corr[16 * 128];
    int lane = threadIdx.x % 32, which = blockIdx.x / 56, h = blockIdx.x % 56;
    if (low) {
        head_correction(corr, low, up + blockIdx.x * 128 * 32, n);
        __syncthreads();
    }
#pragma unroll
    for (int group = 0; group < 4; group++) {
        int local = group * 4 + threadIdx.x / 32;
        int row = blockIdx.y * 16 + local;
        if (row >= n)
            return;
        uint2 raw = ((const uint2 *)src)[(row * 168 + blockIdx.x) * 32 + lane];
        float4 err =
            low ? *reinterpret_cast<float4 *>(corr + local * 128 + (lane * 4 ^ ((local % 8) * 8))) : float4{};
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; j++)
            v[j] = float(B(float(((B *)&raw)[j]) + ((float *)&err)[j]));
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
        dst[((which * stride + row) * 56 + h) * 32 + lane] =
            __nv_fp8x4_e4m3(make_float4(v[0], v[1], v[2], v[3])).__x;
    }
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
void attn4(B *, void *, const void *, int);
void attn8(void *, void *, void *, void *, int);
void prepare_dit_qkv(B *buf, const B *src, const B *qn, const B *kn, const float2 *rope, int n, int stride,
                     int start, Correction extra) {
    auto *p = reinterpret_cast<unsigned char *>(buf) + size_t(start) * 7168;
    prepare8<<<dim3(168, (n + 15) / 16), 128>>>(reinterpret_cast<unsigned *>(p), src, qn, kn, rope + 48 * start,
                                                n, extra.low, extra.up, stride);
}
void dit_attn(B *out, B *src, B *buf, const B *qn, const B *kn, const float2 *r, int n, Correction extra,
              bool fp4) {
    prepare_dit_qkv(buf, src, qn, kn, r, n, n, 0, extra);
    attend_dit_qkv(out, src, buf, n, fp4);
}
void attend_dit_qkv(B *out, B *src, B *buf, int n, bool fp4) {
    auto *p = (unsigned char *)buf;
    if (fp4) {
        attn4(out, src, p, n);
        gpu(cudaGetLastError());
        return;
    }
    int size = n * 7168;
    attn8(p, p + size, p + 2 * size, src, n);
    widen8<<<size / 1024, 256>>>(out, (const __nv_fp8x4_e4m3 *)src, size / 4);
}

void skip(B *x, const B *y, Mod mod, Correction branch, int n) {
    gated_skip<<<dim3(5376 / 128, (n + 15) / 16), 128>>>(x, y, mod, branch, n);
}

void norm_pack(B *dst, void *codes, void *sf, const B *x, const B *w, const B *smooth, Mod mod, int m) {
    norm_pack_kernel<<<m, 352>>>(dst, (uint64_t *)codes, (unsigned char *)sf, x, w, smooth, mod);
}

// The video checkpoint has a separate modulation for each (time, modality).
__global__ void video_ada(float *out, const B *w, const B *b, const float *curves, int rows) {
    int i = blockIdx.x * 256 + threadIdx.x;
    float v = b[i];
#pragma unroll
    for (int j = 0; j < 8; ++j)
        v = fmaf(float(w[8 * i + j]), curves[8 * blockIdx.y + j], v);
    out[blockIdx.y * rows + i] = v;
}
void project_video_ada(float *out, const B *w, const B *b, const float *curves, int count, int rows) {
    video_ada<<<dim3(rows / 256, count), 256>>>(out, w, b, curves, rows);
}
