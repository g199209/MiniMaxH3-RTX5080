#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
namespace {
// SM120 NVFP4, dense attention with 56 heads of width 128. Each CTA
// computes 64 queries against successive 64-key tiles. Both products
// accumulate in FP32. No quadratic buffer is allocated.
using U = unsigned;
using BF = __nv_bfloat16;
// The trailing 32 indexes warp lanes. A uint4 holds two packed K=64
// operand fragments. Scales are four E4M3 bytes per 64 values.
struct alignas(16) QTile {
    uint4 data[8][32];
    uint2 scales[8][8];
};
struct alignas(16) KV {
    uint4 k[8][32];
    uint4 v[8][32];
    uint2 ks[8][8];
    U vs[16][8];
};
static_assert(sizeof(KV) == 9216);
// MMA outputs two adjacent columns in two rows separated by eight.
struct F {
    float a, b, c, d;
};
__device__ __forceinline__ void mma4(F &acc, uint4 a, uint2 b, U sa, U sb) {
    unsigned short selector = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%11}, {%12}, {%11,%11};"
        : "+f"(acc.a), "+f"(acc.b), "+f"(acc.c), "+f"(acc.d)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(sa), "h"(selector), "r"(sb));
}
__device__ __forceinline__ float fmax4(float x) {
    x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, 1));
    return fmaxf(x, __shfl_xor_sync(0xffffffff, x, 2));
}
__device__ __forceinline__ U code(float a, float b) {
    return __nv_cvt_float2_to_fp4x2(make_float2(a, b), __NV_E2M1, cudaRoundNearest);
}
__device__ __forceinline__ U pack8(float a, float b, float c, float d, float e, float f, float g, float h) {
    return code(a, b) | (code(c, d) << 8) | (code(e, f) << 16) | (code(g, h) << 24);
}
__device__ __forceinline__ void adjust(F &x, float a, float b) {
    x.a *= a;
    x.b *= a;
    x.c *= b;
    x.d *= b;
}
__device__ __forceinline__ void fetch(KV &dst, const KV *src) {
#pragma unroll
    for (int j = threadIdx.x; j < sizeof(KV) / 16; j += 128) {
        U to = __cvta_generic_to_shared((uint4 *)&dst + j);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(to), "l"((const uint4 *)src + j)
                     : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
__global__ void __launch_bounds__(128, 4)
    flash4(const QTile *__restrict__ queries, const KV *__restrict__ cache, BF *__restrict__ out, int n,
           int tiles) {
    __shared__ KV smem[2];
    int lane = threadIdx.x % 32;
    int h = blockIdx.y;
    int warp = blockIdx.x * 4 + threadIdx.x / 32;
    int r0 = warp * 16;
    const KV *base = cache + h * tiles;
    fetch(smem[0], base);
    uint4 q[2];
    uint2 qs;
    if (r0 < n) {
        const QTile &t = queries[h * tiles + warp / 4];
        int ix = warp % 4 * 2;
        uint4 a = t.data[ix][lane], b = t.data[ix + 1][lane];
        q[0] = {a.x, b.x, a.y, b.y};
        q[1] = {a.z, b.z, a.w, b.w};
        qs = t.scales[ix + lane % 2][lane / 4];
    } else {
        q[0] = q[1] = {};
        qs = {};
    }
    F o[16] = {};
    // Online softmax in log2 units; one maximum and mass per output row.
    float m0 = -1e30f, m1 = m0, l0 = 0, l1 = 0;
#pragma unroll 1
    for (int t = 0; t < tiles; t++) {
        // Wait before reuse: all four warps must have consumed the old tile.
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (t + 1 < tiles)
            fetch(smem[(t + 1) % 2], base + t + 1);
        const KV &tile = smem[t % 2];
        F a[8] = {};
#pragma unroll
        for (int j = 0; j < 8; j++) {
            uint4 k = tile.k[j][lane];
            uint2 s = tile.ks[j][lane / 4];
            mma4(a[j], q[0], {k.x, k.y}, qs.x, s.x);
            mma4(a[j], q[1], {k.z, k.w}, qs.y, s.y);
        }
        if (t == tiles - 1) {
#pragma unroll
            for (int j = 0; j < 8; j++) {
                int col = t * 64 + j / 4 * 32 + lane % 4 * 8 + j % 4 * 2;
                if (col >= n)
                    a[j].a = a[j].c = -1e30f;
                if (col + 1 >= n)
                    a[j].b = a[j].d = -1e30f;
            }
        }
        float x0 = -1e30f, x1 = x0;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            x0 = fmaxf(x0, fmaxf(a[j].a, a[j].b));
            x1 = fmaxf(x1, fmaxf(a[j].c, a[j].d));
        }
        constexpr float scale = 1.44269504089f * 0.08838834765f;
        float next0 = fmaxf(m0, fmax4(x0) * scale), next1 = fmaxf(m1, fmax4(x1) * scale);
        // All 16 rows in the warp can keep their accumulators unchanged
        // when this key tile did not raise any running softmax maximum.
        if (__any_sync(0xffffffff, next0 > m0 || next1 > m1)) {
            float corr0 = exp2f(m0 - next0), corr1 = exp2f(m1 - next1);
            l0 *= corr0;
            l1 *= corr1;
#pragma unroll
            for (int j = 0; j < 16; j++)
                adjust(o[j], corr0, corr1);
        }
        m0 = next0;
        m1 = next1;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            a[j].a = exp2f(a[j].a * scale - m0);
            a[j].b = exp2f(a[j].b * scale - m0);
            a[j].c = exp2f(a[j].c * scale - m1);
            a[j].d = exp2f(a[j].d * scale - m1);
        }
        // A pair of lanes owns each 16-entry probability group. Lift
        // probabilities by 2^11 so the E4M3 scales retain small values.
        uint4 p;
        U ps = 0;
#pragma unroll
        for (int j = 0; j < 2; j++) {
            int b = j * 4;
            float ma = 0, mb = 0;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                ma = fmaxf(ma, fmaxf(a[b + i].a, a[b + i].b));
                mb = fmaxf(mb, fmaxf(a[b + i].c, a[b + i].d));
            }
            ma = fmaxf(ma, __shfl_xor_sync(0xffffffff, ma, 1));
            mb = fmaxf(mb, __shfl_xor_sync(0xffffffff, mb, 1));
            __nv_fp8_e4m3 sa(fmaxf(1.f / 512, ma * (2048.f / 6))), sb(fmaxf(1.f / 512, mb * (2048.f / 6)));
            float ia = 2048.f / float(sa), ib = 2048.f / float(sb);
            // Each adjacent pair of lanes supplies the scales for
            // the two query rows. Exchange with the next pair for K=64.
            U byte = lane % 2 ? sb.__x : sa.__x;
            U pair = (byte << 8) | byte;
            pair = __byte_perm(pair, __shfl_xor_sync(0xffffffff, pair, 2), lane % 4 < 2 ? 0x40 : 0x04);
            ps |= (pair & 65535) << (16 * j);
            ((U *)&p)[j * 2] = pack8(a[b].a * ia, a[b].b * ia, a[b + 1].a * ia, a[b + 1].b * ia,
                                     a[b + 2].a * ia, a[b + 2].b * ia, a[b + 3].a * ia, a[b + 3].b * ia);
            ((U *)&p)[j * 2 + 1] = pack8(a[b].c * ib, a[b].d * ib, a[b + 1].c * ib, a[b + 1].d * ib,
                                         a[b + 2].c * ib, a[b + 2].d * ib, a[b + 3].c * ib, a[b + 3].d * ib);
        }
        // Multiply the packed probabilities by ones (E2M1 code 2,
        // scale 0x38). Normalizing by this same quantized mass avoids
        // darkening and removes a separate cross-lane sum.
        F mass = {l0, 0, l1, 0};
        mma4(mass, p, {0x22222222u, 0x22222222u}, ps, 0x38383838u);
        l0 = mass.a;
        l1 = mass.c;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            uint4 v = tile.v[j][lane];
            mma4(o[2 * j], p, {v.x, v.y}, ps, tile.vs[j * 2][lane / 4]);
            mma4(o[2 * j + 1], p, {v.z, v.w}, ps, tile.vs[j * 2 + 1][lane / 4]);
        }
    }
    float i0 = 1.f / l0, i1 = 1.f / l1;
#pragma unroll
    for (int j = 0; j < 16; j++) {
        int r = r0 + lane / 4, col = h * 128 + j * 8 + lane % 4 * 2;
        if (r < n)
            *(__nv_bfloat162 *)(out + r * 7168 + col) = __floats2bfloat162_rn(o[j].a * i0, o[j].b * i0);
        if (r + 8 < n)
            *(__nv_bfloat162 *)(out + (r + 8) * 7168 + col) = __floats2bfloat162_rn(o[j].c * i1, o[j].d * i1);
    }
}

// Subtracting any fixed vector from all keys shifts each score row
// by a constant. Sample 512 keys per head to estimate a useful center.
__global__ void key_center(float *dst, const __nv_fp8_e4m3 *x, int n) {
    int h = blockIdx.x;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    __shared__ float4 tmp[8][32];
    float a[4] = {};
    for (int i = warp; i < 512; i += 8) {
        int r = i * n / 512;
        unsigned bits = ((const unsigned *)x)[((r + n) * 56 + h) * 32 + lane];
#pragma unroll
        for (int j = 0; j < 4; j++)
            a[j] += float(((__nv_fp8_e4m3 *)&bits)[j]);
    }
    tmp[warp][lane] = {a[0], a[1], a[2], a[3]};
    __syncthreads();
    if (warp == 0) {
        float4 s = {};
#pragma unroll
        for (int i = 0; i < 8; i++) {
            auto v = tmp[i][lane];
            s.x += v.x;
            s.y += v.y;
            s.z += v.z;
            s.w += v.w;
        }
        ((float4 *)dst)[h * 32 + lane] = {s.x / 512, s.y / 512, s.z / 512, s.w / 512};
    }
}
__device__ __forceinline__ uint2 quantize16(float (&x)[16], unsigned char &sf) {
    float peak = 0;
#pragma unroll
    for (int j = 0; j < 16; j++)
        peak = fmaxf(peak, fabsf(x[j]));
    // Try scales near the two largest E2M1 levels (6 and 4),
    // including adjacent rounding choices around the max/6 scale.
    float best = 1.e30f;
    uint2 result = {};
#pragma unroll
    for (int trial = 0; trial < 4; trial++) {
        __nv_fp8_e4m3 s(fmaxf(peak / (trial == 0   ? 6.f
                                      : trial == 1 ? 4.f
                                      : trial == 2 ? 5.55f
                                                   : 6.5f),
                              1.f / 512));
        float inv = 1.f / float(s), err = 0;
        uint2 bits = {};
#pragma unroll
        for (int i = 0; i < 8; i++) {
            __nv_fp4x2_e2m1 f(make_float2(x[2 * i] * inv, x[2 * i + 1] * inv));
            ((unsigned *)&bits)[i / 4] |= unsigned(f.__x) << (8 * (i % 4));
            float2 q = f.operator float2();
            float da = x[2 * i] - q.x * float(s);
            float db = x[2 * i + 1] - q.y * float(s);
            err += da * da + db * db;
        }
        if (err < best) {
            best = err;
            sf = s.__x;
            result = bits;
        }
    }
    return result;
}
__global__ void packqk(QTile *q, KV *kv, const __nv_fp8_e4m3 *src, int n, int tiles, const float *avg) {
    int h = blockIdx.y, t = blockIdx.x;
    bool key = blockIdx.z;
    int r = threadIdx.x / 8, g = threadIdx.x % 8;
    int row = t * 64 + r;
    uint4 val = {};
    if (row < n)
        val = ((const uint4 *)src)[((row + key * n) * 56 + h) * 8 + g];
    // Permute key rows so the QK fragments are already in the
    // lane order required for the P operand of PV. See the tail mask.
    int target = key ? r / 32 * 32 + r % 8 / 2 * 8 + (r / 8 % 4) * 2 + r % 2 : r;
    float v[16];
#pragma unroll
    for (int j = 0; j < 16; j++)
        v[j] = float(((__nv_fp8_e4m3 *)&val)[j]) - (key ? avg[h * 128 + g * 16 + j] : 0);
    unsigned char scale;
    uint2 pair = quantize16(v, scale);
    int ix = h * tiles + t;
    auto words = key ? kv[ix].k : q[ix].data;
    auto scales = key ? kv[ix].ks : q[ix].scales;
    ((unsigned char *)scales)[target * 8 + g] = scale;
    int lane = (target % 8) * 4 + g % 2 * 2;
    ((U *)&words[target / 8][lane])[g / 2] = pair.x;
    ((U *)&words[target / 8][lane + 1])[g / 2] = pair.y;
}
__global__ void packv(KV *kv, const __nv_fp8_e4m3 *src, int n, int tiles) {
    int h = blockIdx.y, t = blockIdx.x;
    // Transpose V to group scales along the token axis.
    __shared__ U trans[64][33];
    int lane = threadIdx.x % 32;
#pragma unroll
    for (int i = threadIdx.x / 32; i < 64; i += 8) {
        int r = t * 64 + i;
        trans[i][lane] = r < n ? ((const U *)src)[((r + n * 2) * 56 + h) * 32 + lane] : 0;
    }
    __syncthreads();
    KV &tile = kv[h * tiles + t];
    int ch = threadIdx.x % 128;
#pragma unroll
    for (int group = threadIdx.x / 128; group < 4; group += 2) {
        float v[16];
#pragma unroll
        for (int j = 0; j < 16; j++) {
            U u = trans[16 * group + j][ch / 4];
            __nv_fp8_e4m3 f;
            f.__x = u >> (8 * (ch % 4));
            v[j] = float(f);
        }
        unsigned char scale;
        uint2 word = quantize16(v, scale);
        int bind = (ch % 8) * 4 + (group % 2) * 2;
        int elem = (ch / 8 % 2) * 2 + group / 2;
        ((unsigned char *)tile.vs)[4 * ch + group] = scale;
        ((U *)&tile.v[ch / 16][bind])[elem] = word.x;
        ((U *)&tile.v[ch / 16][bind + 1])[elem] = word.y;
    }
}
void packall(QTile *q, KV *kv, const void *data, int n, int t) {
    auto x = (const __nv_fp8_e4m3 *)data;
    float *offset = (float *)(kv + 56 * t);
    key_center<<<56, 256>>>(offset, x, n);
    packqk<<<dim3(t, 56, 2), 512>>>(q, kv, x, n, t, offset);
    packv<<<dim3(t, 56), 256>>>(kv, x, n, t);
}

} // namespace
// Packed Q, K and V tiles followed by one mean vector per head.
size_t fp4_workspace_bytes(int n) {
    return 56ull * ((n + 63) / 64) * (sizeof(QTile) + sizeof(KV)) + 56 * 128 * sizeof(float);
}
void attn4(__nv_bfloat16 *out, void *workspace, const void *data, int n) {
    int tiles = (n + 63) / 64;
    auto *q = (QTile *)workspace;
    auto *kv = (KV *)(q + 56 * tiles);
    packall(q, kv, data, n, tiles);
    flash4<<<dim3(tiles, 56), 128>>>(q, kv, out, n, tiles);
}
