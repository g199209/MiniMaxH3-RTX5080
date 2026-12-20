#include "h3.hpp"
#include <cublasLt.h>
#include <cublas_v2.h>
namespace {
void blas(cublasStatus_t s) {
    if (s != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(cublasGetStatusString(s));
}
struct Layout {
    cublasLtMatrixLayout_t a, b, c;
    cublasLtMatmulAlgo_t algo;
    Layout(int m, int n, int k) {
        blas(cublasLtMatrixLayoutCreate(&a, CUDA_R_4F_E2M1, k, n, k));
        blas(cublasLtMatrixLayoutCreate(&b, CUDA_R_4F_E2M1, k, m, k));
        blas(cublasLtMatrixLayoutCreate(&c, CUDA_R_16BF, n, m, n));
    }
    ~Layout() {
        cublasLtMatrixLayoutDestroy(a);
        cublasLtMatrixLayoutDestroy(b);
        cublasLtMatrixLayoutDestroy(c);
    }
};
// Decoder and vision MLPs reuse the same few shapes across layers.
struct BiasedGemm {
    cublasLtMatrixLayout_t a, b, c;
    cublasLtMatmulDesc_t op;
    cublasLtMatmulAlgo_t algo;
    void set_bias(const B *ptr) {
        blas(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &ptr, sizeof(ptr)));
    }
    BiasedGemm(cublasLtHandle_t lt, cublasLtMatmulPreference_t pref, int m, int n, int k, const B *bias) {
        blas(cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, k, n, k));
        blas(cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, k, m, k));
        blas(cublasLtMatrixLayoutCreate(&c, CUDA_R_16BF, n, m, n));
        blas(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        auto tr = CUBLAS_OP_T;
        auto ep = CUBLASLT_EPILOGUE_BIAS;
        blas(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &tr, sizeof(tr)));
        blas(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep)));
        set_bias(bias);
        int found = 0;
        cublasLtMatmulHeuristicResult_t result{};
        blas(cublasLtMatmulAlgoGetHeuristic(lt, op, a, b, c, c, pref, 1, &result, &found));
        require(found == 1, "no algorithm for BF16 bias");
        algo = result.algo;
    }
    ~BiasedGemm() {
        cublasLtMatmulDescDestroy(op);
        cublasLtMatrixLayoutDestroy(a);
        cublasLtMatrixLayoutDestroy(b);
        cublasLtMatrixLayoutDestroy(c);
    }
};
struct Context {
    std::map<std::array<int, 3>, BiasedGemm> biased;
    cublasHandle_t bf;
    cublasLtHandle_t lt;
    cublasLtMatmulDesc_t op;
    cublasLtMatmulPreference_t pref;
    Buffer work{32 * MiB};
    std::map<std::array<int, 4>, Layout> cache;
    Context() {
        blas(cublasCreate(&bf));
        blas(cublasLtCreate(&lt));
        blas(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        auto tr = CUBLAS_OP_T;
        blas(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &tr, sizeof(tr)));
        auto mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        for (auto attr : {CUBLASLT_MATMUL_DESC_A_SCALE_MODE, CUBLASLT_MATMUL_DESC_B_SCALE_MODE})
            blas(cublasLtMatmulDescSetAttribute(op, attr, &mode, sizeof(mode)));
        blas(cublasLtMatmulPreferenceCreate(&pref));
        blas(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &work.bytes,
                                                  sizeof(size_t)));
    }
    ~Context() {
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatmulDescDestroy(op);
        cublasLtDestroy(lt);
        cublasDestroy(bf);
    }
    void multiply(B *y, void *x, void *sf, int rows, const FP4 &w, const B *raw) {
        int m = (rows + 15) / 16 * 16;
        blas(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w.scales,
                                            sizeof(void *)));
        blas(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sf, sizeof(void *)));
        // cuBLASLt sees [features, tokens]. Wide tiles improve SM120 throughput
        // for the large, aligned video projections without changing chunk size.
        bool wide = w.prefer_wide_tile && m >= 4096 && m % 128 == 0 && w.n % 256 == 0;
        auto [it, fresh] = cache.try_emplace({m, w.n, w.k, wide}, m, w.n, w.k);
        auto &l = it->second;
        if (fresh) {
            int found = 0;
            cublasLtMatmulHeuristicResult_t h[16];
            blas(cublasLtMatmulAlgoGetHeuristic(lt, op, l.a, l.b, l.c, l.c, pref, wide ? 16 : 1, h, &found));
            require(found > 0, "no NVFP4 algorithm");
            l.algo = h[0].algo;
            for (int i = 0; wide && i < found; ++i) {
                if (h[i].state != CUBLAS_STATUS_SUCCESS || h[i].workspaceSize != 0)
                    continue;
                uint32_t tile = 0;
                size_t bytes = 0;
                if (cublasLtMatmulAlgoConfigGetAttribute(&h[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile,
                                                         sizeof(tile), &bytes) == CUBLAS_STATUS_SUCCESS &&
                    tile == CUBLASLT_MATMUL_TILE_256x128) {
                    l.algo = h[i].algo;
                    break;
                }
            }
        }
        auto project = [&](float alpha, float beta) {
            blas(cublasLtMatmul(lt, op, &alpha, w.weight, l.a, x, l.b, &beta, y, l.c, y, l.c, &l.algo, work.ptr,
                                work.bytes, nullptr));
        };
        project(w.alpha, 0);
        if (raw) {
            // Reuse the packed activation after its last reader on stream 0.
            // The rank-32 path still consumes the original activation once.
            quant_residual(x, sf, raw, w.smooth, rows, w.k);
            project(w.alpha / residual_scale, 1);
        }
    }
};
Context &ctx() {
    static Context c;
    return c;
}
} // namespace
void gemm(B *out, const B *x, const B *w, int m, int n, int k, float beta) {
    float alpha = 1;
    blas(cublasGemmEx(ctx().bf, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha, w, CUDA_R_16BF, k, x, CUDA_R_16BF, k,
                      &beta, out, CUDA_R_16BF, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}
void linear(Weights &w, const string &p, B *out, const B *x, int m, int n, int k, bool has_bias) {
    auto *weight = w.b(p + ".weight", size_t(n) * k);
    if (has_bias && k >= 1024 && p.starts_with("decoder.")) {
        auto *offset = w.b(p + ".bias", n);
        auto &c = ctx();
        auto &plan = c.biased.try_emplace({m, n, k}, c.lt, c.pref, m, n, k, offset).first->second;
        plan.set_bias(offset);
        float alpha = 1, beta = 0;
        blas(cublasLtMatmul(c.lt, plan.op, &alpha, weight, plan.a, x, plan.b, &beta, out, plan.c, out, plan.c,
                            &plan.algo, c.work.ptr, c.work.bytes, nullptr));
        return;
    }
    gemm(out, x, weight, m, n, k);
    if (has_bias)
        bias(out, w.b(p + ".bias", n), m, n);
}
Adapter::Adapter(Weights &arena, const File *source, const string &name, int in, int out) : k(in), n(out) {
    string prefix = "diffusion_model." + name;
    if (!source->tensors.contains(prefix + ".lora_A.weight"))
        prefix = name;
    const auto &a = source->get(prefix + ".lora_A.weight");
    const auto &b = source->get(prefix + ".lora_B.weight");
    require(a.shape.size() == 2 && a.shape[1] == k && a.shape[0] == (n == 21504 ? 384 : 128) &&
                b.shape == vector<int>{n, a.shape[0]},
            "incompatible LoRA dimensions in " + prefix);
    rank = a.shape[0];
    if (source->tensors.contains(prefix + ".alpha"))
        scale = source->scalar(prefix + ".alpha") / rank;
    auto read = [&](const Tensor &t, size_t bytes) {
        require(t.bytes == bytes && (t.dtype == "BF16" || t.dtype == "F16"),
                "unsupported LoRA tensor " + prefix);
        auto *ptr = static_cast<B *>(arena.alloc(bytes));
        transfer(ptr, t.data, bytes);
        if (t.dtype == "F16")
            convert(ptr, ptr, bytes / 2, true);
        return ptr;
    };
    down = read(a, 2ull * k * rank);
    up = read(b, 2ull * n * rank);
}
void Adapter::apply(B *dst, const B *src, int m, B *tmp) const {
    if (!down)
        return;
    gemm(tmp, src, down, m, rank, k);
    float beta = 1;
    blas(cublasGemmEx(ctx().bf, CUBLAS_OP_T, CUBLAS_OP_N, n, m, rank, &scale, up, CUDA_R_16BF, rank, tmp,
                      CUDA_R_16BF, rank, &beta, dst, CUDA_R_16BF, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}
void fold_down(B *, const B *, int);
FP4::FP4(Weights &w, const string &p, int in, int out, bool dit) : k(in), n(out) {
    weight = w.load(p + ".weight", n * k / 2);
    alpha = w.file.scalar(p + ".weight_scale_2");
    if (dit) {
        size_t count = n * k / 16;
        if (w.file.prepacked) {
            scales = w.load(p + ".weight_scale", count);
        } else {
            scales = w.alloc(count);
            w.map.emplace(p + ".weight_scale", scales);
            // Scratch follows the scales and is reused for the next H2D transfer.
            auto raw = w.alloc(count);
            transfer(raw, w.file.get(p + ".weight_scale", count).data, count);
            swizzle(scales, raw, n, k);
            w.pos -= align256(count);
        }
        smooth = w.b(p + ".smooth_scale", k);
        up = w.b(p + ".lora_up", 32 * n);
        down = w.b(p + ".lora_down", 32 * k);
        if (!w.file.prepacked)
            fold_down(down, smooth, k);
    } else {
        scales = w.load(p + ".weight_scale", n * k / 16);
        if (w.file.tensors.contains(p + ".pre_quant_scale"))
            smooth = w.b(p + ".pre_quant_scale", k);
    }
}
Correction FP4::run(B *dst, const B *src, int m, void *scratch, B *activated, B *defer, Correction extra,
                    bool refine) const {
    int aligned = (m + 127) / 128 * 128;
    auto sf = (char *)scratch + size_t(aligned) * k / 2;
    quant(scratch, sf, src, smooth, m, k, activated, extra);
    ctx().multiply(dst, scratch, sf, m, *this, refine ? (activated ? activated : src) : nullptr);
    if (down) {
        adapter.apply(dst, activated ? activated : src, m, (B *)scratch);
        B *tmp = defer ? defer : (B *)scratch;
        gemm(tmp, activated ? activated : src, down, m, 32, k);
        if (defer)
            return {tmp, up};
        gemm(dst, tmp, up, m, n, 32, 1);
    }
    return {};
}

Correction FP4::project_norm(B *dst, const B *hidden, const B *norm_weight, Mod mod, int m, void *scratch,
                             B *raw, B *low, bool refine) const {
    auto sf = (char *)scratch + size_t((m + 127) / 128 * 128) * k / 2;
    norm_pack(raw, scratch, sf, hidden, norm_weight, smooth, mod, m);
    ctx().multiply(dst, scratch, sf, m, *this, refine ? raw : nullptr);
    adapter.apply(dst, raw, m, (B *)scratch);
    gemm(low, raw, down, m, 32, k);
    return {low, up};
}
