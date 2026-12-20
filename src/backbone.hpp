#pragma once
#include "prefetch.hpp"

namespace h3dit {
constexpr int D = 5376, F = 14336, A = 7168, blocks = 50;
constexpr size_t slot = 216 * MiB, adapted_slot = 254 * MiB;
struct Profile {
    bool on;
    struct Record {
        cudaEvent_t event;
        string name;
    };
    vector<Record> times;
    void mark(const char *name) {
        if (!on)
            return;
        cudaEvent_t e;
        gpu(cudaEventCreate(&e));
        gpu(cudaEventRecord(e));
        times.push_back({e, name});
    }
    void report() {
        if (!on)
            return;
        gpu(cudaDeviceSynchronize());
        std::map<string, float> result;
        for (size_t i = 1; i < times.size(); i++) {
            float ms;
            gpu(cudaEventElapsedTime(&ms, times[i - 1].event, times[i].event));
            result[times[i].name] += ms;
        }
        for (auto &[key, t] : result)
            std::cerr << "gpu_" << key << "_ms=" << t << " ";
        std::cerr << "\n";
        for (auto &r : times)
            cudaEventDestroy(r.event);
        times.clear();
    }
};
struct Work {
    int chunk;
    Buffer hidden, large, medium, small, scratch, ada;
    B *x, *a, *b, *c;
    // The BF16 refiner processes text rows only. Full-sequence attention
    // uses FP8 QKV and shares its buffer with the BF16 SwiGLU output.
    // Share storage between full-sequence attention and bounded MLP/QKV projections.
    // Text refiner projections still run on all text rows at once.
    Work(int m, int text_rows, int timesteps = 1, int tile = 0)
        : chunk(tile ? std::min(m, std::max(tile, (text_rows + 127) / 128 * 128)) : m), hidden(2ull * m * D),
          large(std::max<size_t>(4ull * chunk * F, fp4_workspace_bytes(m))),
          medium(std::max({6ull * text_rows * A, 2ull * chunk * F, 3ull * m * A})), small(2ull * m * A),
          scratch(size_t(chunk) * F / 16 * 9), ada(timesteps * 3 * 6 * D * 4), x(hidden.at()), a(large.at()),
          b(medium.at()), c(small.at()) {}
    void refine(const File &f, Buffer &text, const vector<B> &src, const File *adapter = nullptr) {
        int n = src.size() / 5120;
        Weights w(f, (adapter ? 1728 : 1536) * MiB);
        auto project = [&](Weights &bank, const string &name, B *dst, const B *input, int rows, int cols,
                           int inner, bool bias = false) {
            linear(bank, name, dst, input, rows, cols, inner, bias);
            if (adapter && name != "condition_proj")
                Adapter(bank, adapter, name, inner, cols).apply(dst, input, rows, scratch.at());
        };
        linear(w, "condition_proj", x, upload(src).at(), n, D, 5120, true);
        for (int i = 0; i < 2; i++) {
            string p = "token_refiner.blocks." + to_string(i) + ".";
            norm(b, x, w.b(p + "norm1.weight", D), n, D);
            project(w, p + "attn.qkv_proj", a, b, n, 3 * A, D);
            qkv(b, a, w.b(p + "attn.q_norm.weight", 128), w.b(p + "attn.k_norm.weight", 128), nullptr, n, 56,
                56, 128, 0, 1e-5);
            attention(b, b + n * A, b + 2 * n * A, c, 1, n, 56, 56, 128, false);
            project(w, p + "attn.out_proj", b, c, n, D, A);
            add(x, b, n, D);
            norm(b, x, w.b(p + "norm2.weight", D), n, D);
            project(w, p + "mlp.fc1", a, b, n, 2 * F, D);
            glu(b, a, n, F);
            project(w, p + "mlp.fc2", a, b, n, D, F);
            add(x, a, n, D);
        }
        norm(text.at(), x, w.b("token_refiner.final_norm.weight", D), n, D);
    }
};
struct Layer {
    FP4 q, o, fc1, fc2;
    B *norm1, *norm2, *qn, *kn, *adaBias;
    void *adaWeight;
    Layer(Weights &w, string p, const File *adapter, bool video)
        : q(w, p + "attn.qkv_proj", D, 3 * A, true), o(w, p + "attn.out_proj", A, D, true),
          fc1(w, p + "mlp.fc1", D, 2 * F, true), fc2(w, p + "mlp.fc2", F, D, true) {
        q.prefer_wide_tile = o.prefer_wide_tile = fc1.prefer_wide_tile = fc2.prefer_wide_tile = video;
        if (adapter) {
            q.adapter = Adapter(w, adapter, p + "attn.qkv_proj", D, 3 * A);
            o.adapter = Adapter(w, adapter, p + "attn.out_proj", A, D);
            fc1.adapter = Adapter(w, adapter, p + "mlp.fc1", D, 2 * F);
            fc2.adapter = Adapter(w, adapter, p + "mlp.fc2", F, D);
        }
        norm1 = w.b(p + "norm1.weight", D);
        norm2 = w.b(p + "norm2.weight", D);
        qn = w.b(p + "attn.q_norm.weight", 128);
        kn = w.b(p + "attn.k_norm.weight", 128);
        adaBias = w.b(p + "adaln_proj.linear.bias", 18 * D);
        adaWeight = video ? static_cast<void *>(w.b(p + "adaln_proj.linear.weight", 18 * D * 8))
                          : w.load(p + "adaln_proj.linear.weight", 18 * D * 16);
    }
    void run(Work &w, int n, const int *tags, const float *curve, float2 *r, Profile &prof, int step, bool fp4,
             bool refine, int times) {
        auto *table = w.ada.at<float>();
        if (times)
            project_video_ada(table, static_cast<const B *>(adaWeight), adaBias, curve, times, 18 * D);
        else
            project_ada(table, adaWeight, adaBias, curve, 3, step);
        for (int start = 0; start < n; start += w.chunk) {
            int len = std::min(n - start, w.chunk);
            // The attention destination is free until all QKV chunks are packed.
            // Keep the raw activation and rank-32 branch disjoint inside it.
            auto corr = q.project_norm(w.a, w.x + size_t(start) * D, norm1, {table, tags + start}, len,
                                       w.scratch.ptr, w.c, w.c + size_t(len) * D, refine);
            prepare_dit_qkv(w.b, w.a, qn, kn, r, len, n, start, corr);
        }
        prof.mark("qkv");
        attend_dit_qkv(w.c, w.a, w.b, n, fp4);
        prof.mark("attn");
        for (int start = 0; start < n; start += w.chunk) {
            int len = std::min(n - start, w.chunk);
            auto proj = o.run(w.b, w.c + size_t(start) * A, len, w.scratch.ptr, nullptr, w.a, {}, refine);
            skip(w.x + size_t(start) * D, w.b, {table + 2 * D, tags + start}, proj, len);
        }
        prof.mark("out");
        for (int start = 0; start < n; start += w.chunk) {
            int len = std::min(n - start, w.chunk);
            auto *hidden = w.x + size_t(start) * D;
            auto ff = fc1.project_norm(w.a, hidden, norm2, {table + 3 * D, tags + start}, len, w.scratch.ptr,
                                       w.b, w.c, refine);
            prof.mark("fc1");
            auto residual = fc2.run(w.a, w.a, len, w.scratch.ptr, w.b, w.c, ff, refine);
            prof.mark("fc2");
            skip(hidden, w.a, {table + 5 * D, tags + start}, residual, len);
            prof.mark("residual");
        }
    }
};
// Store evenly spaced layers in host memory. A single device slot is
// overwritten only after its previous consumer has finished on stream 0.
struct LayerStore {
    vector<Weights> slots;
    vector<Layer> layers;
    vector<int> mapping;
    cudaStream_t dma{};
    cudaEvent_t consumed{}, available{};
    void *host = nullptr;
    size_t packed = 0;
    int streamed = 0;
    AttentionMode mode;
    LayerStore(const File &f, int capacity, AttentionMode precision, Prefetch &prefetch,
               const File *adapter = nullptr, bool video = false)
        : mode(precision) {
        slots.reserve(capacity);
        for (int i = 0; i < capacity; i++)
            slots.emplace_back(f, adapter ? adapted_slot : slot);
        streamed = capacity == blocks ? 0 : blocks - capacity + 1;
        require(streamed <= (video ? 32 : 16), "not enough available VRAM for the layer transfer pool");
        if (streamed) {
            gpu(cudaStreamCreateWithFlags(&dma, cudaStreamNonBlocking));
            gpu(cudaEventCreateWithFlags(&available, cudaEventDisableTiming));
            gpu(cudaEventCreateWithFlags(&consumed, cudaEventDisableTiming));
        }
        int resident = 0;
        for (int i = 0; i < blocks; i++) {
            prefetch.advance(i);
            int before = i * streamed / blocks, after = (i + 1) * streamed / blocks;
            bool swap = before != after;
            auto &w = swap ? slots.back() : slots[resident++];
            w.reset();
            string prefix = "blocks." + to_string(i) + ".";
            // Packed, offloaded layers can go directly from mmap into the DMA pool.
            const char *raw = nullptr;
            if (f.prepacked)
                raw = w.stage_block(prefix, !swap || adapter);
            layers.emplace_back(w, prefix, adapter, video);
            mapping.push_back(swap ? before : -1);
            if (swap) {
                if (!host) {
                    packed = w.pos;
                    gpu(cudaMallocHost(&host, packed * streamed));
                }
                require(w.pos == packed, "nonuniform block sizes");
                auto *destination = static_cast<char *>(host) + before * packed;
                if (raw && !adapter)
                    std::memcpy(destination, raw, packed);
                else
                    gpu(cudaMemcpy(destination, w.mem.ptr, packed, cudaMemcpyDeviceToHost));
            }
        }
    }
    void start(int index) {
        if (index >= streamed)
            return;
        gpu(cudaEventRecord(consumed));
        gpu(cudaStreamWaitEvent(dma, consumed));
        gpu(cudaMemcpyAsync(slots.back().mem.ptr, (char *)host + index * packed, packed, cudaMemcpyHostToDevice,
                            dma));
        gpu(cudaEventRecord(available, dma));
    }
    void forward(Work &w, int rows, int *tags, float *curve, float2 *rope, Profile &prof, int step, bool refine,
                 int times = 0, int begin = 0, int end = blocks) {
        // A partial pass can skip streamed blocks entirely. Queue only transfers
        // that will be consumed before this range ends.
        auto queue_next = [&](int first) {
            for (int i = first; i < end; ++i)
                if (mapping[i] >= 0) {
                    start(mapping[i]);
                    break;
                }
        };
        queue_next(begin);
        for (int i = begin; i < end; i++) {
            int index = mapping[i];
            if (index >= 0) {
                gpu(cudaStreamWaitEvent(nullptr, available));
                prof.mark("stream_wait");
            }
            layers[i].run(w, rows, tags, curve, rope, prof, step, use_fp4(mode, rows, i), refine, times);
            if (index >= 0)
                queue_next(i + 1);
        }
    }
    ~LayerStore() {
        if (streamed) {
            cudaStreamSynchronize(dma);
            cudaFreeHost(host);
            cudaEventDestroy(available);
            cudaEventDestroy(consumed);
            cudaStreamDestroy(dma);
        }
    }
};

} // namespace h3dit
