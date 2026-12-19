#include "backbone.hpp"
#include "h3.hpp"
#include <nvml.h>
#include <optional>

namespace {
using namespace h3dit;
vector<float> curves(const File &f) {
    vector<float> data(1025 * 8);
    memcpy(data.data(), f.get("adaln_t_table", data.size() * 4).data, data.size() * 4);
    vector<float> result;
    auto steps = f.sigmas;
    steps.back() = .001f;
    for (float sigma : steps) {
        float u = (1 - sigma) * 1024;
        int i = std::min(1023, int(u));
        for (int j = 0; j < 8; j++)
            result.push_back(std::lerp(data[8 * i + j], data[8 * i + j + 8], u - i));
    }
    return result;
}
Buffer positions(const File &f, int nt, const vector<Image> &images, int h, int w) {
    float freq[16];
    memcpy(freq, f.get("rope.inv_freq", 64).data, 64);
    vector<float2> table;
    auto row = [&](float t, float y, float x) {
        for (float a : {t, y, x})
            for (float b : freq)
                table.push_back(rotation(a * b));
    };
    for (int i = 0; i < nt; i++)
        row(i, 0, 0);
    auto grid = [&](int y, int x, int t) {
        float scale = 32 / std::sqrt(float(y * x));
        for (int i = 0; i < y; i++)
            for (int j = 0; j < x; j++)
                row(t, 16 + (i - y * .5f) * scale, 16 + (j - x * .5f) * scale);
    };
    for (size_t i = 0; i < images.size(); i++)
        grid(images[i].h / 32, images[i].w / 32, nt + i);
    grid(h / 32, w / 32, nt + images.size());
    return upload(table);
}
} // namespace
// When the VAE cannot coexist with a resident DiT, return the pending
// latents for decoding after all block and workspace allocations retire.
static vector<vector<float>> denoise(const Options &o, const Conditioning &cond, const vector<Image> &images,
                                     const File &vae, const ImageSink &emit, double &decode_ms) {
    Timer timer;
    File f(o.models / "minimax-h3-image-nvfp4.safetensors");
    require(f.sigmas.size() == 7 && f.sigmas.front() == 1 && f.sigmas.back() == 0 &&
                std::is_sorted(f.sigmas.rbegin(), f.sigmas.rend()),
            "expected six-step PDD");
    int out = o.width * o.height / 1024, nt = cond.tags.size();
    vector<int> tags = cond.tags;
    vector<B> refs;
    for (auto &v : cond.refs)
        refs.insert(refs.end(), v.begin(), v.end());
    int nr = refs.size() / 96;
    tags.insert(tags.end(), nr, 2);
    tags.insert(tags.end(), out, 0);
    int n = tags.size(), m = (n + 127) / 128 * 128;
    require(n <= 32768, "sequence exceeds 32768 rows");
    auto tag = upload(tags), r = positions(f, nt, images, o.height, o.width);
    auto cv = curves(f);
    // Last curve describes reference tokens (t=0.999).
    Buffer curve = upload(cv), text(2ull * nt * D), fixed(2ull * nr * D), patch(out * 96 * 2), zeros(out * 4);
    gpu(cudaMemset(zeros.ptr, 0, zeros.bytes));
    Prefetch prefetch(f, "blocks.", blocks);
    auto refiner_read = std::async(std::launch::async, [&] { f.warm("token_refiner."); });
    Work work(m, nt);
    work.refine(f, text, cond.text);
    Weights io(f, 16 * MiB);
    if (nr)
        linear(io, "video_patch_proj", fixed.at(), upload(refs).at(), nr, D, 96, true);
    auto *pw = io.b("video_patch_proj.weight", 96 * D);
    auto *pb = io.b("video_patch_proj.bias", D);
    // The first PDD head is shared. Remaining entries store offsets from that base.
    auto bank = [&](string name, int stride) {
        vector<float> v(stride * 6);
        memcpy(v.data(), f.get("final_layer.video_out." + name, v.size() * 4).data, v.size() * 4);
        for (int i = stride; i < 6 * stride; i++)
            v[i] += v[i % stride];
        return upload(vector<B>(v.begin(), v.end()));
    };
    auto hw = bank("weight", 96 * D), hb = bank("bias", 96);
    auto *finalW = hw.at(), *finalB = hb.at();
    auto *fn = io.b("final_layer.norm.weight", D);
    auto *fw = io.load("final_layer.adaln_proj.linear.weight", D * 2 * 16);
    auto *fb = io.b("final_layer.adaln_proj.linear.bias", D * 2);
    timer.log("refiner");
    size_t free, total;
    gpu(cudaMemGetInfo(&free, &total));
    // CUDA on WSL can omit display allocations. Budget against the physical board too.
    if (nvmlInit_v2() == NVML_SUCCESS) {
        char pci[32];
        gpu(cudaDeviceGetPCIBusId(pci, sizeof(pci), 0));
        nvmlDevice_t device;
        nvmlMemory_v2_t mem{};
        mem.version = nvmlMemory_v2;
        if (nvmlDeviceGetHandleByPciBusId_v2(pci, &device) == NVML_SUCCESS &&
            nvmlDeviceGetMemoryInfo_v2(device, &mem) == NVML_SUCCESS)
            free = std::min<size_t>(free, mem.free);
        nvmlShutdown();
    }
    constexpr size_t margin = 512 * MiB;
    // At long sequence lengths, several blocks of compute hide each
    // host transfer. Reserve VAE space up front for per-seed PNG output.
    // Limit the pinned pool to eight blocks including the shared slot.
    constexpr int min_slots = blocks - 8 + 1;
    const size_t decode_bytes = decode_extra_bytes(o.width, o.height, work.large.bytes);
    const bool early = o.count > 1 && free >= margin + decode_bytes + (n >= 8192 ? min_slots : blocks) * slot;
    const size_t reserve = margin + (early ? decode_bytes : 0);
    require(free >= reserve + slot, "insufficient VRAM");
    int capacity = std::min(blocks, int((free - reserve) / slot));
    int resident = capacity == 50 ? 50 : capacity - 1;
    std::cerr << "rows=" << n << " resident=" << resident << "/50 free_before_blocks_mib=" << free / MiB
              << "\n";
    int fp4blocks = 0;
    for (int i = 0; i < blocks; i++)
        fp4blocks += use_fp4(o.attention, n, i);
    std::cerr << "attention_fp4_blocks=" << fp4blocks << " attention_fp8_blocks=" << blocks - fp4blocks << "\n";
    std::cerr << "refine_last=" << !o.fast << "\n";
    LayerStore store(f, capacity, o.attention, prefetch);
    std::cerr << "decode_schedule=" << (early ? "per_seed" : "after_dit") << "\n";
    std::optional<Weights> decoder;
    if (early)
        decoder.emplace(vae, decoder_weights);
    timer.log("dit_load");
    auto prefetch_decoder = std::async(std::launch::async, [&vae] { vae.warm("decoder."); });
    Profile prof{o.profile};
    vector<vector<float>> results;
    for (int image = 0; image < o.count; image++) {
        auto z = initial_noise(o.width / 16, o.height / 16, o.seed + image, o.philox);
        vector<B> z16(z.size());
        for (int step = 0; step < 6; step++) {
            std::copy(z.begin(), z.end(), z16.begin());
            gpu(cudaMemcpyAsync(patch.ptr, z16.data(), patch.bytes, cudaMemcpyHostToDevice));
            gpu(cudaMemcpyAsync(work.x, text.ptr, text.bytes, cudaMemcpyDeviceToDevice));
            if (nr)
                gpu(cudaMemcpyAsync(work.x + nt * D, fixed.ptr, fixed.bytes, cudaMemcpyDeviceToDevice));
            auto *output = work.x + (nt + nr) * D;
            gemm(output, patch.at(), pw, out, D, 96);
            bias(output, pb, out, D);
            float *cur = curve.at<float>() + step * 8;
            prof.mark("setup");
            const bool refine = !o.fast && step == 5;
            store.forward(work, n, tag.at<int>(), cur, r.at<float2>(), prof, step, refine);
            project_ada(work.ada.at<float>(), fw, fb, cur, 1, step);
            norm(work.a, output, fn, out, D, 1e-5, {work.ada.at<float>(), zeros.at<int>()});
            gemm(work.b, work.a, finalW + step * 96 * D, out, 96, D);
            bias(work.b, finalB + step * 96, out, 96);
            gpu(cudaMemcpy(z16.data(), work.b, patch.bytes, cudaMemcpyDeviceToHost));
            // A slightly longer final update suppresses fine grain on the
            // NVFP4 checkpoint. The conditioning timesteps are unchanged.
            float delta = (f.sigmas[step] - f.sigmas[step + 1]) * (refine ? 1.15f : 1.f);
            double sum = 0;
            for (size_t i = 0; i < z.size(); i++) {
                z[i] += float(z16[i]) * delta;
                sum += z[i] * z[i];
            }
            require(std::isfinite(sum), "non-finite DiT output");
            if (o.profile)
                std::cerr << "step=" << step << " latent_rms=" << std::sqrt(sum / z.size()) << "\n";
        }
        timer.log("denoise");
        prof.report();
        if (decoder) {
            Timer decode_timer;
            emit(image, decode(*decoder, z, o.width, o.height, &work.large));
            timer.log("decode");
            decode_ms += decode_timer.ms();
        } else
            results.push_back(std::move(z));
    }
    return results;
}

void generate(const Options &o, const Conditioning &cond, const vector<Image> &images, const File &vae,
              const ImageSink &emit) {
    Timer total;
    double decode_ms = 0;
    auto pending = denoise(o, cond, images, vae, emit, decode_ms);
    std::cerr << "dit_total_ms=" << total.ms() - decode_ms << "\n";
    if (pending.empty())
        return;
    Timer timer;
    Weights decoder(vae, decoder_weights);
    for (int i = 0; i < o.count; i++) {
        emit(i, decode(decoder, pending[i], o.width, o.height));
        timer.log("decode");
    }
}
