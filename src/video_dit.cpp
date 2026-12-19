#include "backbone.hpp"
#include "models/h3/kernels/dit_embed.h"
#include "video.hpp"
#include <nvml.h>

namespace video {
namespace {
using namespace h3dit;
using Kind = tela::layout::Kind;
namespace embed = tela::embed;
namespace av = tela::model;

// The packed AV sequence and the local attention kernels use the same (t,y,x)
// order but different stored precision for RoPE. Keep our FP32 rotation table.
Buffer rotations(const File &file, const tela::layout::Layout &layout) {
    float freq[16];
    memcpy(freq, file.get("rope.inv_freq", sizeof(freq)).data, sizeof(freq));
    vector<float2> angles;
    angles.reserve(48ull * layout.rows);
    for (double coordinate : layout.positions)
        for (float base : freq)
            angles.push_back(rotation(float(coordinate) * base));
    require(angles.size() == 48ull * layout.rows, "invalid AV positions");
    return upload(angles);
}

struct Projection {
    B *weight;
    float *bias;
    int width;
    Projection(Weights &io, const string &key, int channels) : width(channels) {
        weight = io.b(key + ".weight", size_t(D) * width);
        size_t count = key.starts_with("final_layer") ? width : D;
        const auto &t = io.file.get(key + ".bias", count * 4);
        require(t.dtype == "F32", "invalid bias type for " + key);
        bias = static_cast<float *>(io.load(key + ".bias", count * 4));
    }
    void input(const float *src, int n, B *dst) const {
        embed::project(src, n, width, weight, bias, dst, nullptr);
    }
    void output(const B *src, int n, const B *norm, float *shift, float *dst) const {
        embed::run_head(src, n, norm, 1.e-5f, shift, shift + D, weight, bias, width, dst, nullptr);
    }
};
struct Segment {
    int start = 0, rows = 0;
};

size_t available() {
    size_t free, total;
    gpu(cudaMemGetInfo(&free, &total));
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
    return free;
}
} // namespace

tela::model::Result sample(const Options &o, const File &file, const tela::model::Request &r,
                           const std::function<void()> &start_decode_prep) {
    Timer timer;
    std::unique_ptr<File> adapter;
    if (!o.adapter.empty())
        adapter = std::make_unique<File>(o.adapter);
    const auto &layout = r.layout;
    int n = layout.rows, m = (n + 127) / 128 * 128, nt = layout.tags.size();
    require(n > nt && n <= 131072 && nt > 0 && r.text.size() == size_t(nt) * 5120,
            "unsupported sequence length or text width");
    const bool locked = o.reuse_audio;
    require(r.mask_video.empty() && (locked ? (!r.mask_audio.empty() && r.mask_audio.size() == r.audio.size() &&
                                               std::all_of(r.mask_audio.begin(), r.mask_audio.end(),
                                                           [](float f) { return f == 0; }))
                                            : r.mask_audio.empty()),
            "unsupported latent mask");
    const size_t nv = r.video.size(), na = r.audio.size(), count = nv + na;
    require(nv == size_t(r.video_t) * r.video_h * r.video_w * 24 && na == size_t(r.audio_t) * 64,
            "invalid AV latent geometry");
    std::cerr << "rows=" << n << " text=" << nt << " latent_frames=" << r.video_t
              << " audio_ticks=" << r.audio_t << "\n";
    // Four distinct times suffice for noisy video/text, noisy audio and clean AV references.
    Prefetch prefetch(file, "blocks.", blocks);
    Work w(m, nt, 4, 16384);
    Buffer text(2ull * nt * D);
    w.refine(file, text, r.text, adapter.get());
    auto rope = rotations(file, layout);
    Weights io(file, 16 * MiB);
    Projection vi(io, "video_patch_proj", 96), ai(io, "audio_patch_proj", 32);
    Projection vo(io, "final_layer.video_out", 96), ao(io, "final_layer.audio_out", 32);
    auto *norm = io.b("final_layer.norm.weight", D);
    auto *hw = io.b("final_layer.adaln_proj.linear.weight", 2 * D * 8);
    auto *hb = io.b("final_layer.adaln_proj.linear.bias", 2 * D);
    auto *table = static_cast<float *>(io.load("adaln_t_table", 1025 * 8 * 4));

    // Project all fixed input segments once, then restore them each evaluation.
    Segment video, audio;
    int fixedRows = n - nt - int(nv / 96) - int(na / 32);
    require(fixedRows >= 0, "invalid conditioning length");
    Buffer fixed(2ull * fixedRows * D);
    int fixedStart = n - fixedRows;
    {
        auto cv = upload(r.cond_video), ca = upload(r.cond_audio);
        size_t v = 0, a = 0;
        for (auto &s : layout.segments) {
            Segment seg{layout.engine_row.at(s.begin), s.end - s.begin};
            if (s.kind == Kind::video)
                video = seg;
            else if (s.kind == Kind::audio)
                audio = seg;
            else if (s.kind != Kind::text) {
                require(seg.start >= fixedStart && seg.start + seg.rows <= n, "noncontiguous AV reference");
                auto *dst = fixed.at() + size_t(seg.start - fixedStart) * D;
                if (s.kind == Kind::cond_audio || s.kind == Kind::ref_audio) {
                    require(a + seg.rows * 32 <= r.cond_audio.size(), "invalid audio conditioning");
                    ai.input(ca.at<float>() + a, seg.rows, dst);
                    a += seg.rows * 32;
                } else {
                    require(v + seg.rows * 96 <= r.cond_video.size(), "invalid visual conditioning");
                    vi.input(cv.at<float>() + v, seg.rows, dst);
                    v += seg.rows * 96;
                }
            }
        }
        require(v == r.cond_video.size() && a == r.cond_audio.size(), "unused conditioning rows");
    }
    require(video.rows * 96 == nv && audio.rows * 32 == na && video.start == nt + audio.rows &&
                (!na || audio.start == nt),
            "unexpected AV row layout");
    Buffer x(count * 4), denoised(count * 4), noise(count * 4), projected(std::max(nv, na) * 4);
    auto put = [&](Buffer &dst, const vector<float> &v, const vector<float> &a) {
        gpu(cudaMemcpy(dst.ptr, v.data(), nv * 4, cudaMemcpyHostToDevice));
        if (na)
            gpu(cudaMemcpy(dst.at<float>() + nv, a.data(), na * 4, cudaMemcpyHostToDevice));
    };
    // Reused audio is a clean conditioning stream at every diffusion step.
    // PackSettings stores clean audio in the rescaled sampler domain.
    put(x, r.video, locked ? r.clean_audio : r.audio);
    // One BF16 residual for the joint sequence, local to this clip. Reserve
    // it before deciding how many blocks to keep resident.
    const bool reuse = o.reuse_steps();
    Buffer delta(reuse ? 2ull * n * D : 0);
    Buffer minus = reuse ? upload(vector<B>(D, B(-1.f))) : Buffer{};
    const size_t free = available(), reserve = 640 * MiB;
    int capacity =
        free <= reserve ? 0 : std::min<int>(blocks, (free - reserve) / (adapter ? adapted_slot : slot));
    require(capacity >= 19, "insufficient VRAM for sequence, reduce duration or size");
    LayerStore store(file, capacity, o.attention, prefetch, adapter.get(), true);
    std::cerr << "resident=" << blocks - store.streamed << "/50\n";
    timer.log("video_load");
    start_decode_prep();
    Profile profile{o.profile};
    Timer sampling;
    auto *rows = projected.at<float>();
    for (int step = 0; step + 1 < int(r.sigmas.size()); ++step) {
        Timer tick;
        float sigma = r.sigmas.at(step);
        auto mod = av::assign_modulation(r, sigma);
        int times = mod.timesteps.size();
        require(times > 0 && times <= 4 && mod.row_mod.size() == size_t(n), "unsupported AV modulation");
        auto times_gpu = upload(mod.timesteps), tags = upload(mod.row_mod);
        Buffer curves(times * 8 * 4);
        embed::sample_curve(table, times_gpu.at<float>(), times, curves.at<float>(), nullptr);
        gpu(cudaMemcpyAsync(w.x, text.ptr, text.bytes, cudaMemcpyDeviceToDevice));
        if (fixedRows)
            gpu(cudaMemcpyAsync(w.x + size_t(fixedStart) * D, fixed.ptr, fixed.bytes,
                                cudaMemcpyDeviceToDevice));
        B *visual = w.x + size_t(video.start) * D, *sound = w.x + size_t(audio.start) * D;
        embed::patchify(x.at<float>(), r.video_t, r.video_h, r.video_w, rows, nullptr);
        vi.input(rows, video.rows, visual);
        const float sigma_a = av::shift_sigma(sigma, r.shift_video, r.shift_audio);
        if (na) {
            embed::pack_audio(x.at<float>() + nv, r.audio_t, locked ? 1.f / r.audio_scale : sigma_a / sigma,
                              rows, nullptr);
            ai.input(rows, audio.rows, sound);
        }
        profile.mark("setup");
        auto run = [&](int begin, int end) {
            store.forward(w, n, tags.at<int>(), curves.at<float>(), rope.at<float2>(), profile, step, false,
                          times, begin, end);
        };
        if (!reuse || step < 2) {
            run(0, blocks);
        } else {
            // Steps 3 and 5 cache F(x)-x. Steps 4 and 6 apply that update
            // to their own hidden states, which contain fresh sampler noise.
            constexpr int first = 3, end = 31;
            run(0, first);
            if (step % 2 == 0) {
                gpu(cudaMemsetAsync(delta.ptr, 0, delta.bytes));
                add(delta.at(), w.x, n, D, {}, minus.at());
                profile.mark("cache");
                run(first, end);
                add(delta.at(), w.x, n, D);
                profile.mark("cache");
            } else {
                add(w.x, delta.at(), n, D);
                profile.mark("reuse");
            }
            run(end, blocks);
        }
        auto *head = w.ada.at<float>();
        project_video_ada(head, hw, hb, curves.at<float>(), times, 2 * D);
        vo.output(visual, video.rows, norm, head + 2 * D * mod.video_t, rows);
        embed::denoise(rows, r.video_t, r.video_h, r.video_w, x.at<float>(), sigma, denoised.at<float>(),
                       nullptr);
        if (na && !locked) {
            ao.output(sound, audio.rows, norm, head + 2 * D * mod.audio_t, rows);
            embed::denoise_audio(rows, r.audio_t, x.at<float>() + nv, sigma, sigma_a, r.audio_scale,
                                 denoised.at<float>() + nv, nullptr);
        }
        const auto coef = av::step_coeffs(r.sampler, r.sigmas, step, r.shift_video);
        if (coef.c_eps)
            put(noise, r.step_noise_video.at(step), r.step_noise_audio.at(step));
        av::steps::linear(x.at<float>(), denoised.at<float>(), nullptr, nullptr,
                          coef.c_eps ? noise.at<float>() : nullptr, locked ? nv : count, coef, nullptr);
        gpu(cudaDeviceSynchronize());
        std::cerr << "step=" << step + 1 << " step_ms=" << tick.ms() << "\n";
        profile.report();
    }
    sampling.log("denoise");
    av::Result result;
    result.video = download(x.at<float>(), nv);
    if (na)
        result.audio = download(x.at<float>() + nv, na);
    auto finite = [](float f) { return std::isfinite(f); };
    require(std::all_of(result.video.begin(), result.video.end(), finite) &&
                std::all_of(result.audio.begin(), result.audio.end(), finite),
            "nonfinite AV latent");
    return result;
}
} // namespace video
