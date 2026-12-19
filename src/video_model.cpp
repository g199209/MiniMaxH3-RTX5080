#include "backbone.hpp"
#include "models/h3/config.h"
#include "models/h3/lora_policy.h"
#include "video.hpp"
#include <fstream>
#include <nlohmann/json.hpp>
#include <unistd.h>

namespace video {
namespace av = tela::model;
void validate(const File &file) {
    // Check the actual tensor contract, including the packed K dimension.
    auto tensor = [&](const string &key, vector<int> shape, const string &type) {
        const auto &v = file.get(key);
        size_t n = 1;
        for (int extent : shape)
            n *= extent;
        size_t stride = type == "F32" ? 4 : (type == "BF16" || type == "F16" ? 2 : 1);
        require(v.shape == shape && v.dtype == type && v.bytes == n * stride,
                "bad " + key + " (expected video NVFP4 rank 32)");
    };
    tensor("audio_patch_proj.weight", {5376, 32}, "BF16");
    tensor("video_patch_proj.weight", {5376, 96}, "BF16");
    tensor("final_layer.video_out.weight", {96, 5376}, "BF16");
    tensor("final_layer.audio_out.weight", {32, 5376}, "BF16");
    tensor("adaln_t_table", {1025, 8}, "F32");
    tensor("rope.inv_freq", {16}, "F32");
    for (int i = 0; i < 50; ++i) {
        auto prefix = "blocks." + to_string(i) + ".";
        tensor(prefix + "adaln_proj.linear.weight", {96768, 8}, "BF16");
        tensor(prefix + "adaln_proj.linear.bias", {96768}, file.prepacked ? "BF16" : "F16");
        for (auto *suffix : {"norm1.weight", "norm2.weight"})
            tensor(prefix + suffix, {5376}, "BF16");
        for (auto *suffix : {"attn.q_norm.weight", "attn.k_norm.weight"})
            tensor(prefix + suffix, {128}, "BF16");
        auto check = [&](string name, int n, int k) {
            string p = prefix + name;
            tensor(p + ".weight", {n, k / 2}, "U8");
            tensor(p + ".weight_scale", {n, k / 16}, "F8_E4M3");
            require(file.get(p + ".weight_scale_2", 4).dtype == "F32", "invalid scale");
            tensor(p + ".smooth_scale", {k}, "BF16");
            tensor(p + ".lora_up", {n, 32}, "BF16");
            tensor(p + ".lora_down", {32, k}, "BF16");
        };
        check("attn.qkv_proj", 21504, 5376);
        check("attn.out_proj", 5376, 7168);
        check("mlp.fc1", 28672, 5376);
        check("mlp.fc2", 5376, 14336);
    }
}

void select_checkpoint(Options &o) {
    const bool reference = !o.pictures.empty() || !o.guides.empty() || !o.audio.empty();
    if (o.model.empty())
        o.model = "sulphur-3-ref2va";
    const std::map<string, string> names = {{"fl2va", "minimax-h3-fl2va-nvfp4"},
                                            {"ref2va", "minimax-h3-ref2va-nvfp4"},
                                            {"singularity", "minimax-h3-singularity-v1.3-ref2va-nvfp4"},
                                            {"singularity-v2", "singularity-v2-nvfp4"},
                                            {"sulphur-3", "sulphur-3-nvfp4"},
                                            {"sulphur-3-ref2va", "sulphur-3-ref2va-nvfp4"}};
    if (names.contains(o.model))
        o.checkpoint = o.root / "diffusion_models" / (names.at(o.model) + ".safetensors");
    else
        o.checkpoint = o.model;
    // Turbo is more sensitive to folding at two steps. Keep it dynamic.
    // Explicit --lora and --schedule always operate on the requested base.
    if (o.model == "sulphur-3-ref2va" && !o.fast_preview && o.adapter.empty() && o.schedule.empty()) {
        auto folded = o.checkpoint.parent_path() / "sulphur-3-ref2va-flex.h3";
        if (fs::is_regular_file(folded)) {
            o.checkpoint = folded;
            o.schedule = "flex";
        }
    }
    require(fs::is_regular_file(o.checkpoint), "missing video checkpoint: " + o.checkpoint.string());
    if (o.model == "fl2va" || o.model == "sulphur-3")
        require(!reference, "use a reference-capable checkpoint for --ref");
    if (o.model == "ref2va")
        require(reference, "Ref2VA needs a reference");
}

namespace {
// Older exports did not distinguish a plain SM120 layout from a folded one.
string fold_state(const File &file, const fs::path &path) {
    if (!file.folded_lora.empty()) {
        const auto &value = file.folded_lora;
        require(value == "none" || value == "flex" || value == "turbo" || value == "custom",
                "invalid h3.folded_lora metadata");
        return value;
    }
    auto stem = path.stem().string();
    if (stem == "flex" || stem.ends_with("-flex"))
        return "flex";
    if (stem == "turbo" || stem.ends_with("-turbo"))
        return "turbo";
    return file.prepacked ? "unknown" : "none";
}
} // namespace

void resolve(Options &o, const File &file) {
    const bool reference = !o.pictures.empty() || !o.guides.empty() || !o.audio.empty();
    const auto folded = fold_state(file, o.checkpoint);
    if (folded == "flex" || folded == "turbo") {
        require(!o.fast_preview || folded == "turbo",
                "--fast-preview would add Turbo to folded Flex. Omit --model for the preview preset.");
        require(o.schedule.empty() || o.schedule == folded,
                "checkpoint has a folded " + folded + " LoRA. Use --schedule " + folded);
        o.schedule = folded;
    }
    // Sulphur's Ref2VA checkpoint uses the same adapters for text and endpoint conditioning.
    const bool ref_adapter = reference || o.model == "sulphur-3-ref2va";
    if (o.adapter.empty() && o.schedule.empty()) {
        if (o.fast_preview || o.model == "ref2va")
            o.adapter = "turbo";
        else if (o.model == "sulphur-3-ref2va" || o.model == "fl2va")
            o.adapter = "flex";
    }
    if (o.adapter == "none")
        o.adapter.clear();
    if (!o.adapter.empty()) {
        require(folded != "unknown", "legacy packed checkpoint has no LoRA metadata. Use the original "
                                     "base checkpoint for a runtime LoRA, or specify only --schedule.");
        require(folded == "none", "checkpoint already has a folded " + folded +
                                      " LoRA. Omit --lora or select an unfused base checkpoint.");
    }
    if (o.adapter == "turbo")
        o.adapter = o.root / "loras" /
                    (ref_adapter ? "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors"
                                 : "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors");
    if (o.adapter == "flex")
        o.adapter = o.root / "loras" /
                    (ref_adapter ? "pika_h3_flex_ref2va_v1_bf16.safetensors"
                                 : "pika_h3_flex_fl2va_v1_bf16.safetensors");
    if (!o.adapter.empty())
        require(fs::is_regular_file(o.adapter),
                "missing LoRA: " + o.adapter.string() + " (use --lora none for base weights)");
    auto &p = o.pack;
    if (o.schedule.empty())
        o.schedule = o.adapter.empty()                                           ? "base"
                     : o.adapter.filename().string().starts_with("pika_h3_flex") ? "flex"
                                                                                 : "turbo";
    require(o.schedule == "base" || o.schedule == "flex" || o.schedule == "turbo",
            "expected --schedule base, flex or turbo");
    const bool flex = o.schedule == "flex";
    if (!o.steps) {
        if (o.schedule == "turbo")
            o.steps = o.fast_preview ? 2 : ref_adapter ? 4 : 8;
        else
            o.steps = flex ? 6 : 25;
    }
    p.sampler = o.schedule == "base" ? av::Sampler::euler : av::Sampler::lcm;
    p.shift_video = flex ? 12.f : 6.f;
    p.shift_audio = 3.f;
    if (flex && o.steps == 6)
        p.knots = {1.f, .972973f, .923077f, .8f, .571429f, .333333f, 0.f};
    else
        p.knots = av::shifted_schedule(o.steps, p.shift_video);
    p.audio_mode = o.silent        ? tela::engine::AudioMode::none
                   : o.reuse_audio ? tela::engine::AudioMode::forced
                                   : tela::engine::AudioMode::generate;
}

namespace {
// Store tensors in name order inside each block. FP4 scale tiles and the
// smoothed down projection come from the same kernels used at runtime.
void prepare_layout(const File &file, const fs::path &path, const string &folded) {
    require(!file.prepacked, "checkpoint is already packed");
    vector<tela::TensorSpec> specs;
    auto in_slot = [](const string &key) {
        return key.starts_with("blocks.") && !key.ends_with(".weight_scale_2");
    };
    for (bool slot : {false, true}) {
        for (const auto &[key, t] : file.tensors) {
            if (in_slot(key) != slot)
                continue;
            const char *dtype = slot && key.ends_with(".linear.bias") ? "BF16" : t.dtype.c_str();
            specs.push_back({string(File::layout_v1) + key, dtype, {t.shape.begin(), t.shape.end()}, t.bytes});
        }
    }
    std::pair<string, string> meta[]{{File::fold_key, folded}};
    tela::SafetensorsStreamWriter out(path, specs, meta);
    Weights staging(file, h3dit::slot);
    string layer;
    for (const auto &spec : specs) {
        auto key = spec.name.substr(File::layout_v1.size());
        if (!in_slot(key)) {
            auto &t = file.get(key);
            out.write_host(t.data, t.bytes);
            continue;
        }
        auto prefix = key.substr(0, key.find('.', 7) + 1);
        if (prefix != layer) {
            staging.reset();
            h3dit::Layer bind(staging, prefix, nullptr, true);
            layer = prefix;
        }
        require(spec.bytes % 256 == 0, "unaligned tensor " + key);
        out.write_dev(staging.map.at(key), spec.bytes, nullptr);
    }
    out.finish();
}

// Tela exports portable weights without recording its folded adapters.
// Preserve all tensor offsets relative to the end of the extended header.
void write_folded_portable(const File &file, const fs::path &path, const string &folded) {
    uint64_t size;
    memcpy(&size, file.base, sizeof(size));
    const char *data = file.base + 8 + size;
    auto header = nlohmann::ordered_json::parse(file.base + 8, data);
    header["__metadata__"][File::fold_key] = folded;
    auto text = header.dump();
    text.resize((text.size() + 7) / 8 * 8, ' ');
    size = text.size();
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(&size), sizeof(size));
    out.write(text.data(), text.size());
    out.write(data, file.len - (data - file.base));
    out.close();
}
} // namespace

int convert_model(int argc, char **argv) {
    fs::path input, output;
    av::W4A4LoadOptions opts;
    vector<tela::lora::File> adapters;
    string preset;
    for (int i = 2; i < argc; ++i) {
        string key = argv[i];
        if (key == "--help") {
            std::cout
                << "h3 convert --input MODEL.safetensors -o VIDEO.safetensors|VIDEO.h3 [--act-scales FILE] "
                   "[--hessians DIR] [--fold LORA ...]\n";
            return 0;
        }
        require(i + 1 < argc, "missing value for " + key);
        fs::path val = argv[++i];
        if (key == "--input")
            input = val;
        else if (key == "-o" || key == "--output")
            output = val;
        else if (key == "--fold") {
            for (const auto &prior : adapters)
                require(!fs::equivalent(prior.path, val), "cannot --fold the same LoRA twice");
            auto name = val.filename().string();
            if (name.starts_with("pika_h3_flex") ||
                (name.starts_with("minimax_h3_") && name.contains("_turbo_"))) {
                require(preset.empty(), "cannot --fold two acceleration LoRAs");
                preset = name.starts_with("pika_h3_flex") ? "flex" : "turbo";
            }
            adapters.push_back({val, 1.f, tela::lora::Apply::fold});
        } else if (key == "--act-scales")
            opts.act_scales = val;
        else if (key == "--hessians")
            opts.hessians_dir = val;
        else
            throw std::runtime_error("unknown converter argument " + key);
    }
    require(!input.empty() && !output.empty(), "expected --input and -o");
    require(!fs::exists(output), "output already exists");
    File f(input);
    auto folded = fold_state(f, input);
    if (!adapters.empty()) {
        require(folded == "none", "cannot --fold a LoRA into an already folded or unmarked packed checkpoint");
        folded = preset.empty() ? "custom" : preset;
    }
    require(f.tensors.contains("audio_patch_proj.weight"), "expected H3 video DiT");
    require(f.tensors.contains("adaln_t_table"), "run AdaLN preprocessing on the full checkpoint first");
    require(!f.tensors.contains("blocks.0.attn.qkv_proj.weight_codebook"),
            "convert from BF16 or INT8, not W4A8");
    if (!output.parent_path().empty())
        fs::create_directories(output.parent_path());
    auto tmp = output;
    tmp += ".partial-" + to_string(getpid());
    bool pack = output.extension() == ".h3";
    auto intermediate = tmp;
    intermediate += ".standard";
    require(!fs::exists(tmp) && !fs::exists(intermediate), "temporary output already exists");
    try {
        if (f.tensors.contains("blocks.0.attn.qkv_proj.smooth_scale")) {
            require(adapters.empty() && opts.hessians_dir.empty() && opts.act_scales.empty(),
                    "NVFP4 is already calibrated. Fold adapters on the BF16 or INT8 source.");
            validate(f);
            if (pack)
                prepare_layout(f, tmp, folded);
            else {
                require(!f.prepacked, "expected a standard video source");
                fs::copy_file(input, tmp);
            }
        } else {
            opts.on_calibrate = [](int done, int total, double elapsed_ms, std::string_view label) {
                std::cerr << label << " " << done << "/" << total << " elapsed_ms=" << elapsed_ms << "\n";
            };
            const auto lines = av::linears_for(true);
            auto stack = tela::lora::open(adapters, lines.all, av::lora_policy());
            const bool annotate = pack || folded != "none";
            av::export_self_contained_nvfp4(input, stack, annotate ? intermediate : tmp, nullptr, opts);
            if (annotate) {
                File converted(intermediate);
                validate(converted);
                if (pack)
                    prepare_layout(converted, tmp, folded);
                else
                    write_folded_portable(converted, tmp, folded);
                fs::remove(intermediate);
            }
        }
        validate(File(tmp));
        fs::create_hard_link(tmp, output);
        fs::remove(tmp);
    } catch (...) {
        std::error_code ec;
        fs::remove(tmp, ec);
        fs::remove(intermediate, ec);
        throw;
    }
    std::cout << output << " NVFP4 rank=32 bytes=" << fs::file_size(output) << "\n";
    return 0;
}
} // namespace video
