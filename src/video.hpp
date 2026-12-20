#pragma once
#include "h3.hpp"
#include "models/h3/stages.h"
namespace video {
enum class StepReuse { Auto, Enabled, Disabled };
struct Options {
    fs::path root, checkpoint, adapter, first, last, output;
    vector<fs::path> pictures, guides, audio;
    string prompt, model, schedule;
    int width = 1344, height = 768, frames = 120, steps = 0;
    uint64_t seed = 0;
    bool fast_preview = false, reuse_audio = false, silent = false, profile = false;
    bool no_vsr = false, dlss = false;
    fs::path dlss_weights() const { return root / "dlss" / "small31.fp8"; }
    string encoder = "av1_nvenc", cq;
    bool use_vsr() const {
        return !no_vsr && !fast_preview && encoder != "libx264" &&
               ((width == 1344 && height == 768) || (width == 768 && height == 1344));
    }
    int output_width() const { return use_vsr() ? (width > height ? 3840 : 2160) : width; }
    int output_height() const { return use_vsr() ? (width > height ? 2160 : 3840) : height; }
    StepReuse step_reuse = StepReuse::Auto;
    // Evaluate after resolving the adapter, schedule and step count.
    bool reuse_steps() const {
        return step_reuse != StepReuse::Disabled && !fast_preview && schedule == "flex" && steps == 6;
    }
    AttentionMode attention = AttentionMode::Auto;
    tela::engine::PackSettings pack;
};
tela::engine::Prompt encode(const tela::engine::CodecPaths &, const tela_inputs &,
                            const tela::engine::Geometry &, const tela::engine::KeyframeInputs &);
void select_checkpoint(Options &);
void resolve(Options &, const File &);
void validate(const File &);
int convert_model(int, char **);
int run(int, char **);
tela::model::Result sample(const Options &, const File &, const tela::model::Request &,
                           const std::function<void()> &);
} // namespace video
