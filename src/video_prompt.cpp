#include "models/h3/prompt_format.h"
#include "video.hpp"

namespace video {
namespace te = tela::text_encoder;
namespace av = tela::engine;
namespace fmt = tela::model::prompt_format;

av::Prompt encode(const av::CodecPaths &paths, const tela_inputs &input, const av::Geometry &geometry,
                  const av::KeyframeInputs &keys) {
    te::Tokenizer tokenizer(paths.tokenizer, fmt::added_tokens());
    auto config = te::Config::qwen3vl_32b();
    vector<Image> images;
    vector<te::Picture> pictures;
    auto add = [&](int w, int h, vector<uint8_t> data) {
        images.push_back({w, h, std::move(data)});
        pictures.push_back({images.back().rgb.data(), h, w});
    };
    for (int i = 0; i < input.sheet_count; ++i) {
        auto &pic = input.sheets[i];
        const auto &g = geometry.sheets.at(i);
        int w = g.vision_width, h = g.vision_height;
        add(w, h, tela::vae::fit_sheet(pic.rgb, pic.width, pic.height, w, h));
    }
    for (auto &pic : {keys.first, keys.last}) {
        if (pic.rgb)
            add(geometry.width, geometry.height,
                tela::vae::fit_cover(pic.rgb, pic.width, pic.height, geometry.width, geometry.height));
    }
    const auto prefix = fmt::format_sheets(tokenizer, pictures, config);
    te::Clip clip;
    clip.prompt = input.prompt;
    clip.standalone_audio_count = geometry.standalone_audios.size();
    // Video patches span two sampled frames. Still images reuse their own pixels.
    vector<vector<uint8_t>> second(images.size());
    int audio_index = 0;
    auto guides = av::input_guides(input, geometry.audio_mode);
    for (size_t i = 0; i < guides.size(); ++i) {
        const auto &src = guides[i];
        const auto &g = geometry.guides.at(i);
        auto &v = clip.videos.emplace_back();
        v.has_soundtrack = src.audio && g.audio.cut > 0;
        if (v.has_soundtrack)
            v.audio_label_index = ++audio_index;
        int w = g.width, h = g.height;
        for (int frame = 0; frame < g.frames; frame += 12) {
            auto pixels = tela::vae::fit_guide(src.rgb + size_t(frame) * src.width * src.height * 3, 1,
                                               src.width, src.height, g.feed_width, g.feed_height, w, h);
            if (v.frames.size() % 2 == 0) {
                images.push_back({w, h, std::move(pixels)});
                second.emplace_back();
                v.frames.push_back({images.back().rgb.data(), h, w});
            } else {
                second.back() = std::move(pixels);
                v.frames.push_back({second.back().data(), h, w});
            }
        }
    }
    auto suffix = fmt::format_clip(tokenizer, clip, config, prefix.ids.size(), prefix.next);
    ::Prompt tokens;
    auto append = [&](const te::Tokens &part) {
        int base = tokens.ids.size();
        size_t n = part.ids.size();
        require(base + n <= 16384, "Qwen input exceeds 16384 tokens");
        tokens.ids.insert(tokens.ids.end(), part.ids.begin(), part.ids.end());
        tokens.tags.insert(tokens.tags.end(), part.tags.begin(), part.tags.end());
        for (size_t i = 0; i < n; i++)
            tokens.pos.push_back({part.positions[i], part.positions[i + n], part.positions[i + 2 * n]});
        for (size_t i = 0; i < part.vision.size(); i++)
            if (!i || part.vision[i] != part.vision[i - 1] + 1)
                tokens.starts.push_back(base + part.vision[i]);
    };
    append(prefix);
    append(suffix);
    require(tokens.starts.size() == images.size() && !tokens.ids.empty(), "invalid video prompt layout");
    for (size_t i = 0; i < images.size(); ++i) {
        auto &img = images[i];
        require(img.w % 32 == 0 && img.h % 32 == 0 &&
                    tokens.starts[i] + img.w * img.h / 1024 < int(tokens.ids.size()) &&
                    tokens.ids[tokens.starts[i] + img.w * img.h / 1024] == 151653,
                "mismatched vision grid");
    }
    ::Options o;
    o.models = paths.text_encoder.parent_path();
    av::Prompt out;
    out.states = encode_text(o, tokens, images, second);
    out.tags.assign(tokens.tags.begin(), tokens.tags.end());
    return out;
}
} // namespace video
