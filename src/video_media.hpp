#pragma once
#include "video.hpp"
namespace video {
struct Guide {
    vector<uint8_t> rgb;
    int width = 0, height = 0, count = 0;
    bool sound = false;
};
Guide read_guide(const fs::path &);
vector<float> read_soundtrack(const fs::path &);
void check_dlss(const Options &);
void check_encoders(const Options &);
void export_video(const Options &, const std::function<tela::engine::Decoded()> &, Timer &);
} // namespace video
