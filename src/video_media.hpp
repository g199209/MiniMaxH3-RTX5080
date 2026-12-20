#pragma once
#include "video.hpp"
namespace video {
void check_encoders(const Options &);
void export_video(const Options &, const std::function<tela::engine::Decoded()> &, Timer &);
} // namespace video
