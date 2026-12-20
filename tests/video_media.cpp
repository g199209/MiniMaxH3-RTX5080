#include "video_media.hpp"
#include "frame_sink.hpp"
#include "video_color.hpp"
#include <unistd.h>

namespace {
void geometry() {
    video::Options o;
    require(o.use_vsr() && o.output_width() == 3840 && o.output_height() == 2160, "default UHD");
    std::swap(o.width, o.height);
    require(o.use_vsr() && o.output_width() == 2160 && o.output_height() == 3840, "portrait UHD");
    o.no_vsr = true;
    require(!o.use_vsr() && o.output_width() == 768 && o.output_height() == 1344, "native output");
    o.no_vsr = false;
    o.fast_preview = true;
    require(!o.use_vsr(), "unexpected VSR in preview");
    o.fast_preview = false;
    o.encoder = "libx264";
    require(!o.use_vsr(), "unexpected VSR with x264");
}

void colors() {
    // Two rows of 2x2 patches, with deliberately unequal Y/UV strides.
    const vector<uint8_t> line{0,   0, 0, 0,   0, 0, 255, 255, 255, 255, 255, 255,
                               255, 0, 0, 255, 0, 0, 0,   0,   255, 0,   0,   255};
    auto pixels = line;
    pixels.insert(pixels.end(), line.begin(), line.end());
    auto rgb = upload(pixels);
    Buffer y(32), uv(24);
    video::rgb_to_nv12(rgb.at<uint8_t>(), 8, 2, y.at<uint8_t>(), 16, uv.at<uint8_t>(), 24, nullptr);
    gpu(cudaGetLastError());
    auto luma = download(y.at<uint8_t>(), 32);
    auto chroma = download(uv.at<uint8_t>(), 24);
    const vector<uint8_t> expected_y{16, 16, 235, 235, 81, 81, 41, 41},
        expected_uv{128, 128, 128, 128, 90, 240, 240, 110};
    for (int i = 0; i < 8; i++)
        require(luma[i] == expected_y[i] && luma[16 + i] == expected_y[i] && chroma[i] == expected_uv[i],
                "wrong NV12 range, pitch or UV order");

    for (int w : {8, 20}) {
        int h = w == 8 ? 14 : 2;
        vector<uint8_t> source(w * h * 3, 17);
        for (int i = 0; i < 2; ++i)
            std::copy(line.begin(), line.end(), source.begin() + 3 * ((i + (h - 2) / 2) * w + (w - 8) / 2));
        auto padded = upload(source);
        Buffer rgba(8 * 2 * 4);
        video::crop_rgba(padded.at<uint8_t>(), w, h, rgba.at<uint8_t>(), 8, 2, nullptr);
        auto packed = download(rgba.at<uint8_t>(), rgba.bytes);
        for (int i = 0; i < 16; ++i)
            require(packed[i * 4 + 3] == 255 &&
                        std::equal(pixels.begin() + i * 3, pixels.begin() + i * 3 + 3, packed.begin() + i * 4),
                    "VSR crop or channel order");
        gpu(cudaMemset(y.ptr, 0, y.bytes));
        gpu(cudaMemset(uv.ptr, 0, uv.bytes));
        video::rgba_to_nv12(rgba.at<uint8_t>(), 8, 2, y.at<uint8_t>(), 16, uv.at<uint8_t>(), 24, nullptr);
        auto vy = download(y.at<uint8_t>(), 32), vu = download(uv.at<uint8_t>(), 24);
        for (int i = 0; i < 8; ++i)
            require(vy[i] == expected_y[i] && vy[16 + i] == expected_y[i] && vu[i] == expected_uv[i],
                    "VSR NV12 mismatch");
    }
}

void round_trip(const fs::path &path) {
    video::Options o;
    o.width = 320;
    o.height = 256;
    o.frames = 24;
    o.output = path;
    o.cq = "24";
    video::check_encoders(o);
    const size_t stride = 3 * o.width * o.height;
    constexpr int total = 39;
    Timer timer;
    video::export_video(
        o,
        [&] {
            require(h3media::sink, "missing device sink");
            Buffer rgb(13 * stride);
            for (int first = 0; first < total; first += 13) {
                for (int j = 0; j < 13; j++)
                    gpu(cudaMemsetAsync(rgb.at<uint8_t>(j * stride), 10 + (first + j) * 6, stride));
                h3media::sink->submit(rgb.at<uint8_t>(), first, 13, total, o.width, o.height, nullptr);
            }
            tela::engine::Decoded out;
            out.width = o.width;
            out.height = o.height;
            out.frame_count = total;
            out.audio_rate = 32000;
            out.audio.resize(total * 32000 / 24 * 2);
            for (size_t i = 0; i < out.audio.size(); ++i)
                out.audio[i] = .25f * std::sin(float(i / 2) * .14f);
            return out;
        },
        timer);
    require(!h3media::sink, "device sink leaked past decode");
    const auto guide = video::read_guide(path);
    require(guide.width == o.width && guide.height == o.height && guide.count == o.frames && guide.sound,
            "reference geometry, frame count or audio mismatch");
    for (int i = 0; i < guide.count; i++) {
        int source = std::lround(double(i) * (total - 1) / (guide.count - 1));
        int expected = 10 + 6 * source;
        require(std::abs(int(guide.rgb[i * stride + stride / 2]) - expected) <= 4,
                "wrong video frame or color range");
    }
    auto audio = video::read_soundtrack(path);
    require(audio.size() >= 64000 && audio.size() < 64000 + 2048, "unexpected AAC duration");
    require(std::any_of(audio.begin(), audio.end(), [](float x) { return x > .1f; }), "empty AAC audio");
}
} // namespace
int main() {
    fs::path out = fs::temp_directory_path() / ("h3-test-" + to_string(getpid()) + ".mp4");
    try {
        geometry();
        colors();
        round_trip(out);
        fs::remove(out);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
