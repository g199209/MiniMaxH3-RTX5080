#include "h3.hpp"
#include <csetjmp>
#include <jpeglib.h>
#include <png.h>
namespace {
struct JpegError {
    jpeg_error_mgr base;
    std::jmp_buf target;
};
void jpeg_failure(j_common_ptr info) { std::longjmp(reinterpret_cast<JpegError *>(info->err)->target, 1); }
Image read_jpeg(const fs::path &p) {
    std::unique_ptr<FILE, decltype(&fclose)> fp(fopen(p.c_str(), "rb"), fclose);
    require(bool(fp), "cannot open reference");
    auto img = std::make_unique<Image>();
    jpeg_decompress_struct s{};
    JpegError e{};
    s.err = jpeg_std_error(&e.base);
    e.base.error_exit = jpeg_failure;
    if (setjmp(e.target)) {
        jpeg_destroy_decompress(&s);
        throw std::runtime_error("invalid JPEG");
    }
    jpeg_create_decompress(&s);
    jpeg_stdio_src(&s, fp.get());
    jpeg_read_header(&s, TRUE);
    s.out_color_space = JCS_RGB;
    jpeg_start_decompress(&s);
    img->w = s.output_width;
    img->h = s.output_height;
    img->rgb.resize(size_t(img->w) * img->h * 3);
    while (s.output_scanline < s.output_height) {
        auto *row = img->rgb.data() + size_t(s.output_scanline) * img->w * 3;
        jpeg_read_scanlines(&s, &row, 1);
    }
    jpeg_finish_decompress(&s);
    jpeg_destroy_decompress(&s);
    return std::move(*img);
}
Image read(const fs::path &p) {
    png_image in{};
    in.version = PNG_IMAGE_VERSION;
    if (!png_image_begin_read_from_file(&in, p.c_str())) {
        png_image_free(&in);
        return read_jpeg(p);
    }
    in.format = PNG_FORMAT_RGB;
    Image img{int(in.width), int(in.height), vector<unsigned char>(PNG_IMAGE_SIZE(in))};
    if (!png_image_finish_read(&in, nullptr, img.rgb.data(), 0, nullptr)) {
        png_image_free(&in);
        throw std::runtime_error("invalid PNG");
    }
    return img;
}
} // namespace
Image read_image(const fs::path &p) {
    auto src = read(p);
    float factor = std::min(1024.f / std::min(src.w, src.h), 2048.f / std::max(src.w, src.h));
    auto dim = [&](int d) { return std::max(256, 32 * int(std::round(d * factor / 32))); };
    int w = dim(src.w), h = dim(src.h);
    if (w == src.w && h == src.h)
        return src;
    Image img{w, h, vector<unsigned char>(w * h * 3)};
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            float fy = std::max(0.f, (y + .5f) * src.h / h - .5f),
                  fx = std::max(0.f, (x + .5f) * src.w / w - .5f);
            int u = fx, v = fy;
            for (int c = 0; c < 3; c++) {
                auto get = [&](int j, int i) {
                    return float(src.rgb[(std::min(j, src.h - 1) * src.w + std::min(i, src.w - 1)) * 3 + c]);
                };
                img.rgb[(y * w + x) * 3 + c] =
                    .5f + std::lerp(std::lerp(get(v, u), get(v, u + 1), fx - u),
                                    std::lerp(get(v + 1, u), get(v + 1, u + 1), fx - u), fy - v);
            }
        }
    return img;
}
