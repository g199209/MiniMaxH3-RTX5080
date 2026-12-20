#include "dlss/kernels.hpp"
#include "h3.hpp"

int main() {
    using namespace video::nr;
    constexpr int w = 8, h = 4, n = w * h;
    auto rgba = upload(vector<uchar4>(n, make_uchar4(255, 0, 0, 255)));
    Buffer current(n * sizeof(float4)), history(n * sizeof(float4)), motion(n * sizeof(float4)), blend(2);
    // Two flow cells per row, with padding. A one-pixel left shift in a
    // four-pixel source must become two pixels in the eight-pixel output.
    auto vectors = upload(vector<short2>{
        {-32, 16}, {-32, 16}, {1024, 1024}, {1024, 1024}, {-32, 16}, {-32, 16}, {1024, 1024}, {1024, 1024}});
    auto run = [&](const uint8_t *flow) {
        prepare(rgba.at<uint8_t>(), current.at<float>(), history.at<float>(), motion.at<float>(), w, h, 2, 2,
                flow, 4 * sizeof(short2), blend.at<uint8_t>(), nullptr);
        gpu(cudaGetLastError());
    };
    run(nullptr);
    require(download(blend.at<uint16_t>(), 1)[0] == 0, "first frame used history");
    for (auto p : download(history.at<float4>(), n))
        require(p.x == 1 && p.y == 0 && p.z == 0 && p.w == 1, "first frame history");
    for (auto p : download(motion.at<float4>(), n))
        require(p.x == 0 && p.y == 0, "first frame motion");

    // Publish the previous result from the padded network layout.
    vector<float4> image((w + 2) * h, make_float4(1, 1, 1, 1));
    for (int y = 0; y < h; ++y)
        std::fill_n(image.begin() + y * (w + 2), w, make_float4(0, .5f, 1, 1));
    auto output = upload(image);
    publish(rgba.at<uint8_t>(), output.at<float>(), history.at<float>(), w, h, w + 2, nullptr);
    gpu(cudaGetLastError());
    for (auto p : download(rgba.at<uchar4>(), n))
        require(p.x == 0 && p.y == 128 && p.z == 255 && p.w == 255, "RGBA8 output or pitch");
    run(vectors.at<uint8_t>());
    require(download(blend.at<uint16_t>(), 1)[0] == 0x3c00, "history blend should be FP16 one");
    for (auto p : download(motion.at<float4>(), n))
        require(p.x == -2 && p.y == .5f, "backward motion scaling or stride");
    for (auto p : download(history.at<float4>(), n))
        require(p.x == 0 && p.y == .5f && p.z == 1, "history lost precision or was reset");
}
