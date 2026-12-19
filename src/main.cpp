#include "h3.hpp"
#ifdef H3_VIDEO
namespace video {
int run(int, char **);
int convert_model(int, char **);
} // namespace video
#endif
#include <charconv>
#include <future>
#include <iomanip>
#include <png.h>
#include <random>
#include <sstream>
namespace {
template <class T> T number(std::string_view v) {
    T n;
    auto [ptr, err] = std::from_chars(v.data(), v.data() + v.size(), n);
    require(err == std::errc{} && ptr == v.data() + v.size(), "invalid integer: " + string(v));
    return n;
}
Options parse(int argc, char **argv) {
    Options o;
    o.models = getenv("H3_MODELS") ? getenv("H3_MODELS") : "models";
    o.seed = std::mt19937_64(std::random_device{}())();
    for (int i = 1; i < argc; i++) {
        string arg = argv[i];
        auto value = [&]() {
            require(++i < argc, "missing value for " + arg);
            return string(argv[i]);
        };
        if (i == 1 && arg == "generate")
            continue;
        if (arg == "--models")
            o.models = value();
        else if (arg == "--prompt")
            o.prompt = value();
        else if (arg == "--attention") {
            auto name = value();
            if (name == "fp8")
                o.attention = AttentionMode::FP8;
            else if (name == "fp4")
                o.attention = AttentionMode::FP4;
            else if (name != "auto")
                throw std::runtime_error("expected auto, fp8 or fp4");
        } else if (arg == "--rng") {
            auto rng = value();
            require(rng == "philox" || rng == "mt19937", "expected philox or mt19937");
            o.philox = rng == "philox";
        } else if (arg == "--seed")
            o.seed = number<uint64_t>(value());
        else if (arg == "--count")
            o.count = number<int>(value());
        else if (arg == "--ref")
            o.refs.emplace_back(value());
        else if (arg == "-o" || arg == "--output")
            o.out = value();
        else if (arg == "--fast")
            o.fast = true;
        else if (arg == "--profile")
            o.profile = true;
        else if (arg == "--size") {
            string v = value();
            auto pos = v.find('x');
            require(pos != string::npos, "expected WIDTHxHEIGHT");
            o.width = number<int>(v.substr(0, pos));
            o.height = number<int>(v.substr(pos + 1));
        } else
            throw std::runtime_error("unknown argument " + arg);
    }
    require(!o.prompt.empty(), "--prompt is required");
    require(o.count > 0, "--count must be positive");
    // UHD has an odd latent height. Denoise a full 136-row latent and
    // discard eight rows of RGB on each side when writing the PNG.
    if (o.width == 3840 && o.height == 2160) {
        o.height = 2176;
        o.crop_y = 8;
    }
    require(o.width >= 256 && o.height >= 256 && o.width % 32 == 0 && o.height % 32 == 0 &&
                int64_t(o.width) * o.height <= 20000000,
            "size must be multiples of 32, at least 256 per axis and at most 20,000,000 pixels");
    if (o.out.empty())
        o.out = o.count == 1 ? "output.png" : "outputs";
    if (o.count == 1)
        require(o.out.extension() == ".png", "expected PNG output path");
    else
        require(o.out.extension() != ".png",
                "use a directory for multiple images (default 4) or pass --count 1 for a PNG file");
    return o;
}
void save(const Image &img, const fs::path &p, int crop_y) {
    png_image out{};
    out.version = PNG_IMAGE_VERSION;
    out.width = img.w;
    out.height = img.h - 2 * crop_y;
    out.format = PNG_FORMAT_RGB;
    out.flags = PNG_IMAGE_FLAG_FAST;
    if (!png_image_write_to_file(&out, p.c_str(), 0, img.rgb.data() + size_t(crop_y) * img.w * 3, 0, nullptr))
        throw std::runtime_error(out.message);
}
} // namespace
int main(int argc, char **argv) try {
#ifdef H3_VIDEO
    if (argc > 1 && std::string_view(argv[1]) == "video")
        return video::run(argc, argv);
    if (argc > 1 && std::string_view(argv[1]) == "convert")
        return video::convert_model(argc, argv);
    if (argc == 1 || std::string_view(argv[1]) == "--help")
        std::cout << "h3 video --help     Generate MP4 with stereo audio\nh3 convert --help   Prepare NVFP4 "
                     "video weights\n";
#endif
    if (argc == 1 || std::string_view(argv[1]) == "--help" || (argc == 3 && string(argv[2]) == "--help")) {
        std::cout << "h3 generate --prompt TEXT [--models DIR] [--ref IMAGE ...] [--size WIDTHxHEIGHT]\n"
                     "            [--seed UINT64] [--rng mt19937|philox] [--attention auto|fp8|fp4] [--count "
                     "N] [--fast] [--profile] [-o FILE.png "
                     "| DIR]\n"
                     "Default: 4 images in outputs/. Use --count 1 for a single PNG.\n";
        return 0;
    }
    Timer wall, stage;
    auto o = parse(argc, argv);
    fs::path dir = o.count == 1 ? o.out.parent_path() : o.out;
    if (!dir.empty())
        fs::create_directories(dir);
    vector<fs::path> paths;
    for (int i = 0; i < o.count; i++) {
        std::ostringstream name;
        name << "h3-" << std::setw(4) << std::setfill('0') << i + 1 << "-" << o.seed + i << ".png";
        auto path = o.count == 1 ? o.out : dir / name.str();
        require(!fs::exists(path), "output exists: " + path.string());
        paths.push_back(path);
    }
    cudaDeviceProp props{};
    gpu(cudaGetDeviceProperties(&props, 0));
    require(props.major == 12 && props.minor == 0, "this build requires SM120");
    std::cerr << props.name << " size=" << o.width << "x" << (o.height - 2 * o.crop_y) << " count=" << o.count
              << " seed=" << o.seed << " rng=" << (o.philox ? "philox" : "mt19937") << "\n";
    vector<Image> images;
    for (auto &p : o.refs)
        images.push_back(read_image(p));
    File vae(o.models / "minimax_h3_image_vae_fp16.safetensors");
    auto prompt = tokenize(o, images);
    stage.log("init");
    Conditioning cond{encode_text(o, prompt, images), prompt.tags, {}};
    stage.log("text");
    for (auto &i : images)
        cond.refs.push_back(encode_image(vae, i));
    stage.log("reference");
    std::future<void> writer;
    generate(o, cond, images, vae, [&](int i, Image img) {
        if (writer.valid())
            writer.get();
        writer = std::async(std::launch::async, [&, img = std::move(img), i] {
            save(img, paths[i], o.crop_y);
            if (i == 0)
                std::cerr << "first_png_ms=" << wall.ms() << "\n";
            std::cout << paths[i].string() << " seed=" << o.seed + i << std::endl;
        });
    });
    Timer tail;
    writer.get();
    tail.log("write_tail");
    std::cerr << "total_ms=" << wall.ms() << " ms_per_image=" << wall.ms() / o.count << "\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "h3: " << e.what() << '\n';
    return 1;
}
