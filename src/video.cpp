#include "video.hpp"
#include <array>
#include <charconv>
#include <fcntl.h>
#include <future>
#include <nlohmann/json.hpp>
#include <random>
#include <span>
#include <spawn.h>
#include <sstream>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

namespace video {
namespace {
namespace av = tela::engine;
template <class T> T number(std::string_view text, const char *message = "expected integer") {
    T value{};
    auto [end, err] = std::from_chars(text.data(), text.data() + text.size(), value);
    require(err == std::errc{} && end == text.end(), message);
    return value;
}

Options parse(int argc, char **argv) {
    Options o;
    o.root = (getenv("H3_MODELS") ? fs::path(getenv("H3_MODELS")) : fs::path("models")) / "video";
    o.seed = std::mt19937_64(std::random_device{}())();
    bool size_given = false, attention_given = false;
    for (int i = 2; i < argc; ++i) {
        string key = argv[i];
        auto value = [&] {
            require(i + 1 < argc, "missing value for " + key);
            return string(argv[++i]);
        };
        if (key == "--models")
            o.root = value();
        else if (key == "--model")
            o.model = value();
        else if (key == "--prompt")
            o.prompt = value();
        else if (key == "--fast-preview")
            o.fast_preview = true;
        else if (key == "--step-reuse" || key == "--no-step-reuse") {
            auto mode = key == "--step-reuse" ? StepReuse::Enabled : StepReuse::Disabled;
            require(o.step_reuse == StepReuse::Auto || o.step_reuse == mode,
                    "--step-reuse conflicts with --no-step-reuse");
            o.step_reuse = mode;
        } else if (key == "--first-frame")
            o.first = value();
        else if (key == "--last-frame")
            o.last = value();
        else if (key == "--ref") {
            fs::path path = value();
            string ext = path.extension();
            std::transform(ext.begin(), ext.end(), ext.begin(),
                           [](unsigned char c) { return std::tolower(c); });
            if (ext == ".wav" || ext == ".mp3" || ext == ".m4a" || ext == ".flac" || ext == ".aac")
                o.audio.push_back(path);
            else if (ext == ".mp4" || ext == ".mkv" || ext == ".mov" || ext == ".webm")
                o.guides.push_back(path);
            else
                o.pictures.push_back(path);
        } else if (key == "--schedule")
            o.schedule = value();
        else if (key == "--lora") {
            require(o.adapter.empty(), "specify --lora only once");
            o.adapter = value();
            require(!o.adapter.empty(), "empty --lora");
        } else if (key == "--steps") {
            o.steps = number<int>(value());
            require(o.steps >= 1 && o.steps <= 100, "steps must be 1..100");
        } else if (key == "--size") {
            size_given = true;
            auto size = value();
            auto x = size.find('x');
            require(x != string::npos, "--size expects WxH");
            o.width = number<int>(size.substr(0, x));
            o.height = number<int>(size.substr(x + 1));
        } else if (key == "--duration") {
            int seconds = number<int>(value());
            require(seconds >= 1 && seconds <= 15, "duration must be 1..15 seconds");
            o.frames = seconds * 24;
        } else if (key == "--seed")
            o.seed = number<uint64_t>(value());
        else if (key == "--reuse-audio") {
            require(!o.reuse_audio, "use one --reuse-audio file");
            o.reuse_audio = true;
            o.audio.push_back(value());
        } else if (key == "--silent")
            o.silent = true;
        else if (key == "--profile")
            o.profile = true;
        else if (key == "--attention") {
            attention_given = true;
            string mode = value();
            require(mode == "fp4" || mode == "fp8" || mode == "auto", "expected auto, fp4 or fp8");
            o.attention = mode == "fp4"   ? AttentionMode::FP4
                          : mode == "fp8" ? AttentionMode::FP8
                                          : AttentionMode::Auto;
        } else if (key == "--encoder") {
            string mode = value();
            if (mode == "nvenc")
                mode = "h264"; // Compatibility with the original H.264-only NVENC option.
            require(mode == "av1" || mode == "hevc" || mode == "h264" || mode == "x264",
                    "expected --encoder av1, hevc, h264, nvenc or x264");
            o.encoder = mode == "x264" ? "libx264" : mode + "_nvenc";
        } else if (key == "--cq") {
            o.cq = value();
            require(!o.cq.empty(), "missing --cq value");
        } else if (key == "-o" || key == "--output")
            o.output = value();
        else
            throw std::runtime_error("unknown video option " + key);
    }
    if (!o.cq.empty()) {
        require(o.encoder != "libx264", "--cq requires an NVENC encoder");
        const double cq = number<double>(o.cq, "expected a numeric --cq value");
        const int maximum = o.encoder == "av1_nvenc" ? 63 : 51;
        require(cq >= 1 && cq <= maximum, "expected --cq in 1.." + to_string(maximum));
    } else if (o.encoder != "libx264") {
        o.cq = o.encoder == "av1_nvenc" ? "24" : o.encoder == "hevc_nvenc" ? "18" : "17";
    }
    require(!o.fast_preview || o.step_reuse != StepReuse::Enabled,
            "--step-reuse conflicts with --fast-preview");
    if (o.fast_preview && !size_given) {
        o.width = 448;
        o.height = 256;
    }
    if (!attention_given && (o.fast_preview || o.model.empty() || o.model == "sulphur-3-ref2va"))
        o.attention = AttentionMode::FP4;
    if (o.output.empty())
        o.output = o.fast_preview ? "preview.mp4" : "output.mp4";
    require(!o.prompt.empty(), "--prompt is required");
    require(o.output.extension() == ".mp4" && !fs::exists(o.output), "expected a new MP4 output path");
    require(o.width >= 256 && o.height >= 256 && o.width % 32 == 0 && o.height % 32 == 0 &&
                int64_t(o.width) * o.height <= 4194304,
            "expected size on the 32-pixel grid, 256 minimum and at most 4 Mi pixels");
    require(o.pictures.size() <= 9 && o.guides.size() <= 3 && o.audio.size() <= 3 &&
                o.pictures.size() + o.guides.size() + o.audio.size() <= 12,
            "too many references");
    require(!o.reuse_audio || o.audio.size() == 1, "choose --reuse-audio or audio references");
    require(!o.silent || o.audio.empty(), "--silent conflicts with audio references");
    return o;
}

// No shell, no raw video files on disk. FFmpeg inherits only the selected media descriptors.
struct Fd {
    int fd;
    explicit Fd(int f) : fd(f) { require(f >= 0, "media descriptor creation failed"); }
    Fd(const Fd &) = delete;
    ~Fd() {
        if (fd >= 0)
            close(fd);
    }
    void reset() {
        close(fd);
        fd = -1;
    }
    void send(const void *ptr, size_t bytes) {
        auto data = static_cast<const char *>(ptr);
        while (bytes) {
            auto n = write(fd, data, bytes);
            if (n < 0 && errno == EINTR)
                continue;
            require(n > 0, "FFmpeg input write failed");
            data += n;
            bytes -= n;
        }
    }
};
class Process {
    pid_t pid = -1;

  public:
    Process(vector<string> args, int input, int output, int audio = -1) {
        vector<char *> pointers;
        for (auto &a : args)
            pointers.push_back(a.data());
        pointers.push_back(nullptr);
        posix_spawn_file_actions_t actions;
        require(!posix_spawn_file_actions_init(&actions), "spawn setup failed");
        int err = 0;
        if (input >= 0)
            err = posix_spawn_file_actions_adddup2(&actions, input, 0);
        if (!err && output >= 0)
            err = posix_spawn_file_actions_adddup2(&actions, output, 1);
        if (!err && audio >= 0)
            err = posix_spawn_file_actions_adddup2(&actions, audio, 3);
        if (!err)
            err = posix_spawnp(&pid, pointers[0], &actions, nullptr, pointers.data(), environ);
        posix_spawn_file_actions_destroy(&actions);
        require(!err, "cannot run " + args[0] + ": " + strerror(err));
    }
    Process(const Process &) = delete;
    int wait() {
        int status = 0;
        pid_t rc;
        do {
            rc = waitpid(pid, &status, 0);
        } while (rc < 0 && errno == EINTR);
        pid = -1;
        return rc > 0 && WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    }
    ~Process() {
        if (pid > 0)
            wait();
    }
};

template <typename T> vector<T> capture(vector<string> args, size_t limit) {
    int pair[2];
    require(pipe2(pair, O_CLOEXEC) == 0, "pipe failed");
    Fd reader(pair[0]), writer(pair[1]);
    Process proc(std::move(args), -1, writer.fd);
    writer.reset();
    vector<T> result;
    size_t bytes = 0;
    try {
        for (;;) {
            if (bytes == result.size() * sizeof(T))
                result.resize(result.size() + 1048576 / sizeof(T));
            auto n = read(reader.fd, reinterpret_cast<char *>(result.data()) + bytes,
                          result.size() * sizeof(T) - bytes);
            if (n < 0 && errno == EINTR)
                continue;
            require(n >= 0, "media read failed");
            if (!n)
                break;
            bytes += n;
            require(bytes <= limit, "reference exceeds media limit");
        }
    } catch (...) {
        reader.reset();
        throw;
    }
    require(proc.wait() == 0 && bytes && bytes % sizeof(T) == 0,
            "media command failed or returned invalid data");
    result.resize(bytes / sizeof(T));
    return result;
}

vector<float> soundtrack(const fs::path &path) {
    return capture<float>({"ffmpeg", "-v", "error", "-nostdin", "-i", fs::absolute(path).string(), "-vn", "-ac",
                           "2", "-ar", "32000", "-f", "f32le", "pipe:1"},
                          15 * 32000 * 2 * sizeof(float));
}
struct Inputs {
    tela_inputs in{};
    av::KeyframeInputs keys;
    vector<Image> pictures;
    vector<tela_picture> sheets;
    vector<vector<float>> pcm;
    vector<vector<uint8_t>> rgb;
    vector<tela_video> guides;
    vector<tela_audio_ref> refs;
    explicit Inputs(const Options &o) {
        in.prompt = o.prompt.c_str();
        in.seed = o.seed;
        in.width = o.width;
        in.height = o.height;
        in.frames = o.frames;
        auto image = [&](const fs::path &p) {
            auto &i = pictures.emplace_back(read_image(p));
            return tela_picture{i.rgb.data(), i.w, i.h};
        };
        if (!o.first.empty())
            keys.first = image(o.first);
        if (!o.last.empty())
            keys.last = image(o.last);
        for (auto &p : o.pictures)
            sheets.push_back(image(p));
        for (auto &p : o.guides) {
            string file = fs::absolute(p).string();
            auto data = capture<char>({"ffprobe", "-v", "error", "-show_entries",
                                       "stream=codec_type,width,height", "-of", "json", file},
                                      1 << 20);
            auto streams = nlohmann::json::parse(data).at("streams");
            int w = 0, h = 0;
            bool sound = false;
            for (auto &s : streams) {
                if (s.at("codec_type") == "video" && !w) {
                    w = s.at("width");
                    h = s.at("height");
                }
                if (s.at("codec_type") == "audio")
                    sound = true;
            }
            require(w > 0 && h > 0, "video reference has no frames");
            double scale = std::min(1., 1024. / std::max(w, h));
            w = std::max(1, int(w * scale));
            h = std::max(1, int(h * scale));
            size_t stride = size_t(w) * h * 3;
            auto &bytes = rgb.emplace_back(
                capture<uint8_t>({"ffmpeg", "-v", "error", "-nostdin", "-i", file, "-map", "0:v:0", "-vf",
                                  "fps=24,scale=" + to_string(w) + ":" + to_string(h), "-pix_fmt", "rgb24",
                                  "-f", "rawvideo", "pipe:1"},
                                 360 * stride));
            require(bytes.size() % stride == 0, "bad video stride");
            auto &guide = guides.emplace_back(tela_video{bytes.data(), int(bytes.size() / stride), w, h, 24});
            if (sound && !o.silent && !o.reuse_audio) {
                auto &wave = pcm.emplace_back(soundtrack(p));
                guide.audio = wave.data();
                guide.audio_samples = wave.size() / 2;
                guide.audio_rate = 32000;
                guide.audio_channels = 2;
            }
        }
        for (auto &p : o.audio) {
            auto &wave = pcm.emplace_back(soundtrack(p));
            refs.push_back({wave.data(), int(wave.size() / 2), 32000, 2});
        }
        in.sheets = sheets.data();
        in.sheet_count = sheets.size();
        in.guides = guides.data();
        in.guide_count = guides.size();
        in.audio_refs = refs.data();
        in.audio_ref_count = refs.size();
    }
};

void check_encoders(const Options &o) {
    auto listing = capture<char>({"ffmpeg", "-hide_banner", "-encoders"}, 1 << 20);
    std::istringstream lines(string(listing.begin(), listing.end()));
    bool video = false, audio = o.silent;
    for (string line; std::getline(lines, line);) {
        std::istringstream fields(line);
        string flags, name;
        if (fields >> flags >> name) {
            video |= name == o.encoder;
            audio |= name == "aac";
        }
    }
    require(video,
            "ffmpeg on PATH lacks " + o.encoder + ". Install a compatible FFmpeg or choose another --encoder.");
    require(audio, "ffmpeg on PATH lacks aac. Install a compatible FFmpeg or use --silent.");
}

void save(const Options &o, const av::Decoded &out) {
    require(out.frame_count >= o.frames &&
                out.frames.size() == size_t(out.frame_count) * out.width * out.height * 3,
            "unexpected decoded frame count");
    if (!o.output.parent_path().empty())
        fs::create_directories(o.output.parent_path());
    Fd audio(memfd_create("h3-wave", MFD_CLOEXEC));
    vector<string> cmd = {"ffmpeg",
                          "-v",
                          "error",
                          "-nostdin",
                          "-n",
                          "-f",
                          "rawvideo",
                          "-pix_fmt",
                          "rgb24",
                          "-s",
                          to_string(out.width) + "x" + to_string(out.height),
                          "-r",
                          "24",
                          "-i",
                          "pipe:0"};
    if (!o.silent) {
        require(out.audio_rate == 32000 && !out.audio.empty(), "missing generated audio");
        for (float s : out.audio)
            require(std::isfinite(s), "non-finite audio");
        audio.send(out.audio.data(), out.audio.size() * sizeof(float));
        require(lseek(audio.fd, 0, SEEK_SET) == 0, "cannot rewind audio");
        string filters;
        if (!o.reuse_audio && out.frame_count != o.frames)
            filters = "atempo=" + std::to_string(double(out.frame_count) / o.frames) + ",";
        filters += "apad,atrim=end_sample=" + to_string(int64_t(o.frames) * 32000 / 24);
        cmd.insert(cmd.end(), {"-f", "f32le", "-ar", "32000", "-ac", "2", "-i", "pipe:3", "-c:a", "aac", "-b:a",
                               "192k", "-af", filters});
    }
    cmd.insert(cmd.end(), {"-c:v", o.encoder, "-pix_fmt", "yuv420p"});
    if (o.encoder == "libx264") {
        cmd.insert(cmd.end(), {"-preset", "fast", "-crf", "17"});
    } else {
        cmd.insert(cmd.end(), {"-preset", "p5", "-cq", o.cq});
        if (o.encoder != "h264_nvenc")
            cmd.insert(cmd.end(), {"-rc", "vbr", "-b:v", "0", "-maxrate", "100M", "-bufsize", "200M"});
    }
    cmd.insert(cmd.end(), {"-movflags", "+faststart", fs::absolute(o.output).string()});
    int pair[2];
    require(pipe2(pair, O_CLOEXEC) == 0, "pipe failed");
    Fd reader(pair[0]), writer(pair[1]);
    Process ff(std::move(cmd), reader.fd, -1, audio.fd);
    reader.reset();
    try {
        // H3 decodes 5+17k frames. Preserve the two endpoints in the requested duration.
        const size_t stride = size_t(out.width) * out.height * 3;
        for (int i = 0; i < o.frames; ++i) {
            int frame = std::lround(double(i) * (out.frame_count - 1) / (o.frames - 1));
            writer.send(out.frames.data() + stride * frame, stride);
        }
    } catch (...) {
        writer.reset();
        throw;
    }
    writer.reset();
    require(ff.wait() == 0, "FFmpeg MP4 encoding failed");
}

av::CodecPaths paths(const Options &o) {
    av::CodecPaths p;
    p.models = o.root;
    p.has_explicit_models = true;
    p.text_encoder = o.root / "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors";
    p.tokenizer = o.root / "text_encoders/qwen2-tokenizer";
    p.video_vae = p.video_vae_decode = o.root / "vae/minimax_h3_video_vae_int8_convrot.safetensors";
    p.audio_vae = o.root / "vae/minimax_h3_audio_vae_fp32.safetensors";
    p.is_preload_codecs = false;
    p.text_precision = tela::text_encoder::WeightPrecision::nvfp4;
    p.vram_budget = 12544 * MiB;
    return p;
}
} // namespace

int run(int argc, char **argv) {
    if (argc == 2 || string(argv[2]) == "--help") {
        std::cout
            << "h3 video --prompt TEXT [--fast-preview] [--step-reuse|--no-step-reuse] [--model "
               "fl2va|ref2va|singularity|singularity-v2|sulphur-3|sulphur-3-ref2va|FILE]\n"
               "  [--models VIDEO_DIR] [--first-frame PNG] [--last-frame PNG] [--ref IMAGE|VIDEO|AUDIO ...]\n"
               "  [--duration SEC] [--size WxH] [--seed N] [--steps N] [--lora none|turbo|flex|FILE] "
               "[--schedule base|flex|turbo]\n"
               "  [--silent|--reuse-audio FILE] [--attention auto|fp4|fp8] [--encoder "
               "av1|hevc|h264|nvenc|x264] "
               "[--cq N] [--profile] "
               "[-o FILE.mp4]\n"
               "Default: sulphur-3-ref2va, Flex 6 steps with step reuse, FP4 attention, 1344x768, "
               "5 s at 24 fps, output.mp4\n"
               "FFmpeg output: AV1 NVENC CQ 24 by default, HEVC CQ 18, H.264 (h264 or nvenc) CQ 17, "
               "or CPU x264 CRF 17.\n"
               "Prefers sulphur-3-ref2va-flex.h3 when installed. Use --lora flex for runtime Flex.\n"
               "Folded checkpoints reject additional LoRAs. Omit --lora when using them by path.\n"
               "--fast-preview: Turbo 2 steps, 448x256, FP4 attention, preview.mp4\n"
               "--no-step-reuse: evaluate every block on every step.\n"
               "--step-reuse: explicitly enable reuse (six-step Flex only, incompatible with preview).\n"
               "Reuse can change generated video and audio. Preview preserves duration and audio settings.\n";
        return 0;
    }
    signal(SIGPIPE, SIG_IGN);
    Timer total, stage;
    auto o = parse(argc, argv);
    select_checkpoint(o);
    File checkpoint(o.checkpoint);
    resolve(o, checkpoint);
    require(o.step_reuse != StepReuse::Enabled || o.reuse_steps(), "--step-reuse requires Flex with 6 steps");
    validate(checkpoint);
    check_encoders(o);
    auto cp = paths(o);
    // Issue the first Qwen reads while CUDA and the media inputs initialize.
    auto encoder_reads = std::async(std::launch::async, [&] {
        File qwen(cp.text_encoder);
        if (!o.pictures.empty() || !o.first.empty() || !o.last.empty() || !o.guides.empty())
            qwen.warm("visual.");
        qwen.warm("model.layers.0.");
    });
    cudaDeviceProp prop{};
    gpu(cudaGetDeviceProperties(&prop, 0));
    require(prop.major == 12 && prop.minor == 0, "video requires SM120");
    auto attention = o.attention == AttentionMode::Auto  ? "auto"
                     : o.attention == AttentionMode::FP4 ? "fp4"
                                                         : "fp8";
    std::cerr << "model=" << o.checkpoint.filename() << " adapter=" << o.adapter.filename()
              << " schedule=" << o.schedule << " steps=" << o.steps << " seed=" << o.seed
              << " attention=" << attention << " step_reuse=" << (o.reuse_steps() ? "on" : "off")
              << " encoder=" << o.encoder << (o.cq.empty() ? " crf=17" : " cq=" + o.cq) << "\n";
    Inputs inputs(o);
    auto &in = inputs.in;
    auto g = av::geometry(in, o.pack, &inputs.keys);
    require(int64_t(g.width / 32) * (g.height / 32) * g.video_t <= 131072, "video exceeds token budget");
    std::cerr << "canvas=" << g.width << "x" << g.height << " frames=" << g.frames
              << " output_frames=" << in.frames << "\n";
    av::Codecs codecs(cp);
    codecs.configure(*cp.vram_budget, false);
    tela::Arena arena;
    av::Encoded e;
    codecs.check_required(!inputs.keys.empty() || in.sheet_count || in.guide_count, true, false, !o.silent);
    stage.log("init");
    codecs.start_prep(in, g, true, !o.silent);
    e.prompt = encode(cp, in, g, inputs.keys);
    encoder_reads.get();
    stage.log("text");
    std::future<void> refiner_reads;
    if (!inputs.keys.empty() || in.sheet_count || in.guide_count)
        refiner_reads = std::async(std::launch::async, [&] {
            checkpoint.warm("condition_proj.");
            checkpoint.warm("token_refiner.");
        });
    e.sheets = codecs.encode_sheets(in, g, arena, nullptr);
    e.keyframes = codecs.encode_keyframes(inputs.keys, g, arena, nullptr);
    e.guides = codecs.encode_guides(in, g, arena, nullptr);
    if (!o.silent)
        e.sound = codecs.encode_sound(in, g, arena, nullptr);
    codecs.finish_encode();
    arena.release();
    auto request = av::pack(e, in, o.pack);
    if (refiner_reads.valid())
        refiner_reads.get();
    stage.log("pack");
    // Keep decoder reads off the DiT loading path. The guard drains pending
    // CPU work on error, and decode consumes the prefetched weights on success.
    av::Codecs::PrefetchGuard decoders;
    auto result = sample(o, checkpoint, request, [&] {
        constexpr std::array stages{av::Stage::video_dec, av::Stage::audio_dec};
        decoders = codecs.prefetch(std::span(stages).first(o.silent || o.reuse_audio ? 1 : 2));
    });
    stage.log("sample");
    auto out = codecs.decode(result, request, in, g, arena, nullptr, o.pack.audio_mode);
    codecs.finish_decode();
    stage.log("decode");
    save(o, out);
    stage.log("mux");
    std::cout << o.output << " total_ms=" << total.ms() << "\n";
    return 0;
}
} // namespace video
