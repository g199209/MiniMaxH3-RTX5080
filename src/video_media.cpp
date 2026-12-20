#include "video_media.hpp"
#include "dlss/api.hpp"
#include "frame_sink.hpp"
#include "video_color.hpp"
#include <dlfcn.h>
#include <nvVideoEffects.h>
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavfilter/avfilter.h>
#include <libavfilter/buffersink.h>
#include <libavfilter/buffersrc.h>
#include <libavformat/avformat.h>
#include <libavutil/display.h>
#include <libavutil/hwcontext_cuda.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
}
#include <unistd.h>

namespace video {
namespace {
void check(int result, const char *op) {
    if (result >= 0)
        return;
    char error[AV_ERROR_MAX_STRING_SIZE]{};
    av_strerror(result, error, sizeof(error));
    throw std::runtime_error(string(op) + ": " + error);
}

template <auto free> struct Release {
    template <class T> void operator()(T *p) const { free(&p); }
};
using Frame = std::unique_ptr<AVFrame, Release<av_frame_free>>;
using Packet = std::unique_ptr<AVPacket, Release<av_packet_free>>;
using Codec = std::unique_ptr<AVCodecContext, Release<avcodec_free_context>>;
using Graph = std::unique_ptr<AVFilterGraph, Release<avfilter_graph_free>>;
using Ref = std::unique_ptr<AVBufferRef, Release<av_buffer_unref>>;
template <class T> T *allocated(T *p) {
    if (!p)
        throw std::bad_alloc();
    return p;
}
Frame frame() { return Frame(allocated(av_frame_alloc())); }

Ref cuda_device() {
    CUcontext current = nullptr;
    gpu(cudaFree(nullptr));
    require(cuCtxGetCurrent(&current) == CUDA_SUCCESS && current, "no current CUDA context");
    // Borrow the runtime's live context without changing its scheduling flags.
    Ref result(allocated(av_hwdevice_ctx_alloc(AV_HWDEVICE_TYPE_CUDA)));
    auto *device = reinterpret_cast<AVHWDeviceContext *>(result->data);
    static_cast<AVCUDADeviceContext *>(device->hwctx)->cuda_ctx = current;
    check(av_hwdevice_ctx_init(result.get()), "wrap current CUDA context");
    return result;
}

// The video stream is emitted before the audio VAE runs. Interleave the
// compressed packets once both streams are available.
struct Encoder {
    Codec c;
    vector<Packet> packets;
    explicit Encoder(const AVCodec *codec) : c(allocated(avcodec_alloc_context3(codec))) {
        c->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    }
    void send(AVFrame *input) {
        check(avcodec_send_frame(c.get(), input), "send encoder frame");
        while (true) {
            Packet p(allocated(av_packet_alloc()));
            int err = avcodec_receive_packet(c.get(), p.get());
            if (err == AVERROR_EOF || err == AVERROR(EAGAIN))
                break;
            check(err, "receive encoder packet");
            if (c->codec_type == AVMEDIA_TYPE_VIDEO)
                p->duration = 1;
            packets.emplace_back(std::move(p));
        }
    }
    AVStream *stream(AVFormatContext *fmt) {
        auto *s = allocated(avformat_new_stream(fmt, nullptr));
        s->time_base = c->time_base;
        if (c->codec_type == AVMEDIA_TYPE_VIDEO)
            s->avg_frame_rate = c->framerate;
        check(avcodec_parameters_from_context(s->codecpar, c.get()), "copy codec parameters");
        return s;
    }
    void write(AVFormatContext *fmt, AVStream *s) {
        for (auto &p : packets) {
            av_packet_rescale_ts(p.get(), c->time_base, s->time_base);
            p->stream_index = s->index;
            check(av_interleaved_write_frame(fmt, p.get()), "write MP4 packet");
        }
    }
};

// Keep the module resident for the process lifetime. The extension registers
// kernels with LibTorch, whose registries outlive individual clips.
auto dlss_factory() {
    static auto create = [] {
        auto path = fs::canonical("/proc/self/exe").parent_path() / "dlss" / "libh3_dlss.so";
        auto module = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!module)
            throw std::runtime_error(string("--dlss needs the Small31 module (see VIDEO.md): ") + dlerror());
        auto fn = reinterpret_cast<decltype(&h3_create_dlss)>(dlsym(module, "h3_create_dlss"));
        require(fn, "incompatible DLSS module");
        return fn;
    }();
    return create;
}

void check_vfx(NvCV_Status status, const char *op) {
    if (status != NVCV_SUCCESS)
        throw std::runtime_error(string("VSR ") + op + ": " + NvCV_GetErrorStringFromCode(status) +
                                 " (use --no-vsr for native output)");
}

// One effect per clip. Both images are tightly packed and reused in stream
// order after the preceding NV12 conversion has consumed the output.
struct Ultra {
    Buffer input, output;
    NvCVImage src, dst;
    std::unique_ptr<NvVFX_Object, decltype(&NvVFX_DestroyEffect)> effect{nullptr, NvVFX_DestroyEffect};
    cudaStream_t stream;
    std::unique_ptr<Dlss> dlss;
    Ultra(int w, int h, int ow, int oh, cudaStream_t stream)
        : input(w * h * 4), output(ow * oh * 4), stream(stream) {
        check_vfx(NvCVImage_Init(&src, w, h, w * 4, input.ptr, NVCV_RGBA, NVCV_U8, NVCV_CHUNKY, NVCV_CUDA),
                  "input");
        check_vfx(NvCVImage_Init(&dst, ow, oh, ow * 4, output.ptr, NVCV_RGBA, NVCV_U8, NVCV_CHUNKY, NVCV_CUDA),
                  "output");
        NvVFX_Handle handle{};
        check_vfx(NvVFX_CreateEffect("VideoSuperRes", &handle), "create");
        effect.reset(handle);
        check_vfx(NvVFX_SetU32(handle, "QualityLevel", 4), "select Ultra");
        check_vfx(NvVFX_SetF32(handle, NVVFX_STRENGTH, 1.f), "strength");
        check_vfx(NvVFX_SetU32(handle, "ImageEncodingMode", 0), "RGBA8");
        check_vfx(NvVFX_SetCudaStream(handle, NVVFX_CUDA_STREAM, stream), "stream");
        check_vfx(NvVFX_SetImage(handle, NVVFX_INPUT_IMAGE, &src), "bind input");
        check_vfx(NvVFX_SetImage(handle, NVVFX_OUTPUT_IMAGE, &dst), "bind output");
        check_vfx(NvVFX_Load(handle), "load");
    }
    void process(const uint8_t *rgb, int width, int height, AVFrame *f) {
        crop_rgba(rgb, width, height, input.at<uint8_t>(), src.width, src.height, stream);
        gpu(cudaGetLastError());
        check_vfx(NvVFX_Run(effect.get(), 1), "run");
        if (dlss)
            dlss->render(input.at<uint8_t>(), output.at<uint8_t>());
        rgba_to_nv12(output.at<uint8_t>(), dst.width, dst.height, f->data[0], f->linesize[0], f->data[1],
                     f->linesize[1], stream);
    }
};

struct Video : h3media::FrameSink {
    Encoder encoder;
    const Options &options;
    std::unique_ptr<Ultra> vsr;
    int target, next = 0, received = 0;
    explicit Video(const Options &o)
        : encoder(avcodec_find_encoder_by_name(o.encoder.c_str())), options(o), target(o.frames) {
        auto *c = encoder.c.get();
        c->width = o.output_width();
        c->height = o.output_height();
        c->time_base = {1, 24};
        c->framerate = {24, 1};
        c->sample_aspect_ratio = {1, 1};
        auto option = [&](const char *key, const char *value) {
            check(av_opt_set(c->priv_data, key, value, 0), key);
        };
        if (o.encoder == "libx264") {
            c->pix_fmt = AV_PIX_FMT_YUV420P;
            option("preset", "fast");
            option("crf", "17");
        } else {
            auto dev = cuda_device();
            c->pix_fmt = AV_PIX_FMT_CUDA;
            c->hw_frames_ctx = allocated(av_hwframe_ctx_alloc(dev.get()));
            auto *pool = reinterpret_cast<AVHWFramesContext *>(c->hw_frames_ctx->data);
            pool->format = AV_PIX_FMT_CUDA;
            pool->sw_format = AV_PIX_FMT_NV12;
            pool->width = c->width;
            pool->height = c->height;
            check(av_hwframe_ctx_init(c->hw_frames_ctx), "create CUDA NV12 pool");
            option("preset", "p5");
            option("cq", o.cq.c_str());
            if (o.encoder != "h264_nvenc") {
                option("rc", "vbr");
                c->bit_rate = 0;
                c->rc_max_rate = 100000000;
                c->rc_buffer_size = 200000000;
            }
        }
        check(avcodec_open2(c, c->codec, nullptr), "open video encoder");
    }
    bool hardware() const { return encoder.c->pix_fmt == AV_PIX_FMT_CUDA; }
    int select(int total) const { return std::lround(double(next) * (total - 1) / (target - 1)); }
    void submit(const uint8_t *rgb, int first, int count, int total, int width, int height,
                cudaStream_t stream) override {
        auto *c = encoder.c.get();
        require(first == received && count > 0 && first + count <= total && total >= target &&
                    options.width == width && options.height == height,
                "unexpected VAE chunk");
        if (options.use_vsr() && !vsr) {
            Timer timer;
            // Crop six pixels from each end of the short axis to reach 16:9.
            vsr = std::make_unique<Ultra>(width > height ? width : width - 12,
                                          width > height ? height - 12 : height, c->width, c->height, stream);
            if (options.profile)
                std::cerr << "vsr_init_ms=" << timer.ms() << "\n";
            if (options.dlss) {
                Timer setup;
                vsr->dlss.reset(dlss_factory()(options.dlss_weights().c_str(), vsr->src.width, vsr->src.height,
                                               c->width, c->height, stream));
                if (options.profile)
                    std::cerr << "dlss_init_ms=" << setup.ms() << "\n";
            }
        }
        require(!vsr || vsr->stream == stream, "VAE stream changed during VSR");
        received += count;
        vector<Frame> batch;
        while (next < target && select(total) < received) {
            int idx = select(total) - first;
            require(idx >= 0, "missing VAE frame");
            auto &f = batch.emplace_back(frame());
            check(av_hwframe_get_buffer(c->hw_frames_ctx, f.get(), 0), "allocate NVENC input");
            const auto *input = rgb + size_t(idx) * width * height * 3;
            if (vsr)
                vsr->process(input, width, height, f.get());
            else
                rgb_to_nv12(input, width, height, f->data[0], f->linesize[0], f->data[1], f->linesize[1],
                            stream);
            gpu(cudaGetLastError());
            f->pts = next++;
            f->duration = 1;
        }
        // VAE storage is reused after this call. Submit only completed
        // surfaces. libavcodec retains references until NVENC releases them.
        gpu(cudaStreamSynchronize(stream));
        for (auto &f : batch)
            encoder.send(f.get());
    }
    void cpu(const tela::engine::Decoded &out) {
        auto *c = encoder.c.get();
        const int w = c->width, h = c->height;
        require(out.frames.size() == size_t(out.frame_count) * w * h * 3, "missing CPU video frames");
        std::unique_ptr<SwsContext, decltype(&sws_freeContext)> sws(
            allocated(sws_getContext(w, h, AV_PIX_FMT_RGB24, w, h, c->pix_fmt, SWS_BICUBIC, nullptr, nullptr,
                                     nullptr)),
            sws_freeContext);
        auto f = frame();
        f->format = c->pix_fmt;
        f->width = w;
        f->height = h;
        check(av_frame_get_buffer(f.get(), 32), "allocate CPU video frame");
        for (; next < target; ++next) {
            check(av_frame_make_writable(f.get()), "writable video frame");
            const uint8_t *src[4] = {out.frames.data() + size_t(select(out.frame_count)) * w * h * 3};
            int pitch[4] = {w * 3};
            check(sws_scale(sws.get(), src, pitch, 0, h, f->data, f->linesize), "convert RGB");
            f->pts = next;
            f->duration = 1;
            encoder.send(f.get());
        }
    }
    void finish(const tela::engine::Decoded &out) {
        require(out.frame_count >= target && out.width == options.width && out.height == options.height,
                "unexpected VAE output geometry");
        if (!hardware())
            cpu(out);
        else
            require(out.frames.empty() && received == out.frame_count && next == target,
                    "GPU export did not consume all VAE frames");
        encoder.send(nullptr);
        require(encoder.packets.size() == size_t(target), "incomplete encoded video");
    }
};

struct Filters {
    Graph graph{allocated(avfilter_graph_alloc())};
    AVFilterContext *source = nullptr, *last = nullptr;
    Filters() { graph->nb_threads = 4; }
    void append(const char *name, const string &args = {}) {
        auto *filter = avfilter_get_by_name(name);
        require(filter, string("missing FFmpeg filter ") + name);
        AVFilterContext *ctx = nullptr;
        check(avfilter_graph_create_filter(&ctx, filter, name, args.empty() ? nullptr : args.c_str(), nullptr,
                                           graph.get()),
              name);
        if (last)
            check(avfilter_link(last, 0, ctx, 0), "connect media filters");
        else
            source = ctx;
        last = ctx;
    }
    void start(const char *sink) {
        append(sink);
        check(avfilter_graph_config(graph.get(), nullptr), "configure media filters");
    }
    template <typename Consumer> void push(AVFrame *input, Consumer consume) {
        check(av_buffersrc_add_frame_flags(source, input, AV_BUFFERSRC_FLAG_KEEP_REF), "submit filter input");
        auto output = frame();
        while (true) {
            int err = av_buffersink_get_frame(last, output.get());
            if (err == AVERROR_EOF || err == AVERROR(EAGAIN))
                break;
            check(err, "receive filter result");
            consume(output.get());
            av_frame_unref(output.get());
        }
    }
};

// Use the FFmpeg CUDA hardware decoder when available. The reference
// conditioning API consumes host RGB, unlike the generated frame sink.
struct Input {
    std::unique_ptr<AVFormatContext, Release<avformat_close_input>> file;
    AVStream *stream = nullptr;
    Codec decoder;
    explicit Input(const fs::path &path, AVMediaType type, bool hardware = false) {
        AVFormatContext *fmt = nullptr;
        AVDictionary *options = nullptr;
        check(av_dict_set(&options, "protocol_whitelist", "file", 0), "select local input");
        int status = avformat_open_input(&fmt, fs::absolute(path).c_str(), nullptr, &options);
        av_dict_free(&options);
        check(status, "open media reference");
        file.reset(fmt);
        check(avformat_find_stream_info(fmt, nullptr), "inspect reference");
        const AVCodec *codec = nullptr;
        int id = av_find_best_stream(fmt, type, -1, -1, &codec, 0);
        check(id, "find reference stream");
        stream = fmt->streams[id];
        if (hardware) {
            // The default AV1 decoder can be the software-only libdav1d.
            if (codec->id == AV_CODEC_ID_AV1)
                if (auto *av1 = avcodec_find_decoder_by_name("av1"))
                    codec = av1;
            hardware = false;
            for (int i = 0; auto *cfg = avcodec_get_hw_config(codec, i); ++i)
                if (cfg->pix_fmt == AV_PIX_FMT_CUDA &&
                    (cfg->methods & AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX)) {
                    hardware = true;
                    break;
                }
        }
        decoder.reset(allocated(avcodec_alloc_context3(codec)));
        check(avcodec_parameters_to_context(decoder.get(), stream->codecpar), "read stream parameters");
        decoder->pkt_timebase = stream->time_base;
        if (hardware) {
            decoder->hw_device_ctx = cuda_device().release();
            decoder->get_format = [](AVCodecContext *, const AVPixelFormat *formats) {
                for (auto *p = formats; *p != AV_PIX_FMT_NONE; ++p)
                    if (*p == AV_PIX_FMT_CUDA)
                        return *p;
                for (auto *p = formats; *p != AV_PIX_FMT_NONE; ++p)
                    if (!(av_pix_fmt_desc_get(*p)->flags & AV_PIX_FMT_FLAG_HWACCEL))
                        return *p;
                return AV_PIX_FMT_NONE;
            };
        }
        check(avcodec_open2(decoder.get(), codec, nullptr), "open reference decoder");
    }
    template <class F> void decode(F consume) {
        Packet packet(allocated(av_packet_alloc()));
        auto decoded = frame();
        auto send = [&](AVPacket *pkt) {
            check(avcodec_send_packet(decoder.get(), pkt), "send decoder packet");
            for (;;) {
                int err = avcodec_receive_frame(decoder.get(), decoded.get());
                if (err == AVERROR_EOF || err == AVERROR(EAGAIN))
                    break;
                check(err, "decode reference frame");
                consume(decoded.get());
                av_frame_unref(decoded.get());
            }
        };
        for (;;) {
            int err = av_read_frame(file.get(), packet.get());
            if (err == AVERROR_EOF)
                break;
            check(err, "read reference packet");
            if (packet->stream_index == stream->index)
                send(packet.get());
            av_packet_unref(packet.get());
        }
        send(nullptr);
    }
};

vector<float> soundtrack(const fs::path &path) {
    Input input(path, AVMEDIA_TYPE_AUDIO);
    vector<float> pcm;
    Filters filters;
    auto emit = [&](AVFrame *f) {
        auto *p = reinterpret_cast<const float *>(f->data[0]);
        require(pcm.size() + 2ull * f->nb_samples <= 15 * 32000 * 2, "audio reference exceeds 15 seconds");
        pcm.insert(pcm.end(), p, p + 2 * f->nb_samples);
    };
    int64_t pos = 0;
    input.decode([&](AVFrame *f) {
        if (f->ch_layout.order == AV_CHANNEL_ORDER_UNSPEC)
            av_channel_layout_default(&f->ch_layout, f->ch_layout.nb_channels);
        if (!filters.source) {
            char layout[256];
            check(av_channel_layout_describe(&f->ch_layout, layout, sizeof(layout)), "audio channel layout");
            filters.append("abuffer", "time_base=1/" + to_string(f->sample_rate) +
                                          ":sample_rate=" + to_string(f->sample_rate) +
                                          ":sample_fmt=" + av_get_sample_fmt_name(AVSampleFormat(f->format)) +
                                          ":channel_layout=" + layout);
            filters.append("aformat", "sample_fmts=flt:sample_rates=32000:channel_layouts=stereo");
            filters.start("abuffersink");
        }
        f->pts = pos;
        pos += f->nb_samples;
        filters.push(f, emit);
    });
    require(filters.source, "empty audio reference");
    filters.push(nullptr, emit);
    require(!pcm.empty(), "empty audio reference");
    return pcm;
}

Guide decode_guide(const fs::path &path, bool hardware) {
    Input input(path, AVMEDIA_TYPE_VIDEO, hardware);
    Guide guide{};
    for (unsigned i = 0; i < input.file->nb_streams; i++)
        guide.sound |= input.file->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_AUDIO;
    Filters filters;
    auto tb = input.stream->time_base;
    AVRational rate = av_guess_frame_rate(input.file.get(), input.stream, nullptr);
    int64_t next = 0, origin = AV_NOPTS_VALUE;
    auto emit = [&](AVFrame *rgb) {
        require(guide.count < 360, "video reference exceeds 15 seconds");
        size_t row = 3 * size_t(guide.width);
        for (int y = 0; y < guide.height; y++) {
            auto *p = rgb->data[0] + ptrdiff_t(y) * rgb->linesize[0];
            guide.rgb.insert(guide.rgb.end(), p, p + row);
        }
        ++guide.count;
    };
    input.decode([&](AVFrame *decoded) {
        Frame host;
        AVFrame *f = decoded;
        if (decoded->format == AV_PIX_FMT_CUDA) {
            host = frame();
            check(av_hwframe_transfer_data(host.get(), decoded, 0), "download NVDEC reference");
            check(av_frame_copy_props(host.get(), decoded), "copy NVDEC metadata");
            f = host.get();
        }
        if (!filters.source) {
            std::cerr << "reference_decoder=" << (host ? "nvdec" : "cpu") << "\n";
            int w = f->width, h = f->height;
            require(w > 0 && h > 0, "invalid reference dimensions");
            filters.append("buffer", "video_size=" + to_string(w) + "x" + to_string(h) + ":pix_fmt=" +
                                         to_string(f->format) + ":time_base=" + to_string(tb.num) + "/" +
                                         to_string(tb.den) + ":pixel_aspect=1/1");
            if (auto *m = av_frame_get_side_data(f, AV_FRAME_DATA_DISPLAYMATRIX);
                m && m->size >= 9 * sizeof(int32_t)) {
                double degrees = -av_display_rotation_get(reinterpret_cast<const int32_t *>(m->data));
                if (std::isfinite(degrees)) {
                    int rotation = (int(std::lround(degrees / 90)) + 4) % 4;
                    if (rotation % 2) {
                        filters.append("transpose", rotation == 1 ? "clock" : "cclock");
                        std::swap(w, h);
                    } else if (rotation == 2) {
                        filters.append("hflip");
                        filters.append("vflip");
                    }
                }
            }
            double scale = std::min(1., 1024. / std::max(w, h));
            guide.width = std::max(1, int(w * scale));
            guide.height = std::max(1, int(h * scale));
            filters.append("fps", "24");
            filters.append("scale", to_string(guide.width) + ":" + to_string(guide.height));
            filters.append("format", "pix_fmts=rgb24");
            filters.start("buffersink");
        }
        auto pts = decoded->best_effort_timestamp;
        if (pts != AV_NOPTS_VALUE && origin == AV_NOPTS_VALUE)
            origin = pts;
        f->pts = pts == AV_NOPTS_VALUE ? next : pts - origin;
        if (f->duration <= 0)
            f->duration =
                std::max<int64_t>(1, av_rescale_q(1, rate.num > 0 ? av_inv_q(rate) : AVRational{1, 24}, tb));
        next = f->pts + f->duration;
        filters.push(f, emit);
    });
    require(filters.source, "empty video reference");
    filters.push(nullptr, emit);
    require(guide.count > 0, "empty video reference");
    return guide;
}

Encoder audio_track(const Options &o, const tela::engine::Decoded &out) {
    require(out.audio_rate == 32000 && !out.audio.empty() && out.audio.size() % 2 == 0,
            "invalid generated audio");
    require(std::all_of(out.audio.begin(), out.audio.end(), [](float a) { return std::isfinite(a); }),
            "non-finite audio");
    Encoder enc(avcodec_find_encoder_by_name("aac"));
    auto *c = enc.c.get();
    c->sample_rate = 32000;
    c->sample_fmt = AV_SAMPLE_FMT_FLTP;
    av_channel_layout_default(&c->ch_layout, 2);
    c->time_base = {1, 32000};
    c->bit_rate = 192000;
    check(avcodec_open2(c, c->codec, nullptr), "open AAC encoder");
    auto input = frame();
    input->sample_rate = 32000;
    input->format = AV_SAMPLE_FMT_FLT;
    av_channel_layout_default(&input->ch_layout, 2);
    input->nb_samples = out.audio.size() / 2;
    input->pts = 0;
    check(av_frame_get_buffer(input.get(), 0), "allocate audio frame");
    memcpy(input->data[0], out.audio.data(), out.audio.size() * sizeof(float));
    int samples = o.frames * 32000 / 24;
    Filters chain;
    chain.append("abuffer", "sample_fmt=flt:sample_rate=32000:time_base=1/32000:channel_layout=stereo");
    if (!o.reuse_audio && out.frame_count != o.frames)
        chain.append("atempo", to_string(double(out.frame_count) / o.frames));
    chain.append("apad", "whole_len=" + to_string(samples));
    chain.append("atrim", "end_sample=" + to_string(samples));
    chain.append("aformat", "sample_fmts=fltp");
    chain.append("asetnsamples", "n=" + to_string(c->frame_size) + ":p=0");
    chain.start("abuffersink");
    int pos = 0;
    auto emit = [&](AVFrame *f) {
        f->pts = pos;
        pos += f->nb_samples;
        enc.send(f);
    };
    chain.push(input.get(), emit);
    chain.push(nullptr, emit);
    require(pos == samples, "incorrect output audio duration");
    enc.send(nullptr);
    return enc;
}

struct CloseOutput {
    void operator()(AVFormatContext *p) const {
        if (p->pb)
            avio_closep(&p->pb);
        avformat_free_context(p);
    }
};

void mux(const fs::path &path, Encoder &video, Encoder *audio) {
    // MP4 faststart reopens its output. Publish the completed file atomically
    // without overwriting a concurrent writer's result.
    auto tmp = fs::absolute(path).string() + ".partial-XXXXXX";
    int fd = mkstemp(tmp.data());
    require(fd >= 0, "cannot create temporary output for " + path.string());
    close(fd);
    try {
        AVFormatContext *raw = nullptr;
        check(avformat_alloc_output_context2(&raw, nullptr, "mp4", tmp.c_str()), "allocate MP4");
        std::unique_ptr<AVFormatContext, CloseOutput> fmt(raw);
        fmt->max_interleave_delta = 0;
        auto *v = video.stream(raw);
        auto *a = audio ? audio->stream(raw) : nullptr;
        check(avio_open(&fmt->pb, tmp.c_str(), AVIO_FLAG_WRITE), "open MP4");
        check(av_opt_set(fmt->priv_data, "movflags", "+faststart", 0), "enable faststart");
        check(avformat_write_header(raw, nullptr), "write MP4 header");
        video.write(raw, v);
        if (audio)
            audio->write(raw, a);
        check(av_write_trailer(raw), "finish MP4");
        check(avio_closep(&fmt->pb), "close MP4");
        fs::create_hard_link(tmp, path);
    } catch (...) {
        unlink(tmp.c_str());
        throw;
    }
    unlink(tmp.c_str());
}
} // namespace

Guide read_guide(const fs::path &path) {
    try {
        return decode_guide(path, true);
    } catch (const std::runtime_error &e) {
        std::cerr << "retrying video reference with software decoding (" << e.what() << ")\n";
        return decode_guide(path, false);
    }
}
vector<float> read_soundtrack(const fs::path &path) { return soundtrack(path); }

void check_dlss(const Options &o) {
    auto path = o.dlss_weights();
    require(fs::is_regular_file(path) && fs::file_size(path) == 113887472,
            "--dlss requires packed Small31 FP8 weights at " + path.string() + " (see tools/pack_dlss.py)");
    dlss_factory();
}

void check_encoders(const Options &o) {
    av_log_set_level(AV_LOG_ERROR);
    require(avcodec_find_encoder_by_name(o.encoder.c_str()), "libavcodec lacks " + o.encoder);
    require(o.silent || avcodec_find_encoder_by_name("aac"), "libavcodec lacks aac");
    if (!o.output.parent_path().empty())
        fs::create_directories(o.output.parent_path());
}

void export_video(const Options &o, const std::function<tela::engine::Decoded()> &decode, Timer &stage) {
    Video video(o);
    stage.log("encoder_init");
    auto out = [&] {
        h3media::Scope scope(video.hardware() ? &video : nullptr);
        return decode();
    }();
    stage.log("decode");
    video.finish(out);
    std::cerr << "video_frames=" << video.next << " source_frames=" << out.frame_count
              << " host_rgb_bytes=" << out.frames.size() << "\n";
    if (o.silent)
        mux(o.output, video.encoder, nullptr);
    else {
        auto audio = audio_track(o, out);
        mux(o.output, video.encoder, &audio);
    }
}
} // namespace video
