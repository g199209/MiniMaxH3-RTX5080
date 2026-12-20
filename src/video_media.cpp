#include "video_media.hpp"
#include "frame_sink.hpp"
#include "video_color.hpp"
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavfilter/avfilter.h>
#include <libavfilter/buffersink.h>
#include <libavfilter/buffersrc.h>
#include <libavformat/avformat.h>
#include <libavutil/hwcontext_cuda.h>
#include <libavutil/opt.h>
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

struct Video : h3media::FrameSink {
    Encoder encoder;
    int target, next = 0, received = 0;
    explicit Video(const Options &o)
        : encoder(avcodec_find_encoder_by_name(o.encoder.c_str())), target(o.frames) {
        auto *c = encoder.c.get();
        c->width = o.width;
        c->height = o.height;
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
                    c->width == width && c->height == height,
                "unexpected VAE chunk");
        received += count;
        vector<Frame> batch;
        while (next < target && select(total) < received) {
            int idx = select(total) - first;
            require(idx >= 0, "missing VAE frame");
            auto &f = batch.emplace_back(frame());
            check(av_hwframe_get_buffer(c->hw_frames_ctx, f.get(), 0), "allocate NVENC input");
            rgb_to_nv12(rgb + size_t(idx) * width * height * 3, width, height, f->data[0], f->linesize[0],
                        f->data[1], f->linesize[1], stream);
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
        require(out.frame_count >= target && out.width == encoder.c->width && out.height == encoder.c->height,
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
