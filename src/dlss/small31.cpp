#include "api.hpp"
#include "kernels.hpp"
#include <c10/cuda/CUDAGuard.h>
#include <cstring>
#include <dlssnr/abi/kernel_parameters.h>
#include <fstream>
#include <kernel_launcher/frontend_dispatch.h>
#include <kernel_launcher/small_deployment.h>
#include <nvOpticalFlowCuda.h>
#include <stdexcept>

namespace video {
namespace {
void check(int code, const char *operation) {
    if (code)
        throw std::runtime_error(std::string("DLSS ") + operation + " failed (" + std::to_string(code) + ")");
}

struct Flow {
    struct Frame {
        NvOFGPUBufferHandle buffer{};
        uint8_t *pixels{};
        int stride{};
    };
    NV_OF_CUDA_API_FUNCTION_LIST api{};
    NvOFHandle handle{};
    Frame previous, current, vectors;
    bool first = true;

    Flow() = default;
    Flow(const Flow &) = delete;
    ~Flow() {
        for (auto &f : {previous, current, vectors})
            if (f.buffer)
                api.nvOFDestroyGPUBufferCuda(f.buffer);
        if (handle)
            api.nvOFDestroy(handle);
    }

    void allocate(Frame &f, unsigned w, unsigned h, bool output) {
        NV_OF_BUFFER_DESCRIPTOR desc{w, h, output ? NV_OF_BUFFER_USAGE_OUTPUT : NV_OF_BUFFER_USAGE_INPUT,
                                     output ? NV_OF_BUFFER_FORMAT_SHORT2 : NV_OF_BUFFER_FORMAT_GRAYSCALE8};
        check(api.nvOFCreateGPUBufferCuda(handle, &desc, NV_OF_CUDA_BUFFER_TYPE_CUDEVICEPTR, &f.buffer),
              "allocate optical flow buffer");
        NV_OF_CUDA_BUFFER_STRIDE_INFO info{};
        check(api.nvOFGPUBufferGetStrideInfo(f.buffer, &info), "get optical flow stride");
        f.stride = info.strideInfo[0].strideXInBytes;
        f.pixels = reinterpret_cast<uint8_t *>(api.nvOFGPUBufferGetCUdeviceptr(f.buffer));
        if (!f.pixels || f.stride < int(w * (output ? 4 : 1)))
            throw std::runtime_error("invalid optical flow surface");
    }

    void init(unsigned w, unsigned h, cudaStream_t stream) {
        CUcontext ctx{};
        check(cuCtxGetCurrent(&ctx), "get CUDA context");
        check(NvOFAPICreateInstanceCuda(NV_OF_API_VERSION, &api), "load optical flow API");
        check(api.nvCreateOpticalFlowCuda(ctx, &handle), "create optical flow session");
        NV_OF_INIT_PARAMS p{};
        p.width = w;
        p.height = h;
        p.outGridSize = NV_OF_OUTPUT_VECTOR_GRID_SIZE_2;
        p.perfLevel = NV_OF_PERF_LEVEL_SLOW;
        p.mode = NV_OF_MODE_OPTICALFLOW;
        check(api.nvOFInit(handle, &p), "initialize optical flow");
        check(api.nvOFSetIOCudaStreams(handle, stream, stream), "bind optical flow streams");
        allocate(previous, w, h, false);
        allocate(current, w, h, false);
        allocate(vectors, w / 2, h / 2, true);
    }

    const uint8_t *backward(const uint8_t *rgba, int w, int h, cudaStream_t stream) {
        nr::luminance(rgba, w, h, current.pixels, current.stride, stream);
        check(cudaGetLastError(), "luminance");
        if (!first) {
            // Each current pixel looks up its position in the previous frame.
            NV_OF_EXECUTE_INPUT_PARAMS in{};
            NV_OF_EXECUTE_OUTPUT_PARAMS out{};
            in.inputFrame = current.buffer;
            in.referenceFrame = previous.buffer;
            in.disableTemporalHints = NV_OF_TRUE;
            out.outputBuffer = vectors.buffer;
            check(api.nvOFExecute(handle, &in, &out), "backward optical flow");
        }
        std::swap(previous, current);
        return std::exchange(first, false) ? nullptr : vectors.pixels;
    }
};

template <typename Params, typename Configure> void configure(at::Tensor &buffer, Configure fn) {
    if (buffer.numel() != sizeof(Params))
        throw std::runtime_error("incompatible DLSS-NR frontend ABI");
    Params params;
    std::memcpy(&params, buffer.data_ptr(), sizeof(params));
    fn(params);
    std::memcpy(buffer.data_ptr(), &params, sizeof(params));
}

struct Small31 final : Dlss {
    int iw, ih, w, h, pitch;
    c10::cuda::CUDAStream stream;
    Flow flow;
    at::Tensor current, history, motion, blend, output;
    c10::intrusive_ptr<FSmallDeploymentPlan_fp8> plan;
    c10::intrusive_ptr<FPreparedKernelSequence> sequence;

    Small31(const char *path, int iw, int ih, int w, int h, cudaStream_t s)
        : iw(iw), ih(ih), w(w), h(h),
          stream(s ? c10::cuda::getStreamFromExternal(s, 0) : c10::cuda::getDefaultCUDAStream(0)) {
        c10::cuda::CUDAStreamGuard guard(stream);
        flow.init(iw, ih, s);
        std::ifstream file(path, std::ios::binary);
        auto record = [&](int64_t size) {
            auto t = at::empty({size}, at::kByte);
            if (!file.read(static_cast<char *>(t.data_ptr()), size))
                throw std::runtime_error("cannot read DLSS Small31 weights");
            return t.cuda();
        };
        auto pre = record(21696), post = record(21808);
        std::vector<at::Tensor> records;
        for (auto bytes : RecordBytes_small31_fp8())
            records.push_back(record(bytes));
        if (file.peek() != EOF)
            throw std::runtime_error("unexpected data after DLSS Small31 weights");

        auto geometry = CreateNetworkGeometry(w, h);
        pitch = geometry.FullWidth;
        int ph = geometry.FullHeight;
        auto bytes = at::TensorOptions().device(at::kCUDA).dtype(at::kByte);
        auto floats = bytes.dtype(at::kFloat);
        auto pooled = at::empty({pitch * ph * 8}, bytes);
        auto adapter = at::empty({pitch * ph * 32}, bytes);
        current = at::empty({h, w, 4}, floats);
        history = at::empty_like(current);
        motion = at::empty_like(current);
        output = at::empty({ph, pitch, 4}, floats);
        blend = at::empty({2}, bytes);

        plan = CreateSmallPlanForResolution_fp8(pooled, records, w, h);
        auto calls = plan->PrepareKernels();
        // The RGB postprocessor consumes a phase-3 C32 view of the final trunk field.
        auto inputs = calls.back()->Inputs();
        auto low = calls.back()->Outputs().at(0);
        if (inputs.at(0).numel() != pooled.numel())
            std::swap(inputs.at(0), inputs.at(1));
        calls.back() = PrepareOutputView_fp8(inputs.at(0), inputs.at(1), low, ph / 2, pitch / 2, 3);
        const std::string in = "input_preprocess_window_downsample_c32_fp8";
        const std::string out = "output_window_postprocess_c32_fp8";
        auto ic = FrontendConfiguration(in, ph, pitch, h, w, 0, 2026);
        auto oc = FrontendConfiguration(out, ph, pitch, h, w, 0, 0);
        configure<FPreprocessParameters>(ic, [&](auto &p) {
            p.ConditioningGreen = p.ConditioningBlue = 1.f;
            p.ConstantConditioning = 0.f;
            p.ConditioningOverrideGreen = p.ConditioningOverrideBlue = 1.f;
            p.MotionScaleX = 1.f / w;
            p.MotionScaleY = 1.f / h;
        });
        configure<FPostprocessParameters>(oc, [&](auto &p) {
            p.MotionScaleX = 1.f / w;
            p.MotionScaleY = 1.f / h;
            p.bApplyMotion = p.bDisplayOutput = 1;
            p.OutputScale = 1.f / 32;
        });
        auto empty = at::empty({0}, floats);
        calls.insert(calls.begin(), PrepareFrontend(in, ic, {pre, current, history, motion, empty, empty},
                                                    {adapter, pooled}, true));
        calls.push_back(
            PrepareFrontend(out, oc, {low, adapter, post, current, history, motion, blend}, {output}, true));
        sequence = CreateKernelSequence(calls);
    }

    void render(const uint8_t *cropped, uint8_t *upscaled) override {
        c10::cuda::CUDAStreamGuard guard(stream);
        auto vectors = flow.backward(cropped, iw, ih, stream.stream());
        nr::prepare(upscaled, current.data_ptr<float>(), history.data_ptr<float>(), motion.data_ptr<float>(), w,
                    h, iw / 2, ih / 2, vectors, flow.vectors.stride, blend.data_ptr<uint8_t>(),
                    stream.stream());
        check(cudaGetLastError(), "prepare frame");
        sequence->Run();
        nr::publish(upscaled, output.data_ptr<float>(), history.data_ptr<float>(), w, h, pitch,
                    stream.stream());
        check(cudaGetLastError(), "publish frame");
    }
};
} // namespace
Dlss *h3_create_dlss(const char *weights, int width, int height, int out_width, int out_height,
                     cudaStream_t stream) {
    return new Small31(weights, width, height, out_width, out_height, stream);
}
} // namespace video
