#include "insplad/tensorrt_engine.hpp"
#include "insplad/preprocess.cuh"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>

namespace insplad {

namespace {

using Clock = std::chrono::steady_clock;

class TrtLogger final : public nvinfer1::ILogger {
public:
    explicit TrtLogger(Severity min_sev) : min_sev_(min_sev) {}
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= min_sev_) {
            const char* tag = "[TRT]";
            if (severity == Severity::kINTERNAL_ERROR || severity == Severity::kERROR) tag = "[TRT][ERROR]";
            else if (severity == Severity::kWARNING) tag = "[TRT][WARN]";
            else if (severity == Severity::kINFO) tag = "[TRT][INFO]";
            std::cerr << tag << " " << msg << std::endl;
        }
    }

private:
    Severity min_sev_;
};

// RAII wrappers for CUDA device/pinned memory and stream
template <typename T>
class CudaDeviceBuffer {
public:
    CudaDeviceBuffer() = default;
    ~CudaDeviceBuffer() { reset(); }
    CudaDeviceBuffer(const CudaDeviceBuffer&) = delete;
    CudaDeviceBuffer& operator=(const CudaDeviceBuffer&) = delete;

    bool ensure(std::size_t count) {
        const std::size_t need = count * sizeof(T);
        if (need <= bytes_) return true;
        reset();
        if (cudaMalloc(reinterpret_cast<void**>(&ptr_), need) != cudaSuccess) {
            ptr_ = nullptr;
            bytes_ = 0;
            return false;
        }
        bytes_ = need;
        return true;
    }

    void reset() {
        if (ptr_) {
            cudaFree(ptr_);
            ptr_ = nullptr;
        }
        bytes_ = 0;
    }

    T* data() noexcept { return ptr_; }
    const T* data() const noexcept { return ptr_; }
    std::size_t bytes() const noexcept { return bytes_; }

private:
    T* ptr_ = nullptr;
    std::size_t bytes_ = 0;
};

template <typename T>
class CudaPinnedBuffer {
public:
    CudaPinnedBuffer() = default;
    ~CudaPinnedBuffer() { reset(); }
    CudaPinnedBuffer(const CudaPinnedBuffer&) = delete;
    CudaPinnedBuffer& operator=(const CudaPinnedBuffer&) = delete;

    bool ensure(std::size_t count) {
        const std::size_t need = count * sizeof(T);
        if (need <= bytes_) return true;
        reset();
        if (cudaMallocHost(reinterpret_cast<void**>(&ptr_), need) != cudaSuccess) {
            ptr_ = nullptr;
            bytes_ = 0;
            return false;
        }
        bytes_ = need;
        return true;
    }

    void reset() {
        if (ptr_) {
            cudaFreeHost(ptr_);
            ptr_ = nullptr;
        }
        bytes_ = 0;
    }

    T* data() noexcept { return ptr_; }
    const T* data() const noexcept { return ptr_; }

private:
    T* ptr_ = nullptr;
    std::size_t bytes_ = 0;
};

class CudaStreamRAII {
public:
    CudaStreamRAII() = default;
    ~CudaStreamRAII() { reset(); }
    CudaStreamRAII(const CudaStreamRAII&) = delete;
    CudaStreamRAII& operator=(const CudaStreamRAII&) = delete;

    bool create() {
        reset();
        return cudaStreamCreate(&stream_) == cudaSuccess;
    }

    void reset() {
        if (stream_) {
            cudaStreamDestroy(stream_);
            stream_ = nullptr;
        }
    }

    cudaStream_t get() const noexcept { return stream_; }

private:
    cudaStream_t stream_ = nullptr;
};

void cpuLetterboxPreprocess(
    const cv::Mat& bgr,
    int dst_w,
    int dst_h,
    const LetterboxMeta& meta,
    float* dst_chw) {
    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(meta.new_w, meta.new_h), 0, 0, cv::INTER_LINEAR);

    cv::Mat canvas(dst_h, dst_w, CV_8UC3, cv::Scalar(114, 114, 114));
    resized.copyTo(canvas(cv::Rect(meta.pad_x, meta.pad_y, meta.new_w, meta.new_h)));

    const int plane = dst_w * dst_h;
    float* ch_r = dst_chw;
    float* ch_g = dst_chw + plane;
    float* ch_b = dst_chw + 2 * plane;
    constexpr float kInv255 = 1.0f / 255.0f;

    for (int y = 0; y < dst_h; ++y) {
        const uint8_t* row = canvas.ptr<uint8_t>(y);
        const int row_off = y * dst_w;
        for (int x = 0; x < dst_w; ++x) {
            ch_b[row_off + x] = static_cast<float>(row[x * 3 + 0]) * kInv255;
            ch_g[row_off + x] = static_cast<float>(row[x * 3 + 1]) * kInv255;
            ch_r[row_off + x] = static_cast<float>(row[x * 3 + 2]) * kInv255;
        }
    }
}

void decodeEnd2EndOutput(
    const float* raw_out,
    int num_dets,
    const LetterboxMeta& meta,
    float conf_thresh,
    std::vector<Detection>& out_dets) {
    out_dets.clear();
    out_dets.reserve(64);
    const float max_w = static_cast<float>(meta.orig_w);
    const float max_h = static_cast<float>(meta.orig_h);
    for (int i = 0; i < num_dets; ++i) {
        const float* row = raw_out + i * 6;
        const float score = row[4];
        if (score < conf_thresh) continue;
        const float x1 = std::clamp((row[0] - static_cast<float>(meta.pad_x)) / meta.scale, 0.0f, max_w);
        const float y1 = std::clamp((row[1] - static_cast<float>(meta.pad_y)) / meta.scale, 0.0f, max_h);
        const float x2 = std::clamp((row[2] - static_cast<float>(meta.pad_x)) / meta.scale, 0.0f, max_w);
        const float y2 = std::clamp((row[3] - static_cast<float>(meta.pad_y)) / meta.scale, 0.0f, max_h);
        if (x2 > x1 && y2 > y1) {
            out_dets.push_back(Detection{x1, y1, x2, y2, score, static_cast<int>(std::round(row[5]))});
        }
    }
}

}  // namespace

struct TensorRTEngine::Impl {
    std::unique_ptr<TrtLogger> logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;

    CudaStreamRAII stream;
    CudaDeviceBuffer<float> d_input;
    CudaDeviceBuffer<float> d_output;
    CudaPinnedBuffer<float> h_input;
    CudaPinnedBuffer<float> h_output;
    CudaDeviceBuffer<uint8_t> d_raw_bgr;
    CudaPinnedBuffer<uint8_t> h_raw_bgr;

    EngineConfig cfg;
    std::string input_name;
    std::string output_name;
    int input_c = 3;
    int input_h = 640;
    int input_w = 640;
    int out_dim1 = 300;
    int out_dim2 = 6;
    bool is_dynamic_batch = false;
    int engine_max_batch = 1;
};

TensorRTEngine::TensorRTEngine() : impl_(std::make_unique<Impl>()) {}
TensorRTEngine::~TensorRTEngine() = default;

Status TensorRTEngine::init(const EngineConfig& config) {
    initialized_ = false;
    impl_->cfg = config;

    if (config.model_path.empty() || !std::filesystem::exists(config.model_path)) {
        return Status::Error(ErrorCode::kFileNotFound, "TensorRT engine not found: " + config.model_path);
    }

    if (cudaSetDevice(config.device_id) != cudaSuccess) {
        return Status::Error(ErrorCode::kCudaError, "cudaSetDevice failed");
    }

    impl_->logger = std::make_unique<TrtLogger>(
        config.verbose ? nvinfer1::ILogger::Severity::kINFO : nvinfer1::ILogger::Severity::kWARNING);

    std::ifstream file(config.model_path, std::ios::binary | std::ios::ate);
    if (!file) {
        return Status::Error(ErrorCode::kFileNotFound, "Cannot open engine: " + config.model_path);
    }
    const std::streamsize size = file.tellg();
    if (size <= 0) {
        return Status::Error(ErrorCode::kBackendError, "Engine file is empty: " + config.model_path);
    }
    file.seekg(0, std::ios::beg);
    std::vector<char> blob(static_cast<std::size_t>(size));
    if (!file.read(blob.data(), size)) {
        return Status::Error(ErrorCode::kBackendError, "Failed to read engine file");
    }

    impl_->runtime.reset(nvinfer1::createInferRuntime(*impl_->logger));
    if (!impl_->runtime) {
        return Status::Error(ErrorCode::kBackendError, "createInferRuntime failed");
    }
    impl_->engine.reset(impl_->runtime->deserializeCudaEngine(blob.data(), blob.size()));
    if (!impl_->engine) {
        return Status::Error(ErrorCode::kBackendError, "deserializeCudaEngine failed");
    }
    impl_->context.reset(impl_->engine->createExecutionContext());
    if (!impl_->context) {
        return Status::Error(ErrorCode::kBackendError, "createExecutionContext failed");
    }

    const int nb_io = impl_->engine->getNbIOTensors();
    for (int i = 0; i < nb_io; ++i) {
        const char* name = impl_->engine->getIOTensorName(i);
        const auto mode = impl_->engine->getTensorIOMode(name);
        const auto dims = impl_->engine->getTensorShape(name);
        if (mode == nvinfer1::TensorIOMode::kINPUT) {
            impl_->input_name = name;
            if (dims.nbDims == 4) {
                impl_->is_dynamic_batch = (dims.d[0] == -1);
                impl_->input_c = static_cast<int>(dims.d[1]);
                impl_->input_h = static_cast<int>(dims.d[2]);
                impl_->input_w = static_cast<int>(dims.d[3]);
                if (impl_->is_dynamic_batch) {
                    const auto max_dims = impl_->engine->getProfileShape(
                        name, 0, nvinfer1::OptProfileSelector::kMAX);
                    impl_->engine_max_batch = std::max(1, static_cast<int>(max_dims.d[0]));
                } else {
                    impl_->engine_max_batch = std::max(1, static_cast<int>(dims.d[0]));
                }
            }
        } else {
            impl_->output_name = name;
            if (dims.nbDims == 3) {
                impl_->out_dim1 = static_cast<int>(dims.d[1]);
                impl_->out_dim2 = static_cast<int>(dims.d[2]);
            }
        }
    }

    if (impl_->input_name.empty() || impl_->output_name.empty()) {
        return Status::Error(ErrorCode::kBackendError, "Could not resolve input/output tensor names");
    }

    const int alloc_batch = std::min(std::max(1, config.max_batch_size), impl_->engine_max_batch);
    const std::size_t in_elems = static_cast<std::size_t>(alloc_batch) * impl_->input_c * impl_->input_h * impl_->input_w;
    const std::size_t out_elems = static_cast<std::size_t>(alloc_batch) * impl_->out_dim1 * impl_->out_dim2;

    if (!impl_->stream.create() ||
        !impl_->d_input.ensure(in_elems) ||
        !impl_->d_output.ensure(out_elems) ||
        !impl_->h_input.ensure(in_elems) ||
        !impl_->h_output.ensure(out_elems) ||
        !impl_->d_raw_bgr.ensure(1920ULL * 1080ULL * 3ULL) ||
        !impl_->h_raw_bgr.ensure(1920ULL * 1080ULL * 3ULL)) {
        return Status::Error(ErrorCode::kOutOfMemory, "CUDA buffer/stream allocation failed");
    }

    input_w_ = impl_->input_w;
    input_h_ = impl_->input_h;
    max_batch_ = alloc_batch;
    initialized_ = true;
    return Status::Ok();
}

Status TensorRTEngine::infer(
    const cv::Mat& bgr_image,
    float conf_thresh,
    std::vector<Detection>& out_detections,
    TimingStats* out_timing) {
    if (!initialized_) {
        return Status::Error(ErrorCode::kNotInitialized, "TensorRTEngine not initialized");
    }
    if (bgr_image.empty() || bgr_image.channels() != 3) {
        return Status::Error(ErrorCode::kInvalidArgument, "Input image must be non-empty 3-channel BGR");
    }

    std::vector<cv::Mat> single{bgr_image};
    std::vector<std::vector<Detection>> batch_out;
    Status st = inferBatch(single, conf_thresh, batch_out, out_timing);
    if (!st.ok()) return st;
    out_detections = std::move(batch_out[0]);
    return Status::Ok();
}

Status TensorRTEngine::inferBatch(
    const std::vector<cv::Mat>& bgr_images,
    float conf_thresh,
    std::vector<std::vector<Detection>>& out_batch_detections,
    TimingStats* out_timing) {
    if (!initialized_) {
        return Status::Error(ErrorCode::kNotInitialized, "TensorRTEngine not initialized");
    }
    if (bgr_images.empty()) {
        out_batch_detections.clear();
        return Status::Ok();
    }

    const int total_n = static_cast<int>(bgr_images.size());
    out_batch_detections.assign(static_cast<std::size_t>(total_n), {});

    double acc_pre = 0.0;
    double acc_inf = 0.0;
    double acc_post = 0.0;

    const std::size_t single_in_elems =
        static_cast<std::size_t>(impl_->input_c) * impl_->input_h * impl_->input_w;
    const std::size_t single_out_elems =
        static_cast<std::size_t>(impl_->out_dim1) * impl_->out_dim2;

    int offset = 0;
    while (offset < total_n) {
        const int cur_b = impl_->is_dynamic_batch
                              ? std::min(total_n - offset, max_batch_)
                              : std::min(total_n - offset, impl_->engine_max_batch);

        if (!impl_->is_dynamic_batch && cur_b != impl_->engine_max_batch) {
            return Status::Error(
                ErrorCode::kUnsupported,
                "Static TensorRT engine requires exact batch size " + std::to_string(impl_->engine_max_batch));
        }

        std::vector<LetterboxMeta> metas(static_cast<std::size_t>(cur_b));
        const auto t0 = Clock::now();

        for (int b = 0; b < cur_b; ++b) {
            const cv::Mat& img = bgr_images[static_cast<std::size_t>(offset + b)];
            if (img.empty() || img.channels() != 3) {
                return Status::Error(ErrorCode::kInvalidArgument, "Invalid image in batch");
            }
            metas[static_cast<std::size_t>(b)] = computeLetterboxMeta(img.cols, img.rows, impl_->input_w, impl_->input_h);
            const LetterboxMeta& m = metas[static_cast<std::size_t>(b)];

            if (impl_->cfg.use_gpu_preprocess) {
                cv::Mat cont = img.isContinuous() ? img : img.clone();
                const std::size_t raw_bytes = static_cast<std::size_t>(cont.cols) * cont.rows * 3ULL;
                if (!impl_->h_raw_bgr.ensure(raw_bytes) || !impl_->d_raw_bgr.ensure(raw_bytes)) {
                    return Status::Error(ErrorCode::kOutOfMemory, "Failed to grow raw BGR buffer");
                }
                std::memcpy(impl_->h_raw_bgr.data(), cont.data, raw_bytes);
                if (cudaMemcpyAsync(impl_->d_raw_bgr.data(), impl_->h_raw_bgr.data(), raw_bytes,
                                    cudaMemcpyHostToDevice, impl_->stream.get()) != cudaSuccess) {
                    return Status::Error(ErrorCode::kCudaError, "H2D raw BGR memcpy failed");
                }
                launchFusedLetterboxPreprocess(
                    impl_->d_raw_bgr.data(), cont.cols, cont.rows,
                    impl_->d_input.data() + static_cast<std::size_t>(b) * single_in_elems,
                    impl_->input_w, impl_->input_h,
                    m.scale, m.pad_x, m.pad_y, m.new_w, m.new_h,
                    impl_->stream.get());
                if (cudaStreamSynchronize(impl_->stream.get()) != cudaSuccess) {
                    return Status::Error(ErrorCode::kCudaError, "CUDA preprocess synchronize failed");
                }
            } else {
                cpuLetterboxPreprocess(
                    img, impl_->input_w, impl_->input_h, m,
                    impl_->h_input.data() + static_cast<std::size_t>(b) * single_in_elems);
            }
        }

        if (!impl_->cfg.use_gpu_preprocess) {
            if (cudaMemcpyAsync(impl_->d_input.data(), impl_->h_input.data(),
                                static_cast<std::size_t>(cur_b) * single_in_elems * sizeof(float),
                                cudaMemcpyHostToDevice, impl_->stream.get()) != cudaSuccess ||
                cudaStreamSynchronize(impl_->stream.get()) != cudaSuccess) {
                return Status::Error(ErrorCode::kCudaError, "H2D CPU-preprocessed input failed");
            }
        }
        const auto t1 = Clock::now();

        if (impl_->is_dynamic_batch) {
            if (!impl_->context->setInputShape(
                    impl_->input_name.c_str(),
                    nvinfer1::Dims4{cur_b, impl_->input_c, impl_->input_h, impl_->input_w})) {
                return Status::Error(ErrorCode::kBackendError, "setInputShape failed");
            }
        }
        impl_->context->setTensorAddress(impl_->input_name.c_str(), impl_->d_input.data());
        impl_->context->setTensorAddress(impl_->output_name.c_str(), impl_->d_output.data());

        if (!impl_->context->enqueueV3(impl_->stream.get())) {
            return Status::Error(ErrorCode::kBackendError, "TensorRT enqueueV3 failed");
        }
        if (cudaMemcpyAsync(impl_->h_output.data(), impl_->d_output.data(),
                            static_cast<std::size_t>(cur_b) * single_out_elems * sizeof(float),
                            cudaMemcpyDeviceToHost, impl_->stream.get()) != cudaSuccess ||
            cudaStreamSynchronize(impl_->stream.get()) != cudaSuccess) {
            return Status::Error(ErrorCode::kCudaError, "D2H output copy failed");
        }
        const auto t2 = Clock::now();

        for (int b = 0; b < cur_b; ++b) {
            decodeEnd2EndOutput(
                impl_->h_output.data() + static_cast<std::size_t>(b) * single_out_elems,
                impl_->out_dim1,
                metas[static_cast<std::size_t>(b)],
                conf_thresh,
                out_batch_detections[static_cast<std::size_t>(offset + b)]);
        }
        const auto t3 = Clock::now();

        acc_pre += std::chrono::duration<double, std::milli>(t1 - t0).count();
        acc_inf += std::chrono::duration<double, std::milli>(t2 - t1).count();
        acc_post += std::chrono::duration<double, std::milli>(t3 - t2).count();
        offset += cur_b;
    }

    if (out_timing) {
        out_timing->preprocess_ms = acc_pre;
        out_timing->infer_ms = acc_inf;
        out_timing->postprocess_ms = acc_post;
    }
    return Status::Ok();
}

}  // namespace insplad
