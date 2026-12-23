#include "insplad/ort_engine.hpp"

#include <onnxruntime_cxx_api.h>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>

namespace insplad {

namespace {

using Clock = std::chrono::steady_clock;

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

struct OrtEngine::Impl {
    std::unique_ptr<Ort::Env> env;
    std::unique_ptr<Ort::Session> session;
    Ort::MemoryInfo mem_info{Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)};

    std::string active_ep = "CPUExecutionProvider";
    std::string input_name;
    std::string output_name;
    int input_c = 3;
    int input_h = 640;
    int input_w = 640;
    int out_dim1 = 300;
    int out_dim2 = 6;
    bool is_dynamic_batch = false;
    int static_batch = 1;

    std::vector<float> host_input;
    std::vector<float> host_output;
};

OrtEngine::OrtEngine() : impl_(std::make_unique<Impl>()) {}
OrtEngine::~OrtEngine() = default;

std::string OrtEngine::backendName() const {
    return "ONNXRuntime(" + impl_->active_ep + ")";
}

Status OrtEngine::init(const EngineConfig& config) {
    initialized_ = false;
    if (config.model_path.empty() || !std::filesystem::exists(config.model_path)) {
        return Status::Error(ErrorCode::kFileNotFound, "ONNX model not found: " + config.model_path);
    }

    try {
        impl_->env = std::make_unique<Ort::Env>(
            config.verbose ? ORT_LOGGING_LEVEL_INFO : ORT_LOGGING_LEVEL_WARNING,
            "insplad_ort_sdk");

        Ort::SessionOptions opts;
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        opts.SetIntraOpNumThreads(std::max(1, config.intra_op_threads));
        opts.SetInterOpNumThreads(1);

        impl_->active_ep = "CPUExecutionProvider";
        if (config.use_cuda_ep) {
            const auto providers = Ort::GetAvailableProviders();
            const bool has_cuda = std::find(providers.begin(), providers.end(), "CUDAExecutionProvider") != providers.end();
            if (has_cuda) {
                OrtCUDAProviderOptions cuda_opts{};
                cuda_opts.device_id = config.device_id;
                opts.AppendExecutionProvider_CUDA(cuda_opts);
                impl_->active_ep = "CUDAExecutionProvider";
            } else if (config.verbose) {
                std::cerr << "[ORT][INFO] CUDAExecutionProvider not available in this ORT build; falling back to CPUExecutionProvider."
                          << std::endl;
            }
        }

        impl_->session = std::make_unique<Ort::Session>(*impl_->env, config.model_path.c_str(), opts);

        Ort::AllocatorWithDefaultOptions allocator;
        auto in_name = impl_->session->GetInputNameAllocated(0, allocator);
        auto out_name = impl_->session->GetOutputNameAllocated(0, allocator);
        impl_->input_name = in_name.get();
        impl_->output_name = out_name.get();

        const Ort::TypeInfo in_type_info = impl_->session->GetInputTypeInfo(0);
        const auto in_info = in_type_info.GetTensorTypeAndShapeInfo();
        const auto in_shape = in_info.GetShape();
        if (in_shape.size() != 4) {
            return Status::Error(ErrorCode::kBackendError, "Expected 4D NCHW input tensor in ONNX model");
        }
        impl_->is_dynamic_batch = (in_shape[0] <= 0);
        impl_->static_batch = impl_->is_dynamic_batch ? 1 : static_cast<int>(in_shape[0]);
        impl_->input_c = static_cast<int>(in_shape[1] > 0 ? in_shape[1] : 3);
        impl_->input_h = static_cast<int>(in_shape[2] > 0 ? in_shape[2] : 640);
        impl_->input_w = static_cast<int>(in_shape[3] > 0 ? in_shape[3] : 640);

        const Ort::TypeInfo out_type_info = impl_->session->GetOutputTypeInfo(0);
        const auto out_info = out_type_info.GetTensorTypeAndShapeInfo();
        const auto out_shape = out_info.GetShape();
        if (out_shape.size() == 3) {
            impl_->out_dim1 = static_cast<int>(out_shape[1] > 0 ? out_shape[1] : 300);
            impl_->out_dim2 = static_cast<int>(out_shape[2] > 0 ? out_shape[2] : 6);
        }

        const int alloc_b = impl_->is_dynamic_batch ? std::max(1, config.max_batch_size) : impl_->static_batch;
        impl_->host_input.resize(
            static_cast<std::size_t>(alloc_b) * impl_->input_c * impl_->input_h * impl_->input_w);
        impl_->host_output.resize(
            static_cast<std::size_t>(alloc_b) * impl_->out_dim1 * impl_->out_dim2);

        input_w_ = impl_->input_w;
        input_h_ = impl_->input_h;
        max_batch_ = alloc_b;
        initialized_ = true;
        return Status::Ok();
    } catch (const Ort::Exception& e) {
        return Status::Error(ErrorCode::kBackendError, std::string("ORT init failed: ") + e.what());
    }
}

Status OrtEngine::infer(
    const cv::Mat& bgr_image,
    float conf_thresh,
    std::vector<Detection>& out_detections,
    TimingStats* out_timing) {
    if (!initialized_) {
        return Status::Error(ErrorCode::kNotInitialized, "OrtEngine not initialized");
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

Status OrtEngine::inferBatch(
    const std::vector<cv::Mat>& bgr_images,
    float conf_thresh,
    std::vector<std::vector<Detection>>& out_batch_detections,
    TimingStats* out_timing) {
    if (!initialized_) {
        return Status::Error(ErrorCode::kNotInitialized, "OrtEngine not initialized");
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

    try {
        int offset = 0;
        while (offset < total_n) {
            const int cur_b = impl_->is_dynamic_batch
                                  ? std::min(total_n - offset, max_batch_)
                                  : std::min(total_n - offset, impl_->static_batch);
            if (!impl_->is_dynamic_batch && cur_b != impl_->static_batch) {
                return Status::Error(
                    ErrorCode::kUnsupported,
                    "Static ONNX model requires exact batch size " + std::to_string(impl_->static_batch));
            }

            std::vector<LetterboxMeta> metas(static_cast<std::size_t>(cur_b));
            const auto t0 = Clock::now();
            for (int b = 0; b < cur_b; ++b) {
                const cv::Mat& img = bgr_images[static_cast<std::size_t>(offset + b)];
                if (img.empty() || img.channels() != 3) {
                    return Status::Error(ErrorCode::kInvalidArgument, "Invalid image in batch");
                }
                metas[static_cast<std::size_t>(b)] = computeLetterboxMeta(img.cols, img.rows, impl_->input_w, impl_->input_h);
                cpuLetterboxPreprocess(
                    img, impl_->input_w, impl_->input_h, metas[static_cast<std::size_t>(b)],
                    impl_->host_input.data() + static_cast<std::size_t>(b) * single_in_elems);
            }
            const auto t1 = Clock::now();

            const std::vector<int64_t> in_shape{cur_b, impl_->input_c, impl_->input_h, impl_->input_w};
            const std::vector<int64_t> out_shape{cur_b, impl_->out_dim1, impl_->out_dim2};

            Ort::Value in_tensor = Ort::Value::CreateTensor<float>(
                impl_->mem_info,
                impl_->host_input.data(),
                static_cast<std::size_t>(cur_b) * single_in_elems,
                in_shape.data(),
                in_shape.size());

            Ort::Value out_tensor = Ort::Value::CreateTensor<float>(
                impl_->mem_info,
                impl_->host_output.data(),
                static_cast<std::size_t>(cur_b) * single_out_elems,
                out_shape.data(),
                out_shape.size());

            // Use Ort::IoBinding for zero-copy pre-allocated buffer binding
            Ort::IoBinding io_binding(*impl_->session);
            io_binding.BindInput(impl_->input_name.c_str(), in_tensor);
            io_binding.BindOutput(impl_->output_name.c_str(), out_tensor);

            impl_->session->Run(Ort::RunOptions{nullptr}, io_binding);
            io_binding.SynchronizeOutputs();
            const auto t2 = Clock::now();

            for (int b = 0; b < cur_b; ++b) {
                decodeEnd2EndOutput(
                    impl_->host_output.data() + static_cast<std::size_t>(b) * single_out_elems,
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
    } catch (const Ort::Exception& e) {
        return Status::Error(ErrorCode::kBackendError, std::string("ORT infer failed: ") + e.what());
    }

    if (out_timing) {
        out_timing->preprocess_ms = acc_pre;
        out_timing->infer_ms = acc_inf;
        out_timing->postprocess_ms = acc_post;
    }
    return Status::Ok();
}

}  // namespace insplad
