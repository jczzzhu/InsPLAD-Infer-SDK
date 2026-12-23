#pragma once

#include <NvInfer.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "insplad/detector_engine.hpp"

namespace insplad {

// TensorRT 11.5 backend with CUDA fused LetterBox preprocess, pinned host memory,
// dedicated cudaStream, and full RAII resource ownership (no raw pointer leaks).
class TensorRTEngine final : public IDetectorEngine {
public:
    TensorRTEngine();
    ~TensorRTEngine() override;

    Status init(const EngineConfig& config) override;

    Status infer(
        const cv::Mat& bgr_image,
        float conf_thresh,
        std::vector<Detection>& out_detections,
        TimingStats* out_timing = nullptr) override;

    Status inferBatch(
        const std::vector<cv::Mat>& bgr_images,
        float conf_thresh,
        std::vector<std::vector<Detection>>& out_batch_detections,
        TimingStats* out_timing = nullptr) override;

    std::string backendName() const override { return "TensorRT"; }
    int inputWidth() const noexcept override { return input_w_; }
    int inputHeight() const noexcept override { return input_h_; }
    int maxBatchSize() const noexcept override { return max_batch_; }
    bool isInitialized() const noexcept override { return initialized_; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;

    int input_w_ = 640;
    int input_h_ = 640;
    int max_batch_ = 1;
    bool initialized_ = false;
};

}  // namespace insplad
