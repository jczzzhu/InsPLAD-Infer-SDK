#pragma once

#include <memory>
#include <string>
#include <vector>

#include "insplad/detector_engine.hpp"

namespace insplad {

// ONNX Runtime C++ API backend supporting CPU / optional CUDA EP (auto-fallback),
// ORT_ENABLE_ALL graph optimizations, Ort::IoBinding, and identical LetterBox/decode math.
class OrtEngine final : public IDetectorEngine {
public:
    OrtEngine();
    ~OrtEngine() override;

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

    std::string backendName() const override;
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
