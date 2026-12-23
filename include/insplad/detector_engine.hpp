#pragma once

#include <opencv2/core.hpp>

#include <memory>
#include <string>
#include <vector>

#include "insplad/types.hpp"

namespace insplad {

// Unified C++17 detector backend interface (RAII, non-copyable).
class IDetectorEngine {
public:
    virtual ~IDetectorEngine() = default;

    IDetectorEngine(const IDetectorEngine&) = delete;
    IDetectorEngine& operator=(const IDetectorEngine&) = delete;

    // Initialize backend, load model/engine, and pre-allocate I/O buffers.
    virtual Status init(const EngineConfig& config) = 0;

    // Single-image synchronous inference (BGR cv::Mat -> original-image coordinates).
    virtual Status infer(
        const cv::Mat& bgr_image,
        float conf_thresh,
        std::vector<Detection>& out_detections,
        TimingStats* out_timing = nullptr) = 0;

    // Batched inference (1..max_batch_size images -> per-image detections).
    virtual Status inferBatch(
        const std::vector<cv::Mat>& bgr_images,
        float conf_thresh,
        std::vector<std::vector<Detection>>& out_batch_detections,
        TimingStats* out_timing = nullptr) = 0;

    virtual std::string backendName() const = 0;
    virtual int inputWidth() const noexcept = 0;
    virtual int inputHeight() const noexcept = 0;
    virtual int maxBatchSize() const noexcept = 0;
    virtual bool isInitialized() const noexcept = 0;

protected:
    IDetectorEngine() = default;
};

// Factory for creating a concrete backend engine instance.
std::unique_ptr<IDetectorEngine> createDetectorEngine(BackendType backend);

}  // namespace insplad
