#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "insplad/types.hpp"

namespace insplad {

struct StreamConfig {
    std::string engine_path;
    int num_slots = 2;
    int decode_workers = 4;       // Multi-threaded CPU JPEG decode worker pool
    std::size_t queue_capacity = 16;
    float conf_thresh = 0.25f;
    bool decode_from_disk = true;
    int warmup_iters = 10;
};

struct StageTimelineStats {
    double decode_mean_ms = 0.0;
    double gpu_submit_mean_ms = 0.0;
    double gpu_kernel_mean_ms = 0.0;  // Measured via CUDA Events (H2D + preprocess + TRT + D2H)
    double post_mean_ms = 0.0;
    double gpu_busy_ratio = 0.0;      // sum(gpu_kernel_ms) / wall_ms
    double overlap_efficiency = 0.0;  // (decode + gpu + post) / wall_ms (>1.0 indicates multi-stage overlap)
};

struct StreamBenchResult {
    std::string mode;
    std::string engine_path;
    int frames = 0;
    int num_slots = 2;
    int decode_workers = 1;
    double wall_ms = 0.0;
    double throughput_fps = 0.0;
    double frame_latency_mean_ms = 0.0;
    double frame_latency_p50_ms = 0.0;
    double frame_latency_p95_ms = 0.0;
    std::size_t total_detections = 0;
    double peak_vram_mib = 0.0;
    StageTimelineStats timeline;
};

// Multi-worker CPU decode + double-buffered GPU slot async streaming pipeline (TensorRT).
class AsyncStreamPipeline {
public:
    AsyncStreamPipeline();
    ~AsyncStreamPipeline();

    AsyncStreamPipeline(const AsyncStreamPipeline&) = delete;
    AsyncStreamPipeline& operator=(const AsyncStreamPipeline&) = delete;

    Status init(const std::string& engine_path, int num_slots = 2);

    StreamBenchResult runSyncImageList(
        const std::vector<std::string>& image_paths,
        const StreamConfig& cfg);

    StreamBenchResult runAsyncImageList(
        const std::vector<std::string>& image_paths,
        const StreamConfig& cfg);

    StreamBenchResult runAsyncVideo(
        const std::string& video_path,
        const StreamConfig& cfg,
        int max_frames = 0);

    int inputWidth() const noexcept;
    int inputHeight() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace insplad
