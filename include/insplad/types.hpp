#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace insplad {

enum class ErrorCode : int {
    kOk = 0,
    kInvalidArgument = 1,
    kFileNotFound = 2,
    kNotInitialized = 3,
    kBackendError = 4,
    kCudaError = 5,
    kOutOfMemory = 6,
    kUnsupported = 7,
};

struct Status {
    ErrorCode code = ErrorCode::kOk;
    std::string message;

    bool ok() const noexcept { return code == ErrorCode::kOk; }
    explicit operator bool() const noexcept { return ok(); }

    static Status Ok() { return Status{ErrorCode::kOk, ""}; }
    static Status Error(ErrorCode c, std::string msg) { return Status{c, std::move(msg)}; }
};

enum class BackendType {
    kTensorRT,
    kOnnxRuntime,
};

struct EngineConfig {
    BackendType backend = BackendType::kTensorRT;
    std::string model_path;          // .engine for TensorRT, .onnx for ONNX Runtime
    bool use_gpu_preprocess = true;  // CUDA fused preprocess (TensorRT) or OpenCV CPU fallback
    bool use_cuda_ep = false;        // For ONNX Runtime: request CUDA EP (auto-fallback to CPU EP)
    int intra_op_threads = 4;        // For ONNX Runtime CPU EP
    int max_batch_size = 1;          // Max batch size for buffer pre-allocation
    int device_id = 0;               // CUDA device ordinal
    bool verbose = false;
};

struct Detection {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float score = 0.0f;
    int class_id = -1;
};

struct TimingStats {
    double preprocess_ms = 0.0;
    double infer_ms = 0.0;
    double postprocess_ms = 0.0;
    double total_ms() const noexcept { return preprocess_ms + infer_ms + postprocess_ms; }
};

struct LetterboxMeta {
    int orig_w = 0;
    int orig_h = 0;
    float scale = 1.0f;
    int new_w = 0;
    int new_h = 0;
    int pad_x = 0;
    int pad_y = 0;
};

inline LetterboxMeta computeLetterboxMeta(int orig_w, int orig_h, int dst_w, int dst_h) {
    LetterboxMeta m;
    m.orig_w = orig_w;
    m.orig_h = orig_h;
    const float sx = static_cast<float>(dst_w) / static_cast<float>(orig_w);
    const float sy = static_cast<float>(dst_h) / static_cast<float>(orig_h);
    m.scale = (sx < sy) ? sx : sy;
    m.new_w = static_cast<int>(orig_w * m.scale + 0.5f);
    m.new_h = static_cast<int>(orig_h * m.scale + 0.5f);
    m.pad_x = (dst_w - m.new_w) / 2;
    m.pad_y = (dst_h - m.new_h) / 2;
    return m;
}

inline const std::vector<std::string>& classNames() {
    static const std::vector<std::string> kNames = {
        "yoke",
        "yoke suspension",
        "spacer",
        "stockbridge damper",
        "lightning rod shackle",
        "lightning rod suspension",
        "polymer insulator",
        "glass insulator",
        "tower id plate",
        "vari-grip",
        "polymer insulator lower shackle",
        "polymer insulator upper shackle",
        "polymer insulator tower shackle",
        "glass insulator big shackle",
        "glass insulator small shackle",
        "glass insulator tower shackle",
        "spiral damper",
        "sphere",
    };
    return kNames;
}

}  // namespace insplad
