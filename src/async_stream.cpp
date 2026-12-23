#include "insplad/async_stream.hpp"
#include "insplad/bounded_queue.hpp"
#include "insplad/preprocess.cuh"

#include <NvInfer.h>
#include <cuda_runtime.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <thread>

namespace insplad {

namespace {

using Clock = std::chrono::steady_clock;

class StreamTrtLogger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cerr << "[TRT-Stream] " << msg << std::endl;
        }
    }
};

double percentile(std::vector<double>& vals, double p) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    if (vals.size() == 1) return vals[0];
    const double idx = (p / 100.0) * static_cast<double>(vals.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(idx));
    const std::size_t hi = static_cast<std::size_t>(std::ceil(idx));
    const double frac = idx - static_cast<double>(lo);
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

double currentVramUsedMiB() {
    std::size_t free_b = 0;
    std::size_t total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0.0;
    return static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);
}

struct DecodedItem {
    int frame_idx = 0;
    cv::Mat bgr;
    double decode_ms = 0.0;
    Clock::time_point t_start;
};

struct InFlightItem {
    int frame_idx = 0;
    int slot_id = 0;
    LetterboxMeta meta;
    double decode_ms = 0.0;
    double submit_ms = 0.0;
    Clock::time_point t_start;
};

// RAII GPU execution slot (dedicated stream, timing events, TRT context, pinned+device buffers)
struct GpuSlot {
    cudaStream_t stream = nullptr;
    cudaEvent_t start_event = nullptr;
    cudaEvent_t done_event = nullptr;
    std::unique_ptr<nvinfer1::IExecutionContext> context;

    uint8_t* host_raw_bgr = nullptr;
    uint8_t* dev_raw_bgr = nullptr;
    std::size_t raw_capacity = 0;

    float* dev_input = nullptr;
    float* dev_output = nullptr;
    float* host_output = nullptr;

    GpuSlot() = default;
    ~GpuSlot() { release(); }

    GpuSlot(const GpuSlot&) = delete;
    GpuSlot& operator=(const GpuSlot&) = delete;

    GpuSlot(GpuSlot&& other) noexcept
        : stream(other.stream),
          start_event(other.start_event),
          done_event(other.done_event),
          context(std::move(other.context)),
          host_raw_bgr(other.host_raw_bgr),
          dev_raw_bgr(other.dev_raw_bgr),
          raw_capacity(other.raw_capacity),
          dev_input(other.dev_input),
          dev_output(other.dev_output),
          host_output(other.host_output) {
        other.stream = nullptr;
        other.start_event = nullptr;
        other.done_event = nullptr;
        other.host_raw_bgr = nullptr;
        other.dev_raw_bgr = nullptr;
        other.raw_capacity = 0;
        other.dev_input = nullptr;
        other.dev_output = nullptr;
        other.host_output = nullptr;
    }

    GpuSlot& operator=(GpuSlot&& other) noexcept {
        if (this != &other) {
            release();
            stream = other.stream;
            start_event = other.start_event;
            done_event = other.done_event;
            context = std::move(other.context);
            host_raw_bgr = other.host_raw_bgr;
            dev_raw_bgr = other.dev_raw_bgr;
            raw_capacity = other.raw_capacity;
            dev_input = other.dev_input;
            dev_output = other.dev_output;
            host_output = other.host_output;
            other.stream = nullptr;
            other.start_event = nullptr;
            other.done_event = nullptr;
            other.host_raw_bgr = nullptr;
            other.dev_raw_bgr = nullptr;
            other.raw_capacity = 0;
            other.dev_input = nullptr;
            other.dev_output = nullptr;
            other.host_output = nullptr;
        }
        return *this;
    }

    void release() {
        if (start_event) {
            cudaEventDestroy(start_event);
            start_event = nullptr;
        }
        if (done_event) {
            cudaEventDestroy(done_event);
            done_event = nullptr;
        }
        if (stream) {
            cudaStreamDestroy(stream);
            stream = nullptr;
        }
        context.reset();
        if (host_raw_bgr) {
            cudaFreeHost(host_raw_bgr);
            host_raw_bgr = nullptr;
        }
        if (dev_raw_bgr) {
            cudaFree(dev_raw_bgr);
            dev_raw_bgr = nullptr;
        }
        raw_capacity = 0;
        if (dev_input) {
            cudaFree(dev_input);
            dev_input = nullptr;
        }
        if (dev_output) {
            cudaFree(dev_output);
            dev_output = nullptr;
        }
        if (host_output) {
            cudaFreeHost(host_output);
            host_output = nullptr;
        }
    }

    bool ensureRawCapacity(std::size_t bytes) {
        if (bytes <= raw_capacity) return true;
        if (host_raw_bgr) cudaFreeHost(host_raw_bgr);
        if (dev_raw_bgr) cudaFree(dev_raw_bgr);
        host_raw_bgr = nullptr;
        dev_raw_bgr = nullptr;
        raw_capacity = 0;
        if (cudaMallocHost(reinterpret_cast<void**>(&host_raw_bgr), bytes) != cudaSuccess) return false;
        if (cudaMalloc(reinterpret_cast<void**>(&dev_raw_bgr), bytes) != cudaSuccess) return false;
        raw_capacity = bytes;
        return true;
    }
};

std::size_t countDecodedDets(
    const float* host_out, int out_dim1, const LetterboxMeta& m, float conf_thresh) {
    std::size_t cnt = 0;
    const float max_w = static_cast<float>(m.orig_w);
    const float max_h = static_cast<float>(m.orig_h);
    for (int i = 0; i < out_dim1; ++i) {
        const float* row = host_out + i * 6;
        if (row[4] < conf_thresh) continue;
        const float x1 = std::clamp((row[0] - static_cast<float>(m.pad_x)) / m.scale, 0.0f, max_w);
        const float y1 = std::clamp((row[1] - static_cast<float>(m.pad_y)) / m.scale, 0.0f, max_h);
        const float x2 = std::clamp((row[2] - static_cast<float>(m.pad_x)) / m.scale, 0.0f, max_w);
        const float y2 = std::clamp((row[3] - static_cast<float>(m.pad_y)) / m.scale, 0.0f, max_h);
        if (x2 > x1 && y2 > y1) ++cnt;
    }
    return cnt;
}

}  // namespace

struct AsyncStreamPipeline::Impl {
    StreamTrtLogger logger;
    std::string engine_path;
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::vector<GpuSlot> slots;

    std::string input_name;
    std::string output_name;
    int input_c = 3;
    int input_h = 640;
    int input_w = 640;
    int out_dim1 = 300;
    int out_dim2 = 6;
    std::size_t input_bytes = 0;
    std::size_t output_bytes = 0;

    void warmupSlots(const cv::Mat& sample, int iters, bool all_slots) {
        if (sample.empty() || slots.empty()) return;
        cv::Mat cont = sample.isContinuous() ? sample : sample.clone();
        const std::size_t raw_bytes = static_cast<std::size_t>(cont.cols) * cont.rows * 3ULL;
        const LetterboxMeta m = computeLetterboxMeta(cont.cols, cont.rows, input_w, input_h);
        const std::size_t n_slots = all_slots ? slots.size() : 1ULL;
        for (std::size_t s = 0; s < n_slots; ++s) {
            GpuSlot& slot = slots[s];
            slot.ensureRawCapacity(raw_bytes);
            for (int w = 0; w < iters; ++w) {
                std::memcpy(slot.host_raw_bgr, cont.data, raw_bytes);
                cudaMemcpyAsync(slot.dev_raw_bgr, slot.host_raw_bgr, raw_bytes, cudaMemcpyHostToDevice, slot.stream);
                launchFusedLetterboxPreprocess(slot.dev_raw_bgr, cont.cols, cont.rows, slot.dev_input,
                                               input_w, input_h, m.scale, m.pad_x, m.pad_y, m.new_w, m.new_h, slot.stream);
                slot.context->enqueueV3(slot.stream);
                cudaMemcpyAsync(slot.host_output, slot.dev_output, output_bytes, cudaMemcpyDeviceToHost, slot.stream);
                cudaStreamSynchronize(slot.stream);
            }
        }
    }
};

AsyncStreamPipeline::AsyncStreamPipeline() : impl_(std::make_unique<Impl>()) {}
AsyncStreamPipeline::~AsyncStreamPipeline() = default;

int AsyncStreamPipeline::inputWidth() const noexcept { return impl_->input_w; }
int AsyncStreamPipeline::inputHeight() const noexcept { return impl_->input_h; }

Status AsyncStreamPipeline::init(const std::string& engine_path, int num_slots) {
    if (engine_path.empty() || !std::filesystem::exists(engine_path)) {
        return Status::Error(ErrorCode::kFileNotFound, "Engine not found: " + engine_path);
    }
    impl_->engine_path = engine_path;
    std::ifstream file(engine_path, std::ios::binary | std::ios::ate);
    if (!file) {
        return Status::Error(ErrorCode::kFileNotFound, "Cannot open engine: " + engine_path);
    }
    const std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);
    std::vector<char> blob(static_cast<std::size_t>(size));
    if (!file.read(blob.data(), size)) {
        return Status::Error(ErrorCode::kBackendError, "Failed to read engine file");
    }

    impl_->runtime.reset(nvinfer1::createInferRuntime(impl_->logger));
    if (!impl_->runtime) return Status::Error(ErrorCode::kBackendError, "createInferRuntime failed");
    impl_->engine.reset(impl_->runtime->deserializeCudaEngine(blob.data(), blob.size()));
    if (!impl_->engine) return Status::Error(ErrorCode::kBackendError, "deserializeCudaEngine failed");

    const int nb_io = impl_->engine->getNbIOTensors();
    for (int i = 0; i < nb_io; ++i) {
        const char* name = impl_->engine->getIOTensorName(i);
        const auto mode = impl_->engine->getTensorIOMode(name);
        const auto dims = impl_->engine->getTensorShape(name);
        if (mode == nvinfer1::TensorIOMode::kINPUT) {
            impl_->input_name = name;
            if (dims.nbDims == 4) {
                impl_->input_c = static_cast<int>(dims.d[1]);
                impl_->input_h = static_cast<int>(dims.d[2]);
                impl_->input_w = static_cast<int>(dims.d[3]);
            }
        } else {
            impl_->output_name = name;
            if (dims.nbDims == 3) {
                impl_->out_dim1 = static_cast<int>(dims.d[1]);
                impl_->out_dim2 = static_cast<int>(dims.d[2]);
            }
        }
    }

    impl_->input_bytes = static_cast<std::size_t>(impl_->input_c) * impl_->input_h * impl_->input_w * sizeof(float);
    impl_->output_bytes = static_cast<std::size_t>(impl_->out_dim1) * impl_->out_dim2 * sizeof(float);

    impl_->slots.clear();
    const int n_slots = std::max(1, num_slots);
    impl_->slots.reserve(static_cast<std::size_t>(n_slots));
    for (int s = 0; s < n_slots; ++s) {
        GpuSlot slot;
        if (cudaStreamCreate(&slot.stream) != cudaSuccess ||
            cudaEventCreate(&slot.start_event) != cudaSuccess ||
            cudaEventCreate(&slot.done_event) != cudaSuccess) {
            return Status::Error(ErrorCode::kCudaError, "Failed to create CUDA stream/events");
        }
        slot.context.reset(impl_->engine->createExecutionContext());
        if (!slot.context) return Status::Error(ErrorCode::kBackendError, "createExecutionContext failed");

        const auto in_dims = impl_->engine->getTensorShape(impl_->input_name.c_str());
        if (in_dims.d[0] == -1) {
            slot.context->setInputShape(
                impl_->input_name.c_str(),
                nvinfer1::Dims4{1, impl_->input_c, impl_->input_h, impl_->input_w});
        }
        if (cudaMalloc(reinterpret_cast<void**>(&slot.dev_input), impl_->input_bytes) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&slot.dev_output), impl_->output_bytes) != cudaSuccess ||
            cudaMallocHost(reinterpret_cast<void**>(&slot.host_output), impl_->output_bytes) != cudaSuccess ||
            !slot.ensureRawCapacity(1920ULL * 1080ULL * 3ULL)) {
            return Status::Error(ErrorCode::kOutOfMemory, "Failed to allocate GPU slot buffers");
        }
        slot.context->setTensorAddress(impl_->input_name.c_str(), slot.dev_input);
        slot.context->setTensorAddress(impl_->output_name.c_str(), slot.dev_output);
        impl_->slots.push_back(std::move(slot));
    }
    return Status::Ok();
}

StreamBenchResult AsyncStreamPipeline::runSyncImageList(
    const std::vector<std::string>& image_paths, const StreamConfig& cfg) {
    StreamBenchResult res;
    res.mode = cfg.decode_from_disk ? "sync_disk_decode" : "sync_mem_frames";
    res.engine_path = impl_->engine_path;
    res.num_slots = 1;
    res.decode_workers = 1;

    std::vector<cv::Mat> preloaded;
    if (!cfg.decode_from_disk) {
        preloaded.reserve(image_paths.size());
        for (const auto& p : image_paths) {
            cv::Mat m = cv::imread(p);
            if (!m.empty()) preloaded.push_back(std::move(m));
        }
    }

    if (!image_paths.empty()) {
        cv::Mat sample = cfg.decode_from_disk ? cv::imread(image_paths[0]) : (preloaded.empty() ? cv::Mat() : preloaded[0]);
        impl_->warmupSlots(sample, cfg.warmup_iters, false);
    }

    const std::size_t n = cfg.decode_from_disk ? image_paths.size() : preloaded.size();
    std::vector<double> lat_ms;
    lat_ms.reserve(n);
    double sum_decode = 0.0, sum_submit = 0.0, sum_gpu = 0.0, sum_post = 0.0;
    std::size_t total_dets = 0;
    double peak_vram = currentVramUsedMiB();
    GpuSlot& slot = impl_->slots[0];

    const auto t_wall0 = Clock::now();
    for (std::size_t i = 0; i < n; ++i) {
        const auto tf0 = Clock::now();
        cv::Mat img = cfg.decode_from_disk ? cv::imread(image_paths[i]) : preloaded[i];
        const auto td1 = Clock::now();
        if (img.empty()) continue;

        cv::Mat cont = img.isContinuous() ? img : img.clone();
        const std::size_t raw_bytes = static_cast<std::size_t>(cont.cols) * cont.rows * 3ULL;
        slot.ensureRawCapacity(raw_bytes);
        const LetterboxMeta m = computeLetterboxMeta(cont.cols, cont.rows, impl_->input_w, impl_->input_h);

        const auto ts0 = Clock::now();
        std::memcpy(slot.host_raw_bgr, cont.data, raw_bytes);
        cudaEventRecord(slot.start_event, slot.stream);
        cudaMemcpyAsync(slot.dev_raw_bgr, slot.host_raw_bgr, raw_bytes, cudaMemcpyHostToDevice, slot.stream);
        launchFusedLetterboxPreprocess(slot.dev_raw_bgr, cont.cols, cont.rows, slot.dev_input,
                                       impl_->input_w, impl_->input_h, m.scale, m.pad_x, m.pad_y, m.new_w, m.new_h, slot.stream);
        slot.context->enqueueV3(slot.stream);
        cudaMemcpyAsync(slot.host_output, slot.dev_output, impl_->output_bytes, cudaMemcpyDeviceToHost, slot.stream);
        cudaEventRecord(slot.done_event, slot.stream);
        const auto ts1 = Clock::now();

        cudaEventSynchronize(slot.done_event);
        float gpu_ms = 0.0f;
        cudaEventElapsedTime(&gpu_ms, slot.start_event, slot.done_event);

        const auto tp0 = Clock::now();
        total_dets += countDecodedDets(slot.host_output, impl_->out_dim1, m, cfg.conf_thresh);
        const auto tf1 = Clock::now();

        sum_decode += std::chrono::duration<double, std::milli>(td1 - tf0).count();
        sum_submit += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
        sum_gpu += static_cast<double>(gpu_ms);
        sum_post += std::chrono::duration<double, std::milli>(tf1 - tp0).count();
        lat_ms.push_back(std::chrono::duration<double, std::milli>(tf1 - tf0).count());
        if (i % 100 == 0) peak_vram = std::max(peak_vram, currentVramUsedMiB());
    }
    const auto t_wall1 = Clock::now();

    res.frames = static_cast<int>(lat_ms.size());
    res.wall_ms = std::chrono::duration<double, std::milli>(t_wall1 - t_wall0).count();
    res.throughput_fps = (res.wall_ms > 0.0) ? (1000.0 * res.frames / res.wall_ms) : 0.0;
    res.frame_latency_mean_ms = lat_ms.empty() ? 0.0 : std::accumulate(lat_ms.begin(), lat_ms.end(), 0.0) / lat_ms.size();
    res.frame_latency_p50_ms = percentile(lat_ms, 50.0);
    res.frame_latency_p95_ms = percentile(lat_ms, 95.0);
    res.total_detections = total_dets;
    res.peak_vram_mib = peak_vram;
    if (res.frames > 0) {
        res.timeline.decode_mean_ms = sum_decode / res.frames;
        res.timeline.gpu_submit_mean_ms = sum_submit / res.frames;
        res.timeline.gpu_kernel_mean_ms = sum_gpu / res.frames;
        res.timeline.post_mean_ms = sum_post / res.frames;
        res.timeline.gpu_busy_ratio = (res.wall_ms > 0.0) ? (sum_gpu / res.wall_ms) : 0.0;
        res.timeline.overlap_efficiency = (res.wall_ms > 0.0) ? ((sum_decode + sum_gpu + sum_post) / res.wall_ms) : 0.0;
    }
    return res;
}

StreamBenchResult AsyncStreamPipeline::runAsyncImageList(
    const std::vector<std::string>& image_paths, const StreamConfig& cfg) {
    StreamBenchResult res;
    const int n_workers = std::max(1, cfg.decode_workers);
    res.mode = cfg.decode_from_disk
                   ? ("async_w" + std::to_string(n_workers) + "_disk_decode")
                   : ("async_w" + std::to_string(n_workers) + "_mem_frames");
    res.engine_path = impl_->engine_path;
    res.num_slots = static_cast<int>(impl_->slots.size());
    res.decode_workers = n_workers;

    std::vector<cv::Mat> preloaded;
    if (!cfg.decode_from_disk) {
        preloaded.reserve(image_paths.size());
        for (const auto& p : image_paths) {
            cv::Mat m = cv::imread(p);
            if (!m.empty()) preloaded.push_back(std::move(m));
        }
    }

    if (!image_paths.empty()) {
        cv::Mat sample = cfg.decode_from_disk ? cv::imread(image_paths[0]) : (preloaded.empty() ? cv::Mat() : preloaded[0]);
        impl_->warmupSlots(sample, cfg.warmup_iters, true);
    }

    BoundedQueue<DecodedItem> decode_q(cfg.queue_capacity);
    BoundedQueue<int> free_slots(impl_->slots.size());
    BoundedQueue<InFlightItem> post_q(impl_->slots.size());
    for (int s = 0; s < static_cast<int>(impl_->slots.size()); ++s) free_slots.push(s);

    const std::size_t n = cfg.decode_from_disk ? image_paths.size() : preloaded.size();
    std::atomic<std::size_t> next_idx{0};
    std::atomic<int> active_decoders{n_workers};

    std::vector<double> lat_ms;
    lat_ms.reserve(n);
    double sum_decode = 0.0, sum_submit = 0.0, sum_gpu = 0.0, sum_post = 0.0;
    std::atomic<std::size_t> total_dets{0};
    double peak_vram = currentVramUsedMiB();

    const auto t_wall0 = Clock::now();

    // Stage 1: Multi-worker CPU JPEG decode pool
    std::vector<std::thread> decode_threads;
    decode_threads.reserve(static_cast<std::size_t>(n_workers));
    for (int w = 0; w < n_workers; ++w) {
        decode_threads.emplace_back([&]() {
            while (true) {
                const std::size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (i >= n) break;
                const auto tf0 = Clock::now();
                cv::Mat img = cfg.decode_from_disk ? cv::imread(image_paths[i]) : preloaded[i];
                const auto td1 = Clock::now();
                if (!img.empty()) {
                    const double d_ms = std::chrono::duration<double, std::milli>(td1 - tf0).count();
                    decode_q.push(DecodedItem{static_cast<int>(i), std::move(img), d_ms, tf0});
                }
            }
            if (active_decoders.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                decode_q.close();
            }
        });
    }

    // Stage 2: GPU Fused Preprocess + Async TRT Enqueue Thread
    std::thread t_gpu([&]() {
        DecodedItem item;
        while (decode_q.pop(item)) {
            int sid = 0;
            if (!free_slots.pop(sid)) break;
            GpuSlot& slot = impl_->slots[static_cast<std::size_t>(sid)];

            cv::Mat cont = item.bgr.isContinuous() ? item.bgr : item.bgr.clone();
            const std::size_t raw_bytes = static_cast<std::size_t>(cont.cols) * cont.rows * 3ULL;
            slot.ensureRawCapacity(raw_bytes);
            const LetterboxMeta m = computeLetterboxMeta(cont.cols, cont.rows, impl_->input_w, impl_->input_h);

            const auto ts0 = Clock::now();
            std::memcpy(slot.host_raw_bgr, cont.data, raw_bytes);
            cudaEventRecord(slot.start_event, slot.stream);
            cudaMemcpyAsync(slot.dev_raw_bgr, slot.host_raw_bgr, raw_bytes, cudaMemcpyHostToDevice, slot.stream);
            launchFusedLetterboxPreprocess(slot.dev_raw_bgr, cont.cols, cont.rows, slot.dev_input,
                                           impl_->input_w, impl_->input_h, m.scale, m.pad_x, m.pad_y, m.new_w, m.new_h, slot.stream);
            slot.context->enqueueV3(slot.stream);
            cudaMemcpyAsync(slot.host_output, slot.dev_output, impl_->output_bytes, cudaMemcpyDeviceToHost, slot.stream);
            cudaEventRecord(slot.done_event, slot.stream);
            const auto ts1 = Clock::now();
            const double sub_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();

            post_q.push(InFlightItem{item.frame_idx, sid, m, item.decode_ms, sub_ms, item.t_start});
        }
        post_q.close();
    });

    // Stage 3: Async Completion + CPU Postprocess Collector Thread
    std::thread t_post([&]() {
        InFlightItem inf;
        int seen = 0;
        while (post_q.pop(inf)) {
            GpuSlot& slot = impl_->slots[static_cast<std::size_t>(inf.slot_id)];
            cudaEventSynchronize(slot.done_event);
            float gpu_ms = 0.0f;
            cudaEventElapsedTime(&gpu_ms, slot.start_event, slot.done_event);

            const auto tp0 = Clock::now();
            const std::size_t dets = countDecodedDets(slot.host_output, impl_->out_dim1, inf.meta, cfg.conf_thresh);
            total_dets.fetch_add(dets, std::memory_order_relaxed);
            const auto tf1 = Clock::now();

            sum_decode += inf.decode_ms;
            sum_submit += inf.submit_ms;
            sum_gpu += static_cast<double>(gpu_ms);
            sum_post += std::chrono::duration<double, std::milli>(tf1 - tp0).count();
            lat_ms.push_back(std::chrono::duration<double, std::milli>(tf1 - inf.t_start).count());
            free_slots.push(inf.slot_id);
            if (++seen % 100 == 0) peak_vram = std::max(peak_vram, currentVramUsedMiB());
        }
    });

    for (auto& th : decode_threads) th.join();
    t_gpu.join();
    t_post.join();
    const auto t_wall1 = Clock::now();

    res.frames = static_cast<int>(lat_ms.size());
    res.wall_ms = std::chrono::duration<double, std::milli>(t_wall1 - t_wall0).count();
    res.throughput_fps = (res.wall_ms > 0.0) ? (1000.0 * res.frames / res.wall_ms) : 0.0;
    res.frame_latency_mean_ms = lat_ms.empty() ? 0.0 : std::accumulate(lat_ms.begin(), lat_ms.end(), 0.0) / lat_ms.size();
    res.frame_latency_p50_ms = percentile(lat_ms, 50.0);
    res.frame_latency_p95_ms = percentile(lat_ms, 95.0);
    res.total_detections = total_dets.load();
    res.peak_vram_mib = peak_vram;
    if (res.frames > 0) {
        res.timeline.decode_mean_ms = sum_decode / res.frames;
        res.timeline.gpu_submit_mean_ms = sum_submit / res.frames;
        res.timeline.gpu_kernel_mean_ms = sum_gpu / res.frames;
        res.timeline.post_mean_ms = sum_post / res.frames;
        res.timeline.gpu_busy_ratio = (res.wall_ms > 0.0) ? (sum_gpu / res.wall_ms) : 0.0;
        res.timeline.overlap_efficiency = (res.wall_ms > 0.0) ? ((sum_decode + sum_gpu + sum_post) / res.wall_ms) : 0.0;
    }
    return res;
}

StreamBenchResult AsyncStreamPipeline::runAsyncVideo(
    const std::string& video_path, const StreamConfig& cfg, int max_frames) {
    StreamBenchResult res;
    res.mode = "async_video";
    res.engine_path = impl_->engine_path;
    res.num_slots = static_cast<int>(impl_->slots.size());
    res.decode_workers = 1;

    cv::VideoCapture cap(video_path);
    if (!cap.isOpened()) {
        std::cerr << "[ERROR] Failed to open video: " << video_path << std::endl;
        return res;
    }

    BoundedQueue<DecodedItem> decode_q(cfg.queue_capacity);
    BoundedQueue<int> free_slots(impl_->slots.size());
    BoundedQueue<InFlightItem> post_q(impl_->slots.size());
    for (int s = 0; s < static_cast<int>(impl_->slots.size()); ++s) free_slots.push(s);

    std::vector<double> lat_ms;
    double sum_decode = 0.0, sum_submit = 0.0, sum_gpu = 0.0, sum_post = 0.0;
    std::atomic<std::size_t> total_dets{0};
    double peak_vram = currentVramUsedMiB();

    const auto t_wall0 = Clock::now();
    std::thread t_decode([&]() {
        int idx = 0;
        cv::Mat frame;
        while (true) {
            const auto tf0 = Clock::now();
            if (!cap.read(frame) || frame.empty()) break;
            const auto td1 = Clock::now();
            decode_q.push(DecodedItem{
                idx++, frame.clone(),
                std::chrono::duration<double, std::milli>(td1 - tf0).count(), tf0});
            if (max_frames > 0 && idx >= max_frames) break;
        }
        decode_q.close();
    });

    std::thread t_gpu([&]() {
        DecodedItem item;
        while (decode_q.pop(item)) {
            int sid = 0;
            if (!free_slots.pop(sid)) break;
            GpuSlot& slot = impl_->slots[static_cast<std::size_t>(sid)];
            cv::Mat cont = item.bgr.isContinuous() ? item.bgr : item.bgr.clone();
            const std::size_t raw_bytes = static_cast<std::size_t>(cont.cols) * cont.rows * 3ULL;
            slot.ensureRawCapacity(raw_bytes);
            const LetterboxMeta m = computeLetterboxMeta(cont.cols, cont.rows, impl_->input_w, impl_->input_h);

            const auto ts0 = Clock::now();
            std::memcpy(slot.host_raw_bgr, cont.data, raw_bytes);
            cudaEventRecord(slot.start_event, slot.stream);
            cudaMemcpyAsync(slot.dev_raw_bgr, slot.host_raw_bgr, raw_bytes, cudaMemcpyHostToDevice, slot.stream);
            launchFusedLetterboxPreprocess(slot.dev_raw_bgr, cont.cols, cont.rows, slot.dev_input,
                                           impl_->input_w, impl_->input_h, m.scale, m.pad_x, m.pad_y, m.new_w, m.new_h, slot.stream);
            slot.context->enqueueV3(slot.stream);
            cudaMemcpyAsync(slot.host_output, slot.dev_output, impl_->output_bytes, cudaMemcpyDeviceToHost, slot.stream);
            cudaEventRecord(slot.done_event, slot.stream);
            const auto ts1 = Clock::now();
            post_q.push(InFlightItem{
                item.frame_idx, sid, m, item.decode_ms,
                std::chrono::duration<double, std::milli>(ts1 - ts0).count(), item.t_start});
        }
        post_q.close();
    });

    std::thread t_post([&]() {
        InFlightItem inf;
        int seen = 0;
        while (post_q.pop(inf)) {
            GpuSlot& slot = impl_->slots[static_cast<std::size_t>(inf.slot_id)];
            cudaEventSynchronize(slot.done_event);
            float gpu_ms = 0.0f;
            cudaEventElapsedTime(&gpu_ms, slot.start_event, slot.done_event);
            const auto tp0 = Clock::now();
            total_dets.fetch_add(
                countDecodedDets(slot.host_output, impl_->out_dim1, inf.meta, cfg.conf_thresh),
                std::memory_order_relaxed);
            const auto tf1 = Clock::now();
            sum_decode += inf.decode_ms;
            sum_submit += inf.submit_ms;
            sum_gpu += static_cast<double>(gpu_ms);
            sum_post += std::chrono::duration<double, std::milli>(tf1 - tp0).count();
            lat_ms.push_back(std::chrono::duration<double, std::milli>(tf1 - inf.t_start).count());
            free_slots.push(inf.slot_id);
            if (++seen % 100 == 0) peak_vram = std::max(peak_vram, currentVramUsedMiB());
        }
    });

    t_decode.join();
    t_gpu.join();
    t_post.join();
    const auto t_wall1 = Clock::now();

    res.frames = static_cast<int>(lat_ms.size());
    res.wall_ms = std::chrono::duration<double, std::milli>(t_wall1 - t_wall0).count();
    res.throughput_fps = (res.wall_ms > 0.0) ? (1000.0 * res.frames / res.wall_ms) : 0.0;
    res.frame_latency_mean_ms = lat_ms.empty() ? 0.0 : std::accumulate(lat_ms.begin(), lat_ms.end(), 0.0) / lat_ms.size();
    res.frame_latency_p50_ms = percentile(lat_ms, 50.0);
    res.frame_latency_p95_ms = percentile(lat_ms, 95.0);
    res.total_detections = total_dets.load();
    res.peak_vram_mib = peak_vram;
    if (res.frames > 0) {
        res.timeline.decode_mean_ms = sum_decode / res.frames;
        res.timeline.gpu_submit_mean_ms = sum_submit / res.frames;
        res.timeline.gpu_kernel_mean_ms = sum_gpu / res.frames;
        res.timeline.post_mean_ms = sum_post / res.frames;
        res.timeline.gpu_busy_ratio = (res.wall_ms > 0.0) ? (sum_gpu / res.wall_ms) : 0.0;
        res.timeline.overlap_efficiency = (res.wall_ms > 0.0) ? ((sum_decode + sum_gpu + sum_post) / res.wall_ms) : 0.0;
    }
    return res;
}

}  // namespace insplad
