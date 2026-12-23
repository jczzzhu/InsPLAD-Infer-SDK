#include "insplad/async_stream.hpp"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

void printResult(const insplad::StreamBenchResult& r) {
    std::cout << std::fixed << std::setprecision(3)
              << "[STREAM] mode=" << r.mode
              << " frames=" << r.frames
              << " slots=" << r.num_slots
              << " workers=" << r.decode_workers
              << " wall=" << r.wall_ms << "ms"
              << " FPS=" << r.throughput_fps
              << " lat(mean/P50/P95)=" << r.frame_latency_mean_ms << "/"
              << r.frame_latency_p50_ms << "/" << r.frame_latency_p95_ms << "ms"
              << " gpu_event=" << r.timeline.gpu_kernel_mean_ms << "ms"
              << " gpu_busy=" << (r.timeline.gpu_busy_ratio * 100.0) << "%"
              << " overlap=" << r.timeline.overlap_efficiency << "x"
              << " dets=" << r.total_detections
              << " peak_vram=" << r.peak_vram_mib << "MiB"
              << std::endl;
}

void writeJson(const std::string& path, const std::vector<insplad::StreamBenchResult>& results) {
    if (path.empty()) return;
    std::ofstream out(path);
    if (!out) return;
    out << "[\n";
    for (std::size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        out << std::fixed << std::setprecision(4)
            << "  {\n"
            << "    \"mode\": \"" << r.mode << "\",\n"
            << "    \"engine\": \"" << r.engine_path << "\",\n"
            << "    \"frames\": " << r.frames << ",\n"
            << "    \"num_slots\": " << r.num_slots << ",\n"
            << "    \"decode_workers\": " << r.decode_workers << ",\n"
            << "    \"wall_ms\": " << r.wall_ms << ",\n"
            << "    \"throughput_fps\": " << r.throughput_fps << ",\n"
            << "    \"frame_latency_mean_ms\": " << r.frame_latency_mean_ms << ",\n"
            << "    \"frame_latency_p50_ms\": " << r.frame_latency_p50_ms << ",\n"
            << "    \"frame_latency_p95_ms\": " << r.frame_latency_p95_ms << ",\n"
            << "    \"total_detections\": " << r.total_detections << ",\n"
            << "    \"peak_vram_mib\": " << r.peak_vram_mib << ",\n"
            << "    \"timeline\": {\n"
            << "      \"decode_mean_ms\": " << r.timeline.decode_mean_ms << ",\n"
            << "      \"gpu_submit_mean_ms\": " << r.timeline.gpu_submit_mean_ms << ",\n"
            << "      \"gpu_kernel_mean_ms\": " << r.timeline.gpu_kernel_mean_ms << ",\n"
            << "      \"post_mean_ms\": " << r.timeline.post_mean_ms << ",\n"
            << "      \"gpu_busy_ratio\": " << r.timeline.gpu_busy_ratio << ",\n"
            << "      \"overlap_efficiency\": " << r.timeline.overlap_efficiency << "\n"
            << "    }\n"
            << "  }" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    out << "]\n";
}

}  // namespace

int main(int argc, char** argv) {
    insplad::StreamConfig cfg;
    std::string eval_list;
    std::string video_path;
    std::string json_out;
    std::string mode = "both";  // sync | async | both
    int max_frames = 300;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "[ERROR] Missing value for " << flag << std::endl;
                std::exit(1);
            }
            return argv[++i];
        };
        if (arg == "--engine") cfg.engine_path = need(arg);
        else if (arg == "--eval-list") eval_list = need(arg);
        else if (arg == "--video") video_path = need(arg);
        else if (arg == "--json-out") json_out = need(arg);
        else if (arg == "--mode") mode = need(arg);
        else if (arg == "--slots") cfg.num_slots = std::stoi(need(arg));
        else if (arg == "--decode-workers") cfg.decode_workers = std::stoi(need(arg));
        else if (arg == "--queue-cap") cfg.queue_capacity = static_cast<std::size_t>(std::stoul(need(arg)));
        else if (arg == "--max-frames") max_frames = std::stoi(need(arg));
        else if (arg == "--conf") cfg.conf_thresh = std::stof(need(arg));
        else if (arg == "--mem-frames") cfg.decode_from_disk = false;
        else if (arg == "--warmup") cfg.warmup_iters = std::stoi(need(arg));
    }

    if (cfg.engine_path.empty() || (eval_list.empty() && video_path.empty())) {
        std::cout << "Usage: " << argv[0]
                  << " --engine <m.engine> (--eval-list <manifest.tsv> | --video <in.mp4>)"
                  << " [--mode sync|async|both] [--slots 2] [--decode-workers 4]"
                  << " [--max-frames 300] [--conf 0.25] [--mem-frames] [--json-out <out.json>]\n";
        return 1;
    }

    insplad::AsyncStreamPipeline pipe;
    insplad::Status st = pipe.init(cfg.engine_path, cfg.num_slots);
    if (!st.ok()) {
        std::cerr << "[ERROR] Pipeline init failed: " << st.message << std::endl;
        return 1;
    }

    std::vector<insplad::StreamBenchResult> results;
    if (!video_path.empty()) {
        auto r = pipe.runAsyncVideo(video_path, cfg, max_frames);
        printResult(r);
        results.push_back(std::move(r));
    } else {
        std::ifstream fin(eval_list);
        if (!fin) {
            std::cerr << "[ERROR] Cannot open manifest: " << eval_list << std::endl;
            return 1;
        }
        std::vector<std::string> paths;
        std::string line;
        while (std::getline(fin, line)) {
            if (line.empty()) continue;
            const auto tab = line.find('\t');
            std::string p = (tab == std::string::npos) ? line : line.substr(tab + 1);
            if (!p.empty() && p.back() == '\r') p.pop_back();
            paths.push_back(std::move(p));
            if (max_frames > 0 && static_cast<int>(paths.size()) >= max_frames) break;
        }
        if (mode == "sync" || mode == "both") {
            auto r = pipe.runSyncImageList(paths, cfg);
            printResult(r);
            results.push_back(std::move(r));
        }
        if (mode == "async" || mode == "both") {
            auto r = pipe.runAsyncImageList(paths, cfg);
            printResult(r);
            results.push_back(std::move(r));
        }
    }

    writeJson(json_out, results);
    return 0;
}
