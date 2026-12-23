#include "insplad/detector_engine.hpp"

#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace {

struct DistStats {
    double mean = 0.0;
    double p50 = 0.0;
    double p95 = 0.0;
};

DistStats computeStats(std::vector<double> v) {
    DistStats s;
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    s.mean = std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
    auto pct = [&](double p) {
        if (v.size() == 1) return v[0];
        const double idx = (p / 100.0) * static_cast<double>(v.size() - 1);
        const std::size_t lo = static_cast<std::size_t>(std::floor(idx));
        const std::size_t hi = static_cast<std::size_t>(std::ceil(idx));
        const double frac = idx - static_cast<double>(lo);
        return v[lo] * (1.0 - frac) + v[hi] * frac;
    };
    s.p50 = pct(50.0);
    s.p95 = pct(95.0);
    return s;
}

void printUsage(const char* prog) {
    std::cout << "Usage:\n"
              << "  " << prog << " --backend <trt|ort> --model <path.engine|path.onnx>\n"
              << "    [--eval-list <manifest.tsv>] [--out-json <preds.json>] [--max-images 0]\n"
              << "    [--image <img.jpg>] [--warmup 10] [--iters 100]\n"
              << "    [--conf 0.001] [--batch 1] [--cpu-pre] [--cuda-ep] [--threads 4] [--timing-json <t.json>]\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string backend_str = "trt";
    std::string model_path;
    std::string eval_list;
    std::string out_json;
    std::string timing_json;
    std::string image_path;
    float conf_thresh = 0.001f;
    int max_images = 0;
    int warmup = 10;
    int iters = 100;
    int batch_size = 1;
    int threads = 4;
    bool use_gpu_pre = true;
    bool use_cuda_ep = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "[ERROR] Missing value for " << flag << std::endl;
                std::exit(1);
            }
            return argv[++i];
        };
        if (arg == "--backend") backend_str = need(arg);
        else if (arg == "--model") model_path = need(arg);
        else if (arg == "--eval-list") eval_list = need(arg);
        else if (arg == "--out-json") out_json = need(arg);
        else if (arg == "--timing-json") timing_json = need(arg);
        else if (arg == "--image") image_path = need(arg);
        else if (arg == "--conf") conf_thresh = std::stof(need(arg));
        else if (arg == "--max-images") max_images = std::stoi(need(arg));
        else if (arg == "--warmup") warmup = std::stoi(need(arg));
        else if (arg == "--iters") iters = std::stoi(need(arg));
        else if (arg == "--batch") batch_size = std::stoi(need(arg));
        else if (arg == "--threads") threads = std::stoi(need(arg));
        else if (arg == "--cpu-pre") use_gpu_pre = false;
        else if (arg == "--cuda-ep") use_cuda_ep = true;
        else if (arg == "-h" || arg == "--help") {
            printUsage(argv[0]);
            return 0;
        }
    }

    if (model_path.empty()) {
        printUsage(argv[0]);
        return 1;
    }

    insplad::EngineConfig cfg;
    cfg.backend = (backend_str == "ort") ? insplad::BackendType::kOnnxRuntime : insplad::BackendType::kTensorRT;
    cfg.model_path = model_path;
    cfg.use_gpu_preprocess = use_gpu_pre;
    cfg.use_cuda_ep = use_cuda_ep;
    cfg.intra_op_threads = threads;
    cfg.max_batch_size = std::max(1, batch_size);

    auto engine = insplad::createDetectorEngine(cfg.backend);
    insplad::Status st = engine->init(cfg);
    if (!st.ok()) {
        std::cerr << "[ERROR] Engine init failed (" << static_cast<int>(st.code) << "): " << st.message << std::endl;
        return 1;
    }

    std::cout << "[INFO] Backend=" << engine->backendName()
              << " input=" << engine->inputWidth() << "x" << engine->inputHeight()
              << " max_batch=" << engine->maxBatchSize() << std::endl;

    // Mode 1: Single-image latency benchmark
    if (!image_path.empty()) {
        cv::Mat img = cv::imread(image_path);
        if (img.empty()) {
            std::cerr << "[ERROR] Cannot read image: " << image_path << std::endl;
            return 1;
        }
        std::vector<insplad::Detection> dets;
        for (int w = 0; w < warmup; ++w) {
            st = engine->infer(img, conf_thresh, dets);
            if (!st.ok()) {
                std::cerr << "[ERROR] Warmup failed: " << st.message << std::endl;
                return 1;
            }
        }
        std::vector<double> v_pre, v_inf, v_post, v_tot;
        v_pre.reserve(static_cast<std::size_t>(iters));
        v_inf.reserve(static_cast<std::size_t>(iters));
        v_post.reserve(static_cast<std::size_t>(iters));
        v_tot.reserve(static_cast<std::size_t>(iters));
        for (int it = 0; it < iters; ++it) {
            insplad::TimingStats ts;
            st = engine->infer(img, conf_thresh, dets, &ts);
            if (!st.ok()) {
                std::cerr << "[ERROR] Infer failed: " << st.message << std::endl;
                return 1;
            }
            v_pre.push_back(ts.preprocess_ms);
            v_inf.push_back(ts.infer_ms);
            v_post.push_back(ts.postprocess_ms);
            v_tot.push_back(ts.total_ms());
        }
        const auto sp = computeStats(v_pre);
        const auto si = computeStats(v_inf);
        const auto so = computeStats(v_post);
        const auto stot = computeStats(v_tot);
        std::cout << std::fixed << std::setprecision(3)
                  << "[BENCH] dets=" << dets.size()
                  << " | pre=" << sp.p50 << "ms infer=" << si.p50 << "ms post=" << so.p50
                  << "ms | E2E mean/P50/P95=" << stot.mean << "/" << stot.p50 << "/" << stot.p95 << " ms"
                  << std::endl;
        return 0;
    }

    // Mode 2: Manifest COCO JSON evaluation
    if (eval_list.empty() || out_json.empty()) {
        printUsage(argv[0]);
        return 1;
    }

    std::ifstream fin(eval_list);
    if (!fin) {
        std::cerr << "[ERROR] Cannot open manifest: " << eval_list << std::endl;
        return 1;
    }
    std::vector<std::pair<int, std::string>> items;
    std::string line;
    while (std::getline(fin, line)) {
        if (line.empty()) continue;
        const auto tab = line.find('\t');
        if (tab == std::string::npos) continue;
        const int img_id = std::stoi(line.substr(0, tab));
        std::string path = line.substr(tab + 1);
        if (!path.empty() && path.back() == '\r') path.pop_back();
        items.emplace_back(img_id, std::move(path));
        if (max_images > 0 && static_cast<int>(items.size()) >= max_images) break;
    }

    if (!items.empty()) {
        cv::Mat first = cv::imread(items[0].second);
        if (!first.empty()) {
            std::vector<insplad::Detection> tmp;
            for (int w = 0; w < warmup; ++w) engine->infer(first, conf_thresh, tmp);
        }
    }

    std::ofstream fout(out_json);
    if (!fout) {
        std::cerr << "[ERROR] Cannot write JSON: " << out_json << std::endl;
        return 1;
    }
    fout << "[\n";
    bool first_entry = true;
    std::size_t total_dets = 0;
    std::vector<double> v_pre, v_inf, v_post, v_tot;
    v_pre.reserve(items.size());
    v_inf.reserve(items.size());
    v_post.reserve(items.size());
    v_tot.reserve(items.size());

    for (std::size_t i = 0; i < items.size(); ++i) {
        cv::Mat img = cv::imread(items[i].second);
        if (img.empty()) continue;
        std::vector<insplad::Detection> dets;
        insplad::TimingStats ts;
        st = engine->infer(img, conf_thresh, dets, &ts);
        if (!st.ok()) {
            std::cerr << "[ERROR] Infer failed on image " << items[i].first << ": " << st.message << std::endl;
            return 1;
        }
        v_pre.push_back(ts.preprocess_ms);
        v_inf.push_back(ts.infer_ms);
        v_post.push_back(ts.postprocess_ms);
        v_tot.push_back(ts.total_ms());
        for (const auto& d : dets) {
            if (!first_entry) fout << ",\n";
            first_entry = false;
            fout << "  {\"image_id\": " << items[i].first
                 << ", \"category_id\": " << d.class_id
                 << ", \"bbox\": [" << std::fixed << std::setprecision(3)
                 << d.x1 << ", " << d.y1 << ", " << (d.x2 - d.x1) << ", " << (d.y2 - d.y1)
                 << "], \"score\": " << std::setprecision(6) << d.score << "}";
            ++total_dets;
        }
    }
    fout << "\n]\n";

    const auto sp = computeStats(v_pre);
    const auto si = computeStats(v_inf);
    const auto so = computeStats(v_post);
    const auto stot = computeStats(v_tot);
    std::cout << std::fixed << std::setprecision(3)
              << "[DONE] images=" << v_tot.size() << " total_dets=" << total_dets
              << " | E2E mean/P50/P95=" << stot.mean << "/" << stot.p50 << "/" << stot.p95 << " ms"
              << " -> " << out_json << std::endl;

    if (!timing_json.empty()) {
        std::ofstream tf(timing_json);
        if (tf) {
            tf << std::fixed << std::setprecision(4)
               << "{\n"
               << "  \"backend\": \"" << engine->backendName() << "\",\n"
               << "  \"model\": \"" << model_path << "\",\n"
               << "  \"images\": " << v_tot.size() << ",\n"
               << "  \"total_dets\": " << total_dets << ",\n"
               << "  \"preprocess_ms\": {\"mean\": " << sp.mean << ", \"p50\": " << sp.p50 << ", \"p95\": " << sp.p95 << "},\n"
               << "  \"infer_ms\": {\"mean\": " << si.mean << ", \"p50\": " << si.p50 << ", \"p95\": " << si.p95 << "},\n"
               << "  \"postprocess_ms\": {\"mean\": " << so.mean << ", \"p50\": " << so.p50 << ", \"p95\": " << so.p95 << "},\n"
               << "  \"e2e_ms\": {\"mean\": " << stot.mean << ", \"p50\": " << stot.p50 << ", \"p95\": " << stot.p95 << "}\n"
               << "}\n";
        }
    }
    return 0;
}
