# InsPLAD-Infer-SDK: C++17 Dual-Backend Vision Inference SDK (TensorRT 11.5 & ONNX Runtime)

A self-contained engineering **C++17 / CUDA** object detection inference SDK built for high-resolution (`640×640` / `384×384`) NMS-free YOLOv10s power-line inspection deployment. Designed around strict **RAII** resource ownership, a unified dual-backend abstraction (`TensorRTEngine` + `OrtEngine`), fused CUDA preprocessing, TensorRT 11.5 strongly-typed INT8 graph optimization, and a multi-worker asynchronous streaming pipeline checked under **AddressSanitizer (ASan)** and profiled with **NVIDIA Nsight Systems (`nsys`)**.

## Scope & Limitations

- **What this repository contains**: The C++17 / CUDA inference runtime (`TensorRTEngine` and `OrtEngine` SDK library, `cli_eval`, `cli_stream`, and the asynchronous streaming pipeline). It does **not** include model training code, ONNX export or INT8 quantization/calibration scripts, serialized TensorRT `.engine` files, model weights, or datasets.
- **Evaluation scope**: Reported measurements cover `YOLOv10s` on `InsPLAD-det` (`384×384` / `640×640` inputs), single-GPU `RTX 3090` (`sm_86`), and single-process execution.
- **Non-goals**: This is not a general-purpose inference serving platform. It does not provide multi-model management, request scheduling/QoS, or a serving/RPC layer, and makes no claim of being production-ready or meeting any production SLA.
- **Environment dependence**: All performance numbers are measured under the specific hardware and software environment listed below and do not represent expected performance on other GPUs or software versions.

---

## 1. Architecture Overview

```text
                        ┌──────────────────────────────────────────────┐
                        │           IDetectorEngine (C++17)            │
                        │  init() / infer() / inferBatch() / Status    │
                        └───────────────┬───────────────┬──────────────┘
                                        │               │
                 ┌──────────────────────▼──┐         ┌──▼─────────────────────────┐
                 │     TensorRTEngine      │         │          OrtEngine         │
                 │  • Fused CUDA Kernel    │         │  • ONNX Runtime 1.21 C++   │
                 │    (LetterBox+BGR2RGB   │         │  • ORT_ENABLE_ALL          │
                 │     +Norm+HWC2CHW)      │         │  • Ort::IoBinding          │
                 │  • Pinned Host Buffers  │         │  • CPU / CUDA EP fallback  │
                 │  • Dedicated cudaStream │         │  • Identical Box Decode    │
                 │  • FP16 / INT8 (Opt-A/B)│         └────────────────────────────┘
                 └──────────────┬──────────┘
                                │
        ┌───────────────────────▼──────────────────────────────────────────────┐
        │          AsyncStreamPipeline (cli_stream, Multi-Stage Overlap)       │
        │                                                                      │
        │  [Stage 1: N CPU Decode Workers] ──► BoundedQueue<DecodedItem>       │
        │       (cv::imread / cv::VideoCapture)          │                     │
        │                                                ▼                     │
        │  [Stage 2: GPU Submit Thread]    ──► RAII GpuSlot Pool (2 Slots)     │
        │       (Pinned H2D + Fused Kernel + enqueueV3 + D2H + cudaEvent)      │
        │                                                │                     │
        │                                                ▼                     │
        │  [Stage 3: Collector Thread]     ──► cudaEventSynchronize + Decode   │
        └──────────────────────────────────────────────────────────────────────┘
```

### Directory Layout

```text
insplad_infer_sdk/
├── CMakeLists.txt                   # Modular CMake: libinsplad_infer.so + cli_eval + cli_stream
├── include/insplad/
│   ├── types.hpp                    # ErrorCode, Status, EngineConfig, Detection, LetterboxMeta
│   ├── detector_engine.hpp          # Pure virtual IDetectorEngine + createDetectorEngine() factory
│   ├── tensorrt_engine.hpp          # TensorRT 11.5 backend (CUDA fused preprocess, RAII buffers)
│   ├── ort_engine.hpp               # ONNX Runtime C++ backend (Ort::IoBinding, CPU/CUDA EP)
│   ├── bounded_queue.hpp            # Lock-based bounded FIFO blocking queue (zero busy-wait)
│   ├── async_stream.hpp             # Multi-worker CPU decode + double-buffered GPU stream pipeline
│   └── preprocess.cuh               # CUDA fused LetterBox + BGR2RGB + Norm + HWC2CHW kernel
├── src/                             # Core library implementation (compiled with -Wall -Wextra -Wpedantic)
└── apps/
    ├── cli_eval.cpp                 # Single-stream benchmark & COCO JSON exporter (--backend trt|ort)
    └── cli_stream.cpp               # Multi-worker async image/video stream runner + CUDA Event timeline
```

---

## 2. Build & Memory Safety Verification (ASan)

### Prerequisites
- Linux / WSL2 Ubuntu 24.04, `g++ 13+` (C++17), `CMake >= 3.18`
- CUDA Toolkit (`13.5+`), TensorRT (`11.5+`, `libnvinfer`), OpenCV (`4.6+`)
- ONNX Runtime C++ SDK (`1.21.0`, placed at `third_party/onnxruntime/` or passed via `-DONNXRUNTIME_ROOT=...`)

### Release Build (`-Wall -Wextra -Wpedantic`, 0 warnings)
```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.5/bin/nvcc \
  -DINSPLAD_BUILD_SHARED=ON
cmake --build build -j
```

### AddressSanitizer + LeakSanitizer Build & Verification
```bash
cmake -S . -B build_asan \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.5/bin/nvcc \
  -DINSPLAD_ENABLE_ASAN=ON
cmake --build build_asan -j
```

**ASan / LSan Check Results (Scoped by Case)**:
- `OrtEngine` (`ASAN_OPTIONS=detect_leaks=1:halt_on_error=1`, 5 images): **PASS** (`total_dets=5`; LSan enabled, no ASan memory errors or LSan-reported leaks observed in this run).
- `TensorRTEngine` (`ASAN_OPTIONS=protect_shadow_gap=0:detect_leaks=0:halt_on_error=1`, 10 images): **PASS** (`total_dets=11`). Note that LSan is disabled (`detect_leaks=0`) in this run, so this result only indicates that no ASan-reported memory safety errors were observed; it does **not** prove that this code path is free of memory leaks.
- `AsyncStreamPipeline` (20 frames, 4 CPU decode workers + 2 GPU slots, sync & async, `ASAN_OPTIONS=protect_shadow_gap=0:detect_leaks=0:halt_on_error=1`): **PASS** (`dets=43/43`, 100% consistent; LSan disabled due to CUDA VA shadow-gap conflict, so host memory safety is checked without leak proof).
- *Host vs. GPU scope*: ASan/LSan only checks host-side memory behavior and does not verify GPU-side memory safety (CUDA-side checking with `compute-sanitizer` is planned as future work).
- *Note*: ASan caught a real `heap-use-after-free` during bring-up caused by calling `.GetTensorTypeAndShapeInfo()` on a temporary `Ort::TypeInfo` rvalue; fixed by binding `Ort::TypeInfo` to a named local variable before querying tensor shape.

---

## 3. Benchmarks (RTX 3090, `YOLOv10s@640`, InsPLAD-det)

**Measurement notes**:
- **Accuracy metric**: Table 3.1 reports COCO `mAP@0.50:0.95` (`Val AP (%)`) and the macro-average `mAP@0.50:0.95` across 7 small-hardware classes (`7-Class SmallHW AP (%)`), evaluated with official `pycocotools` on all 2,626 `InsPLAD-det` validation images (6,324 instances).
- **Table 3.1 vs. Table 3.2**: Table 3.1 (single-engine `bs=1` pure GPU latency) and Table 3.2 (dynamic-batch throughput and per-frame P50) come from separate `trtexec` runs; numbers from one table should not be directly inverted to derive the other.
- **Timing boundaries & loop configuration**:
  - **Tables 3.1 & 3.2 (`trtexec`)**: Measured with `--warmUp=2000 --iterations=300 --duration=0` (pure GPU compute time only; excludes disk I/O, JPEG decode, H2D/D2H transfers, preprocessing, and postprocessing; GPU clocks were not manually locked via `nvidia-smi -lgc`).
  - **Table 3.3 (`cli_eval` E2E P50)**: Single-image end-to-end latency on in-memory frames (includes H2D, fused CUDA preprocess, TensorRT `enqueueV3`, D2H, and CPU box decode; excludes disk JPEG decode).
  - **Table 3.4 (`cli_stream`, 300 frames)**: Wall-clock throughput (`1000 * frames / wall_ms`) after slot warmup. `Disk JPEG` includes disk read, CPU `cv::imread`, pinned-buffer `std::memcpy`, H2D, fused CUDA preprocess, TRT inference, D2H, and CPU box decode; `In-Memory` preloads decoded `cv::Mat` frames before timing (excluding disk read and JPEG decode).

### 3.1 TensorRT 11.5 Strongly-Typed INT8 & Reformat Elimination (`bs=1`)
By stripping redundant Conv-output Q/DQ before non-weighted SiLU (`Opt-A`) and unifying 14 `C2f`/`Neck` `Concat` branch quantization scales to `max(branch_scales)` (`Opt-B`), TensorRT 11.5 eliminates 20 `NC/32HW32` Reformat copies and achieves **sub-millisecond GPU latency at `bs=1`**, outperforming `640 FP16` even in the launch-bound regime:

| Engine (`640×640`, `bs=1`) | Size (MiB) | Total Layers | INT8 Layers (Time%) | Reformat Layers (Time%) | Pure GPU Mean / P50 / P95 (ms) | Speedup vs FP16 (P50) | Val AP (%) | 7-Class SmallHW AP (%) |
|---|---:|---:|---|---|---|---:|---:|---:|
| `640 FP16` (Baseline) | 86.53 | 216 | 0 (0.0%) | 50 (24.85%) | 1.141 / 1.033 / 1.603 | 1.000× | 71.89 | 43.94 |
| `640 INT8` (TRT11 Base) | 48.16 | 265 | 70 (34.80%) | 90 (40.02%) | 1.233 / 1.120 / 1.709 | 0.922× | **72.15** | **44.60** |
| `640 INT8 Opt-A` (Add+Concat Q/DQ) | 48.19 | 268 | 79 (36.00%) | 91 (36.11%) | 1.108 / 1.044 / 1.382 | 0.989× | 72.03 | 44.44 |
| **`640 INT8 Opt-B` (14-Concat Shared Scale)** | **47.91** | **232** | **79 (40.06%)** | **70 (32.73%)** | **0.980 / 0.929 / 1.205** | **1.112×** | 71.72 | 43.80 |

### 3.2 Multi-Batch Compute-Bound Scaling (`bs = 1, 4, 8, 16`)
| Batch Size | FP16 Throughput (FPS) | INT8 Throughput (FPS) | INT8 Speedup | INT8 Per-Frame P50 (ms) | FP16 Activation VRAM (MiB) | INT8 Activation VRAM (MiB) | VRAM Saving |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | 902.4 | 859.9 | 0.953× | 1.076 | 17.97 | **11.67** | **-35.1%** |
| **4** | 1,427.0 | **1,607.7** | **1.127×** | **0.583** | 72.66 | **46.68** | **-35.8%** |
| **8** | 1,582.4 | **1,937.3** | **1.224×** | **0.519** | 145.31 | **93.75** | **-35.5%** |
| **16** | 1,747.8 | **2,133.8** | **1.221×** | **0.463** | 290.62 | **187.50** | **-35.5%** |

### 3.3 Dual-Backend Output Parity (`TensorRTEngine` FP16 vs `OrtEngine` FP32, 16 Val Images)
| Confidence Threshold | Matched Boxes (IoU ≥ 0.5) | Match Rate | Mean IoU | Mean Score Diff | Mean Box L1 (px on 1920×1080) |
|---|---:|---:|---:|---:|---:|
| `conf ≥ 0.25` | 18 / 18 | **100.0%** | **0.99842** | 0.00047 | **0.216 px** |
| `conf ≥ 0.05` | 19 / 19 | **100.0%** | **0.99822** | 0.00052 | 0.237 px |
| `conf ≥ 0.001` | 25 / 25 | **100.0%** | **0.99782** | 0.00096 | 0.230 px |

*Single-image E2E P50 (`cli_eval`): `TensorRTEngine` (GPU fused preprocess + FP16) **`3.39 ms`** vs `OrtEngine` (CPU EP 8 threads + `Ort::IoBinding` + FP32) `92.20 ms`.*

### 3.4 Multi-Worker Async Streaming & Nsight Systems (`nsys`) Timeline (`1920×1080`, 300 Frames)
Adding a configurable multi-worker CPU JPEG decode pool (`--decode-workers N`) removes the single-threaded JPEG decode bottleneck (`~36–40 FPS`), scaling `640 INT8 Opt-B` disk-stream throughput by **4.41×** with **100% identical detection counts (`649/649`)**:

| Mode (`640 INT8 Opt-B`, 300 Frames) | Workers / Slots | Throughput (FPS) | Speedup vs Sync | Σ CUDA Event / wall (%) | Stage Overlap | Peak VRAM (MiB) |
|---|---|---:|---:|---:|---:|---:|
| Sync Disk JPEG | 1T / 1S | 36.13 | 1.00× | 12.28% | 0.97× | 1,389.5 |
| Async Disk JPEG | 1W / 2S | 40.45 | 1.12× | 17.02% | 1.17× | 1,389.5 |
| Async Disk JPEG | 2W / 2S | 82.15 | 2.27× | 31.36% | 2.31× | 1,389.5 |
| Async Disk JPEG | 4W / 2S | **130.13** | **3.60×** | 52.27% | 4.50× | 1,389.5 |
| **Async Disk JPEG** | **8W / 2S** | **159.34** | **4.41×** | **65.25%** | **8.53×** | **1,389.5** |
| Sync In-Memory Frames | 1T / 1S | 253.36 | 1.00× | 81.81% | 0.82× | 1,389.5 |
| **Async In-Memory Frames** | **1W / 2S** | **338.94** | **1.34×** | **116.11%** (2-stream overlap) | **1.16×** | **1,389.5** |

*Note*: `Σ CUDA Event / wall (%)` is the sum of per-slot CUDA event durations divided by wall-clock time. It is an event-overlap metric rather than GPU hardware utilization; when two slots overlap across streams, this value can exceed `100%`.

**Nsight Systems (`nsys 2026.5.2`) Hardware Trace Confirmation**:
- **Disk JPEG Stream (60 frames)**: `nsys` GPU active time `(Kernel + Memcpy) / Wall` rises **3.37×** from `6.10%` (Sync, GPU idle `93.90%`) to **`20.58%`** (Async 4W+2S, `111.23 FPS` vs `37.17 FPS`).
- **In-Memory Stream (100 frames)**: `nsys` GPU active time rises from `37.05%` (Sync, `247.02 FPS`) to **`43.89%`** (Async 2S, `277.51 FPS`), while the same event-sum / wall metric reaches `100.08%`, confirming concurrent H2D DMA and TensorRT kernel overlap across streams.

---

## 4. CLI Usage Examples

```bash
# 1) Single-stream evaluation (TensorRT backend, GPU fused preprocess)
./build/cli_eval --backend trt --model path/to/model_optB.engine \
  --eval-list val_manifest.tsv --out-json preds_trt.json --conf 0.001

# 2) Cross-platform fallback evaluation (ONNX Runtime backend, Ort::IoBinding)
./build/cli_eval --backend ort --model path/to/model_fp32.onnx --threads 8 \
  --eval-list val_manifest.tsv --out-json preds_ort.json --conf 0.001

# 3) Multi-worker double-buffered async image/video stream
./build/cli_stream --engine path/to/model_optB.engine \
  --eval-list val_manifest.tsv --mode async --slots 2 --decode-workers 4 --conf 0.25
```

---

## Reproducibility

- **Current repository state**: This repository provides the C++17 / CUDA SDK source code, CMake build steps, and CLI usage examples. It does **not** currently include raw benchmark logs, automated test cases, model files, serialized TensorRT `.engine` files, or quantization/calibration scripts, so the reported numbers are not one-click reproducible from this repository alone.
- **Planned additions**: Future work includes adding sanitized benchmark logs under `docs/results/` and automated unit/regression tests under `tests/`.
