#include "insplad/detector_engine.hpp"
#include "insplad/ort_engine.hpp"
#include "insplad/tensorrt_engine.hpp"

namespace insplad {

std::unique_ptr<IDetectorEngine> createDetectorEngine(BackendType backend) {
    switch (backend) {
        case BackendType::kTensorRT:
            return std::make_unique<TensorRTEngine>();
        case BackendType::kOnnxRuntime:
            return std::make_unique<OrtEngine>();
    }
    return nullptr;
}

}  // namespace insplad
