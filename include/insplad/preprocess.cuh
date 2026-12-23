#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace insplad {

// Fused CUDA kernel: LetterBox (bilinear interpolation, constant pad=114/255)
// + BGR2RGB + Normalize (/255.0f) + HWC2CHW in a single kernel launch.
void launchFusedLetterboxPreprocess(
    const uint8_t* d_src_bgr,
    int src_w,
    int src_h,
    float* d_dst_rgb_chw,
    int dst_w,
    int dst_h,
    float scale,
    int pad_x,
    int pad_y,
    int new_w,
    int new_h,
    cudaStream_t stream);

}  // namespace insplad
