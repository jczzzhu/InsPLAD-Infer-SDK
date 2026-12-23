#include "insplad/preprocess.cuh"

namespace insplad {

namespace {

__global__ void fusedLetterboxPreprocessKernel(
    const uint8_t* __restrict__ src,
    int src_w,
    int src_h,
    float* __restrict__ dst,
    int dst_w,
    int dst_h,
    float inv_scale,
    int pad_x,
    int pad_y,
    int new_w,
    int new_h) {
    const int dx = blockIdx.x * blockDim.x + threadIdx.x;
    const int dy = blockIdx.y * blockDim.y + threadIdx.y;
    if (dx >= dst_w || dy >= dst_h) return;

    const int plane = dst_w * dst_h;
    const int dst_idx = dy * dst_w + dx;
    constexpr float kInv255 = 1.0f / 255.0f;
    constexpr float kPadVal = 114.0f * kInv255;

    if (dx < pad_x || dx >= pad_x + new_w || dy < pad_y || dy >= pad_y + new_h) {
        dst[dst_idx] = kPadVal;
        dst[plane + dst_idx] = kPadVal;
        dst[2 * plane + dst_idx] = kPadVal;
        return;
    }

    const float sx = (static_cast<float>(dx - pad_x) + 0.5f) * inv_scale - 0.5f;
    const float sy = (static_cast<float>(dy - pad_y) + 0.5f) * inv_scale - 0.5f;

    int x0 = static_cast<int>(floorf(sx));
    int y0 = static_cast<int>(floorf(sy));
    int x1 = x0 + 1;
    int y1 = y0 + 1;

    const float fx = sx - static_cast<float>(x0);
    const float fy = sy - static_cast<float>(y0);

    x0 = max(0, min(x0, src_w - 1));
    x1 = max(0, min(x1, src_w - 1));
    y0 = max(0, min(y0, src_h - 1));
    y1 = max(0, min(y1, src_h - 1));

    const float w00 = (1.0f - fx) * (1.0f - fy);
    const float w01 = fx * (1.0f - fy);
    const float w10 = (1.0f - fx) * fy;
    const float w11 = fx * fy;

    const uint8_t* p00 = src + (y0 * src_w + x0) * 3;
    const uint8_t* p01 = src + (y0 * src_w + x1) * 3;
    const uint8_t* p10 = src + (y1 * src_w + x0) * 3;
    const uint8_t* p11 = src + (y1 * src_w + x1) * 3;

    const float b = (w00 * p00[0] + w01 * p01[0] + w10 * p10[0] + w11 * p11[0]) * kInv255;
    const float g = (w00 * p00[1] + w01 * p01[1] + w10 * p10[1] + w11 * p11[1]) * kInv255;
    const float r = (w00 * p00[2] + w01 * p01[2] + w10 * p10[2] + w11 * p11[2]) * kInv255;

    dst[dst_idx] = r;
    dst[plane + dst_idx] = g;
    dst[2 * plane + dst_idx] = b;
}

}  // namespace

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
    cudaStream_t stream) {
    const dim3 block(16, 16);
    const dim3 grid((dst_w + block.x - 1) / block.x, (dst_h + block.y - 1) / block.y);
    fusedLetterboxPreprocessKernel<<<grid, block, 0, stream>>>(
        d_src_bgr, src_w, src_h, d_dst_rgb_chw, dst_w, dst_h,
        1.0f / scale, pad_x, pad_y, new_w, new_h);
}

}  // namespace insplad
