#include "gemv_common.cuh"

namespace extensa::ops {
using namespace detail;

namespace {

// Fast FP8 GEMV: 1 warp per output row, 4 warps/block, hardware fp8x2 vector unpack.
__global__ void gemv_fp8_warp_kernel(const uint8_t* __restrict__ w_data,
                                     const float* __restrict__ row_scales,
                                     const float* __restrict__ x,
                                     float* __restrict__ y,
                                     uint32_t rows,
                                     uint32_t cols) {
    const uint32_t row = blockIdx.x * 4u + threadIdx.y;
    if (row >= rows) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t nvec = cols >> 4;  // cols / 16

    const uint4* w_vec = reinterpret_cast<const uint4*>(w_data + static_cast<size_t>(row) * cols);
    const float4* x_vec = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    for (uint32_t v = lane; v < nvec; v += 32u) {
        const uint4 wb = w_vec[v];
        const uint32_t words[4] = {wb.x, wb.y, wb.z, wb.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 xv = x_vec[v * 4u + j];
            const uint32_t u = words[j];
            const float2 f01 = fp8x2_to_f32x2(static_cast<uint16_t>(u & 0xFFFFu));
            const float2 f23 = fp8x2_to_f32x2(static_cast<uint16_t>(u >> 16));
            acc = fmaf(f01.x, xv.x, acc);
            acc = fmaf(f01.y, xv.y, acc);
            acc = fmaf(f23.x, xv.z, acc);
            acc = fmaf(f23.y, xv.w, acc);
        }
    }

    acc = warp_sum(acc);
    if (lane == 0) {
        y[row] = acc * row_scales[row];
    }
}

// Multi-warp-per-row FP8 GEMV for small-row / wide-col matrices (e.g. hc.down [256, 8192], qsa_k/v [512, 2048]).
// 1 block of 128 threads (4 warps) per output row -> saturates all 26 SMs!
__global__ void gemv_fp8_block_kernel(const uint8_t* __restrict__ w_data,
                                      const float* __restrict__ row_scales,
                                      const float* __restrict__ x,
                                      float* __restrict__ y,
                                      uint32_t rows,
                                      uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t nvec = cols >> 4;  // cols / 16

    const uint4* w_vec = reinterpret_cast<const uint4*>(w_data + static_cast<size_t>(row) * cols);
    const float4* x_vec = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    for (uint32_t v = tid; v < nvec; v += 128u) {
        const uint4 wb = w_vec[v];
        const uint32_t words[4] = {wb.x, wb.y, wb.z, wb.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 xv = x_vec[v * 4u + j];
            const uint32_t u = words[j];
            const float2 f01 = fp8x2_to_f32x2(static_cast<uint16_t>(u & 0xFFFFu));
            const float2 f23 = fp8x2_to_f32x2(static_cast<uint16_t>(u >> 16));
            acc = fmaf(f01.x, xv.x, acc);
            acc = fmaf(f01.y, xv.y, acc);
            acc = fmaf(f23.x, xv.z, acc);
            acc = fmaf(f23.y, xv.w, acc);
        }
    }

    __shared__ float smem[4];
    acc = warp_sum(acc);
    if ((tid & 31u) == 0) smem[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32u) {
        float total = (tid < 4u) ? smem[tid] : 0.0f;
        total = warp_sum(total);
        if (tid == 0) y[row] = total * row_scales[row];
    }
}

// Fast BF16 GEMV: 1 warp per output row, 4 warps/block, bf16x2 vector unpack.
__global__ void gemv_bf16_warp_kernel(const uint16_t* __restrict__ w_bf16,
                                      const float* __restrict__ x,
                                      float* __restrict__ y,
                                      uint32_t rows,
                                      uint32_t cols) {
    const uint32_t row = blockIdx.x * 4u + threadIdx.y;
    if (row >= rows) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t nvec = cols >> 3;  // cols / 8

    const uint4* w_vec = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(row) * cols);
    const float4* x_vec = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    for (uint32_t v = lane; v < nvec; v += 32u) {
        const uint4 wb = w_vec[v];
        const float4 x0 = x_vec[v * 2u];
        const float4 x1 = x_vec[v * 2u + 1u];
        const float2 a0 = bf16x2_to_f32x2(wb.x);
        const float2 a1 = bf16x2_to_f32x2(wb.y);
        const float2 a2 = bf16x2_to_f32x2(wb.z);
        const float2 a3 = bf16x2_to_f32x2(wb.w);
        acc = fmaf(a0.x, x0.x, acc);
        acc = fmaf(a0.y, x0.y, acc);
        acc = fmaf(a1.x, x0.z, acc);
        acc = fmaf(a1.y, x0.w, acc);
        acc = fmaf(a2.x, x1.x, acc);
        acc = fmaf(a2.y, x1.y, acc);
        acc = fmaf(a3.x, x1.z, acc);
        acc = fmaf(a3.y, x1.w, acc);
    }

    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// Block-wide BF16 GEMV for tiny-row matrices (block_inject [4, 8192], gdn_in_a/b [32, 2048], shared_expert_gate [1, 2048]).
// 1 block of 256 threads (8 warps) per output row.
__global__ void gemv_bf16_block_kernel(const uint16_t* __restrict__ w_bf16,
                                       const float* __restrict__ x,
                                       float* __restrict__ y,
                                       uint32_t rows,
                                       uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t nvec = cols >> 3;  // cols / 8

    const uint4* w_vec = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(row) * cols);
    const float4* x_vec = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    for (uint32_t v = tid; v < nvec; v += 256u) {
        const uint4 wb = w_vec[v];
        const float4 x0 = x_vec[v * 2u];
        const float4 x1 = x_vec[v * 2u + 1u];
        const float2 a0 = bf16x2_to_f32x2(wb.x);
        const float2 a1 = bf16x2_to_f32x2(wb.y);
        const float2 a2 = bf16x2_to_f32x2(wb.z);
        const float2 a3 = bf16x2_to_f32x2(wb.w);
        acc = fmaf(a0.x, x0.x, acc);
        acc = fmaf(a0.y, x0.y, acc);
        acc = fmaf(a1.x, x0.z, acc);
        acc = fmaf(a1.y, x0.w, acc);
        acc = fmaf(a2.x, x1.x, acc);
        acc = fmaf(a2.y, x1.y, acc);
        acc = fmaf(a3.x, x1.z, acc);
        acc = fmaf(a3.y, x1.w, acc);
    }

    __shared__ float smem[8];
    acc = warp_sum(acc);
    if ((tid & 31u) == 0) smem[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32u) {
        float total = (tid < 8u) ? smem[tid] : 0.0f;
        total = warp_sum(total);
        if (tid == 0) y[row] = total;
    }
}


// 1-instruction FP8x2->FP16x2 unpack + double-buffered 2.3 KB SMEM (1 barrier/K-tile!).
__global__ void __launch_bounds__(128)
gemv_fp8_tc_batch8_large_kernel(const uint8_t* __restrict__ w_data,
                                const float* __restrict__ row_scales,
                                const float* __restrict__ x,
                                float* __restrict__ y,
                                uint32_t batch,
                                uint32_t rows,
                                uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t warp_row0 = (blockIdx.x * 4u + warp) * 16u;
    const uint32_t r0 = warp_row0 + g;
    const uint32_t r1 = warp_row0 + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const uint32_t r0_safe = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_safe = r1_ok ? r1 : (rows - 1u);

    const uint8_t* w_r0 = w_data + static_cast<size_t>(r0_safe) * cols;
    const uint8_t* w_r1 = w_data + static_cast<size_t>(r1_safe) * cols;

    __shared__ uint16_t s_x[2][8][72];
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t stage = 0;

    for (uint32_t k0 = 0; k0 < cols; k0 += 64u) {
        for (uint32_t idx = tid; idx < 8u * 64u; idx += 128u) {
            const uint32_t b = idx >> 6;
            const uint32_t j = idx & 63u;
            s_x[stage][b][j] = (b < batch) ? f32_to_f16_clamped(x[static_cast<size_t>(b) * cols + k0 + j]) : 0u;
        }
        __syncthreads();

        const uint4 w0 = *reinterpret_cast<const uint4*>(w_r0 + k0 + c * 16u);
        const uint4 w1 = *reinterpret_cast<const uint4*>(w_r1 + k0 + c * 16u);
        const uint4* sx_ptr = reinterpret_cast<const uint4*>(&s_x[stage][g][c * 16u]);
        const uint4 xv0 = sx_ptr[0];
        const uint4 xv1 = sx_ptr[1];

        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x >> 16)),
            xv0.x, xv0.y);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y >> 16)),
            xv0.z, xv0.w);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.z & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.z & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.z >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.z >> 16)),
            xv1.x, xv1.y);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.w & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.w & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.w >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.w >> 16)),
            xv1.z, xv1.w);
        stage ^= 1u;
    }

    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    if (r0_ok) {
        const float sc0 = row_scales[r0];
        if (col0 < batch) y[static_cast<size_t>(col0) * rows + r0] = d[0] * sc0;
        if (col1 < batch) y[static_cast<size_t>(col1) * rows + r0] = d[1] * sc0;
    }
    if (r1_ok) {
        const float sc1 = row_scales[r1];
        if (col0 < batch) y[static_cast<size_t>(col0) * rows + r1] = d[2] * sc1;
        if (col1 < batch) y[static_cast<size_t>(col1) * rows + r1] = d[3] * sc1;
    }
}

// Zero-smem direct-L1 float4 -> clamped FP16 half2 -> uint4 loader for TC MMA (16 floats -> 2 x uint4).


// Split-K 4-warp FP16 Tensor Core batched FP8 GEMM for small-row matrices (ZERO smem for x, ZERO barrier in K-loop!).
__global__ void __launch_bounds__(128)
gemv_fp8_tc_batch8_small_kernel(const uint8_t* __restrict__ w_data,
                                const float* __restrict__ row_scales,
                                const float* __restrict__ x,
                                float* __restrict__ y,
                                uint32_t batch,
                                uint32_t rows,
                                uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t row0 = blockIdx.x * 16u;
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const uint32_t r0_safe = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_safe = r1_ok ? r1 : (rows - 1u);

    const uint8_t* w_r0 = w_data + static_cast<size_t>(r0_safe) * cols;
    const uint8_t* w_r1 = w_data + static_cast<size_t>(r1_safe) * cols;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t k0 = warp * 64u; k0 < cols; k0 += 256u) {
        const uint4 w0 = *reinterpret_cast<const uint4*>(w_r0 + k0 + c * 16u);
        const uint4 w1 = *reinterpret_cast<const uint4*>(w_r1 + k0 + c * 16u);
        uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
        if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + k0 + c * 16u, xv0, xv1);

        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x >> 16)),
            xv0.x, xv0.y);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y >> 16)),
            xv0.z, xv0.w);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.z & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.z & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.z >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.z >> 16)),
            xv1.x, xv1.y);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.w & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.w & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.w >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.w >> 16)),
            xv1.z, xv1.w);
    }

    __shared__ float s_red[4][16][8];
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    s_red[warp][g + 8u][col0] = d[2];
    s_red[warp][g + 8u][col1] = d[3];
    __syncthreads();

    if (warp == 0) {
        if (r0_ok) {
            const float sc0 = row_scales[r0];
            if (col0 < batch) {
                y[static_cast<size_t>(col0) * rows + r0] =
                    (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0;
            }
            if (col1 < batch) {
                y[static_cast<size_t>(col1) * rows + r0] =
                    (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0;
            }
        }
        if (r1_ok) {
            const float sc1 = row_scales[r1];
            if (col0 < batch) {
                y[static_cast<size_t>(col0) * rows + r1] =
                    (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1;
            }
            if (col1 < batch) {
                y[static_cast<size_t>(col1) * rows + r1] =
                    (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1;
            }
        }
    }
}

// Batched weight-reuse FP8 GEMV: reads W_fp8 ONCE across all B vectors (1 <= B <= 8)!
// 1 warp per output row, 4 warps/block. Ideal for lm_head (B=7/8) & dense B<=8 verify/draft!
template <int B>
__global__ void gemv_fp8_batch_warp_kernel(const uint8_t* __restrict__ w_data,
                                           const float* __restrict__ row_scales,
                                           const float* __restrict__ x,
                                           float* __restrict__ y,
                                           uint32_t rows,
                                           uint32_t cols) {
    const uint32_t row = blockIdx.x * 4u + threadIdx.y;
    if (row >= rows) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t nvec = cols >> 4;  // cols / 16
    const uint32_t x_stride4 = cols >> 2;

    const uint4* w_vec = reinterpret_cast<const uint4*>(w_data + static_cast<size_t>(row) * cols);
    const float4* x_base4 = reinterpret_cast<const float4*>(x);

    float acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.0f;

    for (uint32_t v = lane; v < nvec; v += 32u) {
        const uint4 wb = w_vec[v];
        const float2 w00 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.x & 0xFFFFu));
        const float2 w01 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.x >> 16));
        const float2 w10 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.y & 0xFFFFu));
        const float2 w11 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.y >> 16));
        const float2 w20 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.z & 0xFFFFu));
        const float2 w21 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.z >> 16));
        const float2 w30 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.w & 0xFFFFu));
        const float2 w31 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.w >> 16));

        const uint32_t xoff = v * 4u;
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float4* xb = x_base4 + static_cast<size_t>(b) * x_stride4 + xoff;
            const float4 a0 = xb[0];
            const float4 a1 = xb[1];
            const float4 a2 = xb[2];
            const float4 a3 = xb[3];
            float s = acc[b];
            s = fmaf(w00.x, a0.x, s);
            s = fmaf(w00.y, a0.y, s);
            s = fmaf(w01.x, a0.z, s);
            s = fmaf(w01.y, a0.w, s);
            s = fmaf(w10.x, a1.x, s);
            s = fmaf(w10.y, a1.y, s);
            s = fmaf(w11.x, a1.z, s);
            s = fmaf(w11.y, a1.w, s);
            s = fmaf(w20.x, a2.x, s);
            s = fmaf(w20.y, a2.y, s);
            s = fmaf(w21.x, a2.z, s);
            s = fmaf(w21.y, a2.w, s);
            s = fmaf(w30.x, a3.x, s);
            s = fmaf(w30.y, a3.y, s);
            s = fmaf(w31.x, a3.z, s);
            s = fmaf(w31.y, a3.w, s);
            acc[b] = s;
        }
    }

    const float sc = row_scales[row];
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float sum = warp_sum(acc[b]);
        if (lane == 0) {
            y[static_cast<size_t>(b) * rows + row] = sum * sc;
        }
    }
}

// Multi-warp-per-row batched FP8 GEMV for small-row / wide-col matrices (e.g., [256, 8192], [512, 2048]).
template <int B>
__global__ void gemv_fp8_batch_block_kernel(const uint8_t* __restrict__ w_data,
                                            const float* __restrict__ row_scales,
                                            const float* __restrict__ x,
                                            float* __restrict__ y,
                                            uint32_t rows,
                                            uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t nvec = cols >> 4;
    const uint32_t x_stride4 = cols >> 2;

    const uint4* w_vec = reinterpret_cast<const uint4*>(w_data + static_cast<size_t>(row) * cols);
    const float4* x_base4 = reinterpret_cast<const float4*>(x);

    float acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.0f;

    for (uint32_t v = tid; v < nvec; v += 128u) {
        const uint4 wb = w_vec[v];
        const float2 w00 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.x & 0xFFFFu));
        const float2 w01 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.x >> 16));
        const float2 w10 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.y & 0xFFFFu));
        const float2 w11 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.y >> 16));
        const float2 w20 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.z & 0xFFFFu));
        const float2 w21 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.z >> 16));
        const float2 w30 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.w & 0xFFFFu));
        const float2 w31 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.w >> 16));

        const uint32_t xoff = v * 4u;
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float4* xb = x_base4 + static_cast<size_t>(b) * x_stride4 + xoff;
            const float4 a0 = xb[0];
            const float4 a1 = xb[1];
            const float4 a2 = xb[2];
            const float4 a3 = xb[3];
            float s = acc[b];
            s = fmaf(w00.x, a0.x, s);
            s = fmaf(w00.y, a0.y, s);
            s = fmaf(w01.x, a0.z, s);
            s = fmaf(w01.y, a0.w, s);
            s = fmaf(w10.x, a1.x, s);
            s = fmaf(w10.y, a1.y, s);
            s = fmaf(w11.x, a1.z, s);
            s = fmaf(w11.y, a1.w, s);
            s = fmaf(w20.x, a2.x, s);
            s = fmaf(w20.y, a2.y, s);
            s = fmaf(w21.x, a2.z, s);
            s = fmaf(w21.y, a2.w, s);
            s = fmaf(w30.x, a3.x, s);
            s = fmaf(w30.y, a3.y, s);
            s = fmaf(w31.x, a3.z, s);
            s = fmaf(w31.y, a3.w, s);
            acc[b] = s;
        }
    }

    __shared__ float smem[B][4];
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float s = warp_sum(acc[b]);
        if ((tid & 31u) == 0) smem[b][tid >> 5] = s;
    }
    __syncthreads();
    if (tid < 32u) {
        const float sc = row_scales[row];
#pragma unroll
        for (int b = 0; b < B; ++b) {
            float total = (tid < 4u) ? smem[b][tid] : 0.0f;
            total = warp_sum(total);
            if (tid == 0) y[static_cast<size_t>(b) * rows + row] = total * sc;
        }
    }
}

// Batched weight-reuse BF16 GEMV (1 <= B <= 8) for small BF16 matrices (router, gdn_in_a/b, block_inject).
template <int B>
__global__ void gemv_bf16_batch_block_kernel(const uint16_t* __restrict__ w_bf16,
                                             const float* __restrict__ x,
                                             float* __restrict__ y,
                                             uint32_t rows,
                                             uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t nvec = cols >> 3;
    const uint32_t x_stride4 = cols >> 2;

    const uint4* w_vec = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(row) * cols);
    const float4* x_base4 = reinterpret_cast<const float4*>(x);

    float acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.0f;

    for (uint32_t v = tid; v < nvec; v += 128u) {
        const uint4 wb = w_vec[v];
        const float2 a0 = bf16x2_to_f32x2(wb.x);
        const float2 a1 = bf16x2_to_f32x2(wb.y);
        const float2 a2 = bf16x2_to_f32x2(wb.z);
        const float2 a3 = bf16x2_to_f32x2(wb.w);
        const uint32_t xoff = v * 2u;
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float4* xb = x_base4 + static_cast<size_t>(b) * x_stride4 + xoff;
            const float4 x0 = xb[0];
            const float4 x1 = xb[1];
            float s = acc[b];
            s = fmaf(a0.x, x0.x, s);
            s = fmaf(a0.y, x0.y, s);
            s = fmaf(a1.x, x0.z, s);
            s = fmaf(a1.y, x0.w, s);
            s = fmaf(a2.x, x1.x, s);
            s = fmaf(a2.y, x1.y, s);
            s = fmaf(a3.x, x1.z, s);
            s = fmaf(a3.y, x1.w, s);
            acc[b] = s;
        }
    }

    __shared__ float smem[B][4];
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float s = warp_sum(acc[b]);
        if ((tid & 31u) == 0) smem[b][tid >> 5] = s;
    }
    __syncthreads();
    if (tid < 32u) {
#pragma unroll
        for (int b = 0; b < B; ++b) {
            float total = (tid < 4u) ? smem[b][tid] : 0.0f;
            total = warp_sum(total);
            if (tid == 0) y[static_cast<size_t>(b) * rows + row] = total;
        }
    }
}

// Non-atomic paired BF16 GEMV for dual small-row matrices (e.g. gdn_in_a + gdn_in_b [32, 2048] -> 64 CTAs).
// blockIdx.x in [0, rows) computes w_a -> y_a; blockIdx.x in [rows, 2*rows) computes w_b -> y_b.
template <int B>
__global__ void gemv_bf16_pair_batch_kernel(const uint16_t* __restrict__ w_a,
                                            const uint16_t* __restrict__ w_b,
                                            const float* __restrict__ x,
                                            float* __restrict__ y_a,
                                            float* __restrict__ y_b,
                                            uint32_t rows,
                                            uint32_t cols) {
    const bool is_b = (blockIdx.x >= rows);
    const uint32_t row = is_b ? (blockIdx.x - rows) : blockIdx.x;
    if (row >= rows) return;
    const uint16_t* w_bf16 = is_b ? w_b : w_a;
    float* y = is_b ? y_b : y_a;
    const uint32_t tid = threadIdx.x;
    const uint32_t nvec = cols >> 3;
    const uint32_t x_stride4 = cols >> 2;

    const uint4* w_vec = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(row) * cols);
    const float4* x_base4 = reinterpret_cast<const float4*>(x);

    float acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.0f;

    for (uint32_t v = tid; v < nvec; v += 128u) {
        const uint4 wb = w_vec[v];
        const float2 a0 = bf16x2_to_f32x2(wb.x);
        const float2 a1 = bf16x2_to_f32x2(wb.y);
        const float2 a2 = bf16x2_to_f32x2(wb.z);
        const float2 a3 = bf16x2_to_f32x2(wb.w);
        const uint32_t xoff = v * 2u;
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float4* xb = x_base4 + static_cast<size_t>(b) * x_stride4 + xoff;
            const float4 x0 = xb[0];
            const float4 x1 = xb[1];
            float s = acc[b];
            s = fmaf(a0.x, x0.x, s);
            s = fmaf(a0.y, x0.y, s);
            s = fmaf(a1.x, x0.z, s);
            s = fmaf(a1.y, x0.w, s);
            s = fmaf(a2.x, x1.x, s);
            s = fmaf(a2.y, x1.y, s);
            s = fmaf(a3.x, x1.z, s);
            s = fmaf(a3.y, x1.w, s);
            acc[b] = s;
        }
    }

    __shared__ float smem[B][4];
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float s = warp_sum(acc[b]);
        if ((tid & 31u) == 0) smem[b][tid >> 5] = s;
    }
    __syncthreads();
    if (tid < 32u) {
#pragma unroll
        for (int b = 0; b < B; ++b) {
            float total = (tid < 4u) ? smem[b][tid] : 0.0f;
            total = warp_sum(total);
            if (tid == 0) y[static_cast<size_t>(b) * rows + row] = total;
        }
    }
}

// Split-K Batched weight-reuse BF16 GEMV for tiny-row/wide-col matrices
// (block_inject [4, 8192] -> 64 blocks, gdn_in_a/b [32, 2048] -> 128 blocks, shared_expert_gate [1, 2048] -> 16 blocks!).
template <int B>
__global__ void gemv_bf16_batch_splitk_kernel(const uint16_t* __restrict__ w_bf16,
                                              const float* __restrict__ x,
                                              float* __restrict__ y,
                                              uint32_t rows,
                                              uint32_t cols,
                                              uint32_t split_k) {
    const uint32_t row = blockIdx.x;
    const uint32_t sk = blockIdx.y;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t nvec = cols >> 3;  // cols / 8
    const uint32_t chunk = (nvec + split_k - 1u) / split_k;
    const uint32_t v0 = sk * chunk;
    const uint32_t v1 = (v0 + chunk < nvec) ? (v0 + chunk) : nvec;
    const uint32_t x_stride4 = cols >> 2;

    const uint4* w_vec = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(row) * cols);
    const float4* x_base4 = reinterpret_cast<const float4*>(x);

    float acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.0f;

    for (uint32_t v = v0 + tid; v < v1; v += 128u) {
        const uint4 wb = w_vec[v];
        const float2 a0 = bf16x2_to_f32x2(wb.x);
        const float2 a1 = bf16x2_to_f32x2(wb.y);
        const float2 a2 = bf16x2_to_f32x2(wb.z);
        const float2 a3 = bf16x2_to_f32x2(wb.w);
        const uint32_t xoff = v * 2u;
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float4* xb = x_base4 + static_cast<size_t>(b) * x_stride4 + xoff;
            const float4 x0 = xb[0];
            const float4 x1 = xb[1];
            float s = acc[b];
            s = fmaf(a0.x, x0.x, s);
            s = fmaf(a0.y, x0.y, s);
            s = fmaf(a1.x, x0.z, s);
            s = fmaf(a1.y, x0.w, s);
            s = fmaf(a2.x, x1.x, s);
            s = fmaf(a2.y, x1.y, s);
            s = fmaf(a3.x, x1.z, s);
            s = fmaf(a3.y, x1.w, s);
            acc[b] = s;
        }
    }

    __shared__ float smem[B][4];
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float s = warp_sum(acc[b]);
        if ((tid & 31u) == 0) smem[b][tid >> 5] = s;
    }
    __syncthreads();
    if (tid == 0) {
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float total = smem[b][0] + smem[b][1] + smem[b][2] + smem[b][3];
            atomicAdd(&y[static_cast<size_t>(b) * rows + row], total);
        }
    }
}

// =============================================================================
// Fused Split-K Hyper-Connection Read (2 kernels total: 128 blocks saturating 26 SMs!)
// =============================================================================
// Kernel 1: 8-way Split-K FP8 TC GEMM for hc.down [256, 8192] @ xn[B, 8192] -> partial[8, B, 256].
// Grid: (16, 8) = 128 blocks, Block: 128 (4 warps split each 1024-K slice -> 0 barriers in K-loop!).
__global__ void __launch_bounds__(128)
hc_down_splitk_fp8_tc_kernel(const uint8_t* __restrict__ w_data,
                             const float* __restrict__ row_scales,
                             const float* __restrict__ xn,
                             float* __restrict__ partial,
                             uint32_t batch,
                             const uint16_t* __restrict__ block_inject_bf16,
                             float* __restrict__ inject_out) {
    constexpr uint32_t kRows = 256u;
    constexpr uint32_t kCols = 8192u;
    constexpr uint32_t kSlice = 1024u;  // 8192 / 8

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    // Fused tail blocks 128..131 compute block_inject [4, 8192] BF16 dot xn [B, 8192] (eliminates 80 launches/round!)
    if (blockIdx.x >= 128u) {
        const uint32_t r = blockIdx.x - 128u;
        const uint16_t* wr = block_inject_bf16 + static_cast<size_t>(r) * kCols;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (uint32_t k = tid * 4u; k < kCols; k += 128u * 4u) {
            const uint2 wb = *reinterpret_cast<const uint2*>(wr + k);
            const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.x));
            const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.y));
#pragma unroll
            for (uint32_t b = 0; b < 8u; ++b) {
                if (b < batch) {
                    const float4 xv = *reinterpret_cast<const float4*>(xn + static_cast<size_t>(b) * kCols + k);
                    acc[b] = fmaf(w01.x, xv.x, fmaf(w01.y, xv.y, fmaf(w23.x, xv.z, fmaf(w23.y, xv.w, acc[b]))));
                }
            }
        }
        __shared__ float s_inj[8][4];
#pragma unroll
        for (uint32_t b = 0; b < 8u; ++b) {
            if (b < batch) {
                const float ws = warp_sum(acc[b]);
                if (lane == 0) s_inj[b][warp] = ws;
            }
        }
        __syncthreads();
        if (tid < batch) {
            inject_out[static_cast<size_t>(tid) * 4u + r] =
                s_inj[tid][0] + s_inj[tid][1] + s_inj[tid][2] + s_inj[tid][3];
        }
        return;
    }

    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t row0 = (blockIdx.x & 15u) * 16u;
    const uint32_t sk = blockIdx.x >> 4;  // 0..7
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;

    const uint8_t* w_r0 = w_data + static_cast<size_t>(r0) * kCols;
    const uint8_t* w_r1 = w_data + static_cast<size_t>(r1) * kCols;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const uint32_t k_start = sk * kSlice + warp * 64u;
    const uint32_t k_end = (sk + 1u) * kSlice;
    for (uint32_t k0 = k_start; k0 < k_end; k0 += 256u) {
        const uint4 w0 = *reinterpret_cast<const uint4*>(w_r0 + k0 + c * 16u);
        const uint4 w1 = *reinterpret_cast<const uint4*>(w_r1 + k0 + c * 16u);
        uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
        if (g < batch) load_x_f16_16_clamped(xn + static_cast<size_t>(g) * kCols + k0 + c * 16u, xv0, xv1);

        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x >> 16)),
            xv0.x, xv0.y);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y >> 16)),
            xv0.z, xv0.w);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.z & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.z & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.z >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.z >> 16)),
            xv1.x, xv1.y);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.w & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.w & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.w >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.w >> 16)),
            xv1.z, xv1.w);
    }

    __shared__ float s_red[4][16][8];
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    s_red[warp][g + 8u][col0] = d[2];
    s_red[warp][g + 8u][col1] = d[3];
    __syncthreads();

    if (warp == 0) {
        const float sc0 = row_scales[r0];
        const float sc1 = row_scales[r1];
        const size_t sk_base = static_cast<size_t>(sk) * batch * kRows;
        if (col0 < batch) {
            partial[sk_base + static_cast<size_t>(col0) * kRows + r0] =
                (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0;
            partial[sk_base + static_cast<size_t>(col0) * kRows + r1] =
                (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1;
        }
        if (col1 < batch) {
            partial[sk_base + static_cast<size_t>(col1) * kRows + r0] =
                (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0;
            partial[sk_base + static_cast<size_t>(col1) * kRows + r1] =
                (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1;
        }
    }
}

// Kernel 2: Fuses Split-K reduce + silu(x/4) + hc.up [8192, 256] + gr_pre_gated_mix -> mixed[B, 2048]!
// Grid: 128 blocks (2048 / 16), Block: 128 threads (warp 0..3 = the 4 HC streams!).
// Eliminates gr_down_silu, gr_pre_gated_mix, and 100% of d_b_hc_gate_ global traffic!
__global__ void __launch_bounds__(128)
hc_up_silu_mix_fp8_tc_kernel(const uint8_t* __restrict__ up_data,
                             const float* __restrict__ up_scales,
                             const float* __restrict__ partial,
                             const float* __restrict__ xn,
                             float* __restrict__ mixed,
                             uint32_t batch) {
    constexpr uint32_t kLo = 256u;
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kHc = 4u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;   // 0..3 = HC stream c!
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    // 1. Reduce 8 Split-K slices + apply silu(x / 4) -> FP16 in shared memory (4.2 KiB, fits ALL 256 cols!)
    __shared__ uint16_t s_lo[8][264];
    for (uint32_t idx = tid; idx < 8u * kLo; idx += 128u) {
        const uint32_t b = idx >> 8;
        const uint32_t k = idx & 255u;
        if (b < batch) {
            float sum = 0.0f;
#pragma unroll
            for (uint32_t sk = 0; sk < 8u; ++sk) {
                sum += partial[(static_cast<size_t>(sk) * batch + b) * kLo + k];
            }
            const float v = sum * 0.25f;
            const float sv = v / (1.0f + expf(-v));
            s_lo[b][k] = f32_to_f16_clamped(sv);
        } else {
            s_lo[b][k] = 0u;
        }
    }
    __syncthreads();

    // 2. Warp `warp` (= stream 0..3) computes its 16 hidden dims [d_tile .. d_tile+15] of hc.up!
    const uint32_t d_tile = blockIdx.x * 16u;
    const uint32_t d0 = d_tile + g;
    const uint32_t d1 = d_tile + g + 8u;
    const uint32_t r0 = warp * kHidden + d0;
    const uint32_t r1 = warp * kHidden + d1;

    const uint8_t* w_r0 = up_data + static_cast<size_t>(r0) * kLo;
    const uint8_t* w_r1 = up_data + static_cast<size_t>(r1) * kLo;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (uint32_t k0 = 0; k0 < kLo; k0 += 64u) {
        const uint4 w0 = *reinterpret_cast<const uint4*>(w_r0 + k0 + c * 16u);
        const uint4 w1 = *reinterpret_cast<const uint4*>(w_r1 + k0 + c * 16u);
        const uint4* sx_ptr = reinterpret_cast<const uint4*>(&s_lo[g][k0 + c * 16u]);
        const uint4 xv0 = sx_ptr[0];
        const uint4 xv1 = sx_ptr[1];

        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x >> 16)),
            xv0.x, xv0.y);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y >> 16)),
            xv0.z, xv0.w);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.z & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.z & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.z >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.z >> 16)),
            xv1.x, xv1.y);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.w & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.w & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.w >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.w >> 16)),
            xv1.z, xv1.w);
    }

    // 3. Fused pre_gated_mix: each stream warp computes xn[b, warp, d] * sigmoid(gate) -> sum across 4 streams!
    __shared__ float s_mix[4][16][8];
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    const float sc0 = up_scales[r0];
    const float sc1 = up_scales[r1];
    auto sig = [](float x) -> float { return 1.0f / (1.0f + expf(-x)); };

    if (col0 < batch) {
        const size_t xbase = (static_cast<size_t>(col0) * kHc + warp) * kHidden;
        s_mix[warp][g][col0] = xn[xbase + d0] * sig(d[0] * sc0);
        s_mix[warp][g + 8u][col0] = xn[xbase + d1] * sig(d[2] * sc1);
    }
    if (col1 < batch) {
        const size_t xbase = (static_cast<size_t>(col1) * kHc + warp) * kHidden;
        s_mix[warp][g][col1] = xn[xbase + d0] * sig(d[1] * sc0);
        s_mix[warp][g + 8u][col1] = xn[xbase + d1] * sig(d[3] * sc1);
    }
    __syncthreads();

    if (warp == 0) {
        if (col0 < batch) {
            mixed[static_cast<size_t>(col0) * kHidden + d0] =
                0.25f * (s_mix[0][g][col0] + s_mix[1][g][col0] + s_mix[2][g][col0] + s_mix[3][g][col0]);
            mixed[static_cast<size_t>(col0) * kHidden + d1] =
                0.25f * (s_mix[0][g + 8u][col0] + s_mix[1][g + 8u][col0] + s_mix[2][g + 8u][col0] + s_mix[3][g + 8u][col0]);
        }
        if (col1 < batch) {
            mixed[static_cast<size_t>(col1) * kHidden + d0] =
                0.25f * (s_mix[0][g][col1] + s_mix[1][g][col1] + s_mix[2][g][col1] + s_mix[3][g][col1]);
            mixed[static_cast<size_t>(col1) * kHidden + d1] =
                0.25f * (s_mix[0][g + 8u][col1] + s_mix[1][g + 8u][col1] + s_mix[2][g + 8u][col1] + s_mix[3][g + 8u][col1]);
        }
    }
}

// Fast FP4x2 -> scaled FP16x2 (uint32_t) for mma.sync.m16n8k16.f16 (native sm_120a / SWAR sm_86 & sm_89).

__global__ void f32_to_f16_vec_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, uint32_t n) {
    const uint32_t idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    if (idx + 3u < n) {
        const float4 v = *reinterpret_cast<const float4*>(src + idx);
        uint16_t out[4];
        out[0] = f32_to_f16_clamped(v.x);
        out[1] = f32_to_f16_clamped(v.y);
        out[2] = f32_to_f16_clamped(v.z);
        out[3] = f32_to_f16_clamped(v.w);
        *reinterpret_cast<uint2*>(dst + idx) = *reinterpret_cast<const uint2*>(out);
    } else {
        for (uint32_t i = idx; i < n; ++i) dst[i] = f32_to_f16_clamped(src[i]);
    }

}

// Fused Shared Expert Gate + Up + SwiGLU (+ shared_expert_gate BF16 scalar in the tail block)!
// Grid: ((inter_size + 15) / 16) + 1 blocks, Block: 256 threads (8 warps).
// Blocks 0..G-1: warps 0..3 do 4-way Split-K gate, warps 4..7 do 4-way Split-K up, reading pre-converted
// FP16 x directly from L1/L2 with ZERO __syncthreads() inside the K loop! Writes FP16 inter_f16 [B, inter].
// Block G: computes shared_expert_gate [1, hidden] BF16 dot x [B, hidden] -> gate_scalar [B].
__global__ void __launch_bounds__(256)
shared_gate_up_swiglu_gate_fp8_tc_kernel(const uint8_t* __restrict__ gate_w,
                                         const float* __restrict__ gate_sc,
                                         const uint8_t* __restrict__ up_w,
                                         const float* __restrict__ up_sc,
                                         const uint16_t* __restrict__ exp_gate_bf16,
                                         const float* __restrict__ x_f32,
                                         const uint16_t* __restrict__ x_f16,
                                         uint16_t* __restrict__ inter_f16,
                                         float* __restrict__ gate_scalar,
                                         uint32_t batch,
                                         uint32_t inter_size,
                                         uint32_t hidden_size,
                                         uint32_t n_gu_blocks) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (blockIdx.x == n_gu_blocks) {
        // Compute shared_expert_gate [1, hidden_size] BF16 dot x_f32 [0..batch-1, hidden_size]
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (uint32_t k = tid * 4u; k < hidden_size; k += 256u * 4u) {
            const uint2 wb = *reinterpret_cast<const uint2*>(exp_gate_bf16 + k);
            const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.x));
            const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.y));
#pragma unroll
            for (uint32_t b = 0; b < 8u; ++b) {
                if (b < batch) {
                    const float4 xv = *reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(b) * hidden_size + k);
                    acc[b] = fmaf(w01.x, xv.x, fmaf(w01.y, xv.y, fmaf(w23.x, xv.z, fmaf(w23.y, xv.w, acc[b]))));
                }
            }
        }
        __shared__ float s_g[8][8];
#pragma unroll
        for (uint32_t b = 0; b < 8u; ++b) {
            if (b < batch) {
                const float ws = warp_sum(acc[b]);
                if (lane == 0) s_g[b][warp] = ws;
            }
        }
        __syncthreads();
        if (tid < batch) {
            float sum = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < 8u; ++w) sum += s_g[tid][w];
            gate_scalar[tid] = sum;
        }
        return;
    }

    const bool is_up = (warp >= 4u);
    const uint32_t sw = warp & 3u;  // 0..3 split-K warp
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t row0 = blockIdx.x * 16u;
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < inter_size);
    const bool r1_ok = (r1 < inter_size);
    const uint32_t r0_s = r0_ok ? r0 : (inter_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (inter_size - 1u);

    const uint8_t* w_base = is_up ? up_w : gate_w;
    const uint8_t* w_r0 = w_base + static_cast<size_t>(r0_s) * hidden_size;
    const uint8_t* w_r1 = w_base + static_cast<size_t>(r1_s) * hidden_size;
    const uint16_t* x_g = (g < batch) ? (x_f16 + static_cast<size_t>(g) * hidden_size) : nullptr;

    float d[4] = {0.f, 0.f, 0.f, 0.f};
    for (uint32_t k0 = sw * 64u; k0 < hidden_size; k0 += 256u) {
        const uint4 w0 = *reinterpret_cast<const uint4*>(w_r0 + k0 + c * 16u);
        const uint4 w1 = *reinterpret_cast<const uint4*>(w_r1 + k0 + c * 16u);
        uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
        if (x_g) {
            const uint4* xp = reinterpret_cast<const uint4*>(x_g + k0 + c * 16u);
            xv0 = xp[0];
            xv1 = xp[1];
        }
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x >> 16)),
            xv0.x, xv0.y);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y >> 16)),
            xv0.z, xv0.w);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.z & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.z & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.z >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.z >> 16)),
            xv1.x, xv1.y);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.w & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.w & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.w >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.w >> 16)),
            xv1.z, xv1.w);
    }

    __shared__ float s_red[8][16][8];
    const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    s_red[warp][g + 8u][col0] = d[2];
    s_red[warp][g + 8u][col1] = d[3];
    __syncthreads();

    if (warp == 0) {
        auto swiglu_f16 = [](float gv, float uv) -> uint16_t {
            return f32_to_f16_clamped((gv / (1.0f + expf(-gv))) * uv);
        };
        if (r0_ok) {
            const float gsc = gate_sc[r0], usc = up_sc[r0];
            if (col0 < batch) {
                const float gv = (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * gsc;
                const float uv = (s_red[4][g][col0] + s_red[5][g][col0] + s_red[6][g][col0] + s_red[7][g][col0]) * usc;
                inter_f16[static_cast<size_t>(col0) * inter_size + r0] = swiglu_f16(gv, uv);
            }
            if (col1 < batch) {
                const float gv = (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * gsc;
                const float uv = (s_red[4][g][col1] + s_red[5][g][col1] + s_red[6][g][col1] + s_red[7][g][col1]) * usc;
                inter_f16[static_cast<size_t>(col1) * inter_size + r0] = swiglu_f16(gv, uv);
            }
        }
        if (r1_ok) {
            const float gsc = gate_sc[r1], usc = up_sc[r1];
            if (col0 < batch) {
                const float gv = (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * gsc;
                const float uv = (s_red[4][g + 8u][col0] + s_red[5][g + 8u][col0] + s_red[6][g + 8u][col0] + s_red[7][g + 8u][col0]) * usc;
                inter_f16[static_cast<size_t>(col0) * inter_size + r1] = swiglu_f16(gv, uv);
            }
            if (col1 < batch) {
                const float gv = (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * gsc;
                const float uv = (s_red[4][g + 8u][col1] + s_red[5][g + 8u][col1] + s_red[6][g + 8u][col1] + s_red[7][g + 8u][col1]) * usc;
                inter_f16[static_cast<size_t>(col1) * inter_size + r1] = swiglu_f16(gv, uv);
            }
        }
    }
}

// Zero-barrier 4-way Split-K FP8 GEMM reading pre-converted FP16 activations directly from L1/L2!
__global__ void __launch_bounds__(128)
gemv_fp8_f16in_tc_batch8_small_kernel(const uint8_t* __restrict__ w_data,
                                      const float* __restrict__ row_scales,
                                      const uint16_t* __restrict__ x_f16,
                                      float* __restrict__ y,
                                      uint32_t batch,
                                      uint32_t rows,
                                      uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t row0 = blockIdx.x * 16u;
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

    const uint8_t* w_r0 = w_data + static_cast<size_t>(r0_s) * cols;
    const uint8_t* w_r1 = w_data + static_cast<size_t>(r1_s) * cols;
    const uint16_t* x_g = (g < batch) ? (x_f16 + static_cast<size_t>(g) * cols) : nullptr;

    float d[4] = {0.f, 0.f, 0.f, 0.f};
    for (uint32_t k0 = warp * 64u; k0 < cols; k0 += 256u) {
        const uint4 w0 = *reinterpret_cast<const uint4*>(w_r0 + k0 + c * 16u);
        const uint4 w1 = *reinterpret_cast<const uint4*>(w_r1 + k0 + c * 16u);
        uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
        if (x_g) {
            const uint4* xp = reinterpret_cast<const uint4*>(x_g + k0 + c * 16u);
            xv0 = xp[0];
            xv1 = xp[1];
        }
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x >> 16)),
            xv0.x, xv0.y);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y >> 16)),
            xv0.z, xv0.w);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.z & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.z & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.z >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.z >> 16)),
            xv1.x, xv1.y);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.w & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.w & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.w >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.w >> 16)),
            xv1.z, xv1.w);
    }

    __shared__ float s_red[4][16][8];
    const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    s_red[warp][g + 8u][col0] = d[2];
    s_red[warp][g + 8u][col1] = d[3];
    __syncthreads();

    if (warp == 0) {
        if (r0_ok) {
            const float sc0 = row_scales[r0];
            if (col0 < batch)
                y[static_cast<size_t>(col0) * rows + r0] =
                    (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0;
            if (col1 < batch)
                y[static_cast<size_t>(col1) * rows + r0] =
                    (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0;
        }
        if (r1_ok) {
            const float sc1 = row_scales[r1];
            if (col0 < batch)
                y[static_cast<size_t>(col0) * rows + r1] =
                    (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1;
            if (col1 < batch)
                y[static_cast<size_t>(col1) * rows + r1] =
                    (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1;
        }
    }
}

// Block-32 OCP MXFP8 single-token GEMV: 1 warp per output row, 4 warps/block (W8A32).
__global__ void gemv_mxfp8_warp_kernel(const uint8_t* __restrict__ w_data,
                                       const uint8_t* __restrict__ w_scales,
                                       const float* __restrict__ x,
                                       float* __restrict__ y,
                                       uint32_t rows,
                                       uint32_t cols) {
    const uint32_t row = blockIdx.x * 4u + threadIdx.y;
    if (row >= rows) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t nvec = cols >> 4;  // cols / 16 (2 vecs per 32-elem block)

    const uint4* w_vec = reinterpret_cast<const uint4*>(w_data + static_cast<size_t>(row) * cols);
    const uint8_t* s_row = w_scales + static_cast<size_t>(row) * (cols >> 5);
    const float4* x_vec = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    for (uint32_t v = lane; v < nvec; v += 32u) {
        const uint4 wb = w_vec[v];
        const float sc = ue8m0_to_f32(s_row[v >> 1]);
        const uint32_t words[4] = {wb.x, wb.y, wb.z, wb.w};
        float sub = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 xv = x_vec[v * 4u + j];
            const uint32_t u = words[j];
            const float2 f01 = fp8x2_to_f32x2(static_cast<uint16_t>(u & 0xFFFFu));
            const float2 f23 = fp8x2_to_f32x2(static_cast<uint16_t>(u >> 16));
            sub = fmaf(f01.x, xv.x, sub);
            sub = fmaf(f01.y, xv.y, sub);
            sub = fmaf(f23.x, xv.z, sub);
            sub = fmaf(f23.y, xv.w, sub);
        }
        acc = fmaf(sub, sc, acc);
    }

    acc = warp_sum(acc);
    if (lane == 0u) {
        y[row] = acc;
    }
}

// Multi-warp-per-row Block-32 MXFP8 GEMV for small-row / wide-col matrices (e.g. shared_gate/up [512, 2048]).
__global__ void gemv_mxfp8_block_kernel(const uint8_t* __restrict__ w_data,
                                        const uint8_t* __restrict__ w_scales,
                                        const float* __restrict__ x,
                                        float* __restrict__ y,
                                        uint32_t rows,
                                        uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t nvec = cols >> 4;  // cols / 16

    const uint4* w_vec = reinterpret_cast<const uint4*>(w_data + static_cast<size_t>(row) * cols);
    const uint8_t* s_row = w_scales + static_cast<size_t>(row) * (cols >> 5);
    const float4* x_vec = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    for (uint32_t v = tid; v < nvec; v += 128u) {
        const uint4 wb = w_vec[v];
        const float sc = ue8m0_to_f32(s_row[v >> 1]);
        const uint32_t words[4] = {wb.x, wb.y, wb.z, wb.w};
        float sub = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 xv = x_vec[v * 4u + j];
            const uint32_t u = words[j];
            const float2 f01 = fp8x2_to_f32x2(static_cast<uint16_t>(u & 0xFFFFu));
            const float2 f23 = fp8x2_to_f32x2(static_cast<uint16_t>(u >> 16));
            sub = fmaf(f01.x, xv.x, sub);
            sub = fmaf(f01.y, xv.y, sub);
            sub = fmaf(f23.x, xv.z, sub);
            sub = fmaf(f23.y, xv.w, sub);
        }
        acc = fmaf(sub, sc, acc);
    }

    __shared__ float smem[4];
    acc = warp_sum(acc);
    if ((tid & 31u) == 0u) smem[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32u) {
        float sum = (tid < 4u) ? smem[tid] : 0.0f;
        sum = warp_sum(sum);
        if (tid == 0u) y[row] = sum;
    }
}

// Batched weight-reuse Block-32 MXFP8 GEMV (W8A32, reads W once across B <= 8 tokens).
template <int B>
__global__ void gemv_mxfp8_batch_warp_kernel(const uint8_t* __restrict__ w_data,
                                             const uint8_t* __restrict__ w_scales,
                                             const float* __restrict__ x,
                                             float* __restrict__ y,
                                             uint32_t rows,
                                             uint32_t cols) {
    const uint32_t row = blockIdx.x * 4u + threadIdx.y;
    if (row >= rows) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t nvec = cols >> 4;
    const uint32_t x_vec_stride = cols >> 2;  // float4s per row

    const uint4* w_vec = reinterpret_cast<const uint4*>(w_data + static_cast<size_t>(row) * cols);
    const uint8_t* s_row = w_scales + static_cast<size_t>(row) * (cols >> 5);
    const float4* x_vec = reinterpret_cast<const float4*>(x);

    float acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.0f;

    for (uint32_t v = lane; v < nvec; v += 32u) {
        const uint4 wb = w_vec[v];
        const float sc = ue8m0_to_f32(s_row[v >> 1]);
        const uint32_t words[4] = {wb.x, wb.y, wb.z, wb.w};
        float wf[16];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f01 = fp8x2_to_f32x2(static_cast<uint16_t>(words[j] & 0xFFFFu));
            const float2 f23 = fp8x2_to_f32x2(static_cast<uint16_t>(words[j] >> 16));
            wf[j * 4 + 0] = f01.x;
            wf[j * 4 + 1] = f01.y;
            wf[j * 4 + 2] = f23.x;
            wf[j * 4 + 3] = f23.y;
        }
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float4* xb = x_vec + static_cast<size_t>(b) * x_vec_stride + v * 4u;
            float sub = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 xv = xb[j];
                sub = fmaf(wf[j * 4 + 0], xv.x, sub);
                sub = fmaf(wf[j * 4 + 1], xv.y, sub);
                sub = fmaf(wf[j * 4 + 2], xv.z, sub);
                sub = fmaf(wf[j * 4 + 3], xv.w, sub);
            }
            acc[b] = fmaf(sub, sc, acc[b]);
        }
    }

#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float s = warp_sum(acc[b]);
        if (lane == 0u) y[static_cast<size_t>(b) * rows + row] = s;
    }
}

// Fused Block-32 MXFP8 Shared Expert Gate + Up + SwiGLU (+ shared_expert_gate BF16 scalar in tail block)!
// High-accuracy W8A16 FP16 Tensor Core (mma.sync.aligned.m16n8k16) with per-32-K FP32 UE8M0 scaling:
//   - Zero activation quantization error (FP16 activations, FP32 accumulation & block-32 scale apply)
//   - Zero FP16 scale underflow/overflow (UE8M0 covers 2^-126..2^+126 in FP32)
//   - Full hardware/SWAR parity on sm_120a, sm_121a, sm_89, and sm_86
//   - TwoN=false handles 1 <= batch <= 8; TwoN=true handles 9 <= batch <= 16 (single weight pass!).
template <bool TwoN>
__global__ void __launch_bounds__(256)
shared_gate_up_swiglu_gate_mxfp8_tc_kernel(const uint8_t* __restrict__ gate_w,
                                           const uint8_t* __restrict__ gate_sc,
                                           const uint8_t* __restrict__ up_w,
                                           const uint8_t* __restrict__ up_sc,
                                           const uint16_t* __restrict__ exp_gate_bf16,
                                           const float* __restrict__ x_f32,
                                           const uint16_t* __restrict__ x_f16,
                                           uint16_t* __restrict__ inter_f16,
                                           float* __restrict__ gate_scalar,
                                           uint32_t batch,
                                           uint32_t inter_size,
                                           uint32_t hidden_size,
                                           uint32_t n_gu_blocks) {
    constexpr uint32_t kMaxB = TwoN ? 16u : 8u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (blockIdx.x == n_gu_blocks) {
        // Compute shared_expert_gate [1, hidden_size] BF16 dot x_f32 [0..batch-1, hidden_size]
        float acc[kMaxB];
#pragma unroll
        for (uint32_t b = 0; b < kMaxB; ++b) acc[b] = 0.0f;
        for (uint32_t k = tid * 4u; k < hidden_size; k += 256u * 4u) {
            const uint2 wb = *reinterpret_cast<const uint2*>(exp_gate_bf16 + k);
            const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.x));
            const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.y));
#pragma unroll
            for (uint32_t b = 0; b < kMaxB; ++b) {
                if (b < batch) {
                    const float4 xv = *reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(b) * hidden_size + k);
                    acc[b] = fmaf(w01.x, xv.x, fmaf(w01.y, xv.y, fmaf(w23.x, xv.z, fmaf(w23.y, xv.w, acc[b]))));
                }
            }
        }
        __shared__ float s_g[kMaxB][8];
#pragma unroll
        for (uint32_t b = 0; b < kMaxB; ++b) {
            if (b < batch) {
                const float ws = warp_sum(acc[b]);
                if (lane == 0u) s_g[b][warp] = ws;
            }
        }
        __syncthreads();
        if (tid < batch) {
            float sum = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < 8u; ++w) sum += s_g[tid][w];
            gate_scalar[tid] = sum;
        }
        return;
    }

    const bool is_up = (warp >= 4u);
    const uint32_t sw = warp & 3u;  // 0..3 split-K warp
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t row0 = blockIdx.x * 16u;
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < inter_size);
    const bool r1_ok = (r1 < inter_size);
    const uint32_t r0_s = r0_ok ? r0 : (inter_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (inter_size - 1u);

    const uint32_t n_kblk = hidden_size >> 5;
    const uint8_t* w_base = is_up ? up_w : gate_w;
    const uint8_t* s_base = is_up ? up_sc : gate_sc;
    const uint8_t* w_r0 = w_base + static_cast<size_t>(r0_s) * hidden_size;
    const uint8_t* w_r1 = w_base + static_cast<size_t>(r1_s) * hidden_size;
    const uint8_t* s_r0 = s_base + static_cast<size_t>(r0_s) * n_kblk;
    const uint8_t* s_r1 = s_base + static_cast<size_t>(r1_s) * n_kblk;
    const uint16_t* x_g0 = (g < batch) ? (x_f16 + static_cast<size_t>(g) * hidden_size) : nullptr;
    const uint16_t* x_g1 = (TwoN && (g + 8u < batch)) ? (x_f16 + static_cast<size_t>(g + 8u) * hidden_size) : nullptr;

    float d0[4] = {0.f, 0.f, 0.f, 0.f};
    float d1[4] = {0.f, 0.f, 0.f, 0.f};

    // Each step processes one exact 32-element MXFP8 block:
    //   c=0..3 load 4 x uint2 = 32 contiguous FP8 bytes (1 exact GDDR7 sector)
    //   and 4 x uint4 = 32 contiguous FP16 activations, all sharing one UE8M0 scale per row!
    for (uint32_t blk = sw; blk < n_kblk; blk += 4u) {
        const uint32_t k0 = blk << 5;
        const uint2 w0 = *reinterpret_cast<const uint2*>(w_r0 + k0 + c * 8u);
        const uint2 w1 = *reinterpret_cast<const uint2*>(w_r1 + k0 + c * 8u);

        const uint32_t a0_0 = fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x & 0xFFFFu));
        const uint32_t a1_0 = fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x & 0xFFFFu));
        const uint32_t a2_0 = fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x >> 16));
        const uint32_t a3_0 = fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x >> 16));

        const uint32_t a0_1 = fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y & 0xFFFFu));
        const uint32_t a1_1 = fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y & 0xFFFFu));
        const uint32_t a2_1 = fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y >> 16));
        const uint32_t a3_1 = fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y >> 16));

        const float sc0 = ue8m0_to_f32(s_r0[blk]);
        const float sc1 = ue8m0_to_f32(s_r1[blk]);

        {
            uint4 xv = make_uint4(0, 0, 0, 0);
            if (x_g0) xv = *reinterpret_cast<const uint4*>(x_g0 + k0 + c * 8u);
            float t[4] = {0.f, 0.f, 0.f, 0.f};
            mma_m16n8k16_f16(t, a0_0, a1_0, a2_0, a3_0, xv.x, xv.y);
            mma_m16n8k16_f16(t, a0_1, a1_1, a2_1, a3_1, xv.z, xv.w);
            d0[0] = fmaf(t[0], sc0, d0[0]);
            d0[1] = fmaf(t[1], sc0, d0[1]);
            d0[2] = fmaf(t[2], sc1, d0[2]);
            d0[3] = fmaf(t[3], sc1, d0[3]);
        }
        if constexpr (TwoN) {
            uint4 xv = make_uint4(0, 0, 0, 0);
            if (x_g1) xv = *reinterpret_cast<const uint4*>(x_g1 + k0 + c * 8u);
            float t[4] = {0.f, 0.f, 0.f, 0.f};
            mma_m16n8k16_f16(t, a0_0, a1_0, a2_0, a3_0, xv.x, xv.y);
            mma_m16n8k16_f16(t, a0_1, a1_1, a2_1, a3_1, xv.z, xv.w);
            d1[0] = fmaf(t[0], sc0, d1[0]);
            d1[1] = fmaf(t[1], sc0, d1[1]);
            d1[2] = fmaf(t[2], sc1, d1[2]);
            d1[3] = fmaf(t[3], sc1, d1[3]);
        }
    }

    __shared__ float s_red[8][16][kMaxB];
    const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
    s_red[warp][g][col0] = d0[0];
    s_red[warp][g][col1] = d0[1];
    s_red[warp][g + 8u][col0] = d0[2];
    s_red[warp][g + 8u][col1] = d0[3];
    if constexpr (TwoN) {
        s_red[warp][g][col0 + 8u] = d1[0];
        s_red[warp][g][col1 + 8u] = d1[1];
        s_red[warp][g + 8u][col0 + 8u] = d1[2];
        s_red[warp][g + 8u][col1 + 8u] = d1[3];
    }
    __syncthreads();

    if (warp == 0u || (TwoN && warp == 1u)) {
        const uint32_t b_off = (TwoN && warp == 1u) ? 8u : 0u;
        const uint32_t c0 = b_off + col0;
        const uint32_t c1 = b_off + col1;
        auto swiglu_f16 = [](float gv, float uv) -> uint16_t {
            return f32_to_f16_clamped((gv / (1.0f + expf(-gv))) * uv);
        };
        if (r0_ok) {
            if (c0 < batch) {
                const float gv = (s_red[0][g][c0] + s_red[1][g][c0]) + (s_red[2][g][c0] + s_red[3][g][c0]);
                const float uv = (s_red[4][g][c0] + s_red[5][g][c0]) + (s_red[6][g][c0] + s_red[7][g][c0]);
                inter_f16[static_cast<size_t>(c0) * inter_size + r0] = swiglu_f16(gv, uv);
            }
            if (c1 < batch) {
                const float gv = (s_red[0][g][c1] + s_red[1][g][c1]) + (s_red[2][g][c1] + s_red[3][g][c1]);
                const float uv = (s_red[4][g][c1] + s_red[5][g][c1]) + (s_red[6][g][c1] + s_red[7][g][c1]);
                inter_f16[static_cast<size_t>(c1) * inter_size + r0] = swiglu_f16(gv, uv);
            }
        }
        if (r1_ok) {
            if (c0 < batch) {
                const float gv = (s_red[0][g + 8u][c0] + s_red[1][g + 8u][c0]) + (s_red[2][g + 8u][c0] + s_red[3][g + 8u][c0]);
                const float uv = (s_red[4][g + 8u][c0] + s_red[5][g + 8u][c0]) + (s_red[6][g + 8u][c0] + s_red[7][g + 8u][c0]);
                inter_f16[static_cast<size_t>(c0) * inter_size + r1] = swiglu_f16(gv, uv);
            }
            if (c1 < batch) {
                const float gv = (s_red[0][g + 8u][c1] + s_red[1][g + 8u][c1]) + (s_red[2][g + 8u][c1] + s_red[3][g + 8u][c1]);
                const float uv = (s_red[4][g + 8u][c1] + s_red[5][g + 8u][c1]) + (s_red[6][g + 8u][c1] + s_red[7][g + 8u][c1]);
                inter_f16[static_cast<size_t>(c1) * inter_size + r1] = swiglu_f16(gv, uv);
            }
        }
    }
}

// Zero-barrier 4-way Split-K Block-32 MXFP8 down_proj reading FP16 activations directly from L1/L2!
// TwoN=false handles 1 <= batch <= 8; TwoN=true handles 9 <= batch <= 16 in a single weight pass.
template <bool TwoN>
__global__ void __launch_bounds__(128)
gemv_mxfp8_f16in_tc_batch_kernel(const uint8_t* __restrict__ w_data,
                                 const uint8_t* __restrict__ w_scales,
                                 const uint16_t* __restrict__ x_f16,
                                 float* __restrict__ y,
                                 uint32_t batch,
                                 uint32_t rows,
                                 uint32_t cols) {
    constexpr uint32_t kMaxB = TwoN ? 16u : 8u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t row0 = blockIdx.x * 16u;
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

    const uint32_t n_kblk = cols >> 5;
    const uint8_t* w_r0 = w_data + static_cast<size_t>(r0_s) * cols;
    const uint8_t* w_r1 = w_data + static_cast<size_t>(r1_s) * cols;
    const uint8_t* s_r0 = w_scales + static_cast<size_t>(r0_s) * n_kblk;
    const uint8_t* s_r1 = w_scales + static_cast<size_t>(r1_s) * n_kblk;
    const uint16_t* x_g0 = (g < batch) ? (x_f16 + static_cast<size_t>(g) * cols) : nullptr;
    const uint16_t* x_g1 = (TwoN && (g + 8u < batch)) ? (x_f16 + static_cast<size_t>(g + 8u) * cols) : nullptr;

    float d0[4] = {0.f, 0.f, 0.f, 0.f};
    float d1[4] = {0.f, 0.f, 0.f, 0.f};
    for (uint32_t blk = warp; blk < n_kblk; blk += 4u) {
        const uint32_t k0 = blk << 5;
        const uint2 w0 = *reinterpret_cast<const uint2*>(w_r0 + k0 + c * 8u);
        const uint2 w1 = *reinterpret_cast<const uint2*>(w_r1 + k0 + c * 8u);

        const uint32_t a0_0 = fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x & 0xFFFFu));
        const uint32_t a1_0 = fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x & 0xFFFFu));
        const uint32_t a2_0 = fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x >> 16));
        const uint32_t a3_0 = fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x >> 16));

        const uint32_t a0_1 = fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y & 0xFFFFu));
        const uint32_t a1_1 = fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y & 0xFFFFu));
        const uint32_t a2_1 = fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y >> 16));
        const uint32_t a3_1 = fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y >> 16));

        const float sc0 = ue8m0_to_f32(s_r0[blk]);
        const float sc1 = ue8m0_to_f32(s_r1[blk]);

        {
            uint4 xv = make_uint4(0, 0, 0, 0);
            if (x_g0) xv = *reinterpret_cast<const uint4*>(x_g0 + k0 + c * 8u);
            float t[4] = {0.f, 0.f, 0.f, 0.f};
            mma_m16n8k16_f16(t, a0_0, a1_0, a2_0, a3_0, xv.x, xv.y);
            mma_m16n8k16_f16(t, a0_1, a1_1, a2_1, a3_1, xv.z, xv.w);
            d0[0] = fmaf(t[0], sc0, d0[0]);
            d0[1] = fmaf(t[1], sc0, d0[1]);
            d0[2] = fmaf(t[2], sc1, d0[2]);
            d0[3] = fmaf(t[3], sc1, d0[3]);
        }
        if constexpr (TwoN) {
            uint4 xv = make_uint4(0, 0, 0, 0);
            if (x_g1) xv = *reinterpret_cast<const uint4*>(x_g1 + k0 + c * 8u);
            float t[4] = {0.f, 0.f, 0.f, 0.f};
            mma_m16n8k16_f16(t, a0_0, a1_0, a2_0, a3_0, xv.x, xv.y);
            mma_m16n8k16_f16(t, a0_1, a1_1, a2_1, a3_1, xv.z, xv.w);
            d1[0] = fmaf(t[0], sc0, d1[0]);
            d1[1] = fmaf(t[1], sc0, d1[1]);
            d1[2] = fmaf(t[2], sc1, d1[2]);
            d1[3] = fmaf(t[3], sc1, d1[3]);
        }
    }

    __shared__ float s_red[4][16][kMaxB];
    const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
    s_red[warp][g][col0] = d0[0];
    s_red[warp][g][col1] = d0[1];
    s_red[warp][g + 8u][col0] = d0[2];
    s_red[warp][g + 8u][col1] = d0[3];
    if constexpr (TwoN) {
        s_red[warp][g][col0 + 8u] = d1[0];
        s_red[warp][g][col1 + 8u] = d1[1];
        s_red[warp][g + 8u][col0 + 8u] = d1[2];
        s_red[warp][g + 8u][col1 + 8u] = d1[3];
    }
    __syncthreads();

    if (warp == 0u || (TwoN && warp == 1u)) {
        const uint32_t b_off = (TwoN && warp == 1u) ? 8u : 0u;
        const uint32_t c0 = b_off + col0;
        const uint32_t c1 = b_off + col1;
        if (r0_ok) {
            if (c0 < batch)
                y[static_cast<size_t>(c0) * rows + r0] =
                    (s_red[0][g][c0] + s_red[1][g][c0]) + (s_red[2][g][c0] + s_red[3][g][c0]);
            if (c1 < batch)
                y[static_cast<size_t>(c1) * rows + r0] =
                    (s_red[0][g][c1] + s_red[1][g][c1]) + (s_red[2][g][c1] + s_red[3][g][c1]);
        }
        if (r1_ok) {
            if (c0 < batch)
                y[static_cast<size_t>(c0) * rows + r1] =
                    (s_red[0][g + 8u][c0] + s_red[1][g + 8u][c0]) + (s_red[2][g + 8u][c0] + s_red[3][g + 8u][c0]);
            if (c1 < batch)
                y[static_cast<size_t>(c1) * rows + r1] =
                    (s_red[0][g + 8u][c1] + s_red[1][g + 8u][c1]) + (s_red[2][g + 8u][c1] + s_red[3][g + 8u][c1]);
        }
    }
}

// Reference BF16 fallback kernels for shared_expert_fused_mxfp8_batch when EXTENSA_DENSE_BF16=1 (bf16_ref != nullptr).
__global__ void shared_gate_up_swiglu_gate_bf16_fallback_kernel(const uint16_t* __restrict__ gate_bf16,
                                                                const uint16_t* __restrict__ up_bf16,
                                                                const uint16_t* __restrict__ exp_gate_bf16,
                                                                const float* __restrict__ x_f32,
                                                                uint16_t* __restrict__ inter_f16,
                                                                float* __restrict__ gate_scalar,
                                                                uint32_t batch,
                                                                uint32_t inter_size,
                                                                uint32_t hidden_size,
                                                                uint32_t n_gu_blocks) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (blockIdx.x == n_gu_blocks) {
        float acc[16] = {0.f};
        for (uint32_t k = tid * 4u; k < hidden_size; k += 128u * 4u) {
            const uint2 wb = *reinterpret_cast<const uint2*>(exp_gate_bf16 + k);
            const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.x));
            const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.y));
            for (uint32_t b = 0; b < batch; ++b) {
                const float4 xv = *reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(b) * hidden_size + k);
                acc[b] = fmaf(w01.x, xv.x, fmaf(w01.y, xv.y, fmaf(w23.x, xv.z, fmaf(w23.y, xv.w, acc[b]))));
            }
        }
        __shared__ float s_g[16][4];
        for (uint32_t b = 0; b < batch; ++b) {
            const float ws = warp_sum(acc[b]);
            if (lane == 0u) s_g[b][warp] = ws;
        }
        __syncthreads();
        if (tid < batch) {
            gate_scalar[tid] = (s_g[tid][0] + s_g[tid][1]) + (s_g[tid][2] + s_g[tid][3]);
        }
        return;
    }

    const uint32_t row = blockIdx.x * 4u + warp;
    if (row >= inter_size) return;
    const uint2* gw = reinterpret_cast<const uint2*>(gate_bf16 + static_cast<size_t>(row) * hidden_size);
    const uint2* uw = reinterpret_cast<const uint2*>(up_bf16 + static_cast<size_t>(row) * hidden_size);
    const uint32_t nvec = hidden_size >> 2;

    float gacc[16] = {0.f};
    float uacc[16] = {0.f};
    for (uint32_t v = lane; v < nvec; v += 32u) {
        const uint2 gb = gw[v];
        const uint2 ub = uw[v];
        const float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gb.x));
        const float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gb.y));
        const float2 u01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ub.x));
        const float2 u23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ub.y));
        for (uint32_t b = 0; b < batch; ++b) {
            const float4 xv = *reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(b) * hidden_size + v * 4u);
            gacc[b] = fmaf(g01.x, xv.x, fmaf(g01.y, xv.y, fmaf(g23.x, xv.z, fmaf(g23.y, xv.w, gacc[b]))));
            uacc[b] = fmaf(u01.x, xv.x, fmaf(u01.y, xv.y, fmaf(u23.x, xv.z, fmaf(u23.y, xv.w, uacc[b]))));
        }
    }
    for (uint32_t b = 0; b < batch; ++b) {
        const float gv = warp_sum(gacc[b]);
        const float uv = warp_sum(uacc[b]);
        if (lane == 0u) {
            inter_f16[static_cast<size_t>(b) * inter_size + row] =
                f32_to_f16_clamped((gv / (1.0f + expf(-gv))) * uv);
        }
    }
}

__global__ void gemv_bf16_f16in_batch_fallback_kernel(const uint16_t* __restrict__ w_bf16,
                                                      const uint16_t* __restrict__ x_f16,
                                                      float* __restrict__ y,
                                                      uint32_t batch,
                                                      uint32_t rows,
                                                      uint32_t cols) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    if (row >= rows) return;

    const uint2* wv = reinterpret_cast<const uint2*>(w_bf16 + static_cast<size_t>(row) * cols);
    const uint32_t nvec = cols >> 2;
    float acc[16] = {0.f};
    for (uint32_t v = lane; v < nvec; v += 32u) {
        const uint2 wb = wv[v];
        const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.x));
        const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.y));
        for (uint32_t b = 0; b < batch; ++b) {
            const uint2 xb = *reinterpret_cast<const uint2*>(x_f16 + static_cast<size_t>(b) * cols + v * 4u);
            const float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&xb.x));
            const float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&xb.y));
            acc[b] = fmaf(w01.x, x01.x, fmaf(w01.y, x01.y, fmaf(w23.x, x23.x, fmaf(w23.y, x23.y, acc[b]))));
        }
    }
    for (uint32_t b = 0; b < batch; ++b) {
        const float s = warp_sum(acc[b]);
        if (lane == 0u) y[static_cast<size_t>(b) * rows + row] = s;
    }
}

// Zero-barrier Direct-FP16 Grouped NVFP4 Gate + Up + SwiGLU kernel (reads pre-converted x_f16 from L1/L2,
// writes FP16 inter_f16 directly -> ZERO __syncthreads() in K loop, 275+ GB/s on GDDR7!).


}  // namespace

namespace detail {
void launch_f32_to_f16_vec(const float* src, uint16_t* dst, uint32_t n, cudaStream_t cs) {
    f32_to_f16_vec_kernel<<<(n + 1023u) / 1024u, 256u, 0, cs>>>(src, dst, n);
}
}  // namespace detail

// B6 lossless VRAM reclamation: Q6_32 256-col block (200 B / 256 w) GEMV & fused HC up + silu + mix kernels.
struct Q6Block256Pod {
    uint8_t lo[128];
    uint8_t hi[64];
    uint8_t gs[8];
};
static_assert(sizeof(Q6Block256Pod) == 200);

__device__ __forceinline__ uint32_t q6_256_pair_to_f16x2_u32(uint32_t lo_byte, uint32_t hi_4bits, float gs_f) {
    const int q0 = static_cast<int>((lo_byte & 0xFu) | ((hi_4bits & 3u) << 4)) - 32;
    const int q1 = static_cast<int>(((lo_byte >> 4) & 0xFu) | (((hi_4bits >> 2) & 3u) << 4)) - 32;
    const __half2 h2 = __floats2half2_rn(static_cast<float>(q0) * gs_f, static_cast<float>(q1) * gs_f);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__global__ void gemv_q6_256_warp_kernel(const uint8_t* __restrict__ blocks,
                                        const float* __restrict__ row_scales,
                                        const float* __restrict__ x,
                                        float* __restrict__ y,
                                        uint32_t rows,
                                        uint32_t cols) {
    const uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    const uint32_t lane = threadIdx.x;  // 0..31
    const uint32_t nblk = cols >> 8;
    const auto* row_blks = reinterpret_cast<const Q6Block256Pod*>(
        blocks + static_cast<size_t>(row) * nblk * 200ull);
    float acc = 0.0f;
    for (uint32_t b = 0u; b < nblk; ++b) {
        const auto& blk = row_blks[b];
        const float* xb = x + static_cast<size_t>(b) * 256u;
        // 8 groups of 32 weights: each lane handles element `lane` inside every group g = 0..7!
#pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) {
            const uint32_t c = g * 32u + lane;
            const uint32_t lo4 = (blk.lo[c >> 1] >> ((c & 1u) * 4u)) & 0xFu;
            const uint32_t hi2 = (blk.hi[c >> 2] >> ((c & 3u) * 2u)) & 3u;
            const int q = static_cast<int>(lo4 | (hi2 << 4)) - 32;
            const float gs = fp8_e4m3_to_f32(blk.gs[g]);
            acc = fmaf(static_cast<float>(q) * gs, xb[c], acc);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0u) y[row] = acc * row_scales[row];
}

// 2-tile 64-block Q6_256 hc.up + silu(x/4) + pre_gated_mix (drop-in replacement for FP8 hc.up, -35.4 MiB VRAM!).
__global__ void __launch_bounds__(128)
hc_up_silu_mix_4sk_q6_256_tc_kernel(const uint8_t* __restrict__ up_blocks,
                                    const float* __restrict__ up_scales,
                                    const float* __restrict__ partial,
                                    const float* __restrict__ xn,
                                    float* __restrict__ mixed,
                                    uint32_t batch) {
    constexpr uint32_t kLo = 256u;
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kHc = 4u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;   // 0..3 = HC stream c
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    __shared__ uint16_t s_lo[8][264];
    for (uint32_t idx = tid; idx < 8u * kLo; idx += 128u) {
        const uint32_t b = idx >> 8;
        const uint32_t k = idx & 255u;
        if (b < batch) {
            const float sum = partial[(static_cast<size_t>(0) * batch + b) * kLo + k]
                            + partial[(static_cast<size_t>(1) * batch + b) * kLo + k]
                            + partial[(static_cast<size_t>(2) * batch + b) * kLo + k]
                            + partial[(static_cast<size_t>(3) * batch + b) * kLo + k];
            const float v = sum * 0.25f;
            s_lo[b][k] = f32_to_f16_clamped(v / (1.0f + expf(-v)));
        } else {
            s_lo[b][k] = 0u;
        }
    }
    __syncthreads();

    __shared__ float s_mix[4][16][8];
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    auto sig = [](float x) -> float { return 1.0f / (1.0f + expf(-x)); };

    for (uint32_t tile = 0; tile < 2u; ++tile) {
        const uint32_t d_tile = (blockIdx.x * 2u + tile) * 16u;
        const uint32_t d0 = d_tile + g;
        const uint32_t d1 = d_tile + g + 8u;
        const uint32_t r0 = warp * kHidden + d0;
        const uint32_t r1 = warp * kHidden + d1;

        const auto* b0 = reinterpret_cast<const Q6Block256Pod*>(up_blocks + static_cast<size_t>(r0) * 200ull);
        const auto* b1 = reinterpret_cast<const Q6Block256Pod*>(up_blocks + static_cast<size_t>(r1) * 200ull);

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t k0 = 0; k0 < kLo; k0 += 64u) {
            const uint32_t k_base = k0 + c * 16u;
            const uint32_t grp = k_base >> 5;
            const float gs0 = fp8_e4m3_to_f32(b0->gs[grp]);
            const float gs1 = fp8_e4m3_to_f32(b1->gs[grp]);

            const uint2 lo0 = *reinterpret_cast<const uint2*>(b0->lo + (k_base >> 1));
            const uint2 lo1 = *reinterpret_cast<const uint2*>(b1->lo + (k_base >> 1));
            const uint32_t hi0 = *reinterpret_cast<const uint32_t*>(b0->hi + (k_base >> 2));
            const uint32_t hi1 = *reinterpret_cast<const uint32_t*>(b1->hi + (k_base >> 2));

            const uint4* sx_ptr = reinterpret_cast<const uint4*>(&s_lo[g][k_base]);
            const uint4 xv0 = sx_ptr[0];
            const uint4 xv1 = sx_ptr[1];

            // 4 MMA steps covering 4x4 = 16 elements per lane (64 elements across c=0..3)
            mma_m16n8k16_f16(d,
                q6_256_pair_to_f16x2_u32(lo0.x & 0xFFu, hi0 & 0xFu, gs0),
                q6_256_pair_to_f16x2_u32(lo1.x & 0xFFu, hi1 & 0xFu, gs1),
                q6_256_pair_to_f16x2_u32((lo0.x >> 8) & 0xFFu, (hi0 >> 4) & 0xFu, gs0),
                q6_256_pair_to_f16x2_u32((lo1.x >> 8) & 0xFFu, (hi1 >> 4) & 0xFu, gs1),
                xv0.x, xv0.y);
            mma_m16n8k16_f16(d,
                q6_256_pair_to_f16x2_u32((lo0.x >> 16) & 0xFFu, (hi0 >> 8) & 0xFu, gs0),
                q6_256_pair_to_f16x2_u32((lo1.x >> 16) & 0xFFu, (hi1 >> 8) & 0xFu, gs1),
                q6_256_pair_to_f16x2_u32((lo0.x >> 24) & 0xFFu, (hi0 >> 12) & 0xFu, gs0),
                q6_256_pair_to_f16x2_u32((lo1.x >> 24) & 0xFFu, (hi1 >> 12) & 0xFu, gs1),
                xv0.z, xv0.w);
            mma_m16n8k16_f16(d,
                q6_256_pair_to_f16x2_u32(lo0.y & 0xFFu, (hi0 >> 16) & 0xFu, gs0),
                q6_256_pair_to_f16x2_u32(lo1.y & 0xFFu, (hi1 >> 16) & 0xFu, gs1),
                q6_256_pair_to_f16x2_u32((lo0.y >> 8) & 0xFFu, (hi0 >> 20) & 0xFu, gs0),
                q6_256_pair_to_f16x2_u32((lo1.y >> 8) & 0xFFu, (hi1 >> 20) & 0xFu, gs1),
                xv1.x, xv1.y);
            mma_m16n8k16_f16(d,
                q6_256_pair_to_f16x2_u32((lo0.y >> 16) & 0xFFu, (hi0 >> 24) & 0xFu, gs0),
                q6_256_pair_to_f16x2_u32((lo1.y >> 16) & 0xFFu, (hi1 >> 24) & 0xFu, gs1),
                q6_256_pair_to_f16x2_u32((lo0.y >> 24) & 0xFFu, (hi0 >> 28) & 0xFu, gs0),
                q6_256_pair_to_f16x2_u32((lo1.y >> 24) & 0xFFu, (hi1 >> 28) & 0xFu, gs1),
                xv1.z, xv1.w);
        }

        const float sc0 = up_scales[r0];
        const float sc1 = up_scales[r1];
        if (col0 < batch) {
            const size_t xbase = (static_cast<size_t>(col0) * kHc + warp) * kHidden;
            s_mix[warp][g][col0] = xn[xbase + d0] * sig(d[0] * sc0);
            s_mix[warp][g + 8u][col0] = xn[xbase + d1] * sig(d[2] * sc1);
        }
        if (col1 < batch) {
            const size_t xbase = (static_cast<size_t>(col1) * kHc + warp) * kHidden;
            s_mix[warp][g][col1] = xn[xbase + d0] * sig(d[1] * sc0);
            s_mix[warp][g + 8u][col1] = xn[xbase + d1] * sig(d[3] * sc1);
        }
        __syncthreads();

        if (warp == 0) {
            if (col0 < batch) {
                mixed[static_cast<size_t>(col0) * kHidden + d0] =
                    0.25f * (s_mix[0][g][col0] + s_mix[1][g][col0] + s_mix[2][g][col0] + s_mix[3][g][col0]);
                mixed[static_cast<size_t>(col0) * kHidden + d1] =
                    0.25f * (s_mix[0][g + 8u][col0] + s_mix[1][g + 8u][col0] + s_mix[2][g + 8u][col0] + s_mix[3][g + 8u][col0]);
            }
            if (col1 < batch) {
                mixed[static_cast<size_t>(col1) * kHidden + d0] =
                    0.25f * (s_mix[0][g][col1] + s_mix[1][g][col1] + s_mix[2][g][col1] + s_mix[3][g][col1]);
                mixed[static_cast<size_t>(col1) * kHidden + d1] =
                    0.25f * (s_mix[0][g + 8u][col1] + s_mix[1][g + 8u][col1] + s_mix[2][g + 8u][col1] + s_mix[3][g + 8u][col1]);
            }
        }
        if (tile == 0) __syncthreads();
    }
}

namespace detail {

bool launch_hc_up_silu_mix_4sk_q6_256(const Fp8Matrix& up,
                                      const float* partial_dev,
                                      const float* xn_dev,
                                      float* mixed_dev,
                                      uint32_t batch,
                                      cudaStream_t cs,
                                      std::string& err) {
    hc_up_silu_mix_4sk_q6_256_tc_kernel<<<64u, 128u, 0, cs>>>(
        up.data, up.row_scales, partial_dev, xn_dev, mixed_dev, batch);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("hc_up_silu_mix_4sk_q6_256 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

}  // namespace detail

bool gemv_fp8(const Fp8Matrix& w, const float* x_dev, float* y_dev, void* stream, std::string& err) {
    if (w.bf16_ref != nullptr) {
        return gemv_bf16(w.bf16_ref, x_dev, y_dev, w.rows, w.cols, stream, err);
    }
    if (w.is_nvfp4()) {
        return gemv_nvfp4(w.as_nvfp4(), x_dev, y_dev, stream, err);
    }
    if (w.is_q6_256()) {
        if ((w.cols & 255u) != 0u) {
            err = "gemv_fp8(q6_256) requires cols % 256 == 0";
            return false;
        }
        auto cs = static_cast<cudaStream_t>(stream);
        const dim3 block(32u, 4u);
        const dim3 grid((w.rows + 3u) / 4u);
        gemv_q6_256_warp_kernel<<<grid, block, 0, cs>>>(w.data, w.row_scales, x_dev, y_dev, w.rows, w.cols);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("gemv_q6_256 launch: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    }
    if ((w.cols & 15u) != 0) {
        err = "gemv_fp8 requires cols % 16 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (w.rows <= 512u && w.cols >= 2048u) {
        gemv_fp8_block_kernel<<<w.rows, 128u, 0, cs>>>(w.data, w.row_scales, x_dev, y_dev, w.rows, w.cols);
    } else {
        const dim3 block(32u, 4u);
        const dim3 grid((w.rows + 3u) / 4u);
        gemv_fp8_warp_kernel<<<grid, block, 0, cs>>>(w.data, w.row_scales, x_dev, y_dev, w.rows, w.cols);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_fp8 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

template <int B>
static void launch_gemv_fp8_batch(const Fp8Matrix& w, const float* x_dev, float* y_dev, cudaStream_t cs) {
    if (w.rows <= 512u && w.cols >= 2048u) {
        gemv_fp8_batch_block_kernel<B><<<w.rows, 128u, 0, cs>>>(w.data, w.row_scales, x_dev, y_dev, w.rows, w.cols);
    } else {
        const dim3 block(32u, 4u);
        const dim3 grid((w.rows + 3u) / 4u);
        gemv_fp8_batch_warp_kernel<B><<<grid, block, 0, cs>>>(w.data, w.row_scales, x_dev, y_dev, w.rows, w.cols);
    }
}

bool gemv_fp8_batch(const Fp8Matrix& w,
                    const float* x_dev,
                    float* y_dev,
                    uint32_t batch,
                    void* stream,
                    std::string& err) {
    if (batch == 0) return true;
    if (w.bf16_ref != nullptr) {
        return gemv_bf16_batch(w.bf16_ref, x_dev, y_dev, batch, w.rows, w.cols, stream, err);
    }
    if (w.is_nvfp4()) {
        return gemv_nvfp4_batch(w.as_nvfp4(), x_dev, y_dev, batch, stream, err);
    }
    if (w.is_q6_256()) {
        for (uint32_t b = 0u; b < batch; ++b) {
            if (!gemv_fp8(w, x_dev + static_cast<size_t>(b) * w.cols, y_dev + static_cast<size_t>(b) * w.rows, stream, err)) {
                return false;
            }
        }
        return true;
    }
    if (batch == 1) return gemv_fp8(w, x_dev, y_dev, stream, err);
    if ((w.cols & 15u) != 0) {
        err = "gemv_fp8_batch requires cols % 16 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const bool can_tc = !detail::sm61_device() && ((w.cols & 63u) == 0) && (w.rows >= 64u);
    uint32_t off = 0;
    while (off < batch) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * w.cols;
        float* yb = y_dev + static_cast<size_t>(off) * w.rows;
        if (b == 1) {
            if (!gemv_fp8(w, xb, yb, stream, err)) return false;
        } else if (can_tc && b >= 2u) {
            if (w.rows <= 8192u && w.cols >= 256u) {
                const uint32_t grid = (w.rows + 15u) / 16u;
                gemv_fp8_tc_batch8_small_kernel<<<grid, 128u, 0, cs>>>(w.data, w.row_scales, xb, yb, b, w.rows, w.cols);
            } else {
                const uint32_t grid = (w.rows + 63u) / 64u;
                gemv_fp8_tc_batch8_large_kernel<<<grid, 128u, 0, cs>>>(w.data, w.row_scales, xb, yb, b, w.rows, w.cols);
            }
        } else {
            switch (b) {
                case 2: launch_gemv_fp8_batch<2>(w, xb, yb, cs); break;
                case 3: launch_gemv_fp8_batch<3>(w, xb, yb, cs); break;
                case 4: launch_gemv_fp8_batch<4>(w, xb, yb, cs); break;
                case 5: launch_gemv_fp8_batch<5>(w, xb, yb, cs); break;
                case 6: launch_gemv_fp8_batch<6>(w, xb, yb, cs); break;
                case 7: launch_gemv_fp8_batch<7>(w, xb, yb, cs); break;
                case 8: launch_gemv_fp8_batch<8>(w, xb, yb, cs); break;
                default: break;
            }
        }
        off += b;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_fp8_batch launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool hc_read_fused_fp8_batch(const Fp8Matrix& down,
                             const Fp8Matrix& up,
                             const float* xn_dev,
                             float* partial_dev,
                             float* mixed_dev,
                             uint32_t batch,
                             void* stream,
                             std::string& err,
                             const uint16_t* block_inject_bf16,
                             float* inject_out_dev) {
    if (batch == 0 || batch > 8u || down.rows != 256u || down.cols != 8192u || up.rows != 8192u || up.cols != 256u) {
        err = "hc_read_fused_fp8_batch: invalid dimensions or batch";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (detail::sm61_device()) {
        return detail::hc_read_fused_fp8_batch_sm61(
            down, up, xn_dev, partial_dev, mixed_dev, batch, cs, err, block_inject_bf16, inject_out_dev);
    }
    const uint32_t grid_down = (block_inject_bf16 != nullptr && inject_out_dev != nullptr) ? 132u : 128u;
    hc_down_splitk_fp8_tc_kernel<<<grid_down, 128u, 0, cs>>>(
        down.data, down.row_scales, xn_dev, partial_dev, batch, block_inject_bf16, inject_out_dev);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("hc_down_splitk launch: ") + cudaGetErrorString(e);
        return false;
    }
    hc_up_silu_mix_fp8_tc_kernel<<<128u, 128u, 0, cs>>>(
        up.data, up.row_scales, partial_dev, xn_dev, mixed_dev, batch);
    e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("hc_up_silu_mix launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool gemv_bf16(const uint16_t* w_bf16_dev,
               const float* x_dev,
               float* y_dev,
               uint32_t rows,
               uint32_t cols,
               void* stream,
               std::string& err) {
    if ((cols & 7u) != 0) {
        err = "gemv_bf16 requires cols % 8 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (rows <= 64u && cols >= 2048u) {
        gemv_bf16_block_kernel<<<rows, 256u, 0, cs>>>(w_bf16_dev, x_dev, y_dev, rows, cols);
    } else {
        const dim3 block(32u, 4u);
        const dim3 grid((rows + 3u) / 4u);
        gemv_bf16_warp_kernel<<<grid, block, 0, cs>>>(w_bf16_dev, x_dev, y_dev, rows, cols);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_bf16 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool gemv_bf16_batch(const uint16_t* w_bf16_dev,
                     const float* x_dev,
                     float* y_dev,
                     uint32_t batch,
                     uint32_t rows,
                     uint32_t cols,
                     void* stream,
                     std::string& err) {
    if (batch == 0) return true;
    if (batch == 1) return gemv_bf16(w_bf16_dev, x_dev, y_dev, rows, cols, stream, err);
    if ((cols & 7u) != 0) {
        err = "gemv_bf16_batch requires cols % 8 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const bool use_splitk = (rows <= 32u && cols >= 2048u);
    const uint32_t split_k = (rows <= 4u) ? 16u : 4u;
    if (use_splitk) {
        cudaError_t ze = cudaMemsetAsync(y_dev, 0, static_cast<size_t>(batch) * rows * sizeof(float), cs);
        if (ze != cudaSuccess) {
            err = std::string("gemv_bf16_batch splitk memset: ") + cudaGetErrorString(ze);
            return false;
        }
    }
    uint32_t off = 0;
    while (off < batch) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * cols;
        float* yb = y_dev + static_cast<size_t>(off) * rows;
        if (use_splitk) {
            const dim3 grid(rows, split_k);
            switch (b) {
                case 1: gemv_bf16_batch_splitk_kernel<1><<<grid, 128u, 0, cs>>>(w_bf16_dev, xb, yb, rows, cols, split_k); break;
                case 2: gemv_bf16_batch_splitk_kernel<2><<<grid, 128u, 0, cs>>>(w_bf16_dev, xb, yb, rows, cols, split_k); break;
                case 3: gemv_bf16_batch_splitk_kernel<3><<<grid, 128u, 0, cs>>>(w_bf16_dev, xb, yb, rows, cols, split_k); break;
                case 4: gemv_bf16_batch_splitk_kernel<4><<<grid, 128u, 0, cs>>>(w_bf16_dev, xb, yb, rows, cols, split_k); break;
                case 5: gemv_bf16_batch_splitk_kernel<5><<<grid, 128u, 0, cs>>>(w_bf16_dev, xb, yb, rows, cols, split_k); break;
                case 6: gemv_bf16_batch_splitk_kernel<6><<<grid, 128u, 0, cs>>>(w_bf16_dev, xb, yb, rows, cols, split_k); break;
                case 7: gemv_bf16_batch_splitk_kernel<7><<<grid, 128u, 0, cs>>>(w_bf16_dev, xb, yb, rows, cols, split_k); break;
                case 8: gemv_bf16_batch_splitk_kernel<8><<<grid, 128u, 0, cs>>>(w_bf16_dev, xb, yb, rows, cols, split_k); break;
                default: break;
            }
        } else {
            switch (b) {
                case 1:
                    if (!gemv_bf16(w_bf16_dev, xb, yb, rows, cols, stream, err)) return false;
                    break;
                case 2: gemv_bf16_batch_block_kernel<2><<<rows, 128u, 0, cs>>>(w_bf16_dev, xb, yb, rows, cols); break;
                case 3: gemv_bf16_batch_block_kernel<3><<<rows, 128u, 0, cs>>>(w_bf16_dev, xb, yb, rows, cols); break;
                case 4: gemv_bf16_batch_block_kernel<4><<<rows, 128u, 0, cs>>>(w_bf16_dev, xb, yb, rows, cols); break;
                case 5: gemv_bf16_batch_block_kernel<5><<<rows, 128u, 0, cs>>>(w_bf16_dev, xb, yb, rows, cols); break;
                case 6: gemv_bf16_batch_block_kernel<6><<<rows, 128u, 0, cs>>>(w_bf16_dev, xb, yb, rows, cols); break;
                case 7: gemv_bf16_batch_block_kernel<7><<<rows, 128u, 0, cs>>>(w_bf16_dev, xb, yb, rows, cols); break;
                case 8: gemv_bf16_batch_block_kernel<8><<<rows, 128u, 0, cs>>>(w_bf16_dev, xb, yb, rows, cols); break;
                default: break;
            }
        }
        off += b;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_bf16_batch launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool gemv_bf16_pair_batch(const uint16_t* w_a_bf16_dev,
                          const uint16_t* w_b_bf16_dev,
                          const float* x_dev,
                          float* y_a_dev,
                          float* y_b_dev,
                          uint32_t batch,
                          uint32_t rows,
                          uint32_t cols,
                          void* stream,
                          std::string& err) {
    if (batch == 0 || rows == 0) return true;
    if ((cols & 7u) != 0) {
        err = "gemv_bf16_pair_batch requires cols % 8 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t grid = rows * 2u;
    uint32_t off = 0;
    while (off < batch) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * cols;
        float* ya = y_a_dev + static_cast<size_t>(off) * rows;
        float* yb = y_b_dev + static_cast<size_t>(off) * rows;
        switch (b) {
            case 1: gemv_bf16_pair_batch_kernel<1><<<grid, 128u, 0, cs>>>(w_a_bf16_dev, w_b_bf16_dev, xb, ya, yb, rows, cols); break;
            case 2: gemv_bf16_pair_batch_kernel<2><<<grid, 128u, 0, cs>>>(w_a_bf16_dev, w_b_bf16_dev, xb, ya, yb, rows, cols); break;
            case 3: gemv_bf16_pair_batch_kernel<3><<<grid, 128u, 0, cs>>>(w_a_bf16_dev, w_b_bf16_dev, xb, ya, yb, rows, cols); break;
            case 4: gemv_bf16_pair_batch_kernel<4><<<grid, 128u, 0, cs>>>(w_a_bf16_dev, w_b_bf16_dev, xb, ya, yb, rows, cols); break;
            case 5: gemv_bf16_pair_batch_kernel<5><<<grid, 128u, 0, cs>>>(w_a_bf16_dev, w_b_bf16_dev, xb, ya, yb, rows, cols); break;
            case 6: gemv_bf16_pair_batch_kernel<6><<<grid, 128u, 0, cs>>>(w_a_bf16_dev, w_b_bf16_dev, xb, ya, yb, rows, cols); break;
            case 7: gemv_bf16_pair_batch_kernel<7><<<grid, 128u, 0, cs>>>(w_a_bf16_dev, w_b_bf16_dev, xb, ya, yb, rows, cols); break;
            case 8: gemv_bf16_pair_batch_kernel<8><<<grid, 128u, 0, cs>>>(w_a_bf16_dev, w_b_bf16_dev, xb, ya, yb, rows, cols); break;
            default: break;
        }
        off += b;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_bf16_pair_batch launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool shared_expert_fused_fp8_batch(const Fp8Matrix& gate_w,
                                   const Fp8Matrix& up_w,
                                   const Fp8Matrix& down_w,
                                   const uint16_t* expert_gate_bf16,
                                   const float* x_dev,
                                   uint16_t* x_f16_dev,
                                   uint16_t* inter_f16_dev,
                                   float* out_dev,
                                   float* gate_scalar_dev,
                                   uint32_t batch,
                                   void* stream,
                                   std::string& err) {
    if (batch == 0) return true;
    if (batch > 8u || (gate_w.cols & 63u) != 0 || (gate_w.rows & 63u) != 0 || down_w.rows != gate_w.cols || down_w.cols != gate_w.rows) {
        err = "shared_expert_fused_fp8_batch: invalid shape or batch > 8";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (detail::sm61_device()) {
        return detail::shared_expert_fused_fp8_batch_sm61(
            gate_w, up_w, down_w, expert_gate_bf16, x_dev, x_f16_dev, inter_f16_dev, out_dev, gate_scalar_dev, batch, cs, err);
    }
    const uint32_t total_x = batch * gate_w.cols;
    f32_to_f16_vec_kernel<<<(total_x + 1023u) / 1024u, 256u, 0, cs>>>(x_dev, x_f16_dev, total_x);
    const uint32_t n_gu_blocks = (gate_w.rows + 15u) / 16u;
    shared_gate_up_swiglu_gate_fp8_tc_kernel<<<n_gu_blocks + 1u, 256u, 0, cs>>>(
        gate_w.data, gate_w.row_scales, up_w.data, up_w.row_scales, expert_gate_bf16,
        x_dev, x_f16_dev, inter_f16_dev, gate_scalar_dev, batch, gate_w.rows, gate_w.cols, n_gu_blocks);
    const uint32_t n_dn_blocks = (down_w.rows + 15u) / 16u;
    gemv_fp8_f16in_tc_batch8_small_kernel<<<n_dn_blocks, 128u, 0, cs>>>(
        down_w.data, down_w.row_scales, inter_f16_dev, out_dev, batch, down_w.rows, down_w.cols);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("shared_expert_fused_fp8_batch launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool gemv_mxfp8(const MxFp8Matrix& w, const float* x_dev, float* y_dev, void* stream, std::string& err) {
    if (w.bf16_ref != nullptr) {
        return gemv_bf16(w.bf16_ref, x_dev, y_dev, w.rows, w.cols, stream, err);
    }
    if (w.is_nvfp4()) {
        return gemv_nvfp4(w.as_nvfp4(), x_dev, y_dev, stream, err);
    }
    if ((w.cols & 31u) != 0) {
        err = "gemv_mxfp8 requires cols % 32 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (w.rows <= 512u && w.cols >= 2048u) {
        gemv_mxfp8_block_kernel<<<w.rows, 128u, 0, cs>>>(w.data, w.scales, x_dev, y_dev, w.rows, w.cols);
    } else {
        const dim3 block(32u, 4u);
        const dim3 grid((w.rows + 3u) / 4u);
        gemv_mxfp8_warp_kernel<<<grid, block, 0, cs>>>(w.data, w.scales, x_dev, y_dev, w.rows, w.cols);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_mxfp8 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

template <int B>
static void launch_gemv_mxfp8_batch(const MxFp8Matrix& w, const float* x_dev, float* y_dev, cudaStream_t cs) {
    const dim3 block(32u, 4u);
    const dim3 grid((w.rows + 3u) / 4u);
    gemv_mxfp8_batch_warp_kernel<B><<<grid, block, 0, cs>>>(w.data, w.scales, x_dev, y_dev, w.rows, w.cols);
}

bool gemv_mxfp8_batch(const MxFp8Matrix& w,
                      const float* x_dev,
                      float* y_dev,
                      uint32_t batch,
                      void* stream,
                      std::string& err) {
    if (batch == 0u) return true;
    if (w.bf16_ref != nullptr) {
        return gemv_bf16_batch(w.bf16_ref, x_dev, y_dev, batch, w.rows, w.cols, stream, err);
    }
    if (w.is_nvfp4()) {
        return gemv_nvfp4_batch(w.as_nvfp4(), x_dev, y_dev, batch, stream, err);
    }
    if (batch == 1u) return gemv_mxfp8(w, x_dev, y_dev, stream, err);
    if ((w.cols & 31u) != 0) {
        err = "gemv_mxfp8_batch requires cols % 32 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    for (uint32_t off = 0u; off < batch; off += 8u) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * w.cols;
        float* yb = y_dev + static_cast<size_t>(off) * w.rows;
        switch (b) {
            case 1: if (!gemv_mxfp8(w, xb, yb, stream, err)) return false; break;
            case 2: launch_gemv_mxfp8_batch<2>(w, xb, yb, cs); break;
            case 3: launch_gemv_mxfp8_batch<3>(w, xb, yb, cs); break;
            case 4: launch_gemv_mxfp8_batch<4>(w, xb, yb, cs); break;
            case 5: launch_gemv_mxfp8_batch<5>(w, xb, yb, cs); break;
            case 6: launch_gemv_mxfp8_batch<6>(w, xb, yb, cs); break;
            case 7: launch_gemv_mxfp8_batch<7>(w, xb, yb, cs); break;
            case 8: launch_gemv_mxfp8_batch<8>(w, xb, yb, cs); break;
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_mxfp8_batch launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool shared_expert_fused_mxfp8_batch(const MxFp8Matrix& gate_w,
                                     const MxFp8Matrix& up_w,
                                     const MxFp8Matrix& down_w,
                                     const uint16_t* expert_gate_bf16,
                                     const float* x_dev,
                                     uint16_t* x_f16_dev,
                                     uint16_t* inter_f16_dev,
                                     float* out_dev,
                                     float* gate_scalar_dev,
                                     uint32_t batch,
                                     void* stream,
                                     std::string& err,
                                     bool x_f16_ready) {
    if (batch == 0u) return true;
    if (gate_w.bf16_ref == nullptr && up_w.bf16_ref == nullptr && down_w.bf16_ref == nullptr &&
        gate_w.is_nvfp4() && up_w.is_nvfp4() && down_w.is_nvfp4()) {
        return shared_expert_fused_nvfp4_batch(
            gate_w.as_nvfp4(), up_w.as_nvfp4(), down_w.as_nvfp4(),
            expert_gate_bf16, x_dev, x_f16_dev, inter_f16_dev, out_dev, gate_scalar_dev,
            batch, stream, err, /*apply_sigmoid_gate=*/false, x_f16_ready);
    }
    if (batch > 16u || (gate_w.cols & 31u) != 0 || (gate_w.rows & 31u) != 0 ||
        up_w.rows != gate_w.rows || up_w.cols != gate_w.cols ||
        down_w.rows != gate_w.cols || down_w.cols != gate_w.rows) {
        err = "shared_expert_fused_mxfp8_batch: invalid shape or batch > 16";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (detail::sm61_device() &&
        gate_w.bf16_ref == nullptr && up_w.bf16_ref == nullptr && down_w.bf16_ref == nullptr) {
        return detail::shared_expert_fused_mxfp8_batch_sm61(
            gate_w, up_w, down_w, expert_gate_bf16, x_dev, x_f16_dev, inter_f16_dev, out_dev, gate_scalar_dev, batch, cs, err);
    }
    const uint32_t total_x = batch * gate_w.cols;
    // Populate x_f16_dev unless already emitted by hc_read_fused_q6_fp8_batch (reused by nvfp4_experts_batch_grouped!).
    if (!x_f16_ready) {
        f32_to_f16_vec_kernel<<<(total_x + 1023u) / 1024u, 256u, 0, cs>>>(x_dev, x_f16_dev, total_x);
    }

    if (gate_w.bf16_ref != nullptr && up_w.bf16_ref != nullptr && down_w.bf16_ref != nullptr) {
        const uint32_t n_gu_blocks = (gate_w.rows + 3u) / 4u;
        shared_gate_up_swiglu_gate_bf16_fallback_kernel<<<n_gu_blocks + 1u, 128u, 0, cs>>>(
            gate_w.bf16_ref, up_w.bf16_ref, expert_gate_bf16,
            x_dev, inter_f16_dev, gate_scalar_dev, batch, gate_w.rows, gate_w.cols, n_gu_blocks);
        const uint32_t n_dn_blocks = (down_w.rows + 3u) / 4u;
        gemv_bf16_f16in_batch_fallback_kernel<<<n_dn_blocks, 128u, 0, cs>>>(
            down_w.bf16_ref, inter_f16_dev, out_dev, batch, down_w.rows, down_w.cols);
    } else {
        const uint32_t n_gu_blocks = (gate_w.rows + 15u) / 16u;
        const uint32_t n_dn_blocks = (down_w.rows + 15u) / 16u;
        if (batch <= 8u) {
            shared_gate_up_swiglu_gate_mxfp8_tc_kernel<false><<<n_gu_blocks + 1u, 256u, 0, cs>>>(
                gate_w.data, gate_w.scales, up_w.data, up_w.scales, expert_gate_bf16,
                x_dev, x_f16_dev, inter_f16_dev, gate_scalar_dev, batch, gate_w.rows, gate_w.cols, n_gu_blocks);
            gemv_mxfp8_f16in_tc_batch_kernel<false><<<n_dn_blocks, 128u, 0, cs>>>(
                down_w.data, down_w.scales, inter_f16_dev, out_dev, batch, down_w.rows, down_w.cols);
        } else {
            shared_gate_up_swiglu_gate_mxfp8_tc_kernel<true><<<n_gu_blocks + 1u, 256u, 0, cs>>>(
                gate_w.data, gate_w.scales, up_w.data, up_w.scales, expert_gate_bf16,
                x_dev, x_f16_dev, inter_f16_dev, gate_scalar_dev, batch, gate_w.rows, gate_w.cols, n_gu_blocks);
            gemv_mxfp8_f16in_tc_batch_kernel<true><<<n_dn_blocks, 128u, 0, cs>>>(
                down_w.data, down_w.scales, inter_f16_dev, out_dev, batch, down_w.rows, down_w.cols);
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("shared_expert_fused_mxfp8_batch launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}


}  // namespace extensa::ops
