#pragma once

#include <cstdint>

namespace extensa::ops {

// One warp quantizes 32 consecutive values (lane = column within the group) to int8 with a per-32 amax scale, in
// natural byte order: the exact arithmetic of the sm_61 quantize_mixed_q8_per32 kernel (gemv_sm61.cu), so a producer
// kernel that already holds the values can write the bytes the next sm_61 NVFP4 GEMV would have computed itself.
// Requires all 32 lanes active. b = row, e = column (e & 31 == lane), cols = row length.
__device__ __forceinline__ void q8_per32_warp_store(float v,
                                                    uint8_t* __restrict__ x_q8,
                                                    float* __restrict__ x_sc,
                                                    uint32_t b,
                                                    uint32_t e,
                                                    uint32_t cols) {
    float am = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
    const bool nz = (am > 1e-30f);  // 1e-30f floor: subnormal am would turn 0*x into NaN via 127/am=inf
    int q = __float2int_rn(v * (nz ? (127.0f / am) : 0.0f));
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    x_q8[static_cast<size_t>(b) * cols + e] = static_cast<uint8_t>(q);
    if ((e & 31u) == 0u) x_sc[static_cast<size_t>(b) * (cols >> 5) + (e >> 5)] = nz ? (am / 127.0f) : 1.0f;
}

// Q6-GEMV form of the same quantization (quantize_x_q8_sm61_kernel): bytes permuted into the Q6 dp4a word order,
// per-16 int sums x 32 and per-32 scales. Here a thread holds 4 consecutive values e0..e0+3 (e0 % 4 == 0) and the
// 8 lanes with the same lane >> 3 hold one 32-group (all 32 lanes active). Same amax (fmaxf is exact in any order),
// same q, same integer sums.
__device__ __forceinline__ void q8q6_x4_warp_store(float4 v,
                                                   uint8_t* __restrict__ x_q8,
                                                   int32_t* __restrict__ x_sum16,
                                                   float* __restrict__ x_sc32,
                                                   uint32_t b,
                                                   uint32_t e0,
                                                   uint32_t cols) {
    float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    const bool nz = (am > 1e-30f);
    const float f = nz ? (127.0f / am) : 0.0f;
    const float vv[4] = {v.x, v.y, v.z, v.w};
    int s16 = 0;
    uint8_t* row = x_q8 + static_cast<size_t>(b) * cols;
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        int q = __float2int_rn(vv[i] * f);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        const uint32_t e = e0 + i;
        const uint32_t j = e & 7u;
        const uint32_t word = ((e & 8u) >> 3) * 2u + ((j & 2u) >> 1);
        const uint32_t byte = ((j & 1u) << 1) | ((j >> 2) & 1u);
        row[(e & ~15u) + word * 4u + byte] = static_cast<uint8_t>(q);
        s16 += q;
    }
    s16 += __shfl_xor_sync(0xffffffffu, s16, 1);
    s16 += __shfl_xor_sync(0xffffffffu, s16, 2);
    if ((e0 & 15u) == 0u) x_sum16[static_cast<size_t>(b) * (cols >> 4) + (e0 >> 4)] = s16 << 5;
    if ((e0 & 31u) == 0u) x_sc32[static_cast<size_t>(b) * (cols >> 5) + (e0 >> 5)] = nz ? (am / 127.0f) : 1.0f;
}

}  // namespace extensa::ops
