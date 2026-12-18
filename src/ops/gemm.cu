#include "extensa/ops/fp_unpack.cuh"
#include "extensa/ops/gemm.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/ops/l2.cuh"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace extensa::ops {
namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
    // GP104: branchless exact decode (see fp_unpack.cuh; NaN codes never occur in quantized data).
    return fp8_e4m3_to_f32_fast(static_cast<uint32_t>(b));
}
#endif

__device__ __forceinline__ float2 fp8x2_to_f32x2(uint16_t pair) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    return make_float2(fp8_e4m3_to_f32(static_cast<uint8_t>(pair & 0xFFu)),
                       fp8_e4m3_to_f32(static_cast<uint8_t>(pair >> 8)));
#else
    return __half22float2(__half2(fp8x2_e4m3_to_halfraw2(pair)));
#endif
}

__device__ __forceinline__ float2 fp4x2_to_f32x2(uint8_t byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    const uint32_t u = static_cast<uint32_t>(byte);
    const uint32_t lo = u & 0xFu;
    const uint32_t hi = (u >> 4) & 0xFu;
    const uint32_t e0 = (lo >> 1) & 3u, m0 = lo & 1u;
    const uint32_t e1 = (hi >> 1) & 3u, m1 = hi & 1u;
    const uint32_t exp0 = e0 ? (126u + e0) : (m0 ? 126u : 0u);
    const uint32_t exp1 = e1 ? (126u + e1) : (m1 ? 126u : 0u);
    const uint32_t bits0 = ((lo & 8u) << 28) | (exp0 << 23) | (e0 ? (m0 << 22) : 0u);
    const uint32_t bits1 = ((hi & 8u) << 28) | (exp1 << 23) | (e1 ? (m1 << 22) : 0u);
    return make_float2(__uint_as_float(bits0), __uint_as_float(bits1));
#else
    return __half22float2(__half2(fp4x2_e2m1_to_halfraw2(byte)));
#endif
}

// Fast vectorized NVFP4 (group=16 FP8 scales + per-row scale) -> BF16 dequantizer for cuBLAS prefill.
__global__ void dequant_nvfp4_to_bf16_kernel(const uint8_t* __restrict__ src_data,
                                             const uint8_t* __restrict__ src_gscales,
                                             const float* __restrict__ row_scales,
                                             uint16_t* __restrict__ dst,
                                             uint32_t rows,
                                             uint32_t cols) {
    const uint32_t ngroups = cols >> 4;
    const size_t total_g = static_cast<size_t>(rows) * ngroups;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_g) return;

    const uint32_t row = static_cast<uint32_t>(idx / ngroups);
    const float sc = row_scales[row] * ue4m3_to_f32(src_gscales[idx]);
    const uint2 wb = reinterpret_cast<const uint2*>(src_data)[idx];

    uint4 out0, out1;
    uint32_t* o32_0 = reinterpret_cast<uint32_t*>(&out0);
    uint32_t* o32_1 = reinterpret_cast<uint32_t*>(&out1);

    auto pack4 = [&](uint32_t word, uint32_t* o32) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = fp4x2_to_f32x2(static_cast<uint8_t>((word >> (j * 8)) & 0xFFu));
            const __nv_bfloat162 b = __floats2bfloat162_rn(f.x * sc, f.y * sc);
            o32[j] = *reinterpret_cast<const uint32_t*>(&b);
        }
    };
    pack4(wb.x, o32_0);
    pack4(wb.y, o32_1);

    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    dst4[idx * 2u] = out0;
    dst4[idx * 2u + 1u] = out1;
}

// Fast vectorized FP8-E4M3 (with per-row scale) -> BF16 dequantizer for cuBLAS Tensor Core GEMM.
// Each thread converts 16 FP8 weights -> 16 BF16 weights (32 bytes = 2 x uint4) per iteration.
__global__ void dequant_fp8_to_bf16_kernel(const uint8_t* __restrict__ src,
                                           const float* __restrict__ row_scales,
                                           uint16_t* __restrict__ dst,
                                           uint32_t rows,
                                           uint32_t cols) {
    const uint32_t nvec = cols >> 4;  // cols / 16
    const size_t total_vecs = static_cast<size_t>(rows) * nvec;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vecs) return;

    const uint32_t row = static_cast<uint32_t>(idx / nvec);
    const float sc = row_scales[row];
    const uint4 wb = reinterpret_cast<const uint4*>(src)[idx];
    const uint32_t words[4] = {wb.x, wb.y, wb.z, wb.w};

    uint4 out0, out1;
    uint32_t* o32_0 = reinterpret_cast<uint32_t*>(&out0);
    uint32_t* o32_1 = reinterpret_cast<uint32_t*>(&out1);

#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float2 f01 = fp8x2_to_f32x2(static_cast<uint16_t>(words[j] & 0xFFFFu));
        const float2 f23 = fp8x2_to_f32x2(static_cast<uint16_t>(words[j] >> 16));
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(f01.x * sc, f01.y * sc);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(f23.x * sc, f23.y * sc);
        o32_0[j * 2] = *reinterpret_cast<const uint32_t*>(&b01);
        o32_0[j * 2 + 1] = *reinterpret_cast<const uint32_t*>(&b23);
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float2 f01 = fp8x2_to_f32x2(static_cast<uint16_t>(words[j + 2] & 0xFFFFu));
        const float2 f23 = fp8x2_to_f32x2(static_cast<uint16_t>(words[j + 2] >> 16));
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(f01.x * sc, f01.y * sc);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(f23.x * sc, f23.y * sc);
        o32_1[j * 2] = *reinterpret_cast<const uint32_t*>(&b01);
        o32_1[j * 2 + 1] = *reinterpret_cast<const uint32_t*>(&b23);
    }

    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    dst4[idx * 2u] = out0;
    dst4[idx * 2u + 1u] = out1;
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

// Fast vectorized Block-32 MXFP8 (FP8-E4M3 + UE8M0 scale per 32 K elems) -> BF16 dequantizer for cuBLAS prefill.
// Each thread converts 16 contiguous FP8 weights (half of one 32-element block) -> 16 BF16 weights (2 x uint4).
// Requires cols % 32 == 0 so (idx >> 1) is the exact 32-element block index across all rows with zero divisions!
__global__ void dequant_mxfp8_to_bf16_kernel(const uint8_t* __restrict__ src,
                                             const uint8_t* __restrict__ scales,
                                             uint16_t* __restrict__ dst,
                                             size_t total_vecs) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vecs) return;

    const float sc = ue8m0_to_f32(scales[idx >> 1]);
    const uint4 wb = reinterpret_cast<const uint4*>(src)[idx];
    const uint32_t words[4] = {wb.x, wb.y, wb.z, wb.w};

    uint4 out0, out1;
    uint32_t* o32_0 = reinterpret_cast<uint32_t*>(&out0);
    uint32_t* o32_1 = reinterpret_cast<uint32_t*>(&out1);

#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float2 f01 = fp8x2_to_f32x2(static_cast<uint16_t>(words[j] & 0xFFFFu));
        const float2 f23 = fp8x2_to_f32x2(static_cast<uint16_t>(words[j] >> 16));
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(f01.x * sc, f01.y * sc);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(f23.x * sc, f23.y * sc);
        o32_0[j * 2] = *reinterpret_cast<const uint32_t*>(&b01);
        o32_0[j * 2 + 1] = *reinterpret_cast<const uint32_t*>(&b23);
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float2 f01 = fp8x2_to_f32x2(static_cast<uint16_t>(words[j + 2] & 0xFFFFu));
        const float2 f23 = fp8x2_to_f32x2(static_cast<uint16_t>(words[j + 2] >> 16));
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(f01.x * sc, f01.y * sc);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(f23.x * sc, f23.y * sc);
        o32_1[j * 2] = *reinterpret_cast<const uint32_t*>(&b01);
        o32_1[j * 2 + 1] = *reinterpret_cast<const uint32_t*>(&b23);
    }

    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    dst4[idx * 2u] = out0;
    dst4[idx * 2u + 1u] = out1;
}

struct Q6Block1024Pod {
    uint2 lo[64];
    uint2 hi_pair[32];
    uint8_t gs[32];
};

struct Q6Block256Pod {
    uint8_t lo[128];
    uint8_t hi[64];
    uint8_t gs[8];
};

__global__ void dequant_q6_256_to_bf16_kernel(const uint8_t* __restrict__ src_blocks,
                                              const float* __restrict__ row_scales,
                                              uint16_t* __restrict__ dst,
                                              uint32_t rows,
                                              uint32_t cols) {
    const uint32_t nblk = cols >> 8;
    const size_t total = static_cast<size_t>(rows) * cols;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint32_t row = static_cast<uint32_t>(idx / cols);
    const uint32_t col = static_cast<uint32_t>(idx - static_cast<size_t>(row) * cols);
    const uint32_t blk = col >> 8;
    const uint32_t c = col & 255u;
    const auto* bp = reinterpret_cast<const Q6Block256Pod*>(
        src_blocks + (static_cast<size_t>(row) * nblk + blk) * 200ull);
    const uint32_t lo4 = (bp->lo[c >> 1] >> ((c & 1u) * 4u)) & 0xFu;
    const uint32_t hi2 = (bp->hi[c >> 2] >> ((c & 3u) * 2u)) & 3u;
    const int q = static_cast<int>(lo4 | (hi2 << 4)) - 32;
    const float sc = row_scales[row] * ue4m3_to_f32(bp->gs[c >> 5]);
    const __nv_bfloat16 b = __float2bfloat16_rn(static_cast<float>(q) * sc);
    dst[idx] = *reinterpret_cast<const uint16_t*>(&b);
}

__global__ void dequant_q6_256_to_f32_kernel(const uint8_t* __restrict__ src_blocks,
                                             const float* __restrict__ row_scales,
                                             float* __restrict__ dst,
                                             uint32_t row_off,
                                             uint32_t rows_cur,
                                             uint32_t cols) {
    const uint32_t nblk = cols >> 8;
    const size_t total = static_cast<size_t>(rows_cur) * cols;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint32_t r_loc = static_cast<uint32_t>(idx / cols);
    const uint32_t row = row_off + r_loc;
    const uint32_t col = static_cast<uint32_t>(idx - static_cast<size_t>(r_loc) * cols);
    const uint32_t blk = col >> 8;
    const uint32_t c = col & 255u;
    const auto* bp = reinterpret_cast<const Q6Block256Pod*>(
        src_blocks + (static_cast<size_t>(row) * nblk + blk) * 200ull);
    const uint32_t lo4 = (bp->lo[c >> 1] >> ((c & 1u) * 4u)) & 0xFu;
    const uint32_t hi2 = (bp->hi[c >> 2] >> ((c & 3u) * 2u)) & 3u;
    const int q = static_cast<int>(lo4 | (hi2 << 4)) - 32;
    const float sc = row_scales[row] * ue4m3_to_f32(bp->gs[c >> 5]);
    dst[idx] = static_cast<float>(q) * sc;
}

__global__ void dequant_q6_256_to_fp8_kernel(const uint8_t* __restrict__ src_blocks,
                                             uint8_t* __restrict__ dst_fp8,
                                             float scale_mul,
                                             uint32_t rows,
                                             uint32_t cols) {
    const uint32_t nblk = cols >> 8;
    const size_t total = static_cast<size_t>(rows) * cols;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint32_t row = static_cast<uint32_t>(idx / cols);
    const uint32_t col = static_cast<uint32_t>(idx - static_cast<size_t>(row) * cols);
    const uint32_t blk = col >> 8;
    const uint32_t c = col & 255u;
    const auto* bp = reinterpret_cast<const Q6Block256Pod*>(
        src_blocks + (static_cast<size_t>(row) * nblk + blk) * 200ull);
    const uint32_t lo4 = (bp->lo[c >> 1] >> ((c & 1u) * 4u)) & 0xFu;
    const uint32_t hi2 = (bp->hi[c >> 2] >> ((c & 3u) * 2u)) & 3u;
    const int q = static_cast<int>(lo4 | (hi2 << 4)) - 32;
    const float v = static_cast<float>(q) * ue4m3_to_f32(bp->gs[c >> 5]) * scale_mul;
    dst_fp8[idx] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}

// Fast vectorized Q6Block1024 (group=32 FP8 scales + per-row scale) -> BF16 dequantizer for cuBLAS prefill.
__global__ void dequant_q6_to_bf16_kernel(const uint8_t* __restrict__ src_blocks,
                                          const float* __restrict__ row_scales,
                                          uint16_t* __restrict__ dst,
                                          uint32_t rows,
                                          uint32_t cols) {
    const uint32_t n16 = cols >> 4;
    const uint32_t nblk = cols >> 10;
    const size_t total_16 = static_cast<size_t>(rows) * n16;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_16) return;

    const uint32_t row = static_cast<uint32_t>(idx / n16);
    const uint32_t c16 = static_cast<uint32_t>(idx - static_cast<size_t>(row) * n16);
    const uint32_t blk = c16 >> 6;
    const uint32_t chk = c16 & 63u;
    const auto* bp = reinterpret_cast<const Q6Block1024Pod*>(
        src_blocks + (static_cast<size_t>(row) * nblk + blk) * 800ull);

    const float sc = row_scales[row] * ue4m3_to_f32(bp->gs[chk >> 1]);
    const uint2 lo = bp->lo[chk];
    const uint32_t p = chk >> 3;
    const uint32_t half = (chk >> 2) & 1u;
    const uint32_t c = chk & 3u;
    const uint2 hp = bp->hi_pair[p * 4u + c];
    const uint32_t hi = half ? hp.y : hp.x;

    uint4 out0, out1;
    uint32_t* o32_0 = reinterpret_cast<uint32_t*>(&out0);
    uint32_t* o32_1 = reinterpret_cast<uint32_t*>(&out1);

    auto pack8 = [&](uint32_t lo_w, uint32_t hi_shift, uint32_t* o32) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t e_lo = (lo_w >> (j * 4)) & 0xFu;
            const uint32_t o_lo = (lo_w >> (16 + j * 4)) & 0xFu;
            const uint32_t e_hi = (hi >> (hi_shift + j * 2)) & 3u;
            const uint32_t o_hi = (hi >> (16 + hi_shift + j * 2)) & 3u;
            const int q0 = static_cast<int>(e_lo | (e_hi << 4)) - 32;
            const int q1 = static_cast<int>(o_lo | (o_hi << 4)) - 32;
            const __nv_bfloat162 b = __floats2bfloat162_rn(static_cast<float>(q0) * sc, static_cast<float>(q1) * sc);
            o32[j] = *reinterpret_cast<const uint32_t*>(&b);
        }
    };
    pack8(lo.x, 0u, o32_0);
    pack8(lo.y, 8u, o32_1);

    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    dst4[idx * 2u] = out0;
    dst4[idx * 2u + 1u] = out1;
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, uint32_t n) {
    const uint32_t i = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    if (i >= n) return;
    if (i + 3u < n) {
        const float4 f = *reinterpret_cast<const float4*>(src + i);
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(f.x, f.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(f.z, f.w);
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&b0);
        u.y = *reinterpret_cast<const uint32_t*>(&b1);
        *reinterpret_cast<uint2*>(dst + i) = u;
    } else {
        for (uint32_t k = i; k < n; ++k) {
            const __nv_bfloat16 b = __float2bfloat16(src[k]);
            dst[k] = *reinterpret_cast<const uint16_t*>(&b);
        }
    }
}

__global__ void f32_to_f16_clamped_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
    const size_t i = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4ull;
    if (i >= n) return;
    auto cl = [](float v) -> float { return fminf(fmaxf(v, -65504.0f), 65504.0f); };
    if (i + 3ull < n) {
        const float4 f = *reinterpret_cast<const float4*>(src + i);
        const __half2 h0 = __floats2half2_rn(cl(f.x), cl(f.y));
        const __half2 h1 = __floats2half2_rn(cl(f.z), cl(f.w));
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&h0);
        u.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(dst + i) = u;
    } else {
        for (size_t k = i; k < n; ++k) {
            const __half h = __float2half_rn(cl(src[k]));
            dst[k] = *reinterpret_cast<const uint16_t*>(&h);
        }
    }
}

__global__ void bf16_to_f16_clamped_kernel(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
    const size_t i = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4ull;
    if (i >= n) return;
    auto cl = [](float v) -> float { return fminf(fmaxf(v, -65504.0f), 65504.0f); };
    if (i + 3ull < n) {
        const uint2 b = *reinterpret_cast<const uint2*>(src + i);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.y));
        const __half2 h0 = __floats2half2_rn(cl(f0.x), cl(f0.y));
        const __half2 h1 = __floats2half2_rn(cl(f1.x), cl(f1.y));
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&h0);
        u.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(dst + i) = u;
    } else {
        for (size_t k = i; k < n; ++k) {
            const float v = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(src + k));
            const __half h = __float2half_rn(cl(v));
            dst[k] = *reinterpret_cast<const uint16_t*>(&h);
        }
    }
}

constexpr float kFp8E4M3Max = 448.0f;
constexpr float kQ6ToFp8Scale = 448.0f / (31.0f * 256.0f);

__device__ __forceinline__ uint32_t pack_f32x4_to_fp8x4(float a, float b, float c, float d) {
    const uint16_t lo = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
    const uint16_t hi = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ float warp_max_f32(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // IEEE-754 non-negative finite floats are strictly order-isomorphic to uint32_t!
    // Single-instruction hardware REDUX.MAX.U32 replaces 5x SHFL.BFLY + 5x FMNMX on sm_80..sm_120a
    // (note: ptxas rejects redux.sync.max.abs.f32 on consumer Blackwell sm_120a, whereas redux.sync.max.u32 is native!).
    const uint32_t bits = __float_as_uint(v) & 0x7fffffffu;
    uint32_t out_bits;
    asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(out_bits) : "r"(bits));
    return __uint_as_float(out_bits);
#else
    v = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ uint32_t opaque_u32(uint32_t v) {
    asm("" : "+r"(v));
    return v;
}
#endif

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// Fast vectorized NVFP4 (group=16 UE4M3 scales) -> FP8-E4M3 dequantizer for cublasLt FP8 Tensor Core prefill.
// Maps (e2m1 * gs) * scale_mul into [-448, +448]; optionally writes dst_row_scales[r] = src_row_scales[r] * rscale_mul.
__global__ void dequant_nvfp4_to_fp8_kernel(const uint8_t* __restrict__ src_data,
                                            const uint8_t* __restrict__ src_gscales,
                                            const float* __restrict__ src_row_scales,
                                            uint8_t* __restrict__ dst_fp8,
                                            float* __restrict__ dst_row_scales,
                                            float scale_mul,
                                            float rscale_mul,
                                            uint32_t rows,
                                            uint32_t cols) {
    const uint32_t ngroups = cols >> 4;
    const size_t total_g = static_cast<size_t>(rows) * ngroups;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_g) return;

    if (dst_row_scales != nullptr && src_row_scales != nullptr && idx < static_cast<size_t>(rows)) {
        dst_row_scales[idx] = src_row_scales[idx] * rscale_mul;
    }

    const float sc = ue4m3_to_f32(src_gscales[idx]) * scale_mul;
    const uint2 wb = reinterpret_cast<const uint2*>(src_data)[idx];

    auto pack8 = [&](uint32_t word, uint32_t& out_lo, uint32_t& out_hi) {
        const float2 f0 = fp4x2_to_f32x2(static_cast<uint8_t>(word & 0xFFu));
        const float2 f1 = fp4x2_to_f32x2(static_cast<uint8_t>((word >> 8) & 0xFFu));
        const float2 f2 = fp4x2_to_f32x2(static_cast<uint8_t>((word >> 16) & 0xFFu));
        const float2 f3 = fp4x2_to_f32x2(static_cast<uint8_t>(word >> 24));
        out_lo = pack_f32x4_to_fp8x4(f0.x * sc, f0.y * sc, f1.x * sc, f1.y * sc);
        out_hi = pack_f32x4_to_fp8x4(f2.x * sc, f2.y * sc, f3.x * sc, f3.y * sc);
    };

    uint4 out;
    pack8(wb.x, out.x, out.y);
    pack8(wb.y, out.z, out.w);
    reinterpret_cast<uint4*>(dst_fp8)[idx] = out;
}

// Fast vectorized Q6Block1024 -> FP8-E4M3 dequantizer for cublasLt FP8 Tensor Core prefill.
// Maps (q * gs) in [-7936, +7936] into [-448, +448]; caller passes w.row_scales + kQ6Fp8Alpha to gemm_fp8_raw.
// Writes 16 bytes (1 x uint4) per thread (2x less memory traffic than BF16 dequant, zero row_scales reads!).
__global__ void dequant_q6_to_fp8_kernel(const uint8_t* __restrict__ src_blocks,
                                         uint8_t* __restrict__ dst_fp8,
                                         uint32_t rows,
                                         uint32_t cols) {
    const uint32_t n16 = cols >> 4;
    const uint32_t nblk = cols >> 10;
    const size_t total_16 = static_cast<size_t>(rows) * n16;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_16) return;

    const uint32_t row = static_cast<uint32_t>(idx / n16);
    const uint32_t c16 = static_cast<uint32_t>(idx - static_cast<size_t>(row) * n16);
    const uint32_t blk = c16 >> 6;
    const uint32_t chk = c16 & 63u;
    const auto* bp = reinterpret_cast<const Q6Block1024Pod*>(
        src_blocks + (static_cast<size_t>(row) * nblk + blk) * 800ull);

    const float sc = ue4m3_to_f32(bp->gs[chk >> 1]) * kQ6ToFp8Scale;
    const uint2 lo = bp->lo[chk];
    const uint32_t p = chk >> 3;
    const uint32_t half = (chk >> 2) & 1u;
    const uint32_t c = chk & 3u;
    const uint2 hp = bp->hi_pair[p * 4u + c];
    const uint32_t hi = half ? hp.y : hp.x;

    auto pack8 = [&](uint32_t lo_w, uint32_t hi_shift, uint32_t& out_lo, uint32_t& out_hi) {
        uint16_t pairs[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t e_lo = (lo_w >> (j * 4)) & 0xFu;
            const uint32_t o_lo = (lo_w >> (16 + j * 4)) & 0xFu;
            const uint32_t e_hi = (hi >> (hi_shift + j * 2)) & 3u;
            const uint32_t o_hi = (hi >> (16 + hi_shift + j * 2)) & 3u;
            const int q0 = static_cast<int>(e_lo | (e_hi << 4)) - 32;
            const int q1 = static_cast<int>(o_lo | (o_hi << 4)) - 32;
            pairs[j] = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
                make_float2(static_cast<float>(q0) * sc, static_cast<float>(q1) * sc),
                __NV_SATFINITE, __NV_E4M3));
        }
        out_lo = static_cast<uint32_t>(pairs[0]) | (static_cast<uint32_t>(pairs[1]) << 16);
        out_hi = static_cast<uint32_t>(pairs[2]) | (static_cast<uint32_t>(pairs[3]) << 16);
    };

    uint4 out;
    pack8(lo.x, 0u, out.x, out.y);
    pack8(lo.y, 8u, out.z, out.w);
    reinterpret_cast<uint4*>(dst_fp8)[idx] = out;
}

// Convert Block-32 MXFP8 (FP8-E4M3 + UE8M0) -> per-row FP8-E4M3 + FP32 row scales for cublasLt FP8 TC.
// 1 block of 128 threads per row; requires cols % 32 == 0.
__global__ void dequant_mxfp8_to_fp8_kernel(const uint8_t* __restrict__ src_fp8,
                                            const uint8_t* __restrict__ src_scales,
                                            uint8_t* __restrict__ dst_fp8,
                                            float* __restrict__ dst_row_scales,
                                            uint32_t rows,
                                            uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t ng = cols >> 5;
    const uint32_t nvec = cols >> 4;
    const uint8_t* row_sc = src_scales + static_cast<size_t>(row) * ng;

    uint32_t local_max = 0u;
    for (uint32_t g = tid; g < ng; g += blockDim.x) {
        const uint32_t e = static_cast<uint32_t>(row_sc[g]);
        if (e > local_max) local_max = e;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, local_max, off);
        if (other > local_max) local_max = other;
    }
    __shared__ uint32_t s_max[4];
    if ((tid & 31u) == 0u) s_max[tid >> 5] = local_max;
    __syncthreads();
    if (tid < 32u) {
        uint32_t v = (tid < 4u) ? s_max[tid] : 0u;
#pragma unroll
        for (int off = 2; off > 0; off >>= 1) {
            const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, v, off);
            if (other > v) v = other;
        }
        if (tid == 0u) s_max[0] = v;
    }
    __syncthreads();

    const uint32_t max_e = s_max[0];
    if (tid == 0u) {
        dst_row_scales[row] = (max_e > 0u) ? ue8m0_to_f32(static_cast<uint8_t>(max_e)) : 1.0f;
    }

    const uint4* src4 = reinterpret_cast<const uint4*>(src_fp8) + static_cast<size_t>(row) * nvec;
    uint4* dst4 = reinterpret_cast<uint4*>(dst_fp8) + static_cast<size_t>(row) * nvec;
    if (max_e == 0u) {
        for (uint32_t v = tid; v < nvec; v += blockDim.x) {
            dst4[v] = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }

    for (uint32_t v = tid; v < nvec; v += blockDim.x) {
        const uint32_t e_g = static_cast<uint32_t>(row_sc[v >> 1]);
        if (e_g == max_e) {
            dst4[v] = src4[v];
            continue;
        }
        const int diff = static_cast<int>(e_g) - static_cast<int>(max_e);
        if (e_g == 0u || diff < -15) {
            dst4[v] = make_uint4(0u, 0u, 0u, 0u);
            continue;
        }
        const float rel = ue8m0_to_f32(static_cast<uint8_t>(127 + diff));
        const uint4 wb = src4[v];
        const uint32_t words[4] = {wb.x, wb.y, wb.z, wb.w};
        uint32_t out_w[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f01 = fp8x2_to_f32x2(static_cast<uint16_t>(words[j] & 0xFFFFu));
            const float2 f23 = fp8x2_to_f32x2(static_cast<uint16_t>(words[j] >> 16));
            out_w[j] = pack_f32x4_to_fp8x4(f01.x * rel, f01.y * rel, f23.x * rel, f23.y * rel);
        }
        dst4[v] = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
    }
}

// Single-pass 1-warp-per-row F32 -> FP8-E4M3 dynamic rowwise quantization (for cols == 256 or 512).
template <int kVecsPerLane, bool kApplySilu>
__global__ void quantize_f32_to_fp8_warp_kernel(const float* __restrict__ src,
                                                uint8_t* __restrict__ dst_fp8,
                                                float* __restrict__ dst_scales,
                                                uint32_t rows,
                                                uint32_t cols,
                                                float mul) {
    const uint32_t warp_global = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (warp_global >= rows) return;
    const uint32_t lane = threadIdx.x & 31u;
    const float4* row_in = reinterpret_cast<const float4*>(src + static_cast<size_t>(warp_global) * cols);
    uint32_t* row_out = reinterpret_cast<uint32_t*>(dst_fp8 + static_cast<size_t>(warp_global) * cols);

    float4 vals[kVecsPerLane];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < kVecsPerLane; ++i) {
        float4 f = row_in[i * 32 + lane];
        if constexpr (kApplySilu) {
            const float x0 = f.x * mul;
            const float x1 = f.y * mul;
            const float x2 = f.z * mul;
            const float x3 = f.w * mul;
            f.x = x0 / (1.0f + expf(-x0));
            f.y = x1 / (1.0f + expf(-x1));
            f.z = x2 / (1.0f + expf(-x2));
            f.w = x3 / (1.0f + expf(-x3));
        }
        vals[i] = f;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
    }
    amax = warp_max_f32(amax);
    const float scale = (amax > 0.0f) ? fmaxf(amax * (1.0f / kFp8E4M3Max), 1e-30f) : 1.0f;
    const float inv = (amax > 0.0f) ? (1.0f / scale) : 0.0f;
    if (lane == 0u) dst_scales[warp_global] = scale;

#pragma unroll
    for (int i = 0; i < kVecsPerLane; ++i) {
        const float4 f = vals[i];
        row_out[i * 32 + lane] = pack_f32x4_to_fp8x4(f.x * inv, f.y * inv, f.z * inv, f.w * inv);
    }
}

// 1-block-per-row (256 threads) F32 -> FP8-E4M3 dynamic rowwise quantization (general + register-cached 2048/4096).
template <bool kApplySilu>
__global__ void quantize_f32_to_fp8_block_kernel(const float* __restrict__ src,
                                                 uint8_t* __restrict__ dst_fp8,
                                                 float* __restrict__ dst_scales,
                                                 uint32_t rows,
                                                 uint32_t cols,
                                                 float mul) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const float* row_in = src + static_cast<size_t>(row) * cols;
    uint8_t* row_out = dst_fp8 + static_cast<size_t>(row) * cols;

    const bool vec4 = ((cols & 3u) == 0u);
    const uint32_t n4 = cols >> 2;

    if (!kApplySilu && (cols == 2048u || cols == 4096u)) {
        const float4* in4 = reinterpret_cast<const float4*>(row_in);
        uint32_t* out4 = reinterpret_cast<uint32_t*>(row_out);
        float4 v[4];
        const uint32_t iters = (cols == 2048u) ? 2u : 4u;
        float amax = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (i < iters) {
                const float4 f = in4[i * 256u + tid];
                v[i] = f;
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
            }
        }
        amax = warp_max_f32(amax);
        __shared__ float smem[8];
        if ((tid & 31u) == 0u) smem[tid >> 5] = amax;
        __syncthreads();
        if (tid < 32u) {
            float m = (tid < 8u) ? smem[tid] : 0.0f;
            m = warp_max_f32(m);
            if (tid == 0u) smem[0] = m;
        }
        __syncthreads();
        const float rmax = smem[0];
        const float scale = (rmax > 0.0f) ? fmaxf(rmax * (1.0f / kFp8E4M3Max), 1e-30f) : 1.0f;
        const float inv = (rmax > 0.0f) ? (1.0f / scale) : 0.0f;
        if (tid == 0u) dst_scales[row] = scale;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (i < iters) {
                const float4 f = v[i];
                out4[i * 256u + tid] = pack_f32x4_to_fp8x4(f.x * inv, f.y * inv, f.z * inv, f.w * inv);
            }
        }
        return;
    }

    float amax = 0.0f;
    if (vec4) {
        const float4* in4 = reinterpret_cast<const float4*>(row_in);
        for (uint32_t i = tid; i < n4; i += blockDim.x) {
            float4 f = in4[i];
            if constexpr (kApplySilu) {
                const float x0 = f.x * mul, x1 = f.y * mul, x2 = f.z * mul, x3 = f.w * mul;
                f.x = x0 / (1.0f + expf(-x0));
                f.y = x1 / (1.0f + expf(-x1));
                f.z = x2 / (1.0f + expf(-x2));
                f.w = x3 / (1.0f + expf(-x3));
            }
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
        }
    } else {
        for (uint32_t c = tid; c < cols; c += blockDim.x) {
            float f = row_in[c];
            if constexpr (kApplySilu) {
                const float x = f * mul;
                f = x / (1.0f + expf(-x));
            }
            amax = fmaxf(amax, fabsf(f));
        }
    }
    amax = warp_max_f32(amax);
    __shared__ float smem[8];
    if ((tid & 31u) == 0u) smem[tid >> 5] = amax;
    __syncthreads();
    if (tid < 32u) {
        float m = (tid < 8u) ? smem[tid] : 0.0f;
        m = warp_max_f32(m);
        if (tid == 0u) smem[0] = m;
    }
    __syncthreads();

    const float rmax = smem[0];
    const float scale = (rmax > 0.0f) ? fmaxf(rmax * (1.0f / kFp8E4M3Max), 1e-30f) : 1.0f;
    const float inv = (rmax > 0.0f) ? (1.0f / scale) : 0.0f;
    if (tid == 0u) dst_scales[row] = scale;

    if (vec4) {
        const float4* in4 = reinterpret_cast<const float4*>(row_in);
        uint32_t* out4 = reinterpret_cast<uint32_t*>(row_out);
        for (uint32_t i = tid; i < n4; i += blockDim.x) {
            float4 f = in4[i];
            if constexpr (kApplySilu) {
                const float x0 = f.x * mul, x1 = f.y * mul, x2 = f.z * mul, x3 = f.w * mul;
                f.x = x0 / (1.0f + expf(-x0));
                f.y = x1 / (1.0f + expf(-x1));
                f.z = x2 / (1.0f + expf(-x2));
                f.w = x3 / (1.0f + expf(-x3));
            }
            out4[i] = pack_f32x4_to_fp8x4(f.x * inv, f.y * inv, f.z * inv, f.w * inv);
        }
    } else {
        for (uint32_t c = tid; c < cols; c += blockDim.x) {
            float f = row_in[c];
            if constexpr (kApplySilu) {
                const float x = f * mul;
                f = x / (1.0f + expf(-x));
            }
            row_out[c] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(f * inv, __NV_SATFINITE, __NV_E4M3));
        }
    }
}

// 1-block-per-row (256 threads) BF16 -> FP8-E4M3 dynamic rowwise quantization (2x less read bandwidth than F32!).
__global__ void quantize_bf16_to_fp8_block_kernel(const uint16_t* __restrict__ src_bf16,
                                                  uint8_t* __restrict__ dst_fp8,
                                                  float* __restrict__ dst_scales,
                                                  uint32_t rows,
                                                  uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint16_t* row_in = src_bf16 + static_cast<size_t>(row) * cols;
    uint8_t* row_out = dst_fp8 + static_cast<size_t>(row) * cols;

    if (cols == 2048u || cols == 4096u) {
        const uint2* in4 = reinterpret_cast<const uint2*>(row_in);
        uint32_t* out4 = reinterpret_cast<uint32_t*>(row_out);
        float4 v[4];
        const uint32_t iters = (cols == 2048u) ? 2u : 4u;
        float amax = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (i < iters) {
                const uint2 raw = in4[i * 256u + tid];
                const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                v[i] = make_float4(f01.x, f01.y, f23.x, f23.y);
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y))));
            }
        }
        amax = warp_max_f32(amax);
        __shared__ float smem[8];
        if ((tid & 31u) == 0u) smem[tid >> 5] = amax;
        __syncthreads();
        if (tid < 32u) {
            float m = (tid < 8u) ? smem[tid] : 0.0f;
            m = warp_max_f32(m);
            if (tid == 0u) smem[0] = m;
        }
        __syncthreads();
        const float rmax = smem[0];
        const float scale = (rmax > 0.0f) ? fmaxf(rmax * (1.0f / kFp8E4M3Max), 1e-30f) : 1.0f;
        const float inv = (rmax > 0.0f) ? (1.0f / scale) : 0.0f;
        if (tid == 0u) dst_scales[row] = scale;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (i < iters) {
                const float4 f = v[i];
                out4[i * 256u + tid] = pack_f32x4_to_fp8x4(f.x * inv, f.y * inv, f.z * inv, f.w * inv);
            }
        }
        return;
    }

    const bool vec4 = ((cols & 3u) == 0u);
    const uint32_t n4 = cols >> 2;
    float amax = 0.0f;
    if (vec4) {
        const uint2* in4 = reinterpret_cast<const uint2*>(row_in);
        for (uint32_t i = tid; i < n4; i += blockDim.x) {
            const uint2 raw = in4[i];
            const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y))));
        }
    } else {
        for (uint32_t c = tid; c < cols; c += blockDim.x) {
            const float f = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(row_in + c));
            amax = fmaxf(amax, fabsf(f));
        }
    }
    amax = warp_max_f32(amax);
    __shared__ float smem[8];
    if ((tid & 31u) == 0u) smem[tid >> 5] = amax;
    __syncthreads();
    if (tid < 32u) {
        float m = (tid < 8u) ? smem[tid] : 0.0f;
        m = warp_max_f32(m);
        if (tid == 0u) smem[0] = m;
    }
    __syncthreads();

    const float rmax = smem[0];
    const float scale = (rmax > 0.0f) ? fmaxf(rmax * (1.0f / kFp8E4M3Max), 1e-30f) : 1.0f;
    const float inv = (rmax > 0.0f) ? (1.0f / scale) : 0.0f;
    if (tid == 0u) dst_scales[row] = scale;

    if (vec4) {
        const uint2* in4 = reinterpret_cast<const uint2*>(row_in);
        uint32_t* out4 = reinterpret_cast<uint32_t*>(row_out);
        for (uint32_t i = tid; i < n4; i += blockDim.x) {
            const uint2 raw = in4[i];
            const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            out4[i] = pack_f32x4_to_fp8x4(f01.x * inv, f01.y * inv, f23.x * inv, f23.y * inv);
        }
    } else {
        for (uint32_t c = tid; c < cols; c += blockDim.x) {
            const float f = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(row_in + c));
            row_out[c] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(f * inv, __NV_SATFINITE, __NV_E4M3));
        }
    }
}

__global__ void fill_f32_kernel(float* __restrict__ dst, float val, uint32_t count) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = val;
}

// Post-scale kernel used when cublasLt OUTER_VEC_32F is unavailable (CUDA < 12.9, sm_89 fallback, or single scale).
__global__ void apply_outer_scales_f32_kernel(float* __restrict__ y,
                                              const float* __restrict__ w_scales,
                                              const float* __restrict__ x_scales,
                                              float alpha,
                                              uint32_t batch,
                                              uint32_t rows) {
    if ((rows & 3u) == 0u) {
        const uint32_t r4_cnt = rows >> 2;
        const size_t total4 = static_cast<size_t>(batch) * r4_cnt;
        const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= total4) return;
        const uint32_t t = static_cast<uint32_t>(idx / r4_cnt);
        const uint32_t r4 = static_cast<uint32_t>(idx - static_cast<size_t>(t) * r4_cnt) << 2;
        const float bs = alpha * (x_scales ? x_scales[t] : 1.0f);
        float4* y4 = reinterpret_cast<float4*>(y);
        float4 v = y4[idx];
        if (w_scales) {
            const float4 ws = *reinterpret_cast<const float4*>(w_scales + r4);
            v.x *= bs * ws.x;
            v.y *= bs * ws.y;
            v.z *= bs * ws.z;
            v.w *= bs * ws.w;
        } else {
            v.x *= bs;
            v.y *= bs;
            v.z *= bs;
            v.w *= bs;
        }
        y4[idx] = v;
        return;
    }
    const size_t total = static_cast<size_t>(batch) * rows;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint32_t t = static_cast<uint32_t>(idx / rows);
    const uint32_t r = static_cast<uint32_t>(idx - static_cast<size_t>(t) * rows);
    const float sc = alpha * (w_scales ? w_scales[r] : 1.0f) * (x_scales ? x_scales[t] : 1.0f);
    y[idx] *= sc;
}

__global__ void apply_outer_scales_bf16_kernel(uint16_t* __restrict__ y,
                                               const float* __restrict__ w_scales,
                                               const float* __restrict__ x_scales,
                                               float alpha,
                                               uint32_t batch,
                                               uint32_t rows) {
    if ((rows & 3u) == 0u) {
        const uint32_t r4_cnt = rows >> 2;
        const size_t total4 = static_cast<size_t>(batch) * r4_cnt;
        const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= total4) return;
        const uint32_t t = static_cast<uint32_t>(idx / r4_cnt);
        const uint32_t r4 = static_cast<uint32_t>(idx - static_cast<size_t>(t) * r4_cnt) << 2;
        const float bs = alpha * (x_scales ? x_scales[t] : 1.0f);
        uint2* y4 = reinterpret_cast<uint2*>(y);
        const uint2 raw = y4[idx];
        float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        if (w_scales) {
            const float4 ws = *reinterpret_cast<const float4*>(w_scales + r4);
            f01.x *= bs * ws.x;
            f01.y *= bs * ws.y;
            f23.x *= bs * ws.z;
            f23.y *= bs * ws.w;
        } else {
            f01.x *= bs;
            f01.y *= bs;
            f23.x *= bs;
            f23.y *= bs;
        }
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(f01.x, f01.y);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(f23.x, f23.y);
        y4[idx] = make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
        return;
    }
    const size_t total = static_cast<size_t>(batch) * rows;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint32_t t = static_cast<uint32_t>(idx / rows);
    const uint32_t r = static_cast<uint32_t>(idx - static_cast<size_t>(t) * rows);
    const float sc = alpha * (w_scales ? w_scales[r] : 1.0f) * (x_scales ? x_scales[t] : 1.0f);
    const float v = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(y + idx)) * sc;
    const __nv_bfloat16 bv = __float2bfloat16(v);
    y[idx] = *reinterpret_cast<const uint16_t*>(&bv);
}

// Tier-3 universal fallback kernel (1 warp per output element) for unaligned tail tiles or < sm_89.
template <bool kOutBf16>
__global__ void fp8_gemm_fallback_kernel(const uint8_t* __restrict__ w_fp8,
                                         const float* __restrict__ w_scales,
                                         const uint8_t* __restrict__ x_fp8,
                                         const float* __restrict__ x_scales,
                                         void* __restrict__ y_out,
                                         uint32_t batch,
                                         uint32_t rows,
                                         uint32_t cols,
                                         float alpha) {
    const uint32_t r = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const uint32_t t = blockIdx.y;
    if (r >= rows || t >= batch) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint8_t* wr = w_fp8 + static_cast<size_t>(r) * cols;
    const uint8_t* xt = x_fp8 + static_cast<size_t>(t) * cols;

    float acc = 0.0f;
    if ((cols & 15u) == 0u &&
        ((reinterpret_cast<uintptr_t>(wr) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(xt) & 15u) == 0u)) {
        const uint32_t nvec = cols >> 4;
        const uint4* w4 = reinterpret_cast<const uint4*>(wr);
        const uint4* x4 = reinterpret_cast<const uint4*>(xt);
        for (uint32_t v = lane; v < nvec; v += 32u) {
            const uint4 wv = w4[v];
            const uint4 xv = x4[v];
            const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
            const uint32_t xx[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 wf0 = fp8x2_to_f32x2(static_cast<uint16_t>(ww[j] & 0xFFFFu));
                const float2 xf0 = fp8x2_to_f32x2(static_cast<uint16_t>(xx[j] & 0xFFFFu));
                const float2 wf1 = fp8x2_to_f32x2(static_cast<uint16_t>(ww[j] >> 16));
                const float2 xf1 = fp8x2_to_f32x2(static_cast<uint16_t>(xx[j] >> 16));
                acc = fmaf(wf0.x, xf0.x, acc);
                acc = fmaf(wf0.y, xf0.y, acc);
                acc = fmaf(wf1.x, xf1.x, acc);
                acc = fmaf(wf1.y, xf1.y, acc);
            }
        }
    } else {
        for (uint32_t k = lane; k < cols; k += 32u) {
            const float wv = __half2float(fp8_e4m3_to_halfraw(wr[k]));
            const float xv = __half2float(fp8_e4m3_to_halfraw(xt[k]));
            acc = fmaf(wv, xv, acc);
        }
    }
    acc = warp_sum_f32(acc);
    if (lane == 0u) {
        const float sc = alpha * (w_scales ? w_scales[r] : 1.0f) * (x_scales ? x_scales[t] : 1.0f);
        const float out = acc * sc;
        const size_t oidx = static_cast<size_t>(t) * rows + r;
        if constexpr (kOutBf16) {
            const __nv_bfloat16 bv = __float2bfloat16(out);
            reinterpret_cast<uint16_t*>(y_out)[oidx] = *reinterpret_cast<const uint16_t*>(&bv);
        } else {
            reinterpret_cast<float*>(y_out)[oidx] = out;
        }
    }
}

enum class Fp8PlanMode : uint8_t {
    kOuterVec = 0,
    kScalar = 1,
    kScalarPostScale = 2,
    kFallback = 3,
};

struct Fp8PlanEntry {
    uint32_t m{0};
    uint32_t n{0};
    uint32_t k{0};
    uint8_t out_bf16{0};
    uint8_t scale_kind{0};  // 0 = none, 1 = both outer, 2 = single / unaligned scale
    uint64_t ws_bytes{0};
    Fp8PlanMode mode{Fp8PlanMode::kFallback};
    cublasLtMatmulDesc_t op_desc{nullptr};
    cublasLtMatrixLayout_t a_desc{nullptr};
    cublasLtMatrixLayout_t b_desc{nullptr};
    cublasLtMatrixLayout_t c_desc{nullptr};
    cublasLtMatmulAlgo_t algo{};
};

struct Fp8PlanCache {
    std::vector<Fp8PlanEntry> entries;
    ~Fp8PlanCache() {
        for (auto& e : entries) {
            if (e.op_desc) cublasLtMatmulDescDestroy(e.op_desc);
            if (e.a_desc) cublasLtMatrixLayoutDestroy(e.a_desc);
            if (e.b_desc) cublasLtMatrixLayoutDestroy(e.b_desc);
            if (e.c_desc) cublasLtMatrixLayoutDestroy(e.c_desc);
        }
    }
};

bool fp8_fast_accum_preferred() {
    if (const char* env_v = std::getenv("EXTENSA_PREFILL_FP8_FAST_ACCUM"); env_v && env_v[0] != '\0') {
        return std::atoi(env_v) != 0;
    }
    return true;
}

bool try_create_lt_fp8_plan(cublasLtHandle_t lt_handle,
                            uint32_t m,
                            uint32_t n,
                            uint32_t k,
                            bool out_bf16,
                            bool use_outer_vec,
                            const float* a_scale_probe,
                            const float* b_scale_probe,
                            uint64_t ws_bytes,
                            Fp8PlanEntry& out_entry) {
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;

    auto cleanup_layouts = [&]() {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
        if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
        if (c_desc) cublasLtMatrixLayoutDestroy(c_desc);
    };

    const cudaDataType_t c_type = out_bf16 ? CUDA_R_16BF : CUDA_R_32F;
    if (cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_8F_E4M3, k, m, k) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_8F_E4M3, k, n, k) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&c_desc, c_type, m, n, m) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
        cleanup_layouts();
        return false;
    }
    const size_t max_ws = static_cast<size_t>(ws_bytes);
    if (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                             &max_ws, sizeof(max_ws)) != CUBLAS_STATUS_SUCCESS) {
        cleanup_layouts();
        return false;
    }

    const int8_t pref_fast = fp8_fast_accum_preferred() ? 1 : 0;
    const int8_t fast_order[2] = {pref_fast, static_cast<int8_t>(1 - pref_fast)};

    for (int fi = 0; fi < 2; ++fi) {
        cublasLtMatmulDesc_t op_desc = nullptr;
        if (cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
            continue;
        }
        const cublasOperation_t op_t = CUBLAS_OP_T;
        const cublasOperation_t op_n = CUBLAS_OP_N;
        const int8_t fast_acc = fast_order[fi];
        bool ok =
            (cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)) == CUBLAS_STATUS_SUCCESS) &&
            (cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)) == CUBLAS_STATUS_SUCCESS) &&
            (cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_acc, sizeof(fast_acc)) == CUBLAS_STATUS_SUCCESS);

        if (ok && use_outer_vec) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12090
            const int32_t smode = static_cast<int32_t>(CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F);
            ok = (cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode)) == CUBLAS_STATUS_SUCCESS) &&
                 (cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode)) == CUBLAS_STATUS_SUCCESS) &&
                 (cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_scale_probe, sizeof(a_scale_probe)) == CUBLAS_STATUS_SUCCESS) &&
                 (cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_scale_probe, sizeof(b_scale_probe)) == CUBLAS_STATUS_SUCCESS);
#else
            (void) a_scale_probe;
            (void) b_scale_probe;
            ok = false;
#endif
        }

        if (ok) {
            cublasLtMatmulHeuristicResult_t res{};
            int returned = 0;
            const cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
                lt_handle, op_desc, a_desc, b_desc, c_desc, c_desc, pref, 1, &res, &returned);
            if (st == CUBLAS_STATUS_SUCCESS && returned > 0 && res.state == CUBLAS_STATUS_SUCCESS) {
                cublasLtMatmulPreferenceDestroy(pref);
                out_entry.op_desc = op_desc;
                out_entry.a_desc = a_desc;
                out_entry.b_desc = b_desc;
                out_entry.c_desc = c_desc;
                out_entry.algo = res.algo;
                return true;
            }
        }
        cublasLtMatmulDescDestroy(op_desc);
    }

    cleanup_layouts();
    return false;
}

// sm_61 direct-to-FP32 tile unpackers for native 8.9 TFLOPS FP32 cublasSgemm prefill!
__global__ void bf16_to_f32_vec_kernel(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t numel) {
    const size_t i = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4ull;
    if (i >= numel) return;
    if (i + 3ull < numel) {
        const uint2 u = *reinterpret_cast<const uint2*>(src + i);
        float4 f;
        f.x = __uint_as_float((u.x & 0xFFFFu) << 16);
        f.y = __uint_as_float(u.x & 0xFFFF0000u);
        f.z = __uint_as_float((u.y & 0xFFFFu) << 16);
        f.w = __uint_as_float(u.y & 0xFFFF0000u);
        *reinterpret_cast<float4*>(dst + i) = f;
    } else {
        for (size_t k = i; k < numel; ++k) {
            dst[k] = __uint_as_float(static_cast<uint32_t>(src[k]) << 16);
        }
    }
}

__global__ void dequant_fp8_rows_to_f32_kernel(const uint8_t* __restrict__ src,
                                               const float* __restrict__ row_scales,
                                               float* __restrict__ dst,
                                               uint32_t r0,
                                               uint32_t r_cur,
                                               uint32_t cols) {
    const uint32_t nvec = cols >> 4;
    const size_t total_vecs = static_cast<size_t>(r_cur) * nvec;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vecs) return;

    const uint32_t loc_row = static_cast<uint32_t>(idx / nvec);
    const uint32_t col_vec = static_cast<uint32_t>(idx - static_cast<size_t>(loc_row) * nvec);
    const uint32_t row = r0 + loc_row;
    const float sc = row_scales[row];
    const uint4 wb = reinterpret_cast<const uint4*>(src + static_cast<size_t>(row) * cols)[col_vec];
    const uint32_t words[4] = {wb.x, wb.y, wb.z, wb.w};
    float4* dst4 = reinterpret_cast<float4*>(dst) + idx * 4ull;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f01 = fp8x2_to_f32x2(static_cast<uint16_t>(words[j] & 0xFFFFu));
        const float2 f23 = fp8x2_to_f32x2(static_cast<uint16_t>(words[j] >> 16));
        dst4[j] = make_float4(f01.x * sc, f01.y * sc, f23.x * sc, f23.y * sc);
    }
}

__global__ void dequant_mxfp8_rows_to_f32_kernel(const uint8_t* __restrict__ src,
                                                 const uint8_t* __restrict__ scales,
                                                 float* __restrict__ dst,
                                                 uint32_t r0,
                                                 uint32_t r_cur,
                                                 uint32_t cols) {
    const uint32_t nvec = cols >> 4;
    const size_t total_vecs = static_cast<size_t>(r_cur) * nvec;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vecs) return;

    const size_t src_idx = static_cast<size_t>(r0) * nvec + idx;
    const float sc = ue8m0_to_f32(scales[src_idx >> 1]);
    const uint4 wb = reinterpret_cast<const uint4*>(src)[src_idx];
    const uint32_t words[4] = {wb.x, wb.y, wb.z, wb.w};
    float4* dst4 = reinterpret_cast<float4*>(dst) + idx * 4ull;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f01 = fp8x2_to_f32x2(static_cast<uint16_t>(words[j] & 0xFFFFu));
        const float2 f23 = fp8x2_to_f32x2(static_cast<uint16_t>(words[j] >> 16));
        dst4[j] = make_float4(f01.x * sc, f01.y * sc, f23.x * sc, f23.y * sc);
    }
}

__global__ void dequant_nvfp4_rows_to_f32_kernel(const uint8_t* __restrict__ src_data,
                                                 const uint8_t* __restrict__ src_gscales,
                                                 const float* __restrict__ row_scales,
                                                 float* __restrict__ dst,
                                                 uint32_t r0,
                                                 uint32_t r_cur,
                                                 uint32_t cols) {
    const uint32_t ngroups = cols >> 4;
    const size_t total_g = static_cast<size_t>(r_cur) * ngroups;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_g) return;

    const uint32_t loc_row = static_cast<uint32_t>(idx / ngroups);
    const uint32_t g = static_cast<uint32_t>(idx - static_cast<size_t>(loc_row) * ngroups);
    const uint32_t row = r0 + loc_row;
    const size_t g_idx = static_cast<size_t>(row) * ngroups + g;
    const float sc = row_scales[row] * ue4m3_to_f32(src_gscales[g_idx]);
    const uint2 wb = reinterpret_cast<const uint2*>(src_data)[g_idx];
    float4* dst4 = reinterpret_cast<float4*>(dst) + idx * 4ull;
    const float2 p0 = fp4x2_to_f32x2(static_cast<uint8_t>(wb.x & 0xFFu));
    const float2 p1 = fp4x2_to_f32x2(static_cast<uint8_t>((wb.x >> 8) & 0xFFu));
    const float2 p2 = fp4x2_to_f32x2(static_cast<uint8_t>((wb.x >> 16) & 0xFFu));
    const float2 p3 = fp4x2_to_f32x2(static_cast<uint8_t>(wb.x >> 24));
    const float2 p4 = fp4x2_to_f32x2(static_cast<uint8_t>(wb.y & 0xFFu));
    const float2 p5 = fp4x2_to_f32x2(static_cast<uint8_t>((wb.y >> 8) & 0xFFu));
    const float2 p6 = fp4x2_to_f32x2(static_cast<uint8_t>((wb.y >> 16) & 0xFFu));
    const float2 p7 = fp4x2_to_f32x2(static_cast<uint8_t>(wb.y >> 24));
    dst4[0] = make_float4(p0.x * sc, p0.y * sc, p1.x * sc, p1.y * sc);
    dst4[1] = make_float4(p2.x * sc, p2.y * sc, p3.x * sc, p3.y * sc);
    dst4[2] = make_float4(p4.x * sc, p4.y * sc, p5.x * sc, p5.y * sc);
    dst4[3] = make_float4(p6.x * sc, p6.y * sc, p7.x * sc, p7.y * sc);
}

__global__ void dequant_q6_rows_to_f32_kernel(const uint8_t* __restrict__ src_blocks,
                                              const float* __restrict__ row_scales,
                                              float* __restrict__ dst,
                                              uint32_t r0,
                                              uint32_t r_cur,
                                              uint32_t cols) {
    const uint32_t n16 = cols >> 4;
    const uint32_t nblk = cols >> 10;
    const size_t total_16 = static_cast<size_t>(r_cur) * n16;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_16) return;

    const uint32_t loc_row = static_cast<uint32_t>(idx / n16);
    const uint32_t c16 = static_cast<uint32_t>(idx - static_cast<size_t>(loc_row) * n16);
    const uint32_t row = r0 + loc_row;
    const uint32_t blk = c16 >> 6;
    const uint32_t chk = c16 & 63u;
    const auto* bp = reinterpret_cast<const Q6Block1024Pod*>(
        src_blocks + (static_cast<size_t>(row) * nblk + blk) * 800ull);

    const float sc = row_scales[row] * ue4m3_to_f32(bp->gs[chk >> 1]);
    const uint2 lo = bp->lo[chk];
    const uint32_t p = chk >> 3;
    const uint32_t half = (chk >> 2) & 1u;
    const uint32_t c = chk & 3u;
    const uint2 hp = bp->hi_pair[p * 4u + c];
    const uint32_t hi = half ? hp.y : hp.x;

    float4* dst4 = reinterpret_cast<float4*>(dst) + idx * 4ull;
    auto unpack8 = [&](uint32_t lo_w, uint32_t hi_shift, float4* out4) {
        float vals[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t e_lo = (lo_w >> (j * 4)) & 0xFu;
            const uint32_t o_lo = (lo_w >> (16 + j * 4)) & 0xFu;
            const uint32_t e_hi = (hi >> (hi_shift + j * 2)) & 3u;
            const uint32_t o_hi = (hi >> (16 + hi_shift + j * 2)) & 3u;
            vals[j * 2 + 0] = static_cast<float>(static_cast<int>(e_lo | (e_hi << 4)) - 32) * sc;
            vals[j * 2 + 1] = static_cast<float>(static_cast<int>(o_lo | (o_hi << 4)) - 32) * sc;
        }
        out4[0] = make_float4(vals[0], vals[1], vals[2], vals[3]);
        out4[1] = make_float4(vals[4], vals[5], vals[6], vals[7]);
    };
    unpack8(lo.x, 0u, dst4);
    unpack8(lo.y, 8u, dst4 + 2);
}

}  // namespace

bool prefill_fp8_tc_enabled() {
    if (const char* env_v = std::getenv("EXTENSA_PREFILL_FP8_TC"); env_v && env_v[0] != '\0') {
        if (std::atoi(env_v) == 0) return false;
    }
    static int s_has_fp8_tc = -1;
    if (s_has_fp8_tc < 0) {
        int dev = 0;
        int major = 0, minor = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            s_has_fp8_tc = (major > 8 || (major == 8 && minor >= 9)) ? 1 : 0;
        } else {
            s_has_fp8_tc = 0;
        }
    }
    return s_has_fp8_tc == 1;
}

BlasContext::~BlasContext() { release(); }

bool BlasContext::init(void* stream, std::string& err) {
    release();
    cublasHandle_t h = nullptr;
    cublasStatus_t st = cublasCreate(&h);
    if (st != CUBLAS_STATUS_SUCCESS) {
        err = "cublasCreate failed: status " + std::to_string(static_cast<int>(st));
        return false;
    }
    st = cublasSetStream(h, static_cast<cudaStream_t>(stream));
    if (st != CUBLAS_STATUS_SUCCESS) {
        cublasDestroy(h);
        err = "cublasSetStream failed: status " + std::to_string(static_cast<int>(st));
        return false;
    }
    // Stage 4 R7: Disable cuBLAS's persistent 32 MiB default workspace; forward_prefill_gpu binds
    // a borrowed 32 MiB tail-slot workspace via set_workspace() only during GPU prefill!
    (void) cublasSetWorkspace(h, nullptr, 0);
    handle_ = static_cast<void*>(h);

    int dev = 0, major = 0, minor = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
        cc_ = major * 10 + minor;
        is_sm61_ = (major < 7);
        is_sm75_ = (cc_ >= 70 && cc_ < 80);
    }
    // sm_61: eagerly allocate the dp4a x-quantization slab BEFORE any CUDA graph capture
    // (draft graphs would otherwise hit cudaMalloc-inside-capture failures).
    if (is_sm61_ && !ensure_sm61_q8_scratch(err)) {
        release();
        return false;
    }

    if (!is_sm61_) {
        cublasLtHandle_t lth = nullptr;
        if (cublasLtCreate(&lth) == CUBLAS_STATUS_SUCCESS) {
            lt_handle_ = static_cast<void*>(lth);
            lt_cache_ = static_cast<void*>(new Fp8PlanCache());
        }
    }
    return true;
}

bool BlasContext::set_workspace(void* ws_dev, uint64_t bytes, std::string& err) {
    ws_dev_ = ws_dev;
    ws_bytes_ = ws_dev ? bytes : 0ull;
    if (!handle_) return true;
    if (is_sm61_) {
        // FP32 cublasSgemm needs 0 bytes of cuBLAS workspace; reserve ws_dev_ for FP32 weight/activation tiles!
        return true;
    }
    cublasStatus_t st = cublasSetWorkspace(static_cast<cublasHandle_t>(handle_), ws_dev, static_cast<size_t>(bytes));
    if (st != CUBLAS_STATUS_SUCCESS) {
        err = "cublasSetWorkspace failed: status " + std::to_string(static_cast<int>(st));
        return false;
    }
    return true;
}

bool BlasContext::ensure_sm61_ws(void*& ws_ptr, uint64_t& ws_cap, std::string& err) {
    if (ws_dev_ != nullptr && ws_bytes_ >= (1ull << 20)) {
        ws_ptr = ws_dev_;
        ws_cap = ws_bytes_;
        return true;
    }
    if (fallback_ws_dev_ == nullptr) {
        constexpr uint64_t kFallbackBytes = 16ull << 20;
        const cudaError_t ce = cudaMalloc(&fallback_ws_dev_, static_cast<size_t>(kFallbackBytes));
        if (ce != cudaSuccess) {
            err = std::string("BlasContext sm61 fallback workspace alloc: ") + cudaGetErrorString(ce);
            return false;
        }
        fallback_ws_bytes_ = kFallbackBytes;
    }
    ws_ptr = fallback_ws_dev_;
    ws_cap = fallback_ws_bytes_;
    return true;
}

bool BlasContext::ensure_sm75_ws(void*& ws_ptr, uint64_t& ws_cap, std::string& err) {
    // Disjoint from cuBLAS ws_dev_: always use dedicated fallback_ws_dev_ for BF16->FP16 staging on Volta/Turing.
    if (fallback_ws_dev_ == nullptr) {
        constexpr uint64_t kFallbackBytes = 16ull << 20;
        const cudaError_t ce = cudaMalloc(&fallback_ws_dev_, static_cast<size_t>(kFallbackBytes));
        if (ce != cudaSuccess) {
            err = std::string("BlasContext sm75 FP16 workspace alloc: ") + cudaGetErrorString(ce);
            return false;
        }
        fallback_ws_bytes_ = kFallbackBytes;
    }
    ws_ptr = fallback_ws_dev_;
    ws_cap = fallback_ws_bytes_;
    return true;
}

void BlasContext::release() {
    if (nvfp4_fp8_cache_dev_) {
        cudaFree(nvfp4_fp8_cache_dev_);
        nvfp4_fp8_cache_dev_ = nullptr;
        nvfp4_fp8_cache_cap_ = 0;
        nvfp4_fp8_cache_src_ = nullptr;
        nvfp4_fp8_cache_stream_ = nullptr;
        nvfp4_fp8_cache_gen_ = 0;
    }
    if (fallback_ws_dev_) {
        cudaFree(fallback_ws_dev_);
        fallback_ws_dev_ = nullptr;
        fallback_ws_bytes_ = 0;
    }
    if (lt_cache_) {
        delete static_cast<Fp8PlanCache*>(lt_cache_);
        lt_cache_ = nullptr;
    }
    if (lt_handle_) {
        cublasLtDestroy(static_cast<cublasLtHandle_t>(lt_handle_));
        lt_handle_ = nullptr;
    }
    if (handle_) {
        cublasDestroy(static_cast<cublasHandle_t>(handle_));
        handle_ = nullptr;
    }
    ws_dev_ = nullptr;
    ws_bytes_ = 0;
    is_sm61_ = false;
    is_sm75_ = false;
    cc_ = 0;
}

bool BlasContext::gemm_bf16_batch(const uint16_t* w_bf16_dev,
                                  const float* x_f32_dev,
                                  float* y_f32_dev,
                                  uint32_t batch,
                                  uint32_t rows,
                                  uint32_t cols,
                                  uint16_t* x_bf16_scratch,
                                  void* stream,
                                  std::string& err) {
    auto cs = static_cast<cudaStream_t>(stream);
    if (is_sm61_) {
        void* ws_ptr = nullptr;
        uint64_t ws_cap = 0;
        if (!ensure_sm61_ws(ws_ptr, ws_cap, err)) return false;
        auto* w_f32 = static_cast<float*>(ws_ptr);
        const uint32_t r_tile = std::max<uint32_t>(1u, static_cast<uint32_t>(ws_cap / (static_cast<uint64_t>(cols) * sizeof(float))));
        const float alpha = 1.0f;
        const float beta = 0.0f;
        for (uint32_t r0 = 0; r0 < rows; r0 += r_tile) {
            const uint32_t r_cur = std::min<uint32_t>(r_tile, rows - r0);
            const size_t numel = static_cast<size_t>(r_cur) * cols;
            bf16_to_f32_vec_kernel<<<static_cast<uint32_t>((numel + 1023ull) / 1024ull), 256u, 0, cs>>>(
                w_bf16_dev + static_cast<size_t>(r0) * cols, w_f32, numel);
            const cudaError_t ce = cudaGetLastError();
            if (ce != cudaSuccess) {
                err = std::string("bf16_to_f32_vec_kernel: ") + cudaGetErrorString(ce);
                return false;
            }
            const cublasStatus_t st = cublasSgemm(
                static_cast<cublasHandle_t>(handle_),
                CUBLAS_OP_T, CUBLAS_OP_N,
                static_cast<int>(r_cur), static_cast<int>(batch), static_cast<int>(cols),
                &alpha,
                w_f32, static_cast<int>(cols),
                x_f32_dev, static_cast<int>(cols),
                &beta,
                y_f32_dev + r0, static_cast<int>(rows));
            if (st != CUBLAS_STATUS_SUCCESS) {
                err = "cublasSgemm(bf16_batch) failed: status " + std::to_string(static_cast<int>(st));
                return false;
            }
        }
        return true;
    }
    if (is_sm75_) {
        void* ws_ptr = nullptr;
        uint64_t ws_cap = 0;
        if (!ensure_sm75_ws(ws_ptr, ws_cap, err)) return false;
        const size_t x_numel = static_cast<size_t>(batch) * cols;
        f32_to_f16_clamped_kernel<<<static_cast<uint32_t>((x_numel + 1023ull) / 1024ull), 256u, 0, cs>>>(
            x_f32_dev, x_bf16_scratch, x_numel);
        cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            err = std::string("f32_to_f16_clamped_kernel: ") + cudaGetErrorString(ce);
            return false;
        }
        auto* w_f16 = static_cast<uint16_t*>(ws_ptr);
        const uint32_t r_tile = std::max<uint32_t>(1u, static_cast<uint32_t>(ws_cap / (static_cast<uint64_t>(cols) * sizeof(uint16_t))));
        const float alpha = 1.0f;
        const float beta = 0.0f;
        for (uint32_t r0 = 0; r0 < rows; r0 += r_tile) {
            const uint32_t r_cur = std::min<uint32_t>(r_tile, rows - r0);
            const size_t w_numel = static_cast<size_t>(r_cur) * cols;
            bf16_to_f16_clamped_kernel<<<static_cast<uint32_t>((w_numel + 1023ull) / 1024ull), 256u, 0, cs>>>(
                w_bf16_dev + static_cast<size_t>(r0) * cols, w_f16, w_numel);
            ce = cudaGetLastError();
            if (ce != cudaSuccess) {
                err = std::string("bf16_to_f16_clamped_kernel(w): ") + cudaGetErrorString(ce);
                return false;
            }
            const cublasStatus_t st = cublasGemmEx(
                static_cast<cublasHandle_t>(handle_),
                CUBLAS_OP_T, CUBLAS_OP_N,
                static_cast<int>(r_cur), static_cast<int>(batch), static_cast<int>(cols),
                &alpha,
                w_f16, CUDA_R_16F, static_cast<int>(cols),
                x_bf16_scratch, CUDA_R_16F, static_cast<int>(cols),
                &beta,
                y_f32_dev + r0, CUDA_R_32F, static_cast<int>(rows),
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (st != CUBLAS_STATUS_SUCCESS) {
                err = "cublasGemmEx(sm75_fp16_batch) failed: status " + std::to_string(static_cast<int>(st));
                return false;
            }
        }
        return true;
    }
    const uint32_t x_numel = batch * cols;
    f32_to_bf16_kernel<<<(x_numel + 1023u) / 1024u, 256u, 0, cs>>>(x_f32_dev, x_bf16_scratch, x_numel);
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("f32_to_bf16_kernel: ") + cudaGetErrorString(ce);
        return false;
    }

    // Row-major: Y[B, rows] = X[B, cols] @ W[rows, cols]^T
    // Equivalent Col-major: Y^T[rows, B] = W^T^T(=W_cm^T)[rows, cols] @ X^T[cols, B]
    // Specifically: A = W (stored row-major [rows, cols] -> col-major [cols, rows]), opA = T -> [rows, cols]
    //               B = X (stored row-major [B, cols]    -> col-major [cols, B]),    opB = N -> [cols, B]
    //               C = Y (stored row-major [B, rows]    -> col-major [rows, B]),    m = rows, n = B, k = cols!
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t st = cublasGemmEx(
        static_cast<cublasHandle_t>(handle_),
        CUBLAS_OP_T, CUBLAS_OP_N,
        static_cast<int>(rows), static_cast<int>(batch), static_cast<int>(cols),
        &alpha,
        w_bf16_dev, CUDA_R_16BF, static_cast<int>(cols),
        x_bf16_scratch, CUDA_R_16BF, static_cast<int>(cols),
        &beta,
        y_f32_dev, CUDA_R_32F, static_cast<int>(rows),
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        err = "cublasGemmEx(bf16) failed: status " + std::to_string(static_cast<int>(st));
        return false;
    }
    return true;
}

bool BlasContext::gemm_fp8_batch(const Fp8Matrix& w,
                                 const float* x_f32_dev,
                                 float* y_f32_dev,
                                 uint32_t batch,
                                 uint16_t* w_bf16_scratch,
                                 uint16_t* x_bf16_scratch,
                                 void* stream,
                                 std::string& err) {
    if (w.bf16_ref != nullptr) {
        return gemm_bf16_batch(w.bf16_ref, x_f32_dev, y_f32_dev, batch, w.rows, w.cols, x_bf16_scratch, stream, err);
    }
    if (w.is_nvfp4()) {
        return gemm_nvfp4_batch(w.as_nvfp4(), x_f32_dev, y_f32_dev, batch, w_bf16_scratch, x_bf16_scratch, stream, err);
    }
    if (w.is_q6_256()) {
        if (!dequant_fp8_to_bf16(w, w_bf16_scratch, stream, err)) return false;
        return gemm_bf16_batch(w_bf16_scratch, x_f32_dev, y_f32_dev, batch, w.rows, w.cols, x_bf16_scratch, stream, err);
    }
    if ((w.cols & 15u) != 0) {
        err = "gemm_fp8_batch requires cols % 16 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (is_sm61_) {
        void* ws_ptr = nullptr;
        uint64_t ws_cap = 0;
        if (!ensure_sm61_ws(ws_ptr, ws_cap, err)) return false;
        auto* w_f32 = static_cast<float*>(ws_ptr);
        const uint32_t r_tile = std::max<uint32_t>(1u, static_cast<uint32_t>(ws_cap / (static_cast<uint64_t>(w.cols) * sizeof(float))));
        const float alpha = 1.0f;
        const float beta = 0.0f;
        for (uint32_t r0 = 0; r0 < w.rows; r0 += r_tile) {
            const uint32_t r_cur = std::min<uint32_t>(r_tile, w.rows - r0);
            const size_t total_vecs = static_cast<size_t>(r_cur) * (w.cols >> 4);
            dequant_fp8_rows_to_f32_kernel<<<static_cast<uint32_t>((total_vecs + 255ull) / 256ull), 256u, 0, cs>>>(
                w.data, w.row_scales, w_f32, r0, r_cur, w.cols);
            const cudaError_t ce = cudaGetLastError();
            if (ce != cudaSuccess) {
                err = std::string("dequant_fp8_rows_to_f32_kernel: ") + cudaGetErrorString(ce);
                return false;
            }
            const cublasStatus_t st = cublasSgemm(
                static_cast<cublasHandle_t>(handle_),
                CUBLAS_OP_T, CUBLAS_OP_N,
                static_cast<int>(r_cur), static_cast<int>(batch), static_cast<int>(w.cols),
                &alpha,
                w_f32, static_cast<int>(w.cols),
                x_f32_dev, static_cast<int>(w.cols),
                &beta,
                y_f32_dev + r0, static_cast<int>(w.rows));
            if (st != CUBLAS_STATUS_SUCCESS) {
                err = "cublasSgemm(fp8_batch) failed: status " + std::to_string(static_cast<int>(st));
                return false;
            }
        }
        return true;
    }
    const size_t total_vecs = static_cast<size_t>(w.rows) * (w.cols >> 4);
    dequant_fp8_to_bf16_kernel<<<static_cast<uint32_t>((total_vecs + 255u) / 256u), 256u, 0, cs>>>(
        w.data, w.row_scales, w_bf16_scratch, w.rows, w.cols);
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("dequant_fp8_to_bf16_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return gemm_bf16_batch(w_bf16_scratch, x_f32_dev, y_f32_dev, batch, w.rows, w.cols, x_bf16_scratch, stream, err);
}

bool BlasContext::gemm_mxfp8_batch(const MxFp8Matrix& w,
                                   const float* x_f32_dev,
                                   float* y_f32_dev,
                                   uint32_t batch,
                                   uint16_t* w_bf16_scratch,
                                   uint16_t* x_bf16_scratch,
                                   void* stream,
                                   std::string& err) {
    if (w.bf16_ref != nullptr) {
        return gemm_bf16_batch(w.bf16_ref, x_f32_dev, y_f32_dev, batch, w.rows, w.cols, x_bf16_scratch, stream, err);
    }
    if (w.is_nvfp4()) {
        return gemm_nvfp4_batch(w.as_nvfp4(), x_f32_dev, y_f32_dev, batch, w_bf16_scratch, x_bf16_scratch, stream, err);
    }
    if (is_sm61_) {
        if ((w.cols & 31u) != 0) {
            err = "gemm_mxfp8_batch requires cols % 32 == 0";
            return false;
        }
        auto cs = static_cast<cudaStream_t>(stream);
        void* ws_ptr = nullptr;
        uint64_t ws_cap = 0;
        if (!ensure_sm61_ws(ws_ptr, ws_cap, err)) return false;
        auto* w_f32 = static_cast<float*>(ws_ptr);
        const uint32_t r_tile = std::max<uint32_t>(1u, static_cast<uint32_t>(ws_cap / (static_cast<uint64_t>(w.cols) * sizeof(float))));
        const float alpha = 1.0f;
        const float beta = 0.0f;
        for (uint32_t r0 = 0; r0 < w.rows; r0 += r_tile) {
            const uint32_t r_cur = std::min<uint32_t>(r_tile, w.rows - r0);
            const size_t total_vecs = static_cast<size_t>(r_cur) * (w.cols >> 4);
            dequant_mxfp8_rows_to_f32_kernel<<<static_cast<uint32_t>((total_vecs + 255ull) / 256ull), 256u, 0, cs>>>(
                w.data, w.scales, w_f32, r0, r_cur, w.cols);
            const cudaError_t ce = cudaGetLastError();
            if (ce != cudaSuccess) {
                err = std::string("dequant_mxfp8_rows_to_f32_kernel: ") + cudaGetErrorString(ce);
                return false;
            }
            const cublasStatus_t st = cublasSgemm(
                static_cast<cublasHandle_t>(handle_),
                CUBLAS_OP_T, CUBLAS_OP_N,
                static_cast<int>(r_cur), static_cast<int>(batch), static_cast<int>(w.cols),
                &alpha,
                w_f32, static_cast<int>(w.cols),
                x_f32_dev, static_cast<int>(w.cols),
                &beta,
                y_f32_dev + r0, static_cast<int>(w.rows));
            if (st != CUBLAS_STATUS_SUCCESS) {
                err = "cublasSgemm(mxfp8_batch) failed: status " + std::to_string(static_cast<int>(st));
                return false;
            }
        }
        return true;
    }
    if (!dequant_mxfp8_to_bf16(w, w_bf16_scratch, stream, err)) return false;
    return gemm_bf16_batch(w_bf16_scratch, x_f32_dev, y_f32_dev, batch, w.rows, w.cols, x_bf16_scratch, stream, err);
}

bool BlasContext::gemm_nvfp4_batch(const Nvfp4Matrix& w,
                                   const float* x_f32_dev,
                                   float* y_f32_dev,
                                   uint32_t batch,
                                   uint16_t* w_bf16_scratch,
                                   uint16_t* x_bf16_scratch,
                                   void* stream,
                                   std::string& err) {
    if ((w.cols & 15u) != 0) {
        err = "gemm_nvfp4_batch requires cols % 16 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (is_sm61_) {
        void* ws_ptr = nullptr;
        uint64_t ws_cap = 0;
        if (!ensure_sm61_ws(ws_ptr, ws_cap, err)) return false;
        auto* w_f32 = static_cast<float*>(ws_ptr);
        const uint32_t r_tile = std::max<uint32_t>(1u, static_cast<uint32_t>(ws_cap / (static_cast<uint64_t>(w.cols) * sizeof(float))));
        const float alpha = 1.0f;
        const float beta = 0.0f;
        for (uint32_t r0 = 0; r0 < w.rows; r0 += r_tile) {
            const uint32_t r_cur = std::min<uint32_t>(r_tile, w.rows - r0);
            const size_t total_g = static_cast<size_t>(r_cur) * (w.cols >> 4);
            dequant_nvfp4_rows_to_f32_kernel<<<static_cast<uint32_t>((total_g + 255ull) / 256ull), 256u, 0, cs>>>(
                w.data, w.group_scales, w.row_scales, w_f32, r0, r_cur, w.cols);
            const cudaError_t ce = cudaGetLastError();
            if (ce != cudaSuccess) {
                err = std::string("dequant_nvfp4_rows_to_f32_kernel: ") + cudaGetErrorString(ce);
                return false;
            }
            const cublasStatus_t st = cublasSgemm(
                static_cast<cublasHandle_t>(handle_),
                CUBLAS_OP_T, CUBLAS_OP_N,
                static_cast<int>(r_cur), static_cast<int>(batch), static_cast<int>(w.cols),
                &alpha,
                w_f32, static_cast<int>(w.cols),
                x_f32_dev, static_cast<int>(w.cols),
                &beta,
                y_f32_dev + r0, static_cast<int>(w.rows));
            if (st != CUBLAS_STATUS_SUCCESS) {
                err = "cublasSgemm(nvfp4_batch) failed: status " + std::to_string(static_cast<int>(st));
                return false;
            }
        }
        return true;
    }
    const size_t total_g = static_cast<size_t>(w.rows) * (w.cols >> 4);
    const uint32_t grid = static_cast<uint32_t>((total_g + 255u) / 256u);
    dequant_nvfp4_to_bf16_kernel<<<grid, 256u, 0, cs>>>(
        w.data, w.group_scales, w.row_scales, w_bf16_scratch, w.rows, w.cols);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("dequant_nvfp4_to_bf16_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return gemm_bf16_batch(w_bf16_scratch, x_f32_dev, y_f32_dev, batch, w.rows, w.cols, x_bf16_scratch, stream, err);
}

bool BlasContext::gemm_q6_batch(const Q6Matrix& w,
                                const float* x_f32_dev,
                                float* y_f32_dev,
                                uint32_t batch,
                                uint16_t* w_bf16_scratch,
                                uint16_t* x_bf16_scratch,
                                void* stream,
                                std::string& err) {
    if (w.bf16_ref != nullptr) {
        return gemm_bf16_batch(w.bf16_ref, x_f32_dev, y_f32_dev, batch, w.rows, w.cols, x_bf16_scratch, stream, err);
    }
    if (w.is_nvfp4()) {
        return gemm_nvfp4_batch(w.as_nvfp4(), x_f32_dev, y_f32_dev, batch, w_bf16_scratch, x_bf16_scratch, stream, err);
    }
    if ((w.cols & 1023u) != 0) {
        err = "gemm_q6_batch requires cols % 1024 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (is_sm61_) {
        void* ws_ptr = nullptr;
        uint64_t ws_cap = 0;
        if (!ensure_sm61_ws(ws_ptr, ws_cap, err)) return false;
        auto* w_f32 = static_cast<float*>(ws_ptr);
        const uint32_t r_tile = std::max<uint32_t>(1u, static_cast<uint32_t>(ws_cap / (static_cast<uint64_t>(w.cols) * sizeof(float))));
        const float alpha = 1.0f;
        const float beta = 0.0f;
        for (uint32_t r0 = 0; r0 < w.rows; r0 += r_tile) {
            const uint32_t r_cur = std::min<uint32_t>(r_tile, w.rows - r0);
            const size_t total_16 = static_cast<size_t>(r_cur) * (w.cols >> 4);
            dequant_q6_rows_to_f32_kernel<<<static_cast<uint32_t>((total_16 + 255ull) / 256ull), 256u, 0, cs>>>(
                w.blocks, w.row_scales, w_f32, r0, r_cur, w.cols);
            const cudaError_t ce = cudaGetLastError();
            if (ce != cudaSuccess) {
                err = std::string("dequant_q6_rows_to_f32_kernel: ") + cudaGetErrorString(ce);
                return false;
            }
            const cublasStatus_t st = cublasSgemm(
                static_cast<cublasHandle_t>(handle_),
                CUBLAS_OP_T, CUBLAS_OP_N,
                static_cast<int>(r_cur), static_cast<int>(batch), static_cast<int>(w.cols),
                &alpha,
                w_f32, static_cast<int>(w.cols),
                x_f32_dev, static_cast<int>(w.cols),
                &beta,
                y_f32_dev + r0, static_cast<int>(w.rows));
            if (st != CUBLAS_STATUS_SUCCESS) {
                err = "cublasSgemm(q6_batch) failed: status " + std::to_string(static_cast<int>(st));
                return false;
            }
        }
        return true;
    }
    const size_t total_16 = static_cast<size_t>(w.rows) * (w.cols >> 4);
    const uint32_t grid = static_cast<uint32_t>((total_16 + 255u) / 256u);
    dequant_q6_to_bf16_kernel<<<grid, 256u, 0, cs>>>(
        w.blocks, w.row_scales, w_bf16_scratch, w.rows, w.cols);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("dequant_q6_to_bf16_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return gemm_bf16_batch(w_bf16_scratch, x_f32_dev, y_f32_dev, batch, w.rows, w.cols, x_bf16_scratch, stream, err);
}

bool BlasContext::dequant_q6_to_bf16(const Q6Matrix& w, uint16_t* dst_bf16, void* stream, std::string& err) {
    auto cs = static_cast<cudaStream_t>(stream);
    if (w.bf16_ref != nullptr) {
        const cudaError_t ce = cudaMemcpyAsync(
            dst_bf16, w.bf16_ref, static_cast<size_t>(w.rows) * w.cols * sizeof(uint16_t), cudaMemcpyDeviceToDevice, cs);
        if (ce != cudaSuccess) {
            err = std::string("dequant_q6_to_bf16(bf16_ref): ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }
    if (w.is_nvfp4()) {
        if ((w.cols & 15u) != 0u) {
            err = "dequant_q6_to_bf16(nvfp4) requires cols % 16 == 0";
            return false;
        }
        const size_t total_g = static_cast<size_t>(w.rows) * (w.cols >> 4);
        if (total_g == 0u) return true;
        dequant_nvfp4_to_bf16_kernel<<<static_cast<uint32_t>((total_g + 255u) / 256u), 256u, 0, cs>>>(
            w.blocks, w.nvfp4_gscales, w.row_scales, dst_bf16, w.rows, w.cols);
        const cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            err = std::string("dequant_nvfp4_to_bf16_kernel(q6): ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }
    if ((w.cols & 1023u) != 0) {
        err = "dequant_q6_to_bf16 requires cols % 1024 == 0";
        return false;
    }
    const size_t total_16 = static_cast<size_t>(w.rows) * (w.cols >> 4);
    const uint32_t grid = static_cast<uint32_t>((total_16 + 255u) / 256u);
    dequant_q6_to_bf16_kernel<<<grid, 256u, 0, cs>>>(w.blocks, w.row_scales, dst_bf16, w.rows, w.cols);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("dequant_q6_to_bf16_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool BlasContext::dequant_fp8_to_bf16(const Fp8Matrix& w, uint16_t* dst_bf16, void* stream, std::string& err) {
    auto cs = static_cast<cudaStream_t>(stream);
    if (w.bf16_ref != nullptr) {
        const cudaError_t ce = cudaMemcpyAsync(
            dst_bf16, w.bf16_ref, static_cast<size_t>(w.rows) * w.cols * sizeof(uint16_t), cudaMemcpyDeviceToDevice, cs);
        if (ce != cudaSuccess) {
            err = std::string("dequant_fp8_to_bf16(bf16_ref): ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }
    if (w.is_nvfp4()) {
        if ((w.cols & 15u) != 0u) {
            err = "dequant_fp8_to_bf16(nvfp4) requires cols % 16 == 0";
            return false;
        }
        const size_t total_g = static_cast<size_t>(w.rows) * (w.cols >> 4);
        if (total_g == 0u) return true;
        dequant_nvfp4_to_bf16_kernel<<<static_cast<uint32_t>((total_g + 255u) / 256u), 256u, 0, cs>>>(
            w.data, w.nvfp4_gscales, w.row_scales, dst_bf16, w.rows, w.cols);
        const cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            err = std::string("dequant_nvfp4_to_bf16_kernel(fp8): ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }
    if (w.is_q6_256()) {
        if ((w.cols & 255u) != 0u) {
            err = "dequant_fp8_to_bf16(q6_256) requires cols % 256 == 0";
            return false;
        }
        const size_t total = static_cast<size_t>(w.rows) * w.cols;
        if (total == 0u) return true;
        dequant_q6_256_to_bf16_kernel<<<static_cast<uint32_t>((total + 255ull) / 256ull), 256u, 0, cs>>>(
            w.data, w.row_scales, dst_bf16, w.rows, w.cols);
        const cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            err = std::string("dequant_q6_256_to_bf16_kernel: ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }
    if ((w.cols & 15u) != 0) {
        err = "dequant_fp8_to_bf16 requires cols % 16 == 0";
        return false;
    }
    const size_t total_vecs = static_cast<size_t>(w.rows) * (w.cols >> 4);
    dequant_fp8_to_bf16_kernel<<<static_cast<uint32_t>((total_vecs + 255u) / 256u), 256u, 0, cs>>>(
        w.data, w.row_scales, dst_bf16, w.rows, w.cols);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("dequant_fp8_to_bf16_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool BlasContext::dequant_mxfp8_to_bf16(const MxFp8Matrix& w, uint16_t* dst_bf16, void* stream, std::string& err) {
    auto cs = static_cast<cudaStream_t>(stream);
    if (w.bf16_ref != nullptr) {
        const cudaError_t ce = cudaMemcpyAsync(dst_bf16, w.bf16_ref, w.data_bytes() * 2ull, cudaMemcpyDeviceToDevice, cs);
        if (ce != cudaSuccess) {
            err = std::string("dequant_mxfp8_to_bf16(bf16_ref): ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }
    if (w.is_nvfp4()) {
        if ((w.cols & 15u) != 0u) {
            err = "dequant_mxfp8_to_bf16(nvfp4) requires cols % 16 == 0";
            return false;
        }
        const size_t total_g = static_cast<size_t>(w.rows) * (w.cols >> 4);
        if (total_g == 0u) return true;
        dequant_nvfp4_to_bf16_kernel<<<static_cast<uint32_t>((total_g + 255u) / 256u), 256u, 0, cs>>>(
            w.data, w.scales, w.nvfp4_rscales, dst_bf16, w.rows, w.cols);
        const cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            err = std::string("dequant_nvfp4_to_bf16_kernel(mxfp8): ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }
    if ((w.cols & 31u) != 0) {
        err = "dequant_mxfp8_to_bf16 requires cols % 32 == 0";
        return false;
    }
    const size_t total_vecs = static_cast<size_t>(w.rows) * (w.cols >> 4);
    if (total_vecs == 0) return true;
    dequant_mxfp8_to_bf16_kernel<<<static_cast<uint32_t>((total_vecs + 255u) / 256u), 256u, 0, cs>>>(
        w.data, w.scales, dst_bf16, total_vecs);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("dequant_mxfp8_to_bf16_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool BlasContext::convert_f32_to_bf16(const float* src_f32, uint16_t* dst_bf16, uint32_t numel, void* stream, std::string& err) {
    if (numel == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    f32_to_bf16_kernel<<<(numel + 1023u) / 1024u, 256u, 0, cs>>>(src_f32, dst_bf16, numel);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("f32_to_bf16_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool BlasContext::gemm_bf16_raw(const uint16_t* w_bf16_dev,
                                const uint16_t* x_bf16_dev,
                                float* y_f32_dev,
                                uint32_t batch,
                                uint32_t rows,
                                uint32_t cols,
                                void* stream,
                                std::string& err) {
    if (is_sm61_) {
        auto cs = static_cast<cudaStream_t>(stream);
        void* ws_ptr = nullptr;
        uint64_t ws_cap = 0;
        if (!ensure_sm61_ws(ws_ptr, ws_cap, err)) return false;
        const uint64_t row_bytes_f32 = static_cast<uint64_t>(cols) * sizeof(float);
        const uint64_t x_need = ((static_cast<uint64_t>(batch) * row_bytes_f32) + 255ull) & ~255ull;
        const uint64_t x_cap = std::min<uint64_t>(x_need, std::max<uint64_t>(row_bytes_f32, ws_cap / 4ull));
        const uint32_t b_tile = std::max<uint32_t>(1u, static_cast<uint32_t>(x_cap / row_bytes_f32));
        const uint64_t x_used = ((static_cast<uint64_t>(b_tile) * row_bytes_f32) + 255ull) & ~255ull;
        const uint64_t w_cap = (ws_cap > x_used) ? (ws_cap - x_used) : 0ull;
        if (w_cap < row_bytes_f32) {
            err = "BlasContext sm61 workspace too small for gemm_bf16_raw";
            return false;
        }
        auto* x_f32 = static_cast<float*>(ws_ptr);
        auto* w_f32 = reinterpret_cast<float*>(static_cast<uint8_t*>(ws_ptr) + x_used);
        const uint32_t r_tile = std::max<uint32_t>(1u, static_cast<uint32_t>(w_cap / row_bytes_f32));
        const float alpha = 1.0f;
        const float beta = 0.0f;
        for (uint32_t b0 = 0; b0 < batch; b0 += b_tile) {
            const uint32_t b_cur = std::min<uint32_t>(b_tile, batch - b0);
            const size_t x_numel = static_cast<size_t>(b_cur) * cols;
            bf16_to_f32_vec_kernel<<<static_cast<uint32_t>((x_numel + 1023ull) / 1024ull), 256u, 0, cs>>>(
                x_bf16_dev + static_cast<size_t>(b0) * cols, x_f32, x_numel);
            cudaError_t ce = cudaGetLastError();
            if (ce != cudaSuccess) {
                err = std::string("bf16_to_f32_vec_kernel(x): ") + cudaGetErrorString(ce);
                return false;
            }
            for (uint32_t r0 = 0; r0 < rows; r0 += r_tile) {
                const uint32_t r_cur = std::min<uint32_t>(r_tile, rows - r0);
                const size_t w_numel = static_cast<size_t>(r_cur) * cols;
                bf16_to_f32_vec_kernel<<<static_cast<uint32_t>((w_numel + 1023ull) / 1024ull), 256u, 0, cs>>>(
                    w_bf16_dev + static_cast<size_t>(r0) * cols, w_f32, w_numel);
                ce = cudaGetLastError();
                if (ce != cudaSuccess) {
                    err = std::string("bf16_to_f32_vec_kernel(w): ") + cudaGetErrorString(ce);
                    return false;
                }
                const cublasStatus_t st = cublasSgemm(
                    static_cast<cublasHandle_t>(handle_),
                    CUBLAS_OP_T, CUBLAS_OP_N,
                    static_cast<int>(r_cur), static_cast<int>(b_cur), static_cast<int>(cols),
                    &alpha,
                    w_f32, static_cast<int>(cols),
                    x_f32, static_cast<int>(cols),
                    &beta,
                    y_f32_dev + static_cast<size_t>(b0) * rows + r0, static_cast<int>(rows));
                if (st != CUBLAS_STATUS_SUCCESS) {
                    err = "cublasSgemm(bf16_raw) failed: status " + std::to_string(static_cast<int>(st));
                    return false;
                }
            }
        }
        return true;
    }
    if (is_sm75_) {
        auto cs = static_cast<cudaStream_t>(stream);
        void* ws_ptr = nullptr;
        uint64_t ws_cap = 0;
        if (!ensure_sm75_ws(ws_ptr, ws_cap, err)) return false;
        const uint64_t row_bytes_f16 = static_cast<uint64_t>(cols) * sizeof(uint16_t);
        const uint64_t x_need = ((static_cast<uint64_t>(batch) * row_bytes_f16) + 255ull) & ~255ull;
        const uint64_t x_cap = std::min<uint64_t>(x_need, std::max<uint64_t>(row_bytes_f16, ws_cap / 4ull));
        const uint32_t b_tile = std::max<uint32_t>(1u, static_cast<uint32_t>(x_cap / row_bytes_f16));
        const uint64_t x_used = ((static_cast<uint64_t>(b_tile) * row_bytes_f16) + 255ull) & ~255ull;
        const uint64_t w_cap = (ws_cap > x_used) ? (ws_cap - x_used) : 0ull;
        if (w_cap < row_bytes_f16) {
            err = "BlasContext sm75 workspace too small for gemm_bf16_raw";
            return false;
        }
        auto* x_f16 = static_cast<uint16_t*>(ws_ptr);
        auto* w_f16 = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(ws_ptr) + x_used);
        const uint32_t r_tile = std::max<uint32_t>(1u, static_cast<uint32_t>(w_cap / row_bytes_f16));
        const float alpha = 1.0f;
        const float beta = 0.0f;
        for (uint32_t b0 = 0; b0 < batch; b0 += b_tile) {
            const uint32_t b_cur = std::min<uint32_t>(b_tile, batch - b0);
            const size_t x_numel = static_cast<size_t>(b_cur) * cols;
            bf16_to_f16_clamped_kernel<<<static_cast<uint32_t>((x_numel + 1023ull) / 1024ull), 256u, 0, cs>>>(
                x_bf16_dev + static_cast<size_t>(b0) * cols, x_f16, x_numel);
            cudaError_t ce = cudaGetLastError();
            if (ce != cudaSuccess) {
                err = std::string("bf16_to_f16_clamped_kernel(x): ") + cudaGetErrorString(ce);
                return false;
            }
            for (uint32_t r0 = 0; r0 < rows; r0 += r_tile) {
                const uint32_t r_cur = std::min<uint32_t>(r_tile, rows - r0);
                const size_t w_numel = static_cast<size_t>(r_cur) * cols;
                bf16_to_f16_clamped_kernel<<<static_cast<uint32_t>((w_numel + 1023ull) / 1024ull), 256u, 0, cs>>>(
                    w_bf16_dev + static_cast<size_t>(r0) * cols, w_f16, w_numel);
                ce = cudaGetLastError();
                if (ce != cudaSuccess) {
                    err = std::string("bf16_to_f16_clamped_kernel(w): ") + cudaGetErrorString(ce);
                    return false;
                }
                const cublasStatus_t st = cublasGemmEx(
                    static_cast<cublasHandle_t>(handle_),
                    CUBLAS_OP_T, CUBLAS_OP_N,
                    static_cast<int>(r_cur), static_cast<int>(b_cur), static_cast<int>(cols),
                    &alpha,
                    w_f16, CUDA_R_16F, static_cast<int>(cols),
                    x_f16, CUDA_R_16F, static_cast<int>(cols),
                    &beta,
                    y_f32_dev + static_cast<size_t>(b0) * rows + r0, CUDA_R_32F, static_cast<int>(rows),
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (st != CUBLAS_STATUS_SUCCESS) {
                    err = "cublasGemmEx(sm75_fp16_raw) failed: status " + std::to_string(static_cast<int>(st));
                    return false;
                }
            }
        }
        return true;
    }
    (void) stream;  // handle_ is bound to stream_ in init()
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t st = cublasGemmEx(
        static_cast<cublasHandle_t>(handle_),
        CUBLAS_OP_T, CUBLAS_OP_N,
        static_cast<int>(rows), static_cast<int>(batch), static_cast<int>(cols),
        &alpha,
        w_bf16_dev, CUDA_R_16BF, static_cast<int>(cols),
        x_bf16_dev, CUDA_R_16BF, static_cast<int>(cols),
        &beta,
        y_f32_dev, CUDA_R_32F, static_cast<int>(rows),
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        err = "cublasGemmEx(bf16_raw) failed: status " + std::to_string(static_cast<int>(st));
        return false;
    }
    return true;
}

bool BlasContext::gemm_bf16_raw_to_bf16(const uint16_t* w_bf16_dev,
                                        const uint16_t* x_bf16_dev,
                                        uint16_t* y_bf16_dev,
                                        uint32_t batch,
                                        uint32_t rows,
                                        uint32_t cols,
                                        void* stream,
                                        std::string& err) {
    if (is_sm61_) {
        auto cs = static_cast<cudaStream_t>(stream);
        void* ws_ptr = nullptr;
        uint64_t ws_cap = 0;
        if (!ensure_sm61_ws(ws_ptr, ws_cap, err)) return false;
        const uint64_t x_row_b = static_cast<uint64_t>(cols) * sizeof(float);
        const uint64_t y_row_b = static_cast<uint64_t>(rows) * sizeof(float);
        const uint64_t per_b = x_row_b + y_row_b;
        const uint64_t xy_cap = std::max<uint64_t>(per_b + 512ull, ws_cap / 2ull);
        const uint32_t b_tile = std::max<uint32_t>(1u, static_cast<uint32_t>((xy_cap - 512ull) / per_b));
        const uint64_t x_used = ((static_cast<uint64_t>(b_tile) * x_row_b) + 255ull) & ~255ull;
        const uint64_t y_used = ((static_cast<uint64_t>(b_tile) * y_row_b) + 255ull) & ~255ull;
        const uint64_t w_cap = (ws_cap > x_used + y_used) ? (ws_cap - x_used - y_used) : 0ull;
        if (w_cap < x_row_b) {
            err = "BlasContext sm61 workspace too small for gemm_bf16_raw_to_bf16";
            return false;
        }
        auto* x_f32 = static_cast<float*>(ws_ptr);
        auto* y_f32 = reinterpret_cast<float*>(static_cast<uint8_t*>(ws_ptr) + x_used);
        auto* w_f32 = reinterpret_cast<float*>(static_cast<uint8_t*>(ws_ptr) + x_used + y_used);
        const uint32_t r_tile = std::max<uint32_t>(1u, static_cast<uint32_t>(w_cap / x_row_b));
        const float alpha = 1.0f;
        const float beta = 0.0f;
        for (uint32_t b0 = 0; b0 < batch; b0 += b_tile) {
            const uint32_t b_cur = std::min<uint32_t>(b_tile, batch - b0);
            const size_t x_numel = static_cast<size_t>(b_cur) * cols;
            bf16_to_f32_vec_kernel<<<static_cast<uint32_t>((x_numel + 1023ull) / 1024ull), 256u, 0, cs>>>(
                x_bf16_dev + static_cast<size_t>(b0) * cols, x_f32, x_numel);
            cudaError_t ce = cudaGetLastError();
            if (ce != cudaSuccess) {
                err = std::string("bf16_to_f32_vec_kernel(x): ") + cudaGetErrorString(ce);
                return false;
            }
            for (uint32_t r0 = 0; r0 < rows; r0 += r_tile) {
                const uint32_t r_cur = std::min<uint32_t>(r_tile, rows - r0);
                const size_t w_numel = static_cast<size_t>(r_cur) * cols;
                bf16_to_f32_vec_kernel<<<static_cast<uint32_t>((w_numel + 1023ull) / 1024ull), 256u, 0, cs>>>(
                    w_bf16_dev + static_cast<size_t>(r0) * cols, w_f32, w_numel);
                ce = cudaGetLastError();
                if (ce != cudaSuccess) {
                    err = std::string("bf16_to_f32_vec_kernel(w): ") + cudaGetErrorString(ce);
                    return false;
                }
                const cublasStatus_t st = cublasSgemm(
                    static_cast<cublasHandle_t>(handle_),
                    CUBLAS_OP_T, CUBLAS_OP_N,
                    static_cast<int>(r_cur), static_cast<int>(b_cur), static_cast<int>(cols),
                    &alpha,
                    w_f32, static_cast<int>(cols),
                    x_f32, static_cast<int>(cols),
                    &beta,
                    y_f32 + r0, static_cast<int>(rows));
                if (st != CUBLAS_STATUS_SUCCESS) {
                    err = "cublasSgemm(bf16_raw_to_bf16) failed: status " + std::to_string(static_cast<int>(st));
                    return false;
                }
            }
            const uint32_t y_numel = b_cur * rows;
            f32_to_bf16_kernel<<<(y_numel + 1023u) / 1024u, 256u, 0, cs>>>(
                y_f32, y_bf16_dev + static_cast<size_t>(b0) * rows, y_numel);
            ce = cudaGetLastError();
            if (ce != cudaSuccess) {
                err = std::string("f32_to_bf16_kernel(y): ") + cudaGetErrorString(ce);
                return false;
            }
        }
        return true;
    }
    if (is_sm75_) {
        auto cs = static_cast<cudaStream_t>(stream);
        void* ws_ptr = nullptr;
        uint64_t ws_cap = 0;
        if (!ensure_sm75_ws(ws_ptr, ws_cap, err)) return false;
        const uint64_t x_row_b = static_cast<uint64_t>(cols) * sizeof(uint16_t);
        const uint64_t y_row_b = static_cast<uint64_t>(rows) * sizeof(float);
        const uint64_t per_b = x_row_b + y_row_b;
        const uint64_t xy_cap = std::max<uint64_t>(per_b + 512ull, ws_cap / 2ull);
        const uint32_t b_tile = std::max<uint32_t>(1u, static_cast<uint32_t>((xy_cap - 512ull) / per_b));
        const uint64_t x_used = ((static_cast<uint64_t>(b_tile) * x_row_b) + 255ull) & ~255ull;
        const uint64_t y_used = ((static_cast<uint64_t>(b_tile) * y_row_b) + 255ull) & ~255ull;
        const uint64_t w_cap = (ws_cap > x_used + y_used) ? (ws_cap - x_used - y_used) : 0ull;
        if (w_cap < x_row_b) {
            err = "BlasContext sm75 workspace too small for gemm_bf16_raw_to_bf16";
            return false;
        }
        auto* x_f16 = static_cast<uint16_t*>(ws_ptr);
        auto* y_f32 = reinterpret_cast<float*>(static_cast<uint8_t*>(ws_ptr) + x_used);
        auto* w_f16 = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(ws_ptr) + x_used + y_used);
        const uint32_t r_tile = std::max<uint32_t>(1u, static_cast<uint32_t>(w_cap / x_row_b));
        const float alpha = 1.0f;
        const float beta = 0.0f;
        for (uint32_t b0 = 0; b0 < batch; b0 += b_tile) {
            const uint32_t b_cur = std::min<uint32_t>(b_tile, batch - b0);
            const size_t x_numel = static_cast<size_t>(b_cur) * cols;
            bf16_to_f16_clamped_kernel<<<static_cast<uint32_t>((x_numel + 1023ull) / 1024ull), 256u, 0, cs>>>(
                x_bf16_dev + static_cast<size_t>(b0) * cols, x_f16, x_numel);
            cudaError_t ce = cudaGetLastError();
            if (ce != cudaSuccess) {
                err = std::string("bf16_to_f16_clamped_kernel(x): ") + cudaGetErrorString(ce);
                return false;
            }
            for (uint32_t r0 = 0; r0 < rows; r0 += r_tile) {
                const uint32_t r_cur = std::min<uint32_t>(r_tile, rows - r0);
                const size_t w_numel = static_cast<size_t>(r_cur) * cols;
                bf16_to_f16_clamped_kernel<<<static_cast<uint32_t>((w_numel + 1023ull) / 1024ull), 256u, 0, cs>>>(
                    w_bf16_dev + static_cast<size_t>(r0) * cols, w_f16, w_numel);
                ce = cudaGetLastError();
                if (ce != cudaSuccess) {
                    err = std::string("bf16_to_f16_clamped_kernel(w): ") + cudaGetErrorString(ce);
                    return false;
                }
                const cublasStatus_t st = cublasGemmEx(
                    static_cast<cublasHandle_t>(handle_),
                    CUBLAS_OP_T, CUBLAS_OP_N,
                    static_cast<int>(r_cur), static_cast<int>(b_cur), static_cast<int>(cols),
                    &alpha,
                    w_f16, CUDA_R_16F, static_cast<int>(cols),
                    x_f16, CUDA_R_16F, static_cast<int>(cols),
                    &beta,
                    y_f32 + r0, CUDA_R_32F, static_cast<int>(rows),
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (st != CUBLAS_STATUS_SUCCESS) {
                    err = "cublasGemmEx(sm75_fp16_raw_to_bf16) failed: status " + std::to_string(static_cast<int>(st));
                    return false;
                }
            }
            const uint32_t y_numel = b_cur * rows;
            f32_to_bf16_kernel<<<(y_numel + 1023u) / 1024u, 256u, 0, cs>>>(
                y_f32, y_bf16_dev + static_cast<size_t>(b0) * rows, y_numel);
            ce = cudaGetLastError();
            if (ce != cudaSuccess) {
                err = std::string("f32_to_bf16_kernel(sm75 y): ") + cudaGetErrorString(ce);
                return false;
            }
        }
        return true;
    }
    (void) stream;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t st = cublasGemmEx(
        static_cast<cublasHandle_t>(handle_),
        CUBLAS_OP_T, CUBLAS_OP_N,
        static_cast<int>(rows), static_cast<int>(batch), static_cast<int>(cols),
        &alpha,
        w_bf16_dev, CUDA_R_16BF, static_cast<int>(cols),
        x_bf16_dev, CUDA_R_16BF, static_cast<int>(cols),
        &beta,
        y_bf16_dev, CUDA_R_16BF, static_cast<int>(rows),
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        err = "cublasGemmEx(bf16_raw_to_bf16) failed: status " + std::to_string(static_cast<int>(st));
        return false;
    }
    return true;
}

bool BlasContext::dequant_q6_to_fp8(const Q6Matrix& w, uint8_t* dst_fp8, void* stream, std::string& err) {
    if (w.rows == 0u || w.cols == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    if (w.is_nvfp4()) {
        if ((w.cols & 15u) != 0u) {
            err = "dequant_q6_to_fp8(nvfp4) requires cols % 16 == 0";
            return false;
        }
        const size_t total_g = static_cast<size_t>(w.rows) * (w.cols >> 4);
        const uint32_t grid = static_cast<uint32_t>((total_g + 255u) / 256u);
        // Scale by kQ6ToFp8Scale so caller's gemm_fp8_raw(w_fp8, w.row_scales, ..., kQ6Fp8Alpha) recovers exact e2m1*gs*rscale!
        dequant_nvfp4_to_fp8_kernel<<<grid, 256u, 0, cs>>>(
            w.blocks, w.nvfp4_gscales, nullptr, dst_fp8, nullptr, kQ6ToFp8Scale, 1.0f, w.rows, w.cols);
        const cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            err = std::string("dequant_nvfp4_to_fp8_kernel(q6): ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }
    if ((w.cols & 1023u) != 0u) {
        err = "dequant_q6_to_fp8 requires cols % 1024 == 0";
        return false;
    }
    const size_t total_16 = static_cast<size_t>(w.rows) * (w.cols >> 4);
    const uint32_t grid = static_cast<uint32_t>((total_16 + 255u) / 256u);
    dequant_q6_to_fp8_kernel<<<grid, 256u, 0, cs>>>(w.blocks, dst_fp8, w.rows, w.cols);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("dequant_q6_to_fp8_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool BlasContext::dequant_mxfp8_to_fp8(const MxFp8Matrix& w,
                                       uint8_t* dst_fp8,
                                       float* dst_row_scales,
                                       void* stream,
                                       std::string& err) {
    if (w.rows == 0u || w.cols == 0u) return true;
    if (w.bf16_ref != nullptr) {
        return quantize_bf16_to_fp8_rowwise(w.bf16_ref, dst_fp8, dst_row_scales, w.rows, w.cols, stream, err);
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (w.is_nvfp4()) {
        if ((w.cols & 15u) != 0u) {
            err = "dequant_mxfp8_to_fp8(nvfp4) requires cols % 16 == 0";
            return false;
        }
        const size_t total_g = static_cast<size_t>(w.rows) * (w.cols >> 4);
        const uint32_t grid = static_cast<uint32_t>((total_g + 255u) / 256u);
        // (e2m1 * gs / 6.0f) fits strictly inside [-448, +448]; dst_row_scales[r] = rscale[r] * 6.0f recovers exact product!
        dequant_nvfp4_to_fp8_kernel<<<grid, 256u, 0, cs>>>(
            w.data, w.scales, w.nvfp4_rscales, dst_fp8, dst_row_scales, 1.0f / 6.0f, 6.0f, w.rows, w.cols);
        const cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            err = std::string("dequant_nvfp4_to_fp8_kernel(mxfp8): ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }
    if ((w.cols & 31u) != 0u) {
        err = "dequant_mxfp8_to_fp8 requires cols % 32 == 0";
        return false;
    }
    dequant_mxfp8_to_fp8_kernel<<<w.rows, 128u, 0, cs>>>(w.data, w.scales, dst_fp8, dst_row_scales, w.rows, w.cols);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("dequant_mxfp8_to_fp8_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool BlasContext::quantize_f32_to_fp8_rowwise(const float* src_f32,
                                              uint8_t* dst_fp8,
                                              float* dst_row_scales,
                                              uint32_t rows,
                                              uint32_t cols,
                                              void* stream,
                                              std::string& err) {
    if (rows == 0u || cols == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    if (cols == 256u) {
        quantize_f32_to_fp8_warp_kernel<2, false><<<(rows + 7u) / 8u, 256u, 0, cs>>>(
            src_f32, dst_fp8, dst_row_scales, rows, cols, 1.0f);
    } else if (cols == 512u) {
        quantize_f32_to_fp8_warp_kernel<4, false><<<(rows + 7u) / 8u, 256u, 0, cs>>>(
            src_f32, dst_fp8, dst_row_scales, rows, cols, 1.0f);
    } else {
        quantize_f32_to_fp8_block_kernel<false><<<rows, 256u, 0, cs>>>(
            src_f32, dst_fp8, dst_row_scales, rows, cols, 1.0f);
    }
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("quantize_f32_to_fp8_rowwise: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

__global__ void quantize_f32_to_fp8_and_bf16_kernel(const float* __restrict__ src,
                                                    uint8_t* __restrict__ dst_fp8,
                                                    float* __restrict__ dst_scales,
                                                    uint16_t* __restrict__ dst_bf16,
                                                    uint32_t rows,
                                                    uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const float* row_in = src + static_cast<size_t>(row) * cols;
    uint8_t* row_fp8 = dst_fp8 + static_cast<size_t>(row) * cols;
    uint16_t* row_bf16 = dst_bf16 + static_cast<size_t>(row) * cols;

    if (cols == 2048u || cols == 4096u) {
        const float4* in4 = reinterpret_cast<const float4*>(row_in);
        uint32_t* out_fp8 = reinterpret_cast<uint32_t*>(row_fp8);
        uint2* out_bf16 = reinterpret_cast<uint2*>(row_bf16);
        float4 v[4];
        const uint32_t iters = (cols == 2048u) ? 2u : 4u;
        float amax = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (i < iters) {
                const float4 f = in4[i * 256u + tid];
                v[i] = f;
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
                const __nv_bfloat162_raw r0 = __floats2bfloat162_rn(f.x, f.y);
                const __nv_bfloat162_raw r1 = __floats2bfloat162_rn(f.z, f.w);
                out_bf16[i * 256u + tid] = make_uint2(
                    static_cast<uint32_t>(r0.x) | (static_cast<uint32_t>(r0.y) << 16u),
                    static_cast<uint32_t>(r1.x) | (static_cast<uint32_t>(r1.y) << 16u));
            }
        }
        amax = warp_max_f32(amax);
        __shared__ float smem[8];
        if ((tid & 31u) == 0u) smem[tid >> 5] = amax;
        __syncthreads();
        if (tid < 32u) {
            float m = (tid < 8u) ? smem[tid] : 0.0f;
            m = warp_max_f32(m);
            if (tid == 0u) smem[0] = m;
        }
        __syncthreads();
        const float rmax = smem[0];
        const float scale = (rmax > 0.0f) ? fmaxf(rmax * (1.0f / kFp8E4M3Max), 1e-30f) : 1.0f;
        const float inv = (rmax > 0.0f) ? (1.0f / scale) : 0.0f;
        if (tid == 0u) dst_scales[row] = scale;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (i < iters) {
                const float4 f = v[i];
                out_fp8[i * 256u + tid] = pack_f32x4_to_fp8x4(f.x * inv, f.y * inv, f.z * inv, f.w * inv);
            }
        }
        return;
    }

    float amax = 0.0f;
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        const float f = row_in[c];
        amax = fmaxf(amax, fabsf(f));
        const __nv_bfloat16 bv = __float2bfloat16(f);
        row_bf16[c] = *reinterpret_cast<const uint16_t*>(&bv);
    }
    amax = warp_max_f32(amax);
    __shared__ float smem[8];
    if ((tid & 31u) == 0u) smem[tid >> 5] = amax;
    __syncthreads();
    if (tid < 32u) {
        float m = (tid < 8u) ? smem[tid] : 0.0f;
        m = warp_max_f32(m);
        if (tid == 0u) smem[0] = m;
    }
    __syncthreads();
    const float rmax = smem[0];
    const float scale = (rmax > 0.0f) ? fmaxf(rmax * (1.0f / kFp8E4M3Max), 1e-30f) : 1.0f;
    const float inv = (rmax > 0.0f) ? (1.0f / scale) : 0.0f;
    if (tid == 0u) dst_scales[row] = scale;
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        row_fp8[c] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(row_in[c] * inv, __NV_SATFINITE, __NV_E4M3));
    }
}

bool BlasContext::quantize_f32_to_fp8_and_bf16(const float* src_f32,
                                               uint8_t* dst_fp8,
                                               float* dst_row_scales,
                                               uint16_t* dst_bf16,
                                               uint32_t rows,
                                               uint32_t cols,
                                               void* stream,
                                               std::string& err) {
    if (rows == 0u || cols == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    quantize_f32_to_fp8_and_bf16_kernel<<<rows, 256u, 0, cs>>>(src_f32, dst_fp8, dst_row_scales, dst_bf16, rows, cols);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("quantize_f32_to_fp8_and_bf16: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool BlasContext::quantize_bf16_to_fp8_rowwise(const uint16_t* src_bf16,
                                               uint8_t* dst_fp8,
                                               float* dst_row_scales,
                                               uint32_t rows,
                                               uint32_t cols,
                                               void* stream,
                                               std::string& err) {
    if (rows == 0u || cols == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    quantize_bf16_to_fp8_block_kernel<<<rows, 256u, 0, cs>>>(src_bf16, dst_fp8, dst_row_scales, rows, cols);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("quantize_bf16_to_fp8_rowwise: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool BlasContext::silu_scale_quantize_f32_to_fp8(const float* src_f32,
                                                 uint8_t* dst_fp8,
                                                 float* dst_row_scales,
                                                 uint32_t rows,
                                                 uint32_t cols,
                                                 float mul,
                                                 void* stream,
                                                 std::string& err) {
    if (rows == 0u || cols == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    if (cols == 256u) {
        quantize_f32_to_fp8_warp_kernel<2, true><<<(rows + 7u) / 8u, 256u, 0, cs>>>(
            src_f32, dst_fp8, dst_row_scales, rows, cols, mul);
    } else if (cols == 512u) {
        quantize_f32_to_fp8_warp_kernel<4, true><<<(rows + 7u) / 8u, 256u, 0, cs>>>(
            src_f32, dst_fp8, dst_row_scales, rows, cols, mul);
    } else {
        quantize_f32_to_fp8_block_kernel<true><<<rows, 256u, 0, cs>>>(
            src_f32, dst_fp8, dst_row_scales, rows, cols, mul);
    }
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("silu_scale_quantize_f32_to_fp8: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool BlasContext::fill_f32(float* dst_f32, float value, uint32_t count, void* stream, std::string& err) {
    if (count == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    fill_f32_kernel<<<(count + 255u) / 256u, 256u, 0, cs>>>(dst_f32, value, count);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("fill_f32_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool BlasContext::gemm_fp8_impl(const uint8_t* w_fp8_dev,
                                const float* w_row_scales_dev,
                                const uint8_t* x_fp8_dev,
                                const float* x_tok_scales_dev,
                                void* y_dev,
                                bool out_bf16,
                                uint32_t batch,
                                uint32_t rows,
                                uint32_t cols,
                                float alpha,
                                void* stream,
                                std::string& err) {
    if (batch == 0u || rows == 0u || cols == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);

    // Phase 14A: Transparent cached NVFP4 -> FP8 unpack for NVFP4-backed Fp8Matrix weights (e.g. hc.up in prefill).
    // Dequantizes ONCE per weight matrix across all prefill tiles (~6 us for 2 MiB hc.up, zero overhead when disabled!).
    if (fp8_nvfp4_has_any()) {
        Fp8Nvfp4Desc desc{};
        if (fp8_nvfp4_lookup(w_fp8_dev, desc) && desc.rows == rows && desc.cols == cols && (cols & 15u) == 0u) {
            const uint64_t need_bytes = static_cast<uint64_t>(rows) * cols;
            if (nvfp4_fp8_cache_dev_ == nullptr || nvfp4_fp8_cache_cap_ < need_bytes) {
                if (nvfp4_fp8_cache_dev_ != nullptr) {
                    cudaFree(nvfp4_fp8_cache_dev_);
                    nvfp4_fp8_cache_dev_ = nullptr;
                    nvfp4_fp8_cache_cap_ = 0;
                }
                const cudaError_t me = cudaMalloc(&nvfp4_fp8_cache_dev_, static_cast<size_t>(need_bytes));
                if (me != cudaSuccess) {
                    err = std::string("BlasContext nvfp4_fp8_cache alloc: ") + cudaGetErrorString(me);
                    return false;
                }
                nvfp4_fp8_cache_cap_ = need_bytes;
                nvfp4_fp8_cache_src_ = nullptr;
                nvfp4_fp8_cache_gen_ = 0;
            }
            if (nvfp4_fp8_cache_src_ != w_fp8_dev || nvfp4_fp8_cache_stream_ != stream ||
                nvfp4_fp8_cache_gen_ != desc.generation) {
                if (desc.is_q6_256) {
                    const size_t total = static_cast<size_t>(rows) * cols;
                    const uint32_t grid = static_cast<uint32_t>((total + 255ull) / 256ull);
                    dequant_q6_256_to_fp8_kernel<<<grid, 256u, 0, cs>>>(
                        desc.data, nvfp4_fp8_cache_dev_, kQ6ToFp8Scale, rows, cols);
                    const cudaError_t ce = cudaGetLastError();
                    if (ce != cudaSuccess) {
                        err = std::string("dequant_q6_256_to_fp8_kernel(fp8_raw): ") + cudaGetErrorString(ce);
                        return false;
                    }
                } else {
                    const size_t total_g = static_cast<size_t>(rows) * (cols >> 4);
                    const uint32_t grid = static_cast<uint32_t>((total_g + 255u) / 256u);
                    dequant_nvfp4_to_fp8_kernel<<<grid, 256u, 0, cs>>>(
                        desc.data, desc.group_scales, nullptr, nvfp4_fp8_cache_dev_, nullptr,
                        1.0f / 6.0f, 1.0f, rows, cols);
                    const cudaError_t ce = cudaGetLastError();
                    if (ce != cudaSuccess) {
                        err = std::string("dequant_nvfp4_to_fp8_kernel(fp8_raw): ") + cudaGetErrorString(ce);
                        return false;
                    }
                }
                nvfp4_fp8_cache_src_ = w_fp8_dev;
                nvfp4_fp8_cache_stream_ = stream;
                nvfp4_fp8_cache_gen_ = desc.generation;
            }
            w_fp8_dev = nvfp4_fp8_cache_dev_;
            alpha *= desc.is_q6_256 ? kQ6Fp8Alpha : 6.0f;
        }
    }

    const bool ptrs_16b =
        ((reinterpret_cast<uintptr_t>(w_fp8_dev) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(x_fp8_dev) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(y_dev) & 15u) == 0u);
    const bool scales_16b =
        ((reinterpret_cast<uintptr_t>(w_row_scales_dev) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(x_tok_scales_dev) & 15u) == 0u);
    const bool has_w_sc = (w_row_scales_dev != nullptr);
    const bool has_x_sc = (x_tok_scales_dev != nullptr);

    const bool can_lt = fp8_tc_supported() && lt_cache_ != nullptr && ptrs_16b &&
                        ((rows & 15u) == 0u) && ((cols & 15u) == 0u);

    if (can_lt) {
        const uint8_t scale_kind = (!has_w_sc && !has_x_sc)
                                       ? 0u
                                       : ((has_w_sc && has_x_sc && scales_16b) ? 1u : 2u);
        auto* cache = static_cast<Fp8PlanCache*>(lt_cache_);
        Fp8PlanEntry* plan = nullptr;
        for (auto& e : cache->entries) {
            if (e.m == rows && e.n == batch && e.k == cols &&
                e.out_bf16 == static_cast<uint8_t>(out_bf16) &&
                e.scale_kind == scale_kind && e.ws_bytes == ws_bytes_) {
                plan = &e;
                break;
            }
        }
        if (plan == nullptr) {
            Fp8PlanEntry ne{};
            ne.m = rows;
            ne.n = batch;
            ne.k = cols;
            ne.out_bf16 = static_cast<uint8_t>(out_bf16);
            ne.scale_kind = scale_kind;
            ne.ws_bytes = ws_bytes_;
            auto lth = static_cast<cublasLtHandle_t>(lt_handle_);

            if (scale_kind == 1u &&
                try_create_lt_fp8_plan(lth, rows, batch, cols, out_bf16, /*use_outer_vec=*/true,
                                       w_row_scales_dev, x_tok_scales_dev, ws_bytes_, ne)) {
                ne.mode = Fp8PlanMode::kOuterVec;
            } else if (try_create_lt_fp8_plan(lth, rows, batch, cols, out_bf16, /*use_outer_vec=*/false,
                                              nullptr, nullptr, ws_bytes_, ne)) {
                ne.mode = (scale_kind == 0u) ? Fp8PlanMode::kScalar : Fp8PlanMode::kScalarPostScale;
            } else {
                ne.mode = Fp8PlanMode::kFallback;
            }
            cache->entries.push_back(ne);
            plan = &cache->entries.back();
        }

        if (plan->mode != Fp8PlanMode::kFallback) {
            auto lth = static_cast<cublasLtHandle_t>(lt_handle_);
            if (plan->mode == Fp8PlanMode::kOuterVec) {
                cublasStatus_t st_a = cublasLtMatmulDescSetAttribute(
                    plan->op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_row_scales_dev, sizeof(w_row_scales_dev));
                cublasStatus_t st_b = cublasLtMatmulDescSetAttribute(
                    plan->op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &x_tok_scales_dev, sizeof(x_tok_scales_dev));
                if (st_a != CUBLAS_STATUS_SUCCESS || st_b != CUBLAS_STATUS_SUCCESS) {
                    err = "cublasLtMatmulDescSetAttribute(scale pointers) failed";
                    return false;
                }
            }
            const float lt_alpha = (plan->mode == Fp8PlanMode::kScalarPostScale) ? 1.0f : alpha;
            const float lt_beta = 0.0f;
            const cublasStatus_t st = cublasLtMatmul(
                lth, plan->op_desc,
                &lt_alpha,
                w_fp8_dev, plan->a_desc,
                x_fp8_dev, plan->b_desc,
                &lt_beta,
                y_dev, plan->c_desc,
                y_dev, plan->c_desc,
                &plan->algo,
                ws_dev_, static_cast<size_t>(ws_bytes_),
                cs);
            if (st != CUBLAS_STATUS_SUCCESS) {
                err = "cublasLtMatmul(fp8) failed: status " + std::to_string(static_cast<int>(st)) +
                      " (m=" + std::to_string(rows) + ", n=" + std::to_string(batch) +
                      ", k=" + std::to_string(cols) + ", mode=" + std::to_string(static_cast<int>(plan->mode)) + ")";
                return false;
            }
            if (plan->mode == Fp8PlanMode::kScalarPostScale) {
                const size_t work = ((rows & 3u) == 0u)
                                        ? (static_cast<size_t>(batch) * (rows >> 2))
                                        : (static_cast<size_t>(batch) * rows);
                const uint32_t grid = static_cast<uint32_t>((work + 255u) / 256u);
                if (out_bf16) {
                    apply_outer_scales_bf16_kernel<<<grid, 256u, 0, cs>>>(
                        static_cast<uint16_t*>(y_dev), w_row_scales_dev, x_tok_scales_dev, alpha, batch, rows);
                } else {
                    apply_outer_scales_f32_kernel<<<grid, 256u, 0, cs>>>(
                        static_cast<float*>(y_dev), w_row_scales_dev, x_tok_scales_dev, alpha, batch, rows);
                }
                const cudaError_t ce = cudaGetLastError();
                if (ce != cudaSuccess) {
                    err = std::string("apply_outer_scales: ") + cudaGetErrorString(ce);
                    return false;
                }
            }
            return true;
        }
    }

    // Tier-3 universal fallback kernel (handles odd/unaligned tail tiles and < sm_89 GPUs cleanly).
    const dim3 grid((rows + 3u) / 4u, batch);
    if (out_bf16) {
        fp8_gemm_fallback_kernel<true><<<grid, 128u, 0, cs>>>(
            w_fp8_dev, w_row_scales_dev, x_fp8_dev, x_tok_scales_dev, y_dev, batch, rows, cols, alpha);
    } else {
        fp8_gemm_fallback_kernel<false><<<grid, 128u, 0, cs>>>(
            w_fp8_dev, w_row_scales_dev, x_fp8_dev, x_tok_scales_dev, y_dev, batch, rows, cols, alpha);
    }
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("fp8_gemm_fallback_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool BlasContext::gemm_fp8_raw(const uint8_t* w_fp8_dev,
                               const float* w_row_scales_dev,
                               const uint8_t* x_fp8_dev,
                               const float* x_tok_scales_dev,
                               float* y_f32_dev,
                               uint32_t batch,
                               uint32_t rows,
                               uint32_t cols,
                               float alpha,
                               void* stream,
                               std::string& err) {
    return gemm_fp8_impl(w_fp8_dev, w_row_scales_dev, x_fp8_dev, x_tok_scales_dev,
                         y_f32_dev, /*out_bf16=*/false, batch, rows, cols, alpha, stream, err);
}

bool BlasContext::gemm_fp8_raw_to_bf16(const uint8_t* w_fp8_dev,
                                       const float* w_row_scales_dev,
                                       const uint8_t* x_fp8_dev,
                                       const float* x_tok_scales_dev,
                                       uint16_t* y_bf16_dev,
                                       uint32_t batch,
                                       uint32_t rows,
                                       uint32_t cols,
                                       float alpha,
                                       void* stream,
                                       std::string& err) {
    return gemm_fp8_impl(w_fp8_dev, w_row_scales_dev, x_fp8_dev, x_tok_scales_dev,
                         y_bf16_dev, /*out_bf16=*/true, batch, rows, cols, alpha, stream, err);
}

bool BlasContext::dequant_q6_to_f32(const Q6Matrix& w, float* dst_f32, void* stream, std::string& err) {
    if (w.bf16_ref != nullptr) {
        return convert_bf16_to_f32(w.bf16_ref, dst_f32, w.rows * w.cols, stream, err);
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (w.is_nvfp4()) {
        if ((w.cols & 15u) != 0u) {
            err = "dequant_q6_to_f32(nvfp4) requires cols % 16 == 0";
            return false;
        }
        const size_t total_g = static_cast<size_t>(w.rows) * (w.cols >> 4);
        if (total_g == 0u) return true;
        dequant_nvfp4_rows_to_f32_kernel<<<static_cast<uint32_t>((total_g + 255ull) / 256ull), 256u, 0, cs>>>(
            w.blocks, w.nvfp4_gscales, w.row_scales, dst_f32, 0u, w.rows, w.cols);
        const cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            err = std::string("dequant_nvfp4_rows_to_f32_kernel(q6): ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }
    if ((w.cols & 1023u) != 0) {
        err = "dequant_q6_to_f32 requires cols % 1024 == 0";
        return false;
    }
    const uint32_t n16 = w.cols >> 4;
    const size_t total_16 = static_cast<size_t>(w.rows) * n16;
    dequant_q6_rows_to_f32_kernel<<<static_cast<uint32_t>((total_16 + 255ull) / 256ull), 256u, 0, cs>>>(
        w.blocks, w.row_scales, dst_f32, 0u, w.rows, w.cols);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("dequant_q6_rows_to_f32_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool BlasContext::dequant_fp8_to_f32(const Fp8Matrix& w, float* dst_f32, void* stream, std::string& err) {
    if (w.bf16_ref != nullptr) {
        return convert_bf16_to_f32(w.bf16_ref, dst_f32, w.rows * w.cols, stream, err);
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (w.is_nvfp4()) {
        if ((w.cols & 15u) != 0u) {
            err = "dequant_fp8_to_f32(nvfp4) requires cols % 16 == 0";
            return false;
        }
        const size_t total_g = static_cast<size_t>(w.rows) * (w.cols >> 4);
        if (total_g == 0u) return true;
        dequant_nvfp4_rows_to_f32_kernel<<<static_cast<uint32_t>((total_g + 255ull) / 256ull), 256u, 0, cs>>>(
            w.data, w.nvfp4_gscales, w.row_scales, dst_f32, 0u, w.rows, w.cols);
        const cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            err = std::string("dequant_nvfp4_rows_to_f32_kernel(fp8): ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }
    if (w.is_q6_256()) {
        if ((w.cols & 255u) != 0u) {
            err = "dequant_fp8_to_f32(q6_256) requires cols % 256 == 0";
            return false;
        }
        const size_t total = static_cast<size_t>(w.rows) * w.cols;
        if (total == 0u) return true;
        dequant_q6_256_to_f32_kernel<<<static_cast<uint32_t>((total + 255ull) / 256ull), 256u, 0, cs>>>(
            w.data, w.row_scales, dst_f32, 0u, w.rows, w.cols);
        const cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            err = std::string("dequant_q6_256_to_f32_kernel: ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }
    if ((w.cols & 15u) != 0) {
        err = "dequant_fp8_to_f32 requires cols % 16 == 0";
        return false;
    }
    const size_t total_vecs = static_cast<size_t>(w.rows) * (w.cols >> 4);
    dequant_fp8_rows_to_f32_kernel<<<static_cast<uint32_t>((total_vecs + 255ull) / 256ull), 256u, 0, cs>>>(
        w.data, w.row_scales, dst_f32, 0u, w.rows, w.cols);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("dequant_fp8_rows_to_f32_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool BlasContext::dequant_mxfp8_to_f32(const MxFp8Matrix& w, float* dst_f32, void* stream, std::string& err) {
    if (w.bf16_ref != nullptr) {
        return convert_bf16_to_f32(w.bf16_ref, dst_f32, w.rows * w.cols, stream, err);
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (w.is_nvfp4()) {
        if ((w.cols & 15u) != 0u) {
            err = "dequant_mxfp8_to_f32(nvfp4) requires cols % 16 == 0";
            return false;
        }
        const size_t total_g = static_cast<size_t>(w.rows) * (w.cols >> 4);
        if (total_g == 0u) return true;
        dequant_nvfp4_rows_to_f32_kernel<<<static_cast<uint32_t>((total_g + 255ull) / 256ull), 256u, 0, cs>>>(
            w.data, w.scales, w.nvfp4_rscales, dst_f32, 0u, w.rows, w.cols);
        const cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            err = std::string("dequant_nvfp4_rows_to_f32_kernel(mxfp8): ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }
    if ((w.cols & 31u) != 0) {
        err = "dequant_mxfp8_to_f32 requires cols % 32 == 0";
        return false;
    }
    const size_t total_vecs = static_cast<size_t>(w.rows) * (w.cols >> 4);
    if (total_vecs == 0) return true;
    dequant_mxfp8_rows_to_f32_kernel<<<static_cast<uint32_t>((total_vecs + 255ull) / 256ull), 256u, 0, cs>>>(
        w.data, w.scales, dst_f32, 0u, w.rows, w.cols);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("dequant_mxfp8_rows_to_f32_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool BlasContext::convert_bf16_to_f32(const uint16_t* src_bf16, float* dst_f32, uint32_t numel, void* stream, std::string& err) {
    if (numel == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    bf16_to_f32_vec_kernel<<<(numel + 1023u) / 1024u, 256u, 0, cs>>>(src_bf16, dst_f32, numel);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("bf16_to_f32_vec_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool BlasContext::gemm_f32_raw(const float* w_f32_dev,
                               const float* x_f32_dev,
                               float* y_f32_dev,
                               uint32_t batch,
                               uint32_t rows,
                               uint32_t cols,
                               void* stream,
                               std::string& err) {
    (void) stream;  // handle_ is bound to the engine stream in init()
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t st = cublasSgemm(
        static_cast<cublasHandle_t>(handle_),
        CUBLAS_OP_T, CUBLAS_OP_N,
        static_cast<int>(rows), static_cast<int>(batch), static_cast<int>(cols),
        &alpha,
        w_f32_dev, static_cast<int>(cols),
        x_f32_dev, static_cast<int>(cols),
        &beta,
        y_f32_dev, static_cast<int>(rows));
    if (st != CUBLAS_STATUS_SUCCESS) {
        err = "cublasSgemm(f32_raw) failed: status " + std::to_string(static_cast<int>(st));
        return false;
    }
    return true;
}

// =============================================================================
// v0.8 Prefill Accelerators: Blackwell L2 Discard + 2-Term Residual NVFP4 MoE
// =============================================================================

namespace {

__global__ void discard_l2_buffer_kernel(uintptr_t start_addr, size_t num_lines) {
#if EXTENSA_L2_HINTS
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < num_lines; i += stride) {
        l2::discard_l2_128B(reinterpret_cast<const void*>(start_addr + (i << 7)));
    }
#else
    (void) start_addr;
    (void) num_lines;
#endif
}

struct Moe2TermMetaPod {
    float gate_input_scale;
    float gate_weight_scale2;
    float up_input_scale;
    float up_weight_scale2;
    float down_input_scale;
    float down_weight_scale2;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && EXTENSA_HAVE_CUDA_FP4

__device__ __forceinline__ unsigned moe2_smem_addr(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void moe2_ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                                 unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void moe2_ldmatrix_x2(unsigned& r0, unsigned& r1, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

__device__ __forceinline__ void moe2_cp_async8(void* smem_dst, const void* gmem_src, int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :
                 : "r"(moe2_smem_addr(smem_dst)), "l"(gmem_src), "r"(src_bytes)
                 : "memory");
}

__device__ __forceinline__ void moe2_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int Groups>
__device__ __forceinline__ void moe2_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" : : "n"(Groups) : "memory");
}

__device__ __forceinline__ void moe2_mma_nvfp4_e4m3(float& c0, float& c1, float& c2, float& c3,
                                                    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                                    unsigned b0, unsigned b1, unsigned sfa, unsigned sfb) {
    constexpr unsigned short kScaleBlockId = 0;
    constexpr unsigned short kScaleThreadId = 0;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
                 "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, "
                 "{%4,%5,%6,%7}, "
                 "{%8,%9}, "
                 "{%0,%1,%2,%3}, "
                 "{%10}, "
                 "{%11,%12}, "
                 "{%13}, "
                 "{%14,%15};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                   "r"(sfa), "h"(kScaleBlockId), "h"(kScaleThreadId),
                   "r"(sfb), "h"(kScaleBlockId), "h"(kScaleThreadId));
}

__device__ __forceinline__ uint8_t moe2_cvt_e2m1_pair(float lo, float hi) {
    uint32_t packed;
    asm("{\n"
        ".reg .b8 b;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b, %2, %1;\n"
        "cvt.u32.u8 %0, b;\n"
        "}"
        : "=r"(packed)
        : "f"(lo), "f"(hi));
    return static_cast<uint8_t>(packed & 0xffu);
}

__device__ __forceinline__ uint32_t moe2_bf16x2_from_e2m1x2(uint32_t byte_val) {
    uint32_t r;
    asm("{\n"
        ".reg .b8 b0;\n"
        "cvt.u8.u32 b0, %1;\n"
        "cvt.rn.bf16x2.e2m1x2 %0, b0;\n"
        "}"
        : "=r"(r)
        : "r"(byte_val));
    return r;
}

__device__ __forceinline__ float moe2_bf_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float moe2_bf_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

__device__ __forceinline__ int moe2_swz64(int row, int seg16) {
    return row * 64 + ((seg16 ^ (row & 3)) << 4);
}

__device__ __forceinline__ void moe2_atomic_add_f32x2(float* addr, float x, float y) {
    asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};" : : "l"(addr), "f"(x), "f"(y) : "memory");
}

__device__ __forceinline__ float moe2_swiglu_softcap(float gv, float uv, float gate_softcap, float up_softcap) {
    const float sig = 1.0f / (1.0f + expf(-gv));
    const float g_eff = (gate_softcap > 0.0f) ? (tanhf(gv / gate_softcap) * gate_softcap) : gv;
    const float u_eff = (up_softcap > 0.0f) ? (tanhf(uv / up_softcap) * up_softcap) : uv;
    return (g_eff * sig) * u_eff;
}

// 2-term residual NVFP4 quantization for one 16-element group sharing row/block FP32 scale `s2`:
//   x ~= s2 * (e2m1(c_hi) * ue4m3(s_hi) + e2m1(c_lo) * ue4m3(s_lo))
__device__ __forceinline__ void moe2_quant_block16_2term(
    const float (&v)[16], float bmax, float s2,
    uint8_t* dst_c_hi, uint8_t* dst_c_lo,
    uint8_t& out_s_hi, uint8_t& out_s_lo) {
    const float raw_hi = (s2 > 0.0f) ? (bmax / (6.0f * s2)) : 0.0f;
    const uint8_t sh = static_cast<uint8_t>(__nv_cvt_float_to_fp8(raw_hi, __NV_SATFINITE, __NV_E4M3));
    out_s_hi = sh;
    __nv_fp8_e4m3 fh;
    fh.__x = sh;
    const float eff_hi = static_cast<float>(fh) * s2;
    const float inv_hi = (eff_hi > 0.0f) ? (1.0f / eff_hi) : 0.0f;

    uint8_t bhi[8];
    float rem[16];
    float rmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint8_t pb = moe2_cvt_e2m1_pair(v[2 * i] * inv_hi, v[2 * i + 1] * inv_hi);
        bhi[i] = pb;
        const uint32_t d = moe2_bf16x2_from_e2m1x2(pb);
        const float r0 = fmaf(-moe2_bf_lo(d), eff_hi, v[2 * i]);
        const float r1 = fmaf(-moe2_bf_hi(d), eff_hi, v[2 * i + 1]);
        rem[2 * i] = r0;
        rem[2 * i + 1] = r1;
        rmax = fmaxf(rmax, fmaxf(fabsf(r0), fabsf(r1)));
    }
    uint2 out_hi;
    std::memcpy(&out_hi, bhi, 8);
    *reinterpret_cast<uint2*>(dst_c_hi) = out_hi;

    const float raw_lo = (s2 > 0.0f) ? (rmax / (6.0f * s2)) : 0.0f;
    const uint8_t sl = static_cast<uint8_t>(__nv_cvt_float_to_fp8(raw_lo, __NV_SATFINITE, __NV_E4M3));
    out_s_lo = sl;
    __nv_fp8_e4m3 fl;
    fl.__x = sl;
    const float eff_lo = static_cast<float>(fl) * s2;
    const float inv_lo = (eff_lo > 0.0f) ? (1.0f / eff_lo) : 0.0f;

    uint8_t blo[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        blo[i] = moe2_cvt_e2m1_pair(rem[2 * i] * inv_lo, rem[2 * i + 1] * inv_lo);
    }
    uint2 out_lo;
    std::memcpy(&out_lo, blo, 8);
    *reinterpret_cast<uint2*>(dst_c_lo) = out_lo;
}

#endif  // __CUDA_ARCH__ >= 1000 && EXTENSA_HAVE_CUDA_FP4

// 1-CTA-per-row FP32 -> 2-term residual NVFP4 activation quantizer (fast-path K=2048 + general K%128==0).
__global__ void __launch_bounds__(128)
quantize_f32_to_nvfp4_2term_kernel(const float* __restrict__ src,
                                   uint8_t* __restrict__ c_hi,
                                   uint8_t* __restrict__ c_lo,
                                   uint8_t* __restrict__ s_hi,
                                   uint8_t* __restrict__ s_lo,
                                   float* __restrict__ scale2,
                                   uint32_t cols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && EXTENSA_HAVE_CUDA_FP4
    __shared__ float wmax[4];
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t num_groups = cols >> 4;
    const uint64_t pol_first = l2::policy<l2::Evict::first>();

    if (cols == 2048u) {
        const float* in = src + static_cast<size_t>(row) * 2048u + tid * 16u;
        const uint4 u0 = l2::ld_stream<l2::Evict::first>(in, pol_first);
        const uint4 u1 = l2::ld_stream<l2::Evict::first>(in + 4, pol_first);
        const uint4 u2 = l2::ld_stream<l2::Evict::first>(in + 8, pol_first);
        const uint4 u3 = l2::ld_stream<l2::Evict::first>(in + 12, pol_first);
        const float4 f0 = *reinterpret_cast<const float4*>(&u0);
        const float4 f1 = *reinterpret_cast<const float4*>(&u1);
        const float4 f2 = *reinterpret_cast<const float4*>(&u2);
        const float4 f3 = *reinterpret_cast<const float4*>(&u3);
        const float v[16] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w,
                             f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w};
        float bmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(v[i]));
        float wm = warp_max_f32(bmax);
        if (lane == 0u) wmax[warp] = wm;
        __syncthreads();
        const float rmax = fmaxf(fmaxf(wmax[0], wmax[1]), fmaxf(wmax[2], wmax[3]));
        const float s2 = (rmax > 0.0f) ? (rmax / (6.0f * 448.0f)) : 0.0f;
        if (tid == 0u) scale2[row] = s2;

        const size_t coff = static_cast<size_t>(row) * 1024u + tid * 8u;
        const size_t soff = static_cast<size_t>(row) * 128u + tid;
        uint8_t sh = 0u, sl = 0u;
        moe2_quant_block16_2term(v, bmax, s2, c_hi + coff, c_lo + coff, sh, sl);
        s_hi[soff] = sh;
        s_lo[soff] = sl;
        return;
    }

    // General path (any cols % 128 == 0)
    const float* row_src = src + static_cast<size_t>(row) * cols;
    float local_max = 0.0f;
    for (uint32_t g = tid; g < num_groups; g += 128u) {
        const float4* p = reinterpret_cast<const float4*>(row_src + g * 16u);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 f = p[j];
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
        }
    }
    float wm = warp_max_f32(local_max);
    if (lane == 0u) wmax[warp] = wm;
    __syncthreads();
    const float rmax = fmaxf(fmaxf(wmax[0], wmax[1]), fmaxf(wmax[2], wmax[3]));
    const float s2 = (rmax > 0.0f) ? (rmax / (6.0f * 448.0f)) : 0.0f;
    if (tid == 0u) scale2[row] = s2;

    const size_t row_coff = static_cast<size_t>(row) * (cols >> 1);
    const size_t row_soff = static_cast<size_t>(row) * num_groups;
    for (uint32_t g = tid; g < num_groups; g += 128u) {
        const float4* p = reinterpret_cast<const float4*>(row_src + g * 16u);
        const float4 f0 = p[0], f1 = p[1], f2 = p[2], f3 = p[3];
        const float v[16] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w,
                             f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w};
        float bmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(v[i]));
        uint8_t sh = 0u, sl = 0u;
        moe2_quant_block16_2term(v, bmax, s2, c_hi + row_coff + g * 8u, c_lo + row_coff + g * 8u, sh, sl);
        s_hi[row_soff + g] = sh;
        s_lo[row_soff + g] = sl;
    }
#else
    (void) src; (void) c_hi; (void) c_lo; (void) s_hi; (void) s_lo; (void) scale2; (void) cols;
    __trap();
#endif
}

// Single-CTA exact TM=64 tile table builder: emits int4{u_idx, pb, tc, 0} for every active (expert, token_slice).
__global__ void __launch_bounds__(256)
build_moe_tile_table_kernel(const uint32_t* __restrict__ unique_off,
                            const uint32_t* __restrict__ unique_cnt,
                            uint32_t num_unique,
                            uint32_t max_tiles,
                            int4* __restrict__ tiles_out,
                            uint32_t* __restrict__ tiles_n_out) {
    __shared__ uint32_t s_warp_t[8];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;

    if (num_unique <= 256u) {
        const uint32_t cnt = (tid < num_unique) ? unique_cnt[tid] : 0u;
        const uint32_t off = (tid < num_unique) ? unique_off[tid] : 0u;
        const uint32_t nt = (cnt + 63u) >> 6;
        uint32_t ti = nt;
#pragma unroll
        for (uint32_t d = 1u; d < 32u; d <<= 1) {
            const uint32_t prev = __shfl_up_sync(0xffffffffu, ti, d);
            if (lane >= d) ti += prev;
        }
        if (lane == 31u) s_warp_t[warp] = ti;
        __syncthreads();
        uint32_t base = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (w < warp) base += s_warp_t[w];
        }
        const uint32_t my_t0 = base + ti - nt;
        if (tid == 255u) {
            const uint32_t total = base + ti;
            *tiles_n_out = (total < max_tiles) ? total : max_tiles;
        }
        for (uint32_t i = 0u; i < nt; ++i) {
            const uint32_t idx = my_t0 + i;
            if (idx < max_tiles) {
                const uint32_t t0 = i * 64u;
                const uint32_t tc = (cnt - t0 < 64u) ? (cnt - t0) : 64u;
                tiles_out[idx] = make_int4(static_cast<int>(tid), static_cast<int>(off + t0), static_cast<int>(tc), 0);
            }
        }
        return;
    }

    // Fallback for num_unique > 256 (rare; single-thread serial emit)
    if (tid == 0u) {
        uint32_t total = 0u;
        for (uint32_t u = 0u; u < num_unique; ++u) {
            const uint32_t cnt = unique_cnt[u];
            const uint32_t off = unique_off[u];
            for (uint32_t t0 = 0u; t0 < cnt && total < max_tiles; t0 += 64u) {
                const uint32_t tc = (cnt - t0 < 64u) ? (cnt - t0) : 64u;
                tiles_out[total++] = make_int4(static_cast<int>(u), static_cast<int>(off + t0), static_cast<int>(tc), 0);
            }
        }
        *tiles_n_out = total;
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && EXTENSA_HAVE_CUDA_FP4
constexpr int kMoe2TM = 64;
constexpr int kMoe2TN = 128;
constexpr int kMoe2BK = 128;
constexpr int kMoe2Stages = 2;
constexpr int kMoe2ABytes = kMoe2TM * (kMoe2BK / 2);     // 4096 B
constexpr int kMoe2WBytes = kMoe2TN * (kMoe2BK / 2);     // 8192 B
constexpr int kMoe2ScABytes = kMoe2TM * (kMoe2BK / 16);  //  512 B
constexpr int kMoe2ScWBytes = kMoe2TN * (kMoe2BK / 16);  // 1024 B
#endif

// 2-Term Residual NVFP4 Grouped Gate + Up + SwiGLU + Fused 2-Term Inter Quantize (Blackwell sm_120a):
// - Weight tile TN=128 holds Gate rows [m0..m0+63] in [0..63] and Up rows [m0..m0+63] in [64..127].
// - Activation tiles A_hi and A_lo (64 tokens x 128 K) are fetched ONCE and reused across BOTH Gate and Up.
// - Each NVFP4 weight tile is fetched ONCE (L2 Evict::first) and reused across BOTH A_hi and A_lo MMAs!
// - Epilogue computes SwiGLU in FP32 and fuses per-64-col 2-term NVFP4 quantization directly into inter_2term buffers!
template <bool HasSoftcap>
__global__ void __launch_bounds__(256, 2)
wgemm_nvfp4_2term_gate_up_kernel(const uint8_t* const* __restrict__ unique_slots,
                                 const uint32_t* __restrict__ pair_tok,
                                 const int4* __restrict__ tiles,
                                 const uint32_t* __restrict__ tiles_n,
                                 const uint8_t* __restrict__ x_c_hi,
                                 const uint8_t* __restrict__ x_c_lo,
                                 const uint8_t* __restrict__ x_s_hi,
                                 const uint8_t* __restrict__ x_s_lo,
                                 const float* __restrict__ x_s2,
                                 uint8_t* __restrict__ inter_c_hi,
                                 uint8_t* __restrict__ inter_c_lo,
                                 uint8_t* __restrict__ inter_s_hi,
                                 uint8_t* __restrict__ inter_s_lo,
                                 float* __restrict__ inter_s2_blk,
                                 uint32_t hidden_size,
                                 uint32_t inter_size,
                                 uint64_t gate_data_off,
                                 uint64_t gate_scale_off,
                                 uint64_t up_data_off,
                                 uint64_t up_scale_off,
                                 uint64_t meta_off,
                                 float gate_softcap,
                                 float up_softcap) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && EXTENSA_HAVE_CUDA_FP4
    const uint32_t ntiles_n = inter_size >> 6;  // inter_size / 64
    const uint32_t tile_idx = blockIdx.x / ntiles_n;
    if (tile_idx >= *tiles_n) return;

    const int4 tile = tiles[tile_idx];
    const uint32_t u_idx = static_cast<uint32_t>(tile.x);
    const uint32_t pb = static_cast<uint32_t>(tile.y);
    const int n = tile.z;
    const uint32_t n_tile = blockIdx.x - tile_idx * ntiles_n;
    const uint32_t m0 = n_tile * 64u;

    struct PipeSmem {
        alignas(128) unsigned char ahi[kMoe2Stages][kMoe2ABytes];
        alignas(128) unsigned char alo[kMoe2Stages][kMoe2ABytes];
        alignas(128) unsigned char w[kMoe2Stages][kMoe2WBytes];
        alignas(16) unsigned char schi[kMoe2Stages][kMoe2ScABytes];
        alignas(16) unsigned char sclo[kMoe2Stages][kMoe2ScABytes];
        alignas(16) unsigned char scw[kMoe2Stages][kMoe2ScWBytes];
    };
    struct EpiSmem {
        float gate[64][68];
        float up[64][68];
    };
    static_assert(sizeof(EpiSmem) <= sizeof(PipeSmem), "Gate+Up epilogue fits inside pipeline SMEM");
    __shared__ union {
        PipeSmem pipe;
        EpiSmem epi;
    } smem;
    __shared__ uint32_t s_tok[64];
    __shared__ float s_a_s2[64];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mg = lane >> 2;
    const int mc = lane & 3;
    const int wm = warp >> 2;  // 0..1 (32 tokens/warp)
    const int wn = warp & 3;   // 0..1 = Gate [0..63], 2..3 = Up [64..127]

    if (tid < n) {
        const uint32_t tok = pair_tok[pb + static_cast<uint32_t>(tid)];
        s_tok[tid] = tok;
        s_a_s2[tid] = __ldg(x_s2 + tok);
    }
    __syncthreads();

    const uint32_t code_row = hidden_size >> 1;
    const uint32_t scale_row = hidden_size >> 4;
    const int ks_total = static_cast<int>(hidden_size >> 7);  // hidden_size / 128

    const uint8_t* slot = unique_slots[u_idx];
    const uint8_t* wg_tile = slot + gate_data_off + static_cast<size_t>(m0) * code_row;
    const uint8_t* wu_tile = slot + up_data_off + static_cast<size_t>(m0) * code_row;
    const uint8_t* sg_tile = slot + gate_scale_off + static_cast<size_t>(m0) * scale_row;
    const uint8_t* su_tile = slot + up_scale_off + static_cast<size_t>(m0) * scale_row;

    const int ar = tid >> 2;  // 0..63
    const int ac = tid & 3;   // 0..3
    const int wr1 = ar + 64;  // 64..127 (Up weights)
    const uint32_t src_a = (ar < n) ? s_tok[ar] : 0u;
    const int sc_a_r = tid & 63;
    const uint32_t sc_a_src = (tid < 128 && sc_a_r < n) ? s_tok[sc_a_r] : 0u;
    const uint64_t pol_first = l2::policy<l2::Evict::first>();
    const uint64_t pol_none = 0ull;

    auto stage_tile = [&](int stage, int ks) {
        unsigned char* ahis = smem.pipe.ahi[stage];
        unsigned char* alos = smem.pipe.alo[stage];
        unsigned char* ws_p = smem.pipe.w[stage];
        unsigned char* schis = smem.pipe.schi[stage];
        unsigned char* sclos = smem.pipe.sclo[stage];
        unsigned char* scws = smem.pipe.scw[stage];
        const size_t koff = static_cast<size_t>(ks) * 64u + static_cast<size_t>(ac) * 16u;
        const int ab = (ar < n) ? 16 : 0;
        const size_t ao = static_cast<size_t>(src_a) * code_row + koff;
        l2::cp_async16_z<l2::Evict::none>(ahis + moe2_swz64(ar, ac), x_c_hi + ao, ab, pol_none);
        l2::cp_async16_z<l2::Evict::none>(alos + moe2_swz64(ar, ac), x_c_lo + ao, ab, pol_none);
        l2::cp_async16<l2::Evict::first>(ws_p + moe2_swz64(ar, ac),
                                         wg_tile + static_cast<size_t>(ar) * code_row + koff, pol_first);
        l2::cp_async16<l2::Evict::first>(ws_p + moe2_swz64(wr1, ac),
                                         wu_tile + static_cast<size_t>(ar) * code_row + koff, pol_first);
        if (tid < 64) {
            moe2_cp_async8(schis + sc_a_r * 8,
                           x_s_hi + static_cast<size_t>(sc_a_src) * scale_row + static_cast<size_t>(ks) * 8u,
                           (sc_a_r < n) ? 8 : 0);
        } else if (tid < 128) {
            moe2_cp_async8(sclos + sc_a_r * 8,
                           x_s_lo + static_cast<size_t>(sc_a_src) * scale_row + static_cast<size_t>(ks) * 8u,
                           (sc_a_r < n) ? 8 : 0);
        } else if (tid < 192) {
            const int r = tid - 128;
            moe2_cp_async8(scws + r * 8, sg_tile + static_cast<size_t>(r) * scale_row + static_cast<size_t>(ks) * 8u, 8);
        } else {
            const int r = tid - 192;
            moe2_cp_async8(scws + (r + 64) * 8, su_tile + static_cast<size_t>(r) * scale_row + static_cast<size_t>(ks) * 8u, 8);
        }
        moe2_cp_commit();
    };

    stage_tile(0, 0);
    if (ks_total > 1) stage_tile(1, 1);

    float acc[2][4][4] = {};
    const int wm_base = wm * 32;
    const int wn_base = wn * 32;
    const bool m_valid = (wm_base < n);
    const bool m1_valid = ((wm_base + 16) < n);

#pragma unroll 1
    for (int ks = 0; ks < ks_total; ++ks) {
        const int stage = ks & 1;
        if (ks + 1 < ks_total) moe2_cp_wait<1>();
        else moe2_cp_wait<0>();
        __syncthreads();

        if (m_valid) {
            const unsigned char* ahis = smem.pipe.ahi[stage];
            const unsigned char* alos = smem.pipe.alo[stage];
            const unsigned char* ws_p = smem.pipe.w[stage];
            const unsigned char* schis = smem.pipe.schi[stage];
            const unsigned char* sclos = smem.pipe.sclo[stage];
            const unsigned char* scws = smem.pipe.scw[stage];
            if (m1_valid) {
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    unsigned ahi[2][4], alo[2][4], sfhi[2], sflo[2];
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        const int r = wm_base + mt * 16 + (lane & 15);
                        const int seg = kk * 2 + (lane >> 4);
                        moe2_ldmatrix_x4(ahi[mt][0], ahi[mt][1], ahi[mt][2], ahi[mt][3],
                                         moe2_smem_addr(ahis + moe2_swz64(r, seg)));
                        moe2_ldmatrix_x4(alo[mt][0], alo[mt][1], alo[mt][2], alo[mt][3],
                                         moe2_smem_addr(alos + moe2_swz64(r, seg)));
                        const int sr = (wm_base + mt * 16 + mg + (mc & 1) * 8) * 8 + kk * 4;
                        sfhi[mt] = *reinterpret_cast<const unsigned*>(schis + sr);
                        sflo[mt] = *reinterpret_cast<const unsigned*>(sclos + sr);
                    }
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int br = wn_base + nt * 8 + (lane & 7);
                        const int bseg = kk * 2 + ((lane >> 3) & 1);
                        unsigned b0, b1;
                        moe2_ldmatrix_x2(b0, b1, moe2_smem_addr(ws_p + moe2_swz64(br, bseg)));
                        const unsigned sfb = *reinterpret_cast<const unsigned*>(
                            scws + (wn_base + nt * 8 + mg) * 8 + kk * 4);
#pragma unroll
                        for (int mt = 0; mt < 2; ++mt) {
                            moe2_mma_nvfp4_e4m3(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                                                ahi[mt][0], ahi[mt][1], ahi[mt][2], ahi[mt][3],
                                                b0, b1, sfhi[mt], sfb);
                            moe2_mma_nvfp4_e4m3(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                                                alo[mt][0], alo[mt][1], alo[mt][2], alo[mt][3],
                                                b0, b1, sflo[mt], sfb);
                        }
                    }
                }
            } else {
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    unsigned ahi0[4], alo0[4];
                    const int r = wm_base + (lane & 15);
                    const int seg = kk * 2 + (lane >> 4);
                    moe2_ldmatrix_x4(ahi0[0], ahi0[1], ahi0[2], ahi0[3],
                                     moe2_smem_addr(ahis + moe2_swz64(r, seg)));
                    moe2_ldmatrix_x4(alo0[0], alo0[1], alo0[2], alo0[3],
                                     moe2_smem_addr(alos + moe2_swz64(r, seg)));
                    const int sr = (wm_base + mg + (mc & 1) * 8) * 8 + kk * 4;
                    const unsigned sfh = *reinterpret_cast<const unsigned*>(schis + sr);
                    const unsigned sfl = *reinterpret_cast<const unsigned*>(sclos + sr);
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int br = wn_base + nt * 8 + (lane & 7);
                        const int bseg = kk * 2 + ((lane >> 3) & 1);
                        unsigned b0, b1;
                        moe2_ldmatrix_x2(b0, b1, moe2_smem_addr(ws_p + moe2_swz64(br, bseg)));
                        const unsigned sfb = *reinterpret_cast<const unsigned*>(
                            scws + (wn_base + nt * 8 + mg) * 8 + kk * 4);
                        moe2_mma_nvfp4_e4m3(acc[0][nt][0], acc[0][nt][1], acc[0][nt][2], acc[0][nt][3],
                                            ahi0[0], ahi0[1], ahi0[2], ahi0[3], b0, b1, sfh, sfb);
                        moe2_mma_nvfp4_e4m3(acc[0][nt][0], acc[0][nt][1], acc[0][nt][2], acc[0][nt][3],
                                            alo0[0], alo0[1], alo0[2], alo0[3], b0, b1, sfl, sfb);
                    }
                }
            }
        }

        __syncthreads();
        if (ks + kMoe2Stages < ks_total) {
            stage_tile(stage, ks + kMoe2Stages);
        }
    }

    // Fused Epilogue: scatter FP32 Gate & Up into dead pipeline SMEM, compute SwiGLU,
    // and quantize each 64-col block to 2-term residual NVFP4 directly into inter_2term buffers!
    if (m_valid) {
        const auto* meta = reinterpret_cast<const Moe2TermMetaPod*>(slot + meta_off);
        const bool is_up = (wn >= 2);
        const float w_s2 = is_up ? meta->up_weight_scale2 : meta->gate_weight_scale2;
        const int col_base = (wn & 1) * 32;
        float (*dst_mat)[68] = is_up ? smem.epi.up : smem.epi.gate;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int row = wm_base + mt * 16 + mg + half * 8;
                if (row >= n) continue;
                const float sc = w_s2 * s_a_s2[row];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int cl = col_base + nt * 8 + mc * 2;
                    dst_mat[row][cl] = acc[mt][nt][2 * half] * sc;
                    dst_mat[row][cl + 1] = acc[mt][nt][2 * half + 1] * sc;
                }
            }
        }
    }
    __syncthreads();

    // 256 threads = 64 rows x 4 groups of 16 contiguous elements (4 threads/row live in contiguous lanes!)
    const int q_row = tid >> 2;
    const int q_grp = tid & 3;
    float v[16];
    float bmax = 0.0f;
    if (q_row < n) {
        const float4* g4 = reinterpret_cast<const float4*>(&smem.epi.gate[q_row][q_grp * 16]);
        const float4* u4 = reinterpret_cast<const float4*>(&smem.epi.up[q_row][q_grp * 16]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 gf = g4[j];
            const float4 uf = u4[j];
            float r0, r1, r2, r3;
            if constexpr (HasSoftcap) {
                r0 = moe2_swiglu_softcap(gf.x, uf.x, gate_softcap, up_softcap);
                r1 = moe2_swiglu_softcap(gf.y, uf.y, gate_softcap, up_softcap);
                r2 = moe2_swiglu_softcap(gf.z, uf.z, gate_softcap, up_softcap);
                r3 = moe2_swiglu_softcap(gf.w, uf.w, gate_softcap, up_softcap);
            } else {
                r0 = (gf.x / (1.0f + expf(-gf.x))) * uf.x;
                r1 = (gf.y / (1.0f + expf(-gf.y))) * uf.y;
                r2 = (gf.z / (1.0f + expf(-gf.z))) * uf.z;
                r3 = (gf.w / (1.0f + expf(-gf.w))) * uf.w;
            }
            v[j * 4 + 0] = r0;
            v[j * 4 + 1] = r1;
            v[j * 4 + 2] = r2;
            v[j * 4 + 3] = r3;
            bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3))));
        }
    }
    // All 32 lanes participate in 4-lane block max reduction across the 4 groups of 16 (64 cols).
    float bmax64 = bmax;
    bmax64 = fmaxf(bmax64, __shfl_xor_sync(0xffffffffu, bmax64, 1));
    bmax64 = fmaxf(bmax64, __shfl_xor_sync(0xffffffffu, bmax64, 2));
    const float s2_blk = (bmax64 > 0.0f) ? (bmax64 / (6.0f * 448.0f)) : 0.0f;

    uint8_t sh = 0u, sl = 0u;
    if (q_row < n) {
        const size_t p = static_cast<size_t>(pb + static_cast<uint32_t>(q_row));
        const size_t coff = p * (inter_size >> 1) + (m0 >> 1) + static_cast<size_t>(q_grp) * 8u;
        moe2_quant_block16_2term(v, bmax, s2_blk, inter_c_hi + coff, inter_c_lo + coff, sh, sl);
    }
    // Pack 4 group scales across contiguous lanes (q_grp = 0..3) into a single coalesced 4-byte store!
    const uint32_t sh0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sh), (lane & ~3) | 0);
    const uint32_t sh1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sh), (lane & ~3) | 1);
    const uint32_t sh2 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sh), (lane & ~3) | 2);
    const uint32_t sh3 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sh), (lane & ~3) | 3);
    const uint32_t sl0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sl), (lane & ~3) | 0);
    const uint32_t sl1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sl), (lane & ~3) | 1);
    const uint32_t sl2 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sl), (lane & ~3) | 2);
    const uint32_t sl3 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sl), (lane & ~3) | 3);
    if (q_row < n && q_grp == 0) {
        const size_t p = static_cast<size_t>(pb + static_cast<uint32_t>(q_row));
        const size_t soff = p * (inter_size >> 4) + (m0 >> 4);
        *reinterpret_cast<uint32_t*>(inter_s_hi + soff) = sh0 | (sh1 << 8) | (sh2 << 16) | (sh3 << 24);
        *reinterpret_cast<uint32_t*>(inter_s_lo + soff) = sl0 | (sl1 << 8) | (sl2 << 16) | (sl3 << 24);
        inter_s2_blk[p * (inter_size >> 6) + n_tile] = s2_blk;
    }
#else
    (void) unique_slots; (void) pair_tok; (void) tiles; (void) tiles_n;
    (void) x_c_hi; (void) x_c_lo; (void) x_s_hi; (void) x_s_lo; (void) x_s2;
    (void) inter_c_hi; (void) inter_c_lo; (void) inter_s_hi; (void) inter_s_lo; (void) inter_s2_blk;
    (void) hidden_size; (void) inter_size;
    (void) gate_data_off; (void) gate_scale_off; (void) up_data_off; (void) up_scale_off; (void) meta_off;
    (void) gate_softcap; (void) up_softcap;
    __trap();
#endif
}

// 2-Term Residual NVFP4 Grouped Down + Coalesced float2 Atomic Accumulate (Blackwell sm_120a):
// - TM=64 tokens x TN=128 output hidden cols x BK=128 (2 stages, 38.4 KB SMEM -> 2 CTAs/SM!).
// - Fetches each NVFP4 down weight tile ONCE (L2 Evict::first) per dual m16n8k64 FP4 TC MMA!
// - Applies per-64-col s2_blk once per dual (hi+lo) MMA and coalesces FP32 atomicAdd via float2!
__global__ void __launch_bounds__(256, 2)
wgemm_nvfp4_2term_down_accum_kernel(const uint8_t* const* __restrict__ unique_slots,
                                    const uint32_t* __restrict__ pair_tok,
                                    const float* __restrict__ pair_w,
                                    const int4* __restrict__ tiles,
                                    const uint32_t* __restrict__ tiles_n,
                                    const uint8_t* __restrict__ inter_c_hi,
                                    const uint8_t* __restrict__ inter_c_lo,
                                    const uint8_t* __restrict__ inter_s_hi,
                                    const uint8_t* __restrict__ inter_s_lo,
                                    const float* __restrict__ inter_s2_blk,
                                    float* __restrict__ out,
                                    uint32_t hidden_size,
                                    uint32_t inter_size,
                                    uint64_t down_data_off,
                                    uint64_t down_scale_off,
                                    uint64_t meta_off) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && EXTENSA_HAVE_CUDA_FP4
    const uint32_t ntiles_n = hidden_size >> 7;  // hidden_size / 128
    const uint32_t tile_idx = blockIdx.x / ntiles_n;
    if (tile_idx >= *tiles_n) return;

    const int4 tile = tiles[tile_idx];
    const uint32_t u_idx = static_cast<uint32_t>(tile.x);
    const uint32_t pb = static_cast<uint32_t>(tile.y);
    const int n = tile.z;
    const uint32_t n_tile = blockIdx.x - tile_idx * ntiles_n;
    const uint32_t n0 = n_tile * 128u;

    struct PipeSmem {
        alignas(128) unsigned char ahi[kMoe2Stages][kMoe2ABytes];
        alignas(128) unsigned char alo[kMoe2Stages][kMoe2ABytes];
        alignas(128) unsigned char w[kMoe2Stages][kMoe2WBytes];
        alignas(16) unsigned char schi[kMoe2Stages][kMoe2ScABytes];
        alignas(16) unsigned char sclo[kMoe2Stages][kMoe2ScABytes];
        alignas(16) unsigned char scw[kMoe2Stages][kMoe2ScWBytes];
        alignas(16) float s2_blk[kMoe2Stages][64][2];
    };
    struct EpiSmem {
        float out_tile[64][132];
    };
    static_assert(sizeof(EpiSmem) <= sizeof(PipeSmem), "Down epilogue fits inside pipeline SMEM");
    __shared__ union {
        PipeSmem pipe;
        EpiSmem epi;
    } smem;
    __shared__ uint32_t s_tok[64];
    __shared__ float s_w[64];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mg = lane >> 2;
    const int mc = lane & 3;
    const int wm = warp >> 2;
    const int wn = warp & 3;

    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const Moe2TermMetaPod*>(slot + meta_off);
    const float d_sc2 = meta->down_weight_scale2;
    if (tid < n) {
        const uint32_t p = pb + static_cast<uint32_t>(tid);
        s_tok[tid] = pair_tok[p];
        s_w[tid] = pair_w[p] * d_sc2;
    }
    __syncthreads();

    const uint32_t code_row = inter_size >> 1;
    const uint32_t scale_row = inter_size >> 4;
    const uint32_t num_k64 = inter_size >> 6;
    const int ks_total = static_cast<int>(inter_size >> 7);

    const uint8_t* w_code_tile = slot + down_data_off + static_cast<size_t>(n0) * code_row;
    const uint8_t* w_scale_tile = slot + down_scale_off + static_cast<size_t>(n0) * scale_row;

    const int ar = tid >> 2;  // 0..63
    const int ac = tid & 3;   // 0..3
    const int wr1 = ar + 64;  // 64..127
    const uint32_t src_p = (ar < n) ? (pb + static_cast<uint32_t>(ar)) : pb;
    const int sc_a_r = tid & 63;
    const uint32_t sc_a_p = (tid < 128 && sc_a_r < n) ? (pb + static_cast<uint32_t>(sc_a_r)) : pb;
    const int sc_w_r = tid - 128;

    auto stage_tile = [&](int stage, int ks) {
        const uint64_t pol_first = l2::policy<l2::Evict::first>();
        const uint64_t pol_none = 0ull;
        unsigned char* ahis = smem.pipe.ahi[stage];
        unsigned char* alos = smem.pipe.alo[stage];
        unsigned char* ws_p = smem.pipe.w[stage];
        unsigned char* schis = smem.pipe.schi[stage];
        unsigned char* sclos = smem.pipe.sclo[stage];
        unsigned char* scws = smem.pipe.scw[stage];
        const size_t koff = static_cast<size_t>(ks) * 64u + static_cast<size_t>(ac) * 16u;
        const int ab = (ar < n) ? 16 : 0;
        const size_t ao = static_cast<size_t>(src_p) * code_row + koff;
        l2::cp_async16_z<l2::Evict::none>(ahis + moe2_swz64(ar, ac), inter_c_hi + ao, ab, pol_none);
        l2::cp_async16_z<l2::Evict::none>(alos + moe2_swz64(ar, ac), inter_c_lo + ao, ab, pol_none);
        l2::cp_async16<l2::Evict::first>(ws_p + moe2_swz64(ar, ac),
                                         w_code_tile + static_cast<size_t>(ar) * code_row + koff, pol_first);
        l2::cp_async16<l2::Evict::first>(ws_p + moe2_swz64(wr1, ac),
                                         w_code_tile + static_cast<size_t>(wr1) * code_row + koff, pol_first);
        if (tid < 64) {
            moe2_cp_async8(schis + sc_a_r * 8,
                           inter_s_hi + static_cast<size_t>(sc_a_p) * scale_row + static_cast<size_t>(ks) * 8u,
                           (sc_a_r < n) ? 8 : 0);
            moe2_cp_async8(&smem.pipe.s2_blk[stage][sc_a_r][0],
                           inter_s2_blk + static_cast<size_t>(sc_a_p) * num_k64 + static_cast<size_t>(ks) * 2u,
                           (sc_a_r < n) ? 8 : 0);
        } else if (tid < 128) {
            moe2_cp_async8(sclos + sc_a_r * 8,
                           inter_s_lo + static_cast<size_t>(sc_a_p) * scale_row + static_cast<size_t>(ks) * 8u,
                           (sc_a_r < n) ? 8 : 0);
        } else {
            moe2_cp_async8(scws + sc_w_r * 8,
                           w_scale_tile + static_cast<size_t>(sc_w_r) * scale_row + static_cast<size_t>(ks) * 8u, 8);
        }
        moe2_cp_commit();
    };

    stage_tile(0, 0);
    if (ks_total > 1) stage_tile(1, 1);

    float acc[2][4][4] = {};
    const int wm_base = wm * 32;
    const int wn_base = wn * 32;
    const bool m_valid = (wm_base < n);
    const bool m1_valid = ((wm_base + 16) < n);

#pragma unroll 1
    for (int ks = 0; ks < ks_total; ++ks) {
        const int stage = ks & 1;
        if (ks + 1 < ks_total) moe2_cp_wait<1>();
        else moe2_cp_wait<0>();
        __syncthreads();

        if (m_valid) {
            const unsigned char* ahis = smem.pipe.ahi[stage];
            const unsigned char* alos = smem.pipe.alo[stage];
            const unsigned char* ws_p = smem.pipe.w[stage];
            const unsigned char* schis = smem.pipe.schi[stage];
            const unsigned char* sclos = smem.pipe.sclo[stage];
            const unsigned char* scws = smem.pipe.scw[stage];
            if (m1_valid) {
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    unsigned ahi[2][4], alo[2][4], sfhi[2], sflo[2];
                    float s2_0[2], s2_1[2];
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        const int r = wm_base + mt * 16 + (lane & 15);
                        const int seg = kk * 2 + (lane >> 4);
                        moe2_ldmatrix_x4(ahi[mt][0], ahi[mt][1], ahi[mt][2], ahi[mt][3],
                                         moe2_smem_addr(ahis + moe2_swz64(r, seg)));
                        moe2_ldmatrix_x4(alo[mt][0], alo[mt][1], alo[mt][2], alo[mt][3],
                                         moe2_smem_addr(alos + moe2_swz64(r, seg)));
                        const int sr = (wm_base + mt * 16 + mg + (mc & 1) * 8) * 8 + kk * 4;
                        sfhi[mt] = *reinterpret_cast<const unsigned*>(schis + sr);
                        sflo[mt] = *reinterpret_cast<const unsigned*>(sclos + sr);
                        s2_0[mt] = smem.pipe.s2_blk[stage][wm_base + mt * 16 + mg][kk];
                        s2_1[mt] = smem.pipe.s2_blk[stage][wm_base + mt * 16 + mg + 8][kk];
                    }
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int br = wn_base + nt * 8 + (lane & 7);
                        const int bseg = kk * 2 + ((lane >> 3) & 1);
                        unsigned b0, b1;
                        moe2_ldmatrix_x2(b0, b1, moe2_smem_addr(ws_p + moe2_swz64(br, bseg)));
                        const unsigned sfb = *reinterpret_cast<const unsigned*>(
                            scws + (wn_base + nt * 8 + mg) * 8 + kk * 4);
#pragma unroll
                        for (int mt = 0; mt < 2; ++mt) {
                            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                            moe2_mma_nvfp4_e4m3(t0, t1, t2, t3, ahi[mt][0], ahi[mt][1], ahi[mt][2], ahi[mt][3],
                                                b0, b1, sfhi[mt], sfb);
                            moe2_mma_nvfp4_e4m3(t0, t1, t2, t3, alo[mt][0], alo[mt][1], alo[mt][2], alo[mt][3],
                                                b0, b1, sflo[mt], sfb);
                            acc[mt][nt][0] = fmaf(t0, s2_0[mt], acc[mt][nt][0]);
                            acc[mt][nt][1] = fmaf(t1, s2_0[mt], acc[mt][nt][1]);
                            acc[mt][nt][2] = fmaf(t2, s2_1[mt], acc[mt][nt][2]);
                            acc[mt][nt][3] = fmaf(t3, s2_1[mt], acc[mt][nt][3]);
                        }
                    }
                }
            } else {
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    unsigned ahi0[4], alo0[4];
                    const int r = wm_base + (lane & 15);
                    const int seg = kk * 2 + (lane >> 4);
                    moe2_ldmatrix_x4(ahi0[0], ahi0[1], ahi0[2], ahi0[3],
                                     moe2_smem_addr(ahis + moe2_swz64(r, seg)));
                    moe2_ldmatrix_x4(alo0[0], alo0[1], alo0[2], alo0[3],
                                     moe2_smem_addr(alos + moe2_swz64(r, seg)));
                    const int sr = (wm_base + mg + (mc & 1) * 8) * 8 + kk * 4;
                    const unsigned sfh = *reinterpret_cast<const unsigned*>(schis + sr);
                    const unsigned sfl = *reinterpret_cast<const unsigned*>(sclos + sr);
                    const float s2_0 = smem.pipe.s2_blk[stage][wm_base + mg][kk];
                    const float s2_1 = smem.pipe.s2_blk[stage][wm_base + mg + 8][kk];
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int br = wn_base + nt * 8 + (lane & 7);
                        const int bseg = kk * 2 + ((lane >> 3) & 1);
                        unsigned b0, b1;
                        moe2_ldmatrix_x2(b0, b1, moe2_smem_addr(ws_p + moe2_swz64(br, bseg)));
                        const unsigned sfb = *reinterpret_cast<const unsigned*>(
                            scws + (wn_base + nt * 8 + mg) * 8 + kk * 4);
                        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                        moe2_mma_nvfp4_e4m3(t0, t1, t2, t3, ahi0[0], ahi0[1], ahi0[2], ahi0[3], b0, b1, sfh, sfb);
                        moe2_mma_nvfp4_e4m3(t0, t1, t2, t3, alo0[0], alo0[1], alo0[2], alo0[3], b0, b1, sfl, sfb);
                        acc[0][nt][0] = fmaf(t0, s2_0, acc[0][nt][0]);
                        acc[0][nt][1] = fmaf(t1, s2_0, acc[0][nt][1]);
                        acc[0][nt][2] = fmaf(t2, s2_1, acc[0][nt][2]);
                        acc[0][nt][3] = fmaf(t3, s2_1, acc[0][nt][3]);
                    }
                }
            }
        }

        __syncthreads();
        if (ks + kMoe2Stages < ks_total) {
            stage_tile(stage, ks + kMoe2Stages);
        }
    }

    // SMEM-staged, 0-bank-conflict, coalesced float2 atomicAdd epilogue!
    if (m_valid) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int row = wm_base + mt * 16 + mg + half * 8;
                if (row >= n) continue;
                const float w = s_w[row];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int cl = wn_base + nt * 8 + mc * 2;
                    smem.epi.out_tile[row][cl] = acc[mt][nt][2 * half] * w;
                    smem.epi.out_tile[row][cl + 1] = acc[mt][nt][2 * half + 1] * w;
                }
            }
        }
    }
    __syncthreads();

    const uint32_t r2_off = (static_cast<uint32_t>(tid) & 63u) * 2u;  // 0, 2, ..., 126
    const int t_lane = tid >> 6;                                      // 0..3
    for (int lt = t_lane; lt < n; lt += 4) {
        const uint32_t tok = s_tok[lt];
        const float2 v = *reinterpret_cast<const float2*>(&smem.epi.out_tile[lt][r2_off]);
        moe2_atomic_add_f32x2(&out[static_cast<size_t>(tok) * hidden_size + n0 + r2_off], v.x, v.y);
    }
#else
    (void) unique_slots; (void) pair_tok; (void) pair_w; (void) tiles; (void) tiles_n;
    (void) inter_c_hi; (void) inter_c_lo; (void) inter_s_hi; (void) inter_s_lo; (void) inter_s2_blk;
    (void) out; (void) hidden_size; (void) inter_size;
    (void) down_data_off; (void) down_scale_off; (void) meta_off;
    __trap();
#endif
}

}  // namespace

bool prefill_l2_discard_enabled() {
#if !defined(CUDART_VERSION) || CUDART_VERSION < 13040
    return false;
#else
    if (const char* env_v = std::getenv("EXTENSA_PREFILL_L2_DISCARD"); env_v && env_v[0] != '\0') {
        if (std::atoi(env_v) == 0) return false;
    }
    static int s_is_sm120 = -1;
    if (s_is_sm120 < 0) {
        int dev = 0, major = 0, minor = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            s_is_sm120 = (major >= 12) ? 1 : 0;
        } else {
            s_is_sm120 = 0;
        }
    }
    return s_is_sm120 == 1;
#endif
}

bool discard_l2_buffer(void* ptr, size_t bytes, void* stream, std::string& err) {
    if (!ptr || bytes < 128u || !prefill_l2_discard_enabled()) return true;
    const uintptr_t raw = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t start = (raw + 127u) & ~static_cast<uintptr_t>(127u);
    const uintptr_t end = (raw + bytes) & ~static_cast<uintptr_t>(127u);
    if (end <= start) return true;
    const size_t num_lines = (end - start) >> 7;
    if (num_lines == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t blocks = static_cast<uint32_t>(std::min<size_t>((num_lines + 255u) / 256u, 208u));
    discard_l2_buffer_kernel<<<blocks, 256u, 0, cs>>>(start, num_lines);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("discard_l2_buffer_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool moe_prefill_fp4_2term_enabled() {
#if !EXTENSA_HAVE_CUDA_FP4
    return false;
#else
    const char* env_v = std::getenv("EXTENSA_MOE_PREFILL_FP4_2TERM");
    if (env_v == nullptr || env_v[0] == '\0' || std::atoi(env_v) == 0) {
        return false;  // Opt-in higher-precision 2-term NVFP4 prefill (default 1-term fp4tc already passes KLD <= 0.025)
    }
    static int s_is_blackwell = -1;
    if (s_is_blackwell < 0) {
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
            s_is_blackwell = (major >= 10) ? 1 : 0;
        } else {
            s_is_blackwell = 0;
        }
    }
    return s_is_blackwell == 1;
#endif
}

bool nvfp4_experts_batch_grouped_2term(const uint8_t* const* unique_slots_dev,
                                       const uint32_t* unique_off_dev,
                                       const uint32_t* unique_cnt_dev,
                                       uint32_t num_unique,
                                       const uint32_t* pair_tok_dev,
                                       const float* pair_w_dev,
                                       const float* x_dev,
                                       float* out_dev,
                                       uint32_t batch,
                                       uint32_t hidden_size,
                                       uint32_t inter_size,
                                       uint64_t gate_data_off,
                                       uint64_t gate_scale_off,
                                       uint64_t up_data_off,
                                       uint64_t up_scale_off,
                                       uint64_t down_data_off,
                                       uint64_t down_scale_off,
                                       uint64_t meta_off,
                                       void* stream,
                                       std::string& err,
                                       bool zero_out,
                                       float gate_softcap,
                                       float up_softcap,
                                       uint8_t* x_2term_scratch_dev,
                                       bool x_2term_ready,
                                       uint8_t* inter_2term_scratch_dev,
                                       uint32_t wave_total_pairs) {
    auto cs = static_cast<cudaStream_t>(stream);
    if (zero_out) {
        const cudaError_t ze = cudaMemsetAsync(out_dev, 0, static_cast<size_t>(batch) * hidden_size * sizeof(float), cs);
        if (ze != cudaSuccess) {
            err = std::string("nvfp4_experts_batch_grouped_2term memset: ") + cudaGetErrorString(ze);
            return false;
        }
    }
    if (num_unique == 0u || batch == 0u || wave_total_pairs == 0u) return true;
    if ((hidden_size & 127u) != 0u || (inter_size & 127u) != 0u) {
        err = "nvfp4_experts_batch_grouped_2term requires hidden_size % 128 == 0 and inter_size % 128 == 0";
        return false;
    }
    if (!x_2term_scratch_dev || !inter_2term_scratch_dev) {
        err = "nvfp4_experts_batch_grouped_2term requires non-null 2-term scratch buffers";
        return false;
    }

    // Partition x_2term_scratch_dev
    const uint64_t x_cb = (static_cast<uint64_t>(batch) * (hidden_size >> 1) + 255ull) & ~255ull;
    const uint64_t x_sb = (static_cast<uint64_t>(batch) * (hidden_size >> 4) + 255ull) & ~255ull;
    uint8_t* x_c_hi = x_2term_scratch_dev;
    uint8_t* x_c_lo = x_c_hi + x_cb;
    uint8_t* x_s_hi = x_c_lo + x_cb;
    uint8_t* x_s_lo = x_s_hi + x_sb;
    auto* x_s2 = reinterpret_cast<float*>(x_s_lo + x_sb);

    if (!x_2term_ready) {
        quantize_f32_to_nvfp4_2term_kernel<<<batch, 128u, 0, cs>>>(
            x_dev, x_c_hi, x_c_lo, x_s_hi, x_s_lo, x_s2, hidden_size);
        const cudaError_t qe = cudaGetLastError();
        if (qe != cudaSuccess) {
            err = std::string("quantize_f32_to_nvfp4_2term_kernel: ") + cudaGetErrorString(qe);
            return false;
        }
    }

    // Partition inter_2term_scratch_dev (c_hi, c_lo, s_hi, s_lo, s2_blk, exact tile table)
    const uint32_t max_tiles = num_unique + (wave_total_pairs >> 6);
    const uint64_t i_cb = (static_cast<uint64_t>(wave_total_pairs) * (inter_size >> 1) + 255ull) & ~255ull;
    const uint64_t i_sb = (static_cast<uint64_t>(wave_total_pairs) * (inter_size >> 4) + 255ull) & ~255ull;
    const uint64_t i_bb = (static_cast<uint64_t>(wave_total_pairs) * (inter_size >> 6) * sizeof(float) + 255ull) & ~255ull;
    uint8_t* inter_c_hi = inter_2term_scratch_dev;
    uint8_t* inter_c_lo = inter_c_hi + i_cb;
    uint8_t* inter_s_hi = inter_c_lo + i_cb;
    uint8_t* inter_s_lo = inter_s_hi + i_sb;
    auto* inter_s2_blk = reinterpret_cast<float*>(inter_s_lo + i_sb);
    auto* tiles_n_dev = reinterpret_cast<uint32_t*>(inter_s_lo + i_sb + i_bb);
    auto* tiles_dev = reinterpret_cast<int4*>(inter_s_lo + i_sb + i_bb + 256ull);

    build_moe_tile_table_kernel<<<1u, 256u, 0, cs>>>(
        unique_off_dev, unique_cnt_dev, num_unique, max_tiles, tiles_dev, tiles_n_dev);
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("build_moe_tile_table_kernel: ") + cudaGetErrorString(ce);
        return false;
    }

    const uint32_t grid_gu = (inter_size >> 6) * max_tiles;
    const bool has_softcap = (gate_softcap > 0.0f || up_softcap > 0.0f);
    if (has_softcap) {
        wgemm_nvfp4_2term_gate_up_kernel<true><<<grid_gu, 256u, 0, cs>>>(
            unique_slots_dev, pair_tok_dev, tiles_dev, tiles_n_dev,
            x_c_hi, x_c_lo, x_s_hi, x_s_lo, x_s2,
            inter_c_hi, inter_c_lo, inter_s_hi, inter_s_lo, inter_s2_blk,
            hidden_size, inter_size,
            gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
            gate_softcap, up_softcap);
    } else {
        wgemm_nvfp4_2term_gate_up_kernel<false><<<grid_gu, 256u, 0, cs>>>(
            unique_slots_dev, pair_tok_dev, tiles_dev, tiles_n_dev,
            x_c_hi, x_c_lo, x_s_hi, x_s_lo, x_s2,
            inter_c_hi, inter_c_lo, inter_s_hi, inter_s_lo, inter_s2_blk,
            hidden_size, inter_size,
            gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
            0.0f, 0.0f);
    }
    ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("wgemm_nvfp4_2term_gate_up_kernel: ") + cudaGetErrorString(ce);
        return false;
    }

    const uint32_t grid_dn = (hidden_size >> 7) * max_tiles;
    wgemm_nvfp4_2term_down_accum_kernel<<<grid_dn, 256u, 0, cs>>>(
        unique_slots_dev, pair_tok_dev, pair_w_dev, tiles_dev, tiles_n_dev,
        inter_c_hi, inter_c_lo, inter_s_hi, inter_s_lo, inter_s2_blk,
        out_dev, hidden_size, inter_size,
        down_data_off, down_scale_off, meta_off);
    ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("wgemm_nvfp4_2term_down_accum_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

// =============================================================================
// Wave 2 Blackwell sm_120a Prefill Accelerators:
//   1. Basalt-style BM=128, BD=32 Full-Rate QMMA.SF Fused hc.up Prefill (T_hc=512)
//   2. Compute-Bound 1-Term mxf4nvf4 Grouped MoE Prefill (TM=128 Exact Tile Table)
//   3. Compute-Bound Full-Rate QMMA.SF Dense Prefill GEMM (BM=128, BN=128, BK=64)
// =============================================================================

namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890

__device__ __forceinline__ unsigned w2_smem_addr(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void w2_ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                               unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void w2_ldmatrix_x2(unsigned& r0, unsigned& r1, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

__device__ __forceinline__ void w2_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int Groups>
__device__ __forceinline__ void w2_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" : : "n"(Groups) : "memory");
}

// Full-rate QMMA.SF (2.0x FP8-TC: 2,048 FLOP/clk/SM on sm_120a) with opaque-pinned unit UE8M0 scale.
__device__ __forceinline__ void w2_mma_fp8_qmma_sf(float& c0, float& c1, float& c2, float& c3,
                                                   unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                                   unsigned b0, unsigned b1, unsigned unit_sc) {
#if __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(unit_sc), "r"(unit_sc));
#else
    (void) unit_sc;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ int w2_swz256(int row, int seg16) {
    return row * 256 + ((seg16 ^ (row & 7)) << 4);
}

__device__ __forceinline__ int w2_swz128(int row, int seg16) {
    return row * 128 + ((seg16 ^ (row & 7)) << 4);
}

__device__ __forceinline__ int w2_swz64(int row, int seg16) {
    return row * 64 + ((seg16 ^ (row & 3)) << 4);
}

#endif  // __CUDA_ARCH__ >= 890

// -----------------------------------------------------------------------------
// 1. Basalt-Style BM=128, BD=32 Full-Rate QMMA.SF Fused hc.up Prefill Kernel
// -----------------------------------------------------------------------------
// - Tile: BM=128 tokens x BD=32 hidden dims x BK=128 (4M x 2N = 8 warps = 256 threads).
// - Grid at T_hc=512: (2048/32 = 64) x (512/128 = 4) = 256 CTAs (98.5% wave fill on 26 SMs!).
// - 2x higher weight reuse than BT=64, BD=64 (W_up loaded 4x vs 8x per 512-tok tile).
// - Zero redundant SiLU/FP8 quant inside CTA (reads pre-quantized 128 KB L2-hot hc_lo_fp8 once).
// - Zero hc_gate_bf16 materialization (saves ~24.5 GB intermediate R/W across 80 HC calls at 9.36K!).
// - SMEM: lo_fp8[128*256] (32 KiB) + w[2][32*128] (8 KiB) + lo_sc[128] (0.5 KiB) = 40.5 KiB -> 2 CTAs/SM!
__global__ void __launch_bounds__(256, 2)
hc_up_mix_prefill_qmma_sf_kernel(const uint8_t* __restrict__ up_data,
                                 const float* __restrict__ up_scales,
                                 const uint8_t* __restrict__ hc_lo_fp8,
                                 const float* __restrict__ hc_lo_scales,
                                 const uint16_t* __restrict__ xn_bf16,
                                 float* __restrict__ mixed_f32,
                                 uint16_t* __restrict__ mixed_bf16,
                                 uint32_t batch) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kLo = 256u;

    const uint32_t d0 = blockIdx.x * 32u;
    const uint32_t b0 = blockIdx.y * 128u;
    if (b0 >= batch) return;
    const uint32_t tc = (batch - b0 < 128u) ? (batch - b0) : 128u;

    struct PipeSmem {
        alignas(128) uint8_t lo_fp8[128 * 256];  // 32768 B
        alignas(128) uint8_t w[2][32 * 128];     //  8192 B
        alignas(16) float lo_sc[128];            //   512 B -> Total = 41472 B (40.5 KiB -> 2 CTAs/SM!)
    };
    struct EpiSmem {
        float out[128][36];                      // 18432 B <= 41472 B
    };
    static_assert(sizeof(EpiSmem) <= sizeof(PipeSmem), "HC QMMA.SF epilogue fits inside PipeSmem");
    __shared__ union {
        PipeSmem pipe;
        EpiSmem epi;
    } smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mg = lane >> 2;
    const int mc = lane & 3;
    const int wm = warp >> 1;      // 0..3 -> 32 tokens/warp (2 x m16)
    const int wn = warp & 1;       // 0..1 -> 16 hidden/warp (2 x n8)
    const int wm_base = wm * 32;
    const int wn_base = wn * 16;

    // 256 threads = 32 rows x 8 segs of 16B -> EXACTLY 1 coalesced cp.async16 per thread for W[32 x 128]!
    const int lr = tid >> 3;       // 0..31
    const int lc = tid & 7;        // 0..7 (exact 128B cacheline!)
    const uint64_t pol_norm = l2::policy<l2::Evict::normal>();

    auto stage_w = [&](int stage, uint32_t c_s, uint32_t ks_s) {
        const size_t off = static_cast<size_t>(c_s * kHidden + d0 + static_cast<uint32_t>(lr)) * kLo
                         + static_cast<size_t>(ks_s) * 128u + static_cast<size_t>(lc) * 16u;
        l2::cp_async16<l2::Evict::normal>(smem.pipe.w[stage] + w2_swz128(lr, lc), up_data + off, pol_norm);
        w2_cp_commit();
    };

    // Load lo_fp8[128 x 256] + lo_sc[128] once from L2-hot pre-quantized buffer (16 rows/iter x 8 = 128 rows).
    {
        const int r_base = tid >> 4;   // 0..15
        const int seg = tid & 15;      // 0..15 (exact 256B row!)
#pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            const int r = r_base + ri * 16;
            const int bytes = (static_cast<uint32_t>(r) < tc) ? 16 : 0;
            const uint8_t* src = hc_lo_fp8 + static_cast<size_t>(b0 + static_cast<uint32_t>(r)) * kLo + seg * 16;
            l2::cp_async16_z<l2::Evict::normal>(smem.pipe.lo_fp8 + w2_swz256(r, seg), src, bytes, pol_norm);
        }
        if (tid < 128) {
            smem.pipe.lo_sc[tid] = (static_cast<uint32_t>(tid) < tc) ? __ldg(hc_lo_scales + b0 + tid) : 0.0f;
        }
        // Kick off W[c=0, ks=0] in the SAME initial async burst, then W[c=0, ks=1] in the next group!
        const size_t w0_off = static_cast<size_t>(d0 + static_cast<uint32_t>(lr)) * kLo + static_cast<size_t>(lc) * 16u;
        l2::cp_async16<l2::Evict::normal>(smem.pipe.w[0] + w2_swz128(lr, lc), up_data + w0_off, pol_norm);
        w2_cp_commit();
        stage_w(1, 0u, 1u);
    }

    const unsigned unit_sc = opaque_u32(0x7f7f7f7fu);
    const bool warp_active = (static_cast<uint32_t>(wm_base) < tc);
    const bool m1_valid = (static_cast<uint32_t>(wm_base + 16) < tc);
    const int t00 = wm_base + mg;
    const int t01 = t00 + 8;
    const int t10 = wm_base + 16 + mg;
    const int t11 = t10 + 8;
    const bool v00 = (static_cast<uint32_t>(t00) < tc);
    const bool v01 = (static_cast<uint32_t>(t01) < tc);
    const bool v10 = (static_cast<uint32_t>(t10) < tc);
    const bool v11 = (static_cast<uint32_t>(t11) < tc);

    float mix_acc[2][2][4] = {};

#pragma unroll 1
    for (uint32_t c = 0u; c < 4u; ++c) {
        float g_acc[2][2][4] = {};

        // --- ks = 0 (K = 0..127, stage = 0) ---
        w2_cp_wait<1>();
        __syncthreads();
        const float sc00 = v00 ? smem.pipe.lo_sc[t00] : 0.0f;
        const float sc01 = v01 ? smem.pipe.lo_sc[t01] : 0.0f;
        const float sc10 = v10 ? smem.pipe.lo_sc[t10] : 0.0f;
        const float sc11 = v11 ? smem.pipe.lo_sc[t11] : 0.0f;

        if (warp_active) {
            const uint8_t* ws_p = smem.pipe.w[0];
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                unsigned a0[4], a1[4];
                const int ar0 = wm_base + (lane & 15);
                const int aseg = kk * 2 + (lane >> 4);
                w2_ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], w2_smem_addr(smem.pipe.lo_fp8 + w2_swz256(ar0, aseg)));
                if (m1_valid) {
                    w2_ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], w2_smem_addr(smem.pipe.lo_fp8 + w2_swz256(ar0 + 16, aseg)));
                }
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int br = wn_base + nt * 8 + (lane & 7);
                    const int bseg = kk * 2 + ((lane >> 3) & 1);
                    unsigned b0_r, b1_r;
                    w2_ldmatrix_x2(b0_r, b1_r, w2_smem_addr(ws_p + w2_swz128(br, bseg)));
                    w2_mma_fp8_qmma_sf(g_acc[0][nt][0], g_acc[0][nt][1], g_acc[0][nt][2], g_acc[0][nt][3],
                                       a0[0], a0[1], a0[2], a0[3], b0_r, b1_r, unit_sc);
                    if (m1_valid) {
                        w2_mma_fp8_qmma_sf(g_acc[1][nt][0], g_acc[1][nt][1], g_acc[1][nt][2], g_acc[1][nt][3],
                                           a1[0], a1[1], a1[2], a1[3], b0_r, b1_r, unit_sc);
                    }
                }
            }
        }
        __syncthreads();
        if (c + 1u < 4u) {
            stage_w(0, c + 1u, 0u);
        }

        // --- ks = 1 (K = 128..255, stage = 1) ---
        if (c + 1u < 4u) w2_cp_wait<1>();
        else w2_cp_wait<0>();
        __syncthreads();

        if (warp_active) {
            const uint8_t* ws_p = smem.pipe.w[1];
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                unsigned a0[4], a1[4];
                const int ar0 = wm_base + (lane & 15);
                const int aseg = 8 + kk * 2 + (lane >> 4);
                w2_ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], w2_smem_addr(smem.pipe.lo_fp8 + w2_swz256(ar0, aseg)));
                if (m1_valid) {
                    w2_ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], w2_smem_addr(smem.pipe.lo_fp8 + w2_swz256(ar0 + 16, aseg)));
                }
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int br = wn_base + nt * 8 + (lane & 7);
                    const int bseg = kk * 2 + ((lane >> 3) & 1);
                    unsigned b0_r, b1_r;
                    w2_ldmatrix_x2(b0_r, b1_r, w2_smem_addr(ws_p + w2_swz128(br, bseg)));
                    w2_mma_fp8_qmma_sf(g_acc[0][nt][0], g_acc[0][nt][1], g_acc[0][nt][2], g_acc[0][nt][3],
                                       a0[0], a0[1], a0[2], a0[3], b0_r, b1_r, unit_sc);
                    if (m1_valid) {
                        w2_mma_fp8_qmma_sf(g_acc[1][nt][0], g_acc[1][nt][1], g_acc[1][nt][2], g_acc[1][nt][3],
                                           a1[0], a1[1], a1[2], a1[3], b0_r, b1_r, unit_sc);
                    }
                }
            }

            // Fuse L2-hot xn_bf16[b0 + t, c, d0 + d_col] * sigmoid(gate) directly in registers!
            const float* ws_c = up_scales + c * kHidden + d0 + wn_base + mc * 2;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const uint32_t d_col = d0 + static_cast<uint32_t>(wn_base + nt * 8 + mc * 2);
                const float2 ws = *reinterpret_cast<const float2*>(ws_c + nt * 8);
                if (v00) {
                    const uint32_t xb = *reinterpret_cast<const uint32_t*>(
                        xn_bf16 + (static_cast<size_t>(b0 + static_cast<uint32_t>(t00)) * 4u + c) * kHidden + d_col);
                    const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xb));
                    mix_acc[0][nt][0] = fmaf(xf.x, 1.0f / (1.0f + expf(-(g_acc[0][nt][0] * ws.x * sc00))), mix_acc[0][nt][0]);
                    mix_acc[0][nt][1] = fmaf(xf.y, 1.0f / (1.0f + expf(-(g_acc[0][nt][1] * ws.y * sc00))), mix_acc[0][nt][1]);
                }
                if (v01) {
                    const uint32_t xb = *reinterpret_cast<const uint32_t*>(
                        xn_bf16 + (static_cast<size_t>(b0 + static_cast<uint32_t>(t01)) * 4u + c) * kHidden + d_col);
                    const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xb));
                    mix_acc[0][nt][2] = fmaf(xf.x, 1.0f / (1.0f + expf(-(g_acc[0][nt][2] * ws.x * sc01))), mix_acc[0][nt][2]);
                    mix_acc[0][nt][3] = fmaf(xf.y, 1.0f / (1.0f + expf(-(g_acc[0][nt][3] * ws.y * sc01))), mix_acc[0][nt][3]);
                }
                if (v10) {
                    const uint32_t xb = *reinterpret_cast<const uint32_t*>(
                        xn_bf16 + (static_cast<size_t>(b0 + static_cast<uint32_t>(t10)) * 4u + c) * kHidden + d_col);
                    const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xb));
                    mix_acc[1][nt][0] = fmaf(xf.x, 1.0f / (1.0f + expf(-(g_acc[1][nt][0] * ws.x * sc10))), mix_acc[1][nt][0]);
                    mix_acc[1][nt][1] = fmaf(xf.y, 1.0f / (1.0f + expf(-(g_acc[1][nt][1] * ws.y * sc10))), mix_acc[1][nt][1]);
                }
                if (v11) {
                    const uint32_t xb = *reinterpret_cast<const uint32_t*>(
                        xn_bf16 + (static_cast<size_t>(b0 + static_cast<uint32_t>(t11)) * 4u + c) * kHidden + d_col);
                    const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xb));
                    mix_acc[1][nt][2] = fmaf(xf.x, 1.0f / (1.0f + expf(-(g_acc[1][nt][2] * ws.x * sc11))), mix_acc[1][nt][2]);
                    mix_acc[1][nt][3] = fmaf(xf.y, 1.0f / (1.0f + expf(-(g_acc[1][nt][3] * ws.y * sc11))), mix_acc[1][nt][3]);
                }
            }
        }
        __syncthreads();
        if (c + 1u < 4u) {
            stage_w(1, c + 1u, 1u);
        }
    }

    // Phase 3: 128B-coalesced epilogue write of 0.25f * mix_acc via dead PipeSmem!
    if (warp_active) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int d_col = wn_base + nt * 8 + mc * 2;
            if (v00) {
                smem.epi.out[t00][d_col] = mix_acc[0][nt][0] * 0.25f;
                smem.epi.out[t00][d_col + 1] = mix_acc[0][nt][1] * 0.25f;
            }
            if (v01) {
                smem.epi.out[t01][d_col] = mix_acc[0][nt][2] * 0.25f;
                smem.epi.out[t01][d_col + 1] = mix_acc[0][nt][3] * 0.25f;
            }
            if (v10) {
                smem.epi.out[t10][d_col] = mix_acc[1][nt][0] * 0.25f;
                smem.epi.out[t10][d_col + 1] = mix_acc[1][nt][1] * 0.25f;
            }
            if (v11) {
                smem.epi.out[t11][d_col] = mix_acc[1][nt][2] * 0.25f;
                smem.epi.out[t11][d_col + 1] = mix_acc[1][nt][3] * 0.25f;
            }
        }
    }
    __syncthreads();

    // 256 threads = 32 rows x 8 float4 (8 * 4 = 32 floats = exact BD=32 = 128B coalesced store!)
    const uint32_t t_base = static_cast<uint32_t>(tid) >> 3;  // 0..31
    const uint32_t vec4 = static_cast<uint32_t>(tid) & 7u;    // 0..7
    for (uint32_t t = t_base; t < tc; t += 32u) {
        const float4 v = *reinterpret_cast<const float4*>(&smem.epi.out[t][vec4 * 4u]);
        const size_t out_off = static_cast<size_t>(b0 + t) * kHidden + d0 + vec4 * 4u;
        if (mixed_f32 != nullptr) {
            *reinterpret_cast<float4*>(mixed_f32 + out_off) = v;
        }
        if (mixed_bf16 != nullptr) {
            const __nv_bfloat162 b01 = __floats2bfloat162_rn(v.x, v.y);
            const __nv_bfloat162 b23 = __floats2bfloat162_rn(v.z, v.w);
            *reinterpret_cast<uint2*>(mixed_bf16 + out_off) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
        }
    }
#else
    (void) up_data; (void) up_scales; (void) hc_lo_fp8; (void) hc_lo_scales;
    (void) xn_bf16; (void) mixed_f32; (void) mixed_bf16; (void) batch;
    __trap();
#endif
}

template <bool DiscardSrcL2>
__global__ void __launch_bounds__(256, 4)
w2_quant_bf16_2048_to_fp8_kernel(const uint16_t* __restrict__ src_bf16,
                                 uint8_t* __restrict__ dst_fp8,
                                 float* __restrict__ dst_scales) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint16_t* in_ptr = src_bf16 + static_cast<size_t>(row) * 2048u + tid * 8u;
    const uint4 raw = *reinterpret_cast<const uint4*>(in_ptr);
    if constexpr (DiscardSrcL2) {
        __syncwarp();
        if ((tid & 7u) == 0u) {
            l2::discard_l2_128B(in_ptr);
        }
    }
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));

    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    amax = warp_max_f32(amax);
    __shared__ float sm[8];
    if ((tid & 31u) == 0u) sm[tid >> 5] = amax;
    __syncthreads();
    if (tid < 32u) {
        float m = warp_max_f32((tid < 8u) ? sm[tid] : 0.0f);
        if (tid == 0u) sm[0] = m;
    }
    __syncthreads();
    const float rmax = sm[0];
    const float sc = (rmax > 0.0f) ? fmaxf(rmax * (1.0f / kFp8E4M3Max), 1e-30f) : 1.0f;
    const float inv = (rmax > 0.0f) ? (1.0f / sc) : 0.0f;
    if (tid == 0u) dst_scales[row] = sc;

    const uint2 packed = make_uint2(pack_f32x4_to_fp8x4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv),
                                    pack_f32x4_to_fp8x4(f2.x * inv, f2.y * inv, f3.x * inv, f3.y * inv));
    *reinterpret_cast<uint2*>(dst_fp8 + static_cast<size_t>(row) * 2048u + tid * 8u) = packed;
#else
    (void) src_bf16; (void) dst_fp8; (void) dst_scales;
    __trap();
#endif
}

// -----------------------------------------------------------------------------
// 2. Compute-Bound 1-Term Blackwell sm_120a mxf4nvf4 Grouped MoE Prefill
//    (TM=128 Exact GPU Tile Table + ldmatrix.x4/x2 + Evict::first + redux.sync.max.abs.f32 + opaque)
// -----------------------------------------------------------------------------

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && EXTENSA_HAVE_CUDA_FP4

__device__ __forceinline__ void w2_quant_block16_1term(
    const float (&v)[16], float bmax, float s2,
    uint8_t* dst_c, uint8_t& out_s) {
    const float raw_s = (s2 > 0.0f) ? (bmax / (6.0f * s2)) : 0.0f;
    const uint8_t sh = static_cast<uint8_t>(__nv_cvt_float_to_fp8(raw_s, __NV_SATFINITE, __NV_E4M3));
    out_s = sh;
    __nv_fp8_e4m3 fh;
    fh.__x = sh;
    const float eff = static_cast<float>(fh) * s2;
    const float inv = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
    uint8_t b[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        b[i] = moe2_cvt_e2m1_pair(v[2 * i] * inv, v[2 * i + 1] * inv);
    }
    uint2 out_u;
    std::memcpy(&out_u, b, 8);
    *reinterpret_cast<uint2*>(dst_c) = out_u;
}

#endif

__global__ void __launch_bounds__(128)
quantize_f32_to_nvfp4_1term_kernel(const float* __restrict__ src,
                                   uint8_t* __restrict__ c_out,
                                   uint8_t* __restrict__ s_out,
                                   float* __restrict__ scale2,
                                   uint32_t cols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && EXTENSA_HAVE_CUDA_FP4
    __shared__ float wmax[4];
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t num_groups = cols >> 4;
    const uint64_t pol_first = l2::policy<l2::Evict::first>();

    if (cols == 2048u) {
        const float* in = src + static_cast<size_t>(row) * 2048u + tid * 16u;
        const uint4 u0 = l2::ld_stream<l2::Evict::first>(in, pol_first);
        const uint4 u1 = l2::ld_stream<l2::Evict::first>(in + 4, pol_first);
        const uint4 u2 = l2::ld_stream<l2::Evict::first>(in + 8, pol_first);
        const uint4 u3 = l2::ld_stream<l2::Evict::first>(in + 12, pol_first);
        const float4 f0 = *reinterpret_cast<const float4*>(&u0);
        const float4 f1 = *reinterpret_cast<const float4*>(&u1);
        const float4 f2 = *reinterpret_cast<const float4*>(&u2);
        const float4 f3 = *reinterpret_cast<const float4*>(&u3);
        const float v[16] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w,
                             f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w};
        float bmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(v[i]));
        float wm = warp_max_f32(bmax);
        if (lane == 0u) wmax[warp] = wm;
        __syncthreads();
        const float rmax = fmaxf(fmaxf(wmax[0], wmax[1]), fmaxf(wmax[2], wmax[3]));
        const float s2 = (rmax > 0.0f) ? (rmax / (6.0f * 448.0f)) : 0.0f;
        if (tid == 0u) scale2[row] = s2;

        uint8_t sh = 0u;
        w2_quant_block16_1term(v, bmax, s2, c_out + static_cast<size_t>(row) * 1024u + tid * 8u, sh);
        s_out[static_cast<size_t>(row) * 128u + tid] = sh;
        return;
    }

    const float* row_src = src + static_cast<size_t>(row) * cols;
    float local_max = 0.0f;
    for (uint32_t g = tid; g < num_groups; g += 128u) {
        const float4* p = reinterpret_cast<const float4*>(row_src + g * 16u);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 f = p[j];
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
        }
    }
    float wm = warp_max_f32(local_max);
    if (lane == 0u) wmax[warp] = wm;
    __syncthreads();
    const float rmax = fmaxf(fmaxf(wmax[0], wmax[1]), fmaxf(wmax[2], wmax[3]));
    const float s2 = (rmax > 0.0f) ? (rmax / (6.0f * 448.0f)) : 0.0f;
    if (tid == 0u) scale2[row] = s2;

    const size_t row_coff = static_cast<size_t>(row) * (cols >> 1);
    const size_t row_soff = static_cast<size_t>(row) * num_groups;
    for (uint32_t g = tid; g < num_groups; g += 128u) {
        const float4* p = reinterpret_cast<const float4*>(row_src + g * 16u);
        const float4 f0 = p[0], f1 = p[1], f2 = p[2], f3 = p[3];
        const float v[16] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w,
                             f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w};
        float bmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(v[i]));
        uint8_t sh = 0u;
        w2_quant_block16_1term(v, bmax, s2, c_out + row_coff + g * 8u, sh);
        s_out[row_soff + g] = sh;
    }
#else
    (void) src; (void) c_out; (void) s_out; (void) scale2; (void) cols;
    __trap();
#endif
}

// Single-CTA exact TM=128 tile table builder (zero empty CTAs, zero small-cnt fallback!).
__global__ void __launch_bounds__(256)
build_moe_tile_table_t128_kernel(const uint32_t* __restrict__ unique_off,
                                 const uint32_t* __restrict__ unique_cnt,
                                 uint32_t num_unique,
                                 uint32_t max_tiles,
                                 int4* __restrict__ tiles_out,
                                 uint32_t* __restrict__ tiles_n_out) {
    __shared__ uint32_t s_warp_t[8];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;

    if (num_unique <= 256u) {
        const uint32_t cnt = (tid < num_unique) ? unique_cnt[tid] : 0u;
        const uint32_t off = (tid < num_unique) ? unique_off[tid] : 0u;
        const uint32_t nt = (cnt + 127u) >> 7;
        uint32_t ti = nt;
#pragma unroll
        for (uint32_t d = 1u; d < 32u; d <<= 1) {
            const uint32_t prev = __shfl_up_sync(0xffffffffu, ti, d);
            if (lane >= d) ti += prev;
        }
        if (lane == 31u) s_warp_t[warp] = ti;
        __syncthreads();
        uint32_t base = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (w < warp) base += s_warp_t[w];
        }
        const uint32_t my_t0 = base + ti - nt;
        if (tid == 255u) {
            const uint32_t total = base + ti;
            *tiles_n_out = (total < max_tiles) ? total : max_tiles;
        }
        for (uint32_t i = 0u; i < nt; ++i) {
            const uint32_t idx = my_t0 + i;
            if (idx < max_tiles) {
                const uint32_t t0 = i * 128u;
                const uint32_t tc = (cnt - t0 < 128u) ? (cnt - t0) : 128u;
                tiles_out[idx] = make_int4(static_cast<int>(tid), static_cast<int>(off + t0), static_cast<int>(tc), 0);
            }
        }
        return;
    }

    if (tid == 0u) {
        uint32_t total = 0u;
        for (uint32_t u = 0u; u < num_unique; ++u) {
            const uint32_t cnt = unique_cnt[u];
            const uint32_t off = unique_off[u];
            for (uint32_t t0 = 0u; t0 < cnt && total < max_tiles; t0 += 128u) {
                const uint32_t tc = (cnt - t0 < 128u) ? (cnt - t0) : 128u;
                tiles_out[total++] = make_int4(static_cast<int>(u), static_cast<int>(off + t0), static_cast<int>(tc), 0);
            }
        }
        *tiles_n_out = total;
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && EXTENSA_HAVE_CUDA_FP4
constexpr int kOptTM = 128;
constexpr int kOptTN = 128;
constexpr int kOptBK = 128;
constexpr int kOptStages = 2;
constexpr int kOptABytes = kOptTM * (kOptBK / 2);     // 8192 B
constexpr int kOptWBytes = kOptTN * (kOptBK / 2);     // 8192 B
constexpr int kOptScABytes = kOptTM * (kOptBK / 16);  // 1024 B
constexpr int kOptScWBytes = kOptTN * (kOptBK / 16);  // 1024 B
#endif

inline bool w2_is_sc6_scale_layout(uint32_t hidden_size,
                                   uint32_t inter_size,
                                   uint64_t gate_scale_off,
                                   uint64_t up_data_off,
                                   uint64_t up_scale_off,
                                   uint64_t down_data_off,
                                   uint64_t down_scale_off,
                                   uint64_t meta_off) {
    if (((hidden_size >> 4) & 3u) != 0u || ((inter_size >> 4) & 3u) != 0u) return false;
    const uint64_t gu_u8 = static_cast<uint64_t>(inter_size) * (hidden_size >> 4);
    const uint64_t dn_u8 = static_cast<uint64_t>(hidden_size) * (inter_size >> 4);
    const uint64_t gu_sc6 = (gu_u8 * 3ull) >> 2;
    const uint64_t dn_sc6 = (dn_u8 * 3ull) >> 2;
    const uint64_t gu_sc6_aln = (gu_sc6 + 255ull) & ~255ull;
    const uint64_t dn_sc6_aln = (dn_sc6 + 255ull) & ~255ull;
    return (up_data_off > gate_scale_off) && (down_data_off > up_scale_off) && (meta_off > down_scale_off) &&
           ((up_data_off - gate_scale_off) < gu_u8) && ((up_data_off - gate_scale_off) >= gu_sc6) &&
           ((up_data_off - gate_scale_off) <= gu_sc6_aln) &&
           ((down_data_off - up_scale_off) < gu_u8) && ((down_data_off - up_scale_off) >= gu_sc6) &&
           ((down_data_off - up_scale_off) <= gu_sc6_aln) &&
           ((meta_off - down_scale_off) < dn_u8) && ((meta_off - down_scale_off) >= dn_sc6) &&
           ((meta_off - down_scale_off) <= dn_sc6_aln);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && EXTENSA_HAVE_CUDA_FP4
__device__ __forceinline__ uint32_t w2_sc6_load_4_u32(const uint8_t* p3, uint32_t base_u8) {
    const uint32_t w24 = static_cast<uint32_t>(__ldg(p3))
                       | (static_cast<uint32_t>(__ldg(p3 + 1u)) << 8)
                       | (static_cast<uint32_t>(__ldg(p3 + 2u)) << 16);
    const uint32_t p = (w24 & 0x3Fu)
                     | (((w24 >> 6) & 0x3Fu) << 8)
                     | (((w24 >> 12) & 0x3Fu) << 16)
                     | (((w24 >> 18) & 0x3Fu) << 24);
    return p + base_u8 * 0x01010101u;
}

__device__ __forceinline__ uint2 w2_sc6_load_8_u2(const uint8_t* p6, uint32_t base_u8) {
    return make_uint2(w2_sc6_load_4_u32(p6, base_u8), w2_sc6_load_4_u32(p6 + 3u, base_u8));
}
#endif

// 1-Term Blackwell sm_120a mxf4nvf4 Grouped Gate+Up+SwiGLU+Fused Quantize (TM=128, TN=128, BK=128, 2 CTAs/SM):
// - 2x weight reuse over TM=64; 32 OMMAs per warp per barrier (256 OMMAs/CTA/barrier)!
// - Exact GPU tile table: 0 empty CTAs, uniform cnt >= 1 handling (no small-cnt F16 fallback!).
// - ldmatrix.x4/x2 + L2 Evict::first weights + opaque register pin + 2-half zero-extra-SMEM epilogue!
template <bool HasSoftcap, bool Sc6 = false>
__global__ void __launch_bounds__(256, 2)
wgemm_nvfp4_1term_gate_up_kernel(const uint8_t* const* __restrict__ unique_slots,
                                 const uint32_t* __restrict__ pair_tok,
                                 const int4* __restrict__ tiles,
                                 const uint32_t* __restrict__ tiles_n,
                                 const uint8_t* __restrict__ x_c,
                                 const uint8_t* __restrict__ x_s,
                                 const float* __restrict__ x_s2,
                                 uint8_t* __restrict__ inter_c,
                                 uint8_t* __restrict__ inter_s,
                                 float* __restrict__ inter_s2_blk,
                                 uint32_t hidden_size,
                                 uint32_t inter_size,
                                 uint64_t gate_data_off,
                                 uint64_t gate_scale_off,
                                 uint64_t up_data_off,
                                 uint64_t up_scale_off,
                                 uint64_t meta_off,
                                 float gate_softcap,
                                 float up_softcap) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && EXTENSA_HAVE_CUDA_FP4
    const uint32_t ntiles_n = inter_size >> 6;  // inter_size / 64
    const uint32_t tile_idx = blockIdx.x / ntiles_n;
    if (tile_idx >= *tiles_n) return;

    const int4 tile = tiles[tile_idx];
    const uint32_t u_idx = static_cast<uint32_t>(tile.x);
    const uint32_t pb = static_cast<uint32_t>(tile.y);
    const int n = tile.z;
    const uint32_t n_tile = blockIdx.x - tile_idx * ntiles_n;
    const uint32_t m0 = n_tile * 64u;

    struct PipeSmem {
        alignas(128) unsigned char a[kOptStages][kOptABytes];     // 16384 B
        alignas(128) unsigned char w[kOptStages][kOptWBytes];     // 16384 B
        alignas(16) unsigned char sca[kOptStages][kOptScABytes];  //  2048 B
        alignas(16) unsigned char scw[kOptStages][kOptScWBytes];  //  2048 B -> 36864 B
    };
    struct EpiSmem {
        float gate[64][68];  // 17408 B
        float up[64][68];    // 17408 B -> 34816 B <= 36864 B!
    };
    static_assert(sizeof(EpiSmem) <= sizeof(PipeSmem), "1-term Gate+Up epilogue fits inside PipeSmem");
    __shared__ union {
        PipeSmem pipe;
        EpiSmem epi;
    } smem;
    __shared__ uint32_t s_tok[128];
    __shared__ float s_a_s2[128];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mg = lane >> 2;
    const int mc = lane & 3;
    const int wm = warp >> 2;  // 0..1 -> 64 tokens/warp (4 x m16)
    const int wn = warp & 3;   // 0..1 = Gate [0..63], 2..3 = Up [64..127]

    if (tid < n) {
        const uint32_t tok = pair_tok[pb + static_cast<uint32_t>(tid)];
        s_tok[tid] = tok;
        s_a_s2[tid] = __ldg(x_s2 + tok);
    }
    __syncthreads();

    const uint32_t code_row = opaque_u32(hidden_size >> 1);
    const uint32_t scale_row = opaque_u32(hidden_size >> 4);
    const uint32_t scale_row_sc6 = opaque_u32(((hidden_size >> 4) * 3u) >> 2);
    const int ks_total = static_cast<int>(hidden_size >> 7);

    const uint8_t* slot = unique_slots[u_idx];
    const uint32_t sc6_bases = Sc6 ? *reinterpret_cast<const uint32_t*>(slot + meta_off + 28u) : 0u;
    const uint32_t g_base = sc6_bases & 0xFFu;
    const uint32_t u_base = (sc6_bases >> 8) & 0xFFu;
    const uint8_t* wg_tile = slot + gate_data_off + static_cast<size_t>(m0) * code_row;
    const uint8_t* wu_tile = slot + up_data_off + static_cast<size_t>(m0) * code_row;
    const uint8_t* sg_tile = slot + gate_scale_off + static_cast<size_t>(m0) * (Sc6 ? scale_row_sc6 : scale_row);
    const uint8_t* su_tile = slot + up_scale_off + static_cast<size_t>(m0) * (Sc6 ? scale_row_sc6 : scale_row);

    const int ar = tid >> 2;  // 0..63
    const int ac = tid & 3;   // 0..3
    const int ar1 = ar + 64;  // 64..127
    const uint32_t src_a0 = (ar < n) ? s_tok[ar] : 0u;
    const uint32_t src_a1 = (ar1 < n) ? s_tok[ar1] : 0u;
    const int ab0 = (ar < n) ? 16 : 0;
    const int ab1 = (ar1 < n) ? 16 : 0;
    const uint32_t sc_a_src = (tid < 128 && tid < n) ? s_tok[tid] : 0u;
    const uint64_t pol_first = l2::policy<l2::Evict::first>();
    const uint64_t pol_none = 0ull;

    auto stage_tile = [&](int stage, int ks) {
        unsigned char* as_p = smem.pipe.a[stage];
        unsigned char* ws_p = smem.pipe.w[stage];
        unsigned char* scas = smem.pipe.sca[stage];
        unsigned char* scws = smem.pipe.scw[stage];
        const size_t koff = static_cast<size_t>(ks) * 64u + static_cast<size_t>(ac) * 16u;
        l2::cp_async16_z<l2::Evict::none>(as_p + w2_swz64(ar, ac), x_c + static_cast<size_t>(src_a0) * code_row + koff, ab0, pol_none);
        l2::cp_async16_z<l2::Evict::none>(as_p + w2_swz64(ar1, ac), x_c + static_cast<size_t>(src_a1) * code_row + koff, ab1, pol_none);
        l2::cp_async16<l2::Evict::first>(ws_p + w2_swz64(ar, ac), wg_tile + static_cast<size_t>(ar) * code_row + koff, pol_first);
        l2::cp_async16<l2::Evict::first>(ws_p + w2_swz64(ar1, ac), wu_tile + static_cast<size_t>(ar) * code_row + koff, pol_first);
        if (tid < 128) {
            moe2_cp_async8(scas + tid * 8,
                           x_s + static_cast<size_t>(sc_a_src) * scale_row + static_cast<size_t>(ks) * 8u,
                           (tid < n) ? 8 : 0);
        } else if (tid < 192) {
            const int r = tid - 128;
            if constexpr (Sc6) {
                *reinterpret_cast<uint2*>(scws + r * 8) =
                    w2_sc6_load_8_u2(sg_tile + static_cast<size_t>(r) * scale_row_sc6 + static_cast<size_t>(ks) * 6u, g_base);
            } else {
                moe2_cp_async8(scws + r * 8, sg_tile + static_cast<size_t>(r) * scale_row + static_cast<size_t>(ks) * 8u, 8);
            }
        } else {
            const int r = tid - 192;
            if constexpr (Sc6) {
                *reinterpret_cast<uint2*>(scws + (r + 64) * 8) =
                    w2_sc6_load_8_u2(su_tile + static_cast<size_t>(r) * scale_row_sc6 + static_cast<size_t>(ks) * 6u, u_base);
            } else {
                moe2_cp_async8(scws + (r + 64) * 8, su_tile + static_cast<size_t>(r) * scale_row + static_cast<size_t>(ks) * 8u, 8);
            }
        }
        moe2_cp_commit();
    };

    stage_tile(0, 0);
    if (ks_total > 1) stage_tile(1, 1);

    float acc[4][4][4] = {};
    const int wm_base = wm * 64;
    const int wn_base = wn * 32;
    const bool m_valid = (wm_base < n);

#pragma unroll 1
    for (int ks = 0; ks < ks_total; ++ks) {
        const int stage = ks & 1;
        if (ks + 1 < ks_total) moe2_cp_wait<1>();
        else moe2_cp_wait<0>();
        __syncthreads();

        if (m_valid) {
            const unsigned char* as_p = smem.pipe.a[stage];
            const unsigned char* ws_p = smem.pipe.w[stage];
            const unsigned char* scas = smem.pipe.sca[stage];
            const unsigned char* scws = smem.pipe.scw[stage];
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                unsigned a_reg[4][4];
                unsigned sfa[4];
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    const int r = wm_base + mt * 16 + (lane & 15);
                    const int seg = kk * 2 + (lane >> 4);
                    w2_ldmatrix_x4(a_reg[mt][0], a_reg[mt][1], a_reg[mt][2], a_reg[mt][3],
                                   w2_smem_addr(as_p + w2_swz64(r, seg)));
                    const int sr = (wm_base + mt * 16 + mg + (mc & 1) * 8) * 8 + kk * 4;
                    sfa[mt] = *reinterpret_cast<const unsigned*>(scas + sr);
                }
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int br = wn_base + nt * 8 + (lane & 7);
                    const int bseg = kk * 2 + ((lane >> 3) & 1);
                    unsigned b0, b1;
                    w2_ldmatrix_x2(b0, b1, w2_smem_addr(ws_p + w2_swz64(br, bseg)));
                    const unsigned sfb = *reinterpret_cast<const unsigned*>(
                        scws + (wn_base + nt * 8 + mg) * 8 + kk * 4);
#pragma unroll
                    for (int mt = 0; mt < 4; ++mt) {
                        moe2_mma_nvfp4_e4m3(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                                            a_reg[mt][0], a_reg[mt][1], a_reg[mt][2], a_reg[mt][3],
                                            b0, b1, sfa[mt], sfb);
                    }
                }
            }
        }

        __syncthreads();
        if (ks + kOptStages < ks_total) {
            stage_tile(stage, ks + kOptStages);
        }
    }

    // 2-half epilogue (rows 0..63 then 64..127 if n > 64) fits cleanly inside dead PipeSmem!
    const auto* meta = reinterpret_cast<const Moe2TermMetaPod*>(slot + meta_off);
    const bool is_up = (wn >= 2);
    const float w_s2 = is_up ? meta->up_weight_scale2 : meta->gate_weight_scale2;
    const int col_base = (wn & 1) * 32;
    float (*dst_mat)[68] = is_up ? smem.epi.up : smem.epi.gate;
    const int q_row = tid >> 2;
    const int q_grp = tid & 3;

#pragma unroll 1
    for (int half_idx = 0; half_idx < 2; ++half_idx) {
        const int h_off = half_idx * 64;
        if (h_off >= n) break;
        const int h_n = (n - h_off < 64) ? (n - h_off) : 64;

        if (wm == half_idx) {
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
                for (int rhalf = 0; rhalf < 2; ++rhalf) {
                    const int loc_r = mt * 16 + mg + rhalf * 8;
                    if (loc_r >= h_n) continue;
                    const float sc = w_s2 * s_a_s2[h_off + loc_r];
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int cl = col_base + nt * 8 + mc * 2;
                        dst_mat[loc_r][cl] = acc[mt][nt][2 * rhalf] * sc;
                        dst_mat[loc_r][cl + 1] = acc[mt][nt][2 * rhalf + 1] * sc;
                    }
                }
            }
        }
        __syncthreads();

        float v[16];
        float bmax = 0.0f;
        if (q_row < h_n) {
            const float4* g4 = reinterpret_cast<const float4*>(&smem.epi.gate[q_row][q_grp * 16]);
            const float4* u4 = reinterpret_cast<const float4*>(&smem.epi.up[q_row][q_grp * 16]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 gf = g4[j];
                const float4 uf = u4[j];
                float r0, r1, r2, r3;
                if constexpr (HasSoftcap) {
                    r0 = moe2_swiglu_softcap(gf.x, uf.x, gate_softcap, up_softcap);
                    r1 = moe2_swiglu_softcap(gf.y, uf.y, gate_softcap, up_softcap);
                    r2 = moe2_swiglu_softcap(gf.z, uf.z, gate_softcap, up_softcap);
                    r3 = moe2_swiglu_softcap(gf.w, uf.w, gate_softcap, up_softcap);
                } else {
                    r0 = (gf.x / (1.0f + expf(-gf.x))) * uf.x;
                    r1 = (gf.y / (1.0f + expf(-gf.y))) * uf.y;
                    r2 = (gf.z / (1.0f + expf(-gf.z))) * uf.z;
                    r3 = (gf.w / (1.0f + expf(-gf.w))) * uf.w;
                }
                v[j * 4 + 0] = r0;
                v[j * 4 + 1] = r1;
                v[j * 4 + 2] = r2;
                v[j * 4 + 3] = r3;
                bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3))));
            }
        }
        float bmax64 = bmax;
        bmax64 = fmaxf(bmax64, __shfl_xor_sync(0xffffffffu, bmax64, 1));
        bmax64 = fmaxf(bmax64, __shfl_xor_sync(0xffffffffu, bmax64, 2));
        const float s2_blk = (bmax64 > 0.0f) ? (bmax64 / (6.0f * 448.0f)) : 0.0f;

        uint8_t sh = 0u;
        if (q_row < h_n) {
            const size_t p = static_cast<size_t>(pb + static_cast<uint32_t>(h_off + q_row));
            const size_t coff = p * (inter_size >> 1) + (m0 >> 1) + static_cast<size_t>(q_grp) * 8u;
            w2_quant_block16_1term(v, bmax, s2_blk, inter_c + coff, sh);
        }
        const uint32_t sh0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sh), (lane & ~3) | 0);
        const uint32_t sh1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sh), (lane & ~3) | 1);
        const uint32_t sh2 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sh), (lane & ~3) | 2);
        const uint32_t sh3 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sh), (lane & ~3) | 3);
        if (q_row < h_n && q_grp == 0) {
            const size_t p = static_cast<size_t>(pb + static_cast<uint32_t>(h_off + q_row));
            const size_t soff = p * (inter_size >> 4) + (m0 >> 4);
            *reinterpret_cast<uint32_t*>(inter_s + soff) = sh0 | (sh1 << 8) | (sh2 << 16) | (sh3 << 24);
            inter_s2_blk[p * (inter_size >> 6) + n_tile] = s2_blk;
        }
        if (half_idx == 0 && n > 64) __syncthreads();
    }
#else
    (void) unique_slots; (void) pair_tok; (void) tiles; (void) tiles_n;
    (void) x_c; (void) x_s; (void) x_s2;
    (void) inter_c; (void) inter_s; (void) inter_s2_blk;
    (void) hidden_size; (void) inter_size;
    (void) gate_data_off; (void) gate_scale_off; (void) up_data_off; (void) up_scale_off; (void) meta_off;
    (void) gate_softcap; (void) up_softcap;
    __trap();
#endif
}

// 1-Term Blackwell sm_120a mxf4nvf4 Grouped Down + Coalesced float2 Atomic Accumulate (TM=128, TN=128, BK=128):
template <bool Sc6 = false>
__global__ void __launch_bounds__(256, 2)
wgemm_nvfp4_1term_down_accum_kernel(const uint8_t* const* __restrict__ unique_slots,
                                    const uint32_t* __restrict__ pair_tok,
                                    const float* __restrict__ pair_w,
                                    const int4* __restrict__ tiles,
                                    const uint32_t* __restrict__ tiles_n,
                                    const uint8_t* __restrict__ inter_c,
                                    const uint8_t* __restrict__ inter_s,
                                    const float* __restrict__ inter_s2_blk,
                                    float* __restrict__ out,
                                    uint32_t hidden_size,
                                    uint32_t inter_size,
                                    uint64_t down_data_off,
                                    uint64_t down_scale_off,
                                    uint64_t meta_off) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && EXTENSA_HAVE_CUDA_FP4
    const uint32_t ntiles_n = hidden_size >> 7;  // hidden_size / 128
    const uint32_t tile_idx = blockIdx.x / ntiles_n;
    if (tile_idx >= *tiles_n) return;

    const int4 tile = tiles[tile_idx];
    const uint32_t u_idx = static_cast<uint32_t>(tile.x);
    const uint32_t pb = static_cast<uint32_t>(tile.y);
    const int n = tile.z;
    const uint32_t n_tile = blockIdx.x - tile_idx * ntiles_n;
    const uint32_t n0 = n_tile * 128u;

    struct PipeSmem {
        alignas(128) unsigned char a[kOptStages][kOptABytes];     // 16384 B
        alignas(128) unsigned char w[kOptStages][kOptWBytes];     // 16384 B
        alignas(16) unsigned char sca[kOptStages][kOptScABytes];  //  2048 B
        alignas(16) unsigned char scw[kOptStages][kOptScWBytes];  //  2048 B
        alignas(16) float s2_blk[kOptStages][128][2];             //  2048 B -> 38912 B (2 CTAs/SM!)
    };
    struct EpiSmem {
        float out_tile[64][132];                                  // 33792 B <= 38912 B
    };
    static_assert(sizeof(EpiSmem) <= sizeof(PipeSmem), "1-term Down epilogue fits inside PipeSmem");
    __shared__ union {
        PipeSmem pipe;
        EpiSmem epi;
    } smem;
    __shared__ uint32_t s_tok[128];
    __shared__ float s_w[128];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mg = lane >> 2;
    const int mc = lane & 3;
    const int wm = warp >> 2;  // 0..1 -> 64 tokens/warp
    const int wn = warp & 3;   // 0..3 -> 32 hidden cols/warp

    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const Moe2TermMetaPod*>(slot + meta_off);
    const float d_sc2 = meta->down_weight_scale2;
    if (tid < n) {
        const uint32_t p = pb + static_cast<uint32_t>(tid);
        s_tok[tid] = pair_tok[p];
        s_w[tid] = pair_w[p] * d_sc2;
    }
    __syncthreads();

    const uint32_t code_row = opaque_u32(inter_size >> 1);
    const uint32_t scale_row = opaque_u32(inter_size >> 4);
    const uint32_t scale_row_sc6 = opaque_u32(((inter_size >> 4) * 3u) >> 2);
    const uint32_t num_k64 = opaque_u32(inter_size >> 6);
    const int ks_total = static_cast<int>(inter_size >> 7);

    const uint32_t sc6_bases = Sc6 ? *reinterpret_cast<const uint32_t*>(slot + meta_off + 28u) : 0u;
    const uint32_t d_base = (sc6_bases >> 16) & 0xFFu;
    const uint8_t* w_code_tile = slot + down_data_off + static_cast<size_t>(n0) * code_row;
    const uint8_t* w_scale_tile = slot + down_scale_off + static_cast<size_t>(n0) * (Sc6 ? scale_row_sc6 : scale_row);

    const int ar = tid >> 2;  // 0..63
    const int ac = tid & 3;   // 0..3
    const int ar1 = ar + 64;  // 64..127
    const uint32_t src_p0 = (ar < n) ? (pb + static_cast<uint32_t>(ar)) : pb;
    const uint32_t src_p1 = (ar1 < n) ? (pb + static_cast<uint32_t>(ar1)) : pb;
    const int ab0 = (ar < n) ? 16 : 0;
    const int ab1 = (ar1 < n) ? 16 : 0;
    const uint32_t sc_a_p = (tid < 128 && tid < n) ? (pb + static_cast<uint32_t>(tid)) : pb;
    const int sc_w_r = tid - 128;
    const uint64_t pol_first = l2::policy<l2::Evict::first>();
    const uint64_t pol_none = 0ull;

    auto stage_tile = [&](int stage, int ks) {
        unsigned char* as_p = smem.pipe.a[stage];
        unsigned char* ws_p = smem.pipe.w[stage];
        unsigned char* scas = smem.pipe.sca[stage];
        unsigned char* scws = smem.pipe.scw[stage];
        const size_t koff = static_cast<size_t>(ks) * 64u + static_cast<size_t>(ac) * 16u;
        l2::cp_async16_z<l2::Evict::none>(as_p + w2_swz64(ar, ac), inter_c + static_cast<size_t>(src_p0) * code_row + koff, ab0, pol_none);
        l2::cp_async16_z<l2::Evict::none>(as_p + w2_swz64(ar1, ac), inter_c + static_cast<size_t>(src_p1) * code_row + koff, ab1, pol_none);
        l2::cp_async16<l2::Evict::first>(ws_p + w2_swz64(ar, ac), w_code_tile + static_cast<size_t>(ar) * code_row + koff, pol_first);
        l2::cp_async16<l2::Evict::first>(ws_p + w2_swz64(ar1, ac), w_code_tile + static_cast<size_t>(ar1) * code_row + koff, pol_first);
        if (tid < 128) {
            const int sb = (tid < n) ? 8 : 0;
            moe2_cp_async8(scas + tid * 8,
                           inter_s + static_cast<size_t>(sc_a_p) * scale_row + static_cast<size_t>(ks) * 8u, sb);
            moe2_cp_async8(&smem.pipe.s2_blk[stage][tid][0],
                           inter_s2_blk + static_cast<size_t>(sc_a_p) * num_k64 + static_cast<size_t>(ks) * 2u, sb);
        } else {
            if constexpr (Sc6) {
                *reinterpret_cast<uint2*>(scws + sc_w_r * 8) =
                    w2_sc6_load_8_u2(w_scale_tile + static_cast<size_t>(sc_w_r) * scale_row_sc6 + static_cast<size_t>(ks) * 6u, d_base);
            } else {
                moe2_cp_async8(scws + sc_w_r * 8,
                               w_scale_tile + static_cast<size_t>(sc_w_r) * scale_row + static_cast<size_t>(ks) * 8u, 8);
            }
        }
        moe2_cp_commit();
    };

    stage_tile(0, 0);
    if (ks_total > 1) stage_tile(1, 1);

    float acc[4][4][4] = {};
    const int wm_base = wm * 64;
    const int wn_base = wn * 32;
    const bool m_valid = (wm_base < n);

#pragma unroll 1
    for (int ks = 0; ks < ks_total; ++ks) {
        const int stage = ks & 1;
        if (ks + 1 < ks_total) moe2_cp_wait<1>();
        else moe2_cp_wait<0>();
        __syncthreads();

        if (m_valid) {
            const unsigned char* as_p = smem.pipe.a[stage];
            const unsigned char* ws_p = smem.pipe.w[stage];
            const unsigned char* scas = smem.pipe.sca[stage];
            const unsigned char* scws = smem.pipe.scw[stage];
#pragma unroll 1
            for (int kk = 0; kk < 2; ++kk) {
                unsigned b_reg[4][2], sfb[4];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int br = wn_base + nt * 8 + (lane & 7);
                    const int bseg = kk * 2 + ((lane >> 3) & 1);
                    w2_ldmatrix_x2(b_reg[nt][0], b_reg[nt][1], w2_smem_addr(ws_p + w2_swz64(br, bseg)));
                    sfb[nt] = *reinterpret_cast<const unsigned*>(scws + (wn_base + nt * 8 + mg) * 8 + kk * 4);
                }
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    const int r = wm_base + mt * 16 + (lane & 15);
                    const int seg = kk * 2 + (lane >> 4);
                    unsigned a0, a1, a2, a3;
                    w2_ldmatrix_x4(a0, a1, a2, a3, w2_smem_addr(as_p + w2_swz64(r, seg)));
                    const int sr = (wm_base + mt * 16 + mg + (mc & 1) * 8) * 8 + kk * 4;
                    const unsigned sfa = *reinterpret_cast<const unsigned*>(scas + sr);
                    const float s2_0 = smem.pipe.s2_blk[stage][wm_base + mt * 16 + mg][kk];
                    const float s2_1 = smem.pipe.s2_blk[stage][wm_base + mt * 16 + mg + 8][kk];
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                        moe2_mma_nvfp4_e4m3(t0, t1, t2, t3, a0, a1, a2, a3,
                                            b_reg[nt][0], b_reg[nt][1], sfa, sfb[nt]);
                        acc[mt][nt][0] = fmaf(t0, s2_0, acc[mt][nt][0]);
                        acc[mt][nt][1] = fmaf(t1, s2_0, acc[mt][nt][1]);
                        acc[mt][nt][2] = fmaf(t2, s2_1, acc[mt][nt][2]);
                        acc[mt][nt][3] = fmaf(t3, s2_1, acc[mt][nt][3]);
                    }
                }
            }
        }

        __syncthreads();
        if (ks + kOptStages < ks_total) {
            stage_tile(stage, ks + kOptStages);
        }
    }

    // 2-half coalesced float2 relaxed atomicAdd epilogue!
    const uint32_t r2_off = (static_cast<uint32_t>(tid) & 63u) * 2u;  // 0, 2, ..., 126
    const int t_lane = tid >> 6;                                      // 0..3
#pragma unroll 1
    for (int half_idx = 0; half_idx < 2; ++half_idx) {
        const int h_off = half_idx * 64;
        if (h_off >= n) break;
        const int h_n = (n - h_off < 64) ? (n - h_off) : 64;

        if (wm == half_idx) {
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
                for (int rhalf = 0; rhalf < 2; ++rhalf) {
                    const int loc_r = mt * 16 + mg + rhalf * 8;
                    if (loc_r >= h_n) continue;
                    const float w = s_w[h_off + loc_r];
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int cl = wn_base + nt * 8 + mc * 2;
                        smem.epi.out_tile[loc_r][cl] = acc[mt][nt][2 * rhalf] * w;
                        smem.epi.out_tile[loc_r][cl + 1] = acc[mt][nt][2 * rhalf + 1] * w;
                    }
                }
            }
        }
        __syncthreads();

        for (int lt = t_lane; lt < h_n; lt += 4) {
            const uint32_t tok = s_tok[h_off + lt];
            const float2 v = *reinterpret_cast<const float2*>(&smem.epi.out_tile[lt][r2_off]);
            moe2_atomic_add_f32x2(&out[static_cast<size_t>(tok) * hidden_size + n0 + r2_off], v.x, v.y);
        }
        if (half_idx == 0 && n > 64) __syncthreads();
    }
#else
    (void) unique_slots; (void) pair_tok; (void) pair_w; (void) tiles; (void) tiles_n;
    (void) inter_c; (void) inter_s; (void) inter_s2_blk;
    (void) out; (void) hidden_size; (void) inter_size;
    (void) down_data_off; (void) down_scale_off; (void) meta_off;
    __trap();
#endif
}

// -----------------------------------------------------------------------------
// 3. Full-Rate QMMA.SF Dense Prefill GEMM (BM=128, BN=128, BK=64, 2-stage)
//    Y[batch, rows] = alpha * (X_fp8[batch, cols] @ W_fp8[rows, cols]^T) * w_sc[rows] * x_sc[batch]
// -----------------------------------------------------------------------------
template <bool OutBf16>
__global__ void __launch_bounds__(256, 2)
gemm_fp8_qmma_sf_dense_kernel(const uint8_t* __restrict__ w_fp8,
                              const float* __restrict__ w_scales,
                              const uint8_t* __restrict__ x_fp8,
                              const float* __restrict__ x_scales,
                              void* __restrict__ y_out,
                              uint32_t batch,
                              uint32_t rows,
                              uint32_t cols,
                              float alpha) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr int kBM = 128;
    constexpr int kBN = 128;
    constexpr int kBK = 64;
    constexpr int kStages = 2;

    const uint32_t m0 = blockIdx.y * static_cast<uint32_t>(kBM);
    const uint32_t n0 = blockIdx.x * static_cast<uint32_t>(kBN);
    if (m0 >= batch || n0 >= rows) return;
    const uint32_t mc_lim = (batch - m0 < static_cast<uint32_t>(kBM)) ? (batch - m0) : static_cast<uint32_t>(kBM);
    const uint32_t nc_lim = (rows - n0 < static_cast<uint32_t>(kBN)) ? (rows - n0) : static_cast<uint32_t>(kBN);

    struct PipeSmem {
        alignas(128) uint8_t a[kStages][kBM * kBK];  // 16384 B
        alignas(128) uint8_t b[kStages][kBN * kBK];  // 16384 B -> 32768 B (32 KiB -> 2-3 CTAs/SM!)
    };
    __shared__ union {
        PipeSmem pipe;
        float epi_tile[32][132];                     // 16896 B <= 32768 B!
    } smem;
    __shared__ float s_xsc[kBM];
    __shared__ float s_wsc[kBN];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mg = lane >> 2;
    const int mc = lane & 3;
    const int wm = warp >> 2;  // 0..1 -> 64 M-rows/warp (4 x m16)
    const int wn = warp & 3;   // 0..3 -> 32 N-cols/warp (4 x n8)

    if (tid < kBM) {
        const float xs = (static_cast<uint32_t>(tid) < mc_lim) ? (x_scales ? __ldg(x_scales + m0 + tid) : 1.0f) : 0.0f;
        s_xsc[tid] = xs * alpha;
    } else {
        const int ni = tid - kBM;
        s_wsc[ni] = (static_cast<uint32_t>(ni) < nc_lim) ? (w_scales ? __ldg(w_scales + n0 + ni) : 1.0f) : 0.0f;
    }

    const int lr = tid >> 2;  // 0..63
    const int lc = tid & 3;   // 0..3 (4 x 16B = 64B = BK!)
    const int lr1 = lr + 64;  // 64..127
    const int ab0 = (static_cast<uint32_t>(lr) < mc_lim) ? 16 : 0;
    const int ab1 = (static_cast<uint32_t>(lr1) < mc_lim) ? 16 : 0;
    const int bb0 = (static_cast<uint32_t>(lr) < nc_lim) ? 16 : 0;
    const int bb1 = (static_cast<uint32_t>(lr1) < nc_lim) ? 16 : 0;
    const uint32_t a_r0 = m0 + (ab0 ? static_cast<uint32_t>(lr) : 0u);
    const uint32_t a_r1 = m0 + (ab1 ? static_cast<uint32_t>(lr1) : 0u);
    const uint32_t b_r0 = n0 + (bb0 ? static_cast<uint32_t>(lr) : 0u);
    const uint32_t b_r1 = n0 + (bb1 ? static_cast<uint32_t>(lr1) : 0u);
    const uint32_t k_stride = opaque_u32(cols);
    const int ks_total = static_cast<int>(cols >> 6);
    const uint64_t pol_first = l2::policy<l2::Evict::first>();
    const uint64_t pol_none = 0ull;

    auto stage_tile = [&](int stage, int ks) {
        uint8_t* as_p = smem.pipe.a[stage];
        uint8_t* bs_p = smem.pipe.b[stage];
        const size_t koff = static_cast<size_t>(ks) * 64u + static_cast<size_t>(lc) * 16u;
        l2::cp_async16_z<l2::Evict::none>(as_p + w2_swz64(lr, lc), x_fp8 + static_cast<size_t>(a_r0) * k_stride + koff, ab0, pol_none);
        l2::cp_async16_z<l2::Evict::none>(as_p + w2_swz64(lr1, lc), x_fp8 + static_cast<size_t>(a_r1) * k_stride + koff, ab1, pol_none);
        l2::cp_async16_z<l2::Evict::first>(bs_p + w2_swz64(lr, lc), w_fp8 + static_cast<size_t>(b_r0) * k_stride + koff, bb0, pol_first);
        l2::cp_async16_z<l2::Evict::first>(bs_p + w2_swz64(lr1, lc), w_fp8 + static_cast<size_t>(b_r1) * k_stride + koff, bb1, pol_first);
        w2_cp_commit();
    };

    stage_tile(0, 0);
    if (ks_total > 1) stage_tile(1, 1);

    const unsigned unit_sc = opaque_u32(0x7f7f7f7fu);
    float acc[4][4][4] = {};
    const int wm_base = wm * 64;
    const int wn_base = wn * 32;
    const bool m_valid = (static_cast<uint32_t>(wm_base) < mc_lim);

#pragma unroll 1
    for (int ks = 0; ks < ks_total; ++ks) {
        const int stage = ks & 1;
        if (ks + 1 < ks_total) w2_cp_wait<1>();
        else w2_cp_wait<0>();
        __syncthreads();

        if (m_valid) {
            const uint8_t* as_p = smem.pipe.a[stage];
            const uint8_t* bs_p = smem.pipe.b[stage];
#pragma unroll 1
            for (int kk = 0; kk < 2; ++kk) {
                unsigned b_reg[4][2];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int br = wn_base + nt * 8 + (lane & 7);
                    const int bseg = kk * 2 + ((lane >> 3) & 1);
                    w2_ldmatrix_x2(b_reg[nt][0], b_reg[nt][1], w2_smem_addr(bs_p + w2_swz64(br, bseg)));
                }
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    const int r = wm_base + mt * 16 + (lane & 15);
                    const int seg = kk * 2 + (lane >> 4);
                    unsigned a0, a1, a2, a3;
                    w2_ldmatrix_x4(a0, a1, a2, a3, w2_smem_addr(as_p + w2_swz64(r, seg)));
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        w2_mma_fp8_qmma_sf(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                                           a0, a1, a2, a3, b_reg[nt][0], b_reg[nt][1], unit_sc);
                    }
                }
            }
        }
        __syncthreads();
        if (ks + kStages < ks_total) {
            stage_tile(stage, ks + kStages);
        }
    }

    // 4-slice coalesced epilogue (32 rows x 128 cols per slice fits inside 32 KiB PipeSmem!)
    const uint32_t out_r = static_cast<uint32_t>(tid) >> 5;   // 0..7
    const uint32_t out_v4 = static_cast<uint32_t>(tid) & 31u; // 0..31 (32 x float4 = 128 floats = exact kBN!)
#pragma unroll
    for (int slice = 0; slice < 4; ++slice) {
        const int s_off = slice * 32;
        if (static_cast<uint32_t>(s_off) >= mc_lim) break;
        const uint32_t s_rows = (mc_lim - static_cast<uint32_t>(s_off) < 32u) ? (mc_lim - static_cast<uint32_t>(s_off)) : 32u;
        const int owner_wm = slice >> 1;
        const int mt_base = (slice & 1) * 2;
        if (wm == owner_wm) {
#pragma unroll
            for (int mti = 0; mti < 2; ++mti) {
                const int mt = mt_base + mti;
#pragma unroll
                for (int rhalf = 0; rhalf < 2; ++rhalf) {
                    const int loc_r = mti * 16 + mg + rhalf * 8;
                    if (static_cast<uint32_t>(loc_r) >= s_rows) continue;
                    const float xs = s_xsc[s_off + loc_r];
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int cl = wn_base + nt * 8 + mc * 2;
                        smem.epi_tile[loc_r][cl] = acc[mt][nt][2 * rhalf] * xs * s_wsc[cl];
                        smem.epi_tile[loc_r][cl + 1] = acc[mt][nt][2 * rhalf + 1] * xs * s_wsc[cl + 1];
                    }
                }
            }
        }
        __syncthreads();

        const uint32_t c_idx = out_v4 * 4u;
        if (c_idx + 3u < nc_lim) {
            for (uint32_t lr_o = out_r; lr_o < s_rows; lr_o += 8u) {
                const float4 v = *reinterpret_cast<const float4*>(&smem.epi_tile[lr_o][c_idx]);
                const size_t goff = static_cast<size_t>(m0 + static_cast<uint32_t>(s_off) + lr_o) * rows + n0 + c_idx;
                if constexpr (OutBf16) {
                    const __nv_bfloat162 b01 = __floats2bfloat162_rn(v.x, v.y);
                    const __nv_bfloat162 b23 = __floats2bfloat162_rn(v.z, v.w);
                    *reinterpret_cast<uint2*>(static_cast<uint16_t*>(y_out) + goff) =
                        make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
                } else {
                    *reinterpret_cast<float4*>(static_cast<float*>(y_out) + goff) = v;
                }
            }
        } else if (c_idx < nc_lim) {
            for (uint32_t lr_o = out_r; lr_o < s_rows; lr_o += 8u) {
                const size_t goff = static_cast<size_t>(m0 + static_cast<uint32_t>(s_off) + lr_o) * rows + n0 + c_idx;
                for (uint32_t k = 0u; c_idx + k < nc_lim && k < 4u; ++k) {
                    const float fv = smem.epi_tile[lr_o][c_idx + k];
                    if constexpr (OutBf16) {
                        const __nv_bfloat16 bv = __float2bfloat16(fv);
                        static_cast<uint16_t*>(y_out)[goff + k] = *reinterpret_cast<const uint16_t*>(&bv);
                    } else {
                        static_cast<float*>(y_out)[goff + k] = fv;
                    }
                }
            }
        }
        if (slice < 3 && static_cast<uint32_t>(s_off + 32) < mc_lim) __syncthreads();
    }
#else
    (void) w_fp8; (void) w_scales; (void) x_fp8; (void) x_scales;
    (void) y_out; (void) batch; (void) rows; (void) cols; (void) alpha;
    __trap();
#endif
}

int query_device_cc() {
    static int s_cc = -1;
    if (s_cc < 0) {
        int dev = 0, major = 0, minor = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            s_cc = major * 10 + minor;
        } else {
            s_cc = 0;
        }
    }
    return s_cc;
}

}  // namespace

bool prefill_hc_qmma_sf_enabled() {
    if (const char* env_v = std::getenv("EXTENSA_PREFILL_HC_QMMA_SF"); env_v && env_v[0] != '\0') {
        if (std::atoi(env_v) == 0) return false;
        return query_device_cc() >= 89;
    }
    return false;  // Culled to default OFF after live 9.36K A/B/B/A (+15 ms / -40.4 tok/s; DEAD_ENDS.md #29).
}

bool hc_up_mix_quant_prefill_qmma_sf(const Fp8Matrix& up,
                                     const uint8_t* hc_lo_fp8_dev,
                                     const float* hc_lo_scales_dev,
                                     const uint16_t* xn_bf16_dev,
                                     float* mixed_f32_dev,
                                     uint16_t* mixed_bf16_dev,
                                     uint8_t* mixed_fp8_dev,
                                     float* mixed_scales_dev,
                                     uint16_t* tmp_mixed_bf16_dev,
                                     uint32_t batch,
                                     uint32_t hidden,
                                     uint32_t hc_count,
                                     void* stream,
                                     std::string& err,
                                     bool discard_xn_l2) {
    if (batch == 0u) return true;
    if (hidden != 2048u || hc_count != 4u || up.rows != 8192u || up.cols != 256u) {
        err = "hc_up_mix_quant_prefill_qmma_sf: requires hidden=2048, hc=4, up=[8192,256]";
        return false;
    }
    if (up.is_nvfp4() || up.is_q6_256() || up.bf16_ref != nullptr) {
        err = "hc_up_mix_quant_prefill_qmma_sf: requires native FP8 up weights";
        return false;
    }
    if (query_device_cc() < 89) {
        err = "hc_up_mix_quant_prefill_qmma_sf: requires sm_89+";
        return false;
    }
    const bool want_fp8 = (mixed_fp8_dev != nullptr && mixed_scales_dev != nullptr);
    const bool using_tmp_bf16 = want_fp8 && (mixed_bf16_dev == nullptr);
    uint16_t* bf16_dst = using_tmp_bf16 ? tmp_mixed_bf16_dev : mixed_bf16_dev;
    if (want_fp8 && bf16_dst == nullptr) {
        err = "hc_up_mix_quant_prefill_qmma_sf: tmp_mixed_bf16_dev required when mixed_fp8_dev is set without mixed_bf16_dev";
        return false;
    }

    auto cs = static_cast<cudaStream_t>(stream);
    const dim3 grid(64u, (batch + 127u) / 128u);
    hc_up_mix_prefill_qmma_sf_kernel<<<grid, 256u, 0, cs>>>(
        up.data, up.row_scales, hc_lo_fp8_dev, hc_lo_scales_dev, xn_bf16_dev,
        mixed_f32_dev, bf16_dst, batch);
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("hc_up_mix_prefill_qmma_sf_kernel: ") + cudaGetErrorString(ce);
        return false;
    }

    const bool do_discard = discard_xn_l2 && prefill_l2_discard_enabled();
    if (do_discard) {
        const size_t xn_bytes = static_cast<size_t>(batch) * hc_count * hidden * sizeof(uint16_t);
        if (!discard_l2_buffer(const_cast<uint16_t*>(xn_bf16_dev), xn_bytes, stream, err)) return false;
    }

    if (want_fp8) {
        if (using_tmp_bf16 && do_discard) {
            w2_quant_bf16_2048_to_fp8_kernel<true><<<batch, 256u, 0, cs>>>(bf16_dst, mixed_fp8_dev, mixed_scales_dev);
        } else {
            w2_quant_bf16_2048_to_fp8_kernel<false><<<batch, 256u, 0, cs>>>(bf16_dst, mixed_fp8_dev, mixed_scales_dev);
        }
        ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            err = std::string("w2_quant_bf16_2048_to_fp8_kernel: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    return true;
}

bool prefill_moe_opt_enabled() {
#if !EXTENSA_HAVE_CUDA_FP4
    return false;
#else
    if (const char* env_v = std::getenv("EXTENSA_PREFILL_MOE_OPT"); env_v && env_v[0] != '\0') {
        if (std::atoi(env_v) == 0) return false;
        return query_device_cc() >= 100;
    }
    return query_device_cc() >= 120;  // Default ON on Blackwell sm_120a!
#endif
}

bool nvfp4_experts_batch_grouped_opt(const uint8_t* const* unique_slots_dev,
                                     const uint32_t* unique_off_dev,
                                     const uint32_t* unique_cnt_dev,
                                     uint32_t num_unique,
                                     const uint32_t* pair_tok_dev,
                                     const float* pair_w_dev,
                                     const float* x_dev,
                                     float* out_dev,
                                     uint32_t batch,
                                     uint32_t hidden_size,
                                     uint32_t inter_size,
                                     uint64_t gate_data_off,
                                     uint64_t gate_scale_off,
                                     uint64_t up_data_off,
                                     uint64_t up_scale_off,
                                     uint64_t down_data_off,
                                     uint64_t down_scale_off,
                                     uint64_t meta_off,
                                     void* stream,
                                     std::string& err,
                                     bool zero_out,
                                     float gate_softcap,
                                     float up_softcap,
                                     uint8_t* x_opt_scratch_dev,
                                     bool x_opt_ready,
                                     uint8_t* inter_opt_scratch_dev,
                                     uint32_t wave_total_pairs) {
    auto cs = static_cast<cudaStream_t>(stream);
    if (zero_out) {
        const cudaError_t ze = cudaMemsetAsync(out_dev, 0, static_cast<size_t>(batch) * hidden_size * sizeof(float), cs);
        if (ze != cudaSuccess) {
            err = std::string("nvfp4_experts_batch_grouped_opt memset: ") + cudaGetErrorString(ze);
            return false;
        }
    }
    if (num_unique == 0u || batch == 0u || wave_total_pairs == 0u) return true;
    if ((hidden_size & 127u) != 0u || (inter_size & 127u) != 0u) {
        err = "nvfp4_experts_batch_grouped_opt requires hidden_size % 128 == 0 and inter_size % 128 == 0";
        return false;
    }
    if (!x_opt_scratch_dev || !inter_opt_scratch_dev) {
        err = "nvfp4_experts_batch_grouped_opt requires non-null scratch buffers";
        return false;
    }

    const uint64_t x_cb = (static_cast<uint64_t>(batch) * (hidden_size >> 1) + 255ull) & ~255ull;
    const uint64_t x_sb = (static_cast<uint64_t>(batch) * (hidden_size >> 4) + 255ull) & ~255ull;
    uint8_t* x_c = x_opt_scratch_dev;
    uint8_t* x_s = x_c + x_cb;
    auto* x_s2 = reinterpret_cast<float*>(x_s + x_sb);

    if (!x_opt_ready) {
        quantize_f32_to_nvfp4_1term_kernel<<<batch, 128u, 0, cs>>>(x_dev, x_c, x_s, x_s2, hidden_size);
        const cudaError_t qe = cudaGetLastError();
        if (qe != cudaSuccess) {
            err = std::string("quantize_f32_to_nvfp4_1term_kernel: ") + cudaGetErrorString(qe);
            return false;
        }
    }

    const uint32_t max_tiles = num_unique + (wave_total_pairs >> 7);
    const uint64_t i_cb = (static_cast<uint64_t>(wave_total_pairs) * (inter_size >> 1) + 255ull) & ~255ull;
    const uint64_t i_sb = (static_cast<uint64_t>(wave_total_pairs) * (inter_size >> 4) + 255ull) & ~255ull;
    const uint64_t i_bb = (static_cast<uint64_t>(wave_total_pairs) * (inter_size >> 6) * sizeof(float) + 255ull) & ~255ull;
    uint8_t* inter_c = inter_opt_scratch_dev;
    uint8_t* inter_s = inter_c + i_cb;
    auto* inter_s2_blk = reinterpret_cast<float*>(inter_s + i_sb);
    auto* tiles_n_dev = reinterpret_cast<uint32_t*>(inter_s + i_sb + i_bb);
    auto* tiles_dev = reinterpret_cast<int4*>(inter_s + i_sb + i_bb + 256ull);

    build_moe_tile_table_t128_kernel<<<1u, 256u, 0, cs>>>(
        unique_off_dev, unique_cnt_dev, num_unique, max_tiles, tiles_dev, tiles_n_dev);
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("build_moe_tile_table_t128_kernel: ") + cudaGetErrorString(ce);
        return false;
    }

    const uint32_t grid_gu = (inter_size >> 6) * max_tiles;
    const bool has_softcap = (gate_softcap > 0.0f || up_softcap > 0.0f);
    const bool use_sc6 = w2_is_sc6_scale_layout(hidden_size, inter_size,
                                                gate_scale_off, up_data_off, up_scale_off,
                                                down_data_off, down_scale_off, meta_off);
    if (use_sc6) {
        if (has_softcap) {
            wgemm_nvfp4_1term_gate_up_kernel<true, true><<<grid_gu, 256u, 0, cs>>>(
                unique_slots_dev, pair_tok_dev, tiles_dev, tiles_n_dev,
                x_c, x_s, x_s2, inter_c, inter_s, inter_s2_blk,
                hidden_size, inter_size,
                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                gate_softcap, up_softcap);
        } else {
            wgemm_nvfp4_1term_gate_up_kernel<false, true><<<grid_gu, 256u, 0, cs>>>(
                unique_slots_dev, pair_tok_dev, tiles_dev, tiles_n_dev,
                x_c, x_s, x_s2, inter_c, inter_s, inter_s2_blk,
                hidden_size, inter_size,
                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                0.0f, 0.0f);
        }
    } else if (has_softcap) {
        wgemm_nvfp4_1term_gate_up_kernel<true, false><<<grid_gu, 256u, 0, cs>>>(
            unique_slots_dev, pair_tok_dev, tiles_dev, tiles_n_dev,
            x_c, x_s, x_s2, inter_c, inter_s, inter_s2_blk,
            hidden_size, inter_size,
            gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
            gate_softcap, up_softcap);
    } else {
        wgemm_nvfp4_1term_gate_up_kernel<false, false><<<grid_gu, 256u, 0, cs>>>(
            unique_slots_dev, pair_tok_dev, tiles_dev, tiles_n_dev,
            x_c, x_s, x_s2, inter_c, inter_s, inter_s2_blk,
            hidden_size, inter_size,
            gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
            0.0f, 0.0f);
    }
    ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("wgemm_nvfp4_1term_gate_up_kernel: ") + cudaGetErrorString(ce);
        return false;
    }

    const uint32_t grid_dn = (hidden_size >> 7) * max_tiles;
    if (use_sc6) {
        wgemm_nvfp4_1term_down_accum_kernel<true><<<grid_dn, 256u, 0, cs>>>(
            unique_slots_dev, pair_tok_dev, pair_w_dev, tiles_dev, tiles_n_dev,
            inter_c, inter_s, inter_s2_blk, out_dev, hidden_size, inter_size,
            down_data_off, down_scale_off, meta_off);
    } else {
        wgemm_nvfp4_1term_down_accum_kernel<false><<<grid_dn, 256u, 0, cs>>>(
            unique_slots_dev, pair_tok_dev, pair_w_dev, tiles_dev, tiles_n_dev,
            inter_c, inter_s, inter_s2_blk, out_dev, hidden_size, inter_size,
            down_data_off, down_scale_off, meta_off);
    }
    ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("wgemm_nvfp4_1term_down_accum_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool gemm_fp8_qmma_sf_dense(const uint8_t* w_fp8_dev,
                            const float* w_row_scales_dev,
                            const uint8_t* x_fp8_dev,
                            const float* x_tok_scales_dev,
                            void* y_dev,
                            bool out_bf16,
                            uint32_t batch,
                            uint32_t rows,
                            uint32_t cols,
                            float alpha,
                            void* stream,
                            std::string& err) {
    if (batch == 0u || rows == 0u || cols == 0u) return true;
    if ((cols & 63u) != 0u || query_device_cc() < 89) {
        err = "gemm_fp8_qmma_sf_dense requires cols % 64 == 0 on sm_89+";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const dim3 grid((rows + 127u) / 128u, (batch + 127u) / 128u);
    if (out_bf16) {
        gemm_fp8_qmma_sf_dense_kernel<true><<<grid, 256u, 0, cs>>>(
            w_fp8_dev, w_row_scales_dev, x_fp8_dev, x_tok_scales_dev, y_dev, batch, rows, cols, alpha);
    } else {
        gemm_fp8_qmma_sf_dense_kernel<false><<<grid, 256u, 0, cs>>>(
            w_fp8_dev, w_row_scales_dev, x_fp8_dev, x_tok_scales_dev, y_dev, batch, rows, cols, alpha);
    }
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("gemm_fp8_qmma_sf_dense_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

}  // namespace extensa::ops
