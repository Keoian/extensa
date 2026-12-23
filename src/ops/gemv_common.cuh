#pragma once

#include "extensa/core/pdl.cuh"
#include "extensa/ops/fp_unpack.cuh"
#include "extensa/ops/gemv.hpp"
#include "extensa/ops/l2.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>


namespace extensa::ops {
namespace detail {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max_f32_shfl(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off, 32));
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max_abs_f32_shfl(float v) {
    float a = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, off, 32));
    }
    return a;
}

// Blackwell sm_120a single-instruction hardware REDUX.MAX via IEEE-754 monotonic float<->u32 order isomorphism
// (note: sm_120a ptxas reserves redux.f32 for sm_100a, while redux.sync.max.u32 emits single-cycle REDUX.MAX!).
template <bool UseRedux = true>
__device__ __forceinline__ float warp_reduce_max_f32(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    if constexpr (UseRedux) {
        const uint32_t b = __float_as_uint(v);
        const uint32_t abs_b = b & 0x7FFFFFFFu;
        const uint32_t ordered = (abs_b > 0x7F800000u)
                                     ? 0u
                                     : ((b & 0x80000000u) ? ~b : (b ^ 0x80000000u));
        uint32_t m;
        asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(m) : "r"(ordered));
        if (m == 0u) return __uint_as_float(0x7FC00000u);
        const uint32_t out_b = (m & 0x80000000u) ? (m ^ 0x80000000u) : ~m;
        return __uint_as_float(out_b);
    }
#endif
    return warp_reduce_max_f32_shfl(v);
}

template <bool UseRedux = true>
__device__ __forceinline__ float warp_reduce_max_abs_f32(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    if constexpr (UseRedux) {
        uint32_t u = __float_as_uint(v) & 0x7FFFFFFFu;
        if (u > 0x7F800000u) u = 0u;
        uint32_t m;
        asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(m) : "r"(u));
        return __uint_as_float(m);
    }
#endif
    return warp_reduce_max_abs_f32_shfl(v);
}

__device__ __forceinline__ float warp_max(float v) {
    return warp_reduce_max_f32<true>(v);
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    return fp8_e4m3_to_f32_fast(static_cast<uint32_t>(b));
#else
    return __half2float(fp8_e4m3_to_halfraw(b));
#endif
}

__device__ __forceinline__ float2 fp8x2_to_f32x2(uint16_t pair) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    return make_float2(fp8_e4m3_to_f32(static_cast<uint8_t>(pair & 0xFFu)),
                       fp8_e4m3_to_f32(static_cast<uint8_t>(pair >> 8)));
#else
    const __half2 h2 = __half2(fp8x2_e4m3_to_halfraw2(pair));
    return __half22float2(h2);
#endif
}

// Native Blackwell sm_120a hardware cvt.rn.f16x2.e2m1x2 (>= sm_100) or branchless SWAR unpack (< sm_100).
// Low nibble -> .x (even index), high nibble -> .y (odd index).
__device__ __forceinline__ float2 fp4x2_to_f32x2(uint8_t byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    // GP104: construct fp32 bits directly; E2M1 magnitudes are exact in fp32.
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
    const __half2 h2 = __half2(fp4x2_e2m1_to_halfraw2(byte));
    return __half22float2(h2);
#endif
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

__device__ __forceinline__ float2 bf16x2_to_f32x2(uint32_t pair) {
    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&pair);
    return __bfloat1622float2(b2);
}

// Compute dot product of one NVFP4 group of 16 values (8 packed bytes + 1 FP8-E4M3 scale) with x[16]
// using Blackwell sm_120a native hardware cvt.rn.f16x2.e2m1x2 (zero LUT, zero bank conflicts!).
__device__ __forceinline__ float nvfp4_group16_dot_hw(const uint2 u, uint8_t scale_fp8, const float4* x4) {
    float s = 0.0f;

    const float4 a0 = x4[0];
    const float2 p0 = fp4x2_to_f32x2(static_cast<uint8_t>(u.x & 0xFFu));
    const float2 p1 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 8) & 0xFFu));
    s = fmaf(p0.x, a0.x, s);
    s = fmaf(p0.y, a0.y, s);
    s = fmaf(p1.x, a0.z, s);
    s = fmaf(p1.y, a0.w, s);

    const float4 a1 = x4[1];
    const float2 p2 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 16) & 0xFFu));
    const float2 p3 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 24) & 0xFFu));
    s = fmaf(p2.x, a1.x, s);
    s = fmaf(p2.y, a1.y, s);
    s = fmaf(p3.x, a1.z, s);
    s = fmaf(p3.y, a1.w, s);

    const float4 a2 = x4[2];
    const float2 p4 = fp4x2_to_f32x2(static_cast<uint8_t>(u.y & 0xFFu));
    const float2 p5 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 8) & 0xFFu));
    s = fmaf(p4.x, a2.x, s);
    s = fmaf(p4.y, a2.y, s);
    s = fmaf(p5.x, a2.z, s);
    s = fmaf(p5.y, a2.w, s);

    const float4 a3 = x4[3];
    const float2 p6 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 16) & 0xFFu));
    const float2 p7 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 24) & 0xFFu));
    s = fmaf(p6.x, a3.x, s);
    s = fmaf(p6.y, a3.y, s);
    s = fmaf(p7.x, a3.z, s);
    s = fmaf(p7.y, a3.w, s);

    return s * fp8_e4m3_to_f32(scale_fp8);
}

struct ExpertMetaPod {
    float gate_input_scale;
    float gate_weight_scale2;
    float up_input_scale;
    float up_weight_scale2;
    float down_input_scale;
    float down_weight_scale2;
};

__device__ __forceinline__ float gated_swiglu_act(float gv, float uv, float gate_softcap, float up_softcap) {
    const float sig = 1.0f / (1.0f + expf(-gv));
    const float g_eff = (gate_softcap > 0.0f) ? (tanhf(gv / gate_softcap) * gate_softcap) : gv;
    const float u_eff = (up_softcap > 0.0f) ? (tanhf(uv / up_softcap) * up_softcap) : uv;
    return (g_eff * sig) * u_eff;
}

__device__ __forceinline__ uint32_t fp8x2_to_f16x2_u32(uint16_t pair) {
    const __half2_raw h2 = fp8x2_e4m3_to_halfraw2(pair);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ float h16_lane_to_f32(uint32_t bits, int hi) {
    const uint16_t u = static_cast<uint16_t>(hi ? (bits >> 16) : (bits & 0xffffu));
    return __half2float(__ushort_as_half(u));
}

__device__ __forceinline__ void mma_m16n8k16_f16(float (&d)[4],
                                                 uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a2), "r"(a3), "r"(b1));
#else
    constexpr uint32_t mask = 0xffffffffu;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const float fa0[2] = {h16_lane_to_f32(a0, 0), h16_lane_to_f32(a0, 1)};
    const float fa1[2] = {h16_lane_to_f32(a1, 0), h16_lane_to_f32(a1, 1)};
    const float fa2[2] = {h16_lane_to_f32(a2, 0), h16_lane_to_f32(a2, 1)};
    const float fa3[2] = {h16_lane_to_f32(a3, 0), h16_lane_to_f32(a3, 1)};
    const float fb0[2] = {h16_lane_to_f32(b0, 0), h16_lane_to_f32(b0, 1)};
    const float fb1[2] = {h16_lane_to_f32(b1, 0), h16_lane_to_f32(b1, 1)};
    float d0 = d[0], d1 = d[1], d2 = d[2], d3 = d[3];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int hi = k & 1;
        const int tig = (k & 7) >> 1;
        const float av = __shfl_sync(mask, (k < 8 ? fa0 : fa2)[hi], 4 * g + tig);
        const float av8 = __shfl_sync(mask, (k < 8 ? fa1 : fa3)[hi], 4 * g + tig);
        const float bv0 = __shfl_sync(mask, (k < 8 ? fb0 : fb1)[hi], 4 * (2 * t) + tig);
        const float bv1 = __shfl_sync(mask, (k < 8 ? fb0 : fb1)[hi], 4 * (2 * t + 1) + tig);
        d0 = fmaf(av, bv0, d0);
        d1 = fmaf(av, bv1, d1);
        d2 = fmaf(av8, bv0, d2);
        d3 = fmaf(av8, bv1, d3);
    }
    d[0] = d0; d[1] = d1; d[2] = d2; d[3] = d3;
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
// Legacy half-rate QMMA on sm_120a (full-rate on sm_89); kept for bit-exact verification against QMMA.SF.
__device__ __forceinline__ void mma_m16n8k32_fp8_legacy(float (&d)[4],
                                                        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                        uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// On Blackwell sm_120a, plain FP8 QMMA runs at half rate (1024 vs 2048 flop/SM/clk).
// Using block-scaled kind::mxf8f6f4.block_scale.scale_vec::1X with unit UE8M0 scales (0x7f7f7f7f = 1.0)
// emits full-rate 2.0x QMMA.SF with exact FP8xFP8->FP32 arithmetic!
__device__ __forceinline__ void mma_m16n8k32_fp8(float (&d)[4],
                                                 uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 1200
    const uint32_t unit_sc = 0x7f7f7f7fu;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(unit_sc), "r"(unit_sc));
#else
    mma_m16n8k32_fp8_legacy(d, a0, a1, a2, a3, b0, b1);
#endif
}
#endif

// PDL coherence guard: prevents ptxas from hoisting predecessor activation loads above
// griddepcontrol.wait and ensures coherent L1/L2 reads (never stale ld.global.nc).
template <typename T>
__device__ __forceinline__ const T* pdl_coherent(const T* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("" : "+l"(ptr) :: "memory");
#endif
    return ptr;
}

__device__ __forceinline__ float4 ld_coherent_f4(const float* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    float4 v;
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p));
    return v;
#else
    return *reinterpret_cast<const float4*>(p);
#endif
}

__device__ __forceinline__ uint4 ld_coherent_u4(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
#else
    return *reinterpret_cast<const uint4*>(p);
#endif
}

__device__ __forceinline__ float ld_coherent_f32(const float* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    float v;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ uint32_t ld_coherent_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t v;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ int32_t ld_coherent_i32(const int32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    int32_t v;
    asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ uint16_t ld_coherent_u16(const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint16_t v;
    asm volatile("ld.global.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ uint64_t ld_coherent_u64(const uint64_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint64_t v;
    asm volatile("ld.global.u64 %0, [%1];" : "=l"(v) : "l"(p));
    return v;
#else
    return *p;
#endif
}

template <bool StreamHints>
__device__ __forceinline__ uint64_t stream_evict_policy() {
    if constexpr (StreamHints) {
        return l2::policy<l2::Evict::first>();
    } else {
        return 0ull;
    }
}

template <bool StreamHints>
__device__ __forceinline__ uint4 ld_w_u4(const void* p, uint64_t pol) {
    if constexpr (StreamHints) {
        return l2::ld_stream<l2::Evict::first>(p, pol);
    } else {
        (void) pol;
        return *reinterpret_cast<const uint4*>(p);
    }
}

template <bool StreamHints>
__device__ __forceinline__ uint2 ld_w_u2(const void* p, uint64_t pol) {
    if constexpr (StreamHints) {
        return l2::ld_stream_u2<l2::Evict::first>(p, pol);
    } else {
        (void) pol;
        return *reinterpret_cast<const uint2*>(p);
    }
}

template <bool StreamHints>
__device__ __forceinline__ uint32_t ld_w_u32(const void* p, uint64_t pol) {
    if constexpr (StreamHints) {
        return l2::ld_stream_u32<l2::Evict::first>(p, pol);
    } else {
        (void) pol;
        return *reinterpret_cast<const uint32_t*>(p);
    }
}

// Coherent version of load_x_f16_16_clamped for predecessor activations read after pdl_wait().
__device__ __forceinline__ void load_x_f16_16_clamped_coherent(const float* x_ptr, uint4& xv0, uint4& xv1) {
    const float4 f0 = ld_coherent_f4(x_ptr + 0u);
    const float4 f1 = ld_coherent_f4(x_ptr + 4u);
    const float4 f2 = ld_coherent_f4(x_ptr + 8u);
    const float4 f3 = ld_coherent_f4(x_ptr + 12u);
    auto cl = [](float v) -> float { return fminf(fmaxf(v, -65504.0f), 65504.0f); };
    const __half2 h0 = __floats2half2_rn(cl(f0.x), cl(f0.y));
    const __half2 h1 = __floats2half2_rn(cl(f0.z), cl(f0.w));
    const __half2 h2 = __floats2half2_rn(cl(f1.x), cl(f1.y));
    const __half2 h3 = __floats2half2_rn(cl(f1.z), cl(f1.w));
    const __half2 h4 = __floats2half2_rn(cl(f2.x), cl(f2.y));
    const __half2 h5 = __floats2half2_rn(cl(f2.z), cl(f2.w));
    const __half2 h6 = __floats2half2_rn(cl(f3.x), cl(f3.y));
    const __half2 h7 = __floats2half2_rn(cl(f3.z), cl(f3.w));
    xv0 = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                     *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
    xv1 = make_uint4(*reinterpret_cast<const uint32_t*>(&h4), *reinterpret_cast<const uint32_t*>(&h5),
                     *reinterpret_cast<const uint32_t*>(&h6), *reinterpret_cast<const uint32_t*>(&h7));
}

__device__ __forceinline__ uint16_t f32_to_f16_clamped(float v) {
    const float vc = fmaxf(-65504.0f, fminf(65504.0f, v));
    const __half h = __float2half_rn(vc);
    return *reinterpret_cast<const uint16_t*>(&h);
}

// Blackwell FP16 Tensor Core batched FP8 GEMM for 2 <= B <= 8 (large rows >= 1024: 64 rows/block, 4 warps/block).

__device__ __forceinline__ void load_x_f16_16_clamped(const float* __restrict__ x_ptr, uint4& xv0, uint4& xv1) {
    const float4* xp = reinterpret_cast<const float4*>(x_ptr);
    const float4 f0 = xp[0], f1 = xp[1], f2 = xp[2], f3 = xp[3];
    auto cl = [](float v) -> float { return fminf(fmaxf(v, -65504.0f), 65504.0f); };
    const __half2 h0 = __floats2half2_rn(cl(f0.x), cl(f0.y));
    const __half2 h1 = __floats2half2_rn(cl(f0.z), cl(f0.w));
    const __half2 h2 = __floats2half2_rn(cl(f1.x), cl(f1.y));
    const __half2 h3 = __floats2half2_rn(cl(f1.z), cl(f1.w));
    const __half2 h4 = __floats2half2_rn(cl(f2.x), cl(f2.y));
    const __half2 h5 = __floats2half2_rn(cl(f2.z), cl(f2.w));
    const __half2 h6 = __floats2half2_rn(cl(f3.x), cl(f3.y));
    const __half2 h7 = __floats2half2_rn(cl(f3.z), cl(f3.w));
    xv0 = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                     *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
    xv1 = make_uint4(*reinterpret_cast<const uint32_t*>(&h4), *reinterpret_cast<const uint32_t*>(&h5),
                     *reinterpret_cast<const uint32_t*>(&h6), *reinterpret_cast<const uint32_t*>(&h7));
}

__device__ __forceinline__ uint32_t fp4x2_scaled_to_f16x2_u32(uint8_t byte, __half2 sc2) {
    const __half2 h2 = __hmul2(__half2(fp4x2_e2m1_to_halfraw2(byte)), sc2);
    return *reinterpret_cast<const uint32_t*>(&h2);
}


struct Q6Block1024Pod {
    uint2 lo[64];      // 512 B: 16 exact 32-B sectors (half2-interleaved low-4-bits)
    uint2 hi_pair[32]; // 256 B: 8 exact 32-B sectors (paired K=64 even/odd high-2-bits)
    uint8_t gs[32];    //  32 B: 1 exact 32-B sector (32 FP8-E4M3 group scales)
};
static_assert(sizeof(Q6Block1024Pod) == 800);

// Monotonic uint64 order key for fused lm_head argmax/top-K (bit-exact with ops_hc_ple.cu f32_id_order_key).
__device__ __forceinline__ uint64_t q6_lmhead_order_key(float v, uint32_t id) {
    if (isnan(v)) v = -FLT_MAX;
    if (v == 0.0f) v = 0.0f;
    const uint32_t bits = __float_as_uint(v);
    const uint32_t ordered = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return (static_cast<uint64_t>(ordered) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - id);
}
__device__ __forceinline__ float q6_lmhead_key_to_f32(uint64_t key) {
    const uint32_t ordered = static_cast<uint32_t>(key >> 32);
    const uint32_t bits = (ordered & 0x80000000u) ? (ordered ^ 0x80000000u) : ~ordered;
    return __uint_as_float(bits);
}
__device__ __forceinline__ int32_t q6_lmhead_key_to_id(uint64_t key) {
    return static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(key & 0xFFFFFFFFull));
}

// Helper: in-place descending bitonic sort of 128 uint64_t keys in shared memory using 128 threads (64 active pairs).
__device__ __forceinline__ void bitonic_sort_128_desc_128t(uint64_t* s_arr, uint32_t tid) {
    for (uint32_t k_len = 2u; k_len <= 128u; k_len <<= 1) {
        for (uint32_t j_step = k_len >> 1; j_step > 0u; j_step >>= 1) {
            if (tid < 64u) {
                const uint32_t lo = ((tid & ~(j_step - 1u)) << 1) | (tid & (j_step - 1u));
                const uint32_t hi = lo | j_step;
                const bool desc = ((lo & k_len) == 0u);
                const uint64_t a = s_arr[lo];
                const uint64_t b = s_arr[hi];
                if (desc ? (a < b) : (a > b)) {
                    s_arr[lo] = b;
                    s_arr[hi] = a;
                }
            }
            __syncthreads();
        }
    }
}

void launch_f32_to_f16_vec(const float* src, uint16_t* dst, uint32_t n, cudaStream_t cs);

// Runtime Pascal (< sm_70) probe and dedicated sm_61 dispatch entrypoints (implemented in gemv_sm61.cu).
bool sm61_device();

bool hc_read_fused_fp8_batch_sm61(const Fp8Matrix& down,
                                  const Fp8Matrix& up,
                                  const float* xn_dev,
                                  float* partial_dev,
                                  float* mixed_dev,
                                  uint32_t batch,
                                  cudaStream_t cs,
                                  std::string& err,
                                  const uint16_t* block_inject_bf16,
                                  float* inject_out_dev);

bool shared_expert_fused_fp8_batch_sm61(const Fp8Matrix& gate_w,
                                        const Fp8Matrix& up_w,
                                        const Fp8Matrix& down_w,
                                        const uint16_t* expert_gate_bf16,
                                        const float* x_dev,
                                        uint16_t* x_f16_dev,
                                        uint16_t* inter_f16_dev,
                                        float* out_dev,
                                        float* gate_scalar_dev,
                                        uint32_t batch,
                                        cudaStream_t cs,
                                        std::string& err);

bool shared_expert_fused_mxfp8_batch_sm61(const MxFp8Matrix& gate_w,
                                          const MxFp8Matrix& up_w,
                                          const MxFp8Matrix& down_w,
                                          const uint16_t* expert_gate_bf16,
                                          const float* x_dev,
                                          uint16_t* x_f16_dev,
                                          uint16_t* inter_f16_dev,
                                          float* out_dev,
                                          float* gate_scalar_dev,
                                          uint32_t batch,
                                          cudaStream_t cs,
                                          std::string& err);

bool nvfp4_experts_batch_grouped_f16_sm61(const uint8_t* const* unique_slots_dev,
                                          const uint32_t* unique_off_dev,
                                          const uint32_t* unique_cnt_dev,
                                          uint32_t num_unique,
                                          const uint32_t* pair_tok_dev,
                                          const float* pair_w_dev,
                                          const float* x_dev,
                                          float* inter_dev,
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
                                          cudaStream_t cs,
                                          std::string& err,
                                          uint16_t* x_f16_dev,
                                          bool x_f16_ready,
                                          const uint32_t* num_unique_dev,
                                          bool has_softcap,
                                          float gate_softcap,
                                          float up_softcap);

bool gemv_nvfp4_batch_sm61(const Nvfp4Matrix& w,
                           const float* x_dev,
                           float* y_dev,
                           uint32_t batch,
                           void* stream,
                           std::string& err);

bool gemv_nvfp4_multi_batch_sm61(const Nvfp4Matrix* const* ws,
                                 float* const* ys,
                                 uint32_t n,
                                 const float* x_dev,
                                 uint32_t batch,
                                 void* stream,
                                 std::string& err,
                                 bool& handled);

bool gemv_nvfp4_gate_up_swiglu_batch_sm61(const Nvfp4Matrix& gate_w,
                                          const Nvfp4Matrix& up_w,
                                          const float* x_dev,
                                          float* out_dev,
                                          uint32_t batch,
                                          cudaStream_t cs,
                                          std::string& err);

bool gemv_q6_batch_sm61(const Q6Matrix& w,
                        const float* x_dev,
                        float* y_dev,
                        uint32_t batch,
                        void* stream,
                        std::string& err);

bool gemv_q6_multi_batch_sm61(const Q6Matrix* const* ws,
                              float* const* ys,
                              uint32_t n,
                              const float* x_dev,
                              uint32_t batch,
                              void* stream,
                              std::string& err,
                              bool& handled);

bool gemv_q6_gather_batch_sm61(const Q6Matrix& w,
                               const int32_t* row_ids_dev,
                               const uint32_t* n_rows_dev,
                               uint32_t max_rows,
                               const float* x_dev,
                               float* y_dev,
                               uint32_t batch,
                               cudaStream_t cs,
                               std::string& err);

bool gemv_q6_lmhead_argmax_tile16_sm61(const Q6Matrix& w,
                                       const float* x_dev,
                                       uint32_t batch,
                                       uint64_t* cta_best,
                                       uint32_t num_ctas,
                                       cudaStream_t cs,
                                       std::string& err);

bool gemv_q6_lmhead_topk_persistent_sm61(const Q6Matrix& w,
                                         const float* x_dev,
                                         uint64_t* cta_topk,
                                         uint32_t batch,
                                         uint32_t top_k,
                                         uint32_t num_ctas,
                                         cudaStream_t cs,
                                         std::string& err);

bool hc_read_fused_q6_fp8_batch_sm61(const Q6Matrix& down,
                                     const Fp8Matrix& up,
                                     const float* xn_dev,
                                     float* partial_dev,
                                     float* mixed_dev,
                                     uint32_t batch,
                                     cudaStream_t cs,
                                     std::string& err,
                                     const uint16_t* block_inject_bf16,
                                     float* inject_out_dev,
                                     bool inject_std_order = false,
                                     uint8_t* q8pkt16_dev = nullptr,
                                     bool* q8pkt16_written = nullptr);

// Phase 14A: Composable NVFP4 HC down/up kernel launchers (shared by hc_read_fused_q6_fp8_batch & hc_read_fused_nvfp4_batch).
bool launch_hc_down_splitk_nvfp4(const Nvfp4Matrix& down,
                                 const float* xn_dev,
                                 float* partial_dev,
                                 uint32_t batch,
                                 cudaStream_t cs,
                                 std::string& err,
                                 const uint16_t* block_inject_bf16,
                                 float* inject_out_dev);

bool launch_hc_up_silu_mix_4sk_nvfp4(const Nvfp4Matrix& up,
                                     const float* partial_dev,
                                     const float* xn_dev,
                                     float* mixed_dev,
                                     uint32_t batch,
                                     cudaStream_t cs,
                                     std::string& err);

// B6 lossless VRAM reclamation: Q6_32 256-col block hc.up + silu(x/4) + pre_gated_mix launcher (-35.4 MiB vs FP8!).
bool launch_hc_up_silu_mix_4sk_q6_256(const Fp8Matrix& up,
                                      const float* partial_dev,
                                      const float* xn_dev,
                                      float* mixed_dev,
                                      uint32_t batch,
                                      cudaStream_t cs,
                                      std::string& err);

}  // namespace detail
}  // namespace extensa::ops
