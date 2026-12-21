#include "ops_common.cuh"
#include "extensa/core/env_once.hpp"
#include "../../ops/gemv_common.cuh"
#include "extensa/ops/q8_per32.cuh"

#include <cooperative_groups.h>
#include <atomic>
#include <cstdlib>
#include <type_traits>

namespace extensa::models::qwen4_moe::kernels {
using namespace detail;

namespace {


__device__ __forceinline__ float4 ld_cs_f4(const float4* p) {
    float4 r;
    asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
                 : "l"(p));
    return r;
}

__device__ __forceinline__ void st_cs_f4(float4* p, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}

__global__ void replicate_embed_kernel(const uint16_t* __restrict__ emb_bf16,
                                       float* __restrict__ R,
                                       uint32_t hidden,
                                       uint32_t hc) {
    const uint32_t b = blockIdx.y;
    if ((hidden & 3u) == 0u) {
        const uint32_t d4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
        if (d4 >= hidden) return;
        const uint2 raw = *reinterpret_cast<const uint2*>(emb_bf16 + static_cast<size_t>(b) * hidden + d4);
        const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        const float4 v = make_float4(f01.x, f01.y, f23.x, f23.y);
        float* Rb = R + static_cast<size_t>(b) * hc * hidden;
        for (uint32_t c = 0; c < hc; ++c) {
            st_cs_f4(reinterpret_cast<float4*>(Rb + static_cast<size_t>(c) * hidden + d4), v);
        }
        return;
    }
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden) return;
    const float v = bf16_to_f32(emb_bf16[static_cast<size_t>(b) * hidden + d]);
    float* Rb = R + static_cast<size_t>(b) * hc * hidden;
    for (uint32_t c = 0; c < hc; ++c) {
        Rb[static_cast<size_t>(c) * hidden + d] = v;
    }
}

// 1 block of 256 threads per (stream c = blockIdx.x, token b = blockIdx.y).
// Fast register-cached float4 path for hidden==2048 reads R ONCE (2x less bandwidth) and optionally emits BF16 in-register!
__global__ void rmsnorm_per_stream_kernel(const float* __restrict__ in,
                                          const float* __restrict__ gamma,
                                          float* __restrict__ out,
                                          uint16_t* __restrict__ out_bf16,
                                          uint32_t hidden,
                                          uint32_t hc,
                                          float eps) {
    const uint32_t c = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const size_t gamma_base = static_cast<size_t>(c) * hidden;
    const size_t io_base = (static_cast<size_t>(b) * hc + c) * hidden;
    pdl_wait();

    if (hidden == 2048u) {
        const uint32_t d0 = tid * 4u;
        const uint32_t d1 = d0 + 1024u;
        const float4 x0 = *reinterpret_cast<const float4*>(in + io_base + d0);
        const float4 x1 = *reinterpret_cast<const float4*>(in + io_base + d1);
        float sum_sq = x0.x * x0.x + x0.y * x0.y + x0.z * x0.z + x0.w * x0.w +
                       x1.x * x1.x + x1.y * x1.y + x1.z * x1.z + x1.w * x1.w;
        __shared__ float smem[8];
        sum_sq = warp_sum(sum_sq);
        if ((tid & 31u) == 0u) smem[tid >> 5] = sum_sq;
        __syncthreads();
        float total = (tid < 8u) ? smem[tid] : 0.0f;
        total = warp_sum(total);
        __shared__ float inv_rms;
        if (tid == 0u) inv_rms = rsqrtf(total * (1.0f / 2048.0f) + eps);
        __syncthreads();
        const float sc = inv_rms;
        const float4 g0 = *reinterpret_cast<const float4*>(gamma + gamma_base + d0);
        const float4 g1 = *reinterpret_cast<const float4*>(gamma + gamma_base + d1);
        const float4 y0 = make_float4(x0.x * sc * g0.x, x0.y * sc * g0.y, x0.z * sc * g0.z, x0.w * sc * g0.w);
        const float4 y1 = make_float4(x1.x * sc * g1.x, x1.y * sc * g1.y, x1.z * sc * g1.z, x1.w * sc * g1.w);
        *reinterpret_cast<float4*>(out + io_base + d0) = y0;
        *reinterpret_cast<float4*>(out + io_base + d1) = y1;
        if (out_bf16 != nullptr) {
            const __nv_bfloat162 b00 = __floats2bfloat162_rn(y0.x, y0.y);
            const __nv_bfloat162 b01 = __floats2bfloat162_rn(y0.z, y0.w);
            const __nv_bfloat162 b10 = __floats2bfloat162_rn(y1.x, y1.y);
            const __nv_bfloat162 b11 = __floats2bfloat162_rn(y1.z, y1.w);
            *reinterpret_cast<uint2*>(out_bf16 + io_base + d0) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&b00), *reinterpret_cast<const uint32_t*>(&b01));
            *reinterpret_cast<uint2*>(out_bf16 + io_base + d1) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&b10), *reinterpret_cast<const uint32_t*>(&b11));
        }
        pdl_trigger();
        return;
    }
    float sum_sq = 0.0f;
    for (uint32_t d = tid; d < hidden; d += 256u) {
        const float x = in[io_base + d];
        sum_sq += x * x;
    }
    __shared__ float smem[8];
    sum_sq = warp_sum(sum_sq);
    if ((tid & 31u) == 0) smem[tid >> 5] = sum_sq;
    __syncthreads();
    float total = (tid < 8u) ? smem[tid] : 0.0f;
    total = warp_sum(total);
    __shared__ float inv_rms;
    if (tid == 0) inv_rms = rsqrtf(total / static_cast<float>(hidden) + eps);
    __syncthreads();
    const float sc = inv_rms;
    for (uint32_t d = tid; d < hidden; d += 256u) {
        const float y = in[io_base + d] * sc * gamma[gamma_base + d];
        out[io_base + d] = y;
        if (out_bf16 != nullptr) {
            const __nv_bfloat16 bv = __float2bfloat16(y);
            out_bf16[io_base + d] = *reinterpret_cast<const uint16_t*>(&bv);
        }
    }
    pdl_trigger();
}

__global__ void gr_down_silu_kernel(float* __restrict__ lo, uint32_t n, float inv_hc) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = lo[i] * inv_hc;
    lo[i] = x * sigmoidf(x);
}

__global__ void gr_down_silu_to_bf16_kernel(const float* __restrict__ lo,
                                            uint16_t* __restrict__ out_bf16,
                                            uint32_t n,
                                            float inv_hc) {
    const uint32_t i = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    if (i >= n) return;
    if (i + 3u < n) {
        const float4 f = *reinterpret_cast<const float4*>(lo + i);
        const float x0 = f.x * inv_hc, x1 = f.y * inv_hc, x2 = f.z * inv_hc, x3 = f.w * inv_hc;
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(x0 * sigmoidf(x0), x1 * sigmoidf(x1));
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(x2 * sigmoidf(x2), x3 * sigmoidf(x3));
        *reinterpret_cast<uint2*>(out_bf16 + i) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
    } else {
        for (uint32_t k = i; k < n; ++k) {
            const float x = lo[k] * inv_hc;
            const __nv_bfloat16 bv = __float2bfloat16(x * sigmoidf(x));
            out_bf16[k] = *reinterpret_cast<const uint16_t*>(&bv);
        }
    }
}

__global__ void gr_pre_gated_mix_kernel(const float* __restrict__ xn,
                                        const float* __restrict__ gate,
                                        float* __restrict__ mixed,
                                        uint32_t hidden,
                                        uint32_t hc) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t b = blockIdx.y;
    if (d >= hidden) return;
    pdl_wait();
    const size_t b_hc = static_cast<size_t>(b) * hc * hidden;
    float acc = 0.0f;
    for (uint32_t c = 0; c < hc; ++c) {
        const size_t idx = b_hc + static_cast<size_t>(c) * hidden + d;
        acc += xn[idx] * sigmoidf(gate[idx]);
    }
    mixed[static_cast<size_t>(b) * hidden + d] = acc / static_cast<float>(hc);
    pdl_trigger();
}

__global__ void gr_pre_gated_mix_bf16_gate_kernel(const float* __restrict__ xn,
                                                  const uint16_t* __restrict__ gate_bf16,
                                                  float* __restrict__ mixed,
                                                  uint16_t* __restrict__ mixed_bf16,
                                                  uint32_t hidden,
                                                  uint32_t hc) {
    const uint32_t d4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    const uint32_t b = blockIdx.y;
    if (d4 >= hidden) return;
    const size_t b_hc = static_cast<size_t>(b) * hc * hidden;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    if (d4 + 3u < hidden) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint32_t c = 0; c < hc; ++c) {
            const size_t idx = b_hc + static_cast<size_t>(c) * hidden + d4;
            const float4 xv = *reinterpret_cast<const float4*>(xn + idx);
            const uint2 gv = *reinterpret_cast<const uint2*>(gate_bf16 + idx);
            const float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.x));
            const float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.y));
            a0 = fmaf(xv.x, sigmoidf(g01.x), a0);
            a1 = fmaf(xv.y, sigmoidf(g01.y), a1);
            a2 = fmaf(xv.z, sigmoidf(g23.x), a2);
            a3 = fmaf(xv.w, sigmoidf(g23.y), a3);
        }
        const float o0 = a0 * inv_hc, o1 = a1 * inv_hc, o2 = a2 * inv_hc, o3 = a3 * inv_hc;
        const size_t out_off = static_cast<size_t>(b) * hidden + d4;
        *reinterpret_cast<float4*>(mixed + out_off) = make_float4(o0, o1, o2, o3);
        if (mixed_bf16 != nullptr) {
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(o0, o1);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(o2, o3);
            *reinterpret_cast<uint2*>(mixed_bf16 + out_off) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
        }
    } else {
        for (uint32_t d = d4; d < hidden; ++d) {
            float acc = 0.0f;
            for (uint32_t c = 0; c < hc; ++c) {
                const size_t idx = b_hc + static_cast<size_t>(c) * hidden + d;
                acc += xn[idx] * sigmoidf(bf16_to_f32(gate_bf16[idx]));
            }
            const float ov = acc * inv_hc;
            const size_t out_off = static_cast<size_t>(b) * hidden + d;
            mixed[out_off] = ov;
            if (mixed_bf16 != nullptr) {
                const __nv_bfloat16 bv = __float2bfloat16(ov);
                mixed_bf16[out_off] = *reinterpret_cast<const uint16_t*>(&bv);
            }
        }
    }
}

__global__ void gr_pre_gated_mix_bf16_xn_gate_kernel(const uint16_t* __restrict__ xn_bf16,
                                                     const uint16_t* __restrict__ gate_bf16,
                                                     float* __restrict__ mixed,
                                                     uint16_t* __restrict__ mixed_bf16,
                                                     uint32_t hidden,
                                                     uint32_t hc) {
    const uint32_t d4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    const uint32_t b = blockIdx.y;
    if (d4 >= hidden) return;
    const size_t b_hc = static_cast<size_t>(b) * hc * hidden;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    if (d4 + 3u < hidden) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint32_t c = 0; c < hc; ++c) {
            const size_t idx = b_hc + static_cast<size_t>(c) * hidden + d4;
            const uint2 xv = *reinterpret_cast<const uint2*>(xn_bf16 + idx);
            const uint2 gv = *reinterpret_cast<const uint2*>(gate_bf16 + idx);
            const float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            const float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            const float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.x));
            const float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.y));
            a0 = fmaf(x01.x, sigmoidf(g01.x), a0);
            a1 = fmaf(x01.y, sigmoidf(g01.y), a1);
            a2 = fmaf(x23.x, sigmoidf(g23.x), a2);
            a3 = fmaf(x23.y, sigmoidf(g23.y), a3);
        }
        const float o0 = a0 * inv_hc, o1 = a1 * inv_hc, o2 = a2 * inv_hc, o3 = a3 * inv_hc;
        const size_t out_off = static_cast<size_t>(b) * hidden + d4;
        *reinterpret_cast<float4*>(mixed + out_off) = make_float4(o0, o1, o2, o3);
        if (mixed_bf16 != nullptr) {
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(o0, o1);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(o2, o3);
            *reinterpret_cast<uint2*>(mixed_bf16 + out_off) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
        }
    } else {
        for (uint32_t d = d4; d < hidden; ++d) {
            float acc = 0.0f;
            for (uint32_t c = 0; c < hc; ++c) {
                const size_t idx = b_hc + static_cast<size_t>(c) * hidden + d;
                acc += bf16_to_f32(xn_bf16[idx]) * sigmoidf(bf16_to_f32(gate_bf16[idx]));
            }
            const float ov = acc * inv_hc;
            const size_t out_off = static_cast<size_t>(b) * hidden + d;
            mixed[out_off] = ov;
            if (mixed_bf16 != nullptr) {
                const __nv_bfloat16 bv = __float2bfloat16(ov);
                mixed_bf16[out_off] = *reinterpret_cast<const uint16_t*>(&bv);
            }
        }
    }
}

// Phase 14C: 1 CTA (256 threads) per token b for hidden==2048, hc==4.
// Computes mixed[b, 0..2047] in registers (2x float4/thread), streaming-stores optional F32,
// optional BF16, and optional rowwise dynamic FP8-E4M3 + scale in ONE pass (eliminates ~6.8 GB GDDR7!).
__global__ void __launch_bounds__(256, 4)
gr_pre_gated_mix_bf16_xn_gate_quant_kernel(const uint16_t* __restrict__ xn_bf16,
                                           const uint16_t* __restrict__ gate_bf16,
                                           float* __restrict__ mixed_f32,
                                           uint16_t* __restrict__ mixed_bf16,
                                           uint8_t* __restrict__ mixed_fp8,
                                           float* __restrict__ mixed_scales) {
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const size_t b_hc = static_cast<size_t>(b) * 8192u;
    const uint32_t d0 = tid * 4u;
    const uint32_t d1 = d0 + 1024u;

    float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        const size_t base = b_hc + static_cast<size_t>(c) * 2048u;
        const uint2 xv0 = *reinterpret_cast<const uint2*>(xn_bf16 + base + d0);
        const uint2 gv0 = *reinterpret_cast<const uint2*>(gate_bf16 + base + d0);
        const uint2 xv1 = *reinterpret_cast<const uint2*>(xn_bf16 + base + d1);
        const uint2 gv1 = *reinterpret_cast<const uint2*>(gate_bf16 + base + d1);
        const float2 x00 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv0.x));
        const float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv0.y));
        const float2 g00 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv0.x));
        const float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv0.y));
        acc0.x = fmaf(x00.x, sigmoidf(g00.x), acc0.x);
        acc0.y = fmaf(x00.y, sigmoidf(g00.y), acc0.y);
        acc0.z = fmaf(x01.x, sigmoidf(g01.x), acc0.z);
        acc0.w = fmaf(x01.y, sigmoidf(g01.y), acc0.w);
        const float2 x10 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv1.x));
        const float2 x11 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv1.y));
        const float2 g10 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv1.x));
        const float2 g11 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv1.y));
        acc1.x = fmaf(x10.x, sigmoidf(g10.x), acc1.x);
        acc1.y = fmaf(x10.y, sigmoidf(g10.y), acc1.y);
        acc1.z = fmaf(x11.x, sigmoidf(g11.x), acc1.z);
        acc1.w = fmaf(x11.y, sigmoidf(g11.y), acc1.w);
    }

    acc0.x *= 0.25f; acc0.y *= 0.25f; acc0.z *= 0.25f; acc0.w *= 0.25f;
    acc1.x *= 0.25f; acc1.y *= 0.25f; acc1.z *= 0.25f; acc1.w *= 0.25f;

    const size_t out_base = static_cast<size_t>(b) * 2048u;
    if (mixed_f32 != nullptr) {
        st_cs_f4(reinterpret_cast<float4*>(mixed_f32 + out_base + d0), acc0);
        st_cs_f4(reinterpret_cast<float4*>(mixed_f32 + out_base + d1), acc1);
    }
    if (mixed_bf16 != nullptr) {
        const __nv_bfloat162 b00 = __floats2bfloat162_rn(acc0.x, acc0.y);
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(acc0.z, acc0.w);
        const __nv_bfloat162 b10 = __floats2bfloat162_rn(acc1.x, acc1.y);
        const __nv_bfloat162 b11 = __floats2bfloat162_rn(acc1.z, acc1.w);
        *reinterpret_cast<uint2*>(mixed_bf16 + out_base + d0) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&b00), *reinterpret_cast<const uint32_t*>(&b01));
        *reinterpret_cast<uint2*>(mixed_bf16 + out_base + d1) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&b10), *reinterpret_cast<const uint32_t*>(&b11));
    }
    if (mixed_fp8 != nullptr) {
        float amax = fmaxf(fmaxf(fabsf(acc0.x), fabsf(acc0.y)), fmaxf(fabsf(acc0.z), fabsf(acc0.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(acc1.x), fabsf(acc1.y)), fmaxf(fabsf(acc1.z), fabsf(acc1.w))));
        amax = ::extensa::ops::detail::warp_reduce_max_abs_f32(amax);
        __shared__ float sm[8];
        if ((tid & 31u) == 0u) sm[tid >> 5] = amax;
        __syncthreads();
        if (tid < 32u) {
            float m = ::extensa::ops::detail::warp_reduce_max_abs_f32((tid < 8u) ? sm[tid] : 0.0f);
            if (tid == 0u) sm[0] = m;
        }
        __syncthreads();
        const float rmax = sm[0];
        const float sc = (rmax > 0.0f) ? fmaxf(rmax * (1.0f / 448.0f), 1e-30f) : 1.0f;
        const float inv = (rmax > 0.0f) ? (1.0f / sc) : 0.0f;
        if (tid == 0u) mixed_scales[b] = sc;
        const uint16_t p00 = f32x2_to_fp8x2_u16(acc0.x * inv, acc0.y * inv);
        const uint16_t p01 = f32x2_to_fp8x2_u16(acc0.z * inv, acc0.w * inv);
        const uint16_t p10 = f32x2_to_fp8x2_u16(acc1.x * inv, acc1.y * inv);
        const uint16_t p11 = f32x2_to_fp8x2_u16(acc1.z * inv, acc1.w * inv);
        *reinterpret_cast<uint32_t*>(mixed_fp8 + out_base + d0) =
            static_cast<uint32_t>(p00) | (static_cast<uint32_t>(p01) << 16);
        *reinterpret_cast<uint32_t*>(mixed_fp8 + out_base + d1) =
            static_cast<uint32_t>(p10) | (static_cast<uint32_t>(p11) << 16);
    }
}

// Phase 7C + 14C: 1 CTA of 512 threads (4 streams x 128 threads) per token (hidden==2048, hc==4).
// Fuses optional post-residual R update + per-stream RMSNorm + L2-compact xn_bf16 + token-wide FP8-E4M3 quant
// + L2-resident block_inject[4, 8192] dot product in ONE single read of R (eliminates ~100 GB/8K prefill!).
// kStreamR=true uses ld.global.cs / st.global.cs on R & block_out so 275 MiB R never evicts L2-resident xn/weights!
template <bool kPostRes, bool kHasInject, bool kStreamR>
__global__ void __launch_bounds__(512, 2)
gr_rmsnorm_fp8_inject_kernel(float* __restrict__ R,
                             const float* __restrict__ block_out,
                             const float* prev_inject,
                             const float* __restrict__ gamma,
                             uint16_t* __restrict__ xn_bf16_out,
                             uint8_t* __restrict__ x_fp8_out,
                             float* __restrict__ x_scales_out,
                             const uint16_t* __restrict__ block_inject_bf16,
                             float* next_inject_out,
                             float eps) {
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t c = tid >> 7;         // stream 0..3
    const uint32_t ltid = tid & 127u;    // 0..127 within stream
    const uint32_t wid = tid >> 5;       // 0..15
    const uint32_t sw = (tid >> 5) & 3u; // 0..3 warp within stream
    const uint32_t lane = tid & 31u;

    const size_t gamma_base = static_cast<size_t>(c) * 2048u;
    const size_t io_base = (static_cast<size_t>(b) * 4u + c) * 2048u;
    const size_t bo_base = static_cast<size_t>(b) * 2048u;

    const uint32_t d_off[4] = {ltid * 4u, ltid * 4u + 512u, ltid * 4u + 1024u, ltid * 4u + 1536u};
    float4 y[4];
    float sum_sq = 0.0f;

    if constexpr (kPostRes) {
        const float w = 2.0f * sigmoidf(prev_inject[static_cast<size_t>(b) * 4u + c] * 0.25f);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 rv = kStreamR
                ? ld_cs_f4(reinterpret_cast<const float4*>(R + io_base + d_off[i]))
                : *reinterpret_cast<const float4*>(R + io_base + d_off[i]);
            const float4 bv = kStreamR
                ? ld_cs_f4(reinterpret_cast<const float4*>(block_out + bo_base + d_off[i]))
                : *reinterpret_cast<const float4*>(block_out + bo_base + d_off[i]);
            const float4 nv = make_float4(fmaf(bv.x, w, rv.x), fmaf(bv.y, w, rv.y),
                                          fmaf(bv.z, w, rv.z), fmaf(bv.w, w, rv.w));
            if constexpr (kStreamR) {
                st_cs_f4(reinterpret_cast<float4*>(R + io_base + d_off[i]), nv);
            } else {
                *reinterpret_cast<float4*>(R + io_base + d_off[i]) = nv;
            }
            y[i] = nv;
            sum_sq = fmaf(nv.x, nv.x, fmaf(nv.y, nv.y, fmaf(nv.z, nv.z, fmaf(nv.w, nv.w, sum_sq))));
        }
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 rv = kStreamR
                ? ld_cs_f4(reinterpret_cast<const float4*>(R + io_base + d_off[i]))
                : *reinterpret_cast<const float4*>(R + io_base + d_off[i]);
            y[i] = rv;
            sum_sq = fmaf(rv.x, rv.x, fmaf(rv.y, rv.y, fmaf(rv.z, rv.z, fmaf(rv.w, rv.w, sum_sq))));
        }
    }

    __shared__ float sm_ss[4][4];
    __shared__ float sm_amax[16];
    __shared__ float sm_inj[4][16];

    sum_sq = warp_sum(sum_sq);
    if (lane == 0u) sm_ss[c][sw] = sum_sq;
    __syncthreads();

    const float total_c = sm_ss[c][0] + sm_ss[c][1] + sm_ss[c][2] + sm_ss[c][3];
    const float inv_rms = rsqrtf(total_c * (1.0f / 2048.0f) + eps);

    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 g = *reinterpret_cast<const float4*>(gamma + gamma_base + d_off[i]);
        const float4 nv = make_float4(y[i].x * inv_rms * g.x, y[i].y * inv_rms * g.y,
                                      y[i].z * inv_rms * g.z, y[i].w * inv_rms * g.w);
        y[i] = nv;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(nv.x), fabsf(nv.y)), fmaxf(fabsf(nv.z), fabsf(nv.w))));
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(nv.x, nv.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(nv.z, nv.w);
        *reinterpret_cast<uint2*>(xn_bf16_out + io_base + d_off[i]) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
    }

    amax = ::extensa::ops::detail::warp_reduce_max_abs_f32(amax);
    if (lane == 0u) sm_amax[wid] = amax;

    if constexpr (kHasInject) {
        const size_t inj_col_base = static_cast<size_t>(c) * 2048u;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint16_t* wj = block_inject_bf16 + static_cast<size_t>(j) * 8192u + inj_col_base;
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint2 raw = *reinterpret_cast<const uint2*>(wj + d_off[i]);
                const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                dot = fmaf(y[i].x, f01.x, fmaf(y[i].y, f01.y, fmaf(y[i].z, f23.x, fmaf(y[i].w, f23.y, dot))));
            }
            dot = warp_sum(dot);
            if (lane == 0u) sm_inj[j][wid] = dot;
        }
    }
    __syncthreads();

    if (wid == 0u) {
        float m = (lane < 16u) ? sm_amax[lane] : 0.0f;
        m = ::extensa::ops::detail::warp_reduce_max_abs_f32(m);
        if (lane == 0u) sm_amax[0] = m;
    }
    if constexpr (kHasInject) {
        if (wid < 4u) {
            float v = (lane < 16u) ? sm_inj[wid][lane] : 0.0f;
            v = warp_sum(v);
            if (lane == 0u) next_inject_out[static_cast<size_t>(b) * 4u + wid] = v;
        }
    }
    __syncthreads();

    const float rmax = sm_amax[0];
    const float sc = (rmax > 0.0f) ? fmaxf(rmax * (1.0f / 448.0f), 1e-30f) : 1.0f;
    const float inv_sc = (rmax > 0.0f) ? (1.0f / sc) : 0.0f;
    if (tid == 0u) x_scales_out[b] = sc;

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint16_t p0 = f32x2_to_fp8x2_u16(y[i].x * inv_sc, y[i].y * inv_sc);
        const uint16_t p1 = f32x2_to_fp8x2_u16(y[i].z * inv_sc, y[i].w * inv_sc);
        *reinterpret_cast<uint32_t*>(x_fp8_out + io_base + d_off[i]) =
            static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    }
}

__global__ void gr_post_residual_kernel(float* __restrict__ R,
                                        const float* __restrict__ block_out,
                                        const float* __restrict__ inject,
                                        uint32_t hidden,
                                        uint32_t hc) {
    const uint32_t b = blockIdx.y;
    if ((hidden & 3u) == 0u) {
        const uint32_t h4 = hidden >> 2;
        const uint32_t i4 = blockIdx.x * blockDim.x + threadIdx.x;
        if (i4 >= h4 * hc) return;
        const uint32_t c = i4 / h4;
        const uint32_t d4 = (i4 - c * h4) << 2;
        const float w = 2.0f * sigmoidf(inject[static_cast<size_t>(b) * hc + c] / static_cast<float>(hc));
        const size_t r_off = (static_cast<size_t>(b) * hc + c) * hidden + d4;
        const float4 rv = *reinterpret_cast<const float4*>(R + r_off);
        const float4 bv = *reinterpret_cast<const float4*>(block_out + static_cast<size_t>(b) * hidden + d4);
        *reinterpret_cast<float4*>(R + r_off) =
            make_float4(fmaf(bv.x, w, rv.x), fmaf(bv.y, w, rv.y), fmaf(bv.z, w, rv.z), fmaf(bv.w, w, rv.w));
        return;
    }
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = hidden * hc;
    if (i >= total) return;
    const uint32_t c = i / hidden;
    const uint32_t d = i % hidden;
    const float w = 2.0f * sigmoidf(inject[static_cast<size_t>(b) * hc + c] / static_cast<float>(hc));
    R[static_cast<size_t>(b) * total + i] += block_out[static_cast<size_t>(b) * hidden + d] * w;
}

// Fused residual write + next per-stream RMSNorm: Grid (hc, batch), Block 256.
// Fast register-cached float4 path for hidden==2048 reads R ONCE and optionally emits BF16 in-register!
template <bool Q8>
__global__ void gr_post_residual_rmsnorm_kernel(float* __restrict__ R,
                                                const float* __restrict__ block_out,
                                                const float* __restrict__ inject,
                                                const float* __restrict__ next_gamma,
                                                float* __restrict__ xn_out,
                                                uint16_t* __restrict__ xn_bf16_out,
                                                uint32_t hidden,
                                                uint32_t hc,
                                                float eps,
                                                uint8_t* __restrict__ q8_out,
                                                int32_t* __restrict__ q8_sum16,
                                                float* __restrict__ q8_sc) {
    const uint32_t c = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const size_t gamma_base = static_cast<size_t>(c) * hidden;
    const size_t r_base = (static_cast<size_t>(b) * hc + c) * hidden;
    const size_t bo_base = static_cast<size_t>(b) * hidden;
    pdl_wait();
    const float w = 2.0f * sigmoidf(inject[static_cast<size_t>(b) * hc + c] / static_cast<float>(hc));

    if (hidden == 2048u) {
        const uint32_t d0 = tid * 4u;
        const uint32_t d1 = d0 + 1024u;
        const float4 r0 = *reinterpret_cast<const float4*>(R + r_base + d0);
        const float4 r1 = *reinterpret_cast<const float4*>(R + r_base + d1);
        const float4 bo0 = *reinterpret_cast<const float4*>(block_out + bo_base + d0);
        const float4 bo1 = *reinterpret_cast<const float4*>(block_out + bo_base + d1);
        const float4 rv0 = make_float4(fmaf(bo0.x, w, r0.x), fmaf(bo0.y, w, r0.y), fmaf(bo0.z, w, r0.z), fmaf(bo0.w, w, r0.w));
        const float4 rv1 = make_float4(fmaf(bo1.x, w, r1.x), fmaf(bo1.y, w, r1.y), fmaf(bo1.z, w, r1.z), fmaf(bo1.w, w, r1.w));
        *reinterpret_cast<float4*>(R + r_base + d0) = rv0;
        *reinterpret_cast<float4*>(R + r_base + d1) = rv1;
        float sum_sq = rv0.x * rv0.x + rv0.y * rv0.y + rv0.z * rv0.z + rv0.w * rv0.w +
                       rv1.x * rv1.x + rv1.y * rv1.y + rv1.z * rv1.z + rv1.w * rv1.w;
        __shared__ float smem[8];
        sum_sq = warp_sum(sum_sq);
        if ((tid & 31u) == 0u) smem[tid >> 5] = sum_sq;
        __syncthreads();
        float total = (tid < 8u) ? smem[tid] : 0.0f;
        total = warp_sum(total);
        __shared__ float inv_rms;
        if (tid == 0u) inv_rms = rsqrtf(total * (1.0f / 2048.0f) + eps);
        __syncthreads();
        const float sc = inv_rms;
        const float4 g0 = *reinterpret_cast<const float4*>(next_gamma + gamma_base + d0);
        const float4 g1 = *reinterpret_cast<const float4*>(next_gamma + gamma_base + d1);
        const float4 y0 = make_float4(rv0.x * sc * g0.x, rv0.y * sc * g0.y, rv0.z * sc * g0.z, rv0.w * sc * g0.w);
        const float4 y1 = make_float4(rv1.x * sc * g1.x, rv1.y * sc * g1.y, rv1.z * sc * g1.z, rv1.w * sc * g1.w);
        *reinterpret_cast<float4*>(xn_out + r_base + d0) = y0;
        *reinterpret_cast<float4*>(xn_out + r_base + d1) = y1;
        if constexpr (Q8) {
            // Row b of the HC down input is [hc][2048]: column c * 2048 + d.
            ::extensa::ops::q8q6_x4_warp_store(y0, q8_out, q8_sum16, q8_sc, b, c * 2048u + d0, hc * 2048u);
            ::extensa::ops::q8q6_x4_warp_store(y1, q8_out, q8_sum16, q8_sc, b, c * 2048u + d1, hc * 2048u);
        }
        if (xn_bf16_out != nullptr) {
            const __nv_bfloat162 b00 = __floats2bfloat162_rn(y0.x, y0.y);
            const __nv_bfloat162 b01 = __floats2bfloat162_rn(y0.z, y0.w);
            const __nv_bfloat162 b10 = __floats2bfloat162_rn(y1.x, y1.y);
            const __nv_bfloat162 b11 = __floats2bfloat162_rn(y1.z, y1.w);
            *reinterpret_cast<uint2*>(xn_bf16_out + r_base + d0) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&b00), *reinterpret_cast<const uint32_t*>(&b01));
            *reinterpret_cast<uint2*>(xn_bf16_out + r_base + d1) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&b10), *reinterpret_cast<const uint32_t*>(&b11));
        }
        pdl_trigger();
        return;
    }

    float sum_sq = 0.0f;
    for (uint32_t d = tid; d < hidden; d += 256u) {
        const float rv = fmaf(block_out[bo_base + d], w, R[r_base + d]);
        R[r_base + d] = rv;
        sum_sq = fmaf(rv, rv, sum_sq);
    }
    __shared__ float smem[8];
    sum_sq = warp_sum(sum_sq);
    if ((tid & 31u) == 0) smem[tid >> 5] = sum_sq;
    __syncthreads();
    float total = (tid < 8u) ? smem[tid] : 0.0f;
    total = warp_sum(total);
    __shared__ float inv_rms;
    if (tid == 0) inv_rms = rsqrtf(total / static_cast<float>(hidden) + eps);
    __syncthreads();
    const float sc = inv_rms;
    for (uint32_t d = tid; d < hidden; d += 256u) {
        const float y = R[r_base + d] * sc * next_gamma[gamma_base + d];
        xn_out[r_base + d] = y;
        if (xn_bf16_out != nullptr) {
            const __nv_bfloat16 bv = __float2bfloat16(y);
            xn_bf16_out[r_base + d] = *reinterpret_cast<const uint16_t*>(&bv);
        }
    }
    pdl_trigger();
}

__global__ void ple_dequant_fp8_kernel(const uint8_t* __restrict__ raw,
                                       float scale,
                                       float* __restrict__ out,
                                       uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = fp8_e4m3_to_f32(raw[i]) * scale;
}

// 1 block of 256 threads per (stream c = 0..hc-1, token b = 0..batch-1).
__global__ void ple_gate_broadcast_kernel(const float* __restrict__ key,
                                          const float* __restrict__ query,
                                          const float* __restrict__ val,
                                          float* __restrict__ gated,
                                          uint32_t hidden,
                                          uint32_t hc) {
    const uint32_t c = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const size_t base = (static_cast<size_t>(b) * hc + c) * hidden;
    const float* val_b = val + static_cast<size_t>(b) * hidden;
    float dot = 0.0f;
    for (uint32_t d = tid; d < hidden; d += 256u) {
        dot += key[base + d] * query[base + d];
    }
    __shared__ float smem[8];
    dot = warp_sum(dot);
    if ((tid & 31u) == 0) smem[tid >> 5] = dot;
    __syncthreads();
    float total = (tid < 8u) ? smem[tid] : 0.0f;
    total = warp_sum(total);
    __shared__ float s_gate;
    if (tid == 0) {
        const float s = total * rsqrtf(static_cast<float>(hidden));
        const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        s_gate = sigmoidf(sgn * mag);
    }
    __syncthreads();
    const float g = s_gate;
    for (uint32_t d = tid; d < hidden; d += 256u) {
        gated[base + d] = val_b[d] * g;
    }
}

// Phase 8C: 1 block of 256 threads per (stream c = blockIdx.x, token b = blockIdx.y).
// Fuses rmsnorm(key_raw) + rmsnorm(R) + signed-sqrt gate dot + rmsnorm(val * g) in registers!
// Eliminates 3 kernel launches and ~2.2 GB of DRAM R/W per 8.4K prefill!
__global__ void ple_norm_gate_conv_norm_kernel(const float* __restrict__ key_raw,
                                               const float* __restrict__ R,
                                               const float* __restrict__ val,
                                               const float* __restrict__ norm_key,
                                               const float* __restrict__ norm_query,
                                               const float* __restrict__ norm_conv,
                                               float* __restrict__ norm_out,
                                               float* __restrict__ gate_scalars_out,
                                               uint32_t hidden,
                                               uint32_t hc,
                                               float eps) {
    const uint32_t c = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const size_t gamma_base = static_cast<size_t>(c) * hidden;
    const size_t io_base = (static_cast<size_t>(b) * hc + c) * hidden;
    const size_t val_base = static_cast<size_t>(b) * hidden;

    __shared__ float sm_a[8];
    __shared__ float sm_b[8];
    __shared__ float s_scalars[3];

    if (hidden == 2048u) {
        const uint32_t d0 = tid * 4u;
        const uint32_t d1 = d0 + 1024u;
        const float4 k0 = *reinterpret_cast<const float4*>(key_raw + io_base + d0);
        const float4 k1 = *reinterpret_cast<const float4*>(key_raw + io_base + d1);
        const float4 q0 = *reinterpret_cast<const float4*>(R + io_base + d0);
        const float4 q1 = *reinterpret_cast<const float4*>(R + io_base + d1);

        float ssk = k0.x * k0.x + k0.y * k0.y + k0.z * k0.z + k0.w * k0.w +
                    k1.x * k1.x + k1.y * k1.y + k1.z * k1.z + k1.w * k1.w;
        float ssq = q0.x * q0.x + q0.y * q0.y + q0.z * q0.z + q0.w * q0.w +
                    q1.x * q1.x + q1.y * q1.y + q1.z * q1.z + q1.w * q1.w;
        ssk = warp_sum(ssk);
        ssq = warp_sum(ssq);
        if (lane == 0u) {
            sm_a[wid] = ssk;
            sm_b[wid] = ssq;
        }
        __syncthreads();
        if (wid == 0u) {
            float tk = (lane < 8u) ? sm_a[lane] : 0.0f;
            float tq = (lane < 8u) ? sm_b[lane] : 0.0f;
            tk = warp_sum(tk);
            tq = warp_sum(tq);
            if (lane == 0u) {
                s_scalars[0] = rsqrtf(tk * (1.0f / 2048.0f) + eps);
                s_scalars[1] = rsqrtf(tq * (1.0f / 2048.0f) + eps);
            }
        }
        __syncthreads();

        const float inv_k = s_scalars[0];
        const float inv_q = s_scalars[1];
        const float4 gk0 = *reinterpret_cast<const float4*>(norm_key + gamma_base + d0);
        const float4 gk1 = *reinterpret_cast<const float4*>(norm_key + gamma_base + d1);
        const float4 gq0 = *reinterpret_cast<const float4*>(norm_query + gamma_base + d0);
        const float4 gq1 = *reinterpret_cast<const float4*>(norm_query + gamma_base + d1);

        float dot = (k0.x * inv_k * gk0.x) * (q0.x * inv_q * gq0.x) +
                    (k0.y * inv_k * gk0.y) * (q0.y * inv_q * gq0.y) +
                    (k0.z * inv_k * gk0.z) * (q0.z * inv_q * gq0.z) +
                    (k0.w * inv_k * gk0.w) * (q0.w * inv_q * gq0.w) +
                    (k1.x * inv_k * gk1.x) * (q1.x * inv_q * gq1.x) +
                    (k1.y * inv_k * gk1.y) * (q1.y * inv_q * gq1.y) +
                    (k1.z * inv_k * gk1.z) * (q1.z * inv_q * gq1.z) +
                    (k1.w * inv_k * gk1.w) * (q1.w * inv_q * gq1.w);

        const float4 v0 = *reinterpret_cast<const float4*>(val + val_base + d0);
        const float4 v1 = *reinterpret_cast<const float4*>(val + val_base + d1);
        float ssv = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w +
                    v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;

        dot = warp_sum(dot);
        ssv = warp_sum(ssv);
        if (lane == 0u) {
            sm_a[wid] = dot;
            sm_b[wid] = ssv;
        }
        __syncthreads();
        if (wid == 0u) {
            float td = (lane < 8u) ? sm_a[lane] : 0.0f;
            float tv = (lane < 8u) ? sm_b[lane] : 0.0f;
            td = warp_sum(td);
            tv = warp_sum(tv);
            if (lane == 0u) {
                const float s = td * rsqrtf(2048.0f);
                const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
                const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
                const float g = sigmoidf(sgn * mag);
                gate_scalars_out[static_cast<size_t>(b) * hc + c] = g;
                s_scalars[2] = g * rsqrtf((tv * (g * g)) * (1.0f / 2048.0f) + eps);
            }
        }
        __syncthreads();

        const float sc = s_scalars[2];
        const float4 gc0 = *reinterpret_cast<const float4*>(norm_conv + gamma_base + d0);
        const float4 gc1 = *reinterpret_cast<const float4*>(norm_conv + gamma_base + d1);
        *reinterpret_cast<float4*>(norm_out + io_base + d0) =
            make_float4(v0.x * sc * gc0.x, v0.y * sc * gc0.y, v0.z * sc * gc0.z, v0.w * sc * gc0.w);
        *reinterpret_cast<float4*>(norm_out + io_base + d1) =
            make_float4(v1.x * sc * gc1.x, v1.y * sc * gc1.y, v1.z * sc * gc1.z, v1.w * sc * gc1.w);
        return;
    }

    float ssk = 0.0f, ssq = 0.0f;
    for (uint32_t d = tid; d < hidden; d += 256u) {
        const float kv = key_raw[io_base + d];
        const float qv = R[io_base + d];
        ssk += kv * kv;
        ssq += qv * qv;
    }
    ssk = warp_sum(ssk);
    ssq = warp_sum(ssq);
    if (lane == 0u) {
        sm_a[wid] = ssk;
        sm_b[wid] = ssq;
    }
    __syncthreads();
    if (wid == 0u) {
        float tk = warp_sum((lane < 8u) ? sm_a[lane] : 0.0f);
        float tq = warp_sum((lane < 8u) ? sm_b[lane] : 0.0f);
        if (lane == 0u) {
            s_scalars[0] = rsqrtf(tk / static_cast<float>(hidden) + eps);
            s_scalars[1] = rsqrtf(tq / static_cast<float>(hidden) + eps);
        }
    }
    __syncthreads();
    const float inv_k = s_scalars[0];
    const float inv_q = s_scalars[1];
    float dot = 0.0f, ssv = 0.0f;
    for (uint32_t d = tid; d < hidden; d += 256u) {
        const float kn = key_raw[io_base + d] * inv_k * norm_key[gamma_base + d];
        const float qn = R[io_base + d] * inv_q * norm_query[gamma_base + d];
        dot += kn * qn;
        const float vv = val[val_base + d];
        ssv += vv * vv;
    }
    dot = warp_sum(dot);
    ssv = warp_sum(ssv);
    if (lane == 0u) {
        sm_a[wid] = dot;
        sm_b[wid] = ssv;
    }
    __syncthreads();
    if (wid == 0u) {
        float td = warp_sum((lane < 8u) ? sm_a[lane] : 0.0f);
        float tv = warp_sum((lane < 8u) ? sm_b[lane] : 0.0f);
        if (lane == 0u) {
            const float s = td * rsqrtf(static_cast<float>(hidden));
            const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
            const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
            const float g = sigmoidf(sgn * mag);
            gate_scalars_out[static_cast<size_t>(b) * hc + c] = g;
            s_scalars[2] = g * rsqrtf((tv * (g * g)) / static_cast<float>(hidden) + eps);
        }
    }
    __syncthreads();
    const float sc = s_scalars[2];
    for (uint32_t d = tid; d < hidden; d += 256u) {
        norm_out[io_base + d] = val[val_base + d] * sc * norm_conv[gamma_base + d];
    }
}

template <bool HasBranch>
__global__ void ple_dilated_conv_residual_gated_window_kernel(float* __restrict__ hist,
                                                              const float* __restrict__ norm,
                                                              const float* __restrict__ conv_w,
                                                              const float* __restrict__ val,
                                                              const float* __restrict__ gate_scalars,
                                                              float* __restrict__ R,
                                                              uint32_t hidden,
                                                              uint32_t hc,
                                                              uint32_t batch,
                                                              bool write_hist,
                                                              uint8_t save0_mask,
                                                              uint8_t save1_mask,
                                                              uint8_t load0_mask,
                                                              uint8_t load1_mask,
                                                              uint32_t branch_split) {
    const uint32_t hc_dim = hidden * hc;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    const uint32_t stream_c = c / hidden;
    const uint32_t d = c - stream_c * hidden;
    float* h = hist + static_cast<size_t>(c) * 9u;
    float r0 = h[0], r1 = h[1], r2 = h[2], r3 = h[3], r4 = h[4], r5 = h[5], r6 = h[6], r7 = h[7], r8 = h[8];
    float f0_0 = 0.0f, f0_1 = 0.0f, f0_2 = 0.0f, f0_3 = 0.0f, f0_4 = 0.0f, f0_5 = 0.0f, f0_6 = 0.0f, f0_7 = 0.0f, f0_8 = 0.0f;
    float f1_0 = 0.0f, f1_1 = 0.0f, f1_2 = 0.0f, f1_3 = 0.0f, f1_4 = 0.0f, f1_5 = 0.0f, f1_6 = 0.0f, f1_7 = 0.0f, f1_8 = 0.0f;
    const float* w = conv_w + static_cast<size_t>(c) * 4u;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];

    for (uint32_t t = 0u; t < batch; ++t) {
        if constexpr (HasBranch) {
            const uint32_t bit = (t < 8u) ? (1u << t) : 0u;
            if ((load0_mask & bit) != 0u || (load0_mask == 0u && branch_split > 0u && t == branch_split)) {
                r0 = f0_0; r1 = f0_1; r2 = f0_2; r3 = f0_3; r4 = f0_4; r5 = f0_5; r6 = f0_6; r7 = f0_7; r8 = f0_8;
            } else if ((load1_mask & bit) != 0u) {
                r0 = f1_0; r1 = f1_1; r2 = f1_2; r3 = f1_3; r4 = f1_4; r5 = f1_5; r6 = f1_6; r7 = f1_7; r8 = f1_8;
            }
        }
        const size_t idx = static_cast<size_t>(t) * hc_dim + c;
        const float cur = norm[idx];
        const float sum = r0 * w0 + r3 * w1 + r6 * w2 + cur * w3;
        const float act = sum * sigmoidf(sum);
        const float g = gate_scalars[static_cast<size_t>(t) * hc + stream_c];
        const float gated_v = val[static_cast<size_t>(t) * hidden + d] * g;
        R[idx] += gated_v + act;
        r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7; r7 = r8; r8 = cur;
        if constexpr (HasBranch) {
            const uint32_t bit = (t < 8u) ? (1u << t) : 0u;
            if ((save0_mask & bit) != 0u || (save0_mask == 0u && branch_split > 0u && t == 0u)) {
                f0_0 = r0; f0_1 = r1; f0_2 = r2; f0_3 = r3; f0_4 = r4; f0_5 = r5; f0_6 = r6; f0_7 = r7; f0_8 = r8;
            }
            if ((save1_mask & bit) != 0u) {
                f1_0 = r0; f1_1 = r1; f1_2 = r2; f1_3 = r3; f1_4 = r4; f1_5 = r5; f1_6 = r6; f1_7 = r7; f1_8 = r8;
            }
        }
    }
    if (write_hist) {
        h[0] = r0; h[1] = r1; h[2] = r2; h[3] = r3; h[4] = r4; h[5] = r5; h[6] = r6; h[7] = r7; h[8] = r8;
    }
}

__global__ void ple_dilated_conv_residual_kernel(float* __restrict__ hist,
                                                 const float* __restrict__ norm,
                                                 const float* __restrict__ conv_w,
                                                 const float* __restrict__ gated,
                                                 float* __restrict__ R,
                                                 uint32_t hc_dim) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    float* h = hist + static_cast<size_t>(c) * 9u;
    const float cur = norm[c];
    const float x0 = h[0];  // t - 9
    const float x1 = h[3];  // t - 6
    const float x2 = h[6];  // t - 3
    const float* w = conv_w + static_cast<size_t>(c) * 4u;
    const float sum = x0 * w[0] + x1 * w[1] + x2 * w[2] + cur * w[3];
    const float act = sum * sigmoidf(sum);
    R[c] += gated[c] + act;

    // Shift 9-slot history ring forward by 1
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = h[i + 1];
    h[8] = cur;
}

// Batched PLE dilated conv1d across `batch` tokens in ONE launch: keeps 9-slot history + 4 weights in registers!
// When snap_base != nullptr, writes post-step-t 9-slot history directly into verify small snapshot slots (0 D2D copies!).
template <bool HasBranch>
__global__ void ple_dilated_conv_residual_window_kernel(float* __restrict__ hist,
                                                        const float* __restrict__ norm,
                                                        const float* __restrict__ conv_w,
                                                        const float* __restrict__ gated,
                                                        float* __restrict__ R,
                                                        uint32_t hc_dim,
                                                        uint32_t batch,
                                                        uint8_t* __restrict__ snap_base,
                                                        uint64_t snap_stride_bytes,
                                                        uint64_t ple_small_off_bytes,
                                                        bool write_hist,
                                                        uint32_t branch_split,
                                                        uint8_t save0_mask,
                                                        uint8_t save1_mask,
                                                        uint8_t load0_mask,
                                                        uint8_t load1_mask) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    float* h = hist + static_cast<size_t>(c) * 9u;
    float r0 = h[0], r1 = h[1], r2 = h[2], r3 = h[3], r4 = h[4], r5 = h[5], r6 = h[6], r7 = h[7], r8 = h[8];
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f, f4 = 0.0f, f5 = 0.0f, f6 = 0.0f, f7 = 0.0f, f8 = 0.0f;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f, g8 = 0.0f;
    const float* w = conv_w + static_cast<size_t>(c) * 4u;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];

    for (uint32_t t = 0u; t < batch; ++t) {
        if constexpr (HasBranch) {
            const uint32_t bit = (t < 8u) ? (1u << t) : 0u;
            if ((load0_mask & bit) != 0u || (load0_mask == 0u && branch_split > 0u && t == branch_split)) {
                r0 = f0; r1 = f1; r2 = f2; r3 = f3; r4 = f4; r5 = f5; r6 = f6; r7 = f7; r8 = f8;
            } else if ((load1_mask & bit) != 0u) {
                r0 = g0; r1 = g1; r2 = g2; r3 = g3; r4 = g4; r5 = g5; r6 = g6; r7 = g7; r8 = g8;
            }
        }
        const size_t idx = static_cast<size_t>(t) * hc_dim + c;
        const float cur = norm[idx];
        const float sum = r0 * w0 + r3 * w1 + r6 * w2 + cur * w3;
        const float act = sum * sigmoidf(sum);
        R[idx] += gated[idx] + act;
        r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7; r7 = r8; r8 = cur;
        if constexpr (HasBranch) {
            const uint32_t bit = (t < 8u) ? (1u << t) : 0u;
            if ((save0_mask & bit) != 0u || (save0_mask == 0u && branch_split > 0u && t == 0u)) {
                f0 = r0; f1 = r1; f2 = r2; f3 = r3; f4 = r4; f5 = r5; f6 = r6; f7 = r7; f8 = r8;
            }
            if ((save1_mask & bit) != 0u) {
                g0 = r0; g1 = r1; g2 = r2; g3 = r3; g4 = r4; g5 = r5; g6 = r6; g7 = r7; g8 = r8;
            }
        }
        if (snap_base != nullptr && (t + 1u) < batch) {
            float* sh = reinterpret_cast<float*>(
                            snap_base + static_cast<size_t>(t) * snap_stride_bytes + ple_small_off_bytes) +
                        static_cast<size_t>(c) * 9u;
            sh[0] = r0; sh[1] = r1; sh[2] = r2; sh[3] = r3; sh[4] = r4;
            sh[5] = r5; sh[6] = r6; sh[7] = r7; sh[8] = r8;
        }
    }
    if (write_hist) {
        h[0] = r0; h[1] = r1; h[2] = r2; h[3] = r3; h[4] = r4; h[5] = r5; h[6] = r6; h[7] = r7; h[8] = r8;
    }
}

__global__ void ple_commit_hist_window_kernel(float* __restrict__ hist,
                                              const float* __restrict__ verify_ple_norm,
                                              uint32_t accepted,
                                              uint32_t hc_dim,
                                              uint32_t branch_b_start,
                                              uint64_t path_packed) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    float* h = hist + static_cast<size_t>(c) * 9u;
    float r0 = h[0], r1 = h[1], r2 = h[2], r3 = h[3], r4 = h[4], r5 = h[5], r6 = h[6], r7 = h[7], r8 = h[8];
    for (uint32_t t = 0u; t < accepted; ++t) {
        const uint32_t row = (path_packed != 0ull && t < 8u)
                                 ? static_cast<uint32_t>((path_packed >> (8u * t)) & 0xFFu)
                                 : ((t == 0u || branch_b_start == 0u) ? t : (branch_b_start + t - 1u));
        const float cur = verify_ple_norm[static_cast<size_t>(row) * hc_dim + c];
        r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7; r7 = r8; r8 = cur;
    }
    h[0] = r0; h[1] = r1; h[2] = r2; h[3] = r3; h[4] = r4; h[5] = r5; h[6] = r6; h[7] = r7; h[8] = r8;
}

// Monotonic uint64 order key: higher float wins; on equal float, lower ID wins (SPEC-09 C3/C6/B).
__device__ __forceinline__ uint64_t f32_id_order_key(float v, uint32_t id) {
    if (isnan(v)) v = -FLT_MAX;
    if (v == 0.0f) v = 0.0f;
    const uint32_t bits = __float_as_uint(v);
    const uint32_t ordered = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return (static_cast<uint64_t>(ordered) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - id);
}
__device__ __forceinline__ float order_key_to_f32(uint64_t key) {
    const uint32_t ordered = static_cast<uint32_t>(key >> 32);
    const uint32_t bits = (ordered & 0x80000000u) ? (ordered ^ 0x80000000u) : ~ordered;
    return __uint_as_float(bits);
}
__device__ __forceinline__ int32_t order_key_to_id(uint64_t key) {
    return static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(key & 0xFFFFFFFFull));
}

// 1 warp (32 threads) per token b = blockIdx.x, 256 experts -> 8 experts per lane, order-key top-8 + renormalize (SPEC-09 C6).
__global__ void moe_router_top8_kernel(const float* __restrict__ logits,
                                       int32_t* __restrict__ ids,
                                       float* __restrict__ weights) {
    const uint32_t b = blockIdx.x;
    const float* lr = logits + static_cast<size_t>(b) * 256u;
    int32_t* id_out = ids + static_cast<size_t>(b) * 8u;
    float* w_out = weights + static_cast<size_t>(b) * 8u;
    const uint32_t lane = threadIdx.x;
    uint64_t keys[8];
    uint64_t lane_best = 0ull;
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        float v = lr[lane + i * 32u];
        if (isnan(v)) v = -FLT_MAX;
        keys[i] = f32_id_order_key(v, lane + i * 32u);
        if (keys[i] > lane_best) lane_best = keys[i];
    }

    float sel_logit = -FLT_MAX;
    for (uint32_t rank = 0; rank < 8u; ++rank) {
        uint64_t best_k = lane_best;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint64_t ok = __shfl_xor_sync(0xffffffffu, best_k, off, 32);
            if (ok > best_k) best_k = ok;
        }
        const int32_t best_id = order_key_to_id(best_k);
        const float best_v = order_key_to_f32(best_k);
        if ((best_id & 31) == static_cast<int32_t>(lane)) {
            const uint32_t win_slot = static_cast<uint32_t>(best_id >> 5);
            lane_best = 0ull;
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                if (i == win_slot) keys[i] = 0ull;
                if (keys[i] > lane_best) lane_best = keys[i];
            }
            id_out[rank] = best_id;
        }
        if (rank == lane) sel_logit = best_v;
    }
    // Top-8-before-softmax: strict monotonicity of exp(x - m) / Z cancels Z across the top-8
    // renormalization, cutting 256 expf() calls down to 8 while preserving exact expert IDs.
    const float max_l = __shfl_sync(0xffffffffu, sel_logit, 0, 32);
    float sel_w = (lane < 8u) ? expf(sel_logit - max_l) : 0.0f;
    float sel_sum = sel_w;
    sel_sum += __shfl_xor_sync(0xffffffffu, sel_sum, 4, 32);
    sel_sum += __shfl_xor_sync(0xffffffffu, sel_sum, 2, 32);
    sel_sum += __shfl_xor_sync(0xffffffffu, sel_sum, 1, 32);
    sel_sum = fmaxf(sel_sum, 6.103515625e-5f);
    if (lane < 8u) {
        w_out[lane] = sel_w / sel_sum;
    }
}

__global__ void swiglu_kernel(const float* __restrict__ gate,
                              const float* __restrict__ up,
                              float* __restrict__ out,
                              uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        out[i] = (g * sigmoidf(g)) * up[i];
    }
}

// Phase 14C: Fast warp-per-row fused SwiGLU + rowwise FP8-E4M3 quantization for cols == 512 (8 warps = 256 threads/CTA).
// Each lane holds 4 float4s = 16 elements in registers (zero __syncthreads(), zero F32 intermediate!).
__global__ void __launch_bounds__(256, 4)
swiglu_quantize_f32_to_fp8_warp512_kernel(const float* __restrict__ gate,
                                          const float* __restrict__ up,
                                          uint8_t* __restrict__ dst_fp8,
                                          float* __restrict__ dst_scales,
                                          uint32_t rows) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 8u + wid;
    if (row >= rows) return;

    const float4* g4 = reinterpret_cast<const float4*>(gate + static_cast<size_t>(row) * 512u);
    const float4* u4 = reinterpret_cast<const float4*>(up + static_cast<size_t>(row) * 512u);
    uint32_t* out4 = reinterpret_cast<uint32_t*>(dst_fp8 + static_cast<size_t>(row) * 512u);

    float4 v[4];
    float amax = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const float4 gv = g4[i * 32u + lane];
        const float4 uv = u4[i * 32u + lane];
        const float x0 = (gv.x * sigmoidf(gv.x)) * uv.x;
        const float x1 = (gv.y * sigmoidf(gv.y)) * uv.y;
        const float x2 = (gv.z * sigmoidf(gv.z)) * uv.z;
        const float x3 = (gv.w * sigmoidf(gv.w)) * uv.w;
        v[i] = make_float4(x0, x1, x2, x3);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3))));
    }
    const float rmax = ::extensa::ops::detail::warp_reduce_max_abs_f32(amax);
    const float sc = (rmax > 0.0f) ? fmaxf(rmax * (1.0f / 448.0f), 1e-30f) : 1.0f;
    const float inv = (rmax > 0.0f) ? (1.0f / sc) : 0.0f;
    if (lane == 0u) dst_scales[row] = sc;

#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint16_t p0 = f32x2_to_fp8x2_u16(v[i].x * inv, v[i].y * inv);
        const uint16_t p1 = f32x2_to_fp8x2_u16(v[i].z * inv, v[i].w * inv);
        out4[i * 32u + lane] = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    }
}

__global__ void swiglu_quantize_f32_to_fp8_block_kernel(const float* __restrict__ gate,
                                                        const float* __restrict__ up,
                                                        uint8_t* __restrict__ dst_fp8,
                                                        float* __restrict__ dst_scales,
                                                        uint32_t rows,
                                                        uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const size_t base = static_cast<size_t>(row) * cols;
    float amax = 0.0f;
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        const float g = gate[base + c];
        const float v = (g * sigmoidf(g)) * up[base + c];
        amax = fmaxf(amax, fabsf(v));
    }
    amax = ::extensa::ops::detail::warp_reduce_max_abs_f32(amax);
    __shared__ float sm[8];
    if ((tid & 31u) == 0u) sm[tid >> 5] = amax;
    __syncthreads();
    if (tid < 32u) {
        float m = ::extensa::ops::detail::warp_reduce_max_abs_f32((tid < 8u) ? sm[tid] : 0.0f);
        if (tid == 0u) sm[0] = m;
    }
    __syncthreads();
    const float rmax = sm[0];
    const float sc = (rmax > 0.0f) ? fmaxf(rmax * (1.0f / 448.0f), 1e-30f) : 1.0f;
    const float inv = (rmax > 0.0f) ? (1.0f / sc) : 0.0f;
    if (tid == 0u) dst_scales[row] = sc;
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        const float g = gate[base + c];
        const float v = (g * sigmoidf(g)) * up[base + c];
        dst_fp8[base + c] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3));
    }
}

__global__ void add_gated_shared_kernel(float* __restrict__ routed_out,
                                        const float* __restrict__ shared_out,
                                        const float* __restrict__ shared_gate_scalar,
                                        const float* __restrict__ cpu_out,
                                        bool has_gpu_hits,
                                        uint32_t hidden) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < hidden) {
        float v = has_gpu_hits ? routed_out[d] : 0.0f;
        if (cpu_out != nullptr) v += cpu_out[d];
        v += shared_out[d] * sigmoidf(shared_gate_scalar[0]);
        routed_out[d] = v;
    }
}

__global__ void add_gated_shared_batch_kernel(float* __restrict__ routed_out,
                                              const float* __restrict__ shared_out,
                                              const float* __restrict__ shared_gate_scalars,
                                              const float* __restrict__ cpu_out,
                                              uint32_t has_gpu_mask,
                                              uint32_t has_cpu_mask,
                                              uint32_t hidden) {
    const uint32_t b = blockIdx.y;
    const bool has_gpu = (has_gpu_mask == 0xFFFFFFFFu) || (b < 32u && ((has_gpu_mask >> b) & 1u));
    const bool has_cpu = (cpu_out != nullptr) &&
                         ((has_cpu_mask == 0xFFFFFFFFu) || (b < 32u && ((has_cpu_mask >> b) & 1u)));
    const float sg = sigmoidf(shared_gate_scalars[b]);
    if ((hidden & 3u) == 0u) {
        const uint32_t d4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
        if (d4 >= hidden) return;
        const size_t idx = static_cast<size_t>(b) * hidden + d4;
        float4 v = has_gpu ? *reinterpret_cast<const float4*>(routed_out + idx) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (has_cpu) {
            const float4 cv = *reinterpret_cast<const float4*>(cpu_out + idx);
            v.x += cv.x; v.y += cv.y; v.z += cv.z; v.w += cv.w;
        }
        const float4 sv = *reinterpret_cast<const float4*>(shared_out + idx);
        *reinterpret_cast<float4*>(routed_out + idx) =
            make_float4(fmaf(sv.x, sg, v.x), fmaf(sv.y, sg, v.y), fmaf(sv.z, sg, v.z), fmaf(sv.w, sg, v.w));
        return;
    }
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < hidden) {
        const size_t idx = static_cast<size_t>(b) * hidden + d;
        float v = has_gpu ? routed_out[idx] : 0.0f;
        if (has_cpu) v += cpu_out[idx];
        v += shared_out[idx] * sg;
        routed_out[idx] = v;
    }
}

__global__ void add_gated_shared_batch_f16_cpu_kernel(float* __restrict__ routed_out,
                                                      const float* __restrict__ shared_out,
                                                      const float* __restrict__ shared_gate_scalars,
                                                      const uint16_t* __restrict__ cpu_out_f16,
                                                      uint32_t has_gpu_mask,
                                                      uint32_t has_cpu_mask,
                                                      uint32_t hidden) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t b = blockIdx.y;
    if (d < hidden) {
        const size_t idx = static_cast<size_t>(b) * hidden + d;
        const bool has_gpu = (has_gpu_mask == 0xFFFFFFFFu) || (b < 32u && ((has_gpu_mask >> b) & 1u));
        const bool has_cpu = (cpu_out_f16 != nullptr) &&
                             ((has_cpu_mask == 0xFFFFFFFFu) || (b < 32u && ((has_cpu_mask >> b) & 1u)));
        float v = has_gpu ? routed_out[idx] : 0.0f;
        if (has_cpu) v += f16_to_f32(cpu_out_f16[idx]);
        v += shared_out[idx] * sigmoidf(shared_gate_scalars[b]);
        routed_out[idx] = v;
    }
}

// B7: On-GPU interleaved Q8_16 quantizer matching cpu_nvfp4::quantize_split_q8_16_interleaved.
// 16 threads per 16-element group, 16 groups per 256-thread CTA (< 3 us for B=8, H=2048).
__global__ void __launch_bounds__(256)
quantize_f32_to_q8_16_interleaved_kernel(const float* __restrict__ x,
                                         int8_t* __restrict__ q_even,
                                         int8_t* __restrict__ q_odd,
                                         int32_t* __restrict__ bias12,
                                         float* __restrict__ scales,
                                         uint32_t hidden) {
    const uint32_t ng = hidden >> 4;
    const uint32_t g = blockIdx.x * 16u + (threadIdx.x >> 4);
    if (g >= ng) return;
    const uint32_t b = blockIdx.y;
    const uint32_t lane = threadIdx.x & 15u;

    const float v = x[static_cast<size_t>(b) * hidden + g * 16u + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off, 16));
    }
    const bool nz = (amax > 1e-30f);
    const float sc = nz ? (amax / 127.0f) : 0.0f;
    const float inv = nz ? (127.0f / amax) : 0.0f;
    const float scaled = fminf(127.0f, fmaxf(-127.0f, v * inv));
    const int32_t q = __float2int_rn(scaled);

    int32_t sum_q = q;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        sum_q += __shfl_xor_sync(0xffffffffu, sum_q, off, 16);
    }

    const size_t bg = static_cast<size_t>(b) * ng + g;
    if ((lane & 1u) == 0u) {
        q_even[bg * 8u + (lane >> 1)] = static_cast<int8_t>(q);
    } else {
        q_odd[bg * 8u + (lane >> 1)] = static_cast<int8_t>(q);
    }

    if (lane == 0u) {
        const uint32_t base = g & ~7u;
        const uint32_t slot = (base + 8u > ng) ? g : (base | ((g & 3u) << 1) | ((g >> 2) & 1u));
        const size_t bs = static_cast<size_t>(b) * ng + slot;
        bias12[bs] = sum_q * 12;
        scales[bs] = sc * 0.5f;
    }
}

// Single-block parallel argmax over vocab logits (256 threads).
__global__ void argmax_f32_kernel(const float* __restrict__ logits, uint32_t n, int32_t* __restrict__ out_idx) {
    const uint32_t tid = threadIdx.x;
    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (uint32_t i = tid; i < n; i += 256u) {
        const float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = static_cast<int32_t>(i);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, off, 32);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    if ((tid & 31u) == 0) {
        s_val[tid >> 5] = best_v;
        s_idx[tid >> 5] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float fv = s_val[0];
        int32_t fi = s_idx[0];
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > fv || (s_val[w] == fv && s_idx[w] < fi)) {
                fv = s_val[w];
                fi = s_idx[w];
            }
        }
        *out_idx = fi;
    }
}

// SPEC-09 C3: Multi-CTA Batched Argmax (64 tiles/row across all SMs, ~25 us for 8 x 248,320!)
constexpr uint32_t kArgmaxTiles = 64u;

__global__ void argmax_batch_stage1_kernel(const float* __restrict__ logits,
                                           uint32_t vocab,
                                           uint64_t* __restrict__ partials) {
    const uint32_t tile = blockIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t slice = (vocab + kArgmaxTiles - 1u) / kArgmaxTiles;
    const uint32_t i0 = tile * slice;
    const uint32_t i1 = min(vocab, i0 + slice);
    const float* lr = logits + static_cast<size_t>(row) * vocab;

    uint64_t best_k = 0ull;
    for (uint32_t i = i0 + tid; i < i1; i += 256u) {
        const uint64_t k = f32_id_order_key(lr[i], i);
        if (k > best_k) best_k = k;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t ok = __shfl_xor_sync(0xffffffffu, best_k, off, 32);
        if (ok > best_k) best_k = ok;
    }
    __shared__ uint64_t s_k[8];
    if ((tid & 31u) == 0u) s_k[tid >> 5] = best_k;
    __syncthreads();
    if (tid == 0u) {
        uint64_t fk = s_k[0];
        for (int w = 1; w < 8; ++w) {
            if (s_k[w] > fk) fk = s_k[w];
        }
        partials[static_cast<size_t>(row) * kArgmaxTiles + tile] = fk;
    }
}

__global__ void argmax_batch_stage2_kernel(const uint64_t* __restrict__ partials,
                                           int32_t* __restrict__ out_ids) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;  // 0..63
    uint64_t k = partials[static_cast<size_t>(row) * kArgmaxTiles + tid];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t ok = __shfl_xor_sync(0xffffffffu, k, off, 32);
        if (ok > k) k = ok;
    }
    __shared__ uint64_t s_k[2];
    if ((tid & 31u) == 0u) s_k[tid >> 5] = k;
    __syncthreads();
    if (tid == 0u) {
        const uint64_t fk = (s_k[1] > s_k[0]) ? s_k[1] : s_k[0];
        out_ids[row] = order_key_to_id(fk);
    }
}

// SPEC-09 B: Warp-bitonic ballot-filtered top-64 extraction (64 tiles/row -> 4 KB D2H instead of 8 MB!).
__device__ __forceinline__ uint64_t warp_bitonic_merge32_desc(uint64_t v, uint32_t lane) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t o = __shfl_xor_sync(0xffffffffu, v, off, 32);
        const bool upper = (lane & static_cast<uint32_t>(off)) != 0u;
        v = upper ? min(v, o) : max(v, o);
    }
    return v;
}

__device__ __forceinline__ uint64_t warp_bitonic_sort32_desc(uint64_t v, uint32_t lane) {
#pragma unroll
    for (uint32_t size = 2u; size <= 32u; size <<= 1) {
        const bool dir_asc = (lane & size) != 0u;  // alternating directions for bitonic build
        for (uint32_t stride = size >> 1; stride > 0u; stride >>= 1) {
            const uint64_t o = __shfl_xor_sync(0xffffffffu, v, static_cast<int>(stride), 32);
            const bool upper = (lane & stride) != 0u;
            const bool take_max = (size == 32u) ? !upper : (dir_asc ? upper : !upper);
            v = take_max ? max(v, o) : min(v, o);
        }
    }
    return v;
}

// Merge sorted descending 64-element list (a[0..31], b[32..63]) with sorted descending 32-element list c.
__device__ __forceinline__ void warp_merge_top64_with_32(uint64_t& a, uint64_t& b, uint64_t c_sorted, uint32_t lane) {
    // 1. Merge b (32..63) with c_sorted -> keep top-32 as b_new
    const uint64_t c_rev = __shfl_xor_sync(0xffffffffu, c_sorted, 31, 32);
    uint64_t b_new = warp_bitonic_merge32_desc(max(b, c_rev), lane);
    // 2. Merge a (0..31) with b_new -> hi (new 0..31) and lo (new 32..63)
    const uint64_t b_rev = __shfl_xor_sync(0xffffffffu, b_new, 31, 32);
    const uint64_t hi = max(a, b_rev);
    const uint64_t lo = min(a, b_rev);
    a = warp_bitonic_merge32_desc(hi, lane);
    b = warp_bitonic_merge32_desc(lo, lane);
}

__global__ void topk_batch_stage1_kernel(const float* __restrict__ logits,
                                         uint32_t vocab,
                                         uint64_t* __restrict__ partials) {
    const uint32_t tile = blockIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t slice = (vocab + kArgmaxTiles - 1u) / kArgmaxTiles;
    const uint32_t i0 = tile * slice;
    const uint32_t i1 = min(vocab, i0 + slice);
    const float* lr = logits + static_cast<size_t>(row) * vocab;

    uint64_t top_a = 0ull;
    uint64_t top_b = 0ull;

    for (uint32_t base = i0 + wid * 32u; base < i1; base += 256u) {
        const uint32_t idx = base + lane;
        const uint64_t k = (idx < i1) ? f32_id_order_key(lr[idx], idx) : 0ull;
        const uint64_t thr = __shfl_sync(0xffffffffu, top_b, 31);
        if (__any_sync(0xffffffffu, k > thr)) {
            const uint64_t c_sorted = warp_bitonic_sort32_desc(k, lane);
            warp_merge_top64_with_32(top_a, top_b, c_sorted, lane);
        }
    }

    __shared__ uint64_t s_a[8][32];
    __shared__ uint64_t s_b[8][32];
    s_a[wid][lane] = top_a;
    s_b[wid][lane] = top_b;
    __syncthreads();

    if (wid == 0u) {
        for (uint32_t w = 1u; w < 8u; ++w) {
            warp_merge_top64_with_32(top_a, top_b, s_a[w][lane], lane);
            warp_merge_top64_with_32(top_a, top_b, s_b[w][lane], lane);
        }
        uint64_t* dst = partials + (static_cast<size_t>(row) * kArgmaxTiles + tile) * 64u;
        dst[lane] = top_a;
        dst[32u + lane] = top_b;
    }
}

__global__ void topk_batch_stage2_kernel(const uint64_t* __restrict__ partials,
                                         uint32_t top_k,
                                         int32_t* __restrict__ out_ids,
                                         float* __restrict__ out_vals) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint64_t* row_p = partials + static_cast<size_t>(row) * kArgmaxTiles * 64u;

    uint64_t top_a = row_p[wid * 64u + lane];
    uint64_t top_b = row_p[wid * 64u + 32u + lane];
    for (uint32_t t = wid + 8u; t < kArgmaxTiles; t += 8u) {
        const uint64_t ka = row_p[t * 64u + lane];
        const uint64_t kb = row_p[t * 64u + 32u + lane];
        const uint64_t thr = __shfl_sync(0xffffffffu, top_b, 31);
        if (__any_sync(0xffffffffu, ka > thr)) {
            warp_merge_top64_with_32(top_a, top_b, ka, lane);
            if (__any_sync(0xffffffffu, kb > __shfl_sync(0xffffffffu, top_b, 31))) {
                warp_merge_top64_with_32(top_a, top_b, kb, lane);
            }
        }
    }

    __shared__ uint64_t s_a[8][32];
    __shared__ uint64_t s_b[8][32];
    s_a[wid][lane] = top_a;
    s_b[wid][lane] = top_b;
    __syncthreads();

    if (wid == 0u) {
        for (uint32_t w = 1u; w < 8u; ++w) {
            warp_merge_top64_with_32(top_a, top_b, s_a[w][lane], lane);
            warp_merge_top64_with_32(top_a, top_b, s_b[w][lane], lane);
        }
        int32_t* id_dst = out_ids + static_cast<size_t>(row) * top_k;
        float* val_dst = out_vals + static_cast<size_t>(row) * top_k;
        if (lane < top_k) {
            id_dst[lane] = order_key_to_id(top_a);
            val_dst[lane] = order_key_to_f32(top_a);
        }
        if (32u + lane < top_k) {
            id_dst[32u + lane] = order_key_to_id(top_b);
            val_dst[32u + lane] = order_key_to_f32(top_b);
        }
    }
}

// qwengine 2.0 (9500cf1): Threshold-bounded top-20 + 4-instruction shfl_up insert fast path (top_k <= 20).
constexpr uint32_t kTop20Cap = 20u;

__device__ __forceinline__ uint64_t topk20_warp_insert1(uint64_t top20, uint64_t k_new, uint32_t lane) {
    const uint32_t gt_mask = __ballot_sync(0xffffffffu, lane < kTop20Cap && top20 > k_new);
    const uint32_t pos = static_cast<uint32_t>(__popc(gt_mask));
    const uint64_t shifted = __shfl_up_sync(0xffffffffu, top20, 1);
    return (lane < pos) ? top20 : ((lane == pos) ? k_new : shifted);
}

__device__ __forceinline__ uint64_t topk20_warp_merge_from32(uint64_t top20,
                                                             uint64_t in_key,
                                                             uint32_t cap,
                                                             uint32_t lane) {
    const uint64_t thresh = __shfl_sync(0xffffffffu, top20, static_cast<int>(cap - 1u));
    uint32_t mask = __ballot_sync(0xffffffffu, in_key > thresh);
    if (mask == 0u) return top20;
    if (__popc(mask) <= 4) {
        while (mask != 0u) {
            const int src = __ffs(static_cast<int>(mask)) - 1;
            mask &= (mask - 1u);
            const uint64_t k_new = __shfl_sync(0xffffffffu, in_key, src);
            top20 = topk20_warp_insert1(top20, k_new, lane);
        }
        return top20;
    }
    if (mask & 0x00000FFFu) {
        const uint64_t s = __shfl_sync(0xffffffffu, in_key, (lane >= 20u) ? static_cast<int>(lane - 20u) : 0);
        top20 = warp_bitonic_sort32_desc((lane < 20u) ? top20 : s, lane);
    }
    if (mask & 0x00FFF000u) {
        const uint64_t s = __shfl_sync(0xffffffffu, in_key, (lane >= 20u) ? static_cast<int>(lane - 8u) : 0);
        top20 = warp_bitonic_sort32_desc((lane < 20u) ? top20 : s, lane);
    }
    if (mask & 0xFF000000u) {
        const uint64_t s =
            __shfl_sync(0xffffffffu, in_key, (lane >= 20u && lane < 28u) ? static_cast<int>(lane + 4u) : 0);
        top20 = warp_bitonic_sort32_desc((lane < 20u) ? top20 : ((lane < 28u) ? s : 0ull), lane);
    }
    return top20;
}

__device__ __forceinline__ uint64_t topk20_warp_merge(uint64_t top20,
                                                      uint64_t cand20,
                                                      uint32_t cap,
                                                      uint32_t lane) {
    const uint64_t thresh = __shfl_sync(0xffffffffu, top20, static_cast<int>(cap - 1u));
    const uint32_t mask = __ballot_sync(0xffffffffu, lane < cap && cand20 > thresh);
    if (mask == 0u) return top20;
    const int cnt = __popc(mask);
    if (cnt <= 4) {
        for (int i = 0; i < cnt; ++i) {
            const uint64_t k_new = __shfl_sync(0xffffffffu, cand20, i);
            top20 = topk20_warp_insert1(top20, k_new, lane);
        }
        return top20;
    }
    const uint64_t lo12 = __shfl_sync(0xffffffffu, cand20, (lane >= 20u) ? static_cast<int>(lane - 20u) : 0);
    top20 = warp_bitonic_sort32_desc((lane < 20u) ? top20 : lo12, lane);
    if (mask & 0x000FF000u) {
        const uint64_t thresh2 = __shfl_sync(0xffffffffu, top20, static_cast<int>(cap - 1u));
        const uint64_t c12 = __shfl_sync(0xffffffffu, cand20, 12);
        if (c12 > thresh2) {
            const uint64_t hi8 =
                __shfl_sync(0xffffffffu, cand20, (lane >= 20u && lane < 28u) ? static_cast<int>(lane - 8u) : 0);
            top20 = warp_bitonic_sort32_desc((lane < 20u) ? top20 : ((lane < 28u) ? hi8 : 0ull), lane);
        }
    }
    return top20;
}

__device__ __forceinline__ uint64_t topk20_block_merge(uint64_t top20,
                                                       uint32_t cap,
                                                       uint32_t wid,
                                                       uint32_t lane,
                                                       uint64_t (&smem)[8][kTop20Cap]) {
    if (lane < kTop20Cap) smem[wid][lane] = top20;
    __syncthreads();
#pragma unroll
    for (uint32_t stride = 4u; stride > 0u; stride >>= 1) {
        if (wid < stride) {
            const uint64_t cand = (lane < kTop20Cap) ? smem[wid + stride][lane] : 0ull;
            top20 = topk20_warp_merge(top20, cand, cap, lane);
            if (stride > 1u && lane < kTop20Cap) smem[wid][lane] = top20;
        }
        if (stride > 1u) __syncthreads();
    }
    return top20;
}

__device__ __forceinline__ bool topk20_tile_fast(const float* __restrict__ lr,
                                                 uint32_t i0,
                                                 uint32_t i1,
                                                 uint32_t cap,
                                                 uint32_t tid,
                                                 uint32_t wid,
                                                 uint32_t lane,
                                                 uint64_t& out_warp0_top20) {
    constexpr uint32_t kFastCandCap = 256u;
    if (((reinterpret_cast<uintptr_t>(lr) & 15u) != 0u) || ((i0 & 3u) != 0u) || (i1 - i0 > 4096u)) {
        return false;
    }

    __shared__ float s_w3[8];
    __shared__ uint32_t s_cnt;
    __shared__ uint64_t s_cand[kFastCandCap];

    const float neg_inf = __int_as_float(static_cast<int>(0xff800000u));
    float reg[16];
    float my_max = neg_inf;
    const float4* row4 = reinterpret_cast<const float4*>(lr);
#pragma unroll
    for (uint32_t it = 0u; it < 4u; ++it) {
        const uint32_t v0 = i0 + (it * 256u + tid) * 4u;
        if (v0 + 4u <= i1) {
            const float4 f = ld_cs_f4(row4 + (v0 >> 2));
            reg[it * 4u + 0u] = f.x;
            reg[it * 4u + 1u] = f.y;
            reg[it * 4u + 2u] = f.z;
            reg[it * 4u + 3u] = f.w;
            my_max = fmaxf(my_max, fmaxf(fmaxf(f.x, f.y), fmaxf(f.z, f.w)));
        } else {
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t v = v0 + j;
                if (v < i1) {
                    const float x = lr[v];
                    reg[it * 4u + j] = x;
                    my_max = fmaxf(my_max, x);
                } else {
                    reg[it * 4u + j] = neg_inf;
                }
            }
        }
    }

    auto warp_argmax_lane = [&](float val) -> uint32_t {
        float bv = val;
        uint32_t bi = lane;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off, 32);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        return bi;
    };
    float m = my_max;
    const uint32_t w0 = warp_argmax_lane(m);
    if (lane == w0) m = neg_inf;
    const uint32_t w1 = warp_argmax_lane(m);
    if (lane == w1) m = neg_inf;
    float m3 = ::extensa::ops::detail::warp_reduce_max_f32(m);
    if (lane == 0u) s_w3[wid] = m3;
    if (tid == 0u) s_cnt = 0u;
    __syncthreads();

    float thresh_f = s_w3[0];
#pragma unroll
    for (uint32_t w = 1u; w < 8u; ++w) thresh_f = fminf(thresh_f, s_w3[w]);

    if (my_max >= thresh_f) {
#pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t v0 = i0 + (it * 256u + tid) * 4u;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t v = v0 + j;
                if (v < i1 && reg[it * 4u + j] >= thresh_f) {
                    const uint32_t slot = atomicAdd(&s_cnt, 1u);
                    if (slot < kFastCandCap) {
                        s_cand[slot] = f32_id_order_key(reg[it * 4u + j], v);
                    }
                }
            }
        }
    }
    __syncthreads();

    const uint32_t cnt = s_cnt;
    if (cnt > kFastCandCap) return false;

    if (wid == 0u) {
        uint64_t top20 = 0ull;
        for (uint32_t base = 0u; base < cnt; base += 32u) {
            const uint32_t idx = base + lane;
            const uint64_t key = (idx < cnt) ? s_cand[idx] : 0ull;
            top20 = topk20_warp_merge_from32(top20, key, cap, lane);
        }
        out_warp0_top20 = top20;
    }
    return true;
}

__global__ void __launch_bounds__(256)
topk20_batch_stage1_kernel(const float* __restrict__ logits,
                           uint32_t vocab,
                           uint32_t top_k,
                           uint64_t* __restrict__ partials) {
    const uint32_t tile = blockIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t tile_len = ((vocab + kArgmaxTiles - 1u) / kArgmaxTiles + 3u) & ~3u;
    const uint32_t i0 = tile * tile_len;
    const uint32_t i1 = min(vocab, i0 + tile_len);
    uint64_t* dst = partials + (static_cast<size_t>(row) * kArgmaxTiles + tile) * kTop20Cap;
    if (i0 >= i1) {
        if (wid == 0u && lane < top_k) dst[lane] = 0ull;
        return;
    }
    const float* lr = logits + static_cast<size_t>(row) * vocab;
    uint64_t merged = 0ull;
    if (!topk20_tile_fast(lr, i0, i1, top_k, tid, wid, lane, merged)) {
        uint64_t top20 = 0ull;
        float thresh_f = __int_as_float(static_cast<int>(0xff800000u));
        for (uint32_t base = i0 + wid * 32u; base < i1; base += 256u) {
            const uint32_t idx = base + lane;
            const bool in = (idx < i1);
            const float x = in ? lr[idx] : __int_as_float(static_cast<int>(0xff800000u));
            if (__any_sync(0xffffffffu, in && x >= thresh_f)) {
                const uint64_t key = (in && x >= thresh_f) ? f32_id_order_key(x, idx) : 0ull;
                top20 = topk20_warp_merge_from32(top20, key, top_k, lane);
                const uint64_t tu = __shfl_sync(0xffffffffu, top20, static_cast<int>(top_k - 1u));
                thresh_f = (tu == 0ull) ? __int_as_float(static_cast<int>(0xff800000u)) : order_key_to_f32(tu);
            }
        }
        __shared__ uint64_t s_m[8][kTop20Cap];
        merged = topk20_block_merge(top20, top_k, wid, lane, s_m);
    }
    if (wid == 0u && lane < top_k) {
        dst[lane] = merged;
    }
}

__global__ void __launch_bounds__(256)
topk20_batch_stage2_kernel(const uint64_t* __restrict__ partials,
                           uint32_t top_k,
                           int32_t* __restrict__ out_ids,
                           float* __restrict__ out_vals) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint64_t* row_p = partials + static_cast<size_t>(row) * kArgmaxTiles * kTop20Cap;

    uint64_t top20 = 0ull;
    for (uint32_t t = wid; t < kArgmaxTiles; t += 8u) {
        const uint64_t cand = (lane < top_k) ? row_p[t * kTop20Cap + lane] : 0ull;
        top20 = topk20_warp_merge(top20, cand, top_k, lane);
    }
    __shared__ uint64_t s_m[8][kTop20Cap];
    const uint64_t merged = topk20_block_merge(top20, top_k, wid, lane, s_m);
    if (wid == 0u && lane < top_k) {
        out_ids[static_cast<size_t>(row) * top_k + lane] = order_key_to_id(merged);
        out_vals[static_cast<size_t>(row) * top_k + lane] = order_key_to_f32(merged);
    }
}

// SPEC-09 §3.2: Exact sequential-equivalent on-GPU repetition penalty across `batch` rows.
// Grid: (ceil(n_pen / 128), batch), Block: 128. Unique pen_ids guarantee zero write-write races.
__global__ void apply_repetition_penalty_batch_kernel(float* __restrict__ logits,
                                                      uint32_t vocab,
                                                      const int32_t* __restrict__ pen_ids,
                                                      const uint32_t* __restrict__ pen_counts,
                                                      uint32_t n_pen,
                                                      const int32_t* __restrict__ draft_ids,
                                                      uint32_t n_draft,
                                                      float rp) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = blockIdx.y;
    if (idx >= n_pen) return;
    const int32_t tok = pen_ids[idx];
    if (tok < 0 || static_cast<uint32_t>(tok) >= vocab) return;
    uint32_t c = pen_counts[idx];
    if (draft_ids != nullptr && row > 0u) {
        const uint32_t lim = (row < n_draft) ? row : n_draft;
        for (uint32_t j = 0u; j < lim; ++j) {
            if (draft_ids[j] == tok) ++c;
        }
    }
    if (c == 0u) return;
    float* slot = logits + static_cast<size_t>(row) * vocab + static_cast<uint32_t>(tok);
    float x = *slot;
    for (uint32_t k = 0u; k < c; ++k) {
        x = (x > 0.0f) ? __fdiv_rn(x, rp) : __fmul_rn(x, rp);
    }
    *slot = x;
}

__global__ void test_philox_u01_kernel(uint64_t seed,
                                       const uint32_t* __restrict__ pos,
                                       const uint32_t* __restrict__ purpose,
                                       uint32_t count,
                                       float* __restrict__ out_u01) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    out_u01[idx] = ops::philox_u01(seed, pos[idx], purpose[idx]);
}

__device__ int g_capture_slot_ratio = 0;  // EXTENSA_SPEC_TRACE: fill VerifyAcceptResult::slot_ratio

__device__ __forceinline__ double lookup_q_sum_dev(const DraftPosDist* __restrict__ draft_dists,
                                                   const int32_t* __restrict__ draft_ids,
                                                   bool has_stoch_draft,
                                                   uint32_t r,
                                                   int32_t tok_id) {
    if (!has_stoch_draft || draft_dists == nullptr) return (tok_id == draft_ids[r]) ? 1.0 : 0.0;
    const DraftPosDist& qd = draft_dists[r];
    const uint32_t cnt = min(qd.count, DraftPosDist::kMaxK);
    if (cnt == 0u) return (tok_id == draft_ids[r]) ? 1.0 : 0.0;
    double sum_all = 0.0;
    double s = 0.0;
    for (uint32_t i = 0u; i < cnt; ++i) {
        const double p = static_cast<double>(qd.probs[i]);
        sum_all += p;
        if (qd.ids[i] == tok_id) s += p;
    }
    return (sum_all > 0.0) ? (s / sum_all) : 0.0;
}

__global__ void verify_accept_stochastic_kernel(const int32_t* __restrict__ tk_ids,
                                                const float* __restrict__ tk_vals,
                                                uint32_t V,
                                                uint32_t eff_k,
                                                const int32_t* __restrict__ draft_ids,
                                                const DraftPosDist* __restrict__ draft_dists,
                                                bool has_stoch_draft,
                                                bool use_block_verify,
                                                float temperature,
                                                float top_p,
                                                uint64_t seed,
                                                int32_t base_pos,
                                                int32_t eos_id,
                                                int32_t eot_id,
                                                VerifyAcceptResult* __restrict__ out_res,
                                                TreeSpecDesc tree,
                                                float spec_relaxed_tau,
                                                float spec_relaxed_entropy,
                                                bool greedy_relaxed,
                                                bool dual_shaping_ema,
                                                float shaped_top_p) {
    constexpr uint32_t kMaxV = 16u;
    constexpr uint32_t kMaxK = 64u;
    __shared__ int32_t s_p_ids[kMaxV][kMaxK];
    __shared__ float s_p_probs[kMaxV][kMaxK];
    __shared__ uint32_t s_p_cnt[kMaxV];
    __shared__ double s_w[TreeSpecDesc::kMaxNodes][kMaxK];

    const uint32_t tid = threadIdx.x;  // 0..255
    const uint32_t wid = tid >> 5;     // 0..7
    const uint32_t lane = tid & 31u;   // 0..31
    const float inv_t = greedy_relaxed ? 1.0f : (1.0f / fmaxf(temperature, 1e-6f));
    const float eff_top_p = greedy_relaxed ? 1.0f : top_p;

    // 1. All 8 warps build exact normalized target distributions p_0 .. p_{V-1} in parallel
    for (uint32_t r = wid; r < V; r += 8u) {
        if (lane == 0u) {
            const size_t base = static_cast<size_t>(r) * eff_k;
            const float ml = tk_vals[base];
            float sum = 0.0f;
            for (uint32_t i = 0u; i < eff_k; ++i) {
                s_p_ids[r][i] = tk_ids[base + i];
                const float ex = expf((tk_vals[base + i] - ml) * inv_t);
                s_p_probs[r][i] = ex;
                sum += ex;
            }
            const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : (1.0f / static_cast<float>(eff_k));
            for (uint32_t i = 0u; i < eff_k; ++i) s_p_probs[r][i] *= inv_sum;

            uint32_t cut = eff_k;
            if (eff_top_p < 1.0f) {
                float cum = 0.0f;
                for (uint32_t i = 0u; i < eff_k; ++i) {
                    cum += s_p_probs[r][i];
                    if (cum >= eff_top_p) {
                        cut = i + 1u;
                        break;
                    }
                }
                float nsum = 0.0f;
                for (uint32_t i = 0u; i < cut; ++i) nsum += s_p_probs[r][i];
                if (nsum > 0.0f) {
                    const float inv_n = 1.0f / nsum;
                    for (uint32_t i = 0u; i < cut; ++i) s_p_probs[r][i] *= inv_n;
                }
            }
            s_p_cnt[r] = cut;
        }
    }
    __syncthreads();

    const uint32_t n_draft = (V > 0u) ? (V - 1u) : 0u;
    const bool is_tree_mode = (tree.n_nodes > 1u && tree.n_nodes <= TreeSpecDesc::kMaxNodes && tree.has_branch());

    // 2. B1: Warps 1..7 compute 7-grid counterfactual overlap for BOTH p=0 AND p>=1 in parallel with Warp 0!
    if (wid >= 1u && wid <= 7u && lane == 0u) {
        const uint32_t m = wid - 1u;
        constexpr float kLegacyBetaGrid[7] = {0.55f, 0.65f, 0.75f, 0.85f, 0.95f, 1.05f, 1.15f};
        constexpr float kDualBetaGrid[7]   = {0.45f, 0.55f, 0.65f, 0.75f, 0.85f, 0.95f, 1.05f};
        const float beta_m = dual_shaping_ema ? kDualBetaGrid[m] : kLegacyBetaGrid[m];
        const float inv_dt = 1.0f / fmaxf(beta_m * temperature, 1e-4f);

        auto compute_ov = [&](uint32_t target_row, uint32_t dist_idx) -> float {
            if (!has_stoch_draft || draft_dists == nullptr || target_row >= V || dist_idx >= n_draft) return 0.0f;
            const DraftPosDist& qd = draft_dists[dist_idx];
            const uint32_t rk = min(qd.raw_count, kMaxK);
            if (rk == 0u) return 0.0f;
            const float max_s = qd.raw_scores[0];
            float qp[kMaxK];
            float qsum = 0.0f;
            for (uint32_t i = 0u; i < rk; ++i) {
                qp[i] = expf((qd.raw_scores[i] - max_s) * inv_dt);
                qsum += qp[i];
            }
            const float inv_qs = (qsum > 0.0f) ? (1.0f / qsum) : (1.0f / static_cast<float>(rk));
            for (uint32_t i = 0u; i < rk; ++i) qp[i] *= inv_qs;
            const float eff_q_top_p =
                (dual_shaping_ema && !(dist_idx == 0u && qd.entropy >= 1.2f)) ? shaped_top_p : top_p;
            uint32_t qcut = rk;
            if (eff_q_top_p < 1.0f) {
                float cum = 0.0f;
                for (uint32_t i = 0u; i < rk; ++i) {
                    cum += qp[i];
                    if (cum >= eff_q_top_p) {
                        qcut = i + 1u;
                        break;
                    }
                }
                float nsum = 0.0f;
                for (uint32_t i = 0u; i < qcut; ++i) nsum += qp[i];
                if (nsum > 0.0f) {
                    const float inv_n = 1.0f / nsum;
                    for (uint32_t i = 0u; i < qcut; ++i) qp[i] *= inv_n;
                }
            }
            const uint32_t pc = s_p_cnt[target_row];
            float ov = 0.0f;
            for (uint32_t i = 0u; i < pc; ++i) {
                const int32_t pid = s_p_ids[target_row][i];
                float qx = 0.0f;
                for (uint32_t j = 0u; j < qcut; ++j) {
                    if (qd.raw_ids[j] == pid) qx += qp[j];
                }
                ov += fminf(s_p_probs[target_row][i], qx);
            }
            return ov;
        };

        out_res->ov_grid[m] = compute_ov(0u, 0u);
        const bool p1_valid = (V >= 3u) && (!is_tree_mode || (tree.parent[2] == 1u && !tree.is_det(2u)));
        out_res->ov_grid_p1[m] = p1_valid ? compute_ov(1u, 1u) : 0.0f;
    }

    // 3. Thread 0 runs exact Token-Level / Block Verify (linear) OR Sequoia + SpecTr-GBV Traversal Verify (tree) in FP64!
    if (tid == 0u) {
        auto lookup_p = [&](uint32_t r, int32_t tok_id) -> double {
            const uint32_t pc = s_p_cnt[r];
            for (uint32_t i = 0u; i < pc; ++i) {
                if (s_p_ids[r][i] == tok_id) return static_cast<double>(s_p_probs[r][i]);
            }
            return 0.0;
        };

        auto row_entropy = [&](uint32_t r) -> float {
            const uint32_t pc = s_p_cnt[r];
            float H = 0.0f;
            for (uint32_t i = 0u; i < pc; ++i) {
                const float pj = s_p_probs[r][i];
                if (pj > 1e-12f) H -= pj * __logf(pj);
            }
            return H;
        };
        const bool relaxed = (spec_relaxed_tau > 0.0f);
        const double relax_boost = relaxed ? exp(static_cast<double>(spec_relaxed_tau)) : 1.0;
        const float greedy_ratio_min = relaxed ? expf(-spec_relaxed_tau) : 1.0f;

        auto sample_from_p = [&](uint32_t r, uint32_t sample_pos, uint32_t purpose, uint32_t sub_seq = 0u) -> int32_t {
            const uint32_t pc = s_p_cnt[r];
            double draw = static_cast<double>(ops::philox_u01(seed, sample_pos, purpose, sub_seq));
            int32_t pick = s_p_ids[r][pc - 1u];
            for (uint32_t i = 0u; i < pc; ++i) {
                draw -= static_cast<double>(s_p_probs[r][i]);
                if (draw <= 0.0) {
                    pick = s_p_ids[r][i];
                    break;
                }
            }
            return pick;
        };

        auto sample_from_w = [&](uint32_t r, double total_w, uint32_t sample_pos, uint32_t purpose, uint32_t sub_seq) -> int32_t {
            const uint32_t pc = s_p_cnt[r];
            if (total_w <= 1e-15) return sample_from_p(r, sample_pos, purpose, sub_seq);
            double draw = static_cast<double>(ops::philox_u01(seed, sample_pos, purpose, sub_seq)) * total_w;
            int32_t chosen = s_p_ids[r][0];
            for (uint32_t i = 0u; i < pc; ++i) {
                if (s_w[r][i] <= 0.0) continue;
                chosen = s_p_ids[r][i];
                draw -= s_w[r][i];
                if (draw <= 0.0) break;
            }
            return chosen;
        };

        auto sample_residual = [&](uint32_t r, double rho_scale, int32_t fallback_tok, uint32_t sample_pos) -> int32_t {
            const uint32_t pc = s_p_cnt[r];
            double rem = 0.0;
            for (uint32_t i = 0u; i < pc; ++i) {
                const double qx = lookup_q_sum_dev(draft_dists, draft_ids, has_stoch_draft, r, s_p_ids[r][i]);
                const double diff = rho_scale * static_cast<double>(s_p_probs[r][i]) - qx;
                if (diff > 0.0) rem += diff;
            }
            if (rem <= 0.0) return fallback_tok;
            double draw = static_cast<double>(ops::philox_u01(seed, sample_pos, ops::kPhiloxCorrect)) * rem;
            int32_t chosen = fallback_tok;
            for (uint32_t i = 0u; i < pc; ++i) {
                const double qx = lookup_q_sum_dev(draft_dists, draft_ids, has_stoch_draft, r, s_p_ids[r][i]);
                const double diff = rho_scale * static_cast<double>(s_p_probs[r][i]) - qx;
                if (diff <= 0.0) continue;
                chosen = s_p_ids[r][i];
                draw -= diff;
                if (draw <= 0.0) break;
            }
            return chosen;
        };

        uint32_t matched = 0u;
        uint32_t accepted = 1u;
        int32_t bonus_tok = -1;
        uint32_t stopped_on_eos = 0u;
        uint32_t win_leaf = 0u;
        uint32_t win_branch = 0u;
        uint64_t win_path_packed = 0ull;
        int32_t win_tokens[8]{};
        int32_t rej_tok = -1;
        uint32_t rej_row = 0u;

        if (n_draft == 0u) {
            bonus_tok = greedy_relaxed
                            ? s_p_ids[0][0]
                            : sample_from_p(0u, static_cast<uint32_t>(base_pos + 1), ops::kPhiloxBonus);
        } else if (greedy_relaxed) {
            // Opt-in FLy entropy-gated relaxed greedy verification (EXTENSA_SPEC_RELAXED / --spec-relaxed):
            // Exact argmax whenever H(p_i) < spec_relaxed_entropy; on high-entropy slots, accepts an
            // in-support draft whose target probability is within exp(-tau) of top-1 (logit gap <= tau).
            if (is_tree_mode) {
                const uint32_t n = min(static_cast<uint32_t>(tree.n_nodes), V);
                uint32_t u = 0u;
                for (;;) {
                    uint8_t cm = tree.child_mask[u] & static_cast<uint8_t>((1u << n) - 1u);
                    const int32_t top1 = s_p_ids[u][0];
                    uint32_t chosen_c = 0u;
                    // Exact argmax child always takes priority
                    for (uint8_t m = cm; m != 0u;) {
                        const uint32_t c = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
                        m &= static_cast<uint8_t>(~(1u << c));
                        if (draft_ids[c - 1u] == top1) {
                            chosen_c = c;
                            break;
                        }
                    }
                    if (chosen_c == 0u && relaxed && cm != 0u && row_entropy(u) >= spec_relaxed_entropy) {
                        const float min_p = s_p_probs[u][0] * greedy_ratio_min;
                        for (uint8_t m = cm; m != 0u;) {
                            const uint32_t c = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
                            m &= static_cast<uint8_t>(~(1u << c));
                            const float pd = static_cast<float>(lookup_p(u, draft_ids[c - 1u]));
                            if (pd > 0.0f && pd >= min_p) {
                                chosen_c = c;
                                break;
                            }
                        }
                    }
                    if (chosen_c != 0u) {
                        u = chosen_c;
                    } else {
                        win_leaf = u;
                        bonus_tok = top1;
                        break;
                    }
                }
                const uint32_t d = tree.depth[win_leaf];
                matched = d;
                accepted = d + 1u;
                for (uint32_t k = 1u; k <= d; ++k) {
                    const uint32_t node = tree.anc(win_leaf, k);
                    const int32_t dt = draft_ids[node - 1u];
                    win_tokens[k - 1u] = dt;
                    if (dt == eos_id || dt == eot_id) {
                        matched = k;
                        accepted = k;
                        win_leaf = tree.anc(win_leaf, k - 1u);
                        stopped_on_eos = 1u;
                        bonus_tok = -1;
                        break;
                    }
                }
                win_path_packed = tree.pack_path_to(win_leaf);
                win_branch = (win_path_packed != 0ull) ? 1u : 0u;
            } else {
                for (uint32_t r = 0u; r < n_draft; ++r) {
                    const int32_t d = draft_ids[r];
                    const int32_t top1 = s_p_ids[r][0];
                    if (d == top1) {
                        ++matched;
                        continue;
                    }
                    if (relaxed && row_entropy(r) >= spec_relaxed_entropy) {
                        const float pd = static_cast<float>(lookup_p(r, d));
                        if (pd > 0.0f && pd >= s_p_probs[r][0] * greedy_ratio_min) {
                            ++matched;
                            continue;
                        }
                    }
                    bonus_tok = top1;
                    break;
                }
                if (bonus_tok < 0) bonus_tok = s_p_ids[n_draft][0];
                accepted = matched + 1u;
                win_leaf = matched;
                for (uint32_t i = 0u; i < matched; ++i) {
                    const int32_t dt = draft_ids[i];
                    if (i < 8u) win_tokens[i] = dt;
                    if (dt == eos_id || dt == eot_id) {
                        matched = i + 1u;
                        accepted = i + 1u;
                        win_leaf = i;
                        stopped_on_eos = 1u;
                        bonus_tok = -1;
                        break;
                    }
                }
            }
        } else if (is_tree_mode) {
            // Exact V<=8 Sequoia without-replacement + SpecTr-GBV / Traversal Verification (0% TVD drift!)
            const uint32_t n = min(static_cast<uint32_t>(tree.n_nodes), V);
            double cur_W[TreeSpecDesc::kMaxNodes]{};
            uint8_t rem_children[TreeSpecDesc::kMaxNodes]{};

            auto lookup_tree_q = [&](uint32_t child_node, int32_t tok_id) -> double {
                if (child_node == 0u || child_node >= n) return 0.0;
                const uint32_t r = child_node - 1u;
                if (tree.is_det(child_node) || !has_stoch_draft || draft_dists == nullptr) {
                    return (tok_id == draft_ids[r]) ? 1.0 : 0.0;
                }
                return lookup_q_sum_dev(draft_dists, draft_ids, true, r, tok_id);
            };

            auto init_node = [&](uint32_t u, double r_u) {
                const uint32_t pc = s_p_cnt[u];
                double sum = 0.0;
                for (uint32_t i = 0u; i < pc; ++i) {
                    s_w[u][i] = r_u * static_cast<double>(s_p_probs[u][i]);
                    sum += s_w[u][i];
                }
                cur_W[u] = sum;
                rem_children[u] = tree.child_mask[u] & static_cast<uint8_t>((1u << n) - 1u);
            };

            auto apply_child_reject = [&](uint32_t u, uint32_t c) {
                const uint32_t pc = s_p_cnt[u];
                double Z = 0.0;
                for (uint32_t i = 0u; i < pc; ++i) {
                    const double qx = lookup_tree_q(c, s_p_ids[u][i]);
                    const double diff = s_w[u][i] - qx;
                    s_w[u][i] = (diff > 0.0) ? diff : 0.0;
                    Z += s_w[u][i];
                }
                // Exact full-vocabulary identity: Zbar = sum_y max(0, q_c(y) - w_u(y)) = (1 - W_u) + Z
                const double Zbar = (1.0 - cur_W[u]) + Z;
                if (Zbar > 1e-15 && Z > 0.0) {
                    const double inv_zb = 1.0 / Zbar;
                    for (uint32_t i = 0u; i < pc; ++i) s_w[u][i] *= inv_zb;
                    cur_W[u] = Z * inv_zb;
                } else {
                    for (uint32_t i = 0u; i < pc; ++i) s_w[u][i] = 0.0;
                    cur_W[u] = 0.0;
                }
            };

            if (use_block_verify && !relaxed) {
                // Iterative DFS SpecTr-GBV / Traversal Verification (Sun et al. Alg 6 + Sequoia)
                init_node(0u, 1.0);
                uint32_t u = 0u;
                for (;;) {
                    if (rem_children[u] != 0u) {
                        const uint32_t c = static_cast<uint32_t>(__ffs(static_cast<int>(rem_children[u])) - 1);
                        rem_children[u] &= static_cast<uint8_t>(~(1u << c));
                        const int32_t xc = draft_ids[c - 1u];
                        const uint32_t pc = s_p_cnt[u];
                        double wc = 0.0;
                        for (uint32_t i = 0u; i < pc; ++i) {
                            if (s_p_ids[u][i] == xc) { wc = s_w[u][i]; break; }
                        }
                        const double qc = lookup_tree_q(c, xc);
                        const double r_c = (qc > 0.0) ? fmin(1.0, wc / qc) : 0.0;
                        if (r_c <= 0.0) {
                            apply_child_reject(u, c);
                            continue;
                        }
                        init_node(c, r_c);
                        u = c;
                    } else {
                        const double Wu = cur_W[u];
                        const double U = static_cast<double>(
                            ops::philox_u01(seed, static_cast<uint32_t>(base_pos + static_cast<int32_t>(tree.depth[u])),
                                            ops::kPhiloxTreeAccept, u));
                        if (u == 0u || U < Wu) {
                            win_leaf = u;
                            bonus_tok = sample_from_w(
                                u, Wu,
                                static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(tree.depth[u])),
                                ops::kPhiloxTreeCorrect, u);
                            break;
                        }
                        const uint32_t c = u;
                        u = tree.parent[c];
                        apply_child_reject(u, c);
                    }
                }
            } else {
                // Exact Top-Down Sequoia without-replacement residual verification
                uint32_t u = 0u;
                for (;;) {
                    init_node(u, 1.0);
                    uint8_t cm = tree.child_mask[u] & static_cast<uint8_t>((1u << n) - 1u);
                    bool acc_child = false;
                    while (cm != 0u) {
                        const uint32_t c = static_cast<uint32_t>(__ffs(static_cast<int>(cm)) - 1);
                        cm &= static_cast<uint8_t>(~(1u << c));
                        const int32_t xc = draft_ids[c - 1u];
                        const uint32_t pc = s_p_cnt[u];
                        double wc = 0.0;
                        for (uint32_t i = 0u; i < pc; ++i) {
                            if (s_p_ids[u][i] == xc) { wc = s_w[u][i]; break; }
                        }
                        const double qc = lookup_tree_q(c, xc);
                        double accept_scale = 1.0;
                        if (relaxed && wc > 0.0 && row_entropy(u) >= spec_relaxed_entropy) {
                            accept_scale = relax_boost;
                        }
                        const double a = (qc > 0.0) ? fmin(1.0, (wc * accept_scale) / qc) : 0.0;
                        const double U = static_cast<double>(
                            ops::philox_u01(seed, static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(tree.depth[u])),
                                            ops::kPhiloxTreeAccept, c));
                        if (U < a) {
                            u = c;
                            acc_child = true;
                            break;
                        }
                        apply_child_reject(u, c);
                    }
                    if (!acc_child) {
                        win_leaf = u;
                        bonus_tok = sample_from_w(
                            u, cur_W[u],
                            static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(tree.depth[u])),
                            ops::kPhiloxTreeCorrect, u);
                        break;
                    }
                }
            }

            const uint32_t d = tree.depth[win_leaf];
            matched = d;
            accepted = d + 1u;
            for (uint32_t k = 1u; k <= d; ++k) {
                const uint32_t node = tree.anc(win_leaf, k);
                const int32_t dt = draft_ids[node - 1u];
                win_tokens[k - 1u] = dt;
                if (dt == eos_id || dt == eot_id) {
                    matched = k;
                    accepted = k;
                    win_leaf = tree.anc(win_leaf, k - 1u);
                    stopped_on_eos = 1u;
                    bonus_tok = -1;
                    break;
                }
            }
            win_path_packed = tree.pack_path_to(win_leaf);
            win_branch = (win_path_packed != 0ull) ? 1u : 0u;

            // Capture rejected first child's target distribution for stochastic ReAnchor (C2)
            const uint8_t rej_cm = tree.child_mask[win_leaf] & static_cast<uint8_t>((1u << n) - 1u);
            if (!stopped_on_eos && rej_cm != 0u) {
                const uint32_t rc = static_cast<uint32_t>(__ffs(static_cast<int>(rej_cm)) - 1);
                rej_row = rc;
                rej_tok = draft_ids[rc - 1u];
            }
        } else {
            // Linear path: Exact Token-Level Leviathan-Chen OR Sun et al. Block Verification
            if (use_block_verify && has_stoch_draft && !relaxed) {
                double rho[kMaxV + 1u];
                rho[0] = 1.0;
                for (uint32_t j = 0u; j < n_draft; ++j) {
                    const int32_t d = draft_ids[j];
                    const double pd = lookup_p(j, d);
                    const double qd = lookup_q_sum_dev(draft_dists, draft_ids, true, j, d);
                    rho[j + 1u] = (qd > 0.0) ? fmin(1.0, rho[j] * (pd / qd)) : 0.0;
                }

                bool resolved = false;
                const double u_full = static_cast<double>(
                    ops::philox_u01(seed, static_cast<uint32_t>(base_pos + static_cast<int32_t>(n_draft)),
                                    ops::kPhiloxAccept, 1u));
                if (u_full < rho[n_draft]) {
                    matched = n_draft;
                    bonus_tok = sample_from_p(n_draft, static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(n_draft)),
                                              ops::kPhiloxBonus);
                    resolved = true;
                }

                if (!resolved) {
                    for (int i = static_cast<int>(n_draft) - 1; i >= 1; --i) {
                        const uint32_t iu = static_cast<uint32_t>(i);
                        const double ri = rho[iu];
                        if (ri <= 0.0) continue;
                        const uint32_t pc = s_p_cnt[iu];
                        double z = 0.0;
                        for (uint32_t k = 0u; k < pc; ++k) {
                            const double qx = lookup_q_sum_dev(draft_dists, draft_ids, true, iu, s_p_ids[iu][k]);
                            const double diff = ri * static_cast<double>(s_p_probs[iu][k]) - qx;
                            if (diff > 0.0) z += diff;
                        }
                        const double zbar = z + (1.0 - ri);
                        const double u_i = static_cast<double>(
                            ops::philox_u01(seed, static_cast<uint32_t>(base_pos + i), ops::kPhiloxAccept, 1u));
                        if (z > 0.0 && (zbar <= 0.0 || u_i < (z / zbar))) {
                            matched = iu;
                            bonus_tok = sample_residual(iu, ri, draft_ids[iu],
                                                        static_cast<uint32_t>(base_pos + 1 + i));
                            resolved = true;
                            break;
                        }
                    }
                }

                if (!resolved) {
                    matched = 0u;
                    bonus_tok = sample_residual(0u, 1.0, draft_ids[0], static_cast<uint32_t>(base_pos + 1));
                }
            } else {
                for (uint32_t r = 0u; r < n_draft; ++r) {
                    const uint32_t sample_pos = static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(r));
                    const int32_t d = draft_ids[r];
                    const double pd = lookup_p(r, d);
                    const double qd = lookup_q_sum_dev(draft_dists, draft_ids, has_stoch_draft, r, d);
                    double accept_scale = 1.0;
                    if (relaxed && pd > 0.0 && row_entropy(r) >= spec_relaxed_entropy) {
                        accept_scale = relax_boost;
                    }
                    const double accept_prob = (qd > 0.0) ? fmin(1.0, (pd * accept_scale) / qd)
                                                          : fmin(1.0, pd * accept_scale);
                    if (static_cast<double>(ops::philox_u01(seed, sample_pos, ops::kPhiloxAccept)) < accept_prob) {
                        ++matched;
                    } else {
                        bonus_tok = sample_residual(r, 1.0, d, sample_pos);
                        break;
                    }
                }
                if (bonus_tok < 0) {
                    bonus_tok = sample_from_p(n_draft, static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(n_draft)),
                                              ops::kPhiloxBonus);
                }
            }

            accepted = matched + 1u;
            win_leaf = matched;
            for (uint32_t i = 0u; i < matched; ++i) {
                const int32_t dt = draft_ids[i];
                if (i < 8u) win_tokens[i] = dt;
                if (dt == eos_id || dt == eot_id) {
                    matched = i + 1u;
                    accepted = i + 1u;
                    win_leaf = i;
                    stopped_on_eos = 1u;
                    bonus_tok = -1;
                    break;
                }
            }
            if (!stopped_on_eos && matched < n_draft) {
                rej_row = matched + 1u;
                rej_tok = draft_ids[matched];
            }
        }

        out_res->matched_drafts = matched;
        out_res->accepted = accepted;
        out_res->bonus_tok = bonus_tok;
        out_res->stopped_on_eos = stopped_on_eos;
        out_res->win_branch = win_branch;
        out_res->win_leaf = win_leaf;
        out_res->win_path_packed = win_path_packed;
        for (uint32_t i = 0u; i < 8u; ++i) out_res->win_tokens[i] = win_tokens[i];
        out_res->pos0_entropy = (has_stoch_draft && n_draft > 0u && draft_dists != nullptr)
                                    ? draft_dists[0].entropy
                                    : 0.0f;
        const bool p1_has = (has_stoch_draft && V >= 3u && draft_dists != nullptr && draft_dists[1].raw_count > 0u &&
                             (!is_tree_mode || (tree.parent[2] == 1u && !tree.is_det(2u))));
        out_res->pos1_entropy = p1_has ? draft_dists[1].entropy : 0.0f;
        out_res->has_ov_grid = (has_stoch_draft && n_draft > 0u && draft_dists != nullptr &&
                                draft_dists[0].raw_count > 0u)
                                   ? 1u
                                   : 0u;
        out_res->has_ov_grid_p1 = p1_has ? 1u : 0u;

        // C2: Store top-8 normalized target distribution p_rej of first rejected row for stochastic ReAnchor!
        out_res->rej_tok = -1;
        out_res->rej_count = 0u;
        if (!stopped_on_eos && rej_row > 0u && rej_row < V && bonus_tok >= 0 &&
            bonus_tok != eos_id && bonus_tok != eot_id) {
            const uint32_t pc = min(s_p_cnt[rej_row], 8u);
            float rsum = 0.0f;
            for (uint32_t i = 0u; i < pc; ++i) rsum += s_p_probs[rej_row][i];
            if (pc > 0u && rsum > 0.0f) {
                const float inv_r = 1.0f / rsum;
                out_res->rej_tok = rej_tok;
                out_res->rej_count = pc;
                for (uint32_t i = 0u; i < pc; ++i) {
                    out_res->rej_top_ids[i] = s_p_ids[rej_row][i];
                    out_res->rej_top_probs[i] = s_p_probs[rej_row][i] * inv_r;
                }
            }
        }
        const bool cap_ratio = (g_capture_slot_ratio != 0) && !is_tree_mode && has_stoch_draft && draft_dists != nullptr;
        for (uint32_t i = 0u; i < 8u; ++i) {
            float r = -1.0f;
            if (cap_ratio && i < n_draft && i + 1u < V) {
                const int32_t d = draft_ids[i];
                const double pd = lookup_p(i, d);
                const double qd = lookup_q_sum_dev(draft_dists, draft_ids, true, i, d);
                r = (qd > 0.0) ? static_cast<float>(fmin(1.0, pd / qd)) : 0.0f;
            }
            out_res->slot_ratio[i] = r;
        }
    }
}


// Stage 5B: 1-CTA x 256-thread device MoE GPU-hit planner (~2 us, zero host sync!).
// Thread e in [0..255] owns expert e, checks layer_expert_to_slot[e], counts its routed tokens in batch*8,
// and emits contiguous grouped metadata directly into VRAM for immediate indirect NVFP4 launch!
__global__ void __launch_bounds__(256)
moe_plan_route_batch_kernel(const int32_t* __restrict__ router_ids,
                            const float* __restrict__ router_weights,
                            const int32_t* __restrict__ layer_expert_to_slot,
                            const uint8_t* cache_base,
                            uint64_t slot_bytes,
                            uint32_t batch,
                            const uint8_t** __restrict__ out_unique_slots,
                            uint32_t* __restrict__ out_unique_off,
                            uint32_t* __restrict__ out_unique_cnt,
                            uint32_t* __restrict__ out_pair_tok,
                            float* __restrict__ out_pair_w,
                            uint32_t* __restrict__ out_num_unique_hits) {
    __shared__ int32_t s_ids[128];
    __shared__ float s_w[128];
    __shared__ uint32_t s_num_u;
    __shared__ uint32_t s_tot_p;

    const uint32_t e = threadIdx.x;
    const uint32_t total_pairs = batch * 8u;
    if (e < total_pairs) {
        s_ids[e] = router_ids[e];
        s_w[e] = router_weights[e];
    }
    if (e == 0u) {
        s_num_u = 0u;
        s_tot_p = 0u;
    }
    const int32_t slot = layer_expert_to_slot[e];
    __syncthreads();

    if (slot >= 0) {
        uint32_t cnt = 0u;
        for (uint32_t i = 0u; i < total_pairs; ++i) {
            if (s_ids[i] == static_cast<int32_t>(e)) ++cnt;
        }
        if (cnt > 0u) {
            const uint32_t u = atomicAdd(&s_num_u, 1u);
            uint32_t base = atomicAdd(&s_tot_p, cnt);
            out_unique_slots[u] = cache_base + static_cast<uint64_t>(slot) * slot_bytes;
            out_unique_off[u] = base;
            out_unique_cnt[u] = cnt;
            for (uint32_t i = 0u; i < total_pairs; ++i) {
                if (s_ids[i] == static_cast<int32_t>(e)) {
                    out_pair_tok[base] = i >> 3;
                    out_pair_w[base] = s_w[i];
                    ++base;
                }
            }
        }
    }
    __syncthreads();
    if (e == 0u) {
        *out_num_unique_hits = s_num_u;
    }
}

// =============================================================================
// Wave 2 Deliverable 3: Low-Register (REG <= 48) Sister-Op Fusions
// =============================================================================
// Fusion 3A: Single-launch sister-op fusion at the 40x/round MoE boundary:
//   - CTA 0 (256t): router top-8 (8 warps = 1 warp/token, B<=8) + optional inline GPU-hit route planner
//   - CTAs 1..batch (256t each, parallel!): single coalesced read of mixed[b, 0..hidden-1] producing:
//       * optional shared_expert_gate BF16 dot product -> shared_gate_scalar[b]
//       * optional interleaved Q8_16 activation quantizer (bit-exact with quantize_f32_to_q8_16_interleaved)
//       * optional clamped FP16 pre-convert -> out_mixed_f16[b, 0..hidden-1]
__global__ void __launch_bounds__(256, 4)
moe_router_top8_gate_q8_plan_batch_kernel(const float* __restrict__ router_logits,
                                          const float* __restrict__ mixed,
                                          const uint16_t* __restrict__ shared_expert_gate_bf16,
                                          int32_t* __restrict__ router_ids,
                                          float* __restrict__ router_weights,
                                          float* __restrict__ shared_gate_scalar,
                                          uint32_t hidden,
                                          uint32_t batch,
                                          const int32_t* __restrict__ layer_expert_to_slot,
                                          const uint8_t* cache_base,
                                          uint64_t slot_bytes,
                                          const uint8_t** __restrict__ out_unique_slots,
                                          uint32_t* __restrict__ out_unique_off,
                                          uint32_t* __restrict__ out_unique_cnt,
                                          uint32_t* __restrict__ out_pair_tok,
                                          float* __restrict__ out_pair_w,
                                          uint32_t* __restrict__ out_num_unique_hits,
                                          int8_t* __restrict__ q_even,
                                          int8_t* __restrict__ q_odd,
                                          int32_t* __restrict__ bias12,
                                          float* __restrict__ q8_scales,
                                          uint16_t* __restrict__ out_mixed_f16) {
    const uint32_t tid = threadIdx.x;
    pdl_wait();

    if (blockIdx.x == 0u) {
        __shared__ int32_t s_ids[64];
        __shared__ float s_w[64];
        __shared__ uint32_t s_num_u;
        __shared__ uint32_t s_tot_p;

        const uint32_t b = tid >> 5;
        const uint32_t lane = tid & 31u;
        if (b < batch) {
            const float* lr = router_logits + static_cast<size_t>(b) * 256u;
            int32_t* id_out = router_ids + static_cast<size_t>(b) * 8u;
            float* w_out = router_weights + static_cast<size_t>(b) * 8u;
            uint64_t keys[8];
            uint64_t lane_best = 0ull;
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                float v = lr[lane + i * 32u];
                if (isnan(v)) v = -FLT_MAX;
                keys[i] = f32_id_order_key(v, lane + i * 32u);
                if (keys[i] > lane_best) lane_best = keys[i];
            }
            float sel_logit = -FLT_MAX;
            for (uint32_t rank = 0u; rank < 8u; ++rank) {
                uint64_t best_k = lane_best;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const uint64_t ok = __shfl_xor_sync(0xffffffffu, best_k, off, 32);
                    if (ok > best_k) best_k = ok;
                }
                const int32_t best_id = order_key_to_id(best_k);
                const float best_v = order_key_to_f32(best_k);
                if ((best_id & 31) == static_cast<int32_t>(lane)) {
                    const uint32_t win_slot = static_cast<uint32_t>(best_id >> 5);
                    lane_best = 0ull;
#pragma unroll
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        if (i == win_slot) keys[i] = 0ull;
                        if (keys[i] > lane_best) lane_best = keys[i];
                    }
                    id_out[rank] = best_id;
                    s_ids[b * 8u + rank] = best_id;
                }
                if (rank == lane) sel_logit = best_v;
            }
            const float max_l = __shfl_sync(0xffffffffu, sel_logit, 0, 32);
            const float sel_w = (lane < 8u) ? expf(sel_logit - max_l) : 0.0f;
            float sel_sum = sel_w;
            sel_sum += __shfl_xor_sync(0xffffffffu, sel_sum, 4, 32);
            sel_sum += __shfl_xor_sync(0xffffffffu, sel_sum, 2, 32);
            sel_sum += __shfl_xor_sync(0xffffffffu, sel_sum, 1, 32);
            sel_sum = fmaxf(sel_sum, 6.103515625e-5f);
            if (lane < 8u) {
                const float wn = sel_w / sel_sum;
                w_out[lane] = wn;
                s_w[b * 8u + lane] = wn;
            }
        }

        if (layer_expert_to_slot != nullptr) {
            if (tid == 0u) {
                s_num_u = 0u;
                s_tot_p = 0u;
            }
            const int32_t slot = layer_expert_to_slot[tid];
            __syncthreads();
            const uint32_t total_pairs = batch * 8u;
            if (slot >= 0) {
                uint32_t cnt = 0u;
                for (uint32_t i = 0u; i < total_pairs; ++i) {
                    if (s_ids[i] == static_cast<int32_t>(tid)) ++cnt;
                }
                if (cnt > 0u) {
                    const uint32_t u = atomicAdd(&s_num_u, 1u);
                    uint32_t base = atomicAdd(&s_tot_p, cnt);
                    out_unique_slots[u] = cache_base + static_cast<uint64_t>(slot) * slot_bytes;
                    out_unique_off[u] = base;
                    out_unique_cnt[u] = cnt;
                    for (uint32_t i = 0u; i < total_pairs; ++i) {
                        if (s_ids[i] == static_cast<int32_t>(tid)) {
                            out_pair_tok[base] = i >> 3;
                            out_pair_w[base] = s_w[i];
                            ++base;
                        }
                    }
                }
            }
            __syncthreads();
            if (tid == 0u) *out_num_unique_hits = s_num_u;
        }
        pdl_trigger();
        return;
    }

    // CTAs 1..batch: process token b = blockIdx.x - 1 with ONE coalesced pass over mixed[b, 0..hidden-1].
    const uint32_t b = blockIdx.x - 1u;
    if (b >= batch) {
        pdl_trigger();
        return;
    }
    const uint32_t ng = hidden >> 4;
    const uint32_t lane16 = tid & 15u;
    const uint32_t g_base = tid >> 4;  // 0..15 (16 groups processed per iteration)
    const bool do_gate = (shared_expert_gate_bf16 != nullptr && shared_gate_scalar != nullptr);
    const bool do_q8 = (q_even != nullptr && q_odd != nullptr && bias12 != nullptr && q8_scales != nullptr);
    const bool do_f16 = (out_mixed_f16 != nullptr);

    const float* x_row = mixed + static_cast<size_t>(b) * hidden;
    float gate_acc = 0.0f;

    for (uint32_t g = g_base; g < ng; g += 16u) {
        const uint32_t col = g * 16u + lane16;
        const float v = x_row[col];
        if (do_gate) {
            gate_acc = fmaf(bf16_to_f32(shared_expert_gate_bf16[col]), v, gate_acc);
        }
        if (do_f16) {
            const float vc = fmaxf(-65504.0f, fminf(65504.0f, v));
            const __half h = __float2half_rn(vc);
            out_mixed_f16[static_cast<size_t>(b) * hidden + col] = *reinterpret_cast<const uint16_t*>(&h);
        }
        if (do_q8) {
            float amax = fabsf(v);
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off, 16));
            }
            const bool nz = (amax > 1e-30f);
            const float sc = nz ? (amax / 127.0f) : 0.0f;
            const float inv = nz ? (127.0f / amax) : 0.0f;
            const float scaled = fminf(127.0f, fmaxf(-127.0f, v * inv));
            const int32_t q = __float2int_rn(scaled);
            int32_t sum_q = q;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                sum_q += __shfl_xor_sync(0xffffffffu, sum_q, off, 16);
            }
            const size_t bg = static_cast<size_t>(b) * ng + g;
            if ((lane16 & 1u) == 0u) {
                q_even[bg * 8u + (lane16 >> 1)] = static_cast<int8_t>(q);
            } else {
                q_odd[bg * 8u + (lane16 >> 1)] = static_cast<int8_t>(q);
            }
            if (lane16 == 0u) {
                const uint32_t base = g & ~7u;
                const uint32_t slot = (base + 8u > ng) ? g : (base | ((g & 3u) << 1) | ((g >> 2) & 1u));
                const size_t bs = static_cast<size_t>(b) * ng + slot;
                bias12[bs] = sum_q * 12;
                q8_scales[bs] = sc * 0.5f;
            }
        }
    }

    if (do_gate) {
        gate_acc = warp_sum(gate_acc);
        __shared__ float s_gsum[8];
        if ((tid & 31u) == 0u) s_gsum[tid >> 5] = gate_acc;
        __syncthreads();
        if (tid < 32u) {
            float tot = warp_sum((tid < 8u) ? s_gsum[tid] : 0.0f);
            if (tid == 0u) shared_gate_scalar[b] = tot;
        }
    }
    pdl_trigger();
}

// Standalone low-register fallback helper for shared_expert_gate BF16 dot product (1 CTA/token, 256t).
__global__ void __launch_bounds__(256, 4)
shared_expert_gate_bf16_batch_kernel(const uint16_t* __restrict__ w_bf16,
                                     const float* __restrict__ x,
                                     float* __restrict__ out,
                                     uint32_t hidden) {
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float* xr = x + static_cast<size_t>(b) * hidden;
    float acc = 0.0f;
    for (uint32_t d = tid; d < hidden; d += 256u) {
        acc = fmaf(bf16_to_f32(w_bf16[d]), xr[d], acc);
    }
    acc = warp_sum(acc);
    __shared__ float sm[8];
    if ((tid & 31u) == 0u) sm[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32u) {
        const float tot = warp_sum((tid < 8u) ? sm[tid] : 0.0f);
        if (tid == 0u) out[b] = tot;
    }
}

// Fusion 3B: Low-register (REG <= 48) post-residual + per-stream RMSNorm + inline HC block_inject [4, 8192]
// using 4-CTA DSMEM cluster reduction on sm_90+ (grid = (4, batch), cluster = (4, 1, 1), 256t/CTA).
// Keeps xn[b, c, d] in registers while dotting against block_inject[j, c*2048 + d], eliminating re-read of xn!
__global__ void __launch_bounds__(256, 4)
gr_post_residual_rmsnorm_inject_cluster_kernel(float* __restrict__ R,
                                               const float* __restrict__ block_out,
                                               const float* __restrict__ prev_inject,
                                               const float* __restrict__ next_gamma,
                                               float* __restrict__ xn_out,
                                               const uint16_t* __restrict__ next_block_inject_bf16,
                                               float* __restrict__ next_inject_out,
                                               float eps) {
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kHc = 4u;
    const uint32_t c = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const size_t gamma_base = static_cast<size_t>(c) * kHidden;
    const size_t r_base = (static_cast<size_t>(b) * kHc + c) * kHidden;
    const size_t bo_base = static_cast<size_t>(b) * kHidden;

    pdl_wait();
    const float w = 2.0f * sigmoidf(prev_inject[static_cast<size_t>(b) * kHc + c] * 0.25f);

    const uint32_t d0 = tid * 4u;
    const uint32_t d1 = d0 + 1024u;
    const float4 r0 = *reinterpret_cast<const float4*>(R + r_base + d0);
    const float4 r1 = *reinterpret_cast<const float4*>(R + r_base + d1);
    const float4 bo0 = *reinterpret_cast<const float4*>(block_out + bo_base + d0);
    const float4 bo1 = *reinterpret_cast<const float4*>(block_out + bo_base + d1);
    const float4 rv0 = make_float4(fmaf(bo0.x, w, r0.x), fmaf(bo0.y, w, r0.y), fmaf(bo0.z, w, r0.z), fmaf(bo0.w, w, r0.w));
    const float4 rv1 = make_float4(fmaf(bo1.x, w, r1.x), fmaf(bo1.y, w, r1.y), fmaf(bo1.z, w, r1.z), fmaf(bo1.w, w, r1.w));
    *reinterpret_cast<float4*>(R + r_base + d0) = rv0;
    *reinterpret_cast<float4*>(R + r_base + d1) = rv1;

    float sum_sq = rv0.x * rv0.x + rv0.y * rv0.y + rv0.z * rv0.z + rv0.w * rv0.w +
                   rv1.x * rv1.x + rv1.y * rv1.y + rv1.z * rv1.z + rv1.w * rv1.w;
    __shared__ float smem[8];
    __shared__ float s_inv_rms;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __shared__ float s_inj_w[4][8];
    __shared__ float s_inj_c[4];
#endif
    sum_sq = warp_sum(sum_sq);
    if (lane == 0u) smem[wid] = sum_sq;
    __syncthreads();
    if (wid == 0u) {
        const float tot = warp_sum((lane < 8u) ? smem[lane] : 0.0f);
        if (lane == 0u) s_inv_rms = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();

    const float sc = s_inv_rms;
    const float4 g0 = *reinterpret_cast<const float4*>(next_gamma + gamma_base + d0);
    const float4 g1 = *reinterpret_cast<const float4*>(next_gamma + gamma_base + d1);
    const float4 y0 = make_float4(rv0.x * sc * g0.x, rv0.y * sc * g0.y, rv0.z * sc * g0.z, rv0.w * sc * g0.w);
    const float4 y1 = make_float4(rv1.x * sc * g1.x, rv1.y * sc * g1.y, rv1.z * sc * g1.z, rv1.w * sc * g1.w);
    *reinterpret_cast<float4*>(xn_out + r_base + d0) = y0;
    *reinterpret_cast<float4*>(xn_out + r_base + d1) = y1;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint16_t* wj = next_block_inject_bf16 + static_cast<size_t>(j) * 8192u + gamma_base;
        const uint2 raw0 = *reinterpret_cast<const uint2*>(wj + d0);
        const uint2 raw1 = *reinterpret_cast<const uint2*>(wj + d1);
        const float2 f00 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw0.x));
        const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw0.y));
        const float2 f10 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw1.x));
        const float2 f11 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw1.y));
        float dot = fmaf(y0.x, f00.x, fmaf(y0.y, f00.y, fmaf(y0.z, f01.x, y0.w * f01.y)));
        dot = fmaf(y1.x, f10.x, fmaf(y1.y, f10.y, fmaf(y1.z, f11.x, fmaf(y1.w, f11.y, dot))));
        dot = warp_sum(dot);
        if (lane == 0u) s_inj_w[j][wid] = dot;
    }
    __syncthreads();
    if (wid < 4u) {
        const float tot = warp_sum((lane < 8u) ? s_inj_w[wid][lane] : 0.0f);
        if (lane == 0u) s_inj_c[wid] = tot;
    }
    __syncthreads();

    namespace cg = cooperative_groups;
    cg::cluster_group cl = cg::this_cluster();
    cl.sync();
    if (c == 0u && tid < 4u) {
        float acc = 0.0f;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float* remote = cl.map_shared_rank(s_inj_c, r);
            acc += remote[tid];
        }
        next_inject_out[static_cast<size_t>(b) * 4u + tid] = acc;
    }
    cl.sync();
#else
    (void)next_block_inject_bf16;
    (void)next_inject_out;
#endif
    pdl_trigger();
}

// Fallback BF16 block_inject [4, hc*hidden] dot xn [batch, hc*hidden] (4 CTAs/token, 128t).
__global__ void __launch_bounds__(128, 4)
hc_block_inject_bf16_batch_kernel(const uint16_t* __restrict__ block_inject_bf16,
                                  const float* __restrict__ xn,
                                  float* __restrict__ out,
                                  uint32_t hc_dim) {
    const uint32_t j = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint16_t* wj = block_inject_bf16 + static_cast<size_t>(j) * hc_dim;
    const float* xr = xn + static_cast<size_t>(b) * hc_dim;
    float acc = 0.0f;
    for (uint32_t d = tid; d < hc_dim; d += 128u) {
        acc = fmaf(bf16_to_f32(wj[d]), xr[d], acc);
    }
    acc = warp_sum(acc);
    __shared__ float sm[4];
    if ((tid & 31u) == 0u) sm[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32u) {
        const float tot = warp_sum((tid < 4u) ? sm[tid] : 0.0f);
        if (tid == 0u) out[static_cast<size_t>(b) * 4u + j] = tot;
    }
}

std::atomic<int> g_fuse_router_hc_override{-1};

bool hc_cluster4_supported() {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    static int cached = -1;
    if (cached >= 0) return cached != 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        cached = 0;
        return false;
    }
    int major = 0, cl_ok = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&cl_ok, cudaDevAttrClusterLaunch, dev);
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(gr_post_residual_rmsnorm_inject_cluster_kernel)) != cudaSuccess) {
        (void) cudaGetLastError();
        cached = 0;
        return false;
    }
    cached = (major >= 9 && cl_ok != 0 && fa.binaryVersion >= 90) ? 1 : 0;
    return cached != 0;
#else
    return false;
#endif
}

}  // namespace

bool fuse_router_hc_enabled() {
    const int ov = g_fuse_router_hc_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    const char* env = EXTENSA_ENV("EXTENSA_FUSE_ROUTER_HC");
    if (env != nullptr && env[0] != '\0') return std::atoi(env) != 0;
    return true;
}

void fuse_router_hc_set_override(int mode) {
    g_fuse_router_hc_override.store(mode, std::memory_order_relaxed);
}

bool moe_router_top8_gate_q8_plan_batch(const float* router_logits_dev,
                                        const float* mixed_dev,
                                        const uint16_t* shared_expert_gate_bf16_dev,
                                        int32_t* router_ids_dev,
                                        float* router_weights_dev,
                                        float* shared_gate_scalar_dev,
                                        uint32_t hidden,
                                        uint32_t batch,
                                        void* stream,
                                        std::string& err,
                                        const int32_t* layer_expert_to_slot_dev,
                                        const uint8_t* cache_base_dev,
                                        uint64_t slot_bytes,
                                        const uint8_t** out_unique_slots_dev,
                                        uint32_t* out_unique_off_dev,
                                        uint32_t* out_unique_cnt_dev,
                                        uint32_t* out_pair_tok_dev,
                                        float* out_pair_w_dev,
                                        uint32_t* out_num_unique_hits_dev,
                                        int8_t* q_even_dev,
                                        int8_t* q_odd_dev,
                                        int32_t* bias12_dev,
                                        float* q8_scales_dev,
                                        uint16_t* out_mixed_f16_dev) {
    if (batch == 0u) return true;
    if (batch > 8u || (hidden & 15u) != 0u) {
        err = "moe_router_top8_gate_q8_plan_batch requires 1 <= batch <= 8 and hidden % 16 == 0";
        return false;
    }
    const bool do_gate = (shared_expert_gate_bf16_dev != nullptr && shared_gate_scalar_dev != nullptr);
    const bool do_q8 = (q_even_dev != nullptr && q_odd_dev != nullptr && bias12_dev != nullptr && q8_scales_dev != nullptr);
    const bool do_f16 = (out_mixed_f16_dev != nullptr);
    const bool do_plan = (layer_expert_to_slot_dev != nullptr && out_unique_slots_dev != nullptr &&
                          out_unique_off_dev != nullptr && out_unique_cnt_dev != nullptr &&
                          out_pair_tok_dev != nullptr && out_pair_w_dev != nullptr &&
                          out_num_unique_hits_dev != nullptr);
    const bool has_mixed_ops = (mixed_dev != nullptr) && (do_gate || do_q8 || do_f16);
    auto cs = static_cast<cudaStream_t>(stream);

    if (!fuse_router_hc_enabled()) {
        if (!moe_router_top8(router_logits_dev, router_ids_dev, router_weights_dev, stream, err, batch)) return false;
        if (do_plan) {
            if (!moe_plan_route_batch(router_ids_dev, router_weights_dev, layer_expert_to_slot_dev,
                                      cache_base_dev, slot_bytes, batch,
                                      out_unique_slots_dev, out_unique_off_dev, out_unique_cnt_dev,
                                      out_pair_tok_dev, out_pair_w_dev, out_num_unique_hits_dev, stream, err)) {
                return false;
            }
        }
        if (do_gate && mixed_dev != nullptr) {
            shared_expert_gate_bf16_batch_kernel<<<batch, 256u, 0, cs>>>(
                shared_expert_gate_bf16_dev, mixed_dev, shared_gate_scalar_dev, hidden);
            if (!check_launch("shared_expert_gate_bf16_batch", err)) return false;
        }
        if (do_q8 && mixed_dev != nullptr) {
            if (!quantize_f32_to_q8_16_interleaved(mixed_dev, q_even_dev, q_odd_dev, bias12_dev, q8_scales_dev,
                                                   hidden, batch, stream, err)) {
                return false;
            }
        }
        if (do_f16 && mixed_dev != nullptr) {
            ::extensa::ops::detail::launch_f32_to_f16_vec(mixed_dev, out_mixed_f16_dev, batch * hidden, cs);
            if (!check_launch("moe_router_f32_to_f16_fallback", err)) return false;
        }
        return true;
    }

    const uint32_t grid_x = has_mixed_ops ? (1u + batch) : 1u;
    return pdl_launch("moe_router_top8_gate_q8_plan_batch", err,
                      moe_router_top8_gate_q8_plan_batch_kernel,
                      dim3(grid_x), dim3(256u), 0, cs,
                      router_logits_dev, mixed_dev,
                      do_gate ? shared_expert_gate_bf16_dev : nullptr,
                      router_ids_dev, router_weights_dev,
                      do_gate ? shared_gate_scalar_dev : nullptr,
                      hidden, batch,
                      do_plan ? layer_expert_to_slot_dev : nullptr,
                      cache_base_dev, slot_bytes,
                      out_unique_slots_dev, out_unique_off_dev, out_unique_cnt_dev,
                      out_pair_tok_dev, out_pair_w_dev, out_num_unique_hits_dev,
                      do_q8 ? q_even_dev : nullptr,
                      do_q8 ? q_odd_dev : nullptr,
                      do_q8 ? bias12_dev : nullptr,
                      do_q8 ? q8_scales_dev : nullptr,
                      do_f16 ? out_mixed_f16_dev : nullptr);
}

bool gr_post_residual_rmsnorm_inject(float* R_dev,
                                     const float* block_out_dev,
                                     const float* prev_inject_dev,
                                     const float* next_gamma_dev,
                                     float* xn_out_dev,
                                     const uint16_t* next_block_inject_bf16_dev,
                                     float* next_inject_out_dev,
                                     uint32_t hidden,
                                     uint32_t hc,
                                     float eps,
                                     void* stream,
                                     std::string& err,
                                     uint32_t batch) {
    if (batch == 0u) return true;
    const bool do_inject = (next_block_inject_bf16_dev != nullptr && next_inject_out_dev != nullptr);
    auto cs = static_cast<cudaStream_t>(stream);
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    if (do_inject && hidden == 2048u && hc == 4u && fuse_router_hc_enabled() && hc_cluster4_supported()) {
        cudaLaunchAttribute attrs[2]{};
        attrs[0].id = cudaLaunchAttributeClusterDimension;
        attrs[0].val.clusterDim = {4u, 1u, 1u};
        int num_attrs = 1;
        if (::extensa::pdl_enabled()) {
            attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attrs[1].val.programmaticStreamSerializationAllowed = 1;
            num_attrs = 2;
        }
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(4u, batch);
        cfg.blockDim = dim3(256u);
        cfg.dynamicSmemBytes = 0;
        cfg.stream = cs;
        cfg.attrs = attrs;
        cfg.numAttrs = num_attrs;
        const cudaError_t e = cudaLaunchKernelEx(&cfg, gr_post_residual_rmsnorm_inject_cluster_kernel,
                                                 R_dev, block_out_dev, prev_inject_dev, next_gamma_dev,
                                                 xn_out_dev, next_block_inject_bf16_dev, next_inject_out_dev, eps);
        if (e != cudaSuccess) {
            err = std::string("gr_post_residual_rmsnorm_inject cluster launch: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    }
#endif
    if (!gr_post_residual_rmsnorm(R_dev, block_out_dev, prev_inject_dev, next_gamma_dev, xn_out_dev,
                                  hidden, hc, eps, stream, err, batch)) {
        return false;
    }
    if (do_inject) {
        hc_block_inject_bf16_batch_kernel<<<dim3(hc, batch), 128u, 0, cs>>>(
            next_block_inject_bf16_dev, xn_out_dev, next_inject_out_dev, hc * hidden);
        return check_launch("hc_block_inject_bf16_batch", err);
    }
    return true;
}

bool replicate_embed_bf16_to_hc(const uint16_t* emb_bf16_dev, float* R_dev, uint32_t hidden, uint32_t hc,
                                void* stream, std::string& err, uint32_t batch) {
    if (batch == 0u) return true;
    const uint32_t n = ((hidden & 3u) == 0u) ? (hidden >> 2) : hidden;
    replicate_embed_kernel<<<dim3((n + 255u) / 256u, batch), 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        emb_bf16_dev, R_dev, hidden, hc);
    return check_launch("replicate_embed", err);
}

bool rmsnorm_per_stream(const float* in_dev, const float* gamma_dev, float* out_dev,
                        uint32_t hidden, uint32_t hc, float eps, void* stream, std::string& err, uint32_t batch,
                        uint16_t* out_bf16_dev) {
    return pdl_launch("rmsnorm_per_stream", err, rmsnorm_per_stream_kernel,
                      dim3(hc, batch), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                      in_dev, gamma_dev, out_dev, out_bf16_dev, hidden, hc, eps);
}

bool gr_down_silu(float* lo_dev, uint32_t hc_lr, uint32_t hc, void* stream, std::string& err) {
    gr_down_silu_kernel<<<(hc_lr + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        lo_dev, hc_lr, 1.0f / static_cast<float>(hc));
    return check_launch("gr_down_silu", err);
}

bool gr_down_silu_to_bf16(const float* lo_dev, uint16_t* out_bf16_dev, uint32_t count, uint32_t hc,
                          void* stream, std::string& err) {
    if (count == 0u) return true;
    const uint32_t n4 = (count + 3u) >> 2;
    gr_down_silu_to_bf16_kernel<<<(n4 + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        lo_dev, out_bf16_dev, count, 1.0f / static_cast<float>(hc));
    return check_launch("gr_down_silu_to_bf16", err);
}

bool gr_pre_gated_mix(const float* xn_dev, const float* gate_dev, float* mixed_dev,
                      uint32_t hidden, uint32_t hc, void* stream, std::string& err, uint32_t batch) {
    return pdl_launch("gr_pre_gated_mix", err, gr_pre_gated_mix_kernel,
                      dim3((hidden + 255u) / 256u, batch), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                      xn_dev, gate_dev, mixed_dev, hidden, hc);
}

bool gr_pre_gated_mix_bf16_gate(const float* xn_dev, const uint16_t* gate_bf16_dev, float* mixed_dev,
                                uint32_t hidden, uint32_t hc, void* stream, std::string& err, uint32_t batch,
                                uint16_t* mixed_bf16_dev) {
    if (batch == 0u) return true;
    const uint32_t h4 = (hidden + 3u) >> 2;
    gr_pre_gated_mix_bf16_gate_kernel<<<dim3((h4 + 255u) / 256u, batch), 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        xn_dev, gate_bf16_dev, mixed_dev, mixed_bf16_dev, hidden, hc);
    return check_launch("gr_pre_gated_mix_bf16_gate", err);
}

bool gr_pre_gated_mix_bf16_xn_gate(const uint16_t* xn_bf16_dev, const uint16_t* gate_bf16_dev, float* mixed_dev,
                                   uint32_t hidden, uint32_t hc, void* stream, std::string& err, uint32_t batch,
                                   uint16_t* mixed_bf16_dev) {
    if (batch == 0u) return true;
    const uint32_t h4 = (hidden + 3u) >> 2;
    gr_pre_gated_mix_bf16_xn_gate_kernel<<<dim3((h4 + 255u) / 256u, batch), 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        xn_bf16_dev, gate_bf16_dev, mixed_dev, mixed_bf16_dev, hidden, hc);
    return check_launch("gr_pre_gated_mix_bf16_xn_gate", err);
}

bool gr_pre_gated_mix_bf16_xn_gate_quant(const uint16_t* xn_bf16_dev,
                                         const uint16_t* gate_bf16_dev,
                                         float* mixed_f32_dev,
                                         uint16_t* mixed_bf16_dev,
                                         uint8_t* mixed_fp8_dev,
                                         float* mixed_scales_dev,
                                         uint32_t hidden,
                                         uint32_t hc,
                                         void* stream,
                                         std::string& err,
                                         uint32_t batch) {
    if (batch == 0u) return true;
    if (hidden != 2048u || hc != 4u) {
        err = "gr_pre_gated_mix_bf16_xn_gate_quant requires hidden==2048 and hc==4";
        return false;
    }
    if (mixed_fp8_dev != nullptr && mixed_scales_dev == nullptr) {
        err = "gr_pre_gated_mix_bf16_xn_gate_quant requires mixed_scales_dev when mixed_fp8_dev != nullptr";
        return false;
    }
    gr_pre_gated_mix_bf16_xn_gate_quant_kernel<<<batch, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        xn_bf16_dev, gate_bf16_dev, mixed_f32_dev, mixed_bf16_dev, mixed_fp8_dev, mixed_scales_dev);
    return check_launch("gr_pre_gated_mix_bf16_xn_gate_quant", err);
}

bool gr_rmsnorm_fp8_inject(float* R_dev,
                           const float* block_out_dev,
                           const float* prev_inject_dev,
                           const float* gamma_dev,
                           uint16_t* xn_bf16_out_dev,
                           uint8_t* x_fp8_out_dev,
                           float* x_scales_out_dev,
                           const uint16_t* block_inject_bf16_dev,
                           float* next_inject_out_dev,
                           uint32_t hidden,
                           uint32_t hc,
                           float eps,
                           void* stream,
                           std::string& err,
                           uint32_t batch,
                           bool streaming_r) {
    if (batch == 0u) return true;
    if (hidden != 2048u || hc != 4u) {
        err = "gr_rmsnorm_fp8_inject requires hidden==2048 and hc==4";
        return false;
    }
    const bool post_res = (block_out_dev != nullptr && prev_inject_dev != nullptr);
    const bool has_inj = (block_inject_bf16_dev != nullptr && next_inject_out_dev != nullptr);
    auto cs = static_cast<cudaStream_t>(stream);
    auto launch = [&](auto post_tag, auto inj_tag, auto stream_tag) {
        gr_rmsnorm_fp8_inject_kernel<decltype(post_tag)::value, decltype(inj_tag)::value,
                                     decltype(stream_tag)::value><<<batch, 512u, 0, cs>>>(
            R_dev,
            decltype(post_tag)::value ? block_out_dev : nullptr,
            decltype(post_tag)::value ? prev_inject_dev : nullptr,
            gamma_dev, xn_bf16_out_dev, x_fp8_out_dev, x_scales_out_dev,
            decltype(inj_tag)::value ? block_inject_bf16_dev : nullptr,
            decltype(inj_tag)::value ? next_inject_out_dev : nullptr,
            eps);
    };
    const uint32_t key = (post_res ? 4u : 0u) | (has_inj ? 2u : 0u) | (streaming_r ? 1u : 0u);
    switch (key) {
        case 0u: launch(std::false_type{}, std::false_type{}, std::false_type{}); break;
        case 1u: launch(std::false_type{}, std::false_type{}, std::true_type{}); break;
        case 2u: launch(std::false_type{}, std::true_type{}, std::false_type{}); break;
        case 3u: launch(std::false_type{}, std::true_type{}, std::true_type{}); break;
        case 4u: launch(std::true_type{}, std::false_type{}, std::false_type{}); break;
        case 5u: launch(std::true_type{}, std::false_type{}, std::true_type{}); break;
        case 6u: launch(std::true_type{}, std::true_type{}, std::false_type{}); break;
        default: launch(std::true_type{}, std::true_type{}, std::true_type{}); break;
    }
    return check_launch("gr_rmsnorm_fp8_inject", err);
}

bool gr_post_residual(float* R_dev, const float* block_out_dev, const float* inject_dev,
                      uint32_t hidden, uint32_t hc, void* stream, std::string& err, uint32_t batch) {
    const uint32_t total = ((hidden & 3u) == 0u) ? ((hidden >> 2) * hc) : (hidden * hc);
    gr_post_residual_kernel<<<dim3((total + 255u) / 256u, batch), 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        R_dev, block_out_dev, inject_dev, hidden, hc);
    return check_launch("gr_post_residual", err);
}

bool gr_post_residual_rmsnorm(float* R_dev, const float* block_out_dev, const float* inject_dev,
                              const float* next_gamma_dev, float* xn_out_dev,
                              uint32_t hidden, uint32_t hc, float eps, void* stream, std::string& err, uint32_t batch,
                              uint16_t* xn_bf16_out_dev, uint8_t* q8_out_dev, int32_t* q8_sum16_dev, float* q8_sc_dev) {
    const bool q8 = (q8_out_dev != nullptr && q8_sum16_dev != nullptr && q8_sc_dev != nullptr && hidden == 2048u);
    return pdl_launch("gr_post_residual_rmsnorm", err,
                      q8 ? gr_post_residual_rmsnorm_kernel<true> : gr_post_residual_rmsnorm_kernel<false>,
                      dim3(hc, batch), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                      R_dev, block_out_dev, inject_dev, next_gamma_dev, xn_out_dev, xn_bf16_out_dev, hidden, hc, eps,
                      q8_out_dev, q8_sum16_dev, q8_sc_dev);
}

bool ple_dequant_fp8(const uint8_t* raw_fp8_dev, float weight_scale, float* out_f32_dev,
                     uint32_t count, void* stream, std::string& err) {
    ple_dequant_fp8_kernel<<<(count + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        raw_fp8_dev, weight_scale, out_f32_dev, count);
    return check_launch("ple_dequant_fp8", err);
}

bool ple_gate_broadcast(const float* key_dev, const float* query_dev, const float* val_dev,
                        float* gated_dev, uint32_t hidden, uint32_t hc, void* stream, std::string& err, uint32_t batch) {
    if (batch == 0u) return true;
    ple_gate_broadcast_kernel<<<dim3(hc, batch), 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        key_dev, query_dev, val_dev, gated_dev, hidden, hc);
    return check_launch("ple_gate_broadcast", err);
}

bool ple_norm_gate_conv_norm(const float* key_raw_dev, const float* R_dev, const float* val_dev,
                             const float* norm_key_dev, const float* norm_query_dev, const float* norm_conv_dev,
                             float* norm_out_dev, float* gate_scalars_dev,
                             uint32_t hidden, uint32_t hc, float eps, void* stream, std::string& err, uint32_t batch) {
    if (batch == 0u) return true;
    ple_norm_gate_conv_norm_kernel<<<dim3(hc, batch), 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        key_raw_dev, R_dev, val_dev, norm_key_dev, norm_query_dev, norm_conv_dev,
        norm_out_dev, gate_scalars_dev, hidden, hc, eps);
    return check_launch("ple_norm_gate_conv_norm", err);
}

bool ple_dilated_conv_residual_gated_window(float* hist_dev, const float* norm_dev, const float* conv_w_dev,
                                            const float* val_dev, const float* gate_scalars_dev, float* R_dev,
                                            uint32_t hidden, uint32_t hc, uint32_t batch,
                                            void* stream, std::string& err, bool write_hist,
                                            uint32_t branch_split, TreeSpecDesc tree) {
    if (batch == 0u) return true;
    const uint32_t hc_dim = hidden * hc;
    const bool has_branch = tree.has_branch() || (branch_split > 0u);
    if (has_branch) {
        ple_dilated_conv_residual_gated_window_kernel<true><<<(hc_dim + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
            hist_dev, norm_dev, conv_w_dev, val_dev, gate_scalars_dev, R_dev, hidden, hc, batch, write_hist,
            tree.save_slot0_mask, tree.save_slot1_mask, tree.load_slot0_mask, tree.load_slot1_mask, branch_split);
    } else {
        ple_dilated_conv_residual_gated_window_kernel<false><<<(hc_dim + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
            hist_dev, norm_dev, conv_w_dev, val_dev, gate_scalars_dev, R_dev, hidden, hc, batch, write_hist,
            0u, 0u, 0u, 0u, 0u);
    }
    return check_launch("ple_dilated_conv_residual_gated_window", err);
}

bool ple_dilated_conv_residual(float* hist_dev, const float* norm_dev, const float* conv_w_dev,
                               const float* gated_dev, float* R_dev, uint32_t hc_dim,
                               void* stream, std::string& err) {
    ple_dilated_conv_residual_kernel<<<(hc_dim + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        hist_dev, norm_dev, conv_w_dev, gated_dev, R_dev, hc_dim);
    return check_launch("ple_dilated_conv_residual", err);
}

bool ple_dilated_conv_residual_window(float* hist_dev, const float* norm_dev, const float* conv_w_dev,
                                      const float* gated_dev, float* R_dev, uint32_t hc_dim, uint32_t batch,
                                      void* stream, std::string& err,
                                      uint8_t* snap_base_dev, uint64_t snap_stride_bytes, uint64_t ple_small_off_bytes,
                                      bool write_hist, uint32_t branch_split, TreeSpecDesc tree) {
    if (batch == 0u) return true;
    const bool has_branch = tree.has_branch() || (branch_split > 0u);
    if (has_branch) {
        ple_dilated_conv_residual_window_kernel<true><<<(hc_dim + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
            hist_dev, norm_dev, conv_w_dev, gated_dev, R_dev, hc_dim, batch,
            snap_base_dev, snap_stride_bytes, ple_small_off_bytes, write_hist, branch_split,
            tree.save_slot0_mask, tree.save_slot1_mask, tree.load_slot0_mask, tree.load_slot1_mask);
    } else {
        ple_dilated_conv_residual_window_kernel<false><<<(hc_dim + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
            hist_dev, norm_dev, conv_w_dev, gated_dev, R_dev, hc_dim, batch,
            snap_base_dev, snap_stride_bytes, ple_small_off_bytes, write_hist, 0u, 0u, 0u, 0u, 0u);
    }
    return check_launch("ple_dilated_conv_residual_window", err);
}

bool ple_commit_hist_window(float* hist_dev, const float* verify_ple_norm_dev,
                            uint32_t accepted, uint32_t hc_dim, void* stream, std::string& err,
                            uint32_t branch_b_start, uint64_t path_packed) {
    if (accepted == 0u) return true;
    ple_commit_hist_window_kernel<<<(hc_dim + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        hist_dev, verify_ple_norm_dev, accepted, hc_dim, branch_b_start, path_packed);
    return check_launch("ple_commit_hist_window", err);
}


bool moe_router_top8(const float* logits_dev, int32_t* ids_dev, float* weights_dev,
                     void* stream, std::string& err, uint32_t batch) {
    moe_router_top8_kernel<<<batch, 32u, 0, static_cast<cudaStream_t>(stream)>>>(logits_dev, ids_dev, weights_dev);
    return check_launch("moe_router_top8", err);
}

bool moe_plan_route_batch(const int32_t* router_ids_dev,
                          const float* router_weights_dev,
                          const int32_t* layer_expert_to_slot_dev,
                          const uint8_t* cache_base_dev,
                          uint64_t slot_bytes,
                          uint32_t batch,
                          const uint8_t** out_unique_slots_dev,
                          uint32_t* out_unique_off_dev,
                          uint32_t* out_unique_cnt_dev,
                          uint32_t* out_pair_tok_dev,
                          float* out_pair_w_dev,
                          uint32_t* out_num_unique_hits_dev,
                          void* stream,
                          std::string& err) {
    if (batch == 0u || batch > 16u) {
        err = "moe_plan_route_batch requires 1 <= batch <= 16";
        return false;
    }
    moe_plan_route_batch_kernel<<<1u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        router_ids_dev, router_weights_dev, layer_expert_to_slot_dev, cache_base_dev, slot_bytes, batch,
        out_unique_slots_dev, out_unique_off_dev, out_unique_cnt_dev, out_pair_tok_dev, out_pair_w_dev,
        out_num_unique_hits_dev);
    return check_launch("moe_plan_route_batch", err);
}

bool swiglu(const float* gate_dev, const float* up_dev, float* out_dev, uint32_t n,
            void* stream, std::string& err) {
    swiglu_kernel<<<(n + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(gate_dev, up_dev, out_dev, n);
    return check_launch("swiglu", err);
}

bool swiglu_quantize_f32_to_fp8_rowwise(const float* gate_dev,
                                        const float* up_dev,
                                        uint8_t* dst_fp8_dev,
                                        float* dst_row_scales_dev,
                                        uint32_t rows,
                                        uint32_t cols,
                                        void* stream,
                                        std::string& err) {
    if (rows == 0u || cols == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    if (cols == 512u) {
        swiglu_quantize_f32_to_fp8_warp512_kernel<<<(rows + 7u) / 8u, 256u, 0, cs>>>(
            gate_dev, up_dev, dst_fp8_dev, dst_row_scales_dev, rows);
    } else {
        swiglu_quantize_f32_to_fp8_block_kernel<<<rows, 256u, 0, cs>>>(
            gate_dev, up_dev, dst_fp8_dev, dst_row_scales_dev, rows, cols);
    }
    return check_launch("swiglu_quantize_f32_to_fp8_rowwise", err);
}

bool add_gated_shared(float* routed_out_dev, const float* shared_out_dev, const float* shared_gate_scalar_dev,
                      uint32_t hidden, void* stream, std::string& err, const float* cpu_out_dev, bool has_gpu_hits) {
    add_gated_shared_kernel<<<(hidden + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        routed_out_dev, shared_out_dev, shared_gate_scalar_dev, cpu_out_dev, has_gpu_hits, hidden);
    return check_launch("add_gated_shared", err);
}

bool add_gated_shared_batch(float* routed_out_dev, const float* shared_out_dev,
                            const float* shared_gate_scalars_dev, const float* cpu_out_dev,
                            uint32_t has_gpu_mask, uint32_t has_cpu_mask,
                            uint32_t hidden, uint32_t batch, void* stream, std::string& err) {
    if (batch == 0) return true;
    const uint32_t n = ((hidden & 3u) == 0u) ? (hidden >> 2) : hidden;
    add_gated_shared_batch_kernel<<<dim3((n + 255u) / 256u, batch), 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        routed_out_dev, shared_out_dev, shared_gate_scalars_dev, cpu_out_dev, has_gpu_mask, has_cpu_mask, hidden);
    return check_launch("add_gated_shared_batch", err);
}

bool add_gated_shared_batch_f16_cpu(float* routed_out_dev, const float* shared_out_dev,
                                    const float* shared_gate_scalars_dev, const uint16_t* cpu_out_f16_dev,
                                    uint32_t has_gpu_mask, uint32_t has_cpu_mask,
                                    uint32_t hidden, uint32_t batch, void* stream, std::string& err) {
    if (batch == 0) return true;
    add_gated_shared_batch_f16_cpu_kernel<<<dim3((hidden + 255u) / 256u, batch), 256u, 0,
                                            static_cast<cudaStream_t>(stream)>>>(
        routed_out_dev, shared_out_dev, shared_gate_scalars_dev, cpu_out_f16_dev, has_gpu_mask, has_cpu_mask, hidden);
    return check_launch("add_gated_shared_batch_f16_cpu", err);
}

bool argmax_f32(const float* logits_dev, uint32_t n, int32_t* out_idx_dev, void* stream, std::string& err) {
    argmax_f32_kernel<<<1u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(logits_dev, n, out_idx_dev);
    return check_launch("argmax_f32", err);
}

bool argmax_batch_f32(const float* logits_dev,
                      uint32_t batch,
                      uint32_t vocab,
                      void* scratch_dev,
                      int32_t* out_ids_dev,
                      void* stream,
                      std::string& err) {
    if (batch == 0u || vocab == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    auto* partials = static_cast<uint64_t*>(scratch_dev);
    argmax_batch_stage1_kernel<<<dim3(kArgmaxTiles, batch), 256u, 0, cs>>>(logits_dev, vocab, partials);
    if (!check_launch("argmax_batch_stage1", err)) return false;
    argmax_batch_stage2_kernel<<<batch, kArgmaxTiles, 0, cs>>>(partials, out_ids_dev);
    return check_launch("argmax_batch_stage2", err);
}

bool topk_batch_f32(const float* logits_dev,
                    uint32_t batch,
                    uint32_t vocab,
                    uint32_t top_k,
                    void* scratch_dev,
                    int32_t* out_ids_dev,
                    float* out_vals_dev,
                    void* stream,
                    std::string& err) {
    if (batch == 0u || vocab == 0u) return true;
    if (top_k == 0u || top_k > 64u) {
        err = "topk_batch_f32 requires 1 <= top_k <= 64";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    auto* partials = static_cast<uint64_t*>(scratch_dev);
    if (top_k <= kTop20Cap) {
        topk20_batch_stage1_kernel<<<dim3(kArgmaxTiles, batch), 256u, 0, cs>>>(logits_dev, vocab, top_k, partials);
        if (!check_launch("topk20_batch_stage1", err)) return false;
        topk20_batch_stage2_kernel<<<batch, 256u, 0, cs>>>(partials, top_k, out_ids_dev, out_vals_dev);
        return check_launch("topk20_batch_stage2", err);
    }
    topk_batch_stage1_kernel<<<dim3(kArgmaxTiles, batch), 256u, 0, cs>>>(logits_dev, vocab, partials);
    if (!check_launch("topk_batch_stage1", err)) return false;
    topk_batch_stage2_kernel<<<batch, 256u, 0, cs>>>(partials, top_k, out_ids_dev, out_vals_dev);
    return check_launch("topk_batch_stage2", err);
}

bool apply_repetition_penalty_batch(float* logits_dev,
                                    uint32_t batch,
                                    uint32_t vocab,
                                    const int32_t* pen_ids_dev,
                                    const uint32_t* pen_counts_dev,
                                    uint32_t n_pen,
                                    const int32_t* draft_ids_dev,
                                    uint32_t n_draft,
                                    float repetition_penalty,
                                    void* stream,
                                    std::string& err) {
    if (batch == 0u || vocab == 0u || n_pen == 0u || repetition_penalty == 1.0f) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    apply_repetition_penalty_batch_kernel<<<dim3((n_pen + 127u) / 128u, batch), 128u, 0, cs>>>(
        logits_dev, vocab, pen_ids_dev, pen_counts_dev, n_pen, draft_ids_dev, n_draft, repetition_penalty);
    return check_launch("apply_repetition_penalty_batch", err);
}

bool verify_accept_stochastic_batch_ex(const int32_t* tk_ids_dev,
                                       const float* tk_vals_dev,
                                       uint32_t V,
                                       uint32_t eff_k,
                                       const int32_t* draft_ids_dev,
                                       const DraftPosDist* draft_dists_dev,
                                       bool has_stoch_draft,
                                       bool use_block_verify,
                                       float temperature,
                                       float top_p,
                                       uint64_t seed,
                                       int32_t base_pos,
                                       int32_t eos_id,
                                       int32_t eot_id,
                                       VerifyAcceptResult* out_res_dev,
                                       void* stream,
                                       std::string& err,
                                       TreeSpecDesc tree,
                                       float spec_relaxed_tau,
                                       float spec_relaxed_entropy,
                                       bool greedy_relaxed) {
    if (V == 0u || V > 16u || eff_k == 0u || eff_k > 64u) {
        err = "verify_accept_stochastic_batch requires 1 <= V <= 16 and 1 <= eff_k <= 64";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const bool dual_ema = dual_shaping_ema_enabled();
    const float shaped_top_p = (dual_ema && draft_shaping_enabled()) ? fminf(top_p, draft_shaping_top_p()) : top_p;
    verify_accept_stochastic_kernel<<<1u, 256u, 0, cs>>>(
        tk_ids_dev, tk_vals_dev, V, eff_k, draft_ids_dev, draft_dists_dev,
        has_stoch_draft, use_block_verify, temperature, top_p, seed, base_pos,
        eos_id, eot_id, out_res_dev, tree, spec_relaxed_tau, spec_relaxed_entropy, greedy_relaxed,
        dual_ema, shaped_top_p);
    return check_launch("verify_accept_stochastic_batch", err);
}

bool verify_accept_stochastic_batch(const int32_t* tk_ids_dev,
                                    const float* tk_vals_dev,
                                    uint32_t V,
                                    uint32_t eff_k,
                                    const int32_t* draft_ids_dev,
                                    const DraftPosDist* draft_dists_dev,
                                    bool has_stoch_draft,
                                    bool use_block_verify,
                                    float temperature,
                                    float top_p,
                                    uint64_t seed,
                                    int32_t base_pos,
                                    int32_t eos_id,
                                    int32_t eot_id,
                                    VerifyAcceptResult* out_res_dev,
                                    void* stream,
                                    std::string& err,
                                    TreeSpecDesc tree) {
    return verify_accept_stochastic_batch_ex(
        tk_ids_dev, tk_vals_dev, V, eff_k, draft_ids_dev, draft_dists_dev,
        has_stoch_draft, use_block_verify, temperature, top_p, seed, base_pos,
        eos_id, eot_id, out_res_dev, stream, err, tree, 0.0f, 1.2f, false);
}

bool test_philox_u01_gpu(uint64_t seed,
                         const uint32_t* pos_dev,
                         const uint32_t* purpose_dev,
                         uint32_t count,
                         float* out_u01_dev,
                         void* stream,
                         std::string& err) {
    if (count == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    test_philox_u01_kernel<<<(count + 255u) / 256u, 256u, 0, cs>>>(seed, pos_dev, purpose_dev, count, out_u01_dev);
    return check_launch("test_philox_u01_gpu", err);
}

bool quantize_f32_to_q8_16_interleaved(const float* x_dev,
                                       int8_t* q_even_dev,
                                       int8_t* q_odd_dev,
                                       int32_t* bias12_dev,
                                       float* scales_dev,
                                       uint32_t hidden,
                                       uint32_t batch,
                                       void* stream,
                                       std::string& err) {
    if (batch == 0u || hidden == 0u) return true;
    if ((hidden & 15u) != 0u) {
        err = "quantize_f32_to_q8_16_interleaved requires hidden % 16 == 0";
        return false;
    }
    const uint32_t ng = hidden >> 4;
    const dim3 grid((ng + 15u) / 16u, batch);
    quantize_f32_to_q8_16_interleaved_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        x_dev, q_even_dev, q_odd_dev, bias12_dev, scales_dev, hidden);
    return check_launch("quantize_f32_to_q8_16_interleaved", err);
}

bool set_verify_slot_ratio_capture(bool on, std::string& err) {
    const int v = on ? 1 : 0;
    const cudaError_t e = cudaMemcpyToSymbol(g_capture_slot_ratio, &v, sizeof(int));
    if (e != cudaSuccess) {
        err = std::string("set_verify_slot_ratio_capture: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

}  // namespace extensa::models::qwen4_moe::kernels
