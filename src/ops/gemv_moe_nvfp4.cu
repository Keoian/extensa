#include "gemv_common.cuh"
#include "extensa/core/env_once.hpp"

#include <algorithm>
#include <atomic>
#include <cfloat>

namespace extensa::ops {
using namespace detail;

namespace {

struct ExpertMetaSc6Pod {
    float gate_input_scale;
    float gate_weight_scale2;
    float up_input_scale;
    float up_weight_scale2;
    float down_input_scale;
    float down_weight_scale2;
    uint32_t scale_flags;
    uint32_t sc6_bases;  // gate_base | (up_base << 8) | (down_base << 16) | (0xC6u << 24)
};

inline bool is_sc6_scale_layout(uint32_t hidden_size,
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

__device__ __forceinline__ uint32_t sc6_unpack_3bytes_to_u32(uint32_t b0, uint32_t b1, uint32_t b2, uint32_t base_u8) {
    const uint32_t w24 = b0 | (b1 << 8) | (b2 << 16);
    const uint32_t p = (w24 & 0x3Fu)
                     | (((w24 >> 6) & 0x3Fu) << 8)
                     | (((w24 >> 12) & 0x3Fu) << 16)
                     | (((w24 >> 18) & 0x3Fu) << 24);
    return p + base_u8 * 0x01010101u;
}

__device__ __forceinline__ uint8_t sc6_load_1(const uint8_t* row_sc6, uint32_t g, uint32_t base_u8) {
    const uint32_t off = (g >> 2) * 3u;
    const uint32_t w24 = static_cast<uint32_t>(__ldg(row_sc6 + off))
                       | (static_cast<uint32_t>(__ldg(row_sc6 + off + 1u)) << 8)
                       | (static_cast<uint32_t>(__ldg(row_sc6 + off + 2u)) << 16);
    return static_cast<uint8_t>(((w24 >> ((g & 3u) * 6u)) & 0x3Fu) + base_u8);
}

__device__ __forceinline__ uint16_t sc6_load_pair(const uint8_t* row_sc6, uint32_t pair_idx, uint32_t base_u8) {
    const uint32_t off = (pair_idx >> 1) * 3u;
    uint32_t v12;
    if ((pair_idx & 1u) == 0u) {
        const uint32_t b0 = __ldg(row_sc6 + off);
        const uint32_t b1 = __ldg(row_sc6 + off + 1u);
        v12 = b0 | ((b1 & 0x0Fu) << 8);
    } else {
        const uint32_t b1 = __ldg(row_sc6 + off + 1u);
        const uint32_t b2 = __ldg(row_sc6 + off + 2u);
        v12 = (b1 >> 4) | (b2 << 4);
    }
    const uint32_t s0 = (v12 & 0x3Fu) + base_u8;
    const uint32_t s1 = ((v12 >> 6) & 0x3Fu) + base_u8;
    return static_cast<uint16_t>(s0 | (s1 << 8));
}

__device__ __forceinline__ uint32_t sc6_load_4_u32(const uint8_t* p3, uint32_t base_u8) {
    return sc6_unpack_3bytes_to_u32(__ldg(p3), __ldg(p3 + 1u), __ldg(p3 + 2u), base_u8);
}

__device__ __forceinline__ uint2 sc6_load_8_u2(const uint8_t* p6, uint32_t base_u8) {
    return make_uint2(sc6_load_4_u32(p6, base_u8), sc6_load_4_u32(p6 + 3u, base_u8));
}

// Grid: (ceil(inter_size / 8), topk), Block: (32, 8) = 256 threads (8 rows per block).
// Caches x[hidden_size] in shared memory ONCE per block, loads 16B (2 groups = 32 FP4 weights) via uint4!
template <bool HasSoftcap, bool Sc6 = false>
__global__ void nvfp4_gate_up_swiglu_kernel(const uint8_t* const* __restrict__ slot_ptrs,
                                            const float* __restrict__ x,
                                            float* __restrict__ inter,
                                            uint32_t hidden_size,
                                            uint32_t inter_size,
                                            uint64_t gate_data_off,
                                            uint64_t gate_scale_off,
                                            uint64_t up_data_off,
                                            uint64_t up_scale_off,
                                            uint64_t meta_off,
                                            float gate_softcap = 0.0f,
                                            float up_softcap = 0.0f) {
    extern __shared__ float s_x[];
    const uint32_t tid = threadIdx.y * 32u + threadIdx.x;
    const float4* x_g4 = reinterpret_cast<const float4*>(x);
    float4* x_s4 = reinterpret_cast<float4*>(s_x);
    const uint32_t n_f4 = hidden_size >> 2;
    for (uint32_t i = tid; i < n_f4; i += 256u) {
        x_s4[i] = x_g4[i];
    }
    __syncthreads();

    const uint32_t k_idx = blockIdx.y;
    const uint32_t row = blockIdx.x * 8u + threadIdx.y;
    if (row >= inter_size) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t row_data_bytes = hidden_size >> 1;

    const uint8_t* slot = slot_ptrs[k_idx];
    const uint8_t* g_data = slot + gate_data_off + static_cast<size_t>(row) * row_data_bytes;
    const uint8_t* g_scale = slot + gate_scale_off + static_cast<size_t>(row) * sc_stride;
    const uint8_t* u_data = slot + up_data_off + static_cast<size_t>(row) * row_data_bytes;
    const uint8_t* u_scale = slot + up_scale_off + static_cast<size_t>(row) * sc_stride;
    const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
    const uint32_t g_base = Sc6 ? (meta->sc6_bases & 0xFFu) : 0u;
    const uint32_t u_base = Sc6 ? ((meta->sc6_bases >> 8) & 0xFFu) : 0u;

    float g_acc = 0.0f;
    float u_acc = 0.0f;

    if ((num_groups & 1u) == 0 && (num_groups >= 64u)) {
        // Coalesced 16-byte (uint4 = 2 groups = 32 weights) vector loads!
        const uint4* g_v4 = reinterpret_cast<const uint4*>(g_data);
        const uint4* u_v4 = reinterpret_cast<const uint4*>(u_data);
        const uint16_t* g_s2 = reinterpret_cast<const uint16_t*>(g_scale);
        const uint16_t* u_s2 = reinterpret_cast<const uint16_t*>(u_scale);
        const uint32_t num_pairs = num_groups >> 1;
        for (uint32_t p = lane; p < num_pairs; p += 32u) {
            const uint4 gv = g_v4[p];
            const uint4 uv = u_v4[p];
            const uint16_t gs = Sc6 ? sc6_load_pair(g_scale, p, g_base) : g_s2[p];
            const uint16_t us = Sc6 ? sc6_load_pair(u_scale, p, u_base) : u_s2[p];
            const float4* xp0 = x_s4 + p * 8u;
            const float4* xp1 = xp0 + 4u;
            g_acc += nvfp4_group16_dot_hw(make_uint2(gv.x, gv.y), static_cast<uint8_t>(gs & 0xFFu), xp0);
            g_acc += nvfp4_group16_dot_hw(make_uint2(gv.z, gv.w), static_cast<uint8_t>(gs >> 8), xp1);
            u_acc += nvfp4_group16_dot_hw(make_uint2(uv.x, uv.y), static_cast<uint8_t>(us & 0xFFu), xp0);
            u_acc += nvfp4_group16_dot_hw(make_uint2(uv.z, uv.w), static_cast<uint8_t>(us >> 8), xp1);
        }
    } else {
        const uint2* g_v2 = reinterpret_cast<const uint2*>(g_data);
        const uint2* u_v2 = reinterpret_cast<const uint2*>(u_data);
        for (uint32_t g = lane; g < num_groups; g += 32u) {
            const float4* xg = x_s4 + g * 4u;
            const uint8_t gs = Sc6 ? sc6_load_1(g_scale, g, g_base) : g_scale[g];
            const uint8_t us = Sc6 ? sc6_load_1(u_scale, g, u_base) : u_scale[g];
            g_acc += nvfp4_group16_dot_hw(g_v2[g], gs, xg);
            u_acc += nvfp4_group16_dot_hw(u_v2[g], us, xg);
        }
    }

    g_acc = warp_sum(g_acc);
    u_acc = warp_sum(u_acc);
    if (lane == 0) {
        const float gv = g_acc * meta->gate_weight_scale2;
        const float uv = u_acc * meta->up_weight_scale2;
        if constexpr (HasSoftcap) {
            inter[static_cast<size_t>(k_idx) * inter_size + row] = gated_swiglu_act(gv, uv, gate_softcap, up_softcap);
        } else {
            const float silu_g = gv / (1.0f + expf(-gv));
            inter[static_cast<size_t>(k_idx) * inter_size + row] = silu_g * uv;
        }
    }
}

// Grid: (ceil(hidden_size / 8), 1), Block: (32, 8) = 256 threads (8 output rows per block).
// Caches ALL topk * inter_size floats in shared memory ONCE per block (16 KB for topk=8, inter=512)!
template <bool Sc6 = false>
__global__ void nvfp4_down_reduce_kernel(const uint8_t* const* __restrict__ slot_ptrs,
                                         const float* __restrict__ weights,
                                         const float* __restrict__ inter,
                                         float* __restrict__ out,
                                         uint32_t topk,
                                         uint32_t hidden_size,
                                         uint32_t inter_size,
                                         uint64_t down_data_off,
                                         uint64_t down_scale_off,
                                         uint64_t meta_off) {
    extern __shared__ float s_inter[];
    const uint32_t tid = threadIdx.y * 32u + threadIdx.x;
    const uint32_t total_f4 = (topk * inter_size) >> 2;
    const float4* in_f4 = reinterpret_cast<const float4*>(inter);
    float4* sh_f4 = reinterpret_cast<float4*>(s_inter);
    for (uint32_t i = tid; i < total_f4; i += 256u) {
        sh_f4[i] = in_f4[i];
    }
    __shared__ const uint8_t* s_ptrs[16];
    __shared__ float s_wscale[16];
    __shared__ uint32_t s_dbase[16];
    if (tid < topk) {
        const uint8_t* sp = slot_ptrs[tid];
        s_ptrs[tid] = sp;
        const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(sp + meta_off);
        s_wscale[tid] = meta->down_weight_scale2 * weights[tid];
        s_dbase[tid] = Sc6 ? ((meta->sc6_bases >> 16) & 0xFFu) : 0u;
    }
    __syncthreads();

    const uint32_t row = blockIdx.x * 8u + threadIdx.y;
    if (row >= hidden_size) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t num_groups = inter_size >> 4;  // 512 / 16 = 32 -> 1 group per lane!
    const uint32_t sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t row_data_bytes = inter_size >> 1;

    float total = 0.0f;
    for (uint32_t k_idx = 0; k_idx < topk; ++k_idx) {
        const uint8_t* slot = s_ptrs[k_idx];
        const uint2* d_v2 = reinterpret_cast<const uint2*>(slot + down_data_off + static_cast<size_t>(row) * row_data_bytes);
        const uint8_t* d_scale = slot + down_scale_off + static_cast<size_t>(row) * sc_stride;
        const float4* h4 = sh_f4 + (static_cast<size_t>(k_idx) * inter_size >> 2);
        const uint32_t d_base = Sc6 ? s_dbase[k_idx] : 0u;

        float acc = 0.0f;
        for (uint32_t g = lane; g < num_groups; g += 32u) {
            const uint8_t ds = Sc6 ? sc6_load_1(d_scale, g, d_base) : d_scale[g];
            acc += nvfp4_group16_dot_hw(d_v2[g], ds, h4 + g * 4u);
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            total = fmaf(acc, s_wscale[k_idx], total);
        }
    }
    if (lane == 0) {
        out[row] = total;
    }
}

// =============================================================================
// qwengine 2.0 Blackwell sm_120a 8-CTA/SM Streaming NVFP4 MoE Decode +
// Bank-Conflict-Free part[4][32] & 4-Way Warp-Parallel ybuf Combine +
// Native cvt.rn.bf16x2.e4m3x2 / cvt.rn.f16x2.e2m1x2 + Top-8-Before-Softmax Router
// =============================================================================

template <bool StreamHints>
__device__ __forceinline__ uint4 stream8_ld_w_v4(const void* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(CUDART_VERSION) && CUDART_VERSION >= 13040
    if constexpr (StreamHints) {
        uint4 v;
        asm volatile("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(p), "l"(static_cast<unsigned long long>(pol)));
        return v;
    }
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    (void) pol;
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
#else
    (void) pol;
    return *reinterpret_cast<const uint4*>(p);
#endif
}

__device__ __forceinline__ uint16_t stream8_ld_scale2(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint16_t v;
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
#else
    return *reinterpret_cast<const uint16_t*>(p);
#endif
}

__device__ __forceinline__ const uint8_t* stream8_ld_coherent_ptr(const uint8_t* const* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    unsigned long long v;
    asm volatile("ld.global.u64 %0, [%1];" : "=l"(v) : "l"(p));
    return reinterpret_cast<const uint8_t*>(v);
#else
    return *p;
#endif
}

// Cooperative 4-lane PAIRED SC6 scale unpack for stream8 (packs both tensors' 16-bit loads into one 32-bit word:
// 2 __shfl_sync TOTAL instead of 4, AND allows all 4 global loads to issue back-to-back before any shuffle stall!).
__device__ __forceinline__ void sc6_stream8_unpack_dual_pairs(uint16_t raw_a,
                                                              uint16_t raw_b,
                                                              uint32_t g,
                                                              uint32_t t,
                                                              uint32_t base_a,
                                                              uint32_t base_b,
                                                              uint16_t& out_a,
                                                              uint16_t& out_b) {
    const uint32_t packed = static_cast<uint32_t>(raw_a) | (static_cast<uint32_t>(raw_b) << 16);
    const uint32_t base_lane = g << 2;
    const uint32_t p0 = __shfl_sync(0xffffffffu, packed, base_lane | (t >> 1));
    const uint32_t p1 = __shfl_sync(0xffffffffu, packed, base_lane | ((t >> 1) + 1u));
    const uint32_t sh = ((t & 1u) ? 12u : 0u) + ((t >> 1) ? 8u : 0u);
    const uint32_t va = ((p0 & 0xFFFFu) | ((p1 & 0xFFFFu) << 16)) >> sh;
    const uint32_t vb = ((p0 >> 16) | (p1 & 0xFFFF0000u)) >> sh;
    out_a = static_cast<uint16_t>(((va & 0x3Fu) + base_a) | ((((va >> 6) & 0x3Fu) + base_a) << 8));
    out_b = static_cast<uint16_t>(((vb & 0x3Fu) + base_b) | ((((vb >> 6) & 0x3Fu) + base_b) << 8));
}

// Native Blackwell sm_120a E4M3x2 -> BF16x2 conversion (qwengine 2.0 commit 8f50fa4).
[[maybe_unused]] __device__ __forceinline__ uint32_t stream8_e4m3x2_to_bf16x2_u32(uint16_t pair) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t out;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(pair));
    return out;
#else
    const __half2 h2 = __half2(fp8x2_e4m3_to_halfraw2(pair));
    const float2 f2 = __half22float2(h2);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x, f2.y);
    return *reinterpret_cast<const uint32_t*>(&b2);
#endif
}

// Decode 1x32-bit NVFP4 word (8 E2M1 weights -> 4 packed FP16x2 registers).
// On Blackwell (>= sm_100), uses a single mov.b32 unpack + 4 hardware cvt.rn.f16x2.e2m1x2 instructions.
__device__ __forceinline__ void stream8_f16x2_from_e2m1x4(uint32_t w, uint32_t (&o)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && EXTENSA_HAVE_CUDA_FP4
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}"
        : "=r"(o[0]), "=r"(o[1]), "=r"(o[2]), "=r"(o[3])
        : "r"(w));
#else
    const __half2_raw h0 = fp4x2_e2m1_to_halfraw2(static_cast<uint8_t>(w & 0xFFu));
    const __half2_raw h1 = fp4x2_e2m1_to_halfraw2(static_cast<uint8_t>((w >> 8) & 0xFFu));
    const __half2_raw h2 = fp4x2_e2m1_to_halfraw2(static_cast<uint8_t>((w >> 16) & 0xFFu));
    const __half2_raw h3 = fp4x2_e2m1_to_halfraw2(static_cast<uint8_t>(w >> 24));
    o[0] = *reinterpret_cast<const uint32_t*>(&h0);
    o[1] = *reinterpret_cast<const uint32_t*>(&h1);
    o[2] = *reinterpret_cast<const uint32_t*>(&h2);
    o[3] = *reinterpret_cast<const uint32_t*>(&h3);
#endif
}

// Stream one 32-bit NVFP4 word (8 weights = 2 MMAs) at a time for a 128-K chunk (32 weights/lane).
// Keeps only 8 decoded FP16x2 registers live (down from 32), enabling 8 CTAs/SM on sm_120a!
template <bool PdlV2>
__device__ __forceinline__ void stream8_mma_chunk128(
    float (&d)[4],
    const uint4& q0, uint16_t s0_pair,
    const uint4& q1, uint16_t s1_pair,
    const uint16_t* x_ptr) {
    const __half2 s0_h2 = __half2(fp8x2_e4m3_to_halfraw2(s0_pair));
    const __half2 s1_h2 = __half2(fp8x2_e4m3_to_halfraw2(s1_pair));
    const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w};
    const uint32_t w1[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t a[4], b[4];
        stream8_f16x2_from_e2m1x4(w0[w], a);
        stream8_f16x2_from_e2m1x4(w1[w], b);
        const __half2 sc0 = (w < 2) ? __low2half2(s0_h2) : __high2half2(s0_h2);
        const __half2 sc1 = (w < 2) ? __low2half2(s1_h2) : __high2half2(s1_h2);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const __half2 ca = __hmul2(*reinterpret_cast<const __half2*>(&a[k]), sc0);
            const __half2 cb = __hmul2(*reinterpret_cast<const __half2*>(&b[k]), sc1);
            a[k] = *reinterpret_cast<const uint32_t*>(&ca);
            b[k] = *reinterpret_cast<const uint32_t*>(&cb);
        }
        uint4 xv = make_uint4(0u, 0u, 0u, 0u);
        if (x_ptr != nullptr) {
            xv = PdlV2 ? ld_coherent_u4(x_ptr + w * 8u) : *reinterpret_cast<const uint4*>(x_ptr + w * 8u);
        }
        mma_m16n8k16_f16(d, a[0], b[0], a[1], b[1], xv.x, xv.y);
        mma_m16n8k16_f16(d, a[2], b[2], a[3], b[3], xv.z, xv.w);
    }
}

// 8-CTA/SM Streaming NVFP4 Grouped Gate+Up+SwiGLU Decode Kernel (batch <= 8, hidden_size % 128 == 0):
// - Grid: (ceil(inter_size / 8), num_unique), Block: 128 (4 warps splitting K across 128-col chunks).
// - MMA rows 0..7 = Gate[tile*8..+7], MMA rows 8..15 = Up[tile*8..+7]: zero cross-warp up exchange!
// - Single 64-bit `slot` + 32-bit offsets keeps BOTH PdlV2=1 and Sc6=1 at <= 64 regs & 0 stack spills (8 CTAs/SM)!
// - Bank-conflict-free s_red[4][4][32] warp reduction + L2::evict_first + Blackwell PDL v2 + SC6 6-bit scales!
template <bool HasSoftcap, bool StreamHints, bool PdlV2, bool Sc6 = false>
__global__ void __launch_bounds__(128, 8)
nvfp4_grouped_gate_up_stream8_kernel(const uint8_t* const* __restrict__ unique_slots,
                                     const uint32_t* __restrict__ unique_off,
                                     const uint32_t* __restrict__ unique_cnt,
                                     const uint32_t* __restrict__ pair_tok,
                                     const uint16_t* __restrict__ x_f16,
                                     uint16_t* __restrict__ inter_f16,
                                     uint32_t hidden_size,
                                     uint32_t inter_size,
                                     uint64_t gate_data_off,
                                     uint64_t gate_scale_off,
                                     uint64_t up_data_off,
                                     uint64_t up_scale_off,
                                     uint64_t meta_off,
                                     const uint32_t* __restrict__ num_unique_dev = nullptr,
                                     float gate_softcap = 0.0f,
                                     float up_softcap = 0.0f) {
    const uint64_t pol = stream_evict_policy<StreamHints>();
    if constexpr (PdlV2) {
        ::extensa::pdl_wait();
        asm volatile("" ::: "memory");
    }

    const uint32_t u_idx = blockIdx.y;
    if (num_unique_dev) {
        if (u_idx >= (PdlV2 ? ld_coherent_u32(num_unique_dev) : *num_unique_dev)) {
            if constexpr (PdlV2) ::extensa::pdl_trigger();
            return;
        }
    }
    const uint32_t off = PdlV2 ? ld_coherent_u32(unique_off + u_idx) : unique_off[u_idx];
    const uint32_t cnt = PdlV2 ? ld_coherent_u32(unique_cnt + u_idx) : unique_cnt[u_idx];
    if (cnt == 0u) {
        if constexpr (PdlV2) ::extensa::pdl_trigger();
        return;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;

    const uint32_t row = blockIdx.x * 8u + g;
    const bool row_ok = (row < inter_size);
    const uint32_t row_s = row_ok ? row : (inter_size - 1u);

    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t row_scale_bytes = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t row_data_off = row_s * (hidden_size >> 1);
    const uint32_t row_scale_off = row_s * row_scale_bytes;
    const uint32_t n_kchunks = hidden_size >> 7;  // K / 128

    const uint8_t* slot = PdlV2 ? stream8_ld_coherent_ptr(unique_slots + u_idx) : unique_slots[u_idx];

    __shared__ uint32_t s_tok[8];
    __shared__ float s_red[4][4][32];
    __shared__ float s_sc2[2];
    __shared__ uint32_t s_sc6_bases;
    if (tid == 0u) {
        const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
        s_sc2[0] = meta->gate_weight_scale2;
        s_sc2[1] = meta->up_weight_scale2;
        if constexpr (Sc6) s_sc6_bases = meta->sc6_bases;
    }

    for (uint32_t t0 = 0u; t0 < cnt; t0 += 8u) {
        const uint32_t tc = (cnt - t0 < 8u) ? (cnt - t0) : 8u;
        if (tid < tc) s_tok[tid] = PdlV2 ? ld_coherent_u32(pair_tok + off + t0 + tid) : pair_tok[off + t0 + tid];
        __syncthreads();

        const uint16_t* x_g = (g < tc) ? (x_f16 + static_cast<size_t>(s_tok[g]) * hidden_size) : nullptr;
        const uint32_t bases = Sc6 ? s_sc6_bases : 0u;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll 1
        for (uint32_t kc = warp; kc < n_kchunks; kc += 4u) {
            const uint32_t c = (kc << 2) + t;  // 32-element block index
            const uint32_t w_off = row_data_off + (c << 4);
            const uint32_t sc_off = row_scale_off + (Sc6 ? (kc * 6u + ((t < 3u) ? (t << 1) : 4u)) : (c << 1));
            const uint4 qg = stream8_ld_w_v4<StreamHints>(slot + (static_cast<uint32_t>(gate_data_off) + w_off), pol);
            const uint4 qu = stream8_ld_w_v4<StreamHints>(slot + (static_cast<uint32_t>(up_data_off) + w_off), pol);
            uint16_t sg = stream8_ld_scale2(slot + (static_cast<uint32_t>(gate_scale_off) + sc_off));
            uint16_t su = stream8_ld_scale2(slot + (static_cast<uint32_t>(up_scale_off) + sc_off));
            if constexpr (Sc6) {
                sc6_stream8_unpack_dual_pairs(sg, su, g, t, bases & 0xFFu, (bases >> 8) & 0xFFu, sg, su);
            }
            const uint16_t* xp = x_g ? (x_g + (c << 5)) : nullptr;
            stream8_mma_chunk128<PdlV2>(d, qg, sg, qu, su, xp);
        }

#pragma unroll
        for (uint32_t v = 0u; v < 4u; ++v) {
            s_red[warp][v][lane] = d[v];
        }
        __syncthreads();

        if (warp == 0u && row_ok) {
            const float g_sc2 = s_sc2[0];
            const float u_sc2 = s_sc2[1];
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (uint32_t ww = 0u; ww < 4u; ++ww) {
#pragma unroll
                for (uint32_t v = 0u; v < 4u; ++v) {
                    s[v] += s_red[ww][v][lane];
                }
            }
            const uint32_t col0 = 2u * t;
            const uint32_t col1 = col0 + 1u;
            auto sw_f16 = [&](float gv, float uv) -> uint16_t {
                if constexpr (HasSoftcap) {
                    return f32_to_f16_clamped(gated_swiglu_act(gv, uv, gate_softcap, up_softcap));
                } else {
                    return f32_to_f16_clamped((gv / (1.0f + expf(-gv))) * uv);
                }
            };
            if (col0 < tc) {
                inter_f16[static_cast<size_t>(off + t0 + col0) * inter_size + row] =
                    sw_f16(s[0] * g_sc2, s[2] * u_sc2);
            }
            if (col1 < tc) {
                inter_f16[static_cast<size_t>(off + t0 + col1) * inter_size + row] =
                    sw_f16(s[1] * g_sc2, s[3] * u_sc2);
            }
        }
        if (t0 + 8u < cnt) __syncthreads();
    }
    if constexpr (PdlV2) ::extensa::pdl_trigger();
}

// Bank-Conflict-Free part[2][kDownWarps][4][32] + Wave-Aligned DownPar={1,2,4} NVFP4 Down Decode Kernel:
// - Grid: (ceil(hidden_size / 16)), Block: 4 * DownPar * 32 (4 K-groups x DownPar experts in flight).
// - DownPar=1 (EXTENSA_MOE_S8_WAVE_ALIGN=1): 128 thr @ 8 CTAs/SM -> 128 CTAs fit in 1 wave on 26 SMs (0 wave tail!),
//   100% warp utilization for any U, 4x cheaper __syncthreads()!
// - ZERO global atomicAdd contention, ZERO cudaMemsetAsync when ZeroOut == true, L2::evict_first, PDL v2, SC6!
template <bool ZeroOut, uint32_t DownPar = 4u, bool StreamHints = true, bool PdlV2 = true, bool Sc6 = false>
__global__ void __launch_bounds__(4u * DownPar * 32u, (DownPar == 1u) ? 8 : ((DownPar == 2u) ? 4 : 2))
nvfp4_grouped_down_stream8_kernel(const uint8_t* const* __restrict__ unique_slots,
                                  const uint32_t* __restrict__ unique_off,
                                  const uint32_t* __restrict__ unique_cnt,
                                  uint32_t max_unique,
                                  const uint32_t* __restrict__ pair_tok,
                                  const float* __restrict__ pair_w,
                                  const uint16_t* __restrict__ inter_f16,
                                  float* __restrict__ out,
                                  uint32_t batch,
                                  uint32_t hidden_size,
                                  uint32_t inter_size,
                                  uint64_t down_data_off,
                                  uint64_t down_scale_off,
                                  uint64_t meta_off,
                                  const uint32_t* __restrict__ num_unique_dev = nullptr) {
    constexpr uint32_t kDownGroups = 4u;
    constexpr uint32_t kDownWarps = kDownGroups * DownPar;
    constexpr uint32_t kThreads = kDownWarps * 32u;
    constexpr uint32_t kMaxM = 8u;
    constexpr uint32_t kTile = 16u;
    constexpr uint32_t kYbufStride = kTile + 2u;  // 18 floats -> 0 bank conflicts on epilogue reads
    constexpr uint32_t kMaxCachedU = 64u;

    __shared__ float s_part[2][kDownWarps][4][32];
    __shared__ float s_ybuf[DownPar][kMaxM][kYbufStride];
    __shared__ const uint8_t* s_slot[kMaxCachedU];
    __shared__ uint32_t s_off[kMaxCachedU];
    __shared__ uint32_t s_cnt[kMaxCachedU];
    __shared__ float s_sc2[kMaxCachedU];
    __shared__ uint8_t s_dbase[kMaxCachedU];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint32_t tile = blockIdx.x;
    const uint64_t pol = stream_evict_policy<StreamHints>();

    // Zero-init s_ybuf BEFORE pdl_wait() so SMEM init overlaps with gate_up_stream8 epilogue!
    constexpr uint32_t kYbufElems = DownPar * kMaxM * kYbufStride;
    float* ybuf_flat = &s_ybuf[0][0][0];
    for (uint32_t i = tid; i < kYbufElems; i += kThreads) {
        ybuf_flat[i] = 0.0f;
    }

    if constexpr (PdlV2) {
        ::extensa::pdl_wait();
        asm volatile("" ::: "memory");
    }

    uint32_t U = num_unique_dev ? (PdlV2 ? ld_coherent_u32(num_unique_dev) : *num_unique_dev) : max_unique;
    if (U > max_unique) U = max_unique;

    // Preload all unique expert headers into SMEM once (up to 64 unique experts for batch <= 8, topk = 8).
    if (tid < U && tid < kMaxCachedU) {
        const uint8_t* sl = PdlV2 ? stream8_ld_coherent_ptr(unique_slots + tid) : unique_slots[tid];
        s_slot[tid] = sl;
        s_off[tid] = PdlV2 ? ld_coherent_u32(unique_off + tid) : unique_off[tid];
        s_cnt[tid] = PdlV2 ? ld_coherent_u32(unique_cnt + tid) : unique_cnt[tid];
        const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(sl + meta_off);
        s_sc2[tid] = meta->down_weight_scale2;
        if constexpr (Sc6) s_dbase[tid] = static_cast<uint8_t>((meta->sc6_bases >> 16) & 0xFFu);
    }
    __syncthreads();

    const uint32_t p = (DownPar == 1u) ? 0u : (warp / kDownGroups);
    const uint32_t j_warp = warp & (kDownGroups - 1u);
    const uint32_t r0 = tile * kTile + g;
    const uint32_t r1 = r0 + 8u;
    const uint32_t r0_s = (r0 < hidden_size) ? r0 : (hidden_size - 1u);
    const uint32_t r1_s = (r1 < hidden_size) ? r1 : (hidden_size - 1u);
    const uint32_t num_groups = inter_size >> 4;
    const uint32_t row_scale_bytes = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t r0_data_off = r0_s * (inter_size >> 1);
    const uint32_t r1_data_off = r1_s * (inter_size >> 1);
    const uint32_t r0_scale_off = r0_s * row_scale_bytes;
    const uint32_t r1_scale_off = r1_s * row_scale_bytes;

    uint32_t stage = 0u;
#pragma unroll 1
    for (uint32_t base = 0u; base < U; base += DownPar) {
        const uint32_t st = stage;
        const uint32_t u = base + p;
        const uint32_t cnt = (u < U) ? ((u < kMaxCachedU) ? s_cnt[u] : (PdlV2 ? ld_coherent_u32(unique_cnt + u) : unique_cnt[u])) : 0u;
        const uint32_t off = (cnt > 0u) ? ((u < kMaxCachedU) ? s_off[u] : (PdlV2 ? ld_coherent_u32(unique_off + u) : unique_off[u])) : 0u;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (cnt > 0u) {
            const uint8_t* slot = (u < kMaxCachedU) ? s_slot[u] : (PdlV2 ? stream8_ld_coherent_ptr(unique_slots + u) : unique_slots[u]);
            const uint8_t* dw_base = slot + down_data_off;
            const uint8_t* ds_base = slot + down_scale_off;
            const uint32_t d_base = Sc6 ? ((u < kMaxCachedU)
                                               ? static_cast<uint32_t>(s_dbase[u])
                                               : ((reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off)->sc6_bases >> 16) & 0xFFu))
                                        : 0u;
            const uint16_t* x_g = (g < cnt) ? (inter_f16 + static_cast<size_t>(off + g) * inter_size) : nullptr;
            const uint32_t n_kchunks = inter_size >> 7;
#pragma unroll 1
            for (uint32_t kc = j_warp; kc < n_kchunks; kc += kDownGroups) {
                const uint32_t c = (kc << 2) + t;
                const uint32_t c16 = c << 4;
                const uint32_t sc_step = Sc6 ? (kc * 6u + ((t < 3u) ? (t << 1) : 4u)) : (c << 1);
                const uint4 q0 = stream8_ld_w_v4<StreamHints>(dw_base + (r0_data_off + c16), pol);
                const uint4 q1 = stream8_ld_w_v4<StreamHints>(dw_base + (r1_data_off + c16), pol);
                uint16_t sc0 = stream8_ld_scale2(ds_base + (r0_scale_off + sc_step));
                uint16_t sc1 = stream8_ld_scale2(ds_base + (r1_scale_off + sc_step));
                if constexpr (Sc6) {
                    sc6_stream8_unpack_dual_pairs(sc0, sc1, g, t, d_base, d_base, sc0, sc1);
                }
                const uint16_t* xp = x_g ? (x_g + (c << 5)) : nullptr;
                stream8_mma_chunk128<PdlV2>(d, q0, sc0, q1, sc1, xp);
            }
        }

#pragma unroll
        for (uint32_t v = 0u; v < 4u; ++v) {
            s_part[st][warp][v][lane] = d[v];
        }
        __syncthreads();

        if (cnt > 0u) {
            const uint32_t col = 2u * t + (j_warp & 1u);
            if (col < cnt && col < kMaxM) {
                float sum = 0.0f;
#pragma unroll
                for (uint32_t grp = 0u; grp < kDownGroups; ++grp) {
                    sum += s_part[st][p * kDownGroups + grp][j_warp][lane];
                }
                const uint32_t tok = PdlV2 ? ld_coherent_u32(pair_tok + off + col) : pair_tok[off + col];
                const float sc2 = (u < kMaxCachedU)
                    ? s_sc2[u]
                    : reinterpret_cast<const ExpertMetaSc6Pod*>((PdlV2 ? stream8_ld_coherent_ptr(unique_slots + u) : unique_slots[u]) + meta_off)->down_weight_scale2;
                const float w_eff = (PdlV2 ? ld_coherent_f32(pair_w + off + col) : pair_w[off + col]) * sc2;
                const uint32_t ch = g + ((j_warp >> 1) << 3);
                if (tok < batch) {
                    s_ybuf[p][tok][ch] = fmaf(sum, w_eff, s_ybuf[p][tok][ch]);
                }
            }
        }
        stage ^= 1u;
    }
    if constexpr (PdlV2) ::extensa::pdl_trigger();
    __syncthreads();

    for (uint32_t idx = tid; idx < kTile * batch; idx += kThreads) {
        const uint32_t r = idx & (kTile - 1u);
        const uint32_t n = idx >> 4;
        const uint32_t row = tile * kTile + r;
        if (row < hidden_size) {
            float acc = 0.0f;
#pragma unroll
            for (uint32_t pp = 0u; pp < DownPar; ++pp) {
                acc += s_ybuf[pp][n][r];
            }
            const size_t dst_idx = static_cast<size_t>(n) * hidden_size + row;
            if constexpr (ZeroOut) {
                out[dst_idx] = acc;
            } else {
                out[dst_idx] += acc;
            }
        }
    }
}

// qwengine 2.0 commit f7fd539: Select top-8 raw logits BEFORE softmax (256 -> 8 expf calls!).
// Softmax is strictly monotone and top-8 weights are renormalized, so the full-256 denominator cancels
// identically while preserving exact tie-breaking (lower expert id wins via q6_lmhead_order_key).
__global__ void __launch_bounds__(32)
moe_router_top8_first_kernel(const float* __restrict__ logits,
                             int32_t* __restrict__ ids,
                             float* __restrict__ weights,
                             uint32_t batch) {
    const uint32_t t = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (t >= batch) return;
    const float* row = logits + static_cast<size_t>(t) * 256u;

    uint64_t keys[8];
    uint64_t my_best = 0ull;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint64_t key = q6_lmhead_order_key(row[lane + i * 32u], lane + i * 32u);
        keys[i] = key;
        if (key > my_best) my_best = key;
    }

    int32_t my_sel_e = 0;
    float my_sel_v = 0.0f;
    float vmax = 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        uint64_t win = my_best;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint64_t other = __shfl_xor_sync(0xffffffffu, win, off);
            if (other > win) win = other;
        }
        if (k == 0u) vmax = q6_lmhead_key_to_f32(win);
        if (lane == k) {
            my_sel_e = q6_lmhead_key_to_id(win);
            my_sel_v = q6_lmhead_key_to_f32(win);
        }
        if (my_best == win) {
            uint64_t next = 0ull;
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                if (keys[i] == win) {
                    keys[i] = 0ull;
                } else if (keys[i] > next) {
                    next = keys[i];
                }
            }
            my_best = next;
        }
    }

    if (lane < 8u) {
        const float w_raw = expf(my_sel_v - vmax);
        float wsum = w_raw;
        wsum += __shfl_xor_sync(0xffu, wsum, 4);
        wsum += __shfl_xor_sync(0xffu, wsum, 2);
        wsum += __shfl_xor_sync(0xffu, wsum, 1);
        const float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
        ids[static_cast<size_t>(t) * 8u + lane] = my_sel_e;
        weights[static_cast<size_t>(t) * 8u + lane] = w_raw * inv_w;
    }
}

__global__ void __launch_bounds__(32)
moe_router_softmax_first_kernel(const float* __restrict__ logits,
                                int32_t* __restrict__ ids,
                                float* __restrict__ weights,
                                uint32_t batch) {
    const uint32_t t = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (t >= batch) return;
    const float* row = logits + static_cast<size_t>(t) * 256u;

    float vals[8];
    float mx = -FLT_MAX;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        vals[i] = row[lane + i * 32u];
        mx = fmaxf(mx, vals[i]);
    }
    mx = warp_max(mx);

    float sum = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        vals[i] = expf(vals[i] - mx);
        sum += vals[i];
    }
    const float inv_sum = 1.0f / warp_sum(sum);

    uint64_t keys[8];
    uint64_t my_best = 0ull;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        vals[i] *= inv_sum;
        keys[i] = q6_lmhead_order_key(vals[i], lane + i * 32u);
        if (keys[i] > my_best) my_best = keys[i];
    }

    int32_t my_sel_e = 0;
    float my_sel_w = 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        uint64_t win = my_best;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint64_t other = __shfl_xor_sync(0xffffffffu, win, off);
            if (other > win) win = other;
        }
        if (lane == k) {
            my_sel_e = q6_lmhead_key_to_id(win);
            my_sel_w = q6_lmhead_key_to_f32(win);
        }
        if (my_best == win) {
            uint64_t next = 0ull;
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                if (keys[i] == win) {
                    keys[i] = 0ull;
                } else if (keys[i] > next) {
                    next = keys[i];
                }
            }
            my_best = next;
        }
    }

    if (lane < 8u) {
        float wsum = my_sel_w;
        wsum += __shfl_xor_sync(0xffu, wsum, 4);
        wsum += __shfl_xor_sync(0xffu, wsum, 2);
        wsum += __shfl_xor_sync(0xffu, wsum, 1);
        const float inv_w = (wsum > 6.103515625e-5f) ? (1.0f / wsum) : (1.0f / 6.103515625e-5f);
        ids[static_cast<size_t>(t) * 8u + lane] = my_sel_e;
        weights[static_cast<size_t>(t) * 8u + lane] = my_sel_w * inv_w;
    }
}

// Hardware FP8-E4M3x2 -> packed FP16x2 (sm_89+ / sm_120a) or branchless SWAR unpack (sm_86) for mma.sync.m16n8k16.f16.

template <bool HasSoftcap, bool Sc6 = false>
__global__ void __launch_bounds__(128)
nvfp4_grouped_gate_up_f16_tc_kernel(const uint8_t* const* __restrict__ unique_slots,
                                    const uint32_t* __restrict__ unique_off,
                                    const uint32_t* __restrict__ unique_cnt,
                                    const uint32_t* __restrict__ pair_tok,
                                    const uint16_t* __restrict__ x_f16,
                                    uint16_t* __restrict__ inter_f16,
                                    uint32_t hidden_size,
                                    uint32_t inter_size,
                                    uint64_t gate_data_off,
                                    uint64_t gate_scale_off,
                                    uint64_t up_data_off,
                                    uint64_t up_scale_off,
                                    uint64_t meta_off,
                                    const uint32_t* __restrict__ num_unique_dev = nullptr,
                                    float gate_softcap = 0.0f,
                                    float up_softcap = 0.0f) {
    const uint32_t u_idx = blockIdx.y;
    if (num_unique_dev && u_idx >= *num_unique_dev) return;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const bool is_up = (warp >= 2u);
    const uint32_t sub_w = warp & 1u;
    const uint32_t row_base = blockIdx.x * 32u + sub_w * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < inter_size);
    const bool r1_ok = (r1 < inter_size);
    const uint32_t r0_s = r0_ok ? r0 : (inter_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (inter_size - 1u);

    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t row_data_bytes = hidden_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
    const float sc2 = is_up ? meta->up_weight_scale2 : meta->gate_weight_scale2;
    const uint32_t sc_base = Sc6 ? (is_up ? ((meta->sc6_bases >> 8) & 0xFFu) : (meta->sc6_bases & 0xFFu)) : 0u;
    const uint64_t d_off = is_up ? up_data_off : gate_data_off;
    const uint64_t s_off = is_up ? up_scale_off : gate_scale_off;

    const uint8_t* w_r0 = slot + d_off + static_cast<size_t>(r0_s) * row_data_bytes;
    const uint8_t* s_r0 = slot + s_off + static_cast<size_t>(r0_s) * sc_stride;
    const uint8_t* w_r1 = slot + d_off + static_cast<size_t>(r1_s) * row_data_bytes;
    const uint8_t* s_r1 = slot + s_off + static_cast<size_t>(r1_s) * sc_stride;

    __shared__ uint32_t s_tok[8];
    __shared__ float s_up_out[32][8];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 8u) {
        const uint32_t tc = (cnt - t0 < 8u) ? (cnt - t0) : 8u;
        if (tid < tc) s_tok[tid] = pair_tok[off + t0 + tid];
        __syncthreads();

        const uint16_t* x_g = (g < tc) ? (x_f16 + static_cast<size_t>(s_tok[g]) * hidden_size) : nullptr;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t sc0_pack = 0u, sc1_pack = 0u;
        for (uint32_t k0 = 0; k0 < hidden_size; k0 += 64u) {
            const uint32_t sub = (k0 >> 6) & 3u;
            if (sub == 0u) {
                const uint32_t gbase = k0 >> 4;
                const bool in_bounds = (gbase + c * 4u + 4u <= num_groups);
                if constexpr (Sc6) {
                    const uint32_t boff = ((gbase >> 2) + c) * 3u;
                    sc0_pack = in_bounds ? sc6_load_4_u32(s_r0 + boff, sc_base) : 0u;
                    sc1_pack = in_bounds ? sc6_load_4_u32(s_r1 + boff, sc_base) : 0u;
                } else {
                    sc0_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r0 + gbase)[c] : 0u;
                    sc1_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r1 + gbase)[c] : 0u;
                }
            }
            const uint32_t src_lane = (g << 2) | sub;
            const uint32_t s0_word = __shfl_sync(0xffffffffu, sc0_pack, src_lane);
            const uint32_t s1_word = __shfl_sync(0xffffffffu, sc1_pack, src_lane);
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu))));

            const uint32_t grp = (k0 >> 4) + c;
            const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];

            uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
            if (x_g) {
                const uint4* xp = reinterpret_cast<const uint4*>(x_g + k0 + c * 16u);
                xv0 = xp[0];
                xv1 = xp[1];
            }

            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
                xv0.x, xv0.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
                xv0.z, xv0.w);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
                xv1.x, xv1.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
                xv1.z, xv1.w);
        }

        const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
        const uint32_t lr0 = sub_w * 16u + g, lr1 = lr0 + 8u;
        if (is_up) {
            s_up_out[lr0][col0] = d[0] * sc2;
            s_up_out[lr0][col1] = d[1] * sc2;
            s_up_out[lr1][col0] = d[2] * sc2;
            s_up_out[lr1][col1] = d[3] * sc2;
        }
        __syncthreads();
        if (!is_up) {
            auto sw_f16 = [&](float gv, float uv) -> uint16_t {
                if constexpr (HasSoftcap) {
                    return f32_to_f16_clamped(gated_swiglu_act(gv, uv, gate_softcap, up_softcap));
                } else {
                    return f32_to_f16_clamped((gv / (1.0f + expf(-gv))) * uv);
                }
            };
            if (r0_ok) {
                if (col0 < tc) inter_f16[static_cast<size_t>(off + t0 + col0) * inter_size + r0] = sw_f16(d[0] * sc2, s_up_out[lr0][col0]);
                if (col1 < tc) inter_f16[static_cast<size_t>(off + t0 + col1) * inter_size + r0] = sw_f16(d[1] * sc2, s_up_out[lr0][col1]);
            }
            if (r1_ok) {
                if (col0 < tc) inter_f16[static_cast<size_t>(off + t0 + col0) * inter_size + r1] = sw_f16(d[2] * sc2, s_up_out[lr1][col0]);
                if (col1 < tc) inter_f16[static_cast<size_t>(off + t0 + col1) * inter_size + r1] = sw_f16(d[3] * sc2, s_up_out[lr1][col1]);
            }
        }
        if (t0 + 8u < cnt) __syncthreads();
    }
}

// Zero-barrier Direct-FP16 Grouped NVFP4 Down + Atomic Accumulate kernel (321 GB/s on GDDR7!).
template <bool Sc6 = false>
__global__ void __launch_bounds__(128)
nvfp4_grouped_down_accum_f16_tc_kernel(const uint8_t* const* __restrict__ unique_slots,
                                       const uint32_t* __restrict__ unique_off,
                                       const uint32_t* __restrict__ unique_cnt,
                                       const uint32_t* __restrict__ pair_tok,
                                       const float* __restrict__ pair_w,
                                       const uint16_t* __restrict__ inter_f16,
                                       float* __restrict__ out,
                                       uint32_t hidden_size,
                                       uint32_t inter_size,
                                       uint64_t down_data_off,
                                       uint64_t down_scale_off,
                                       uint64_t meta_off,
                                       const uint32_t* __restrict__ num_unique_dev = nullptr) {
    const uint32_t u_idx = blockIdx.y;
    if (num_unique_dev && u_idx >= *num_unique_dev) return;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t row_base = (blockIdx.x * 4u + warp) * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < hidden_size);
    const bool r1_ok = (r1 < hidden_size);
    const uint32_t r0_s = r0_ok ? r0 : (hidden_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (hidden_size - 1u);

    const uint32_t num_groups = inter_size >> 4;
    const uint32_t sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t row_data_bytes = inter_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
    const float d_sc2 = meta->down_weight_scale2;
    const uint32_t sc_base = Sc6 ? ((meta->sc6_bases >> 16) & 0xFFu) : 0u;

    const uint8_t* w_r0 = slot + down_data_off + static_cast<size_t>(r0_s) * row_data_bytes;
    const uint8_t* s_r0 = slot + down_scale_off + static_cast<size_t>(r0_s) * sc_stride;
    const uint8_t* w_r1 = slot + down_data_off + static_cast<size_t>(r1_s) * row_data_bytes;
    const uint8_t* s_r1 = slot + down_scale_off + static_cast<size_t>(r1_s) * sc_stride;

    __shared__ uint32_t s_tok[8];
    __shared__ float s_w[8];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 8u) {
        const uint32_t tc = (cnt - t0 < 8u) ? (cnt - t0) : 8u;
        if (tid < tc) {
            s_tok[tid] = pair_tok[off + t0 + tid];
            s_w[tid] = pair_w[off + t0 + tid] * d_sc2;
        }
        __syncthreads();

        const uint16_t* x_g = (g < tc) ? (inter_f16 + static_cast<size_t>(off + t0 + g) * inter_size) : nullptr;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t sc0_pack = 0u, sc1_pack = 0u;
        for (uint32_t k0 = 0; k0 < inter_size; k0 += 64u) {
            const uint32_t sub = (k0 >> 6) & 3u;
            if (sub == 0u) {
                const uint32_t gbase = k0 >> 4;
                const bool in_bounds = (gbase + c * 4u + 4u <= num_groups);
                if constexpr (Sc6) {
                    const uint32_t boff = ((gbase >> 2) + c) * 3u;
                    sc0_pack = in_bounds ? sc6_load_4_u32(s_r0 + boff, sc_base) : 0u;
                    sc1_pack = in_bounds ? sc6_load_4_u32(s_r1 + boff, sc_base) : 0u;
                } else {
                    sc0_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r0 + gbase)[c] : 0u;
                    sc1_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r1 + gbase)[c] : 0u;
                }
            }
            const uint32_t src_lane = (g << 2) | sub;
            const uint32_t s0_word = __shfl_sync(0xffffffffu, sc0_pack, src_lane);
            const uint32_t s1_word = __shfl_sync(0xffffffffu, sc1_pack, src_lane);
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu))));

            const uint32_t grp = (k0 >> 4) + c;
            const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];

            uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
            if (x_g) {
                const uint4* xp = reinterpret_cast<const uint4*>(x_g + k0 + c * 16u);
                xv0 = xp[0];
                xv1 = xp[1];
            }

            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
                xv0.x, xv0.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
                xv0.z, xv0.w);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
                xv1.x, xv1.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
                xv1.z, xv1.w);
        }

        const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
        if (r0_ok) {
            if (col0 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col0]) * hidden_size + r0], d[0] * s_w[col0]);
            if (col1 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col1]) * hidden_size + r0], d[1] * s_w[col1]);
        }
        if (r1_ok) {
            if (col0 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col0]) * hidden_size + r1], d[2] * s_w[col0]);
            if (col1 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col1]) * hidden_size + r1], d[3] * s_w[col1]);
        }
        if (t0 + 8u < cnt) __syncthreads();
    }
}

// Prefill N=32 Zero-barrier Direct-FP16 Grouped NVFP4 Gate + Up + SwiGLU kernel:
// Reuses every NVFP4 weight load + FP4->FP16 unpack across 4 x 8 = 32 tokens (4x less GDDR7 traffic & unpack!)
template <bool HasSoftcap, uint32_t SmallCntLimit = 0u, bool Sc6 = false>
__global__ void __launch_bounds__(128)
nvfp4_grouped_gate_up_f16_tc_n32_kernel(const uint8_t* const* __restrict__ unique_slots,
                                        const uint32_t* __restrict__ unique_off,
                                        const uint32_t* __restrict__ unique_cnt,
                                        const uint32_t* __restrict__ pair_tok,
                                        const uint16_t* __restrict__ x_f16,
                                        uint16_t* __restrict__ inter_f16,
                                        uint32_t hidden_size,
                                        uint32_t inter_size,
                                        uint64_t gate_data_off,
                                        uint64_t gate_scale_off,
                                        uint64_t up_data_off,
                                        uint64_t up_scale_off,
                                        uint64_t meta_off,
                                        float gate_softcap = 0.0f,
                                        float up_softcap = 0.0f) {
    const uint32_t u_idx = blockIdx.y;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;
    if constexpr (SmallCntLimit > 0u) {
        if (cnt >= SmallCntLimit) return;
    }
    const uint32_t bz = blockIdx.z;
    if (bz * 32u >= cnt) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const bool is_up = (warp >= 2u);
    const uint32_t sub_w = warp & 1u;
    const uint32_t row_base = blockIdx.x * 32u + sub_w * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < inter_size);
    const bool r1_ok = (r1 < inter_size);
    const uint32_t r0_s = r0_ok ? r0 : (inter_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (inter_size - 1u);

    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t row_data_bytes = hidden_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
    const float sc2 = is_up ? meta->up_weight_scale2 : meta->gate_weight_scale2;
    const uint32_t sc_base = Sc6 ? (is_up ? ((meta->sc6_bases >> 8) & 0xFFu) : (meta->sc6_bases & 0xFFu)) : 0u;
    const uint64_t d_off = is_up ? up_data_off : gate_data_off;
    const uint64_t s_off = is_up ? up_scale_off : gate_scale_off;

    const uint8_t* w_r0 = slot + d_off + static_cast<size_t>(r0_s) * row_data_bytes;
    const uint8_t* s_r0 = slot + s_off + static_cast<size_t>(r0_s) * sc_stride;
    const uint8_t* w_r1 = slot + d_off + static_cast<size_t>(r1_s) * row_data_bytes;
    const uint8_t* s_r1 = slot + s_off + static_cast<size_t>(r1_s) * sc_stride;

    __shared__ uint32_t s_tok[32];
    __shared__ float s_up_out[32][32];

    const uint32_t n_step = gridDim.z * 32u;
    for (uint32_t t0 = bz * 32u; t0 < cnt; t0 += n_step) {
        const uint32_t tc = (cnt - t0 < 32u) ? (cnt - t0) : 32u;
        if (tid < tc) s_tok[tid] = pair_tok[off + t0 + tid];
        __syncthreads();

        const uint16_t* xg[4];
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t tg = s * 8u + g;
            xg[s] = (tg < tc) ? (x_f16 + static_cast<size_t>(s_tok[tg]) * hidden_size) : nullptr;
        }

        float d[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
        uint32_t sc0_pack = 0u, sc1_pack = 0u;
        for (uint32_t k0 = 0; k0 < hidden_size; k0 += 64u) {
            const uint32_t sub = (k0 >> 6) & 3u;
            if (sub == 0u) {
                const uint32_t gbase = k0 >> 4;
                const bool in_bounds = (gbase + c * 4u + 4u <= num_groups);
                if constexpr (Sc6) {
                    const uint32_t boff = ((gbase >> 2) + c) * 3u;
                    sc0_pack = in_bounds ? sc6_load_4_u32(s_r0 + boff, sc_base) : 0u;
                    sc1_pack = in_bounds ? sc6_load_4_u32(s_r1 + boff, sc_base) : 0u;
                } else {
                    sc0_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r0 + gbase)[c] : 0u;
                    sc1_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r1 + gbase)[c] : 0u;
                }
            }
            const uint32_t src_lane = (g << 2) | sub;
            const uint32_t s0_word = __shfl_sync(0xffffffffu, sc0_pack, src_lane);
            const uint32_t s1_word = __shfl_sync(0xffffffffu, sc1_pack, src_lane);
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu))));

            const uint32_t grp = (k0 >> 4) + c;
            const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];

            // Unpack all 4 K=16 weight fragments ONCE and reuse across all 4 x 8-token slices!
            const uint32_t a00 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0);
            const uint32_t a01 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1);
            const uint32_t a02 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0);
            const uint32_t a03 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1);
            const uint32_t a10 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0);
            const uint32_t a11 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1);
            const uint32_t a12 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0);
            const uint32_t a13 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1);
            const uint32_t a20 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0);
            const uint32_t a21 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1);
            const uint32_t a22 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0);
            const uint32_t a23 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1);
            const uint32_t a30 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0);
            const uint32_t a31 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1);
            const uint32_t a32 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0);
            const uint32_t a33 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1);

#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                if (s * 8u >= tc) break;
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (xg[s]) {
                    const uint4* xp = reinterpret_cast<const uint4*>(xg[s] + k0 + c * 16u);
                    xv0 = xp[0];
                    xv1 = xp[1];
                }
                mma_m16n8k16_f16(d[s], a00, a01, a02, a03, xv0.x, xv0.y);
                mma_m16n8k16_f16(d[s], a10, a11, a12, a13, xv0.z, xv0.w);
                mma_m16n8k16_f16(d[s], a20, a21, a22, a23, xv1.x, xv1.y);
                mma_m16n8k16_f16(d[s], a30, a31, a32, a33, xv1.z, xv1.w);
            }
        }

        const uint32_t lr0 = sub_w * 16u + g, lr1 = lr0 + 8u;
        if (is_up) {
#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint32_t col0 = s * 8u + 2u * c, col1 = col0 + 1u;
                s_up_out[lr0][col0] = d[s][0] * sc2;
                s_up_out[lr0][col1] = d[s][1] * sc2;
                s_up_out[lr1][col0] = d[s][2] * sc2;
                s_up_out[lr1][col1] = d[s][3] * sc2;
            }
        }
        __syncthreads();
        if (!is_up) {
            auto sw_f16 = [&](float gv, float uv) -> uint16_t {
                if constexpr (HasSoftcap) {
                    return f32_to_f16_clamped(gated_swiglu_act(gv, uv, gate_softcap, up_softcap));
                } else {
                    return f32_to_f16_clamped((gv / (1.0f + expf(-gv))) * uv);
                }
            };
#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint32_t col0 = s * 8u + 2u * c, col1 = col0 + 1u;
                if (r0_ok) {
                    if (col0 < tc) inter_f16[static_cast<size_t>(off + t0 + col0) * inter_size + r0] = sw_f16(d[s][0] * sc2, s_up_out[lr0][col0]);
                    if (col1 < tc) inter_f16[static_cast<size_t>(off + t0 + col1) * inter_size + r0] = sw_f16(d[s][1] * sc2, s_up_out[lr0][col1]);
                }
                if (r1_ok) {
                    if (col0 < tc) inter_f16[static_cast<size_t>(off + t0 + col0) * inter_size + r1] = sw_f16(d[s][2] * sc2, s_up_out[lr1][col0]);
                    if (col1 < tc) inter_f16[static_cast<size_t>(off + t0 + col1) * inter_size + r1] = sw_f16(d[s][3] * sc2, s_up_out[lr1][col1]);
                }
            }
        }
        if (t0 + n_step < cnt) __syncthreads();
    }
}

// Prefill N=32 Zero-barrier Direct-FP16 Grouped NVFP4 Down + Atomic Accumulate kernel (4x less weight reads!).
template <uint32_t SmallCntLimit = 0u, bool Sc6 = false>
__global__ void __launch_bounds__(128)
nvfp4_grouped_down_accum_f16_tc_n32_kernel(const uint8_t* const* __restrict__ unique_slots,
                                           const uint32_t* __restrict__ unique_off,
                                           const uint32_t* __restrict__ unique_cnt,
                                           const uint32_t* __restrict__ pair_tok,
                                           const float* __restrict__ pair_w,
                                           const uint16_t* __restrict__ inter_f16,
                                           float* __restrict__ out,
                                           uint32_t hidden_size,
                                           uint32_t inter_size,
                                           uint64_t down_data_off,
                                           uint64_t down_scale_off,
                                           uint64_t meta_off) {
    const uint32_t u_idx = blockIdx.y;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;
    if constexpr (SmallCntLimit > 0u) {
        if (cnt >= SmallCntLimit) return;
    }
    const uint32_t bz = blockIdx.z;
    if (bz * 32u >= cnt) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t row_base = (blockIdx.x * 4u + warp) * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < hidden_size);
    const bool r1_ok = (r1 < hidden_size);
    const uint32_t r0_s = r0_ok ? r0 : (hidden_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (hidden_size - 1u);

    const uint32_t num_groups = inter_size >> 4;
    const uint32_t sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t row_data_bytes = inter_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
    const float d_sc2 = meta->down_weight_scale2;
    const uint32_t sc_base = Sc6 ? ((meta->sc6_bases >> 16) & 0xFFu) : 0u;

    const uint8_t* w_r0 = slot + down_data_off + static_cast<size_t>(r0_s) * row_data_bytes;
    const uint8_t* s_r0 = slot + down_scale_off + static_cast<size_t>(r0_s) * sc_stride;
    const uint8_t* w_r1 = slot + down_data_off + static_cast<size_t>(r1_s) * row_data_bytes;
    const uint8_t* s_r1 = slot + down_scale_off + static_cast<size_t>(r1_s) * sc_stride;

    __shared__ uint32_t s_tok[32];
    __shared__ float s_w[32];

    const uint32_t n_step = gridDim.z * 32u;
    for (uint32_t t0 = bz * 32u; t0 < cnt; t0 += n_step) {
        const uint32_t tc = (cnt - t0 < 32u) ? (cnt - t0) : 32u;
        if (tid < tc) {
            s_tok[tid] = pair_tok[off + t0 + tid];
            s_w[tid] = pair_w[off + t0 + tid] * d_sc2;
        }
        __syncthreads();

        const uint16_t* xg[4];
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t tg = s * 8u + g;
            xg[s] = (tg < tc) ? (inter_f16 + static_cast<size_t>(off + t0 + tg) * inter_size) : nullptr;
        }

        float d[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
        uint32_t sc0_pack = 0u, sc1_pack = 0u;
        for (uint32_t k0 = 0; k0 < inter_size; k0 += 64u) {
            const uint32_t sub = (k0 >> 6) & 3u;
            if (sub == 0u) {
                const uint32_t gbase = k0 >> 4;
                const bool in_bounds = (gbase + c * 4u + 4u <= num_groups);
                if constexpr (Sc6) {
                    const uint32_t boff = ((gbase >> 2) + c) * 3u;
                    sc0_pack = in_bounds ? sc6_load_4_u32(s_r0 + boff, sc_base) : 0u;
                    sc1_pack = in_bounds ? sc6_load_4_u32(s_r1 + boff, sc_base) : 0u;
                } else {
                    sc0_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r0 + gbase)[c] : 0u;
                    sc1_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r1 + gbase)[c] : 0u;
                }
            }
            const uint32_t src_lane = (g << 2) | sub;
            const uint32_t s0_word = __shfl_sync(0xffffffffu, sc0_pack, src_lane);
            const uint32_t s1_word = __shfl_sync(0xffffffffu, sc1_pack, src_lane);
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu))));

            const uint32_t grp = (k0 >> 4) + c;
            const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];

            const uint32_t a00 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0);
            const uint32_t a01 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1);
            const uint32_t a02 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0);
            const uint32_t a03 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1);
            const uint32_t a10 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0);
            const uint32_t a11 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1);
            const uint32_t a12 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0);
            const uint32_t a13 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1);
            const uint32_t a20 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0);
            const uint32_t a21 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1);
            const uint32_t a22 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0);
            const uint32_t a23 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1);
            const uint32_t a30 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0);
            const uint32_t a31 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1);
            const uint32_t a32 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0);
            const uint32_t a33 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1);

#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                if (s * 8u >= tc) break;
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (xg[s]) {
                    const uint4* xp = reinterpret_cast<const uint4*>(xg[s] + k0 + c * 16u);
                    xv0 = xp[0];
                    xv1 = xp[1];
                }
                mma_m16n8k16_f16(d[s], a00, a01, a02, a03, xv0.x, xv0.y);
                mma_m16n8k16_f16(d[s], a10, a11, a12, a13, xv0.z, xv0.w);
                mma_m16n8k16_f16(d[s], a20, a21, a22, a23, xv1.x, xv1.y);
                mma_m16n8k16_f16(d[s], a30, a31, a32, a33, xv1.z, xv1.w);
            }
        }

#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t col0 = s * 8u + 2u * c, col1 = col0 + 1u;
            if (r0_ok) {
                if (col0 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col0]) * hidden_size + r0], d[s][0] * s_w[col0]);
                if (col1 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col1]) * hidden_size + r0], d[s][1] * s_w[col1]);
            }
            if (r1_ok) {
                if (col0 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col0]) * hidden_size + r1], d[s][2] * s_w[col0]);
                if (col1 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col1]) * hidden_size + r1], d[s][3] * s_w[col1]);
            }
        }
        if (t0 + n_step < cnt) __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// Native Blackwell sm_100+/sm_120a W4A4 NVFP4 Tensor Core prefill MoE kernels
// -----------------------------------------------------------------------------
template <int TidB>
__device__ __forceinline__ void mma_m16n8k64_nvfp4_tidb(
    float (&d)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sA, uint32_t sB) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    if constexpr (TidB == 0) {
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "%10, {0, 0}, %11, {0, 0};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sA), "r"(sB));
    } else if constexpr (TidB == 1) {
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "%10, {0, 0}, %11, {0, 1};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sA), "r"(sB));
    } else if constexpr (TidB == 2) {
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "%10, {0, 0}, %11, {0, 2};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sA), "r"(sB));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "%10, {0, 0}, %11, {0, 3};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sA), "r"(sB));
    }
#else
    (void) d;
    (void) a0; (void) a1; (void) a2; (void) a3;
    (void) b0; (void) b1; (void) sA; (void) sB;
    __trap();
#endif
}

[[maybe_unused]] __device__ __forceinline__ void mma_m16n8k64_nvfp4(
    float (&d)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sA, uint32_t sB) {
    mma_m16n8k64_nvfp4_tidb<0>(d, a0, a1, a2, a3, b0, b1, sA, sB);
}

// Variant with zero C accumulator (lets ptxas substitute RZ with 0 MOVs) for per-K64 block-scaled down_accum.
template <int TidB>
__device__ __forceinline__ void mma_m16n8k64_nvfp4_zero_c_tidb(
    float (&d)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sA, uint32_t sB) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const float z = 0.0f;
    if constexpr (TidB == 0) {
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%12, %12, %12, %12}, "
            "%10, {0, 0}, %11, {0, 0};"
            : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sA), "r"(sB), "f"(z));
    } else if constexpr (TidB == 1) {
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%12, %12, %12, %12}, "
            "%10, {0, 0}, %11, {0, 1};"
            : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sA), "r"(sB), "f"(z));
    } else if constexpr (TidB == 2) {
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%12, %12, %12, %12}, "
            "%10, {0, 0}, %11, {0, 2};"
            : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sA), "r"(sB), "f"(z));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%12, %12, %12, %12}, "
            "%10, {0, 0}, %11, {0, 3};"
            : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sA), "r"(sB), "f"(z));
    }
#else
    (void) d;
    (void) a0; (void) a1; (void) a2; (void) a3;
    (void) b0; (void) b1; (void) sA; (void) sB;
    __trap();
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t smem_u32addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}
#endif

__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src, int src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst_addr = smem_u32addr(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(dst_addr), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
    (void) smem_dst; (void) gmem_src; (void) src_bytes;
#endif
}

__device__ __forceinline__ void cp_async_ca_4(void* smem_dst, const void* gmem_src, int src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst_addr = smem_u32addr(smem_dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :: "r"(dst_addr), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
    (void) smem_dst; (void) gmem_src; (void) src_bytes;
#endif
}

__device__ __forceinline__ void cp_async_ca_8(void* smem_dst, const void* gmem_src, int src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst_addr = smem_u32addr(smem_dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(dst_addr), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
    (void) smem_dst; (void) gmem_src; (void) src_bytes;
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void atomic_add_f32x2(float* dst, float v0, float v1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("red.relaxed.gpu.global.add.noftz.v2.f32 [%0], {%1, %2};"
                 :: "l"(dst), "f"(v0), "f"(v1) : "memory");
#else
    atomicAdd(dst, v0);
    atomicAdd(dst + 1, v1);
#endif
}

// Quantize one group of 16 floats already in registers (v0..v3) -> 8 packed NVFP4 bytes + 1 ue4m3 scale.
[[maybe_unused]] __device__ __forceinline__ void quantize_f32x16_regs_to_nvfp4_hw(
    const float4 v0, const float4 v1, const float4 v2, const float4 v3,
    float amax,
    float inv_row_scale,
    uint32_t* dst_u32_2,
    uint8_t& dst_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && EXTENSA_HAVE_CUDA_FP4
    const float gamax = amax * inv_row_scale;
    if (gamax == 0.0f) {
        dst_u32_2[0] = 0u;
        dst_u32_2[1] = 0u;
        dst_scale = 0u;
        return;
    }
    const __nv_fp8_e4m3 sc_q(fminf(gamax * (1.0f / 6.0f), 448.0f));
    const float sc = static_cast<float>(sc_q);
    const float inv = (sc > 0.0f) ? (inv_row_scale / sc) : 0.0f;
    dst_scale = sc_q.__x;
    const uint8_t b0 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v0.x * inv, v0.y * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b1 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v0.z * inv, v0.w * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b2 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v1.x * inv, v1.y * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b3 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v1.z * inv, v1.w * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b4 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v2.x * inv, v2.y * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b5 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v2.z * inv, v2.w * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b6 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v3.x * inv, v3.y * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b7 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v3.z * inv, v3.w * inv), __NV_E2M1, cudaRoundNearest));
    dst_u32_2[0] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8)
                 | (static_cast<uint32_t>(b2) << 16) | (static_cast<uint32_t>(b3) << 24);
    dst_u32_2[1] = static_cast<uint32_t>(b4) | (static_cast<uint32_t>(b5) << 8)
                 | (static_cast<uint32_t>(b6) << 16) | (static_cast<uint32_t>(b7) << 24);
#else
    (void) v0; (void) v1; (void) v2; (void) v3;
    (void) amax; (void) inv_row_scale;
    dst_u32_2[0] = 0u;
    dst_u32_2[1] = 0u;
    dst_scale = 0u;
    __trap();
#endif
}

// Quantize one group of 16 floats (already scaled by inv_row_scale so |v| <= 1536) -> 8 packed NVFP4 bytes + 1 ue4m3 scale.
// Uses native Blackwell hardware cvt.rn.satfinite.e2m1x2.f32 (8 instructions for 16 floats!).
[[maybe_unused]] __device__ __forceinline__ void quantize_f32_group16_to_nvfp4_hw(const float* __restrict__ src16,
                                                                 float inv_row_scale,
                                                                 uint32_t* dst_u32_2,
                                                                 uint8_t& dst_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && EXTENSA_HAVE_CUDA_FP4
    const float4 v0 = reinterpret_cast<const float4*>(src16)[0];
    const float4 v1 = reinterpret_cast<const float4*>(src16)[1];
    const float4 v2 = reinterpret_cast<const float4*>(src16)[2];
    const float4 v3 = reinterpret_cast<const float4*>(src16)[3];
    float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
    const float gamax = amax * inv_row_scale;
    if (gamax == 0.0f) {
        dst_u32_2[0] = 0u;
        dst_u32_2[1] = 0u;
        dst_scale = 0u;
        return;
    }
    const __nv_fp8_e4m3 sc_q(fminf(gamax * (1.0f / 6.0f), 448.0f));
    const float sc = static_cast<float>(sc_q);
    const float inv = (sc > 0.0f) ? (inv_row_scale / sc) : 0.0f;
    dst_scale = sc_q.__x;
    const uint8_t b0 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v0.x * inv, v0.y * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b1 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v0.z * inv, v0.w * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b2 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v1.x * inv, v1.y * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b3 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v1.z * inv, v1.w * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b4 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v2.x * inv, v2.y * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b5 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v2.z * inv, v2.w * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b6 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v3.x * inv, v3.y * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b7 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v3.z * inv, v3.w * inv), __NV_E2M1, cudaRoundNearest));
    dst_u32_2[0] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8)
                 | (static_cast<uint32_t>(b2) << 16) | (static_cast<uint32_t>(b3) << 24);
    dst_u32_2[1] = static_cast<uint32_t>(b4) | (static_cast<uint32_t>(b5) << 8)
                 | (static_cast<uint32_t>(b6) << 16) | (static_cast<uint32_t>(b7) << 24);
#else
    (void) src16;
    (void) inv_row_scale;
    dst_u32_2[0] = 0u;
    dst_u32_2[1] = 0u;
    dst_scale = 0u;
    __trap();
#endif
}

// Quantize [n_rows, cols] FP32 activations -> packed NVFP4 (data + UE4M3 group-16 scales + FP32 row_scale).
// 1 block of 128 threads per row (for cols <= 2048 -> single-pass register-cached: 0 re-reads of FP32 src!).
__global__ void __launch_bounds__(128)
quantize_f32_rows_to_nvfp4_kernel(const float* __restrict__ src,
                                  uint8_t* __restrict__ dst_data,
                                  uint8_t* __restrict__ dst_scales,
                                  float* __restrict__ dst_row_scales,
                                  uint32_t cols) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t num_groups = cols >> 4;
    const float* row_src = src + static_cast<size_t>(row) * cols;
    uint32_t* row_dst_u32 = reinterpret_cast<uint32_t*>(dst_data + static_cast<size_t>(row) * (cols >> 1));
    uint8_t* row_dst_sc = dst_scales + static_cast<size_t>(row) * num_groups;

    __shared__ float s_max[4];
    if (num_groups <= 128u) {
        float4 v0 = make_float4(0, 0, 0, 0), v1 = make_float4(0, 0, 0, 0);
        float4 v2 = make_float4(0, 0, 0, 0), v3 = make_float4(0, 0, 0, 0);
        float amax = 0.0f;
        if (tid < num_groups) {
            const float4* p = reinterpret_cast<const float4*>(row_src + tid * 16u);
            v0 = p[0]; v1 = p[1]; v2 = p[2]; v3 = p[3];
            amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
        }
        const float wmax = warp_max(amax);
        if ((tid & 31u) == 0u) s_max[tid >> 5] = wmax;
        __syncthreads();
        const float row_amax = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
        const float row_sc = (row_amax > 1e-30f) ? (row_amax * (1.0f / 1536.0f)) : 1.0f;
        const float inv_row_sc = (row_amax > 1e-30f) ? (1536.0f / row_amax) : 0.0f;
        if (tid == 0u) dst_row_scales[row] = row_sc;
        if (tid < num_groups) {
            uint8_t sc_b = 0u;
            quantize_f32x16_regs_to_nvfp4_hw(v0, v1, v2, v3, amax, inv_row_sc, row_dst_u32 + tid * 2u, sc_b);
            row_dst_sc[tid] = sc_b;
        }
        return;
    }

    float amax = 0.0f;
    for (uint32_t g = tid; g < num_groups; g += 128u) {
        const float4* p = reinterpret_cast<const float4*>(row_src + g * 16u);
        const float4 v0 = p[0], v1 = p[1], v2 = p[2], v3 = p[3];
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
    }
    amax = warp_max(amax);
    if ((tid & 31u) == 0u) s_max[tid >> 5] = amax;
    __syncthreads();
    const float row_amax = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
    const float row_sc = (row_amax > 1e-30f) ? (row_amax * (1.0f / 1536.0f)) : 1.0f;
    const float inv_row_sc = (row_amax > 1e-30f) ? (1536.0f / row_amax) : 0.0f;
    if (tid == 0u) dst_row_scales[row] = row_sc;

    for (uint32_t g = tid; g < num_groups; g += 128u) {
        uint8_t sc_b = 0u;
        quantize_f32_group16_to_nvfp4_hw(row_src + g * 16u, inv_row_sc, row_dst_u32 + g * 2u, sc_b);
        row_dst_sc[g] = sc_b;
    }
}

// Quantize [n_rows, cols] FP16 intermediate activations -> packed NVFP4 (4 warps = 4 rows/block for cols=512!).
__global__ void __launch_bounds__(128)
quantize_f16_rows_to_nvfp4_kernel(const uint16_t* __restrict__ src_f16,
                                  uint8_t* __restrict__ dst_data,
                                  uint8_t* __restrict__ dst_scales,
                                  float* __restrict__ dst_row_scales,
                                  uint32_t n_rows,
                                  uint32_t cols) {
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + wid;
    if (row >= n_rows) return;
    const uint32_t num_groups = cols >> 4;
    const uint16_t* row_src = src_f16 + static_cast<size_t>(row) * cols;

    float amax = 0.0f;
    for (uint32_t g = lane; g < num_groups; g += 32u) {
        const uint4 v0 = reinterpret_cast<const uint4*>(row_src + g * 16u)[0];
        const uint4 v1 = reinterpret_cast<const uint4*>(row_src + g * 16u)[1];
        const uint32_t ws[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&ws[j]));
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    const float row_amax = warp_max(amax);
    const float row_sc = (row_amax > 1e-30f) ? (row_amax * (1.0f / 1536.0f)) : 1.0f;
    const float inv_row_sc = (row_amax > 1e-30f) ? (1536.0f / row_amax) : 0.0f;
    if (lane == 0u) dst_row_scales[row] = row_sc;

    uint32_t* row_dst_u32 = reinterpret_cast<uint32_t*>(dst_data + static_cast<size_t>(row) * (cols >> 1));
    uint8_t* row_dst_sc = dst_scales + static_cast<size_t>(row) * num_groups;
    for (uint32_t g = lane; g < num_groups; g += 32u) {
        const uint4 v0 = reinterpret_cast<const uint4*>(row_src + g * 16u)[0];
        const uint4 v1 = reinterpret_cast<const uint4*>(row_src + g * 16u)[1];
        const uint32_t ws[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        alignas(16) float buf[16];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&ws[j]));
            buf[j * 2] = f.x;
            buf[j * 2 + 1] = f.y;
        }
        uint8_t sc_b = 0u;
        quantize_f32_group16_to_nvfp4_hw(buf, inv_row_sc, row_dst_u32 + g * 2u, sc_b);
        row_dst_sc[g] = sc_b;
    }
}

// High-utilization Blackwell sm_120a W4A4 FP4 Tensor Core Gate+Up+SwiGLU+NVFP4-Quantize kernel (cnt >= 16)!
// - Wide BM=64 x BN=64 x BK=64 tile, 256 threads (8 warps: 4M x 2N, each warp 16x32 computing BOTH Gate & Up!)
// - 3-stage cp.async pipeline (16B coalesced data + 4B scales) with zero-bank-conflict XOR SMEM swizzle
// - Fused SwiGLU + warp-shuffle group-16/block-64 amax + hardware e2m1x2 quantization directly into inter_fp4
//   (eliminates FP16 intermediate writes AND the separate quantize_f16_rows_to_nvfp4 kernel!)
// - Grid: (ceil(inter_size / 64), z_split, num_unique) for L2 weight reuse & straggler load balancing
template <bool HasSoftcap, bool Sc6 = false>
__global__ void __launch_bounds__(256, 3)
nvfp4_grouped_gate_up_fp4_tc_n64_kernel(const uint8_t* const* __restrict__ unique_slots,
                                        const uint32_t* __restrict__ unique_off,
                                        const uint32_t* __restrict__ unique_cnt,
                                        const uint32_t* __restrict__ pair_tok,
                                        const uint8_t* __restrict__ x_fp4_data,
                                        const uint8_t* __restrict__ x_fp4_scales,
                                        const float* __restrict__ x_row_scales,
                                        uint8_t* __restrict__ inter_fp4_data,
                                        uint8_t* __restrict__ inter_fp4_scales,
                                        uint16_t* __restrict__ inter_f16_blk_scales,
                                        uint32_t hidden_size,
                                        uint32_t inter_size,
                                        uint64_t gate_data_off,
                                        uint64_t gate_scale_off,
                                        uint64_t up_data_off,
                                        uint64_t up_scale_off,
                                        uint64_t meta_off,
                                        float gate_softcap = 0.0f,
                                        float up_softcap = 0.0f) {
    const uint32_t u_idx = blockIdx.z;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt < 8u) return;

    const uint32_t bz = blockIdx.y;
    if (bz * 64u >= cnt) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t w_m = warp >> 1;  // 0..3 -> 16 contiguous rows (1 NVFP4 group!)
    const uint32_t w_n = warp & 1u;  // 0..1 -> 32 contiguous tokens

    const uint32_t m0 = blockIdx.x * 64u;
    const uint32_t r0 = m0 + w_m * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool r0_ok = (r0 < inter_size);
    const bool r1_ok = (r1 < inter_size);

    const uint32_t row_data_bytes = hidden_size >> 1;
    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t num_k = hidden_size >> 6;
    const uint32_t inter_data_bytes = inter_size >> 1;
    const uint32_t inter_num_groups = inter_size >> 4;

    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
    const float g_sc2 = meta->gate_weight_scale2;
    const float u_sc2 = meta->up_weight_scale2;
    const uint32_t sw_sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t sw_base_u8 = Sc6 ? ((tid < 192u) ? (meta->sc6_bases & 0xFFu) : ((meta->sc6_bases >> 8) & 0xFFu)) : 0u;

    // Precompute per-thread global weight & weight-scale base pointers once for all K & N tiles.
    const uint8_t* g_w_base = nullptr;
    int w_src_bytes = 0;
    const uint8_t* g_sw_base = nullptr;
    int sw_src_bytes = 0;
    if (tid < 128u) {
        const uint32_t wr = tid >> 1;
        const uint32_t wch = tid & 1u;
        const bool ok = (m0 + wr < inter_size);
        const uint32_t row_cl = ok ? (m0 + wr) : (inter_size - 1u);
        g_w_base = slot + gate_data_off + static_cast<size_t>(row_cl) * row_data_bytes + wch * 16u;
        w_src_bytes = ok ? 16 : 0;
    } else {
        const uint32_t t2 = tid - 128u;
        const uint32_t wr = t2 >> 1;
        const uint32_t wch = t2 & 1u;
        const bool ok = (m0 + wr < inter_size);
        const uint32_t row_cl = ok ? (m0 + wr) : (inter_size - 1u);
        g_w_base = slot + up_data_off + static_cast<size_t>(row_cl) * row_data_bytes + wch * 16u;
        w_src_bytes = ok ? 16 : 0;

        const uint32_t sr = (tid < 192u) ? (tid - 128u) : (tid - 192u);
        const bool sok = (m0 + sr < inter_size);
        const uint32_t srow_cl = sok ? (m0 + sr) : (inter_size - 1u);
        const uint64_t soff = (tid < 192u) ? gate_scale_off : up_scale_off;
        g_sw_base = slot + soff + static_cast<size_t>(srow_cl) * sw_sc_stride;
        sw_src_bytes = sok ? 4 : 0;
    }

    struct PipeStage {
        uint4 wg[64][2];   // 2048 B
        uint4 wu[64][2];   // 2048 B
        uint4 x[64][2];    // 2048 B
        uint32_t swg[64];  //  256 B
        uint32_t swu[64];  //  256 B
        uint32_t sx[64];   //  256 B
    };
    struct EpiStage {
        alignas(16) uint8_t qdata[64][32];  // 2048 B
        alignas(4) uint8_t qsc[64][4];      //  256 B
        float qblk[64];                     //  256 B
    };
    __shared__ union {
        PipeStage pipe[3];
        EpiStage epi;
    } smem;
    __shared__ uint32_t s_tok[64];
    __shared__ float s_x_rsc[64];
    __shared__ float s_gmax[4][64];

    const uint32_t ch0 = (g >> 2) & 1u;
    const uint32_t ch1 = ch0 ^ 1u;
    const uint32_t mr0 = w_m * 16u + g;
    const uint32_t mr1 = mr0 + 8u;
    const uint32_t base_n = w_n * 32u;
    const uint32_t n_step = gridDim.y * 64u;

    for (uint32_t t0 = bz * 64u; t0 < cnt; t0 += n_step) {
        const uint32_t tc = (cnt - t0 < 64u) ? (cnt - t0) : 64u;
        if (tid < tc) {
            const uint32_t tok = pair_tok[off + t0 + tid];
            s_tok[tid] = tok;
            s_x_rsc[tid] = x_row_scales[tok];
        }
        __syncthreads();

        // Precompute per-thread X & X-scale base pointers once for this token tile.
        const uint8_t* g_x_base = nullptr;
        int x_src_bytes = 0;
        const uint8_t* g_sx_base = nullptr;
        int sx_src_bytes = 0;
        if (tid < 128u) {
            const uint32_t xr = tid >> 1;
            const uint32_t xch = tid & 1u;
            const bool xok = (xr < tc);
            const uint32_t xtok = xok ? s_tok[xr] : s_tok[0];
            g_x_base = x_fp4_data + static_cast<size_t>(xtok) * row_data_bytes + xch * 16u;
            x_src_bytes = xok ? 16 : 0;
            if (tid < 64u) {
                const bool sxok = (tid < tc);
                const uint32_t sxtok = sxok ? s_tok[tid] : s_tok[0];
                g_sx_base = x_fp4_scales + static_cast<size_t>(sxtok) * num_groups;
                sx_src_bytes = sxok ? 4 : 0;
            }
        }

        auto issue_stage = [&](uint32_t stage, uint32_t kt) {
            const size_t data_off = static_cast<size_t>(kt) * 32u;
            const size_t sc_off = static_cast<size_t>(kt) * 4u;
            if (tid < 128u) {
                const uint32_t r = tid >> 1;
                const uint32_t swz = (tid & 1u) ^ ((r >> 2) & 1u);
                cp_async_cg_16(&smem.pipe[stage].wg[r][swz], g_w_base + data_off, w_src_bytes);
                cp_async_cg_16(&smem.pipe[stage].x[r][swz], g_x_base + data_off, x_src_bytes);
                if (tid < 64u) {
                    cp_async_ca_4(&smem.pipe[stage].sx[tid], g_sx_base + sc_off, sx_src_bytes);
                }
            } else {
                const uint32_t t2 = tid - 128u;
                const uint32_t r = t2 >> 1;
                const uint32_t swz = (t2 & 1u) ^ ((r >> 2) & 1u);
                cp_async_cg_16(&smem.pipe[stage].wu[r][swz], g_w_base + data_off, w_src_bytes);
                if (tid < 192u) {
                    if constexpr (Sc6) {
                        smem.pipe[stage].swg[tid - 128u] = sw_src_bytes
                            ? sc6_load_4_u32(g_sw_base + static_cast<size_t>(kt) * 3u, sw_base_u8)
                            : 0u;
                    } else {
                        cp_async_ca_4(&smem.pipe[stage].swg[tid - 128u], g_sw_base + sc_off, sw_src_bytes);
                    }
                } else {
                    if constexpr (Sc6) {
                        smem.pipe[stage].swu[tid - 192u] = sw_src_bytes
                            ? sc6_load_4_u32(g_sw_base + static_cast<size_t>(kt) * 3u, sw_base_u8)
                            : 0u;
                    } else {
                        cp_async_ca_4(&smem.pipe[stage].swu[tid - 192u], g_sw_base + sc_off, sw_src_bytes);
                    }
                }
            }
        };

        // 3-stage cp.async prologue (2 stages in flight, 1 barrier per K=64 step).
        issue_stage(0u, 0u);
        cp_async_commit();
        if (1u < num_k) {
            issue_stage(1u, 1u);
        }
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();

        float dg[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
        float du[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};

        uint32_t cur_st = 0u;
        uint32_t load_st = 2u;
        for (uint32_t kt = 0u; kt < num_k; ++kt) {
            if (kt + 2u < num_k) {
                issue_stage(load_st, kt + 2u);
            }
            cp_async_commit();

            if (base_n < tc) {
                const auto& st = smem.pipe[cur_st];
                const uint32_t mrs = mr0 + (c & 1u) * 8u;
                const uint32_t ag0 = reinterpret_cast<const uint32_t*>(&st.wg[mr0][ch0])[c];
                const uint32_t ag1 = reinterpret_cast<const uint32_t*>(&st.wg[mr1][ch0])[c];
                const uint32_t ag2 = reinterpret_cast<const uint32_t*>(&st.wg[mr0][ch1])[c];
                const uint32_t ag3 = reinterpret_cast<const uint32_t*>(&st.wg[mr1][ch1])[c];
                const uint32_t sAg = st.swg[mrs];

                const uint32_t au0 = reinterpret_cast<const uint32_t*>(&st.wu[mr0][ch0])[c];
                const uint32_t au1 = reinterpret_cast<const uint32_t*>(&st.wu[mr1][ch0])[c];
                const uint32_t au2 = reinterpret_cast<const uint32_t*>(&st.wu[mr0][ch1])[c];
                const uint32_t au3 = reinterpret_cast<const uint32_t*>(&st.wu[mr1][ch1])[c];
                const uint32_t sAu = st.swu[mrs];

                const uint32_t sB = st.sx[base_n + c * 8u + g];

                // Unconditional 8x back-to-back OMMA (out-of-bounds tokens >= tc are zero-filled by cp.async!).
                {
                    const uint32_t tr = base_n + g;
                    const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch0])[c];
                    const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch1])[c];
                    mma_m16n8k64_nvfp4_tidb<0>(dg[0], ag0, ag1, ag2, ag3, b0, b1, sAg, sB);
                    mma_m16n8k64_nvfp4_tidb<0>(du[0], au0, au1, au2, au3, b0, b1, sAu, sB);
                }
                {
                    const uint32_t tr = base_n + 8u + g;
                    const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch0])[c];
                    const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch1])[c];
                    mma_m16n8k64_nvfp4_tidb<1>(dg[1], ag0, ag1, ag2, ag3, b0, b1, sAg, sB);
                    mma_m16n8k64_nvfp4_tidb<1>(du[1], au0, au1, au2, au3, b0, b1, sAu, sB);
                }
                {
                    const uint32_t tr = base_n + 16u + g;
                    const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch0])[c];
                    const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch1])[c];
                    mma_m16n8k64_nvfp4_tidb<2>(dg[2], ag0, ag1, ag2, ag3, b0, b1, sAg, sB);
                    mma_m16n8k64_nvfp4_tidb<2>(du[2], au0, au1, au2, au3, b0, b1, sAu, sB);
                }
                {
                    const uint32_t tr = base_n + 24u + g;
                    const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch0])[c];
                    const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch1])[c];
                    mma_m16n8k64_nvfp4_tidb<3>(dg[3], ag0, ag1, ag2, ag3, b0, b1, sAg, sB);
                    mma_m16n8k64_nvfp4_tidb<3>(du[3], au0, au1, au2, au3, b0, b1, sAu, sB);
                }
            }

            cur_st = (cur_st == 2u) ? 0u : (cur_st + 1u);
            load_st = (load_st == 2u) ? 0u : (load_st + 1u);
            cp_async_wait<1>();
            __syncthreads();
        }
        cp_async_wait<0>();

        // Fused Epilogue: SwiGLU + intra-warp group-16 amax + CTA block-64 amax + hardware NVFP4 quantize!
        auto swiglu_f32 = [&](float gv, float uv) -> float {
            if constexpr (HasSoftcap) {
                return gated_swiglu_act(gv, uv, gate_softcap, up_softcap);
            } else {
                return (gv / (1.0f + expf(-gv))) * uv;
            }
        };

#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t col0 = base_n + s * 8u + 2u * c;
            const uint32_t col1 = col0 + 1u;
            const bool c0_ok = (col0 < tc);
            const bool c1_ok = (col1 < tc);
            const float xsc0 = c0_ok ? s_x_rsc[col0] : 0.0f;
            const float xsc1 = c1_ok ? s_x_rsc[col1] : 0.0f;
            const float gsc0 = xsc0 * g_sc2, usc0 = xsc0 * u_sc2;
            const float gsc1 = xsc1 * g_sc2, usc1 = xsc1 * u_sc2;

            dg[s][0] = (r0_ok && c0_ok) ? swiglu_f32(dg[s][0] * gsc0, du[s][0] * usc0) : 0.0f;
            dg[s][1] = (r0_ok && c1_ok) ? swiglu_f32(dg[s][1] * gsc1, du[s][1] * usc1) : 0.0f;
            dg[s][2] = (r1_ok && c0_ok) ? swiglu_f32(dg[s][2] * gsc0, du[s][2] * usc0) : 0.0f;
            dg[s][3] = (r1_ok && c1_ok) ? swiglu_f32(dg[s][3] * gsc1, du[s][3] * usc1) : 0.0f;

            float gm0 = fmaxf(fabsf(dg[s][0]), fabsf(dg[s][2]));
            float gm1 = fmaxf(fabsf(dg[s][1]), fabsf(dg[s][3]));
            gm0 = fmaxf(gm0, __shfl_xor_sync(0xffffffffu, gm0, 4));
            gm0 = fmaxf(gm0, __shfl_xor_sync(0xffffffffu, gm0, 8));
            gm0 = fmaxf(gm0, __shfl_xor_sync(0xffffffffu, gm0, 16));
            gm1 = fmaxf(gm1, __shfl_xor_sync(0xffffffffu, gm1, 4));
            gm1 = fmaxf(gm1, __shfl_xor_sync(0xffffffffu, gm1, 8));
            gm1 = fmaxf(gm1, __shfl_xor_sync(0xffffffffu, gm1, 16));
            if (g == 0u) {
                s_gmax[w_m][col0] = gm0;
                s_gmax[w_m][col1] = gm1;
            }
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && EXTENSA_HAVE_CUDA_FP4
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t col0 = base_n + s * 8u + 2u * c;
            const uint32_t col1 = col0 + 1u;

            const float v0_lo_odd = __shfl_down_sync(0xffffffffu, dg[s][0], 4);
            const float v0_hi_odd = __shfl_down_sync(0xffffffffu, dg[s][2], 4);
            const float v1_lo_odd = __shfl_down_sync(0xffffffffu, dg[s][1], 4);
            const float v1_hi_odd = __shfl_down_sync(0xffffffffu, dg[s][3], 4);

            if ((g & 1u) == 0u) {
                const uint32_t pair_idx = g >> 1;
                if (col0 < tc) {
                    const float bmax = fmaxf(fmaxf(s_gmax[0][col0], s_gmax[1][col0]),
                                             fmaxf(s_gmax[2][col0], s_gmax[3][col0]));
                    const float inv_blk = (bmax > 1e-30f) ? (1536.0f / bmax) : 0.0f;
                    const float gamax = s_gmax[w_m][col0] * inv_blk;
                    uint8_t sc_b = 0u;
                    float inv = 0.0f;
                    if (gamax > 0.0f) {
                        const __nv_fp8_e4m3 sq(fminf(gamax * (1.0f / 6.0f), 448.0f));
                        const float sf = static_cast<float>(sq);
                        sc_b = sq.__x;
                        inv = (sf > 0.0f) ? (inv_blk / sf) : 0.0f;
                    }
                    const uint8_t blo = static_cast<uint8_t>(
                        __nv_cvt_float2_to_fp4x2(make_float2(dg[s][0] * inv, v0_lo_odd * inv), __NV_E2M1, cudaRoundNearest));
                    const uint8_t bhi = static_cast<uint8_t>(
                        __nv_cvt_float2_to_fp4x2(make_float2(dg[s][2] * inv, v0_hi_odd * inv), __NV_E2M1, cudaRoundNearest));
                    smem.epi.qdata[col0][w_m * 8u + pair_idx] = blo;
                    smem.epi.qdata[col0][w_m * 8u + 4u + pair_idx] = bhi;
                    if (pair_idx == 0u) {
                        smem.epi.qsc[col0][w_m] = sc_b;
                        if (w_m == 0u) {
                            smem.epi.qblk[col0] = (bmax > 1e-30f) ? (bmax * (1.0f / 1536.0f)) : 1.0f;
                        }
                    }
                }
                if (col1 < tc) {
                    const float bmax = fmaxf(fmaxf(s_gmax[0][col1], s_gmax[1][col1]),
                                             fmaxf(s_gmax[2][col1], s_gmax[3][col1]));
                    const float inv_blk = (bmax > 1e-30f) ? (1536.0f / bmax) : 0.0f;
                    const float gamax = s_gmax[w_m][col1] * inv_blk;
                    uint8_t sc_b = 0u;
                    float inv = 0.0f;
                    if (gamax > 0.0f) {
                        const __nv_fp8_e4m3 sq(fminf(gamax * (1.0f / 6.0f), 448.0f));
                        const float sf = static_cast<float>(sq);
                        sc_b = sq.__x;
                        inv = (sf > 0.0f) ? (inv_blk / sf) : 0.0f;
                    }
                    const uint8_t blo = static_cast<uint8_t>(
                        __nv_cvt_float2_to_fp4x2(make_float2(dg[s][1] * inv, v1_lo_odd * inv), __NV_E2M1, cudaRoundNearest));
                    const uint8_t bhi = static_cast<uint8_t>(
                        __nv_cvt_float2_to_fp4x2(make_float2(dg[s][3] * inv, v1_hi_odd * inv), __NV_E2M1, cudaRoundNearest));
                    smem.epi.qdata[col1][w_m * 8u + pair_idx] = blo;
                    smem.epi.qdata[col1][w_m * 8u + 4u + pair_idx] = bhi;
                    if (pair_idx == 0u) {
                        smem.epi.qsc[col1][w_m] = sc_b;
                        if (w_m == 0u) {
                            smem.epi.qblk[col1] = (bmax > 1e-30f) ? (bmax * (1.0f / 1536.0f)) : 1.0f;
                        }
                    }
                }
            }
        }
#else
        __trap();
#endif
        __syncthreads();

        // Coalesced global stores: 128 threads x 16B data + 64 threads x 4B scales + 64 threads x 4B block scales.
        if (tid < 128u) {
            const uint32_t t = tid >> 1;
            const uint32_t half = tid & 1u;
            if (t < tc) {
                const size_t p = static_cast<size_t>(off + t0 + t);
                reinterpret_cast<uint4*>(inter_fp4_data + p * inter_data_bytes + (m0 >> 1))[half] =
                    reinterpret_cast<const uint4*>(&smem.epi.qdata[t][0])[half];
            }
        } else if (tid < 192u) {
            const uint32_t t = tid - 128u;
            if (t < tc) {
                const size_t p = static_cast<size_t>(off + t0 + t);
                *reinterpret_cast<uint32_t*>(inter_fp4_scales + p * inter_num_groups + (m0 >> 4)) =
                    *reinterpret_cast<const uint32_t*>(&smem.epi.qsc[t][0]);
            }
        } else {
            const uint32_t t = tid - 192u;
            if (t < tc) {
                const size_t p = static_cast<size_t>(off + t0 + t);
                reinterpret_cast<float*>(inter_f16_blk_scales + p * inter_size)[m0 >> 6] = smem.epi.qblk[t];
            }
        }

        if (t0 + n_step < cnt) __syncthreads();
    }
}

// High-utilization Blackwell sm_120a W4A4 FP4 Tensor Core Down + Coalesced Vectorized Atomic Accumulate (cnt >= 16)!
// - Wide BM=128 x BN=64 x BK=64 tile, 256 threads (8 warps: 4M x 2N, each warp 32x32)
// - 3-stage cp.async pipeline with zero-bank-conflict XOR SMEM swizzle
// - Per-K64 block-scale fusion directly from inter_f16_blk_scales (zero intermediate FP16 round-trip!)
// - SMEM-staged, 0-bank-conflict, full-cache-line coalesced float2 atomicAdd epilogue
// - Grid: (ceil(hidden_size / 128), z_split, num_unique) for L2 weight reuse & zero intra-expert atomic contention
template <bool Sc6 = false>
__global__ void __launch_bounds__(256, 3)
nvfp4_grouped_down_accum_fp4_tc_n64_kernel(const uint8_t* const* __restrict__ unique_slots,
                                           const uint32_t* __restrict__ unique_off,
                                           const uint32_t* __restrict__ unique_cnt,
                                           const uint32_t* __restrict__ pair_tok,
                                           const float* __restrict__ pair_w,
                                           const uint8_t* __restrict__ inter_fp4_data,
                                           const uint8_t* __restrict__ inter_fp4_scales,
                                           const uint16_t* __restrict__ inter_f16_blk_scales,
                                           float* __restrict__ out,
                                           uint32_t hidden_size,
                                           uint32_t inter_size,
                                           uint64_t down_data_off,
                                           uint64_t down_scale_off,
                                           uint64_t meta_off) {
    const uint32_t u_idx = blockIdx.z;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt < 8u) return;

    const uint32_t bz = blockIdx.y;
    if (bz * 64u >= cnt) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t w_m = warp >> 1;  // 0..3 -> 32 rows/warp (2 x m16)
    const uint32_t w_n = warp & 1u;  // 0..1 -> 32 tokens/warp (4 x n8)

    const uint32_t m0 = blockIdx.x * 128u;
    const uint32_t row_data_bytes = inter_size >> 1;
    const uint32_t num_groups = inter_size >> 4;
    const uint32_t num_k = inter_size >> 6;

    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
    const float d_sc2 = meta->down_weight_scale2;
    const uint32_t d_sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t d_base_u8 = Sc6 ? ((meta->sc6_bases >> 16) & 0xFFu) : 0u;

    // Precompute global W_down data base pointer once for all K & N tiles.
    const uint32_t wr = tid >> 1;
    const uint32_t wch = tid & 1u;
    const bool w_ok = (m0 + wr < hidden_size);
    const uint32_t wrow_cl = w_ok ? (m0 + wr) : (hidden_size - 1u);
    const uint8_t* g_wd_base = slot + down_data_off + static_cast<size_t>(wrow_cl) * row_data_bytes + wch * 16u;
    const int wd_src_bytes = w_ok ? 16 : 0;

    struct PipeStage {
        uint4 wd[128][2];   // 4096 B
        uint4 in[64][2];    // 2048 B
        uint32_t swd[128];  //  512 B
        uint32_t sin[64];   //  256 B
    };
    __shared__ union {
        PipeStage pipe[3];         // 20736 B
        float out_tile[32][132];   // 16896 B (0 bank conflicts!)
    } smem;
    __shared__ uint32_t s_tok[64];
    __shared__ float s_w[64];
    __shared__ float s_blk_sc[8][64];  // 2048 B ([k_sub][tok], float2-aligned, 0 bank conflicts!)

    const uint32_t ch0 = (g >> 2) & 1u;
    const uint32_t ch1 = ch0 ^ 1u;
    const uint32_t m0_r0 = w_m * 32u + g;
    const uint32_t m0_r1 = m0_r0 + 8u;
    const uint32_t m1_r0 = m0_r0 + 16u;
    const uint32_t m1_r1 = m1_r0 + 8u;
    const uint32_t base_n = w_n * 32u;
    const uint32_t n_step = gridDim.y * 64u;

    for (uint32_t t0 = bz * 64u; t0 < cnt; t0 += n_step) {
        const uint32_t tc = (cnt - t0 < 64u) ? (cnt - t0) : 64u;
        if (tid < tc) {
            const uint32_t p = off + t0 + tid;
            s_tok[tid] = pair_tok[p];
            s_w[tid] = pair_w[p] * d_sc2;
        }
        __syncthreads();

        // Unified aux pointer: tid < 128 holds inter_fp4_data base; tid >= 128 holds down_scale base (0 spills @ 80 regs!).
        const uint8_t* g_aux_base = nullptr;
        int aux_src_bytes = 0;
        if (tid < 128u) {
            const uint32_t ir = tid >> 1;
            const uint32_t ich = tid & 1u;
            const bool iok = (ir < tc);
            const size_t p_cl = static_cast<size_t>(off + t0 + (iok ? ir : 0u));
            g_aux_base = inter_fp4_data + p_cl * row_data_bytes + ich * 16u;
            aux_src_bytes = iok ? 16 : 0;
        } else {
            const uint32_t sr = tid - 128u;
            const bool sok = (m0 + sr < hidden_size);
            const uint32_t srow_cl = sok ? (m0 + sr) : (hidden_size - 1u);
            g_aux_base = slot + down_scale_off + static_cast<size_t>(srow_cl) * d_sc_stride;
            aux_src_bytes = sok ? 4 : 0;
        }

        auto load_blk_scales = [&](uint32_t k_chunk_base) {
#pragma unroll
            for (uint32_t idx = tid; idx < 512u; idx += 256u) {
                const uint32_t t = idx >> 3;
                const uint32_t kb = idx & 7u;
                float v = 0.0f;
                if (t < tc && (k_chunk_base + kb) < num_k) {
                    const size_t p = static_cast<size_t>(off + t0 + t);
                    const float* bptr = reinterpret_cast<const float*>(inter_f16_blk_scales + p * inter_size);
                    v = bptr[k_chunk_base + kb] * s_w[t];
                }
                s_blk_sc[kb][t] = v;
            }
        };

        auto issue_stage = [&](uint32_t stage, uint32_t kt) {
            const size_t data_off = static_cast<size_t>(kt) * 32u;
            const size_t sc_off = static_cast<size_t>(kt) * 4u;
            const uint32_t wswz = wch ^ ((wr >> 2) & 1u);
            cp_async_cg_16(&smem.pipe[stage].wd[wr][wswz], g_wd_base + data_off, wd_src_bytes);
            if (tid < 128u) {
                const uint32_t ir = tid >> 1;
                const uint32_t iswz = (tid & 1u) ^ ((ir >> 2) & 1u);
                cp_async_cg_16(&smem.pipe[stage].in[ir][iswz], g_aux_base + data_off, aux_src_bytes);
                if (tid < 64u) {
                    const bool siok = (tid < tc);
                    const size_t sp_cl = static_cast<size_t>(off + t0 + (siok ? tid : 0u));
                    cp_async_ca_4(&smem.pipe[stage].sin[tid],
                                  inter_fp4_scales + sp_cl * num_groups + sc_off,
                                  siok ? 4 : 0);
                }
            } else {
                if constexpr (Sc6) {
                    smem.pipe[stage].swd[tid - 128u] = aux_src_bytes
                        ? sc6_load_4_u32(g_aux_base + static_cast<size_t>(kt) * 3u, d_base_u8)
                        : 0u;
                } else {
                    cp_async_ca_4(&smem.pipe[stage].swd[tid - 128u], g_aux_base + sc_off, aux_src_bytes);
                }
            }
        };

        // Load first 8 K64 block scales (covers all of inter_size=512 in 1 shot!) + 3-stage cp.async prologue.
        load_blk_scales(0u);
        issue_stage(0u, 0u);
        cp_async_commit();
        if (1u < num_k) {
            issue_stage(1u, 1u);
        }
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();

        float d[2][4][4] = {
            {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}},
            {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}}
        };

        uint32_t cur_st = 0u;
        uint32_t load_st = 2u;
        for (uint32_t kt = 0u; kt < num_k; ++kt) {
            if (num_k > 8u && kt > 0u && (kt & 7u) == 0u) {
                load_blk_scales(kt);
                __syncthreads();
            }
            if (kt + 2u < num_k) {
                issue_stage(load_st, kt + 2u);
            }
            cp_async_commit();

            if (base_n < tc) {
                const auto& st = smem.pipe[cur_st];
                const uint32_t k_sub = kt & 7u;
                const uint32_t sc_off_m = (c & 1u) * 8u;
                const uint32_t sB = st.sin[base_n + c * 8u + g];

                // Process m=0 then m=1 (reusing 5 A-fragment regs -> <= 80 regs, 0 spills, 3 CTAs/SM = 24 warps/SM!),
                // ping-ponging tA/tB across s=0..3 to hide OMMA latency!
                auto run_m_tile = [&](uint32_t m_idx, uint32_t mr0, uint32_t mr1) {
                    const uint32_t a0 = reinterpret_cast<const uint32_t*>(&st.wd[mr0][ch0])[c];
                    const uint32_t a1 = reinterpret_cast<const uint32_t*>(&st.wd[mr1][ch0])[c];
                    const uint32_t a2 = reinterpret_cast<const uint32_t*>(&st.wd[mr0][ch1])[c];
                    const uint32_t a3 = reinterpret_cast<const uint32_t*>(&st.wd[mr1][ch1])[c];
                    const uint32_t sA = st.swd[mr0 + sc_off_m];

                    float tA[4], tB[4];
                    {
                        const uint32_t tr = base_n + g;
                        const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.in[tr][ch0])[c];
                        const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.in[tr][ch1])[c];
                        mma_m16n8k64_nvfp4_zero_c_tidb<0>(tA, a0, a1, a2, a3, b0, b1, sA, sB);
                    }
                    {
                        const uint32_t tr = base_n + 8u + g;
                        const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.in[tr][ch0])[c];
                        const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.in[tr][ch1])[c];
                        mma_m16n8k64_nvfp4_zero_c_tidb<1>(tB, a0, a1, a2, a3, b0, b1, sA, sB);
                    }
                    {
                        const float2 bs = *reinterpret_cast<const float2*>(&s_blk_sc[k_sub][base_n + 2u * c]);
                        d[m_idx][0][0] = fmaf(tA[0], bs.x, d[m_idx][0][0]);
                        d[m_idx][0][1] = fmaf(tA[1], bs.y, d[m_idx][0][1]);
                        d[m_idx][0][2] = fmaf(tA[2], bs.x, d[m_idx][0][2]);
                        d[m_idx][0][3] = fmaf(tA[3], bs.y, d[m_idx][0][3]);
                    }
                    {
                        const uint32_t tr = base_n + 16u + g;
                        const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.in[tr][ch0])[c];
                        const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.in[tr][ch1])[c];
                        mma_m16n8k64_nvfp4_zero_c_tidb<2>(tA, a0, a1, a2, a3, b0, b1, sA, sB);
                    }
                    {
                        const float2 bs = *reinterpret_cast<const float2*>(&s_blk_sc[k_sub][base_n + 8u + 2u * c]);
                        d[m_idx][1][0] = fmaf(tB[0], bs.x, d[m_idx][1][0]);
                        d[m_idx][1][1] = fmaf(tB[1], bs.y, d[m_idx][1][1]);
                        d[m_idx][1][2] = fmaf(tB[2], bs.x, d[m_idx][1][2]);
                        d[m_idx][1][3] = fmaf(tB[3], bs.y, d[m_idx][1][3]);
                    }
                    {
                        const uint32_t tr = base_n + 24u + g;
                        const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.in[tr][ch0])[c];
                        const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.in[tr][ch1])[c];
                        mma_m16n8k64_nvfp4_zero_c_tidb<3>(tB, a0, a1, a2, a3, b0, b1, sA, sB);
                    }
                    {
                        const float2 bs = *reinterpret_cast<const float2*>(&s_blk_sc[k_sub][base_n + 16u + 2u * c]);
                        d[m_idx][2][0] = fmaf(tA[0], bs.x, d[m_idx][2][0]);
                        d[m_idx][2][1] = fmaf(tA[1], bs.y, d[m_idx][2][1]);
                        d[m_idx][2][2] = fmaf(tA[2], bs.x, d[m_idx][2][2]);
                        d[m_idx][2][3] = fmaf(tA[3], bs.y, d[m_idx][2][3]);
                    }
                    {
                        const float2 bs = *reinterpret_cast<const float2*>(&s_blk_sc[k_sub][base_n + 24u + 2u * c]);
                        d[m_idx][3][0] = fmaf(tB[0], bs.x, d[m_idx][3][0]);
                        d[m_idx][3][1] = fmaf(tB[1], bs.y, d[m_idx][3][1]);
                        d[m_idx][3][2] = fmaf(tB[2], bs.x, d[m_idx][3][2]);
                        d[m_idx][3][3] = fmaf(tB[3], bs.y, d[m_idx][3][3]);
                    }
                };
                run_m_tile(0u, m0_r0, m0_r1);
                run_m_tile(1u, m1_r0, m1_r1);
            }

            cur_st = (cur_st == 2u) ? 0u : (cur_st + 1u);
            load_st = (load_st == 2u) ? 0u : (load_st + 1u);
            cp_async_wait<1>();
            __syncthreads();
        }
        cp_async_wait<0>();

        // SMEM-staged, 0-bank-conflict, full-cache-line coalesced float2 atomicAdd epilogue (2 halves of 32 tokens).
        const uint32_t r2_off = (tid & 63u) * 2u;  // 0, 2, 4, ..., 126 (64 threads cover 128 floats via float2!)
        const uint32_t t_lane = tid >> 6;          // 0..3 -> 4 tokens per loop iteration!
        const uint32_t row_out = m0 + r2_off;
        const bool row_ok = (row_out < hidden_size);

        for (uint32_t half = 0u; half < 2u; ++half) {
            if (half * 32u >= tc) break;
            const uint32_t h_tc = (tc - half * 32u < 32u) ? (tc - half * 32u) : 32u;
            if (w_n == half) {
#pragma unroll
                for (uint32_t m = 0u; m < 2u; ++m) {
                    const uint32_t lr0 = w_m * 32u + m * 16u + g;
                    const uint32_t lr1 = lr0 + 8u;
#pragma unroll
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        const uint32_t lc0 = s * 8u + 2u * c;
                        const uint32_t lc1 = lc0 + 1u;
                        smem.out_tile[lc0][lr0] = d[m][s][0];
                        smem.out_tile[lc1][lr0] = d[m][s][1];
                        smem.out_tile[lc0][lr1] = d[m][s][2];
                        smem.out_tile[lc1][lr1] = d[m][s][3];
                    }
                }
            }
            __syncthreads();
            if (row_ok) {
                for (uint32_t lt = t_lane; lt < h_tc; lt += 4u) {
                    const uint32_t tok = s_tok[half * 32u + lt];
                    const float2 v = *reinterpret_cast<const float2*>(&smem.out_tile[lt][r2_off]);
                    atomic_add_f32x2(&out[static_cast<size_t>(tok) * hidden_size + row_out], v.x, v.y);
                }
            }
            if ((half == 0u && tc > 32u) || (t0 + n_step < cnt)) {
                __syncthreads();
            }
        }
    }
}

// Ultra-wide Blackwell sm_120a W4A4 FP4 Tensor Core Gate+Up+SwiGLU+NVFP4-Quantize kernel (BM=64, BN=128, BK=128)!
// - 256 threads (8 warps: 4M x 2N, each warp 16x64 computing BOTH Gate & Up -> 32 OMMAs per barrier, 227.6 FLOPs/B!)
// - 2-stage cp.async pipeline (16B coalesced data + 8B scales) with 2-bit XOR SMEM swizzle (0 bank conflicts)
// - Fused SwiGLU + warp-shuffle group-16/block-64 NVFP4 quantize directly into inter_fp4
// - Requires hidden_size % 128 == 0 && inter_size % 128 == 0; handles any cnt >= 8!
template <bool HasSoftcap, bool Sc6 = false>
__global__ void __launch_bounds__(256, 2)
nvfp4_grouped_gate_up_fp4_tc_n128_kernel(const uint8_t* const* __restrict__ unique_slots,
                                         const uint32_t* __restrict__ unique_off,
                                         const uint32_t* __restrict__ unique_cnt,
                                         const uint32_t* __restrict__ pair_tok,
                                         const uint8_t* __restrict__ x_fp4_data,
                                         const uint8_t* __restrict__ x_fp4_scales,
                                         const float* __restrict__ x_row_scales,
                                         uint8_t* __restrict__ inter_fp4_data,
                                         uint8_t* __restrict__ inter_fp4_scales,
                                         uint16_t* __restrict__ inter_f16_blk_scales,
                                         uint32_t hidden_size,
                                         uint32_t inter_size,
                                         uint64_t gate_data_off,
                                         uint64_t gate_scale_off,
                                         uint64_t up_data_off,
                                         uint64_t up_scale_off,
                                         uint64_t meta_off,
                                         float gate_softcap = 0.0f,
                                         float up_softcap = 0.0f) {
    const uint32_t u_idx = blockIdx.z;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt < 8u) return;

    const uint32_t bz = blockIdx.y;
    if (bz * 128u >= cnt) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t w_m = warp >> 1;  // 0..3 -> 16 contiguous rows (1 NVFP4 group!)
    const uint32_t w_n = warp & 1u;  // 0..1 -> 64 contiguous tokens (8 x n8 slices!)

    const uint32_t m0 = blockIdx.x * 64u;
    const uint32_t r0 = m0 + w_m * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool r0_ok = (r0 < inter_size);
    const bool r1_ok = (r1 < inter_size);

    const uint32_t row_data_bytes = hidden_size >> 1;
    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t num_k128 = hidden_size >> 7;
    const uint32_t inter_data_bytes = inter_size >> 1;
    const uint32_t inter_num_groups = inter_size >> 4;

    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
    const float g_sc2 = meta->gate_weight_scale2;
    const float u_sc2 = meta->up_weight_scale2;
    const uint32_t sw_sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t sw_base_u8 = Sc6 ? ((tid < 64u) ? (meta->sc6_bases & 0xFFu) : ((meta->sc6_bases >> 8) & 0xFFu)) : 0u;

    // 256 threads: each loads 1x16B of Wg (r=tid>>2, ch=tid&3) and 1x16B of Wu (same r, ch).
    const uint32_t lr = tid >> 2;        // 0..63
    const uint32_t lch = tid & 3u;       // 0..3
    const uint32_t lswz = lch ^ ((lr >> 1) & 3u);
    const bool w_ok = (m0 + lr < inter_size);
    const uint32_t wrow_cl = w_ok ? (m0 + lr) : (inter_size - 1u);
    const uint8_t* g_wg_base = slot + gate_data_off + static_cast<size_t>(wrow_cl) * row_data_bytes + lch * 16u;
    const uint8_t* g_wu_base = slot + up_data_off + static_cast<size_t>(wrow_cl) * row_data_bytes + lch * 16u;
    const int w_src_bytes = w_ok ? 16 : 0;

    struct PipeStage {
        uint4 wg[64][4];   // 4096 B
        uint4 wu[64][4];   // 4096 B
        uint4 x[128][4];   // 8192 B
        uint2 swg[64];     //  512 B (2 x uint32 for kk=0,1)
        uint2 swu[64];     //  512 B
        uint2 sx[128];     // 1024 B
    };  // 18432 B -> 2 stages = 36864 B!
    struct EpiStage {
        alignas(16) uint8_t qdata[128][32];  // 4096 B
        alignas(4) uint8_t qsc[128][4];      //  512 B
        float qblk[128];                     //  512 B
    };
    __shared__ union {
        PipeStage pipe[2];
        EpiStage epi;
    } smem;
    __shared__ uint32_t s_tok[128];
    __shared__ float s_x_rsc[128];
    __shared__ float s_gmax[4][128];  // 2048 B -> Total SMEM = 39936 B (2 CTAs/SM = 79.9 KB <= 100 KB!)

    const uint32_t swz_g = (g >> 1) & 3u;
    const uint32_t mr0 = w_m * 16u + g;
    const uint32_t mr1 = mr0 + 8u;
    const uint32_t mrs = mr0 + (c & 1u) * 8u;
    const uint32_t base_n = w_n * 64u;
    const uint32_t n_step = gridDim.y * 128u;

    for (uint32_t t0 = bz * 128u; t0 < cnt; t0 += n_step) {
        const uint32_t tc = (cnt - t0 < 128u) ? (cnt - t0) : 128u;
        if (tid < tc) {
            const uint32_t tok = pair_tok[off + t0 + tid];
            s_tok[tid] = tok;
            s_x_rsc[tid] = x_row_scales[tok];
        }
        __syncthreads();

        // Precompute per-thread X (2 rows: lr and lr+64) and unified 8B scale pointer (tid<64 sWg, 64..127 sWu, 128..255 sX).
        const bool x0_ok = (lr < tc);
        const bool x1_ok = (lr + 64u < tc);
        const uint8_t* g_x0_base = x_fp4_data + static_cast<size_t>(x0_ok ? s_tok[lr] : s_tok[0]) * row_data_bytes + lch * 16u;
        const uint8_t* g_x1_base = x_fp4_data + static_cast<size_t>(x1_ok ? s_tok[lr + 64u] : s_tok[0]) * row_data_bytes + lch * 16u;
        const int x0_src_bytes = x0_ok ? 16 : 0;
        const int x1_src_bytes = x1_ok ? 16 : 0;

        const uint8_t* g_sc_base = nullptr;
        int sc_src_bytes = 0;
        if (tid < 64u) {
            const bool ok = (m0 + tid < inter_size);
            g_sc_base = slot + gate_scale_off + static_cast<size_t>(ok ? (m0 + tid) : (inter_size - 1u)) * sw_sc_stride;
            sc_src_bytes = ok ? 8 : 0;
        } else if (tid < 128u) {
            const uint32_t r = tid - 64u;
            const bool ok = (m0 + r < inter_size);
            g_sc_base = slot + up_scale_off + static_cast<size_t>(ok ? (m0 + r) : (inter_size - 1u)) * sw_sc_stride;
            sc_src_bytes = ok ? 8 : 0;
        } else {
            const uint32_t t = tid - 128u;
            const bool ok = (t < tc);
            g_sc_base = x_fp4_scales + static_cast<size_t>(ok ? s_tok[t] : s_tok[0]) * num_groups;
            sc_src_bytes = ok ? 8 : 0;
        }

        auto issue_stage = [&](uint32_t stage, uint32_t kt128) {
            const size_t data_off = static_cast<size_t>(kt128) * 64u;
            const size_t sc_off = static_cast<size_t>(kt128) * 8u;
            cp_async_cg_16(&smem.pipe[stage].wg[lr][lswz], g_wg_base + data_off, w_src_bytes);
            cp_async_cg_16(&smem.pipe[stage].wu[lr][lswz], g_wu_base + data_off, w_src_bytes);
            cp_async_cg_16(&smem.pipe[stage].x[lr][lswz], g_x0_base + data_off, x0_src_bytes);
            cp_async_cg_16(&smem.pipe[stage].x[lr + 64u][lswz], g_x1_base + data_off, x1_src_bytes);
            if (tid < 64u) {
                if constexpr (Sc6) {
                    smem.pipe[stage].swg[tid] = sc_src_bytes
                        ? sc6_load_8_u2(g_sc_base + static_cast<size_t>(kt128) * 6u, sw_base_u8)
                        : make_uint2(0u, 0u);
                } else {
                    cp_async_ca_8(&smem.pipe[stage].swg[tid], g_sc_base + sc_off, sc_src_bytes);
                }
            } else if (tid < 128u) {
                if constexpr (Sc6) {
                    smem.pipe[stage].swu[tid - 64u] = sc_src_bytes
                        ? sc6_load_8_u2(g_sc_base + static_cast<size_t>(kt128) * 6u, sw_base_u8)
                        : make_uint2(0u, 0u);
                } else {
                    cp_async_ca_8(&smem.pipe[stage].swu[tid - 64u], g_sc_base + sc_off, sc_src_bytes);
                }
            } else {
                cp_async_ca_8(&smem.pipe[stage].sx[tid - 128u], g_sc_base + sc_off, sc_src_bytes);
            }
        };

        // 2-stage double-buffered cp.async prologue
        issue_stage(0u, 0u);
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        float dg[8][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0},
                          {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
        float du[8][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0},
                          {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};

        const bool has_hi32 = (base_n + 32u < tc);
        for (uint32_t kt = 0u; kt < num_k128; ++kt) {
            const uint32_t cur_st = kt & 1u;
            const uint32_t nxt_st = cur_st ^ 1u;
            if (kt + 1u < num_k128) {
                issue_stage(nxt_st, kt + 1u);
                cp_async_commit();
            }

            if (base_n < tc) {
                const auto& st = smem.pipe[cur_st];
                auto compute_k64 = [&](uint32_t ch_a, uint32_t ch_b, bool is_k1) {
                    const uint32_t ag0 = reinterpret_cast<const uint32_t*>(&st.wg[mr0][ch_a])[c];
                    const uint32_t ag1 = reinterpret_cast<const uint32_t*>(&st.wg[mr1][ch_a])[c];
                    const uint32_t ag2 = reinterpret_cast<const uint32_t*>(&st.wg[mr0][ch_b])[c];
                    const uint32_t ag3 = reinterpret_cast<const uint32_t*>(&st.wg[mr1][ch_b])[c];
                    const uint32_t sAg = is_k1 ? st.swg[mrs].y : st.swg[mrs].x;

                    const uint32_t au0 = reinterpret_cast<const uint32_t*>(&st.wu[mr0][ch_a])[c];
                    const uint32_t au1 = reinterpret_cast<const uint32_t*>(&st.wu[mr1][ch_a])[c];
                    const uint32_t au2 = reinterpret_cast<const uint32_t*>(&st.wu[mr0][ch_b])[c];
                    const uint32_t au3 = reinterpret_cast<const uint32_t*>(&st.wu[mr1][ch_b])[c];
                    const uint32_t sAu = is_k1 ? st.swu[mrs].y : st.swu[mrs].x;

                    const uint32_t sB0 = is_k1 ? st.sx[base_n + c * 8u + g].y : st.sx[base_n + c * 8u + g].x;
                    {
                        const uint32_t tr = base_n + g;
                        const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch_a])[c];
                        const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch_b])[c];
                        mma_m16n8k64_nvfp4_tidb<0>(dg[0], ag0, ag1, ag2, ag3, b0, b1, sAg, sB0);
                        mma_m16n8k64_nvfp4_tidb<0>(du[0], au0, au1, au2, au3, b0, b1, sAu, sB0);
                    }
                    {
                        const uint32_t tr = base_n + 8u + g;
                        const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch_a])[c];
                        const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch_b])[c];
                        mma_m16n8k64_nvfp4_tidb<1>(dg[1], ag0, ag1, ag2, ag3, b0, b1, sAg, sB0);
                        mma_m16n8k64_nvfp4_tidb<1>(du[1], au0, au1, au2, au3, b0, b1, sAu, sB0);
                    }
                    {
                        const uint32_t tr = base_n + 16u + g;
                        const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch_a])[c];
                        const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch_b])[c];
                        mma_m16n8k64_nvfp4_tidb<2>(dg[2], ag0, ag1, ag2, ag3, b0, b1, sAg, sB0);
                        mma_m16n8k64_nvfp4_tidb<2>(du[2], au0, au1, au2, au3, b0, b1, sAu, sB0);
                    }
                    {
                        const uint32_t tr = base_n + 24u + g;
                        const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch_a])[c];
                        const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch_b])[c];
                        mma_m16n8k64_nvfp4_tidb<3>(dg[3], ag0, ag1, ag2, ag3, b0, b1, sAg, sB0);
                        mma_m16n8k64_nvfp4_tidb<3>(du[3], au0, au1, au2, au3, b0, b1, sAu, sB0);
                    }
                    if (has_hi32) {
                        const uint32_t sB1 = is_k1 ? st.sx[base_n + 32u + c * 8u + g].y : st.sx[base_n + 32u + c * 8u + g].x;
                        {
                            const uint32_t tr = base_n + 32u + g;
                            const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch_a])[c];
                            const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch_b])[c];
                            mma_m16n8k64_nvfp4_tidb<0>(dg[4], ag0, ag1, ag2, ag3, b0, b1, sAg, sB1);
                            mma_m16n8k64_nvfp4_tidb<0>(du[4], au0, au1, au2, au3, b0, b1, sAu, sB1);
                        }
                        {
                            const uint32_t tr = base_n + 40u + g;
                            const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch_a])[c];
                            const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch_b])[c];
                            mma_m16n8k64_nvfp4_tidb<1>(dg[5], ag0, ag1, ag2, ag3, b0, b1, sAg, sB1);
                            mma_m16n8k64_nvfp4_tidb<1>(du[5], au0, au1, au2, au3, b0, b1, sAu, sB1);
                        }
                        {
                            const uint32_t tr = base_n + 48u + g;
                            const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch_a])[c];
                            const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch_b])[c];
                            mma_m16n8k64_nvfp4_tidb<2>(dg[6], ag0, ag1, ag2, ag3, b0, b1, sAg, sB1);
                            mma_m16n8k64_nvfp4_tidb<2>(du[6], au0, au1, au2, au3, b0, b1, sAu, sB1);
                        }
                        {
                            const uint32_t tr = base_n + 56u + g;
                            const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch_a])[c];
                            const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][ch_b])[c];
                            mma_m16n8k64_nvfp4_tidb<3>(dg[7], ag0, ag1, ag2, ag3, b0, b1, sAg, sB1);
                            mma_m16n8k64_nvfp4_tidb<3>(du[7], au0, au1, au2, au3, b0, b1, sAu, sB1);
                        }
                    }
                };
                compute_k64(0u ^ swz_g, 1u ^ swz_g, false);
                compute_k64(2u ^ swz_g, 3u ^ swz_g, true);
            }

            if (kt + 1u < num_k128) {
                cp_async_wait<0>();
            }
            __syncthreads();
        }

        // Fused Epilogue: SwiGLU + group-16/block-64 amax + hardware NVFP4 quantize for 128 tokens!
        auto swiglu_f32 = [&](float gv, float uv) -> float {
            if constexpr (HasSoftcap) {
                return gated_swiglu_act(gv, uv, gate_softcap, up_softcap);
            } else {
                return (gv / (1.0f + expf(-gv))) * uv;
            }
        };

#pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            const uint32_t col0 = base_n + s * 8u + 2u * c;
            const uint32_t col1 = col0 + 1u;
            const bool c0_ok = (col0 < tc);
            const bool c1_ok = (col1 < tc);
            const float xsc0 = c0_ok ? s_x_rsc[col0] : 0.0f;
            const float xsc1 = c1_ok ? s_x_rsc[col1] : 0.0f;
            const float gsc0 = xsc0 * g_sc2, usc0 = xsc0 * u_sc2;
            const float gsc1 = xsc1 * g_sc2, usc1 = xsc1 * u_sc2;

            dg[s][0] = (r0_ok && c0_ok) ? swiglu_f32(dg[s][0] * gsc0, du[s][0] * usc0) : 0.0f;
            dg[s][1] = (r0_ok && c1_ok) ? swiglu_f32(dg[s][1] * gsc1, du[s][1] * usc1) : 0.0f;
            dg[s][2] = (r1_ok && c0_ok) ? swiglu_f32(dg[s][2] * gsc0, du[s][2] * usc0) : 0.0f;
            dg[s][3] = (r1_ok && c1_ok) ? swiglu_f32(dg[s][3] * gsc1, du[s][3] * usc1) : 0.0f;

            float gm0 = fmaxf(fabsf(dg[s][0]), fabsf(dg[s][2]));
            float gm1 = fmaxf(fabsf(dg[s][1]), fabsf(dg[s][3]));
            gm0 = fmaxf(gm0, __shfl_xor_sync(0xffffffffu, gm0, 4));
            gm0 = fmaxf(gm0, __shfl_xor_sync(0xffffffffu, gm0, 8));
            gm0 = fmaxf(gm0, __shfl_xor_sync(0xffffffffu, gm0, 16));
            gm1 = fmaxf(gm1, __shfl_xor_sync(0xffffffffu, gm1, 4));
            gm1 = fmaxf(gm1, __shfl_xor_sync(0xffffffffu, gm1, 8));
            gm1 = fmaxf(gm1, __shfl_xor_sync(0xffffffffu, gm1, 16));
            if (g == 0u) {
                s_gmax[w_m][col0] = gm0;
                s_gmax[w_m][col1] = gm1;
            }
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && EXTENSA_HAVE_CUDA_FP4
#pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            const uint32_t col0 = base_n + s * 8u + 2u * c;
            const uint32_t col1 = col0 + 1u;

            const float v0_lo_odd = __shfl_down_sync(0xffffffffu, dg[s][0], 4);
            const float v0_hi_odd = __shfl_down_sync(0xffffffffu, dg[s][2], 4);
            const float v1_lo_odd = __shfl_down_sync(0xffffffffu, dg[s][1], 4);
            const float v1_hi_odd = __shfl_down_sync(0xffffffffu, dg[s][3], 4);

            if ((g & 1u) == 0u) {
                const uint32_t pair_idx = g >> 1;
                if (col0 < tc) {
                    const float bmax = fmaxf(fmaxf(s_gmax[0][col0], s_gmax[1][col0]),
                                             fmaxf(s_gmax[2][col0], s_gmax[3][col0]));
                    const float inv_blk = (bmax > 1e-30f) ? (1536.0f / bmax) : 0.0f;
                    const float gamax = s_gmax[w_m][col0] * inv_blk;
                    uint8_t sc_b = 0u;
                    float inv = 0.0f;
                    if (gamax > 0.0f) {
                        const __nv_fp8_e4m3 sq(fminf(gamax * (1.0f / 6.0f), 448.0f));
                        const float sf = static_cast<float>(sq);
                        sc_b = sq.__x;
                        inv = (sf > 0.0f) ? (inv_blk / sf) : 0.0f;
                    }
                    smem.epi.qdata[col0][w_m * 8u + pair_idx] = static_cast<uint8_t>(
                        __nv_cvt_float2_to_fp4x2(make_float2(dg[s][0] * inv, v0_lo_odd * inv), __NV_E2M1, cudaRoundNearest));
                    smem.epi.qdata[col0][w_m * 8u + 4u + pair_idx] = static_cast<uint8_t>(
                        __nv_cvt_float2_to_fp4x2(make_float2(dg[s][2] * inv, v0_hi_odd * inv), __NV_E2M1, cudaRoundNearest));
                    if (pair_idx == 0u) {
                        smem.epi.qsc[col0][w_m] = sc_b;
                        if (w_m == 0u) {
                            smem.epi.qblk[col0] = (bmax > 1e-30f) ? (bmax * (1.0f / 1536.0f)) : 1.0f;
                        }
                    }
                }
                if (col1 < tc) {
                    const float bmax = fmaxf(fmaxf(s_gmax[0][col1], s_gmax[1][col1]),
                                             fmaxf(s_gmax[2][col1], s_gmax[3][col1]));
                    const float inv_blk = (bmax > 1e-30f) ? (1536.0f / bmax) : 0.0f;
                    const float gamax = s_gmax[w_m][col1] * inv_blk;
                    uint8_t sc_b = 0u;
                    float inv = 0.0f;
                    if (gamax > 0.0f) {
                        const __nv_fp8_e4m3 sq(fminf(gamax * (1.0f / 6.0f), 448.0f));
                        const float sf = static_cast<float>(sq);
                        sc_b = sq.__x;
                        inv = (sf > 0.0f) ? (inv_blk / sf) : 0.0f;
                    }
                    smem.epi.qdata[col1][w_m * 8u + pair_idx] = static_cast<uint8_t>(
                        __nv_cvt_float2_to_fp4x2(make_float2(dg[s][1] * inv, v1_lo_odd * inv), __NV_E2M1, cudaRoundNearest));
                    smem.epi.qdata[col1][w_m * 8u + 4u + pair_idx] = static_cast<uint8_t>(
                        __nv_cvt_float2_to_fp4x2(make_float2(dg[s][3] * inv, v1_hi_odd * inv), __NV_E2M1, cudaRoundNearest));
                    if (pair_idx == 0u) {
                        smem.epi.qsc[col1][w_m] = sc_b;
                        if (w_m == 0u) {
                            smem.epi.qblk[col1] = (bmax > 1e-30f) ? (bmax * (1.0f / 1536.0f)) : 1.0f;
                        }
                    }
                }
            }
        }
#else
        __trap();
#endif
        __syncthreads();

        // Coalesced global stores: all 256 threads write 128 x 32B data + 128 x 4B scales + 128 x 4B block scales!
        {
            const uint32_t t = tid >> 1;
            const uint32_t half = tid & 1u;
            if (t < tc) {
                const size_t p = static_cast<size_t>(off + t0 + t);
                reinterpret_cast<uint4*>(inter_fp4_data + p * inter_data_bytes + (m0 >> 1))[half] =
                    reinterpret_cast<const uint4*>(&smem.epi.qdata[t][0])[half];
            }
        }
        if (tid < 128u) {
            if (tid < tc) {
                const size_t p = static_cast<size_t>(off + t0 + tid);
                *reinterpret_cast<uint32_t*>(inter_fp4_scales + p * inter_num_groups + (m0 >> 4)) =
                    *reinterpret_cast<const uint32_t*>(&smem.epi.qsc[tid][0]);
            }
        } else {
            const uint32_t t = tid - 128u;
            if (t < tc) {
                const size_t p = static_cast<size_t>(off + t0 + t);
                reinterpret_cast<float*>(inter_f16_blk_scales + p * inter_size)[m0 >> 6] = smem.epi.qblk[t];
            }
        }

        if (t0 + n_step < cnt) __syncthreads();
    }
}

// Ultra-wide Blackwell sm_120a W4A4 FP4 Tensor Core Down + Coalesced float2 Atomic Accumulate (BM=64, BN=128, BK=128)!
// - 256 threads (8 warps: 4M x 2N, each warp 16x64 -> 32 acc regs -> <= 80 regs, 0 spills, 3 CTAs/SM = 24 warps/SM!)
// - 2-stage cp.async pipeline (16B coalesced data + 8B scales) with 2-bit XOR SMEM swizzle (0 bank conflicts)
// - 2-deep tA/tB OMMA/FFMA ping-pong hides 100% of OMMA latency; 2-half coalesced float2 atomicAdd epilogue!
// - Requires inter_size % 128 == 0 (handles any hidden_size % 64 == 0 and any cnt >= 8!)
template <bool Sc6 = false>
__global__ void __launch_bounds__(256, 3)
nvfp4_grouped_down_accum_fp4_tc_n128_kernel(const uint8_t* const* __restrict__ unique_slots,
                                            const uint32_t* __restrict__ unique_off,
                                            const uint32_t* __restrict__ unique_cnt,
                                            const uint32_t* __restrict__ pair_tok,
                                            const float* __restrict__ pair_w,
                                            const uint8_t* __restrict__ inter_fp4_data,
                                            const uint8_t* __restrict__ inter_fp4_scales,
                                            const uint16_t* __restrict__ inter_f16_blk_scales,
                                            float* __restrict__ out,
                                            uint32_t hidden_size,
                                            uint32_t inter_size,
                                            uint64_t down_data_off,
                                            uint64_t down_scale_off,
                                            uint64_t meta_off) {
    const uint32_t u_idx = blockIdx.z;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt < 8u) return;

    const uint32_t bz = blockIdx.y;
    if (bz * 128u >= cnt) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t w_m = warp >> 1;  // 0..3 -> 16 rows/warp (1 x m16)
    const uint32_t w_n = warp & 1u;  // 0..1 -> 64 tokens/warp (8 x n8)

    const uint32_t m0 = blockIdx.x * 64u;
    const uint32_t row_data_bytes = inter_size >> 1;
    const uint32_t num_groups = inter_size >> 4;
    const uint32_t num_k64 = inter_size >> 6;
    const uint32_t num_k128 = inter_size >> 7;

    const uint8_t* slot = unique_slots[u_idx];

    // 256 threads load 1x16B of W_down (64x64B = 256 x 16B) and 2x16B of inter_fp4 (128x64B = 512 x 16B).
    const uint32_t lr = tid >> 2;        // 0..63
    const uint32_t lch = tid & 3u;       // 0..3
    const uint32_t lswz = lch ^ ((lr >> 1) & 3u);
    const bool wd_ok = (m0 + lr < hidden_size);
    const uint8_t* g_wd_base = slot + down_data_off + static_cast<size_t>(wd_ok ? (m0 + lr) : (hidden_size - 1u)) * row_data_bytes + lch * 16u;
    const int wd_src_bytes = wd_ok ? 16 : 0;

    struct PipeStage {
        uint4 wd[64][4];   // 4096 B
        uint4 in[128][4];  // 8192 B
        uint2 swd[64];     //  512 B
        uint2 sin[128];    // 1024 B
    };  // 13824 B -> 2 stages = 27648 B!
    __shared__ union {
        PipeStage pipe[2];
        float out_tile[64][68];  // 17408 B (stride 68 = 4 mod 32 -> 0 bank conflicts on writes & float2 reads!)
    } smem;
    __shared__ uint32_t s_tok[128];
    __shared__ float s_w[128];
    __shared__ float s_blk_sc[8][128];  // 4096 B -> Total SMEM = 32768 B (3 CTAs/SM = 98.3 KB <= 100 KB!)

    const uint32_t swz_g = (g >> 1) & 3u;
    const uint32_t mr0 = w_m * 16u + g;
    const uint32_t base_n = w_n * 64u;
    const uint32_t n_step = gridDim.y * 128u;

    for (uint32_t t0 = bz * 128u; t0 < cnt; t0 += n_step) {
        const uint32_t tc = (cnt - t0 < 128u) ? (cnt - t0) : 128u;
        if (tid < tc) {
            const uint32_t p = off + t0 + tid;
            const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + meta_off);
            s_tok[tid] = pair_tok[p];
            s_w[tid] = pair_w[p] * meta->down_weight_scale2;
        }
        __syncthreads();

        auto load_blk_scales = [&](uint32_t k64_chunk_base) {
#pragma unroll 1
            for (uint32_t idx = tid; idx < 1024u; idx += 256u) {
                const uint32_t t = idx >> 3;
                const uint32_t kb = idx & 7u;
                float v = 0.0f;
                if (t < tc && (k64_chunk_base + kb) < num_k64) {
                    const size_t p = static_cast<size_t>(off + t0 + t);
                    const float* bptr = reinterpret_cast<const float*>(inter_f16_blk_scales + p * inter_size);
                    v = bptr[k64_chunk_base + kb] * s_w[t];
                }
                s_blk_sc[kb][t] = v;
            }
        };

        const bool i0_ok = (lr < tc);
        const bool i1_ok = (lr + 64u < tc);
        const uint8_t* g_in0_base = inter_fp4_data + static_cast<size_t>(off + t0 + (i0_ok ? lr : 0u)) * row_data_bytes + lch * 16u;
        const size_t in1_delta = i1_ok ? (static_cast<size_t>(64u) * row_data_bytes) : 0u;
        const int i0_src_bytes = i0_ok ? 16 : 0;
        const int i1_src_bytes = i1_ok ? 16 : 0;

        const uint32_t d_sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
        const uint32_t d_base_u8 = Sc6 ? ((reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off)->sc6_bases >> 16) & 0xFFu) : 0u;
        const uint8_t* g_sc_base = nullptr;
        int sc_src_bytes = 0;
        if (tid < 64u) {
            const bool ok = (m0 + tid < hidden_size);
            g_sc_base = slot + down_scale_off + static_cast<size_t>(ok ? (m0 + tid) : (hidden_size - 1u)) * d_sc_stride;
            sc_src_bytes = ok ? 8 : 0;
        } else if (tid >= 128u) {
            const uint32_t t = tid - 128u;
            const bool ok = (t < tc);
            g_sc_base = inter_fp4_scales + static_cast<size_t>(off + t0 + (ok ? t : 0u)) * num_groups;
            sc_src_bytes = ok ? 8 : 0;
        }

        auto issue_stage = [&](uint32_t stage, uint32_t kt128) {
            const size_t data_off = static_cast<size_t>(kt128) * 64u;
            const size_t sc_off = static_cast<size_t>(kt128) * 8u;
            cp_async_cg_16(&smem.pipe[stage].wd[lr][lswz], g_wd_base + data_off, wd_src_bytes);
            cp_async_cg_16(&smem.pipe[stage].in[lr][lswz], g_in0_base + data_off, i0_src_bytes);
            cp_async_cg_16(&smem.pipe[stage].in[lr + 64u][lswz], g_in0_base + in1_delta + data_off, i1_src_bytes);
            if (tid < 64u) {
                if constexpr (Sc6) {
                    smem.pipe[stage].swd[tid] = sc_src_bytes
                        ? sc6_load_8_u2(g_sc_base + static_cast<size_t>(kt128) * 6u, d_base_u8)
                        : make_uint2(0u, 0u);
                } else {
                    cp_async_ca_8(&smem.pipe[stage].swd[tid], g_sc_base + sc_off, sc_src_bytes);
                }
            } else if (tid >= 128u) {
                cp_async_ca_8(&smem.pipe[stage].sin[tid - 128u], g_sc_base + sc_off, sc_src_bytes);
            }
        };

        load_blk_scales(0u);
        issue_stage(0u, 0u);
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        float d[8][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0},
                         {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};

        for (uint32_t kt = 0u; kt < num_k128; ++kt) {
            const uint32_t k64_base = kt * 2u;
            if (num_k64 > 8u && k64_base > 0u && (k64_base & 7u) == 0u) {
                load_blk_scales(k64_base);
                __syncthreads();
            }
            const uint32_t cur_st = kt & 1u;
            const uint32_t nxt_st = cur_st ^ 1u;
            if (kt + 1u < num_k128) {
                issue_stage(nxt_st, kt + 1u);
                cp_async_commit();
            }

            if (base_n < tc) {
                const auto& st = smem.pipe[cur_st];
#pragma unroll 1
                for (uint32_t kk = 0u; kk < 2u; ++kk) {
                    const uint32_t ch_a = (kk * 2u) ^ swz_g;
                    const uint32_t ch_b = (kk * 2u + 1u) ^ swz_g;
                    const uint32_t k_sub = (k64_base + kk) & 7u;
                    const uint32_t a0 = reinterpret_cast<const uint32_t*>(&st.wd[mr0][ch_a])[c];
                    const uint32_t a1 = reinterpret_cast<const uint32_t*>(&st.wd[mr0 + 8u][ch_a])[c];
                    const uint32_t a2 = reinterpret_cast<const uint32_t*>(&st.wd[mr0][ch_b])[c];
                    const uint32_t a3 = reinterpret_cast<const uint32_t*>(&st.wd[mr0 + 8u][ch_b])[c];
                    const uint32_t mrs = mr0 + (c & 1u) * 8u;
                    const uint32_t sA = kk ? st.swd[mrs].y : st.swd[mrs].x;

                    auto run_4 = [&](uint32_t s_off, uint32_t sB) {
                        const uint32_t n_off = base_n + s_off * 8u;
#pragma unroll
                        for (uint32_t si = 0u; si < 4u; ++si) {
                            const uint32_t tr = n_off + si * 8u + g;
                            const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.in[tr][ch_a])[c];
                            const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.in[tr][ch_b])[c];
                            float tv[4];
                            if (si == 0u) {
                                mma_m16n8k64_nvfp4_zero_c_tidb<0>(tv, a0, a1, a2, a3, b0, b1, sA, sB);
                            } else if (si == 1u) {
                                mma_m16n8k64_nvfp4_zero_c_tidb<1>(tv, a0, a1, a2, a3, b0, b1, sA, sB);
                            } else if (si == 2u) {
                                mma_m16n8k64_nvfp4_zero_c_tidb<2>(tv, a0, a1, a2, a3, b0, b1, sA, sB);
                            } else {
                                mma_m16n8k64_nvfp4_zero_c_tidb<3>(tv, a0, a1, a2, a3, b0, b1, sA, sB);
                            }
                            const float2 bs = *reinterpret_cast<const float2*>(&s_blk_sc[k_sub][n_off + si * 8u + 2u * c]);
                            const uint32_t sd = s_off + si;
                            d[sd][0] = fmaf(tv[0], bs.x, d[sd][0]);
                            d[sd][1] = fmaf(tv[1], bs.y, d[sd][1]);
                            d[sd][2] = fmaf(tv[2], bs.x, d[sd][2]);
                            d[sd][3] = fmaf(tv[3], bs.y, d[sd][3]);
                        }
                    };
                    const uint32_t sB0 = kk ? st.sin[base_n + c * 8u + g].y : st.sin[base_n + c * 8u + g].x;
                    run_4(0u, sB0);
                    if (base_n + 32u < tc) {
                        const uint32_t sB1 = kk ? st.sin[base_n + 32u + c * 8u + g].y : st.sin[base_n + 32u + c * 8u + g].x;
                        run_4(4u, sB1);
                    }
                }
            }

            if (kt + 1u < num_k128) {
                cp_async_wait<0>();
            }
            __syncthreads();
        }

        // SMEM-staged, 0-bank-conflict, full-cache-line coalesced float2 atomicAdd epilogue (2 halves of 64 tokens!).
        // 32 threads (1 full warp!) cover 64 floats via float2 -> 8 warps process 8 tokens in parallel!
#pragma unroll 1
        for (uint32_t half = 0u; half < 2u; ++half) {
            const uint32_t h_off = half * 64u;
            if (h_off >= tc) break;
            const uint32_t h_tc = (tc - h_off < 64u) ? (tc - h_off) : 64u;
            if (w_n == half) {
#pragma unroll
                for (uint32_t s = 0u; s < 8u; ++s) {
                    const uint32_t lc0 = s * 8u + 2u * c;
                    const uint32_t lc1 = lc0 + 1u;
                    smem.out_tile[lc0][mr0] = d[s][0];
                    smem.out_tile[lc1][mr0] = d[s][1];
                    smem.out_tile[lc0][mr0 + 8u] = d[s][2];
                    smem.out_tile[lc1][mr0 + 8u] = d[s][3];
                }
            }
            __syncthreads();
            const uint32_t r2_off = (tid & 31u) * 2u;  // 0, 2, ..., 62
            const uint32_t row_out = m0 + r2_off;
            if (row_out < hidden_size) {
                for (uint32_t lt = (tid >> 5); lt < h_tc; lt += 8u) {
                    const uint32_t tok = s_tok[h_off + lt];
                    const float2 v = *reinterpret_cast<const float2*>(&smem.out_tile[lt][r2_off]);
                    atomic_add_f32x2(&out[static_cast<size_t>(tok) * hidden_size + row_out], v.x, v.y);
                }
            }
            if ((h_off + 64u < tc) || (t0 + n_step < cnt)) {
                __syncthreads();
            }
        }
    }
}

// Native Blackwell sm_120a W4A4 FP4 Tensor Core Gate+Up+SwiGLU kernel for high-multiplicity prefill experts (cnt >= 32)!
// Zero FP4->FP16 weight unpacking, zero scale shuffles, 4x fewer MMA instructions & 4x less activation bandwidth!
template <bool HasSoftcap, bool Sc6 = false>
__global__ void __launch_bounds__(128)
nvfp4_grouped_gate_up_fp4_tc_n32_kernel(const uint8_t* const* __restrict__ unique_slots,
                                        const uint32_t* __restrict__ unique_off,
                                        const uint32_t* __restrict__ unique_cnt,
                                        const uint32_t* __restrict__ pair_tok,
                                        const uint8_t* __restrict__ x_fp4_data,
                                        const uint8_t* __restrict__ x_fp4_scales,
                                        const float* __restrict__ x_row_scales,
                                        uint16_t* __restrict__ inter_f16,
                                        uint32_t hidden_size,
                                        uint32_t inter_size,
                                        uint64_t gate_data_off,
                                        uint64_t gate_scale_off,
                                        uint64_t up_data_off,
                                        uint64_t up_scale_off,
                                        uint64_t meta_off,
                                        float gate_softcap = 0.0f,
                                        float up_softcap = 0.0f) {
    const uint32_t u_idx = blockIdx.y;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt < 32u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const bool is_up = (warp >= 2u);
    const uint32_t sub_w = warp & 1u;
    const uint32_t row_base = blockIdx.x * 32u + sub_w * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < inter_size);
    const bool r1_ok = (r1 < inter_size);
    const uint32_t r0_s = r0_ok ? r0 : (inter_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (inter_size - 1u);

    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t row_data_bytes = hidden_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
    const float sc2 = is_up ? meta->up_weight_scale2 : meta->gate_weight_scale2;
    const uint32_t sc_base = Sc6 ? (is_up ? ((meta->sc6_bases >> 8) & 0xFFu) : (meta->sc6_bases & 0xFFu)) : 0u;
    const uint64_t d_off = is_up ? up_data_off : gate_data_off;
    const uint64_t s_off = is_up ? up_scale_off : gate_scale_off;

    const uint32_t* w_r0 = reinterpret_cast<const uint32_t*>(slot + d_off + static_cast<size_t>(r0_s) * row_data_bytes);
    const uint8_t* s_r0_b = slot + s_off + static_cast<size_t>(r0_s) * sc_stride;
    const uint32_t* w_r1 = reinterpret_cast<const uint32_t*>(slot + d_off + static_cast<size_t>(r1_s) * row_data_bytes);
    const uint8_t* s_r1_b = slot + s_off + static_cast<size_t>(r1_s) * sc_stride;

    __shared__ uint32_t s_tok[32];
    __shared__ float s_x_rsc[32];
    __shared__ float s_up_out[32][32];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 32u) {
        const uint32_t tc = (cnt - t0 < 32u) ? (cnt - t0) : 32u;
        if (tid < tc) {
            const uint32_t tok = pair_tok[off + t0 + tid];
            s_tok[tid] = tok;
            s_x_rsc[tid] = x_row_scales[tok];
        }
        __syncthreads();

        const uint32_t* xg[4];
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t tg = s * 8u + g;
            xg[s] = (tg < tc) ? reinterpret_cast<const uint32_t*>(
                                    x_fp4_data + static_cast<size_t>(s_tok[tg]) * row_data_bytes)
                              : nullptr;
        }
        const uint32_t tok_sc_idx = c * 8u + g;
        const uint32_t* xs_ptr = (tok_sc_idx < tc)
            ? reinterpret_cast<const uint32_t*>(x_fp4_scales + static_cast<size_t>(s_tok[tok_sc_idx]) * num_groups)
            : nullptr;

        float d[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
        for (uint32_t k0 = 0; k0 < hidden_size; k0 += 64u) {
            const uint32_t u32_off = (k0 >> 3) + c;
            const uint32_t k_sf4 = k0 >> 6;
            const uint32_t a0 = w_r0[u32_off];
            const uint32_t a1 = w_r1[u32_off];
            const uint32_t a2 = w_r0[u32_off + 4u];
            const uint32_t a3 = w_r1[u32_off + 4u];
            uint32_t sA = 0u;
            if constexpr (Sc6) {
                sA = (c == 0u) ? sc6_load_4_u32(s_r0_b + k_sf4 * 3u, sc_base)
                               : ((c == 1u) ? sc6_load_4_u32(s_r1_b + k_sf4 * 3u, sc_base) : 0u);
            } else {
                sA = (c == 0u) ? reinterpret_cast<const uint32_t*>(s_r0_b)[k_sf4]
                               : ((c == 1u) ? reinterpret_cast<const uint32_t*>(s_r1_b)[k_sf4] : 0u);
            }
            const uint32_t sB = xs_ptr ? xs_ptr[k_sf4] : 0u;

            {
                const uint32_t b0 = xg[0] ? xg[0][u32_off] : 0u;
                const uint32_t b1 = xg[0] ? xg[0][u32_off + 4u] : 0u;
                mma_m16n8k64_nvfp4_tidb<0>(d[0], a0, a1, a2, a3, b0, b1, sA, sB);
            }
            if (8u < tc) {
                const uint32_t b0 = xg[1] ? xg[1][u32_off] : 0u;
                const uint32_t b1 = xg[1] ? xg[1][u32_off + 4u] : 0u;
                mma_m16n8k64_nvfp4_tidb<1>(d[1], a0, a1, a2, a3, b0, b1, sA, sB);
            }
            if (16u < tc) {
                const uint32_t b0 = xg[2] ? xg[2][u32_off] : 0u;
                const uint32_t b1 = xg[2] ? xg[2][u32_off + 4u] : 0u;
                mma_m16n8k64_nvfp4_tidb<2>(d[2], a0, a1, a2, a3, b0, b1, sA, sB);
            }
            if (24u < tc) {
                const uint32_t b0 = xg[3] ? xg[3][u32_off] : 0u;
                const uint32_t b1 = xg[3] ? xg[3][u32_off + 4u] : 0u;
                mma_m16n8k64_nvfp4_tidb<3>(d[3], a0, a1, a2, a3, b0, b1, sA, sB);
            }
        }

        const uint32_t lr0 = sub_w * 16u + g, lr1 = lr0 + 8u;
        if (is_up) {
#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint32_t col0 = s * 8u + 2u * c, col1 = col0 + 1u;
                const float rsc0 = (col0 < tc) ? (s_x_rsc[col0] * sc2) : 0.0f;
                const float rsc1 = (col1 < tc) ? (s_x_rsc[col1] * sc2) : 0.0f;
                s_up_out[lr0][col0] = d[s][0] * rsc0;
                s_up_out[lr0][col1] = d[s][1] * rsc1;
                s_up_out[lr1][col0] = d[s][2] * rsc0;
                s_up_out[lr1][col1] = d[s][3] * rsc1;
            }
        }
        __syncthreads();
        if (!is_up) {
            auto sw_f16 = [&](float gv, float uv) -> uint16_t {
                if constexpr (HasSoftcap) {
                    return f32_to_f16_clamped(gated_swiglu_act(gv, uv, gate_softcap, up_softcap));
                } else {
                    return f32_to_f16_clamped((gv / (1.0f + expf(-gv))) * uv);
                }
            };
#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint32_t col0 = s * 8u + 2u * c, col1 = col0 + 1u;
                const float rsc0 = (col0 < tc) ? (s_x_rsc[col0] * sc2) : 0.0f;
                const float rsc1 = (col1 < tc) ? (s_x_rsc[col1] * sc2) : 0.0f;
                if (r0_ok) {
                    if (col0 < tc) {
                        inter_f16[static_cast<size_t>(off + t0 + col0) * inter_size + r0] =
                            sw_f16(d[s][0] * rsc0, s_up_out[lr0][col0]);
                    }
                    if (col1 < tc) {
                        inter_f16[static_cast<size_t>(off + t0 + col1) * inter_size + r0] =
                            sw_f16(d[s][1] * rsc1, s_up_out[lr0][col1]);
                    }
                }
                if (r1_ok) {
                    if (col0 < tc) {
                        inter_f16[static_cast<size_t>(off + t0 + col0) * inter_size + r1] =
                            sw_f16(d[s][2] * rsc0, s_up_out[lr1][col0]);
                    }
                    if (col1 < tc) {
                        inter_f16[static_cast<size_t>(off + t0 + col1) * inter_size + r1] =
                            sw_f16(d[s][3] * rsc1, s_up_out[lr1][col1]);
                    }
                }
            }
        }
        if (t0 + 32u < cnt) __syncthreads();
    }
}

// Native Blackwell sm_120a W4A4 FP4 Tensor Core Down + Atomic Accumulate kernel for cnt >= 32!
template <bool Sc6 = false>
__global__ void __launch_bounds__(128)
nvfp4_grouped_down_accum_fp4_tc_n32_kernel(const uint8_t* const* __restrict__ unique_slots,
                                           const uint32_t* __restrict__ unique_off,
                                           const uint32_t* __restrict__ unique_cnt,
                                           const uint32_t* __restrict__ pair_tok,
                                           const float* __restrict__ pair_w,
                                           const uint8_t* __restrict__ inter_fp4_data,
                                           const uint8_t* __restrict__ inter_fp4_scales,
                                           const float* __restrict__ inter_row_scales,
                                           float* __restrict__ out,
                                           uint32_t hidden_size,
                                           uint32_t inter_size,
                                           uint64_t down_data_off,
                                           uint64_t down_scale_off,
                                           uint64_t meta_off) {
    const uint32_t u_idx = blockIdx.y;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt < 32u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t row_base = (blockIdx.x * 4u + warp) * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < hidden_size);
    const bool r1_ok = (r1 < hidden_size);
    const uint32_t r0_s = r0_ok ? r0 : (hidden_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (hidden_size - 1u);

    const uint32_t num_groups = inter_size >> 4;
    const uint32_t sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t row_data_bytes = inter_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
    const float d_sc2 = meta->down_weight_scale2;
    const uint32_t sc_base = Sc6 ? ((meta->sc6_bases >> 16) & 0xFFu) : 0u;

    const uint32_t* w_r0 = reinterpret_cast<const uint32_t*>(slot + down_data_off + static_cast<size_t>(r0_s) * row_data_bytes);
    const uint8_t* s_r0_b = slot + down_scale_off + static_cast<size_t>(r0_s) * sc_stride;
    const uint32_t* w_r1 = reinterpret_cast<const uint32_t*>(slot + down_data_off + static_cast<size_t>(r1_s) * row_data_bytes);
    const uint8_t* s_r1_b = slot + down_scale_off + static_cast<size_t>(r1_s) * sc_stride;

    __shared__ uint32_t s_tok[32];
    __shared__ float s_w[32];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 32u) {
        const uint32_t tc = (cnt - t0 < 32u) ? (cnt - t0) : 32u;
        if (tid < tc) {
            const uint32_t p = off + t0 + tid;
            s_tok[tid] = pair_tok[p];
            s_w[tid] = pair_w[p] * d_sc2 * inter_row_scales[p];
        }
        __syncthreads();

        const uint32_t* xg[4];
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t tg = s * 8u + g;
            xg[s] = (tg < tc) ? reinterpret_cast<const uint32_t*>(
                                    inter_fp4_data + static_cast<size_t>(off + t0 + tg) * row_data_bytes)
                              : nullptr;
        }
        const uint32_t tok_sc_idx = c * 8u + g;
        const uint32_t* xs_ptr = (tok_sc_idx < tc)
            ? reinterpret_cast<const uint32_t*>(
                  inter_fp4_scales + static_cast<size_t>(off + t0 + tok_sc_idx) * num_groups)
            : nullptr;

        float d[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
        for (uint32_t k0 = 0; k0 < inter_size; k0 += 64u) {
            const uint32_t u32_off = (k0 >> 3) + c;
            const uint32_t k_sf4 = k0 >> 6;
            const uint32_t a0 = w_r0[u32_off];
            const uint32_t a1 = w_r1[u32_off];
            const uint32_t a2 = w_r0[u32_off + 4u];
            const uint32_t a3 = w_r1[u32_off + 4u];
            uint32_t sA = 0u;
            if constexpr (Sc6) {
                sA = (c == 0u) ? sc6_load_4_u32(s_r0_b + k_sf4 * 3u, sc_base)
                               : ((c == 1u) ? sc6_load_4_u32(s_r1_b + k_sf4 * 3u, sc_base) : 0u);
            } else {
                sA = (c == 0u) ? reinterpret_cast<const uint32_t*>(s_r0_b)[k_sf4]
                               : ((c == 1u) ? reinterpret_cast<const uint32_t*>(s_r1_b)[k_sf4] : 0u);
            }
            const uint32_t sB = xs_ptr ? xs_ptr[k_sf4] : 0u;

            {
                const uint32_t b0 = xg[0] ? xg[0][u32_off] : 0u;
                const uint32_t b1 = xg[0] ? xg[0][u32_off + 4u] : 0u;
                mma_m16n8k64_nvfp4_tidb<0>(d[0], a0, a1, a2, a3, b0, b1, sA, sB);
            }
            if (8u < tc) {
                const uint32_t b0 = xg[1] ? xg[1][u32_off] : 0u;
                const uint32_t b1 = xg[1] ? xg[1][u32_off + 4u] : 0u;
                mma_m16n8k64_nvfp4_tidb<1>(d[1], a0, a1, a2, a3, b0, b1, sA, sB);
            }
            if (16u < tc) {
                const uint32_t b0 = xg[2] ? xg[2][u32_off] : 0u;
                const uint32_t b1 = xg[2] ? xg[2][u32_off + 4u] : 0u;
                mma_m16n8k64_nvfp4_tidb<2>(d[2], a0, a1, a2, a3, b0, b1, sA, sB);
            }
            if (24u < tc) {
                const uint32_t b0 = xg[3] ? xg[3][u32_off] : 0u;
                const uint32_t b1 = xg[3] ? xg[3][u32_off + 4u] : 0u;
                mma_m16n8k64_nvfp4_tidb<3>(d[3], a0, a1, a2, a3, b0, b1, sA, sB);
            }
        }

#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t col0 = s * 8u + 2u * c, col1 = col0 + 1u;
            if (r0_ok) {
                if (col0 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col0]) * hidden_size + r0], d[s][0] * s_w[col0]);
                if (col1 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col1]) * hidden_size + r0], d[s][1] * s_w[col1]);
            }
            if (r1_ok) {
                if (col0 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col0]) * hidden_size + r1], d[s][2] * s_w[col0]);
                if (col1 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col1]) * hidden_size + r1], d[s][3] * s_w[col1]);
            }
        }
        if (t0 + 32u < cnt) __syncthreads();
    }
}

// Blackwell FP16 Tensor Core grouped NVFP4 Gate + Up + SwiGLU kernel!
template <bool HasSoftcap, bool Sc6 = false>
__global__ void __launch_bounds__(128)
nvfp4_grouped_gate_up_tc_kernel(const uint8_t* const* __restrict__ unique_slots,
                                const uint32_t* __restrict__ unique_off,
                                const uint32_t* __restrict__ unique_cnt,
                                const uint32_t* __restrict__ pair_tok,
                                const float* __restrict__ x,
                                float* __restrict__ inter,
                                uint32_t hidden_size,
                                uint32_t inter_size,
                                uint64_t gate_data_off,
                                uint64_t gate_scale_off,
                                uint64_t up_data_off,
                                uint64_t up_scale_off,
                                uint64_t meta_off,
                                float gate_softcap = 0.0f,
                                float up_softcap = 0.0f) {
    const uint32_t u_idx = blockIdx.y;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const bool is_up = (warp >= 2u);
    const uint32_t sub_w = warp & 1u;
    const uint32_t row_base = blockIdx.x * 32u + sub_w * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < inter_size);
    const bool r1_ok = (r1 < inter_size);
    const uint32_t r0_s = r0_ok ? r0 : (inter_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (inter_size - 1u);

    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t row_data_bytes = hidden_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
    const float sc2 = is_up ? meta->up_weight_scale2 : meta->gate_weight_scale2;
    const uint32_t sc_base = Sc6 ? (is_up ? ((meta->sc6_bases >> 8) & 0xFFu) : (meta->sc6_bases & 0xFFu)) : 0u;
    const uint64_t d_off = is_up ? up_data_off : gate_data_off;
    const uint64_t s_off = is_up ? up_scale_off : gate_scale_off;

    const uint8_t* w_r0 = slot + d_off + static_cast<size_t>(r0_s) * row_data_bytes;
    const uint8_t* s_r0 = slot + s_off + static_cast<size_t>(r0_s) * sc_stride;
    const uint8_t* w_r1 = slot + d_off + static_cast<size_t>(r1_s) * row_data_bytes;
    const uint8_t* s_r1 = slot + s_off + static_cast<size_t>(r1_s) * sc_stride;

    __shared__ uint16_t s_x[2][8][72];
    __shared__ uint32_t s_tok[8];
    __shared__ float s_up_out[32][8];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 8u) {
        const uint32_t tc = (cnt - t0 < 8u) ? (cnt - t0) : 8u;
        if (tid < tc) s_tok[tid] = pair_tok[off + t0 + tid];
        __syncthreads();

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t stage = 0;
        uint32_t sc0_pack = 0u, sc1_pack = 0u;
        for (uint32_t k0 = 0; k0 < hidden_size; k0 += 64u) {
            const uint32_t sub = (k0 >> 6) & 3u;
            if (sub == 0u) {
                const uint32_t gbase = k0 >> 4;
                const bool in_bounds = (gbase + c * 4u + 4u <= num_groups);
                if constexpr (Sc6) {
                    const uint32_t boff = ((gbase >> 2) + c) * 3u;
                    sc0_pack = in_bounds ? sc6_load_4_u32(s_r0 + boff, sc_base) : 0u;
                    sc1_pack = in_bounds ? sc6_load_4_u32(s_r1 + boff, sc_base) : 0u;
                } else {
                    sc0_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r0 + gbase)[c] : 0u;
                    sc1_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r1 + gbase)[c] : 0u;
                }
            }
            for (uint32_t idx = tid; idx < 8u * 64u; idx += 128u) {
                const uint32_t b = idx >> 6;
                const uint32_t j = idx & 63u;
                s_x[stage][b][j] = (b < tc) ? f32_to_f16_clamped(x[static_cast<size_t>(s_tok[b]) * hidden_size + k0 + j]) : 0u;
            }
            __syncthreads();

            const uint32_t src_lane = (g << 2) | sub;
            const uint32_t s0_word = __shfl_sync(0xffffffffu, sc0_pack, src_lane);
            const uint32_t s1_word = __shfl_sync(0xffffffffu, sc1_pack, src_lane);
            const uint8_t s0_b = static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu);
            const uint8_t s1_b = static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu);

            const uint32_t grp = (k0 >> 4) + c;
            const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(s0_b)));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(s1_b)));

            const uint4* sx_ptr = reinterpret_cast<const uint4*>(&s_x[stage][g][c * 16u]);
            const uint4 xv0 = sx_ptr[0];
            const uint4 xv1 = sx_ptr[1];

            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
                xv0.x, xv0.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
                xv0.z, xv0.w);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
                xv1.x, xv1.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
                xv1.z, xv1.w);
            stage ^= 1u;
        }

        const uint32_t col0 = 2u * c;
        const uint32_t col1 = 2u * c + 1u;
        const uint32_t lr0 = sub_w * 16u + g;
        const uint32_t lr1 = lr0 + 8u;
        if (is_up) {
            s_up_out[lr0][col0] = d[0] * sc2;
            s_up_out[lr0][col1] = d[1] * sc2;
            s_up_out[lr1][col0] = d[2] * sc2;
            s_up_out[lr1][col1] = d[3] * sc2;
        }
        __syncthreads();
        if (!is_up) {
            auto swiglu_val = [&](float gv, float uv) -> float {
                if constexpr (HasSoftcap) {
                    return gated_swiglu_act(gv, uv, gate_softcap, up_softcap);
                } else {
                    return (gv / (1.0f + expf(-gv))) * uv;
                }
            };
            if (r0_ok) {
                if (col0 < tc) inter[static_cast<size_t>(off + t0 + col0) * inter_size + r0] = swiglu_val(d[0] * sc2, s_up_out[lr0][col0]);
                if (col1 < tc) inter[static_cast<size_t>(off + t0 + col1) * inter_size + r0] = swiglu_val(d[1] * sc2, s_up_out[lr0][col1]);
            }
            if (r1_ok) {
                if (col0 < tc) inter[static_cast<size_t>(off + t0 + col0) * inter_size + r1] = swiglu_val(d[2] * sc2, s_up_out[lr1][col0]);
                if (col1 < tc) inter[static_cast<size_t>(off + t0 + col1) * inter_size + r1] = swiglu_val(d[3] * sc2, s_up_out[lr1][col1]);
            }
        }
        __syncthreads();
    }
}

// Blackwell FP16 Tensor Core grouped NVFP4 Down + Atomic Accumulate kernel!
template <bool Sc6 = false>
__global__ void __launch_bounds__(128)
nvfp4_grouped_down_accum_tc_kernel(const uint8_t* const* __restrict__ unique_slots,
                                   const uint32_t* __restrict__ unique_off,
                                   const uint32_t* __restrict__ unique_cnt,
                                   const uint32_t* __restrict__ pair_tok,
                                   const float* __restrict__ pair_w,
                                   const float* __restrict__ inter,
                                   float* __restrict__ out,
                                   uint32_t hidden_size,
                                   uint32_t inter_size,
                                   uint64_t down_data_off,
                                   uint64_t down_scale_off,
                                   uint64_t meta_off) {
    const uint32_t u_idx = blockIdx.y;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t row_base = (blockIdx.x * 4u + warp) * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < hidden_size);
    const bool r1_ok = (r1 < hidden_size);
    const uint32_t r0_s = r0_ok ? r0 : (hidden_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (hidden_size - 1u);

    const uint32_t num_groups = inter_size >> 4;
    const uint32_t sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t row_data_bytes = inter_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
    const float d_sc2 = meta->down_weight_scale2;
    const uint32_t sc_base = Sc6 ? ((meta->sc6_bases >> 16) & 0xFFu) : 0u;

    const uint8_t* w_r0 = slot + down_data_off + static_cast<size_t>(r0_s) * row_data_bytes;
    const uint8_t* s_r0 = slot + down_scale_off + static_cast<size_t>(r0_s) * sc_stride;
    const uint8_t* w_r1 = slot + down_data_off + static_cast<size_t>(r1_s) * row_data_bytes;
    const uint8_t* s_r1 = slot + down_scale_off + static_cast<size_t>(r1_s) * sc_stride;

    __shared__ uint16_t s_x[2][8][72];
    __shared__ uint32_t s_tok[8];
    __shared__ float s_w[8];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 8u) {
        const uint32_t tc = (cnt - t0 < 8u) ? (cnt - t0) : 8u;
        if (tid < tc) {
            s_tok[tid] = pair_tok[off + t0 + tid];
            s_w[tid] = pair_w[off + t0 + tid] * d_sc2;
        }
        __syncthreads();

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t stage = 0;
        uint32_t sc0_pack = 0u, sc1_pack = 0u;
        for (uint32_t k0 = 0; k0 < inter_size; k0 += 64u) {
            const uint32_t sub = (k0 >> 6) & 3u;
            if (sub == 0u) {
                const uint32_t gbase = k0 >> 4;
                const bool in_bounds = (gbase + c * 4u + 4u <= num_groups);
                if constexpr (Sc6) {
                    const uint32_t boff = ((gbase >> 2) + c) * 3u;
                    sc0_pack = in_bounds ? sc6_load_4_u32(s_r0 + boff, sc_base) : 0u;
                    sc1_pack = in_bounds ? sc6_load_4_u32(s_r1 + boff, sc_base) : 0u;
                } else {
                    sc0_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r0 + gbase)[c] : 0u;
                    sc1_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r1 + gbase)[c] : 0u;
                }
            }
            for (uint32_t idx = tid; idx < 8u * 64u; idx += 128u) {
                const uint32_t b = idx >> 6;
                const uint32_t j = idx & 63u;
                s_x[stage][b][j] = (b < tc) ? f32_to_f16_clamped(inter[static_cast<size_t>(off + t0 + b) * inter_size + k0 + j]) : 0u;
            }
            __syncthreads();

            const uint32_t src_lane = (g << 2) | sub;
            const uint32_t s0_word = __shfl_sync(0xffffffffu, sc0_pack, src_lane);
            const uint32_t s1_word = __shfl_sync(0xffffffffu, sc1_pack, src_lane);
            const uint8_t s0_b = static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu);
            const uint8_t s1_b = static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu);

            const uint32_t grp = (k0 >> 4) + c;
            const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(s0_b)));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(s1_b)));

            const uint4* sx_ptr = reinterpret_cast<const uint4*>(&s_x[stage][g][c * 16u]);
            const uint4 xv0 = sx_ptr[0];
            const uint4 xv1 = sx_ptr[1];

            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
                xv0.x, xv0.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
                xv0.z, xv0.w);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
                xv1.x, xv1.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
                xv1.z, xv1.w);
            stage ^= 1u;
        }

        const uint32_t col0 = 2u * c;
        const uint32_t col1 = 2u * c + 1u;
        if (r0_ok) {
            if (col0 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col0]) * hidden_size + r0], d[0] * s_w[col0]);
            if (col1 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col1]) * hidden_size + r0], d[1] * s_w[col1]);
        }
        if (r1_ok) {
            if (col0 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col0]) * hidden_size + r1], d[2] * s_w[col0]);
            if (col1 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col1]) * hidden_size + r1], d[3] * s_w[col1]);
        }
        __syncthreads();
    }
}

// Grouped NVFP4 gate/up + SwiGLU kernel:
// Grid: (ceil(inter_size / 8), num_unique), Block: (32, 8).
// Reads gate+up NVFP4 weights ONCE per tile of up to 4 tokens routed to the same expert!
template <bool HasSoftcap, bool Sc6 = false>
__global__ void nvfp4_grouped_gate_up_kernel(const uint8_t* const* __restrict__ unique_slots,
                                             const uint32_t* __restrict__ unique_off,
                                             const uint32_t* __restrict__ unique_cnt,
                                             const uint32_t* __restrict__ pair_tok,
                                             const float* __restrict__ x,
                                             float* __restrict__ inter,
                                             uint32_t hidden_size,
                                             uint32_t inter_size,
                                             uint64_t gate_data_off,
                                             uint64_t gate_scale_off,
                                             uint64_t up_data_off,
                                             uint64_t up_scale_off,
                                             uint64_t meta_off,
                                             float gate_softcap = 0.0f,
                                             float up_softcap = 0.0f) {
    extern __shared__ float s_x[];  // 4 * hidden_size floats (32 KB for H=2048)
    const uint32_t u_idx = blockIdx.y;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;

    const uint32_t tid = threadIdx.y * 32u + threadIdx.x;
    const uint32_t row = blockIdx.x * 8u + threadIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t n_f4 = hidden_size >> 2;
    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t row_data_bytes = hidden_size >> 1;

    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
    const float g_sc2 = meta->gate_weight_scale2;
    const float u_sc2 = meta->up_weight_scale2;
    const uint32_t g_base = Sc6 ? (meta->sc6_bases & 0xFFu) : 0u;
    const uint32_t u_base = Sc6 ? ((meta->sc6_bases >> 8) & 0xFFu) : 0u;

    const uint8_t* g_data = slot + gate_data_off + static_cast<size_t>(row) * row_data_bytes;
    const uint8_t* g_scale = slot + gate_scale_off + static_cast<size_t>(row) * sc_stride;
    const uint8_t* u_data = slot + up_data_off + static_cast<size_t>(row) * row_data_bytes;
    const uint8_t* u_scale = slot + up_scale_off + static_cast<size_t>(row) * sc_stride;

    const uint4* g_v4 = reinterpret_cast<const uint4*>(g_data);
    const uint4* u_v4 = reinterpret_cast<const uint4*>(u_data);
    const uint16_t* g_s2 = reinterpret_cast<const uint16_t*>(g_scale);
    const uint16_t* u_s2 = reinterpret_cast<const uint16_t*>(u_scale);
    const uint32_t num_pairs = num_groups >> 1;

    float4* s_x4 = reinterpret_cast<float4*>(s_x);
    const float4* x_g4 = reinterpret_cast<const float4*>(x);

    for (uint32_t t0 = 0; t0 < cnt; t0 += 4u) {
        const uint32_t tc = (cnt - t0 < 4u) ? (cnt - t0) : 4u;
        for (uint32_t j = 0; j < tc; ++j) {
            const uint32_t tok = pair_tok[off + t0 + j];
            const float4* src = x_g4 + static_cast<size_t>(tok) * n_f4;
            float4* dst = s_x4 + static_cast<size_t>(j) * n_f4;
            for (uint32_t i = tid; i < n_f4; i += 256u) {
                dst[i] = src[i];
            }
        }
        __syncthreads();

        if (row < inter_size) {
            float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            for (uint32_t p = lane; p < num_pairs; p += 32u) {
                const uint4 gv = g_v4[p];
                const uint4 uv = u_v4[p];
                const uint16_t gs = Sc6 ? sc6_load_pair(g_scale, p, g_base) : g_s2[p];
                const uint16_t us = Sc6 ? sc6_load_pair(u_scale, p, u_base) : u_s2[p];
                const uint2 g0 = make_uint2(gv.x, gv.y);
                const uint2 g1 = make_uint2(gv.z, gv.w);
                const uint2 u0 = make_uint2(uv.x, uv.y);
                const uint2 u1 = make_uint2(uv.z, uv.w);
                const uint8_t gs0 = static_cast<uint8_t>(gs & 0xFFu);
                const uint8_t gs1 = static_cast<uint8_t>(gs >> 8);
                const uint8_t us0 = static_cast<uint8_t>(us & 0xFFu);
                const uint8_t us1 = static_cast<uint8_t>(us >> 8);

                for (uint32_t j = 0; j < tc; ++j) {
                    const float4* xp0 = s_x4 + static_cast<size_t>(j) * n_f4 + p * 8u;
                    const float4* xp1 = xp0 + 4u;
                    g_acc[j] += nvfp4_group16_dot_hw(g0, gs0, xp0);
                    g_acc[j] += nvfp4_group16_dot_hw(g1, gs1, xp1);
                    u_acc[j] += nvfp4_group16_dot_hw(u0, us0, xp0);
                    u_acc[j] += nvfp4_group16_dot_hw(u1, us1, xp1);
                }
            }

            for (uint32_t j = 0; j < tc; ++j) {
                const float gsum = warp_sum(g_acc[j]);
                const float usum = warp_sum(u_acc[j]);
                if (lane == 0) {
                    const float gv = gsum * g_sc2;
                    const float uv = usum * u_sc2;
                    if constexpr (HasSoftcap) {
                        inter[static_cast<size_t>(off + t0 + j) * inter_size + row] =
                            gated_swiglu_act(gv, uv, gate_softcap, up_softcap);
                    } else {
                        const float silu_g = gv / (1.0f + expf(-gv));
                        inter[static_cast<size_t>(off + t0 + j) * inter_size + row] = silu_g * uv;
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Grouped NVFP4 down projection + atomic accumulate into out[tok, row]:
// Grid: (ceil(hidden_size / 8), num_unique), Block: (32, 8).
// Reads down NVFP4 weights ONCE per tile of up to 8 tokens routed to the same expert!
template <bool Sc6 = false>
__global__ void nvfp4_grouped_down_accum_kernel(const uint8_t* const* __restrict__ unique_slots,
                                                const uint32_t* __restrict__ unique_off,
                                                const uint32_t* __restrict__ unique_cnt,
                                                const uint32_t* __restrict__ pair_tok,
                                                const float* __restrict__ pair_w,
                                                const float* __restrict__ inter,
                                                float* __restrict__ out,
                                                uint32_t hidden_size,
                                                uint32_t inter_size,
                                                uint64_t down_data_off,
                                                uint64_t down_scale_off,
                                                uint64_t meta_off) {
    extern __shared__ float s_inter[];  // 8 * inter_size floats (16 KB for inter=512)
    const uint32_t u_idx = blockIdx.y;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;

    const uint32_t tid = threadIdx.y * 32u + threadIdx.x;
    const uint32_t row = blockIdx.x * 8u + threadIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t n_f4 = inter_size >> 2;
    const uint32_t num_groups = inter_size >> 4;
    const uint32_t sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t row_data_bytes = inter_size >> 1;

    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
    const float d_sc2 = meta->down_weight_scale2;
    const uint32_t d_base = Sc6 ? ((meta->sc6_bases >> 16) & 0xFFu) : 0u;
    const uint2* d_v2 = reinterpret_cast<const uint2*>(slot + down_data_off + static_cast<size_t>(row) * row_data_bytes);
    const uint8_t* d_scale = slot + down_scale_off + static_cast<size_t>(row) * sc_stride;

    float4* sh_f4 = reinterpret_cast<float4*>(s_inter);
    const float4* in_f4 = reinterpret_cast<const float4*>(inter);

    __shared__ uint32_t s_tok[8];
    __shared__ float s_w[8];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 8u) {
        const uint32_t tc = (cnt - t0 < 8u) ? (cnt - t0) : 8u;
        if (tid < tc) {
            s_tok[tid] = pair_tok[off + t0 + tid];
            s_w[tid] = pair_w[off + t0 + tid] * d_sc2;
        }
        const uint32_t total_f4 = tc * n_f4;
        const float4* src_base = in_f4 + static_cast<size_t>(off + t0) * n_f4;
        for (uint32_t i = tid; i < total_f4; i += 256u) {
            sh_f4[i] = src_base[i];
        }
        __syncthreads();

        if (row < hidden_size) {
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t g = lane; g < num_groups; g += 32u) {
                const uint2 dv = d_v2[g];
                const uint8_t ds = Sc6 ? sc6_load_1(d_scale, g, d_base) : d_scale[g];
                for (uint32_t j = 0; j < tc; ++j) {
                    acc[j] += nvfp4_group16_dot_hw(dv, ds, sh_f4 + static_cast<size_t>(j) * n_f4 + g * 4u);
                }
            }
            for (uint32_t j = 0; j < tc; ++j) {
                const float sum = warp_sum(acc[j]);
                if (lane == 0) {
                    atomicAdd(&out[static_cast<size_t>(s_tok[j]) * hidden_size + row], sum * s_w[j]);
                }
            }
        }
        __syncthreads();
    }
}


// -----------------------------------------------------------------------------
// NVFP4 Four-over-Six dense GEMV & Blackwell FP16 Tensor Core batched GEMV
// -----------------------------------------------------------------------------
__global__ void gemv_nvfp4_warp_kernel(const uint8_t* __restrict__ w_data,
                                       const uint8_t* __restrict__ g_scales,
                                       const float* __restrict__ r_scales,
                                       const float* __restrict__ x,
                                       float* __restrict__ y,
                                       uint32_t rows,
                                       uint32_t cols) {
    const uint32_t row = blockIdx.x * 4u + threadIdx.y;
    if (row >= rows) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t num_groups = cols >> 4;
    const uint2* w_v2 = reinterpret_cast<const uint2*>(w_data + static_cast<size_t>(row) * (cols >> 1));
    const uint8_t* gs = g_scales + static_cast<size_t>(row) * num_groups;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    for (uint32_t g = lane; g < num_groups; g += 32u) {
        acc += nvfp4_group16_dot_hw(w_v2[g], gs[g], x4 + g * 4u);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        y[row] = acc * r_scales[row];
    }
}

// Blackwell W4A16 FP16 Tensor Core batched NVFP4 GEMM (exact FP16 activations + Four-over-Six NVFP4 weights!).
// Uses coalesced 16B (4x uint32) scale prefetch across 4 K-tiles + native cvt.rn.f16x2.e2m1x2 -> ~6% RMSE (2x cleaner than W4A4!).
__global__ void __launch_bounds__(128)
gemv_nvfp4_tc_batch8_large_kernel(const uint8_t* __restrict__ w_data,
                                  const uint8_t* __restrict__ g_scales,
                                  const float* __restrict__ r_scales,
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
    const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

    const uint32_t num_groups = cols >> 4;
    const uint32_t row_bytes = cols >> 1;
    const uint8_t* w_r0 = w_data + static_cast<size_t>(r0_s) * row_bytes;
    const uint8_t* w_r1 = w_data + static_cast<size_t>(r1_s) * row_bytes;
    const uint8_t* s_r0 = g_scales + static_cast<size_t>(r0_s) * num_groups;
    const uint8_t* s_r1 = g_scales + static_cast<size_t>(r1_s) * num_groups;

    __shared__ uint16_t s_x[2][8][72];
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t stage = 0;

    uint32_t sc0_pack = 0u, sc1_pack = 0u;
    for (uint32_t k0 = 0; k0 < cols; k0 += 64u) {
        const uint32_t sub = (k0 >> 6) & 3u;
        if (sub == 0u) {
            const uint32_t gbase = k0 >> 4;
            const bool in_bounds = (gbase + c * 4u + 4u <= num_groups);
            sc0_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r0 + gbase)[c] : 0u;
            sc1_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r1 + gbase)[c] : 0u;
        }
        for (uint32_t idx = tid; idx < 8u * 64u; idx += 128u) {
            const uint32_t b = idx >> 6;
            const uint32_t j = idx & 63u;
            s_x[stage][b][j] = (b < batch) ? f32_to_f16_clamped(x[static_cast<size_t>(b) * cols + k0 + j]) : 0u;
        }
        __syncthreads();

        const uint32_t src_lane = (g << 2) | sub;
        const uint32_t s0_word = __shfl_sync(0xffffffffu, sc0_pack, src_lane);
        const uint32_t s1_word = __shfl_sync(0xffffffffu, sc1_pack, src_lane);
        const uint8_t s0_b = static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu);
        const uint8_t s1_b = static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu);

        const uint32_t grp = (k0 >> 4) + c;
        const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
        const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];
        const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(s0_b)));
        const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(s1_b)));

        const uint4* sx_ptr = reinterpret_cast<const uint4*>(&s_x[stage][g][c * 16u]);
        const uint4 xv0 = sx_ptr[0];
        const uint4 xv1 = sx_ptr[1];

        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
            xv0.x, xv0.y);
        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
            xv0.z, xv0.w);
        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
            xv1.x, xv1.y);
        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
            xv1.z, xv1.w);
        stage ^= 1u;
    }

    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    if (r0_ok) {
        const float sc0 = r_scales[r0];
        if (col0 < batch) y[static_cast<size_t>(col0) * rows + r0] = d[0] * sc0;
        if (col1 < batch) y[static_cast<size_t>(col1) * rows + r0] = d[1] * sc0;
    }
    if (r1_ok) {
        const float sc1 = r_scales[r1];
        if (col0 < batch) y[static_cast<size_t>(col0) * rows + r1] = d[2] * sc1;
        if (col1 < batch) y[static_cast<size_t>(col1) * rows + r1] = d[3] * sc1;
    }
}

__global__ void __launch_bounds__(128)
gemv_nvfp4_tc_batch8_small_kernel(const uint8_t* __restrict__ w_data,
                                  const uint8_t* __restrict__ g_scales,
                                  const float* __restrict__ r_scales,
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
    const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

    const uint32_t num_groups = cols >> 4;
    const uint32_t row_bytes = cols >> 1;
    const uint8_t* w_r0 = w_data + static_cast<size_t>(r0_s) * row_bytes;
    const uint8_t* w_r1 = w_data + static_cast<size_t>(r1_s) * row_bytes;
    const uint8_t* s_r0 = g_scales + static_cast<size_t>(r0_s) * num_groups;
    const uint8_t* s_r1 = g_scales + static_cast<size_t>(r1_s) * num_groups;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    ::extensa::pdl_wait();

    auto run_k64 = [&](uint32_t k0, uint32_t s0_word, uint32_t s1_word) {
        const uint32_t grp = (k0 >> 4) + c;
        const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
        const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];
        const uint8_t s0_b = static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu);
        const uint8_t s1_b = static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu);
        const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(s0_b)));
        const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(s1_b)));

        uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
        if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + k0 + c * 16u, xv0, xv1);

        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
            xv0.x, xv0.y);
        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
            xv0.z, xv0.w);
        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
            xv1.x, xv1.y);
        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
            xv1.z, xv1.w);
    };

    if ((cols & 255u) == 0u) {
        // Coalesced 16B scale prefetch: 4 lanes c=0..3 load 16 contiguous group scales once per 256 cols!
        for (uint32_t k0 = warp * 256u; k0 < cols; k0 += 1024u) {
            const uint32_t s0_chunk = reinterpret_cast<const uint32_t*>(s_r0 + (k0 >> 4))[c];
            const uint32_t s1_chunk = reinterpret_cast<const uint32_t*>(s_r1 + (k0 >> 4))[c];
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t src_lane = (g << 2) | sub;
                const uint32_t s0_word = __shfl_sync(0xffffffffu, s0_chunk, src_lane);
                const uint32_t s1_word = __shfl_sync(0xffffffffu, s1_chunk, src_lane);
                run_k64(k0 + sub * 64u, s0_word, s1_word);
            }
        }
    } else {
        for (uint32_t k0 = warp * 64u; k0 < cols; k0 += 256u) {
            const uint32_t s0_word = *reinterpret_cast<const uint32_t*>(s_r0 + (k0 >> 4));
            const uint32_t s1_word = *reinterpret_cast<const uint32_t*>(s_r1 + (k0 >> 4));
            run_k64(k0, s0_word, s1_word);
        }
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
            const float sc0 = r_scales[r0];
            if (col0 < batch)
                y[static_cast<size_t>(col0) * rows + r0] =
                    (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0;
            if (col1 < batch)
                y[static_cast<size_t>(col1) * rows + r0] =
                    (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0;
        }
        if (r1_ok) {
            const float sc1 = r_scales[r1];
            if (col0 < batch)
                y[static_cast<size_t>(col0) * rows + r1] =
                    (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1;
            if (col1 < batch)
                y[static_cast<size_t>(col1) * rows + r1] =
                    (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1;
        }
    }
    ::extensa::pdl_trigger();
}

// Fused NVFP4 (4/6) Gate + Up + SwiGLU TC GEMV (1 <= batch <= 8, 16 rows/block, 4-warp Split-K, coalesced 16B scales):
// Reads x ONCE for both gate and up, eliminates 2 extra launches & 384 KB intermediate R/W per DFlash2 MLP layer!
__global__ void __launch_bounds__(128)
gemv_nvfp4_tc_gate_up_swiglu_kernel(const uint8_t* __restrict__ g_data,
                                    const uint8_t* __restrict__ g_gscales,
                                    const float* __restrict__ g_rscales,
                                    const uint8_t* __restrict__ u_data,
                                    const uint8_t* __restrict__ u_gscales,
                                    const float* __restrict__ u_rscales,
                                    const float* __restrict__ x,
                                    float* __restrict__ out,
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

    const uint32_t num_groups = cols >> 4;
    const uint32_t row_bytes = cols >> 1;
    const uint8_t* gw_r0 = g_data + static_cast<size_t>(r0_s) * row_bytes;
    const uint8_t* gw_r1 = g_data + static_cast<size_t>(r1_s) * row_bytes;
    const uint8_t* gs_r0 = g_gscales + static_cast<size_t>(r0_s) * num_groups;
    const uint8_t* gs_r1 = g_gscales + static_cast<size_t>(r1_s) * num_groups;
    const uint8_t* uw_r0 = u_data + static_cast<size_t>(r0_s) * row_bytes;
    const uint8_t* uw_r1 = u_data + static_cast<size_t>(r1_s) * row_bytes;
    const uint8_t* us_r0 = u_gscales + static_cast<size_t>(r0_s) * num_groups;
    const uint8_t* us_r1 = u_gscales + static_cast<size_t>(r1_s) * num_groups;

    float dg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float du[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    ::extensa::pdl_wait();

    auto run_k64 = [&](uint32_t k0, uint32_t gs0_w, uint32_t gs1_w, uint32_t us0_w, uint32_t us1_w) {
        const uint32_t grp = (k0 >> 4) + c;
        uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
        if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + k0 + c * 16u, xv0, xv1);

        {
            const uint2 u0 = reinterpret_cast<const uint2*>(gw_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(gw_r1)[grp];
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_w >> (c * 8u)) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_w >> (c * 8u)) & 0xFFu))));
            mma_m16n8k16_f16(dg,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
                xv0.x, xv0.y);
            mma_m16n8k16_f16(dg,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
                xv0.z, xv0.w);
            mma_m16n8k16_f16(dg,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
                xv1.x, xv1.y);
            mma_m16n8k16_f16(dg,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
                xv1.z, xv1.w);
        }
        {
            const uint2 u0 = reinterpret_cast<const uint2*>(uw_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(uw_r1)[grp];
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((us0_w >> (c * 8u)) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((us1_w >> (c * 8u)) & 0xFFu))));
            mma_m16n8k16_f16(du,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
                xv0.x, xv0.y);
            mma_m16n8k16_f16(du,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
                xv0.z, xv0.w);
            mma_m16n8k16_f16(du,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
                xv1.x, xv1.y);
            mma_m16n8k16_f16(du,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
                xv1.z, xv1.w);
        }
    };

    if ((cols & 255u) == 0u) {
        for (uint32_t k0 = warp * 256u; k0 < cols; k0 += 1024u) {
            const uint32_t gs0_c = reinterpret_cast<const uint32_t*>(gs_r0 + (k0 >> 4))[c];
            const uint32_t gs1_c = reinterpret_cast<const uint32_t*>(gs_r1 + (k0 >> 4))[c];
            const uint32_t us0_c = reinterpret_cast<const uint32_t*>(us_r0 + (k0 >> 4))[c];
            const uint32_t us1_c = reinterpret_cast<const uint32_t*>(us_r1 + (k0 >> 4))[c];
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t src_lane = (g << 2) | sub;
                run_k64(k0 + sub * 64u,
                        __shfl_sync(0xffffffffu, gs0_c, src_lane),
                        __shfl_sync(0xffffffffu, gs1_c, src_lane),
                        __shfl_sync(0xffffffffu, us0_c, src_lane),
                        __shfl_sync(0xffffffffu, us1_c, src_lane));
            }
        }
    } else {
        for (uint32_t k0 = warp * 64u; k0 < cols; k0 += 256u) {
            run_k64(k0,
                    *reinterpret_cast<const uint32_t*>(gs_r0 + (k0 >> 4)),
                    *reinterpret_cast<const uint32_t*>(gs_r1 + (k0 >> 4)),
                    *reinterpret_cast<const uint32_t*>(us_r0 + (k0 >> 4)),
                    *reinterpret_cast<const uint32_t*>(us_r1 + (k0 >> 4)));
        }
    }

    __shared__ float s_g[4][16][8];
    __shared__ float s_u[4][16][8];
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    s_g[warp][g][col0] = dg[0];
    s_g[warp][g][col1] = dg[1];
    s_g[warp][g + 8u][col0] = dg[2];
    s_g[warp][g + 8u][col1] = dg[3];
    s_u[warp][g][col0] = du[0];
    s_u[warp][g][col1] = du[1];
    s_u[warp][g + 8u][col0] = du[2];
    s_u[warp][g + 8u][col1] = du[3];
    __syncthreads();

    if (warp == 0) {
        auto swiglu_val = [](float gv, float uv) -> float {
            return (gv / (1.0f + expf(-gv))) * uv;
        };
        if (r0_ok) {
            const float gsc = g_rscales[r0];
            const float usc = u_rscales[r0];
            if (col0 < batch) {
                const float gv = (s_g[0][g][col0] + s_g[1][g][col0] + s_g[2][g][col0] + s_g[3][g][col0]) * gsc;
                const float uv = (s_u[0][g][col0] + s_u[1][g][col0] + s_u[2][g][col0] + s_u[3][g][col0]) * usc;
                out[static_cast<size_t>(col0) * rows + r0] = swiglu_val(gv, uv);
            }
            if (col1 < batch) {
                const float gv = (s_g[0][g][col1] + s_g[1][g][col1] + s_g[2][g][col1] + s_g[3][g][col1]) * gsc;
                const float uv = (s_u[0][g][col1] + s_u[1][g][col1] + s_u[2][g][col1] + s_u[3][g][col1]) * usc;
                out[static_cast<size_t>(col1) * rows + r0] = swiglu_val(gv, uv);
            }
        }
        if (r1_ok) {
            const float gsc = g_rscales[r1];
            const float usc = u_rscales[r1];
            if (col0 < batch) {
                const float gv = (s_g[0][g + 8u][col0] + s_g[1][g + 8u][col0] + s_g[2][g + 8u][col0] + s_g[3][g + 8u][col0]) * gsc;
                const float uv = (s_u[0][g + 8u][col0] + s_u[1][g + 8u][col0] + s_u[2][g + 8u][col0] + s_u[3][g + 8u][col0]) * usc;
                out[static_cast<size_t>(col0) * rows + r1] = swiglu_val(gv, uv);
            }
            if (col1 < batch) {
                const float gv = (s_g[0][g + 8u][col1] + s_g[1][g + 8u][col1] + s_g[2][g + 8u][col1] + s_g[3][g + 8u][col1]) * gsc;
                const float uv = (s_u[0][g + 8u][col1] + s_u[1][g + 8u][col1] + s_u[2][g + 8u][col1] + s_u[3][g + 8u][col1]) * usc;
                out[static_cast<size_t>(col1) * rows + r1] = swiglu_val(gv, uv);
            }
        }
    }
    ::extensa::pdl_trigger();
}



}  // namespace

bool nvfp4_experts_topk(const uint8_t* const* slot_ptrs_dev,
                        const float* weights_dev,
                        const float* x_dev,
                        float* inter_dev,
                        float* out_dev,
                        uint32_t topk,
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
                        float gate_softcap,
                        float up_softcap) {
    if (topk == 0) return true;
    if ((hidden_size & 15u) != 0 || (inter_size & 15u) != 0) {
        err = "nvfp4_experts_topk requires hidden/inter % 16 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const bool use_sc6 = is_sc6_scale_layout(hidden_size, inter_size,
                                             gate_scale_off, up_data_off, up_scale_off,
                                             down_data_off, down_scale_off, meta_off);
    const dim3 block(32u, 8u);
    const dim3 grid_gu((inter_size + 7u) / 8u, topk);
    const size_t smem_gu = static_cast<size_t>(hidden_size) * sizeof(float);
    const dim3 grid_d((hidden_size + 7u) / 8u);
    const size_t smem_d = static_cast<size_t>(topk) * inter_size * sizeof(float);
    auto run_topk = [&](auto sc6_tag) -> bool {
        constexpr bool Sc6 = decltype(sc6_tag)::value;
        if (gate_softcap > 0.0f || up_softcap > 0.0f) {
            nvfp4_gate_up_swiglu_kernel<true, Sc6><<<grid_gu, block, smem_gu, cs>>>(
                slot_ptrs_dev, x_dev, inter_dev, hidden_size, inter_size,
                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                gate_softcap, up_softcap);
        } else {
            nvfp4_gate_up_swiglu_kernel<false, Sc6><<<grid_gu, block, smem_gu, cs>>>(
                slot_ptrs_dev, x_dev, inter_dev, hidden_size, inter_size,
                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off);
        }
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("nvfp4_gate_up_swiglu launch: ") + cudaGetErrorString(e);
            return false;
        }
        nvfp4_down_reduce_kernel<Sc6><<<grid_d, block, smem_d, cs>>>(
            slot_ptrs_dev, weights_dev, inter_dev, out_dev, topk, hidden_size, inter_size,
            down_data_off, down_scale_off, meta_off);
        e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("nvfp4_down_reduce launch: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    };
    return use_sc6 ? run_topk(std::true_type{}) : run_topk(std::false_type{});
}

namespace {
bool s_fp4_tc_legacy_override = false;
bool s_fp4_tc_legacy_override_set = false;
std::atomic<int> g_moe_stream8_override{-1};
std::atomic<int> g_router_top8_first_override{-1};

bool is_blackwell_gpu_cached() {
    static int s_is_blackwell = -1;
    if (s_is_blackwell < 0) {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            s_is_blackwell = (prop.major >= 10) ? 1 : 0;
        } else {
            s_is_blackwell = 0;
        }
    }
    return s_is_blackwell == 1;
}
}  // namespace

void set_moe_stream8_override(int mode) {
    g_moe_stream8_override.store(mode, std::memory_order_relaxed);
}

bool moe_stream8_enabled() {
    const int ov = g_moe_stream8_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    const char* env_v = EXTENSA_ENV("EXTENSA_MOE_STREAM8");
    if (env_v != nullptr && env_v[0] != '\0') {
        return std::atoi(env_v) != 0;
    }
    return is_blackwell_gpu_cached();
}

namespace {
int moe_stream8_wave_align_mode() {
    // 1 (default): DownPar=1 (128 thr @ 8 CTAs/SM -> 1 wave for H=2048 on 26 SMs, 0 wave tail!)
    // 2: DownPar=2 (256 thr @ 4 CTAs/SM)
    // 0: DownPar=4 (legacy 512 thr @ 2 CTAs/SM)
    if (const char* env_v = EXTENSA_ENV("EXTENSA_MOE_S8_WAVE_ALIGN"); env_v != nullptr && env_v[0] != '\0') {
        const int v = std::atoi(env_v);
        if (v <= 0) return 0;
        if (v == 2) return 2;
        return 1;
    }
    return 0;
}
}  // namespace

void set_router_top8_first_override(int mode) {
    g_router_top8_first_override.store(mode, std::memory_order_relaxed);
}

bool router_top8_first_enabled() {
    const int ov = g_router_top8_first_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    const char* env_v = EXTENSA_ENV("EXTENSA_ROUTER_TOP8_FIRST");
    if (env_v != nullptr && env_v[0] != '\0') {
        return std::atoi(env_v) != 0;
    }
    return true;
}

bool moe_router_top8_fast(const float* logits_dev,
                          int32_t* ids_dev,
                          float* weights_dev,
                          uint32_t batch,
                          void* stream,
                          std::string& err) {
    if (batch == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    if (router_top8_first_enabled()) {
        moe_router_top8_first_kernel<<<batch, 32u, 0, cs>>>(logits_dev, ids_dev, weights_dev, batch);
    } else {
        moe_router_softmax_first_kernel<<<batch, 32u, 0, cs>>>(logits_dev, ids_dev, weights_dev, batch);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("moe_router_top8_fast launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

void set_prefill_fp4_tc_legacy_mode(bool legacy) {
    s_fp4_tc_legacy_override = legacy;
    s_fp4_tc_legacy_override_set = true;
}

static bool use_prefill_fp4_tc_legacy() {
    if (s_fp4_tc_legacy_override_set) return s_fp4_tc_legacy_override;
    static int s_env_legacy = -1;
    if (s_env_legacy < 0) {
        const char* env_v = std::getenv("EXTENSA_PREFILL_FP4_TC_LEGACY");
        s_env_legacy = (env_v && env_v[0] != '\0' && std::atoi(env_v) != 0) ? 1 : 0;
    }
    return s_env_legacy == 1;
}

uint32_t prefill_fp4_tc_min_cnt() {
    return use_prefill_fp4_tc_legacy() ? 32u : 8u;
}

bool prefill_fp4_tc_enabled() {
#if !EXTENSA_HAVE_CUDA_FP4
    return false;
#else
    if (const char* env_v = std::getenv("EXTENSA_PREFILL_FP4_TC"); env_v && env_v[0] != '\0') {
        if (std::atoi(env_v) == 0) return false;
    }
    static int s_is_blackwell = -1;
    if (s_is_blackwell < 0) {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            s_is_blackwell = (prop.major >= 10) ? 1 : 0;
        } else {
            s_is_blackwell = 0;
        }
    }
    return s_is_blackwell == 1;
#endif
}

bool nvfp4_experts_batch_grouped(const uint8_t* const* unique_slots_dev,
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
                                 void* stream,
                                 std::string& err,
                                 bool zero_out,
                                 uint16_t* x_f16_dev,
                                 bool x_f16_ready,
                                 const uint32_t* num_unique_dev,
                                 float gate_softcap,
                                 float up_softcap,
                                 uint8_t* x_fp4_scratch_dev,
                                 bool x_fp4_ready,
                                 uint8_t* inter_fp4_scratch_dev,
                                 uint32_t wave_total_pairs,
                                 bool wave_has_small_cnt,
                                 bool force_fp4_tc) {
    auto cs = static_cast<cudaStream_t>(stream);
    cudaError_t e = cudaSuccess;
    const bool has_softcap = (gate_softcap > 0.0f || up_softcap > 0.0f);
    const bool use_fp4_tc_req =
        (x_f16_dev != nullptr && x_fp4_scratch_dev != nullptr && inter_fp4_scratch_dev != nullptr &&
         wave_total_pairs > 0u) &&
        (force_fp4_tc || (batch >= 1024u && prefill_fp4_tc_enabled()));
    const bool use_stream8 =
        (moe_stream8_enabled() && !detail::sm61_device() && x_f16_dev != nullptr &&
         !use_fp4_tc_req && num_unique > 0u && batch >= 1u && batch <= 8u &&
         (hidden_size & 127u) == 0u && (inter_size & 127u) == 0u);
    if (zero_out && !use_stream8) {
        e = cudaMemsetAsync(out_dev, 0, static_cast<size_t>(batch) * hidden_size * sizeof(float), cs);
        if (e != cudaSuccess) {
            err = std::string("nvfp4_experts_batch_grouped memset: ") + cudaGetErrorString(e);
            return false;
        }
    }
    if (num_unique == 0 || batch == 0) return true;
    if ((hidden_size & 31u) != 0 || (inter_size & 15u) != 0) {
        err = "nvfp4_experts_batch_grouped requires hidden % 32 == 0 and inter % 16 == 0";
        return false;
    }

    if (detail::sm61_device() && x_f16_dev != nullptr && (hidden_size & 15u) == 0 && (inter_size & 15u) == 0) {
        return detail::nvfp4_experts_batch_grouped_f16_sm61(
            unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique,
            pair_tok_dev, pair_w_dev, x_dev, inter_dev, out_dev,
            batch, hidden_size, inter_size,
            gate_data_off, gate_scale_off, up_data_off, up_scale_off,
            down_data_off, down_scale_off, meta_off,
            cs, err, x_f16_dev, x_f16_ready, num_unique_dev,
            has_softcap, gate_softcap, up_softcap);
    }

    const bool use_sc6 = is_sc6_scale_layout(hidden_size, inter_size,
                                             gate_scale_off, up_data_off, up_scale_off,
                                             down_data_off, down_scale_off, meta_off);

    auto run_grouped = [&](auto sc6_tag) -> bool {
        constexpr bool Sc6 = decltype(sc6_tag)::value;
        if ((hidden_size & 63u) == 0 && (inter_size & 63u) == 0) {
            const dim3 grid_gu((inter_size + 31u) / 32u, num_unique);
            const dim3 grid_d((hidden_size + 63u) / 64u, num_unique);
            if (x_f16_dev != nullptr) {
                auto* inter_f16 = reinterpret_cast<uint16_t*>(inter_dev);
                const bool use_fp4_tc =
                    (x_fp4_scratch_dev != nullptr && inter_fp4_scratch_dev != nullptr && wave_total_pairs > 0u) &&
                    (force_fp4_tc || (batch >= 1024u && prefill_fp4_tc_enabled()));
                if (use_fp4_tc) {
                    const uint64_t x_data_b = (static_cast<uint64_t>(batch) * (hidden_size >> 1) + 255ull) & ~255ull;
                    const uint64_t x_sc_b = (static_cast<uint64_t>(batch) * (hidden_size >> 4) + 255ull) & ~255ull;
                    uint8_t* x_fp4_data = x_fp4_scratch_dev;
                    uint8_t* x_fp4_sc = x_fp4_scratch_dev + x_data_b;
                    auto* x_fp4_rsc = reinterpret_cast<float*>(x_fp4_scratch_dev + x_data_b + x_sc_b);
                    if (!x_fp4_ready) {
                        quantize_f32_rows_to_nvfp4_kernel<<<batch, 128u, 0, cs>>>(
                            x_dev, x_fp4_data, x_fp4_sc, x_fp4_rsc, hidden_size);
                        e = cudaGetLastError();
                        if (e != cudaSuccess) {
                            err = std::string("quantize_f32_rows_to_nvfp4 launch: ") + cudaGetErrorString(e);
                            return false;
                        }
                    }
                    if (wave_has_small_cnt && !x_f16_ready) {
                        const uint32_t total_x = batch * hidden_size;
                        launch_f32_to_f16_vec(x_dev, x_f16_dev, total_x, cs);
                    }

                    const uint64_t i_data_b = (static_cast<uint64_t>(wave_total_pairs) * (inter_size >> 1) + 255ull) & ~255ull;
                    const uint64_t i_sc_b = (static_cast<uint64_t>(wave_total_pairs) * (inter_size >> 4) + 255ull) & ~255ull;
                    uint8_t* inter_fp4_data = inter_fp4_scratch_dev;
                    uint8_t* inter_fp4_sc = inter_fp4_scratch_dev + i_data_b;
                    auto* inter_fp4_rsc = reinterpret_cast<float*>(inter_fp4_scratch_dev + i_data_b + i_sc_b);

                    if (use_prefill_fp4_tc_legacy()) {
                        if (has_softcap) {
                            nvfp4_grouped_gate_up_fp4_tc_n32_kernel<true, Sc6><<<grid_gu, 128u, 0, cs>>>(
                                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                                x_fp4_data, x_fp4_sc, x_fp4_rsc, inter_f16, hidden_size, inter_size,
                                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                                gate_softcap, up_softcap);
                        } else {
                            nvfp4_grouped_gate_up_fp4_tc_n32_kernel<false, Sc6><<<grid_gu, 128u, 0, cs>>>(
                                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                                x_fp4_data, x_fp4_sc, x_fp4_rsc, inter_f16, hidden_size, inter_size,
                                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off);
                        }
                        e = cudaGetLastError();
                        if (e != cudaSuccess) {
                            err = std::string("nvfp4_grouped_gate_up_fp4_tc_n32 launch: ") + cudaGetErrorString(e);
                            return false;
                        }
                        if (wave_has_small_cnt) {
                            if (has_softcap) {
                                nvfp4_grouped_gate_up_f16_tc_n32_kernel<true, 32u, Sc6><<<grid_gu, 128u, 0, cs>>>(
                                    unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                                    x_f16_dev, inter_f16, hidden_size, inter_size,
                                    gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                                    gate_softcap, up_softcap);
                            } else {
                                nvfp4_grouped_gate_up_f16_tc_n32_kernel<false, 32u, Sc6><<<grid_gu, 128u, 0, cs>>>(
                                    unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                                    x_f16_dev, inter_f16, hidden_size, inter_size,
                                    gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off);
                            }
                            e = cudaGetLastError();
                            if (e != cudaSuccess) {
                                err = std::string("nvfp4_grouped_gate_up_f16_tc_n32(small) launch: ") + cudaGetErrorString(e);
                                return false;
                            }
                        }
                        quantize_f16_rows_to_nvfp4_kernel<<<(wave_total_pairs + 3u) / 4u, 128u, 0, cs>>>(
                            inter_f16, inter_fp4_data, inter_fp4_sc, inter_fp4_rsc, wave_total_pairs, inter_size);
                        e = cudaGetLastError();
                        if (e != cudaSuccess) {
                            err = std::string("quantize_f16_rows_to_nvfp4 launch: ") + cudaGetErrorString(e);
                            return false;
                        }
                        nvfp4_grouped_down_accum_fp4_tc_n32_kernel<Sc6><<<grid_d, 128u, 0, cs>>>(
                            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
                            inter_fp4_data, inter_fp4_sc, inter_fp4_rsc, out_dev, hidden_size, inter_size,
                            down_data_off, down_scale_off, meta_off);
                        e = cudaGetLastError();
                        if (e != cudaSuccess) {
                            err = std::string("nvfp4_grouped_down_accum_fp4_tc_n32 launch: ") + cudaGetErrorString(e);
                            return false;
                        }
                        if (wave_has_small_cnt) {
                            nvfp4_grouped_down_accum_f16_tc_n32_kernel<32u, Sc6><<<grid_d, 128u, 0, cs>>>(
                                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
                                inter_f16, out_dev, hidden_size, inter_size,
                                down_data_off, down_scale_off, meta_off);
                            e = cudaGetLastError();
                            if (e != cudaSuccess) {
                                err = std::string("nvfp4_grouped_down_accum_f16_tc_n32(small) launch: ") + cudaGetErrorString(e);
                                return false;
                            }
                        }
                        return true;
                    }

                    static int s_env_n128 = -1;
                    if (s_env_n128 < 0) {
                        const char* env_v = std::getenv("EXTENSA_PREFILL_FP4_TC_N128");
                        s_env_n128 = (env_v && env_v[0] != '\0' && std::atoi(env_v) == 0) ? 0 : 1;
                    }
                    static int s_env_zipf_split = -1;
                    if (s_env_zipf_split < 0) {
                        const char* env_z = std::getenv("EXTENSA_MOE_ZIPF_SPLIT");
                        s_env_zipf_split = (env_z && env_z[0] != '\0' && std::atoi(env_z) == 0) ? 0 : 1;
                    }
                    const uint32_t avg_cnt = (wave_total_pairs + num_unique - 1u) / num_unique;
                    const uint32_t zipf_eff_cnt = (s_env_zipf_split != 0)
                        ? ((num_unique >= 4u)
                               ? std::min<uint32_t>(wave_total_pairs, std::max<uint32_t>(avg_cnt * 4u, 512u))
                               : wave_total_pairs)
                        : avg_cnt;
                    const bool use_n128 = (s_env_n128 != 0) && ((hidden_size & 127u) == 0u) && ((inter_size & 127u) == 0u) && (avg_cnt >= 96u);

                    if (use_n128) {
                        uint32_t z_split_gu = (zipf_eff_cnt + 127u) / 128u;
                        uint32_t z_split_d = (zipf_eff_cnt + 127u) / 128u;
                        if (s_env_zipf_split != 0) {
                            const uint32_t min_gu = (wave_total_pairs >= 512u) ? 4u : 1u;
                            const uint32_t min_d = (wave_total_pairs >= 512u) ? 2u : 1u;
                            z_split_gu = std::clamp<uint32_t>(z_split_gu, min_gu, 12u);
                            z_split_d = std::clamp<uint32_t>(z_split_d, min_d, 8u);
                        } else {
                            z_split_gu = std::clamp<uint32_t>(z_split_gu, 1u, 8u);
                            z_split_d = z_split_gu;
                        }
                        const dim3 grid_gu128((inter_size + 63u) / 64u, z_split_gu, num_unique);
                        const dim3 grid_d128((hidden_size + 63u) / 64u, z_split_d, num_unique);

                        if (has_softcap) {
                            nvfp4_grouped_gate_up_fp4_tc_n128_kernel<true, Sc6><<<grid_gu128, 256u, 0, cs>>>(
                                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                                x_fp4_data, x_fp4_sc, x_fp4_rsc,
                                inter_fp4_data, inter_fp4_sc, inter_f16,
                                hidden_size, inter_size,
                                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                                gate_softcap, up_softcap);
                        } else {
                            nvfp4_grouped_gate_up_fp4_tc_n128_kernel<false, Sc6><<<grid_gu128, 256u, 0, cs>>>(
                                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                                x_fp4_data, x_fp4_sc, x_fp4_rsc,
                                inter_fp4_data, inter_fp4_sc, inter_f16,
                                hidden_size, inter_size,
                                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off);
                        }
                        e = cudaGetLastError();
                        if (e != cudaSuccess) {
                            err = std::string("nvfp4_grouped_gate_up_fp4_tc_n128 launch: ") + cudaGetErrorString(e);
                            return false;
                        }
                        if (wave_has_small_cnt) {
                            if (has_softcap) {
                                nvfp4_grouped_gate_up_f16_tc_n32_kernel<true, 8u, Sc6><<<grid_gu, 128u, 0, cs>>>(
                                    unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                                    x_f16_dev, inter_f16, hidden_size, inter_size,
                                    gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                                    gate_softcap, up_softcap);
                            } else {
                                nvfp4_grouped_gate_up_f16_tc_n32_kernel<false, 8u, Sc6><<<grid_gu, 128u, 0, cs>>>(
                                    unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                                    x_f16_dev, inter_f16, hidden_size, inter_size,
                                    gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off);
                            }
                            e = cudaGetLastError();
                            if (e != cudaSuccess) {
                                err = std::string("nvfp4_grouped_gate_up_f16_tc_n32(small8) launch: ") + cudaGetErrorString(e);
                                return false;
                            }
                        }

                        nvfp4_grouped_down_accum_fp4_tc_n128_kernel<Sc6><<<grid_d128, 256u, 0, cs>>>(
                            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
                            inter_fp4_data, inter_fp4_sc, inter_f16, out_dev, hidden_size, inter_size,
                            down_data_off, down_scale_off, meta_off);
                        e = cudaGetLastError();
                        if (e != cudaSuccess) {
                            err = std::string("nvfp4_grouped_down_accum_fp4_tc_n128 launch: ") + cudaGetErrorString(e);
                            return false;
                        }
                        if (wave_has_small_cnt) {
                            nvfp4_grouped_down_accum_f16_tc_n32_kernel<8u, Sc6><<<grid_d, 128u, 0, cs>>>(
                                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
                                inter_f16, out_dev, hidden_size, inter_size,
                                down_data_off, down_scale_off, meta_off);
                            e = cudaGetLastError();
                            if (e != cudaSuccess) {
                                err = std::string("nvfp4_grouped_down_accum_f16_tc_n32(small8) launch: ") + cudaGetErrorString(e);
                                return false;
                            }
                        }
                        return true;
                    }

                    uint32_t z_split_gu = (zipf_eff_cnt + 63u) / 64u;
                    uint32_t z_split_d = (zipf_eff_cnt + 63u) / 64u;
                    if (s_env_zipf_split != 0) {
                        const uint32_t min_gu = (wave_total_pairs >= 256u) ? 4u : 1u;
                        const uint32_t min_d = (wave_total_pairs >= 256u) ? 2u : 1u;
                        z_split_gu = std::clamp<uint32_t>(z_split_gu, min_gu, 12u);
                        z_split_d = std::clamp<uint32_t>(z_split_d, min_d, 8u);
                    } else {
                        z_split_gu = std::clamp<uint32_t>(z_split_gu, 1u, 8u);
                        z_split_d = z_split_gu;
                    }
                    const dim3 grid_gu64((inter_size + 63u) / 64u, z_split_gu, num_unique);
                    const dim3 grid_d64((hidden_size + 127u) / 128u, z_split_d, num_unique);

                    if (has_softcap) {
                        nvfp4_grouped_gate_up_fp4_tc_n64_kernel<true, Sc6><<<grid_gu64, 256u, 0, cs>>>(
                            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                            x_fp4_data, x_fp4_sc, x_fp4_rsc,
                            inter_fp4_data, inter_fp4_sc, inter_f16,
                            hidden_size, inter_size,
                            gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                            gate_softcap, up_softcap);
                    } else {
                        nvfp4_grouped_gate_up_fp4_tc_n64_kernel<false, Sc6><<<grid_gu64, 256u, 0, cs>>>(
                            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                            x_fp4_data, x_fp4_sc, x_fp4_rsc,
                            inter_fp4_data, inter_fp4_sc, inter_f16,
                            hidden_size, inter_size,
                            gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off);
                    }
                    e = cudaGetLastError();
                    if (e != cudaSuccess) {
                        err = std::string("nvfp4_grouped_gate_up_fp4_tc_n64 launch: ") + cudaGetErrorString(e);
                        return false;
                    }
                    if (wave_has_small_cnt) {
                        if (has_softcap) {
                            nvfp4_grouped_gate_up_f16_tc_n32_kernel<true, 8u, Sc6><<<grid_gu, 128u, 0, cs>>>(
                                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                                x_f16_dev, inter_f16, hidden_size, inter_size,
                                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                                gate_softcap, up_softcap);
                        } else {
                            nvfp4_grouped_gate_up_f16_tc_n32_kernel<false, 8u, Sc6><<<grid_gu, 128u, 0, cs>>>(
                                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                                x_f16_dev, inter_f16, hidden_size, inter_size,
                                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off);
                        }
                        e = cudaGetLastError();
                        if (e != cudaSuccess) {
                            err = std::string("nvfp4_grouped_gate_up_f16_tc_n32(small8) launch: ") + cudaGetErrorString(e);
                            return false;
                        }
                    }

                    nvfp4_grouped_down_accum_fp4_tc_n64_kernel<Sc6><<<grid_d64, 256u, 0, cs>>>(
                        unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
                        inter_fp4_data, inter_fp4_sc, inter_f16, out_dev, hidden_size, inter_size,
                        down_data_off, down_scale_off, meta_off);
                    e = cudaGetLastError();
                    if (e != cudaSuccess) {
                        err = std::string("nvfp4_grouped_down_accum_fp4_tc_n64 launch: ") + cudaGetErrorString(e);
                        return false;
                    }
                    if (wave_has_small_cnt) {
                        nvfp4_grouped_down_accum_f16_tc_n32_kernel<8u, Sc6><<<grid_d, 128u, 0, cs>>>(
                            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
                            inter_f16, out_dev, hidden_size, inter_size,
                            down_data_off, down_scale_off, meta_off);
                        e = cudaGetLastError();
                        if (e != cudaSuccess) {
                            err = std::string("nvfp4_grouped_down_accum_f16_tc_n32(small8) launch: ") + cudaGetErrorString(e);
                            return false;
                        }
                    }
                    return true;
                }

                // Zero-barrier Direct-FP16 Blackwell TC path (~275+ GB/s, 87% GDDR7 roof!)
                if (!x_f16_ready) {
                    const uint32_t total_x = batch * hidden_size;
                    launch_f32_to_f16_vec(x_dev, x_f16_dev, total_x, cs);
                }
                if (batch >= 64u) {
                    static int s_env_zipf_f16 = -1;
                    if (s_env_zipf_f16 < 0) {
                        const char* env_z = std::getenv("EXTENSA_MOE_ZIPF_SPLIT");
                        s_env_zipf_f16 = (env_z && env_z[0] != '\0' && std::atoi(env_z) == 0) ? 0 : 1;
                    }
                    const uint32_t f16_z = (s_env_zipf_f16 != 0 && batch >= 256u) ? 4u : 1u;
                    const dim3 grid_gu_z(grid_gu.x, grid_gu.y, f16_z);
                    const dim3 grid_d_z(grid_d.x, grid_d.y, f16_z);
                    if (has_softcap) {
                        nvfp4_grouped_gate_up_f16_tc_n32_kernel<true, 0u, Sc6><<<grid_gu_z, 128u, 0, cs>>>(
                            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                            x_f16_dev, inter_f16, hidden_size, inter_size,
                            gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                            gate_softcap, up_softcap);
                    } else {
                        nvfp4_grouped_gate_up_f16_tc_n32_kernel<false, 0u, Sc6><<<grid_gu_z, 128u, 0, cs>>>(
                            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                            x_f16_dev, inter_f16, hidden_size, inter_size,
                            gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off);
                    }
                    e = cudaGetLastError();
                    if (e != cudaSuccess) {
                        err = std::string("nvfp4_grouped_gate_up_f16_tc_n32 launch: ") + cudaGetErrorString(e);
                        return false;
                    }
                    nvfp4_grouped_down_accum_f16_tc_n32_kernel<0u, Sc6><<<grid_d_z, 128u, 0, cs>>>(
                        unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
                        inter_f16, out_dev, hidden_size, inter_size,
                        down_data_off, down_scale_off, meta_off);
                    e = cudaGetLastError();
                    if (e != cudaSuccess) {
                        err = std::string("nvfp4_grouped_down_accum_f16_tc_n32 launch: ") + cudaGetErrorString(e);
                        return false;
                    }
                    return true;
                }
                if (use_stream8) {
                    const dim3 grid_gu_s8((inter_size + 7u) / 8u, num_unique);
                    const dim3 grid_d_s8((hidden_size + 15u) / 16u);
                    const bool use_sh = stream_hints_enabled();
                    const bool use_pdl_v2 = pdl_v2_enabled();
                    const int wa_mode = moe_stream8_wave_align_mode();
                    auto launch_down = [&](auto sh_tag, auto pdl_tag, auto par_tag) -> bool {
                        constexpr bool SH = decltype(sh_tag)::value;
                        constexpr bool PDL = decltype(pdl_tag)::value;
                        constexpr uint32_t DownPar = decltype(par_tag)::value;
                        constexpr uint32_t kDownThr = 4u * DownPar * 32u;
                        if constexpr (PDL) {
                            if (zero_out) {
                                return ::extensa::pdl_launch("nvfp4_grouped_down_stream8", err,
                                                             nvfp4_grouped_down_stream8_kernel<true, DownPar, SH, true, Sc6>,
                                                             grid_d_s8, dim3(kDownThr), 0, cs,
                                                             unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique, pair_tok_dev, pair_w_dev,
                                                             inter_f16, out_dev, batch, hidden_size, inter_size,
                                                             down_data_off, down_scale_off, meta_off, num_unique_dev);
                            } else {
                                return ::extensa::pdl_launch("nvfp4_grouped_down_stream8", err,
                                                             nvfp4_grouped_down_stream8_kernel<false, DownPar, SH, true, Sc6>,
                                                             grid_d_s8, dim3(kDownThr), 0, cs,
                                                             unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique, pair_tok_dev, pair_w_dev,
                                                             inter_f16, out_dev, batch, hidden_size, inter_size,
                                                             down_data_off, down_scale_off, meta_off, num_unique_dev);
                            }
                        } else {
                            if (zero_out) {
                                nvfp4_grouped_down_stream8_kernel<true, DownPar, SH, false, Sc6><<<grid_d_s8, kDownThr, 0, cs>>>(
                                    unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique, pair_tok_dev, pair_w_dev,
                                    inter_f16, out_dev, batch, hidden_size, inter_size,
                                    down_data_off, down_scale_off, meta_off, num_unique_dev);
                            } else {
                                nvfp4_grouped_down_stream8_kernel<false, DownPar, SH, false, Sc6><<<grid_d_s8, kDownThr, 0, cs>>>(
                                    unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique, pair_tok_dev, pair_w_dev,
                                    inter_f16, out_dev, batch, hidden_size, inter_size,
                                    down_data_off, down_scale_off, meta_off, num_unique_dev);
                            }
                            cudaError_t ce = cudaGetLastError();
                            if (ce != cudaSuccess) {
                                err = std::string("nvfp4_grouped_down_stream8 launch: ") + cudaGetErrorString(ce);
                                return false;
                            }
                            return true;
                        }
                    };
                    auto launch_s8 = [&](auto sh_tag, auto pdl_tag) -> bool {
                        constexpr bool SH = decltype(sh_tag)::value;
                        constexpr bool PDL = decltype(pdl_tag)::value;
                        if constexpr (PDL) {
                            if (has_softcap) {
                                if (!::extensa::pdl_launch("nvfp4_grouped_gate_up_stream8", err,
                                                           nvfp4_grouped_gate_up_stream8_kernel<true, SH, true, Sc6>,
                                                           grid_gu_s8, dim3(128u), 0, cs,
                                                           unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                                                           x_f16_dev, inter_f16, hidden_size, inter_size,
                                                           gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                                                           num_unique_dev, gate_softcap, up_softcap)) return false;
                            } else {
                                if (!::extensa::pdl_launch("nvfp4_grouped_gate_up_stream8", err,
                                                           nvfp4_grouped_gate_up_stream8_kernel<false, SH, true, Sc6>,
                                                           grid_gu_s8, dim3(128u), 0, cs,
                                                           unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                                                           x_f16_dev, inter_f16, hidden_size, inter_size,
                                                           gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                                                           num_unique_dev, 0.0f, 0.0f)) return false;
                            }
                        } else {
                            if (has_softcap) {
                                nvfp4_grouped_gate_up_stream8_kernel<true, SH, false, Sc6><<<grid_gu_s8, 128u, 0, cs>>>(
                                    unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                                    x_f16_dev, inter_f16, hidden_size, inter_size,
                                    gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off, num_unique_dev,
                                    gate_softcap, up_softcap);
                            } else {
                                nvfp4_grouped_gate_up_stream8_kernel<false, SH, false, Sc6><<<grid_gu_s8, 128u, 0, cs>>>(
                                    unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                                    x_f16_dev, inter_f16, hidden_size, inter_size,
                                    gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off, num_unique_dev);
                            }
                            cudaError_t ce = cudaGetLastError();
                            if (ce != cudaSuccess) {
                                err = std::string("nvfp4_grouped_gate_up_stream8 launch: ") + cudaGetErrorString(ce);
                                return false;
                            }
                        }
                        if (wa_mode == 1) return launch_down(sh_tag, pdl_tag, std::integral_constant<uint32_t, 1u>{});
                        if (wa_mode == 2) return launch_down(sh_tag, pdl_tag, std::integral_constant<uint32_t, 2u>{});
                        return launch_down(sh_tag, pdl_tag, std::integral_constant<uint32_t, 4u>{});
                    };
                    if (use_sh && use_pdl_v2) return launch_s8(std::true_type{}, std::true_type{});
                    if (use_sh)               return launch_s8(std::true_type{}, std::false_type{});
                    if (use_pdl_v2)           return launch_s8(std::false_type{}, std::true_type{});
                    return launch_s8(std::false_type{}, std::false_type{});
                }
                if (has_softcap) {
                    nvfp4_grouped_gate_up_f16_tc_kernel<true, Sc6><<<grid_gu, 128u, 0, cs>>>(
                        unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                        x_f16_dev, inter_f16, hidden_size, inter_size,
                        gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off, num_unique_dev,
                        gate_softcap, up_softcap);
                } else {
                    nvfp4_grouped_gate_up_f16_tc_kernel<false, Sc6><<<grid_gu, 128u, 0, cs>>>(
                        unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                        x_f16_dev, inter_f16, hidden_size, inter_size,
                        gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off, num_unique_dev);
                }
                e = cudaGetLastError();
                if (e != cudaSuccess) {
                    err = std::string("nvfp4_grouped_gate_up_f16_tc launch: ") + cudaGetErrorString(e);
                    return false;
                }
                nvfp4_grouped_down_accum_f16_tc_kernel<Sc6><<<grid_d, 128u, 0, cs>>>(
                    unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
                    inter_f16, out_dev, hidden_size, inter_size,
                    down_data_off, down_scale_off, meta_off, num_unique_dev);
                e = cudaGetLastError();
                if (e != cudaSuccess) {
                    err = std::string("nvfp4_grouped_down_accum_f16_tc launch: ") + cudaGetErrorString(e);
                    return false;
                }
                return true;
            }
            // Fallback TC path (when no x_f16 scratch is provided)
            if (has_softcap) {
                nvfp4_grouped_gate_up_tc_kernel<true, Sc6><<<grid_gu, 128u, 0, cs>>>(
                    unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                    x_dev, inter_dev, hidden_size, inter_size,
                    gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                    gate_softcap, up_softcap);
            } else {
                nvfp4_grouped_gate_up_tc_kernel<false, Sc6><<<grid_gu, 128u, 0, cs>>>(
                    unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                    x_dev, inter_dev, hidden_size, inter_size,
                    gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off);
            }
            e = cudaGetLastError();
            if (e != cudaSuccess) {
                err = std::string("nvfp4_grouped_gate_up_tc launch: ") + cudaGetErrorString(e);
                return false;
            }
            nvfp4_grouped_down_accum_tc_kernel<Sc6><<<grid_d, 128u, 0, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
                inter_dev, out_dev, hidden_size, inter_size,
                down_data_off, down_scale_off, meta_off);
            e = cudaGetLastError();
            if (e != cudaSuccess) {
                err = std::string("nvfp4_grouped_down_accum_tc launch: ") + cudaGetErrorString(e);
                return false;
            }
            return true;
        }

        const dim3 block(32u, 8u);
        const dim3 grid_gu((inter_size + 7u) / 8u, num_unique);
        const size_t smem_gu = 4ull * hidden_size * sizeof(float);  // 32 KB for H=2048
        if (has_softcap) {
            nvfp4_grouped_gate_up_kernel<true, Sc6><<<grid_gu, block, smem_gu, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                x_dev, inter_dev, hidden_size, inter_size,
                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                gate_softcap, up_softcap);
        } else {
            nvfp4_grouped_gate_up_kernel<false, Sc6><<<grid_gu, block, smem_gu, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                x_dev, inter_dev, hidden_size, inter_size,
                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off);
        }
        e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("nvfp4_grouped_gate_up launch: ") + cudaGetErrorString(e);
            return false;
        }

        const dim3 grid_d((hidden_size + 7u) / 8u, num_unique);
        const size_t smem_d = 8ull * inter_size * sizeof(float);  // 16 KB for inter=512
        nvfp4_grouped_down_accum_kernel<Sc6><<<grid_d, block, smem_d, cs>>>(
            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
            inter_dev, out_dev, hidden_size, inter_size,
            down_data_off, down_scale_off, meta_off);
        e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("nvfp4_grouped_down_accum launch: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    };
    return use_sc6 ? run_grouped(std::true_type{}) : run_grouped(std::false_type{});
}

bool gemv_nvfp4(const Nvfp4Matrix& w, const float* x_dev, float* y_dev, void* stream, std::string& err) {
    if ((w.cols & 15u) != 0) {
        err = "gemv_nvfp4 requires cols % 16 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const dim3 block(32u, 4u);
    const dim3 grid((w.rows + 3u) / 4u);
    gemv_nvfp4_warp_kernel<<<grid, block, 0, cs>>>(w.data, w.group_scales, w.row_scales, x_dev, y_dev, w.rows, w.cols);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_nvfp4 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool gemv_nvfp4_batch(const Nvfp4Matrix& w,
                      const float* x_dev,
                      float* y_dev,
                      uint32_t batch,
                      void* stream,
                      std::string& err) {
    if (batch == 0) return true;
    if (batch == 1) return gemv_nvfp4(w, x_dev, y_dev, stream, err);
    if ((w.cols & 63u) != 0) {
        err = "gemv_nvfp4_batch requires cols % 64 == 0";
        return false;
    }
    if (detail::sm61_device()) {
        return detail::gemv_nvfp4_batch_sm61(w, x_dev, y_dev, batch, stream, err);
    }
    auto cs = static_cast<cudaStream_t>(stream);
    uint32_t off = 0;
    while (off < batch) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * w.cols;
        float* yb = y_dev + static_cast<size_t>(off) * w.rows;
        if (b == 1) {
            if (!gemv_nvfp4(w, xb, yb, stream, err)) return false;
        } else if (w.rows <= 8192u && w.cols >= 256u) {
            const uint32_t grid = (w.rows + 15u) / 16u;
            if (!::extensa::pdl_launch("gemv_nvfp4_batch", err, gemv_nvfp4_tc_batch8_small_kernel,
                                       dim3(grid), dim3(128u), 0, cs,
                                       w.data, w.group_scales, w.row_scales, xb, yb, b, w.rows, w.cols)) {
                return false;
            }
        } else {
            const uint32_t grid = (w.rows + 63u) / 64u;
            gemv_nvfp4_tc_batch8_large_kernel<<<grid, 128u, 0, cs>>>(
                w.data, w.group_scales, w.row_scales, xb, yb, b, w.rows, w.cols);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) {
                err = std::string("gemv_nvfp4_batch launch: ") + cudaGetErrorString(e);
                return false;
            }
        }
        off += b;
    }
    return true;
}

bool gemv_nvfp4_multi_batch(const Nvfp4Matrix* const* ws,
                            float* const* ys,
                            uint32_t n,
                            const float* x_dev,
                            uint32_t batch,
                            void* stream,
                            std::string& err) {
    if (batch == 0u || n == 0u) return true;
    if (detail::sm61_device()) {
        bool handled = false;
        if (!detail::gemv_nvfp4_multi_batch_sm61(ws, ys, n, x_dev, batch, stream, err, handled)) return false;
        if (handled) return true;
    }
    for (uint32_t m = 0; m < n; ++m) {
        if (!gemv_nvfp4_batch(*ws[m], x_dev, ys[m], batch, stream, err)) return false;
    }
    return true;
}

bool gemv_nvfp4_gate_up_swiglu_batch(const Nvfp4Matrix& gate_w,
                                     const Nvfp4Matrix& up_w,
                                     const float* x_dev,
                                     float* out_dev,
                                     uint32_t batch,
                                     void* stream,
                                     std::string& err) {
    if (batch == 0) return true;
    if (gate_w.rows != up_w.rows || gate_w.cols != up_w.cols) {
        err = "gemv_nvfp4_gate_up_swiglu_batch shape mismatch";
        return false;
    }
    if ((gate_w.cols & 63u) != 0) {
        err = "gemv_nvfp4_gate_up_swiglu_batch requires cols % 64 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (detail::sm61_device()) {
        return detail::gemv_nvfp4_gate_up_swiglu_batch_sm61(gate_w, up_w, x_dev, out_dev, batch, cs, err);
    }
    const uint32_t grid = (gate_w.rows + 15u) / 16u;
    uint32_t off = 0;
    while (off < batch) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * gate_w.cols;
        float* ob = out_dev + static_cast<size_t>(off) * gate_w.rows;
        if (!::extensa::pdl_launch("gemv_nvfp4_gate_up_swiglu_batch", err, gemv_nvfp4_tc_gate_up_swiglu_kernel,
                                   dim3(grid), dim3(128u), 0, cs,
                                   gate_w.data, gate_w.group_scales, gate_w.row_scales,
                                   up_w.data, up_w.group_scales, up_w.row_scales,
                                   xb, ob, b, gate_w.rows, gate_w.cols)) {
            return false;
        }
        off += b;
    }
    return true;
}


}  // namespace extensa::ops
