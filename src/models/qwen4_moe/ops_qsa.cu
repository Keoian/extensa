#include "ops_common.cuh"
#include "extensa/core/env_once.hpp"

#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace extensa::models::qwen4_moe::kernels {
using namespace detail;

namespace {

__device__ __forceinline__ int32_t qsa_tree_seq_len(int32_t base_pos, uint32_t gstep,
                                                    uint32_t branch_split, const TreeSpecDesc& tree) {
    if (tree.has_branch() && gstep < tree.n_nodes) {
        return base_pos + 1 + static_cast<int32_t>(tree.depth[gstep]);
    }
    const bool is_b = (branch_split > 0u && gstep >= branch_split);
    return is_b ? (base_pos + 2 + static_cast<int32_t>(gstep - branch_split))
                : (base_pos + static_cast<int32_t>(gstep) + 1);
}

__device__ __forceinline__ int32_t qsa_tree_total_tail(int32_t base_pos, uint32_t gstep,
                                                       uint32_t branch_split, const TreeSpecDesc& tree) {
    if (tree.has_branch() && gstep < tree.n_nodes) {
        return ((base_pos + 1) & 3) + static_cast<int32_t>(tree.depth[gstep]);
    }
    const bool is_b = (branch_split > 0u && gstep >= branch_split);
    const int32_t seq_len = is_b ? (base_pos + 2 + static_cast<int32_t>(gstep - branch_split))
                                 : (base_pos + static_cast<int32_t>(gstep) + 1);
    return is_b ? (((base_pos + 1) & 3) + static_cast<int32_t>(gstep - branch_split + 1u)) : (seq_len & 3);
}

__device__ __forceinline__ int32_t qsa_tree_dense_slot(int32_t base_pos, uint32_t step, int32_t idx,
                                                       uint32_t branch_split, const TreeSpecDesc& tree) {
    if (tree.has_branch() && step < tree.n_nodes) {
        if (idx <= base_pos) return idx;
        return base_pos + static_cast<int32_t>(tree.anc(step, static_cast<uint32_t>(idx - base_pos)));
    }
    const bool is_b = (branch_split > 0u && step >= branch_split);
    return (is_b && idx > base_pos)
               ? (base_pos + static_cast<int32_t>(branch_split) + (idx - base_pos - 1))
               : idx;
}

// Phase 13B: Exact FP64 RoPE inv_freq for Qwen4 QSA (theta=1e7, n_rot=64), used ONLY when |pos| >= 262144
// so < 256K stays 100% bit-identical to the fast FP32 path with 0.00% overhead while 512K-1M hits ~1e-7!
__constant__ double kQsaRopeInvFreq64F64[32] = {
    1.00000000000000000e+00, 6.04296390238132863e-01, 3.65174127254837722e-01, 2.20673406908458991e-01,
    1.33352143216332403e-01, 8.05842187761481865e-02, 4.86967525165863113e-02, 2.94272717620928173e-02,
    1.77827941003892293e-02, 1.07460782832131743e-02, 6.49381631576211298e-03, 3.92418975848453627e-03,
    2.37137370566165538e-03, 1.43301257023696268e-03, 8.65964323360065387e-04, 5.23299114681494734e-04,
    3.16227766016837939e-04, 1.91095297497044048e-04, 1.15478198468945822e-04, 6.97830584859866353e-05,
    4.21696503428582224e-05, 2.54829674797934641e-05, 1.53992652605949185e-05, 9.30572040929699043e-06,
    5.62341325190349121e-06, 3.39820832894255927e-06, 2.05352502645714607e-06, 1.24093776075171953e-06,
    7.49894209332455848e-07, 4.53158363760081793e-07, 2.73841963426436139e-07, 1.65481709994318135e-07,
};

__device__ __forceinline__ void qsa_rope_sincos(int32_t pos,
                                                uint32_t pair,
                                                float theta_scale,
                                                float& s_ang,
                                                float& c_ang) {
    if (pos >= 262144 || pos <= -262144) {
        constexpr double kInvTwoPi = 1.59154943091895346e-01;
        constexpr double kTwoPiHi = 6.28318530717958623e+00;
        constexpr double kTwoPiLo = 2.44929359829470641e-16;
        const double inv_f = (theta_scale < 0.0f && pair < 32u)
                                 ? kQsaRopeInvFreq64F64[pair]
                                 : pow(static_cast<double>(theta_scale), static_cast<double>(pair));
        const double raw = static_cast<double>(pos) * inv_f;
        const double q = rint(raw * kInvTwoPi);
        const double red = fma(-q, kTwoPiLo, fma(-q, kTwoPiHi, raw));
        sincosf(static_cast<float>(red), &s_ang, &c_ang);
    } else {
        const float angle = static_cast<float>(pos) * qsa_rope_inv_freq(pair, theta_scale);
        sincosf(angle, &s_ang, &c_ang);
    }
}

// Quantize 256 floats in shared memory into int8_t[256] + 4 FP16 scales (1 scale per 64 dims).
__device__ __forceinline__ void quantize_256_i8_group64(const float val,
                                                        uint32_t tid,
                                                        int8_t* dst_i8,
                                                        uint16_t* dst_sc) {
    const uint32_t grp = tid >> 6;  // 0..3 (each group = 64 threads = 2 warps)
    const uint32_t lane = tid & 31u;
    const uint32_t subwarp = (tid >> 5) & 1u;
    float amax = warp_max(fabsf(val));
    __shared__ float g_max[8];
    if (lane == 0) g_max[grp * 2u + subwarp] = amax;
    __syncthreads();
    const float grp_amax = fmaxf(g_max[grp * 2u], g_max[grp * 2u + 1u]);
    const bool grp_nz = (grp_amax > 1e-30f);
    const float sc = grp_nz ? (grp_amax / 127.0f) : 1.0f;
    const float inv = grp_nz ? (127.0f / grp_amax) : 0.0f;
    const int q = __float2int_rn(val * inv);
    dst_i8[tid] = static_cast<int8_t>(max(-127, min(127, q)));
    if ((tid & 63u) == 0) {
        dst_sc[grp] = f32_to_f16(sc);
    }
}

// Sign-Magnitude Group-32 INT4 quantization: 256 threads = 8 warps = 8 groups of 32 dims!
// Bit 3 = sign, bits 0..2 = |q| in 0..7; packed 2 nibbles/byte -> 128 B + 8 FP16 scales.
// Zero __syncthreads() required (each group-32 is exactly one warp).
__device__ __forceinline__ void quantize_256_i4_group32(const float val,
                                                        uint32_t tid,
                                                        uint8_t* dst_q4,
                                                        uint16_t* dst_sc) {
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float amax = warp_max(fabsf(val));
    const __half h_sc = __float2half(fmaxf(amax * (1.0f / 7.0f), 1e-6f));
    const float sc = fmaxf(__half2float(h_sc), 1e-6f);
    if (lane == 0u) {
        dst_sc[wid] = *reinterpret_cast<const uint16_t*>(&h_sc);
    }
    const int q_s = max(-7, min(7, __float2int_rn(val / sc)));
    const uint32_t nib = static_cast<uint32_t>((q_s < 0) ? (8 | (-q_s)) : q_s);
    const uint32_t nib_hi = __shfl_down_sync(0xffffffffu, nib, 1);
    if ((tid & 1u) == 0u) {
        dst_q4[tid >> 1] = static_cast<uint8_t>((nib_hi << 4) | (nib & 0xFu));
    }
}

__device__ __forceinline__ const uint8_t* kv_layer_page_ro(QsaKvView kv, uint32_t page_id) {
    return kv.pages[page_id] + static_cast<size_t>(kv.layer_idx) * kv.layer_stride();
}
__device__ __forceinline__ uint8_t* kv_layer_page_rw(QsaKvView kv, uint32_t page_id) {
    return kv.pages[page_id] + static_cast<size_t>(kv.layer_idx) * kv.layer_stride();
}
__device__ __forceinline__ const float* kv_layer_idx_pool_ro(QsaKvView kv, uint32_t page_id) {
    if (kv.idx_pages != nullptr) {
        const uint8_t* ip = kv.idx_pages[page_id];
        if (ip != nullptr) {
            return reinterpret_cast<const float*>(ip + static_cast<size_t>(kv.layer_idx) * QsaKvView::kIdxLayerStride);
        }
    }
    return reinterpret_cast<const float*>(kv_layer_page_ro(kv, page_id) + QsaKvView::kIdxPoolOff);
}
__device__ __forceinline__ float* kv_layer_idx_pool_rw(QsaKvView kv, uint32_t page_id) {
    if (kv.idx_pages != nullptr) {
        uint8_t* ip = kv.idx_pages[page_id];
        if (ip != nullptr) {
            return reinterpret_cast<float*>(ip + static_cast<size_t>(kv.layer_idx) * QsaKvView::kIdxLayerStride);
        }
    }
    return reinterpret_cast<float*>(kv_layer_page_rw(kv, page_id) + QsaKvView::kIdxPoolOff);
}
__device__ __forceinline__ const uint8_t* kv_layer_idx_fp8_ro(QsaKvView kv, uint32_t page_id) {
    if (kv.idx_pages != nullptr) {
        const uint8_t* ip = kv.idx_pages[page_id];
        if (ip != nullptr) {
            return ip + static_cast<size_t>(kv.layer_idx) * QsaKvView::kIdxFp8LayerStride;
        }
    }
    return kv_layer_page_ro(kv, page_id) + kv.idx_pool_off();
}
__device__ __forceinline__ uint8_t* kv_layer_idx_fp8_rw(QsaKvView kv, uint32_t page_id) {
    if (kv.idx_pages != nullptr) {
        uint8_t* ip = kv.idx_pages[page_id];
        if (ip != nullptr) {
            return ip + static_cast<size_t>(kv.layer_idx) * QsaKvView::kIdxFp8LayerStride;
        }
    }
    return kv_layer_page_rw(kv, page_id) + kv.idx_pool_off();
}

// Grid: (h_q + h_kv + h_kv), Block: 256.
// Blocks 0..h_q-1: Q extract + RMSNorm + partial RoPE -> q_out[h, d].
// Blocks h_q..h_q+h_kv-1: K RMSNorm + partial RoPE -> INT8 k_cache[pos, kh].
// Blocks h_q+h_kv..h_q+2*h_kv-1: V -> INT8 v_cache[pos, kh].
__global__ void qsa_prep_qkv_rope_i8_kernel(const float* __restrict__ q_full,
                                            const float* __restrict__ k_in,
                                            const float* __restrict__ v_in,
                                            const float* __restrict__ q_norm,
                                            const float* __restrict__ k_norm,
                                            float* __restrict__ q_out,
                                            int8_t* __restrict__ k_cache,
                                            uint16_t* __restrict__ k_scales,
                                            int8_t* __restrict__ v_cache,
                                            uint16_t* __restrict__ v_scales,
                                            int32_t pos,
                                            uint32_t h_q,
                                            uint32_t h_kv,
                                            uint32_t head_dim,
                                            uint32_t n_rot,
                                            float eps,
                                            float theta_scale,
                                            QsaKvView kv,
                                            int32_t rope_delta) {
    const uint32_t bid = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    __shared__ float buf[256];
    __shared__ float smem[8];

    if (bid < h_q + h_kv) {
        const bool is_q = (bid < h_q);
        const uint32_t h = is_q ? bid : (bid - h_q);
        const float x = is_q ? q_full[static_cast<size_t>(h) * 2u * head_dim + tid]
                             : k_in[static_cast<size_t>(h) * head_dim + tid];
        float sum_sq = x * x;
        sum_sq = warp_sum(sum_sq);
        if ((tid & 31u) == 0) smem[tid >> 5] = sum_sq;
        __syncthreads();
        float total = (tid < 8u) ? smem[tid] : 0.0f;
        total = warp_sum(total);
        __shared__ float inv_rms;
        if (tid == 0) inv_rms = rsqrtf(total / static_cast<float>(head_dim) + eps);
        __syncthreads();

        const float* gamma = is_q ? q_norm : k_norm;
        buf[tid] = x * inv_rms * gamma[tid];
        __syncthreads();

        float val = buf[tid];
        const uint32_t half_rot = n_rot >> 1;
        if (tid < n_rot) {
            const uint32_t pair = (tid < half_rot) ? tid : (tid - half_rot);
            float s_ang, c_ang;
            qsa_rope_sincos(pos + rope_delta, pair, theta_scale, s_ang, c_ang);
            const float a = buf[pair];
            const float b = buf[pair + half_rot];
            val = (tid < half_rot) ? (a * c_ang - b * s_ang) : (a * s_ang + b * c_ang);
        }

        if (is_q) {
            q_out[static_cast<size_t>(h) * head_dim + tid] = val;
        } else if (kv.pages != nullptr) {
            const uint32_t upos = static_cast<uint32_t>(pos);
            uint8_t* pg = kv_layer_page_rw(kv, upos >> QsaKvView::kPageShift);
            const size_t row_idx = static_cast<size_t>(upos & QsaKvView::kPageMask) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        pg + QsaKvView::kQ4KDataOff + row_idx * (head_dim >> 1),
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kQ4KScaleOff) + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid,
                                        reinterpret_cast<int8_t*>(pg + QsaKvView::kKDataOff) + row_idx * head_dim,
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kKScaleOff) + row_idx * 4u);
            }
        } else {
            const size_t row_idx = static_cast<size_t>(pos) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        reinterpret_cast<uint8_t*>(k_cache) + row_idx * (head_dim >> 1),
                                        k_scales + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid, k_cache + row_idx * head_dim, k_scales + row_idx * 4u);
            }
        }
    } else {
        const uint32_t h = bid - (h_q + h_kv);
        const float val = v_in[static_cast<size_t>(h) * head_dim + tid];
        if (kv.pages != nullptr) {
            const uint32_t upos = static_cast<uint32_t>(pos);
            uint8_t* pg = kv_layer_page_rw(kv, upos >> QsaKvView::kPageShift);
            const size_t row_idx = static_cast<size_t>(upos & QsaKvView::kPageMask) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        pg + QsaKvView::kQ4VDataOff + row_idx * (head_dim >> 1),
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kQ4VScaleOff) + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid,
                                        reinterpret_cast<int8_t*>(pg + QsaKvView::kVDataOff) + row_idx * head_dim,
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kVScaleOff) + row_idx * 4u);
            }
        } else {
            const size_t row_idx = static_cast<size_t>(pos) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        reinterpret_cast<uint8_t*>(v_cache) + row_idx * (head_dim >> 1),
                                        v_scales + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid, v_cache + row_idx * head_dim, v_scales + row_idx * 4u);
            }
        }
    }
}

// Batched QSA prep across `batch` tokens in ONE launch: Grid (h_q + 2*h_kv, batch), Block 256.
__global__ void qsa_prep_qkv_rope_i8_window_kernel(const float* __restrict__ q_full_all,
                                                   const float* __restrict__ k_in_all,
                                                   const float* __restrict__ v_in_all,
                                                   const float* __restrict__ q_norm,
                                                   const float* __restrict__ k_norm,
                                                   float* __restrict__ q_out_all,
                                                   int8_t* __restrict__ k_cache,
                                                   uint16_t* __restrict__ k_scales,
                                                   int8_t* __restrict__ v_cache,
                                                   uint16_t* __restrict__ v_scales,
                                                   int32_t base_pos,
                                                   uint32_t h_q,
                                                   uint32_t h_kv,
                                                   uint32_t head_dim,
                                                   uint32_t n_rot,
                                                   float eps,
                                                   float theta_scale,
                                                   QsaKvView kv,
                                                   uint32_t branch_split,
                                                   int32_t rope_delta,
                                                   const int32_t* __restrict__ mrope_pos_3d_all,
                                                   TreeSpecDesc tree,
                                                   const int32_t* __restrict__ base_pos_dev = nullptr) {
    if (base_pos_dev != nullptr) base_pos = *base_pos_dev;
    const uint32_t bid = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const int32_t pos = base_pos + static_cast<int32_t>(t);
    const int32_t rope_pos = qsa_tree_seq_len(base_pos, t, branch_split, tree) - 1;
    const float* q_full = q_full_all + static_cast<size_t>(t) * h_q * 2u * head_dim;
    const float* k_in = k_in_all + static_cast<size_t>(t) * h_kv * head_dim;
    const float* v_in = v_in_all + static_cast<size_t>(t) * h_kv * head_dim;
    float* q_out = q_out_all + static_cast<size_t>(t) * h_q * head_dim;

    __shared__ float buf[256];
    __shared__ float smem[8];
    const float* gamma = (bid < h_q) ? q_norm : ((bid < h_q + h_kv) ? k_norm : nullptr);
    const float g_val = (gamma != nullptr) ? gamma[tid] : 0.0f;
    pdl_wait();

    if (bid < h_q + h_kv) {
        const bool is_q = (bid < h_q);
        const uint32_t h = is_q ? bid : (bid - h_q);
        const float x = is_q ? q_full[static_cast<size_t>(h) * 2u * head_dim + tid]
                             : k_in[static_cast<size_t>(h) * head_dim + tid];
        float sum_sq = warp_sum(x * x);
        if ((tid & 31u) == 0) smem[tid >> 5] = sum_sq;
        __syncthreads();
        float total = (tid < 8u) ? smem[tid] : 0.0f;
        total = warp_sum(total);
        __shared__ float inv_rms;
        if (tid == 0) inv_rms = rsqrtf(total / static_cast<float>(head_dim) + eps);
        __syncthreads();

        buf[tid] = x * inv_rms * g_val;
        __syncthreads();

        float val = buf[tid];
        const uint32_t half_rot = n_rot >> 1;
        if (tid < n_rot) {
            const uint32_t pair = (tid < half_rot) ? tid : (tid - half_rot);
            const int32_t p_axis = (mrope_pos_3d_all != nullptr)
                                       ? mrope_pos_3d_all[static_cast<size_t>(rope_pos) * 3u + (pair % 3u)]
                                       : (rope_pos + rope_delta);
            float s_ang, c_ang;
            qsa_rope_sincos(p_axis, pair, theta_scale, s_ang, c_ang);
            const float a = buf[pair];
            const float b = buf[pair + half_rot];
            val = (tid < half_rot) ? (a * c_ang - b * s_ang) : (a * s_ang + b * c_ang);
        }

        if (is_q) {
            q_out[static_cast<size_t>(h) * head_dim + tid] = val;
        } else if (kv.pages != nullptr) {
            const uint32_t upos = static_cast<uint32_t>(pos);
            uint8_t* pg = kv_layer_page_rw(kv, upos >> QsaKvView::kPageShift);
            const size_t row_idx = static_cast<size_t>(upos & QsaKvView::kPageMask) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        pg + QsaKvView::kQ4KDataOff + row_idx * (head_dim >> 1),
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kQ4KScaleOff) + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid,
                                        reinterpret_cast<int8_t*>(pg + QsaKvView::kKDataOff) + row_idx * head_dim,
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kKScaleOff) + row_idx * 4u);
            }
        } else {
            const size_t row_idx = static_cast<size_t>(pos) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        reinterpret_cast<uint8_t*>(k_cache) + row_idx * (head_dim >> 1),
                                        k_scales + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid, k_cache + row_idx * head_dim, k_scales + row_idx * 4u);
            }
        }
    } else {
        const uint32_t h = bid - (h_q + h_kv);
        const float val = v_in[static_cast<size_t>(h) * head_dim + tid];
        if (kv.pages != nullptr) {
            const uint32_t upos = static_cast<uint32_t>(pos);
            uint8_t* pg = kv_layer_page_rw(kv, upos >> QsaKvView::kPageShift);
            const size_t row_idx = static_cast<size_t>(upos & QsaKvView::kPageMask) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        pg + QsaKvView::kQ4VDataOff + row_idx * (head_dim >> 1),
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kQ4VScaleOff) + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid,
                                        reinterpret_cast<int8_t*>(pg + QsaKvView::kVDataOff) + row_idx * head_dim,
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kVScaleOff) + row_idx * 4u);
            }
        } else {
            const size_t row_idx = static_cast<size_t>(pos) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        reinterpret_cast<uint8_t*>(v_cache) + row_idx * (head_dim >> 1),
                                        v_scales + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid, v_cache + row_idx * head_dim, v_scales + row_idx * 4u);
            }
        }
    }
    pdl_trigger();
}

__device__ __forceinline__ uint16_t qsa_f32_to_bf16(float v) {
    const __nv_bfloat16 b = __float2bfloat16(v);
    return *reinterpret_cast<const uint16_t*>(&b);
}

__device__ __forceinline__ float qsa_fast_sigmoidf(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

// Phase 8A: Prefill QSA prep reading compact BF16 q_full [batch, h_q, 2, head_dim], emitting pre-quantized
// FP8-E4M3 Q [batch, h_q, head_dim] + per-head FP32 scales [batch, h_q] and writing INT4/INT8 K/V cache!
// Cuts Q+gate DRAM read 2x and Q write+read 4x, and removes Q quantization from attention CTAs.
__global__ void qsa_prep_qkv_rope_bf16q_fp8_window_kernel(const uint16_t* __restrict__ q_full_bf16_all,
                                                          const float* __restrict__ k_in_all,
                                                          const float* __restrict__ v_in_all,
                                                          const float* __restrict__ q_norm,
                                                          const float* __restrict__ k_norm,
                                                          uint8_t* __restrict__ q_fp8_out_all,
                                                          float* __restrict__ q_sc_out_all,
                                                          int8_t* __restrict__ k_cache,
                                                          uint16_t* __restrict__ k_scales,
                                                          int8_t* __restrict__ v_cache,
                                                          uint16_t* __restrict__ v_scales,
                                                          int32_t base_pos,
                                                          uint32_t h_q,
                                                          uint32_t h_kv,
                                                          uint32_t head_dim,
                                                          uint32_t n_rot,
                                                          float eps,
                                                          float theta_scale,
                                                          QsaKvView kv,
                                                          int32_t rope_delta,
                                                          const int32_t* __restrict__ mrope_pos_3d_all) {
    const uint32_t bid = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const int32_t pos = base_pos + static_cast<int32_t>(t);
    const uint16_t* q_full = q_full_bf16_all + static_cast<size_t>(t) * h_q * 2u * head_dim;
    const float* k_in = k_in_all + static_cast<size_t>(t) * h_kv * head_dim;
    const float* v_in = v_in_all + static_cast<size_t>(t) * h_kv * head_dim;

    __shared__ float buf[256];
    __shared__ float smem[8];

    if (bid < h_q + h_kv) {
        const bool is_q = (bid < h_q);
        const uint32_t h = is_q ? bid : (bid - h_q);
        const float* gamma = is_q ? q_norm : k_norm;
        const float g_val = gamma[tid];
        const float x = is_q ? bf16_to_f32(q_full[static_cast<size_t>(h) * 2u * head_dim + tid])
                             : k_in[static_cast<size_t>(h) * head_dim + tid];
        float sum_sq = warp_sum(x * x);
        if ((tid & 31u) == 0u) smem[tid >> 5] = sum_sq;
        __syncthreads();
        float total = (tid < 8u) ? smem[tid] : 0.0f;
        total = warp_sum(total);
        __shared__ float inv_rms;
        if (tid == 0u) inv_rms = rsqrtf(total / static_cast<float>(head_dim) + eps);
        __syncthreads();

        buf[tid] = x * inv_rms * g_val;
        __syncthreads();

        float val = buf[tid];
        const uint32_t half_rot = n_rot >> 1;
        if (tid < n_rot) {
            const uint32_t pair = (tid < half_rot) ? tid : (tid - half_rot);
            const int32_t p_axis = (mrope_pos_3d_all != nullptr)
                                       ? mrope_pos_3d_all[static_cast<size_t>(pos) * 3u + (pair % 3u)]
                                       : (pos + rope_delta);
            float s_ang, c_ang;
            qsa_rope_sincos(p_axis, pair, theta_scale, s_ang, c_ang);
            const float a = buf[pair];
            const float b = buf[pair + half_rot];
            val = (tid < half_rot) ? (a * c_ang - b * s_ang) : (a * s_ang + b * c_ang);
        }

        if (is_q) {
            const float wm = warp_max(fabsf(val));
            if ((tid & 31u) == 0u) smem[tid >> 5] = wm;
            __syncthreads();
            float qm = (tid < 8u) ? smem[tid] : 0.0f;
            qm = warp_max(qm);
            __shared__ float s_inv_qsc;
            if (tid == 0u) {
                const float qsc = fmaxf(qm * (1.0f / 448.0f), 1e-12f);
                q_sc_out_all[static_cast<size_t>(t) * h_q + h] = qsc;
                s_inv_qsc = 1.0f / qsc;
            }
            __syncthreads();
            q_fp8_out_all[(static_cast<size_t>(t) * h_q + h) * head_dim + tid] =
                static_cast<uint8_t>(__nv_cvt_float_to_fp8(val * s_inv_qsc, __NV_SATFINITE, __NV_E4M3));
        } else if (kv.pages != nullptr) {
            const uint32_t upos = static_cast<uint32_t>(pos);
            uint8_t* pg = kv_layer_page_rw(kv, upos >> QsaKvView::kPageShift);
            const size_t row_idx = static_cast<size_t>(upos & QsaKvView::kPageMask) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        pg + QsaKvView::kQ4KDataOff + row_idx * (head_dim >> 1),
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kQ4KScaleOff) + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid,
                                        reinterpret_cast<int8_t*>(pg + QsaKvView::kKDataOff) + row_idx * head_dim,
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kKScaleOff) + row_idx * 4u);
            }
        } else {
            const size_t row_idx = static_cast<size_t>(pos) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        reinterpret_cast<uint8_t*>(k_cache) + row_idx * (head_dim >> 1),
                                        k_scales + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid, k_cache + row_idx * head_dim, k_scales + row_idx * 4u);
            }
        }
    } else {
        const uint32_t h = bid - (h_q + h_kv);
        const float val = v_in[static_cast<size_t>(h) * head_dim + tid];
        if (kv.pages != nullptr) {
            const uint32_t upos = static_cast<uint32_t>(pos);
            uint8_t* pg = kv_layer_page_rw(kv, upos >> QsaKvView::kPageShift);
            const size_t row_idx = static_cast<size_t>(upos & QsaKvView::kPageMask) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        pg + QsaKvView::kQ4VDataOff + row_idx * (head_dim >> 1),
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kQ4VScaleOff) + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid,
                                        reinterpret_cast<int8_t*>(pg + QsaKvView::kVDataOff) + row_idx * head_dim,
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kVScaleOff) + row_idx * 4u);
            }
        } else {
            const size_t row_idx = static_cast<size_t>(pos) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        reinterpret_cast<uint8_t*>(v_cache) + row_idx * (head_dim >> 1),
                                        v_scales + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid, v_cache + row_idx * head_dim, v_scales + row_idx * 4u);
            }
        }
    }
}

// Batched QSA MQA indexer key append across `batch` tokens + inline verify tail snapshot (1 launch, 0 D2D copies!).
__global__ void qsa_indexer_append_k_window_kernel(const float* __restrict__ idx_qk,
                                                   uint32_t idx_qk_stride,
                                                   uint32_t idx_k_off,
                                                   const float* __restrict__ k_ln,
                                                   float* __restrict__ tail,
                                                   float* __restrict__ pooled_k,
                                                   int32_t base_pos,
                                                   uint32_t batch,
                                                   uint32_t idx_dim,
                                                   uint32_t n_rot,
                                                   float eps,
                                                   float theta_scale,
                                                   uint8_t* __restrict__ snap_base,
                                                   uint64_t snap_stride_bytes,
                                                   uint64_t idx_tail_small_off_bytes,
                                                   QsaKvView kv,
                                                   uint32_t branch_split,
                                                   float* __restrict__ save_k_raw,
                                                   int32_t rope_delta,
                                                   const int32_t* __restrict__ mrope_pos_3d_all,
                                                   TreeSpecDesc tree,
                                                   uint64_t path_packed,
                                                   const int32_t* __restrict__ base_pos_dev = nullptr) {
    if (base_pos_dev != nullptr) base_pos = *base_pos_dev;
    const uint32_t d = threadIdx.x;
    if (d >= idx_dim) return;
    const float k_ln_d = k_ln[d];
    pdl_wait();
    float t0 = tail[d];
    float t1 = tail[idx_dim + d];
    float t2 = tail[2u * idx_dim + d];
    __shared__ float smem[4];
    __shared__ float normed[128];
    const uint32_t half_rot = n_rot >> 1;

    for (uint32_t step = 0; step < batch; ++step) {
        const uint32_t src_row = (path_packed != 0ull && (step + 1u) < 8u)
                                     ? static_cast<uint32_t>((path_packed >> (8u * (step + 1u))) & 0xFFu)
                                     : step;
        const float incoming = idx_qk[static_cast<size_t>(src_row) * idx_qk_stride + idx_k_off + d];
        if (save_k_raw != nullptr) {
            save_k_raw[static_cast<size_t>(step) * idx_dim + d] = incoming;
        }
        if (tree.has_branch()) {
            if (step > 0u) continue;
        } else if (branch_split > 0u && step >= branch_split) {
            continue;
        }
        const int32_t pos = base_pos + static_cast<int32_t>(step);
        const uint32_t slot = static_cast<uint32_t>(pos) & 3u;
        if (slot == 0u) t0 = incoming;
        else if (slot == 1u) t1 = incoming;
        else if (slot == 2u) t2 = incoming;
        else {
            const float mean = 0.25f * (t0 + t1 + t2 + incoming);
            float ss = warp_sum(mean * mean);
            if ((d & 31u) == 0) smem[d >> 5] = ss;
            __syncthreads();
            const float total = smem[0] + smem[1] + smem[2] + smem[3];
            const float inv_rms = rsqrtf(total / static_cast<float>(idx_dim) + eps);
            normed[d] = mean * inv_rms * k_ln_d;
            __syncthreads();

            const uint32_t b = static_cast<uint32_t>(pos) >> 2;
            const uint32_t grp_start = b << 2;
            float y = normed[d];
            if (d < n_rot) {
                const uint32_t pair = (d < half_rot) ? d : (d - half_rot);
                const int32_t p_axis = (mrope_pos_3d_all != nullptr)
                                           ? mrope_pos_3d_all[static_cast<size_t>(grp_start) * 3u + (pair % 3u)]
                                           : (static_cast<int32_t>(grp_start) + rope_delta);
                float s_ang, c_ang;
                qsa_rope_sincos(p_axis, pair, theta_scale, s_ang, c_ang);
                const float a = normed[pair];
                const float z = normed[pair + half_rot];
                y = (d < half_rot) ? (a * c_ang - z * s_ang) : (a * s_ang + z * c_ang);
            }
            if (kv.idx_fp8) {
                __syncthreads();
                const float am = warp_max(fabsf(y));
                if ((d & 31u) == 0u) smem[d >> 5] = am;
                __syncthreads();
                const float gm = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
                const __half h_sc = __float2half(fmaxf(gm * (1.0f / 448.0f), 1e-6f));
                const float sc = fmaxf(__half2float(h_sc), 1e-6f);
                const uint8_t q8 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(y / sc, __NV_SATFINITE, __NV_E4M3));
                uint8_t* ip = kv_layer_idx_fp8_rw(kv, b >> QsaKvView::kPageIdxShift);
                const uint32_t lb = b & QsaKvView::kPageIdxMask;
                ip[static_cast<size_t>(lb) * idx_dim + d] = q8;
                if (d == 0u) {
                    reinterpret_cast<uint16_t*>(ip + QsaKvView::kIdxFp8ScaleOff)[lb] =
                        *reinterpret_cast<const uint16_t*>(&h_sc);
                }
            } else if (kv.pages != nullptr) {
                float* pk = kv_layer_idx_pool_rw(kv, b >> QsaKvView::kPageIdxShift);
                pk[static_cast<size_t>(b & QsaKvView::kPageIdxMask) * idx_dim + d] = y;
            } else {
                pooled_k[static_cast<size_t>(b) * idx_dim + d] = y;
            }
            __syncthreads();
        }
        if (snap_base != nullptr && (step + 1u) < batch) {
            float* st = reinterpret_cast<float*>(
                snap_base + static_cast<size_t>(step) * snap_stride_bytes + idx_tail_small_off_bytes);
            st[d] = t0;
            st[idx_dim + d] = t1;
            st[2u * idx_dim + d] = t2;
        }
    }
    tail[d] = t0;
    tail[idx_dim + d] = t1;
    tail[2u * idx_dim + d] = t2;
    pdl_trigger();
}

// Parallel prefill QSA MQA Indexer key pooler: 1 block of 128 threads per completed 4-token block (64x parallelism!).
__global__ void qsa_indexer_append_k_prefill_par_kernel(const float* __restrict__ idx_qk,
                                                        uint32_t idx_qk_stride,
                                                        uint32_t idx_k_off,
                                                        const float* __restrict__ k_ln,
                                                        const float* __restrict__ tail,
                                                        float* __restrict__ pooled_k,
                                                        int32_t base_pos,
                                                        uint32_t idx_dim,
                                                        uint32_t n_rot,
                                                        float eps,
                                                        float theta_scale,
                                                        QsaKvView kv,
                                                        int32_t rope_delta,
                                                        const int32_t* __restrict__ mrope_pos_3d_all) {
    const uint32_t d = threadIdx.x;
    if (d >= idx_dim) return;
    const uint32_t first_b = static_cast<uint32_t>(base_pos) >> 2;
    const uint32_t b = first_b + blockIdx.x;
    const uint32_t grp_start = b << 2;
    const uint32_t ubase = static_cast<uint32_t>(base_pos);

    auto load_k = [&](uint32_t j) -> float {
        const uint32_t p = grp_start + j;
        if (p < ubase) return tail[static_cast<size_t>(j) * idx_dim + d];
        return idx_qk[static_cast<size_t>(p - ubase) * idx_qk_stride + idx_k_off + d];
    };
    const float mean = 0.25f * (load_k(0u) + load_k(1u) + load_k(2u) + load_k(3u));

    __shared__ float smem[4];
    __shared__ float normed[128];
    const float ss = warp_sum(mean * mean);
    if ((d & 31u) == 0u) smem[d >> 5] = ss;
    __syncthreads();
    const float total = smem[0] + smem[1] + smem[2] + smem[3];
    const float inv_rms = rsqrtf(total / static_cast<float>(idx_dim) + eps);
    normed[d] = mean * inv_rms * k_ln[d];
    __syncthreads();

    const uint32_t half_rot = n_rot >> 1;
    float y = normed[d];
    if (d < n_rot) {
        const uint32_t pair = (d < half_rot) ? d : (d - half_rot);
        const int32_t p_axis = (mrope_pos_3d_all != nullptr)
                                   ? mrope_pos_3d_all[static_cast<size_t>(grp_start) * 3u + (pair % 3u)]
                                   : (static_cast<int32_t>(grp_start) + rope_delta);
        float s_ang, c_ang;
        qsa_rope_sincos(p_axis, pair, theta_scale, s_ang, c_ang);
        const float a = normed[pair];
        const float z = normed[pair + half_rot];
        y = (d < half_rot) ? (a * c_ang - z * s_ang) : (a * s_ang + z * c_ang);
    }
    if (kv.idx_fp8) {
        __syncthreads();
        const float am = warp_max(fabsf(y));
        if ((d & 31u) == 0u) smem[d >> 5] = am;
        __syncthreads();
        const float gm = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
        const __half h_sc = __float2half(fmaxf(gm * (1.0f / 448.0f), 1e-6f));
        const float sc = fmaxf(__half2float(h_sc), 1e-6f);
        const uint8_t q8 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(y / sc, __NV_SATFINITE, __NV_E4M3));
        uint8_t* ip = kv_layer_idx_fp8_rw(kv, b >> QsaKvView::kPageIdxShift);
        const uint32_t lb = b & QsaKvView::kPageIdxMask;
        ip[static_cast<size_t>(lb) * idx_dim + d] = q8;
        if (d == 0u) {
            reinterpret_cast<uint16_t*>(ip + QsaKvView::kIdxFp8ScaleOff)[lb] =
                *reinterpret_cast<const uint16_t*>(&h_sc);
        }
    } else if (kv.pages != nullptr) {
        float* pk = kv_layer_idx_pool_rw(kv, b >> QsaKvView::kPageIdxShift);
        pk[static_cast<size_t>(b & QsaKvView::kPageIdxMask) * idx_dim + d] = y;
    } else {
        pooled_k[static_cast<size_t>(b) * idx_dim + d] = y;
    }
}

__global__ void qsa_indexer_update_tail_prefill_kernel(const float* __restrict__ idx_qk,
                                                       uint32_t idx_qk_stride,
                                                       uint32_t idx_k_off,
                                                       float* __restrict__ tail,
                                                       uint32_t base_pos,
                                                       uint32_t batch,
                                                       uint32_t idx_dim) {
    const uint32_t d = threadIdx.x;
    if (d >= idx_dim) return;
    const uint32_t end_pos = base_pos + batch;
    const uint32_t tail_start = end_pos & ~3u;
    const uint32_t rem = end_pos & 3u;
    for (uint32_t j = 0u; j < rem; ++j) {
        const uint32_t p = tail_start + j;
        if (p >= base_pos) {
            tail[static_cast<size_t>(j) * idx_dim + d] =
                idx_qk[static_cast<size_t>(p - base_pos) * idx_qk_stride + idx_k_off + d];
        }
    }
}

// Overlap-safe sequential compaction of winning Branch B INT8 K/V + scales:
// Moves slots [base_pos + branch_b_start + k] -> [base_pos + 1 + k] for k = 0..n_move-1 (dst < src always!).
// Grid: (2 * h_kv), Block: head_dim (256).
__global__ void qsa_compact_branch_b_kv_kernel(int8_t* __restrict__ k_cache,
                                               uint16_t* __restrict__ k_scales,
                                               int8_t* __restrict__ v_cache,
                                               uint16_t* __restrict__ v_scales,
                                               int32_t base_pos,
                                               uint32_t branch_b_start,
                                               uint32_t n_move,
                                               uint32_t h_kv,
                                               uint32_t head_dim,
                                               QsaKvView kv,
                                               uint64_t path_packed) {
    const uint32_t bid = blockIdx.x;
    const bool is_k = (bid < h_kv);
    const uint32_t h = is_k ? bid : (bid - h_kv);
    const uint32_t d = threadIdx.x;
    if (d >= head_dim) return;
    for (uint32_t k = 0u; k < n_move; ++k) {
        const uint32_t src_off = (path_packed != 0ull && (k + 1u) < 8u)
                                     ? static_cast<uint32_t>((path_packed >> (8u * (k + 1u))) & 0xFFu)
                                     : (branch_b_start + k);
        if (src_off == (1u + k)) continue;
        const uint32_t src_pos = static_cast<uint32_t>(base_pos) + src_off;
        const uint32_t dst_pos = static_cast<uint32_t>(base_pos) + 1u + k;
        if (kv.pages != nullptr) {
            const uint8_t* spg = kv_layer_page_ro(kv, src_pos >> QsaKvView::kPageShift);
            uint8_t* dpg = kv_layer_page_rw(kv, dst_pos >> QsaKvView::kPageShift);
            const size_t srow = static_cast<size_t>(src_pos & QsaKvView::kPageMask) * h_kv + h;
            const size_t drow = static_cast<size_t>(dst_pos & QsaKvView::kPageMask) * h_kv + h;
            if (kv.q4_kv) {
                const uint64_t data_off = is_k ? QsaKvView::kQ4KDataOff : QsaKvView::kQ4VDataOff;
                const uint64_t sc_off = is_k ? QsaKvView::kQ4KScaleOff : QsaKvView::kQ4VScaleOff;
                const uint32_t half_dim = head_dim >> 1;
                if (d < half_dim) {
                    (dpg + data_off)[drow * half_dim + d] = (spg + data_off)[srow * half_dim + d];
                }
                if (d < 8u) {
                    reinterpret_cast<uint16_t*>(dpg + sc_off)[drow * 8u + d] =
                        reinterpret_cast<const uint16_t*>(spg + sc_off)[srow * 8u + d];
                }
            } else {
                const uint64_t data_off = is_k ? QsaKvView::kKDataOff : QsaKvView::kVDataOff;
                const uint64_t sc_off = is_k ? QsaKvView::kKScaleOff : QsaKvView::kVScaleOff;
                reinterpret_cast<int8_t*>(dpg + data_off)[drow * head_dim + d] =
                    reinterpret_cast<const int8_t*>(spg + data_off)[srow * head_dim + d];
                if (d < 4u) {
                    reinterpret_cast<uint16_t*>(dpg + sc_off)[drow * 4u + d] =
                        reinterpret_cast<const uint16_t*>(spg + sc_off)[srow * 4u + d];
                }
            }
        } else {
            const size_t srow = static_cast<size_t>(src_pos) * h_kv + h;
            const size_t drow = static_cast<size_t>(dst_pos) * h_kv + h;
            int8_t* dc = is_k ? k_cache : v_cache;
            uint16_t* ds = is_k ? k_scales : v_scales;
            if (kv.q4_kv) {
                const uint32_t half_dim = head_dim >> 1;
                auto* du8 = reinterpret_cast<uint8_t*>(dc);
                if (d < half_dim) du8[drow * half_dim + d] = du8[srow * half_dim + d];
                if (d < 8u) ds[drow * 8u + d] = ds[srow * 8u + d];
            } else {
                dc[drow * head_dim + d] = dc[srow * head_dim + d];
                if (d < 4u) ds[drow * 4u + d] = ds[srow * 4u + d];
            }
        }
    }
}

// Single-block (128 threads) QSA MQA indexer key append (compress_ratio=4, idx_dim=128).
__global__ void qsa_indexer_append_k_kernel(const float* __restrict__ k_raw,
                                            const float* __restrict__ k_ln,
                                            float* __restrict__ tail,
                                            float* __restrict__ pooled_k,
                                            int32_t pos,
                                            uint32_t idx_dim,
                                            uint32_t n_rot,
                                            float eps,
                                            float theta_scale,
                                            QsaKvView kv,
                                            int32_t rope_delta) {
    const uint32_t d = threadIdx.x;
    if (d >= idx_dim) return;
    const uint32_t slot = static_cast<uint32_t>(pos) & 3u;
    const float incoming = k_raw[d];
    if (slot < 3u) {
        tail[static_cast<size_t>(slot) * idx_dim + d] = incoming;
        return;
    }
    const float mean = 0.25f * (tail[d] + tail[idx_dim + d] + tail[2u * idx_dim + d] + incoming);
    float ss = warp_sum(mean * mean);
    __shared__ float smem[4];
    if ((d & 31u) == 0) smem[d >> 5] = ss;
    __syncthreads();
    float total = (d < 4u) ? smem[d] : 0.0f;
    total = warp_sum(total);
    __shared__ float inv_rms;
    if (d == 0) inv_rms = rsqrtf(total / static_cast<float>(idx_dim) + eps);
    __syncthreads();

    __shared__ float normed[128];
    normed[d] = mean * inv_rms * k_ln[d];
    __syncthreads();

    const uint32_t b = static_cast<uint32_t>(pos) >> 2;
    const int32_t rope_pos = static_cast<int32_t>(b << 2) + rope_delta;
    float y = normed[d];
    const uint32_t half_rot = n_rot >> 1;
    if (d < n_rot) {
        const uint32_t pair = (d < half_rot) ? d : (d - half_rot);
        float s_ang, c_ang;
        qsa_rope_sincos(rope_pos, pair, theta_scale, s_ang, c_ang);
        const float a = normed[pair];
        const float z = normed[pair + half_rot];
        y = (d < half_rot) ? (a * c_ang - z * s_ang) : (a * s_ang + z * c_ang);
    }
    if (kv.idx_fp8) {
        __syncthreads();
        const float am = warp_max(fabsf(y));
        if ((d & 31u) == 0u) smem[d >> 5] = am;
        __syncthreads();
        const float gm = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
        const __half h_sc = __float2half(fmaxf(gm * (1.0f / 448.0f), 1e-6f));
        const float sc = fmaxf(__half2float(h_sc), 1e-6f);
        const uint8_t q8 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(y / sc, __NV_SATFINITE, __NV_E4M3));
        uint8_t* ip = kv_layer_idx_fp8_rw(kv, b >> QsaKvView::kPageIdxShift);
        const uint32_t lb = b & QsaKvView::kPageIdxMask;
        ip[static_cast<size_t>(lb) * idx_dim + d] = q8;
        if (d == 0u) {
            reinterpret_cast<uint16_t*>(ip + QsaKvView::kIdxFp8ScaleOff)[lb] =
                *reinterpret_cast<const uint16_t*>(&h_sc);
        }
    } else if (kv.pages != nullptr) {
        float* pk = kv_layer_idx_pool_rw(kv, b >> QsaKvView::kPageIdxShift);
        pk[static_cast<size_t>(b & QsaKvView::kPageIdxMask) * idx_dim + d] = y;
    } else {
        pooled_k[static_cast<size_t>(b) * idx_dim + d] = y;
    }
}

// Normalize idx_q [4, 128] + RoPE(pos) and compute ReLU-sum scores across all n_blocks completed blocks.
// Grid: n_blocks, Block: 128 (4 warps = 4 indexer query heads).
__global__ void qsa_indexer_score_kernel(const float* __restrict__ q_raw,
                                         const float* __restrict__ q_ln,
                                         const float* __restrict__ pooled_k,
                                         float* __restrict__ block_scores,
                                         int32_t pos,
                                         uint32_t n_blocks,
                                         uint32_t idx_dim,
                                         uint32_t n_rot,
                                         float eps,
                                         float theta_scale,
                                         QsaKvView kv) {
    const uint32_t b = blockIdx.x;
    if (b >= n_blocks) return;
    const uint32_t wid = threadIdx.x >> 5;  // 0..3 = indexer query head
    const uint32_t lane = threadIdx.x & 31u;
    const float* pk = (kv.pages != nullptr)
        ? (kv_layer_idx_pool_ro(kv, b >> QsaKvView::kPageIdxShift) +
           static_cast<size_t>(b & QsaKvView::kPageIdxMask) * idx_dim)
        : (pooled_k + static_cast<size_t>(b) * idx_dim);
    const float* qh = q_raw + static_cast<size_t>(wid) * idx_dim;  // already normed+rotated!

    float acc = 0.0f;
    for (uint32_t d = lane; d < idx_dim; d += 32u) {
        acc = fmaf(pk[d], qh[d], acc);
    }
    acc = warp_sum(acc);
    __shared__ float h_dots[4];
    if (lane == 0) h_dots[wid] = fmaxf(acc, 0.0f);
    __syncthreads();
    if (threadIdx.x == 0) {
        block_scores[b] = h_dots[0] + h_dots[1] + h_dots[2] + h_dots[3];
    }
}

__global__ void qsa_indexer_prep_q_kernel(const float* __restrict__ q_raw,
                                          const float* __restrict__ q_ln,
                                          float* __restrict__ q_rot,
                                          int32_t pos,
                                          uint32_t idx_dim,
                                          uint32_t n_rot,
                                          float eps,
                                          float theta_scale,
                                          int32_t rope_delta,
                                          const int32_t* __restrict__ mrope_pos_3d_all) {
    const uint32_t h = blockIdx.x;
    const uint32_t d = threadIdx.x;
    const float x = q_raw[static_cast<size_t>(h) * idx_dim + d];
    float ss = warp_sum(x * x);
    __shared__ float smem[4];
    if ((d & 31u) == 0) smem[d >> 5] = ss;
    __syncthreads();
    float total = (d < 4u) ? smem[d] : 0.0f;
    total = warp_sum(total);
    __shared__ float inv_rms;
    if (d == 0) inv_rms = rsqrtf(total / static_cast<float>(idx_dim) + eps);
    __syncthreads();

    __shared__ float normed[128];
    normed[d] = x * inv_rms * q_ln[d];
    __syncthreads();

    float y = normed[d];
    const uint32_t half_rot = n_rot >> 1;
    if (d < n_rot) {
        const uint32_t pair = (d < half_rot) ? d : (d - half_rot);
        const int32_t p_axis = (mrope_pos_3d_all != nullptr)
                                   ? mrope_pos_3d_all[static_cast<size_t>(pos) * 3u + (pair % 3u)]
                                   : (pos + rope_delta);
        float s_ang, c_ang;
        qsa_rope_sincos(p_axis, pair, theta_scale, s_ang, c_ang);
        const float a = normed[pair];
        const float z = normed[pair + half_rot];
        y = (d < half_rot) ? (a * c_ang - z * s_ang) : (a * s_ang + z * c_ang);
    }
    q_rot[static_cast<size_t>(h) * idx_dim + d] = y;
}

__device__ __forceinline__ uint32_t f32_to_order_key(float s) {
    const float v = s + 0.0f;
    if (isnan(v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Single-block (256 threads) exact 32-bit binary-search threshold top-K block selector + expansion to cells.
// Selects the exact `need_blocks` highest-scoring blocks (ties broken by lower block index) + all tail cells.
__global__ void qsa_indexer_topk_cells_kernel(const float* __restrict__ block_scores,
                                              uint32_t n_blocks,
                                              uint32_t need_blocks,
                                              uint32_t seq_len,
                                              int32_t* __restrict__ out_cells) {
    const uint32_t tid = threadIdx.x;
    __shared__ uint32_t s_cnt;

    // 32-bit binary search for threshold key T such that count(key >= T) >= need_blocks and count(key > T) < need_blocks.
    uint32_t lo = 0u;
    for (int bit = 31; bit >= 0; --bit) {
        const uint32_t mid = lo | (1u << bit);
        uint32_t local_ge = 0u;
        for (uint32_t b = tid; b < n_blocks; b += 256u) {
            if (f32_to_order_key(block_scores[b]) >= mid) ++local_ge;
        }
        // Block sum of local_ge
        uint32_t sum = local_ge;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 32);
        __shared__ uint32_t warp_sums[8];
        if ((tid & 31u) == 0) warp_sums[tid >> 5] = sum;
        __syncthreads();
        if (tid == 0) {
            uint32_t tot = 0u;
            for (int w = 0; w < 8; ++w) tot += warp_sums[w];
            s_cnt = tot;
        }
        __syncthreads();
        if (s_cnt >= need_blocks) lo = mid;
    }
    const uint32_t thresh = lo;

    // Count strictly greater than thresh so we know how many equal-to-thresh ties to include.
    uint32_t local_gt = 0u;
    for (uint32_t b = tid; b < n_blocks; b += 256u) {
        if (f32_to_order_key(block_scores[b]) > thresh) ++local_gt;
    }
    uint32_t sum_gt = local_gt;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_gt += __shfl_xor_sync(0xffffffffu, sum_gt, off, 32);
    __shared__ uint32_t warp_gt[8];
    if ((tid & 31u) == 0) warp_gt[tid >> 5] = sum_gt;
    __syncthreads();
    __shared__ uint32_t s_eq_quota;
    if (tid == 0) {
        uint32_t tot_gt = 0u;
        for (int w = 0; w < 8; ++w) tot_gt += warp_gt[w];
        s_eq_quota = (need_blocks > tot_gt) ? (need_blocks - tot_gt) : 0u;
    }
    __syncthreads();

    // Thread 0 writes selected cells in ascending block order (deterministic, fast: n_blocks <= 16K takes ~10 us).
    if (tid == 0) {
        uint32_t out_n = 0u;
        uint32_t eq_left = s_eq_quota;
        for (uint32_t b = 0; b < n_blocks; ++b) {
            const uint32_t k = f32_to_order_key(block_scores[b]);
            bool take = false;
            if (k > thresh) {
                take = true;
            } else if (k == thresh && eq_left > 0u) {
                take = true;
                --eq_left;
            }
            if (take) {
                const int32_t c0 = static_cast<int32_t>(b << 2);
                out_cells[out_n++] = c0;
                out_cells[out_n++] = c0 + 1;
                out_cells[out_n++] = c0 + 2;
                out_cells[out_n++] = c0 + 3;
            }
        }
        for (uint32_t c = n_blocks << 2; c < seq_len; ++c) {
            out_cells[out_n++] = static_cast<int32_t>(c);
        }
    }
}

// Shared 256-thread exclusive prefix sum of a boolean flag across 8 warps using __ballot_sync + __popc.
__device__ __forceinline__ uint32_t block_exclusive_scan_bool_256(bool flag,
                                                                  uint32_t wid,
                                                                  uint32_t lane,
                                                                  uint32_t* s_warp_tot,
                                                                  uint32_t& out_total) {
    const uint32_t mask = __ballot_sync(0xffffffffu, flag);
    const uint32_t lane_mask = (1u << lane) - 1u;
    const uint32_t intra = __popc(mask & lane_mask);
    if (lane == 0u) s_warp_tot[wid] = __popc(mask);
    __syncthreads();
    uint32_t warp_off = 0u;
    uint32_t tot = 0u;
#pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        if (w < wid) warp_off += s_warp_tot[w];
        tot += s_warp_tot[w];
    }
    __syncthreads();
    out_total = tot;
    return warp_off + intra;
}

// 4-pass 8-bit radix threshold + 256-thread parallel ascending compaction (SPEC-05 A0 + Phase 8A).
// Phase 8A upgrades: warp-aggregated SMEM histogram (__match_any_sync on sm_70+), exact early-exit when
// incl == rem_need (skips redundant passes + tie-scan!), and optional CompactBlocks mode (writes 512 int32
// block bases b<<2 instead of 2,048 expanded cell IDs -> 4x less memory traffic!).
template <bool CompactBlocks = false>
__device__ __forceinline__ void radix_select_and_compact_256(const float* __restrict__ block_scores,
                                                             uint32_t n_blocks,
                                                             uint32_t need_blocks,
                                                             uint32_t seq_len,
                                                             int32_t* __restrict__ out_cells,
                                                             uint32_t tid,
                                                             uint32_t wid,
                                                             uint32_t lane,
                                                             uint32_t* s_hist,
                                                             uint32_t* s_meta) {
    uint32_t prefix = 0u;
    uint32_t rem_need = need_blocks;
    bool exact_done = false;
    if (n_blocks <= 2560u) {
        // Phase 7C: Single-pass register cache for <=10K context (eliminates 4x redundant block_scores loads + key conversions!).
        constexpr uint32_t kMaxRegChunks = 10u;
        uint32_t reg_k[kMaxRegChunks];
        const uint32_t n_chunks = (n_blocks + 255u) >> 8;
        for (uint32_t ci = 0u; ci < n_chunks; ++ci) {
            const uint32_t b = ci * 256u + tid;
            reg_k[ci] = (b < n_blocks) ? f32_to_order_key(block_scores[b]) : 0u;
        }
        for (int pass = 0; pass < 4; ++pass) {
            const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
            const uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8u));
            s_hist[tid] = 0u;
            __syncthreads();
            for (uint32_t ci = 0u; ci < n_chunks; ++ci) {
                const uint32_t b = ci * 256u + tid;
                const uint32_t k = reg_k[ci];
                const bool active = (b < n_blocks) && ((k & mask) == prefix);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                const uint32_t active_mask = __ballot_sync(0xffffffffu, active);
                if (active) {
                    const uint32_t bin = (k >> shift) & 0xFFu;
                    const uint32_t peers = __match_any_sync(active_mask, bin);
                    if ((__ffs(peers) - 1) == static_cast<int>(lane)) {
                        atomicAdd(&s_hist[bin], static_cast<uint32_t>(__popc(peers)));
                    }
                }
#else
                if (active) {
                    atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1u);
                }
#endif
            }
            __syncthreads();
            const uint32_t b_rev = 255u - tid;
            const uint32_t cnt = s_hist[b_rev];
            uint32_t scan = cnt;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t up = __shfl_up_sync(0xffffffffu, scan, off);
                if (lane >= static_cast<uint32_t>(off)) scan += up;
            }
            if (lane == 31u) s_meta[wid] = scan;
            if (tid == 0u) {
                s_meta[8] = 0u;
                s_meta[9] = 0u;
                s_meta[10] = 0u;
            }
            __syncthreads();
            uint32_t warp_off = 0u;
#pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                if (w < wid) warp_off += s_meta[w];
            }
            const uint32_t incl = warp_off + scan;
            const uint32_t excl = incl - cnt;
            if (excl < rem_need && incl >= rem_need) {
                s_meta[8] = b_rev;
                s_meta[9] = rem_need - excl;
                s_meta[10] = (incl == rem_need) ? 1u : 0u;
            }
            __syncthreads();
            prefix |= (s_meta[8] << shift);
            rem_need = s_meta[9];
            if (s_meta[10] != 0u) {
                exact_done = true;
                break;
            }
        }
        const uint32_t thresh = prefix;
        const uint32_t eq_quota = rem_need;

        uint32_t out_blocks = 0u;
        uint32_t eq_so_far = 0u;
        for (uint32_t ci = 0u; ci < n_chunks; ++ci) {
            const uint32_t b = ci * 256u + tid;
            const bool valid = (b < n_blocks);
            const uint32_t k = valid ? reg_k[ci] : 0u;
            bool take = false;
            if (exact_done) {
                take = valid && (k >= thresh);
            } else {
                const bool is_gt = valid && (k > thresh);
                const bool is_eq = valid && (k == thresh);
                uint32_t chunk_eq = 0u;
                const uint32_t eq_rank = block_exclusive_scan_bool_256(is_eq, wid, lane, s_meta, chunk_eq);
                take = is_gt || (is_eq && (eq_so_far + eq_rank < eq_quota));
                eq_so_far += chunk_eq;
            }

            uint32_t chunk_take = 0u;
            const uint32_t take_rank = block_exclusive_scan_bool_256(take, wid, lane, s_meta, chunk_take);
            if (take) {
                const int32_t c0 = static_cast<int32_t>(b << 2);
                if constexpr (CompactBlocks) {
                    out_cells[out_blocks + take_rank] = c0;
                } else {
                    const uint32_t dst = (out_blocks + take_rank) << 2;
                    *reinterpret_cast<int4*>(out_cells + dst) = make_int4(c0, c0 + 1, c0 + 2, c0 + 3);
                }
            }
            out_blocks += chunk_take;
        }
        if constexpr (!CompactBlocks) {
            const uint32_t tail_start = n_blocks << 2;
            const uint32_t tail_len = seq_len - tail_start;
            if (tid < tail_len) {
                out_cells[(out_blocks << 2) + tid] = static_cast<int32_t>(tail_start + tid);
            }
        }
        return;
    }

    const uint32_t n_chunks = (n_blocks + 255u) >> 8;
    for (int pass = 0; pass < 4; ++pass) {
        const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
        const uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8u));
        s_hist[tid] = 0u;
        __syncthreads();
        for (uint32_t ci = 0u; ci < n_chunks; ++ci) {
            const uint32_t b = ci * 256u + tid;
            const uint32_t k = (b < n_blocks) ? f32_to_order_key(block_scores[b]) : 0u;
            const bool active = (b < n_blocks) && ((k & mask) == prefix);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            const uint32_t active_mask = __ballot_sync(0xffffffffu, active);
            if (active) {
                const uint32_t bin = (k >> shift) & 0xFFu;
                const uint32_t peers = __match_any_sync(active_mask, bin);
                if ((__ffs(peers) - 1) == static_cast<int>(lane)) {
                    atomicAdd(&s_hist[bin], static_cast<uint32_t>(__popc(peers)));
                }
            }
#else
            if (active) {
                atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1u);
            }
#endif
        }
        __syncthreads();
        // 256-thread parallel reversed-bucket suffix scan (replaces 256-step serial loop on thread 0!).
        const uint32_t b_rev = 255u - tid;
        const uint32_t cnt = s_hist[b_rev];
        uint32_t scan = cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xffffffffu, scan, off);
            if (lane >= static_cast<uint32_t>(off)) scan += up;
        }
        if (lane == 31u) s_meta[wid] = scan;
        if (tid == 0u) {
            s_meta[8] = 0u;
            s_meta[9] = 0u;
            s_meta[10] = 0u;
        }
        __syncthreads();
        uint32_t warp_off = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (w < wid) warp_off += s_meta[w];
        }
        const uint32_t incl = warp_off + scan;
        const uint32_t excl = incl - cnt;
        if (excl < rem_need && incl >= rem_need) {
            s_meta[8] = b_rev;
            s_meta[9] = rem_need - excl;
            s_meta[10] = (incl == rem_need) ? 1u : 0u;
        }
        __syncthreads();
        prefix |= (s_meta[8] << shift);
        rem_need = s_meta[9];
        if (s_meta[10] != 0u) {
            exact_done = true;
            break;
        }
    }
    const uint32_t thresh = prefix;
    const uint32_t eq_quota = rem_need;

    uint32_t out_blocks = 0u;
    uint32_t eq_so_far = 0u;
    for (uint32_t base = 0u; base < n_blocks; base += 256u) {
        const uint32_t b = base + tid;
        const bool valid = (b < n_blocks);
        const uint32_t k = valid ? f32_to_order_key(block_scores[b]) : 0u;
        bool take = false;
        if (exact_done) {
            take = valid && (k >= thresh);
        } else {
            const bool is_gt = valid && (k > thresh);
            const bool is_eq = valid && (k == thresh);
            uint32_t chunk_eq = 0u;
            const uint32_t eq_rank = block_exclusive_scan_bool_256(is_eq, wid, lane, s_meta, chunk_eq);
            take = is_gt || (is_eq && (eq_so_far + eq_rank < eq_quota));
            eq_so_far += chunk_eq;
        }

        uint32_t chunk_take = 0u;
        const uint32_t take_rank = block_exclusive_scan_bool_256(take, wid, lane, s_meta, chunk_take);
        if (take) {
            const int32_t c0 = static_cast<int32_t>(b << 2);
            if constexpr (CompactBlocks) {
                out_cells[out_blocks + take_rank] = c0;
            } else {
                const uint32_t dst = (out_blocks + take_rank) << 2;
                out_cells[dst + 0u] = c0;
                out_cells[dst + 1u] = c0 + 1;
                out_cells[dst + 2u] = c0 + 2;
                out_cells[dst + 3u] = c0 + 3;
            }
        }
        out_blocks += chunk_take;
    }
    if constexpr (!CompactBlocks) {
        const uint32_t tail_start = n_blocks << 2;
        const uint32_t tail_len = seq_len - tail_start;
        if (tid < tail_len) {
            out_cells[(out_blocks << 2) + tid] = static_cast<int32_t>(tail_start + tid);
        }
    }
}

// SPEC-05 A0 Kernel 1 (batch <= 8): Multi-CTA tiled block scoring across ALL SMs!
// Loads each pooled_k block ONCE across all `batch` verify rows (8x less memory traffic!) with bit-exact dot order!
__global__ void qsa_indexer_score_tiled_window_kernel(const float* __restrict__ idx_qk_batch,
                                                      uint32_t idx_qk_stride,
                                                      const float* __restrict__ q_ln,
                                                      const float* __restrict__ pooled_k,
                                                      float* __restrict__ block_scores_batch,
                                                      uint32_t scores_stride,
                                                      int32_t orig_base_pos,
                                                      uint32_t step_off,
                                                      uint32_t batch,
                                                      int32_t budget,
                                                      uint32_t idx_heads,
                                                      uint32_t idx_dim,
                                                      uint32_t n_rot,
                                                      float eps,
                                                      float theta_scale,
                                                      QsaKvView kv,
                                                      uint32_t branch_split,
                                                      int32_t rope_delta,
                                                      const int32_t* __restrict__ mrope_pos_3d_all,
                                                      TreeSpecDesc tree) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t half_rot = n_rot >> 1;
    const uint32_t half_blk = tid >> 7;
    const uint32_t d = tid & 127u;

    __shared__ float s_q[8][4][128];  // 16 KB (fits up to 6 CTAs/SM)
    __shared__ float s_norm[2][128];
    __shared__ float s_red[8];

    // 1. Prepare RMSNorm + RoPE queries for all active sparse verify rows (<= 8)
    for (uint32_t step = 0u; step < batch; ++step) {
        const uint32_t gstep = step_off + step;
        const int32_t seq_i = qsa_tree_seq_len(orig_base_pos, gstep, branch_split, tree);
        const int32_t cur_pos = seq_i - 1;
        const uint32_t seq_len = static_cast<uint32_t>(seq_i);
        if (static_cast<int32_t>(seq_len) <= budget) continue;
        const float* q_raw = idx_qk_batch + static_cast<size_t>(step) * idx_qk_stride;
        for (uint32_t h0 = 0u; h0 < idx_heads; h0 += 2u) {
            const uint32_t h = h0 + half_blk;
            const float x = (h < idx_heads && d < idx_dim) ? q_raw[static_cast<size_t>(h) * idx_dim + d] : 0.0f;
            const float ss = warp_sum(x * x);
            if (lane == 0u) s_red[wid] = ss;
            __syncthreads();
            if (h < idx_heads && d < idx_dim) {
                const uint32_t wbase = half_blk * 4u;
                const float tot = s_red[wbase] + s_red[wbase + 1u] + s_red[wbase + 2u] + s_red[wbase + 3u];
                const float inv_rms = rsqrtf(tot / static_cast<float>(idx_dim) + eps);
                s_norm[half_blk][d] = x * inv_rms * q_ln[d];
            }
            __syncthreads();
            if (h < idx_heads && d < idx_dim) {
                float y = s_norm[half_blk][d];
                if (d < n_rot) {
                    const uint32_t pair = (d < half_rot) ? d : (d - half_rot);
                    const int32_t p_axis = (mrope_pos_3d_all != nullptr)
                                               ? mrope_pos_3d_all[static_cast<size_t>(cur_pos) * 3u + (pair % 3u)]
                                               : (cur_pos + rope_delta);
                    float s_ang, c_ang;
                    qsa_rope_sincos(p_axis, pair, theta_scale, s_ang, c_ang);
                    const float a = s_norm[half_blk][pair];
                    const float z = s_norm[half_blk][pair + half_rot];
                    y = (d < half_rot) ? (a * c_ang - z * s_ang) : (a * s_ang + z * c_ang);
                }
                s_q[step][h][d] = y;
            }
            __syncthreads();
        }
    }

    // 2. Multi-CTA tiled scoring: each warp loads each pooled key ONCE into 4 registers for all active rows!
    const uint32_t max_seq = static_cast<uint32_t>(orig_base_pos + static_cast<int32_t>(step_off + batch));
    const uint32_t max_blocks = max_seq >> 2;
    const uint32_t comm_blocks = static_cast<uint32_t>(orig_base_pos + 1) >> 2;
    const uint32_t stride_b = gridDim.x * 8u;
    for (uint32_t b = blockIdx.x * 8u + wid; b < max_blocks; b += stride_b) {
        const float* pk = (kv.pages != nullptr)
            ? (kv_layer_idx_pool_ro(kv, b >> QsaKvView::kPageIdxShift) +
               static_cast<size_t>(b & QsaKvView::kPageIdxMask) * idx_dim)
            : (pooled_k + static_cast<size_t>(b) * idx_dim);
        const float kv0 = pk[lane];
        const float kv1 = pk[lane + 32u];
        const float kv2 = pk[lane + 64u];
        const float kv3 = pk[lane + 96u];

        for (uint32_t step = 0u; step < batch; ++step) {
            const uint32_t gstep = step_off + step;
            const bool is_b = (branch_split > 0u && gstep >= branch_split);
            const uint32_t seq_len = static_cast<uint32_t>(qsa_tree_seq_len(orig_base_pos, gstep, branch_split, tree));
            if (static_cast<int32_t>(seq_len) <= budget) continue;
            const uint32_t row_blocks = (tree.has_branch() || is_b) ? comm_blocks : (seq_len >> 2);
            if (b >= row_blocks) continue;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            a0 = fmaf(kv0, s_q[step][0][lane], a0);
            a0 = fmaf(kv1, s_q[step][0][lane + 32u], a0);
            a0 = fmaf(kv2, s_q[step][0][lane + 64u], a0);
            a0 = fmaf(kv3, s_q[step][0][lane + 96u], a0);
            if (idx_heads > 1u) {
                a1 = fmaf(kv0, s_q[step][1][lane], a1);
                a1 = fmaf(kv1, s_q[step][1][lane + 32u], a1);
                a1 = fmaf(kv2, s_q[step][1][lane + 64u], a1);
                a1 = fmaf(kv3, s_q[step][1][lane + 96u], a1);
            }
            if (idx_heads > 2u) {
                a2 = fmaf(kv0, s_q[step][2][lane], a2);
                a2 = fmaf(kv1, s_q[step][2][lane + 32u], a2);
                a2 = fmaf(kv2, s_q[step][2][lane + 64u], a2);
                a2 = fmaf(kv3, s_q[step][2][lane + 96u], a2);
            }
            if (idx_heads > 3u) {
                a3 = fmaf(kv0, s_q[step][3][lane], a3);
                a3 = fmaf(kv1, s_q[step][3][lane + 32u], a3);
                a3 = fmaf(kv2, s_q[step][3][lane + 64u], a3);
                a3 = fmaf(kv3, s_q[step][3][lane + 96u], a3);
            }
            a0 = warp_sum(a0);
            if (idx_heads > 1u) a1 = warp_sum(a1);
            if (idx_heads > 2u) a2 = warp_sum(a2);
            if (idx_heads > 3u) a3 = warp_sum(a3);
            if (lane == 0u) {
                block_scores_batch[static_cast<size_t>(step) * scores_stride + b] =
                    fmaxf(a0, 0.0f) + fmaxf(a1, 0.0f) + fmaxf(a2, 0.0f) + fmaxf(a3, 0.0f);
            }
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void qsa_cp_async_16b_cg(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}
__device__ __forceinline__ void qsa_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
__device__ __forceinline__ void qsa_cp_async_wait0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}
#endif

// 26/52-CTA FP8-TC QSA Indexer Scorer for compressed group-4 FP8-E4M3 + FP16 scale K_idx (batch <= 8).
// Loads each 32-block FP8 K_idx tile ONCE for up to 8 verify tokens (2 M-groups x 4 N-warps = 8 warps).
// 1-barrier 8-warp-parallel in-register RoPE/RMSNorm Q-prep, 0-bank-conflict s_k[2][32][144] with cp.async
// double-buffering (sm_80+), full-rate QMMA.SF (sm_120a), balanced tile stride, PDL.
template <bool UseQmmaSf = true, bool UseCpAsync = true>
__global__ void __launch_bounds__(256, 2)
qsa_indexer_score_fp8tc_window_kernel(const float* __restrict__ idx_qk_batch,
                                      uint32_t idx_qk_stride,
                                      const float* __restrict__ q_ln,
                                      float* __restrict__ block_scores_batch,
                                      uint32_t scores_stride,
                                      int32_t orig_base_pos,
                                      uint32_t step_off,
                                      uint32_t batch,
                                      int32_t budget,
                                      uint32_t idx_heads,
                                      uint32_t idx_dim,
                                      uint32_t n_rot,
                                      float eps,
                                      float theta_scale,
                                      QsaKvView kv,
                                      uint32_t branch_split,
                                      int32_t rope_delta,
                                      const int32_t* __restrict__ mrope_pos_3d_all,
                                      TreeSpecDesc tree,
                                      const int32_t* __restrict__ base_pos_dev = nullptr) {
    if (base_pos_dev != nullptr) orig_base_pos = *base_pos_dev;
    constexpr uint32_t kStages = UseCpAsync ? 2u : 1u;
    struct IdxFp8TcSmem {
        alignas(16) uint8_t s_q[8][4][128];         // 4,096 B
        alignas(16) float s_qsc[8][4];              //   128 B
        alignas(16) uint8_t s_k[kStages][32][144];  // 4,608 or 9,216 B (36 words/row -> 0 bank conflicts!)
        alignas(16) float s_ksc[kStages][32];       //   128 or   256 B
    };
    static_assert(sizeof(IdxFp8TcSmem) <= 15360u, "IdxFp8TcSmem must fit well within 48 KiB");
    __shared__ IdxFp8TcSmem sm;

    const uint32_t y_off = blockIdx.y * 8u;
    if (y_off >= batch || idx_heads == 0u || idx_heads > 4u || idx_dim != 128u) return;
    const uint32_t local_batch = min(8u, batch - y_off);
    const float* q_chunk = idx_qk_batch + static_cast<size_t>(y_off) * idx_qk_stride;
    float* scores_chunk = block_scores_batch + static_cast<size_t>(y_off) * scores_stride;
    const uint32_t eff_step_off = step_off + y_off;

    const uint32_t max_seq = static_cast<uint32_t>(orig_base_pos + static_cast<int32_t>(eff_step_off + local_batch));
    const uint32_t max_blocks = max_seq >> 2;
    const uint32_t n_tiles = (max_blocks + 31u) >> 5;
    if (blockIdx.x >= n_tiles) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t t4 = lane & 3u;
    const uint32_t half_rot = n_rot >> 1;

    // Zero s_q and s_qsc + prefetch read-only q_ln BEFORE pdl_wait() to hide launch/tail latency!
    for (uint32_t i = tid; i < 8u * 4u * 32u; i += 256u) {
        reinterpret_cast<uint32_t*>(&sm.s_q[0][0][0])[i] = 0u;
    }
    if (tid < 32u) {
        (&sm.s_qsc[0][0])[tid] = 0.0f;
    }
    const float qln0 = q_ln[lane];
    const float qln1 = q_ln[lane + 32u];
    const float qln2 = q_ln[lane + 64u];
    const float qln3 = q_ln[lane + 96u];
    pdl_wait();
    __syncthreads();

    // 1. 8-warp-parallel in-register RMSNorm + RoPE + FP8-E4M3 Q-prep (1 barrier total vs 64!).
    const uint32_t total_qh = local_batch * idx_heads;
    for (uint32_t q_idx = wid; q_idx < total_qh; q_idx += 8u) {
        const uint32_t step = q_idx / idx_heads;
        const uint32_t h = q_idx - step * idx_heads;
        const uint32_t gstep = eff_step_off + step;
        const int32_t seq_i = qsa_tree_seq_len(orig_base_pos, gstep, branch_split, tree);
        const int32_t cur_pos = seq_i - 1;
        const uint32_t seq_len = static_cast<uint32_t>(seq_i);
        if (static_cast<int32_t>(seq_len) <= budget) continue;

        const float* qr = q_chunk + static_cast<size_t>(step) * idx_qk_stride + static_cast<size_t>(h) * 128u;
        const float x0 = qr[lane];
        const float x1 = qr[lane + 32u];
        const float x2 = qr[lane + 64u];
        const float x3 = qr[lane + 96u];
        const float ss = warp_sum(fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3))));
        const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);
        float y0 = x0 * inv_rms * qln0;
        float y1 = x1 * inv_rms * qln1;
        float y2 = x2 * inv_rms * qln2;
        float y3 = x3 * inv_rms * qln3;

        if (n_rot == 64u) {
            const int32_t p_axis = (mrope_pos_3d_all != nullptr)
                                       ? mrope_pos_3d_all[static_cast<size_t>(cur_pos) * 3u + (lane % 3u)]
                                       : (cur_pos + rope_delta);
            float s_ang, c_ang;
            qsa_rope_sincos(p_axis, lane, theta_scale, s_ang, c_ang);
            const float r0 = y0 * c_ang - y1 * s_ang;
            const float r1 = y0 * s_ang + y1 * c_ang;
            y0 = r0;
            y1 = r1;
        } else if (n_rot > 0u) {
            // General fallback for arbitrary even n_rot <= 128 via warp shuffles (0 stack frame!).
            auto pick_seg = [&](uint32_t seg_idx) -> float {
                return (seg_idx == 0u) ? y0 : ((seg_idx == 1u) ? y1 : ((seg_idx == 2u) ? y2 : y3));
            };
            float ny0 = y0, ny1 = y1, ny2 = y2, ny3 = y3;
#pragma unroll
            for (uint32_t seg = 0u; seg < 4u; ++seg) {
                const uint32_t d = seg * 32u + lane;
                if (d < n_rot) {
                    const uint32_t pair = (d < half_rot) ? d : (d - half_rot);
                    const uint32_t p_seg = pair >> 5;
                    const uint32_t p_lane = pair & 31u;
                    const uint32_t q_seg = (pair + half_rot) >> 5;
                    const uint32_t q_lane = (pair + half_rot) & 31u;
                    const float a = __shfl_sync(0xffffffffu, pick_seg(p_seg), p_lane);
                    const float z = __shfl_sync(0xffffffffu, pick_seg(q_seg), q_lane);
                    const int32_t p_axis = (mrope_pos_3d_all != nullptr)
                                               ? mrope_pos_3d_all[static_cast<size_t>(cur_pos) * 3u + (pair % 3u)]
                                               : (cur_pos + rope_delta);
                    float s_ang, c_ang;
                    qsa_rope_sincos(p_axis, pair, theta_scale, s_ang, c_ang);
                    const float rv = (d < half_rot) ? (a * c_ang - z * s_ang) : (a * s_ang + z * c_ang);
                    if (seg == 0u) ny0 = rv;
                    else if (seg == 1u) ny1 = rv;
                    else if (seg == 2u) ny2 = rv;
                    else ny3 = rv;
                }
            }
            y0 = ny0; y1 = ny1; y2 = ny2; y3 = ny3;
        }

        const float am = warp_max(fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
        const float qsc = fmaxf(am * (1.0f / 448.0f), 1e-12f);
        const float inv_qsc = 1.0f / qsc;
        sm.s_q[step][h][lane + 0u] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(y0 * inv_qsc, __NV_SATFINITE, __NV_E4M3));
        sm.s_q[step][h][lane + 32u] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(y1 * inv_qsc, __NV_SATFINITE, __NV_E4M3));
        sm.s_q[step][h][lane + 64u] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(y2 * inv_qsc, __NV_SATFINITE, __NV_E4M3));
        sm.s_q[step][h][lane + 96u] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(y3 * inv_qsc, __NV_SATFINITE, __NV_E4M3));
        if (lane == 0u) sm.s_qsc[step][h] = qsc;
    }
    __syncthreads();

    // 2. Map 8 warps = 2 M-groups (4 tokens x 4 heads = 16 rows each) x 4 N-warps (8 K-blocks each = 32/tile).
    const uint32_t m_grp = wid >> 2;
    const uint32_t nw = wid & 3u;
    const uint32_t bl_lo = m_grp * 4u + (grp >> 2);
    const uint32_t bl_hi = m_grp * 4u + 2u + (grp >> 2);
    const uint32_t h_loc = grp & 3u;

    const uint32_t comm_blocks = static_cast<uint32_t>(orig_base_pos + 1) >> 2;
    bool valid_lo = false, valid_hi = false;
    uint32_t row_blocks_lo = 0u, row_blocks_hi = 0u;
    if (bl_lo < local_batch) {
        const uint32_t gs = eff_step_off + bl_lo;
        const bool is_b = (branch_split > 0u && gs >= branch_split);
        const uint32_t sl = static_cast<uint32_t>(qsa_tree_seq_len(orig_base_pos, gs, branch_split, tree));
        valid_lo = (static_cast<int32_t>(sl) > budget);
        row_blocks_lo = (tree.has_branch() || is_b) ? comm_blocks : (sl >> 2);
    }
    if (bl_hi < local_batch) {
        const uint32_t gs = eff_step_off + bl_hi;
        const bool is_b = (branch_split > 0u && gs >= branch_split);
        const uint32_t sl = static_cast<uint32_t>(qsa_tree_seq_len(orig_base_pos, gs, branch_split, tree));
        valid_hi = (static_cast<int32_t>(sl) > budget);
        row_blocks_hi = (tree.has_branch() || is_b) ? comm_blocks : (sl >> 2);
    }
    const float qsc_lo = (valid_lo && h_loc < idx_heads) ? sm.s_qsc[bl_lo][h_loc] : 0.0f;
    const float qsc_hi = (valid_hi && h_loc < idx_heads) ? sm.s_qsc[bl_hi][h_loc] : 0.0f;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t qa[4][4];
#pragma unroll
    for (uint32_t ki = 0u; ki < 4u; ++ki) {
        const uint32_t ko = ki * 32u;
        qa[ki][0] = valid_lo ? *reinterpret_cast<const uint32_t*>(&sm.s_q[bl_lo][h_loc][ko + t4 * 4u]) : 0u;
        qa[ki][1] = valid_hi ? *reinterpret_cast<const uint32_t*>(&sm.s_q[bl_hi][h_loc][ko + t4 * 4u]) : 0u;
        qa[ki][2] = valid_lo ? *reinterpret_cast<const uint32_t*>(&sm.s_q[bl_lo][h_loc][ko + 16u + t4 * 4u]) : 0u;
        qa[ki][3] = valid_hi ? *reinterpret_cast<const uint32_t*>(&sm.s_q[bl_hi][h_loc][ko + 16u + t4 * 4u]) : 0u;
    }
#else
    uint32_t qa16[8][4];
#pragma unroll
    for (uint32_t ki = 0u; ki < 8u; ++ki) {
        const uint32_t ko = ki * 16u;
        qa16[ki][0] = valid_lo ? fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q[bl_lo][h_loc][ko + t4 * 2u])) : 0u;
        qa16[ki][1] = valid_hi ? fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q[bl_hi][h_loc][ko + t4 * 2u])) : 0u;
        qa16[ki][2] = valid_lo ? fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q[bl_lo][h_loc][ko + 8u + t4 * 2u])) : 0u;
        qa16[ki][3] = valid_hi ? fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q[bl_hi][h_loc][ko + 8u + t4 * 2u])) : 0u;
    }
#endif

    // 3. Balanced tile-strided CTA-uniform loop over 32-block compressed FP8 K_idx tiles (0 idle CTAs!).
    auto compute_tile = [&](uint32_t tile_idx, uint32_t buf) {
        const uint32_t gb = tile_idx * 32u;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        const uint32_t kr = nw * 8u + grp;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#pragma unroll
        for (uint32_t ki = 0u; ki < 4u; ++ki) {
            const uint32_t ko = ki * 32u;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.s_k[buf][kr][ko + t4 * 4u]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.s_k[buf][kr][ko + 16u + t4 * 4u]);
            mma_m16n8k32_fp8<UseQmmaSf>(d0, d1, d2, d3, qa[ki][0], qa[ki][1], qa[ki][2], qa[ki][3], b0, b1);
        }
#else
#pragma unroll
        for (uint32_t ki = 0u; ki < 8u; ++ki) {
            const uint32_t ko = ki * 16u;
            const uint32_t b0 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_k[buf][kr][ko + t4 * 2u]));
            const uint32_t b1 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_k[buf][kr][ko + 8u + t4 * 2u]));
            mma_m16n8k16_f16(d0, d1, d2, d3, qa16[ki][0], qa16[ki][1], qa16[ki][2], qa16[ki][3], b0, b1);
        }
#endif

        const uint32_t c0 = nw * 8u + t4 * 2u;
        const uint32_t c1 = c0 + 1u;
        const float ksc0 = sm.s_ksc[buf][c0];
        const float ksc1 = sm.s_ksc[buf][c1];

        // Exact ReLU per head + unconditional warp-wide sum across all 4 heads (lane ^ 4, lane ^ 8).
        float r0 = fmaxf(0.0f, d0 * qsc_lo * ksc0);
        float r1 = fmaxf(0.0f, d1 * qsc_lo * ksc1);
        r0 += __shfl_xor_sync(0xffffffffu, r0, 4);
        r0 += __shfl_xor_sync(0xffffffffu, r0, 8);
        r1 += __shfl_xor_sync(0xffffffffu, r1, 4);
        r1 += __shfl_xor_sync(0xffffffffu, r1, 8);

        float r2 = fmaxf(0.0f, d2 * qsc_hi * ksc0);
        float r3 = fmaxf(0.0f, d3 * qsc_hi * ksc1);
        r2 += __shfl_xor_sync(0xffffffffu, r2, 4);
        r2 += __shfl_xor_sync(0xffffffffu, r2, 8);
        r3 += __shfl_xor_sync(0xffffffffu, r3, 4);
        r3 += __shfl_xor_sync(0xffffffffu, r3, 8);

        if (valid_lo && h_loc == 0u) {
            const uint32_t g0 = gb + c0;
            const uint32_t g1 = gb + c1;
            if (g0 < row_blocks_lo && g0 < scores_stride) {
                scores_chunk[static_cast<size_t>(bl_lo) * scores_stride + g0] = r0;
            }
            if (g1 < row_blocks_lo && g1 < scores_stride) {
                scores_chunk[static_cast<size_t>(bl_lo) * scores_stride + g1] = r1;
            }
        }
        if (valid_hi && h_loc == 0u) {
            const uint32_t g0 = gb + c0;
            const uint32_t g1 = gb + c1;
            if (g0 < row_blocks_hi && g0 < scores_stride) {
                scores_chunk[static_cast<size_t>(bl_hi) * scores_stride + g0] = r2;
            }
            if (g1 < row_blocks_hi && g1 < scores_stride) {
                scores_chunk[static_cast<size_t>(bl_hi) * scores_stride + g1] = r3;
            }
        }
    };

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (UseCpAsync) {
        const uint32_t gl_async = tid >> 3;  // 0..31 (1 block/8 threads)
        const uint32_t ch_async = tid & 7u;  // 0..7 (16 B/thread -> 128 B/block)
        auto issue_async_tile = [&](uint32_t tile_idx, uint32_t buf) {
            const uint32_t g = tile_idx * 32u + gl_async;
            uint8_t* dst = &sm.s_k[buf][gl_async][ch_async * 16u];
            if (g < max_blocks) {
                const uint8_t* ip = kv_layer_idx_fp8_ro(kv, g >> QsaKvView::kPageIdxShift);
                const uint32_t lb = g & QsaKvView::kPageIdxMask;
                qsa_cp_async_16b_cg(dst, ip + static_cast<size_t>(lb) * 128u + ch_async * 16u);
                if (ch_async == 0u) {
                    sm.s_ksc[buf][gl_async] =
                        f16_to_f32(reinterpret_cast<const uint16_t*>(ip + QsaKvView::kIdxFp8ScaleOff)[lb]);
                }
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                if (ch_async == 0u) sm.s_ksc[buf][gl_async] = 0.0f;
            }
            qsa_cp_async_commit();
        };

        issue_async_tile(blockIdx.x, 0u);
        qsa_cp_async_wait0();
        __syncthreads();

        uint32_t buf = 0u;
        for (uint32_t tile = blockIdx.x; tile < n_tiles; tile += gridDim.x, buf ^= 1u) {
            const uint32_t next_tile = tile + gridDim.x;
            if (next_tile < n_tiles) {
                issue_async_tile(next_tile, buf ^ 1u);
            }
            compute_tile(tile, buf);
            if (next_tile < n_tiles) {
                qsa_cp_async_wait0();
                __syncthreads();
            }
        }
    } else
#endif
    {
        for (uint32_t tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
            const uint32_t gb = tile * 32u;
            for (uint32_t gl = wid; gl < 32u; gl += 8u) {
                const uint32_t g = gb + gl;
                if (g < max_blocks) {
                    const uint8_t* ip = kv_layer_idx_fp8_ro(kv, g >> QsaKvView::kPageIdxShift);
                    const uint32_t lb = g & QsaKvView::kPageIdxMask;
                    reinterpret_cast<uint32_t*>(&sm.s_k[0][gl][0])[lane] =
                        reinterpret_cast<const uint32_t*>(ip + static_cast<size_t>(lb) * 128u)[lane];
                    if (lane == 0u) {
                        sm.s_ksc[0][gl] = f16_to_f32(reinterpret_cast<const uint16_t*>(ip + QsaKvView::kIdxFp8ScaleOff)[lb]);
                    }
                } else {
                    reinterpret_cast<uint32_t*>(&sm.s_k[0][gl][0])[lane] = 0u;
                    if (lane == 0u) sm.s_ksc[0][gl] = 0.0f;
                }
            }
            __syncthreads();
            compute_tile(tile, 0u);
            __syncthreads();
        }
    }
    pdl_trigger();
}

// Phase 8A: 16-query x 64-block FP8-TC Batched Prefill QSA Indexer Scorer (q4x/qfnx pattern).
// Shares each decoded 64-block FP8 K_idx tile across 16 queries x 4 heads = 64 rows (2x less K_idx traffic,
// 4x MMAs/tile vs 8x32 kernel, 17.9 KiB SMEM -> up to 5 CTAs/SM, early-exits dense groups!).
// Grid: (n_splits, (batch + 15) / 16), Block: 256 (8 warps = 2 M-groups x 4 N-warps).
template <bool UseQmmaSf = true>
__global__ void __launch_bounds__(256, 2)
qsa_indexer_score_fp8tc_prefill_kernel(const float* __restrict__ idx_qk_batch,
                                       uint32_t idx_qk_stride,
                                       const float* __restrict__ q_ln,
                                       float* __restrict__ block_scores_batch,
                                       uint32_t scores_stride,
                                       int32_t orig_base_pos,
                                       uint32_t batch,
                                       int32_t budget,
                                       uint32_t idx_heads,
                                       uint32_t idx_dim,
                                       uint32_t n_rot,
                                       float eps,
                                       float theta_scale,
                                       QsaKvView kv,
                                       int32_t rope_delta,
                                       const int32_t* __restrict__ mrope_pos_3d_all) {
    struct IdxFp8Tc16x64Smem {
        alignas(16) uint8_t s_q[16][4][128];  //  8,192 B
        alignas(16) float s_qsc[16][4];       //    256 B
        alignas(16) uint8_t s_k[64][144];     //  9,216 B (36 words/row -> 0 bank conflicts on LDS.32!)
        alignas(16) float s_ksc[64];          //    256 B
    };
    static_assert(sizeof(IdxFp8Tc16x64Smem) <= 18432u, "IdxFp8Tc16x64Smem must fit <= 18 KiB");
    __shared__ IdxFp8Tc16x64Smem sm;

    const uint32_t y_off = blockIdx.y * 16u;
    if (y_off >= batch || idx_heads == 0u || idx_heads > 4u || idx_dim != 128u) return;
    const uint32_t local_batch = min(16u, batch - y_off);
    const int32_t max_seq_signed = orig_base_pos + static_cast<int32_t>(y_off + local_batch);
    if (max_seq_signed <= budget) return;  // Entire 16-token group is dense -> zero work!

    const uint32_t max_blocks = static_cast<uint32_t>(max_seq_signed) >> 2;
    const uint32_t n_tiles = (max_blocks + 63u) >> 6;
    if (blockIdx.x >= n_tiles) return;

    const float* q_chunk = idx_qk_batch + static_cast<size_t>(y_off) * idx_qk_stride;
    float* scores_chunk = block_scores_batch + static_cast<size_t>(y_off) * scores_stride;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t t4 = lane & 3u;
    const uint32_t half_rot = n_rot >> 1;

    for (uint32_t i = tid; i < 16u * 4u * 32u; i += 256u) {
        reinterpret_cast<uint32_t*>(&sm.s_q[0][0][0])[i] = 0u;
    }
    if (tid < 64u) {
        (&sm.s_qsc[0][0])[tid] = 0.0f;
    }
    const float qln0 = q_ln[lane];
    const float qln1 = q_ln[lane + 32u];
    const float qln2 = q_ln[lane + 64u];
    const float qln3 = q_ln[lane + 96u];
    __syncthreads();

    // 1. 8-warp-parallel in-register RMSNorm + RoPE + FP8-E4M3 Q-prep for 16 tokens x 4 heads.
    const uint32_t total_qh = local_batch * idx_heads;
    for (uint32_t q_idx = wid; q_idx < total_qh; q_idx += 8u) {
        const uint32_t step = q_idx / idx_heads;
        const uint32_t h = q_idx - step * idx_heads;
        const int32_t cur_pos = orig_base_pos + static_cast<int32_t>(y_off + step);
        if (cur_pos + 1 <= budget) continue;

        const float* qr = q_chunk + static_cast<size_t>(step) * idx_qk_stride + static_cast<size_t>(h) * 128u;
        const float x0 = qr[lane];
        const float x1 = qr[lane + 32u];
        const float x2 = qr[lane + 64u];
        const float x3 = qr[lane + 96u];
        const float ss = warp_sum(fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3))));
        const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);
        float y0 = x0 * inv_rms * qln0;
        float y1 = x1 * inv_rms * qln1;
        float y2 = x2 * inv_rms * qln2;
        float y3 = x3 * inv_rms * qln3;

        if (n_rot == 64u) {
            const int32_t p_axis = (mrope_pos_3d_all != nullptr)
                                       ? mrope_pos_3d_all[static_cast<size_t>(cur_pos) * 3u + (lane % 3u)]
                                       : (cur_pos + rope_delta);
            float s_ang, c_ang;
            qsa_rope_sincos(p_axis, lane, theta_scale, s_ang, c_ang);
            const float r0 = y0 * c_ang - y1 * s_ang;
            const float r1 = y0 * s_ang + y1 * c_ang;
            y0 = r0;
            y1 = r1;
        } else if (n_rot > 0u) {
            auto pick_seg = [&](uint32_t seg_idx) -> float {
                return (seg_idx == 0u) ? y0 : ((seg_idx == 1u) ? y1 : ((seg_idx == 2u) ? y2 : y3));
            };
            float ny0 = y0, ny1 = y1, ny2 = y2, ny3 = y3;
#pragma unroll
            for (uint32_t seg = 0u; seg < 4u; ++seg) {
                const uint32_t d = seg * 32u + lane;
                if (d < n_rot) {
                    const uint32_t pair = (d < half_rot) ? d : (d - half_rot);
                    const uint32_t p_seg = pair >> 5;
                    const uint32_t p_lane = pair & 31u;
                    const uint32_t q_seg = (pair + half_rot) >> 5;
                    const uint32_t q_lane = (pair + half_rot) & 31u;
                    const float a = __shfl_sync(0xffffffffu, pick_seg(p_seg), p_lane);
                    const float z = __shfl_sync(0xffffffffu, pick_seg(q_seg), q_lane);
                    const int32_t p_axis = (mrope_pos_3d_all != nullptr)
                                               ? mrope_pos_3d_all[static_cast<size_t>(cur_pos) * 3u + (pair % 3u)]
                                               : (cur_pos + rope_delta);
                    float s_ang, c_ang;
                    qsa_rope_sincos(p_axis, pair, theta_scale, s_ang, c_ang);
                    const float rv = (d < half_rot) ? (a * c_ang - z * s_ang) : (a * s_ang + z * c_ang);
                    if (seg == 0u) ny0 = rv;
                    else if (seg == 1u) ny1 = rv;
                    else if (seg == 2u) ny2 = rv;
                    else ny3 = rv;
                }
            }
            y0 = ny0; y1 = ny1; y2 = ny2; y3 = ny3;
        }

        const float am = warp_max(fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
        const float qsc = fmaxf(am * (1.0f / 448.0f), 1e-12f);
        const float inv_qsc = 1.0f / qsc;
        sm.s_q[step][h][lane + 0u] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(y0 * inv_qsc, __NV_SATFINITE, __NV_E4M3));
        sm.s_q[step][h][lane + 32u] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(y1 * inv_qsc, __NV_SATFINITE, __NV_E4M3));
        sm.s_q[step][h][lane + 64u] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(y2 * inv_qsc, __NV_SATFINITE, __NV_E4M3));
        sm.s_q[step][h][lane + 96u] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(y3 * inv_qsc, __NV_SATFINITE, __NV_E4M3));
        if (lane == 0u) sm.s_qsc[step][h] = qsc;
    }
    __syncthreads();

    // 2. 8 warps = 2 M-groups (8 tokens = 2 M=16 tiles each) x 4 N-warps (16 K-blocks = 2 N=8 tiles each -> 64/tile).
    const uint32_t m_grp = wid >> 2;
    const uint32_t nw = wid & 3u;
    const uint32_t h_loc = grp & 3u;

    uint32_t bl_lo[2], bl_hi[2];
    bool valid_lo[2], valid_hi[2];
    uint32_t row_blocks_lo[2], row_blocks_hi[2];
    float qsc_lo[2], qsc_hi[2];
#pragma unroll
    for (uint32_t mt = 0u; mt < 2u; ++mt) {
        const uint32_t tbase = m_grp * 8u + mt * 4u;
        bl_lo[mt] = tbase + (grp >> 2);
        bl_hi[mt] = tbase + 2u + (grp >> 2);
        valid_lo[mt] = false;
        valid_hi[mt] = false;
        row_blocks_lo[mt] = 0u;
        row_blocks_hi[mt] = 0u;
        if (bl_lo[mt] < local_batch) {
            const uint32_t sl = static_cast<uint32_t>(orig_base_pos + static_cast<int32_t>(y_off + bl_lo[mt]) + 1);
            valid_lo[mt] = (static_cast<int32_t>(sl) > budget);
            row_blocks_lo[mt] = sl >> 2;
        }
        if (bl_hi[mt] < local_batch) {
            const uint32_t sl = static_cast<uint32_t>(orig_base_pos + static_cast<int32_t>(y_off + bl_hi[mt]) + 1);
            valid_hi[mt] = (static_cast<int32_t>(sl) > budget);
            row_blocks_hi[mt] = sl >> 2;
        }
        qsc_lo[mt] = (valid_lo[mt] && h_loc < idx_heads) ? sm.s_qsc[bl_lo[mt]][h_loc] : 0.0f;
        qsc_hi[mt] = (valid_hi[mt] && h_loc < idx_heads) ? sm.s_qsc[bl_hi[mt]][h_loc] : 0.0f;
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t qa[2][4][4];
#pragma unroll
    for (uint32_t mt = 0u; mt < 2u; ++mt) {
#pragma unroll
        for (uint32_t ki = 0u; ki < 4u; ++ki) {
            const uint32_t ko = ki * 32u;
            qa[mt][ki][0] = valid_lo[mt] ? *reinterpret_cast<const uint32_t*>(&sm.s_q[bl_lo[mt]][h_loc][ko + t4 * 4u]) : 0u;
            qa[mt][ki][1] = valid_hi[mt] ? *reinterpret_cast<const uint32_t*>(&sm.s_q[bl_hi[mt]][h_loc][ko + t4 * 4u]) : 0u;
            qa[mt][ki][2] = valid_lo[mt] ? *reinterpret_cast<const uint32_t*>(&sm.s_q[bl_lo[mt]][h_loc][ko + 16u + t4 * 4u]) : 0u;
            qa[mt][ki][3] = valid_hi[mt] ? *reinterpret_cast<const uint32_t*>(&sm.s_q[bl_hi[mt]][h_loc][ko + 16u + t4 * 4u]) : 0u;
        }
    }
#endif

    // 3. Tile-strided loop over 64-block FP8 K_idx tiles (shared across all 16 queries x 4 heads!).
    for (uint32_t tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
        const uint32_t gb = tile * 64u;
#pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            const uint32_t gl = wid + r * 8u;
            const uint32_t g = gb + gl;
            if (g < max_blocks) {
                const uint8_t* ip = kv_layer_idx_fp8_ro(kv, g >> QsaKvView::kPageIdxShift);
                const uint32_t lb = g & QsaKvView::kPageIdxMask;
                reinterpret_cast<uint32_t*>(&sm.s_k[gl][0])[lane] =
                    reinterpret_cast<const uint32_t*>(ip + static_cast<size_t>(lb) * 128u)[lane];
                if (lane == 0u) {
                    sm.s_ksc[gl] = f16_to_f32(reinterpret_cast<const uint16_t*>(ip + QsaKvView::kIdxFp8ScaleOff)[lb]);
                }
            } else {
                reinterpret_cast<uint32_t*>(&sm.s_k[gl][0])[lane] = 0u;
                if (lane == 0u) sm.s_ksc[gl] = 0.0f;
            }
        }
        __syncthreads();

#pragma unroll
        for (uint32_t nt = 0u; nt < 2u; ++nt) {
            const uint32_t kr = nw * 16u + nt * 8u + grp;
            const uint32_t c0 = nw * 16u + nt * 8u + t4 * 2u;
            const uint32_t c1 = c0 + 1u;
            const float ksc0 = sm.s_ksc[c0];
            const float ksc1 = sm.s_ksc[c1];
            const uint32_t g0 = gb + c0;
            const uint32_t g1 = gb + c1;

            float d0[2] = {0.0f, 0.0f};
            float d1[2] = {0.0f, 0.0f};
            float d2[2] = {0.0f, 0.0f};
            float d3[2] = {0.0f, 0.0f};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#pragma unroll
            for (uint32_t ki = 0u; ki < 4u; ++ki) {
                const uint32_t ko = ki * 32u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.s_k[kr][ko + t4 * 4u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.s_k[kr][ko + 16u + t4 * 4u]);
                mma_m16n8k32_fp8<UseQmmaSf>(d0[0], d1[0], d2[0], d3[0],
                                            qa[0][ki][0], qa[0][ki][1], qa[0][ki][2], qa[0][ki][3], b0, b1);
                mma_m16n8k32_fp8<UseQmmaSf>(d0[1], d1[1], d2[1], d3[1],
                                            qa[1][ki][0], qa[1][ki][1], qa[1][ki][2], qa[1][ki][3], b0, b1);
            }
#else
#pragma unroll
            for (uint32_t ki = 0u; ki < 8u; ++ki) {
                const uint32_t ko = ki * 16u;
                const uint32_t b0 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_k[kr][ko + t4 * 2u]));
                const uint32_t b1 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_k[kr][ko + 8u + t4 * 2u]));
#pragma unroll
                for (uint32_t mt = 0u; mt < 2u; ++mt) {
                    const uint32_t a0 = valid_lo[mt] ? fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q[bl_lo[mt]][h_loc][ko + t4 * 2u])) : 0u;
                    const uint32_t a1 = valid_hi[mt] ? fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q[bl_hi[mt]][h_loc][ko + t4 * 2u])) : 0u;
                    const uint32_t a2 = valid_lo[mt] ? fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q[bl_lo[mt]][h_loc][ko + 8u + t4 * 2u])) : 0u;
                    const uint32_t a3 = valid_hi[mt] ? fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q[bl_hi[mt]][h_loc][ko + 8u + t4 * 2u])) : 0u;
                    mma_m16n8k16_f16(d0[mt], d1[mt], d2[mt], d3[mt], a0, a1, a2, a3, b0, b1);
                }
            }
#endif

#pragma unroll
            for (uint32_t mt = 0u; mt < 2u; ++mt) {
                float r0 = fmaxf(0.0f, d0[mt] * qsc_lo[mt] * ksc0);
                float r1 = fmaxf(0.0f, d1[mt] * qsc_lo[mt] * ksc1);
                r0 += __shfl_xor_sync(0xffffffffu, r0, 4);
                r0 += __shfl_xor_sync(0xffffffffu, r0, 8);
                r1 += __shfl_xor_sync(0xffffffffu, r1, 4);
                r1 += __shfl_xor_sync(0xffffffffu, r1, 8);

                float r2 = fmaxf(0.0f, d2[mt] * qsc_hi[mt] * ksc0);
                float r3 = fmaxf(0.0f, d3[mt] * qsc_hi[mt] * ksc1);
                r2 += __shfl_xor_sync(0xffffffffu, r2, 4);
                r2 += __shfl_xor_sync(0xffffffffu, r2, 8);
                r3 += __shfl_xor_sync(0xffffffffu, r3, 4);
                r3 += __shfl_xor_sync(0xffffffffu, r3, 8);

                if (valid_lo[mt] && h_loc == 0u) {
                    if (g0 < row_blocks_lo[mt] && g0 < scores_stride) {
                        scores_chunk[static_cast<size_t>(bl_lo[mt]) * scores_stride + g0] = r0;
                    }
                    if (g1 < row_blocks_lo[mt] && g1 < scores_stride) {
                        scores_chunk[static_cast<size_t>(bl_lo[mt]) * scores_stride + g1] = r1;
                    }
                }
                if (valid_hi[mt] && h_loc == 0u) {
                    if (g0 < row_blocks_hi[mt] && g0 < scores_stride) {
                        scores_chunk[static_cast<size_t>(bl_hi[mt]) * scores_stride + g0] = r2;
                    }
                    if (g1 < row_blocks_hi[mt] && g1 < scores_stride) {
                        scores_chunk[static_cast<size_t>(bl_hi[mt]) * scores_stride + g1] = r3;
                    }
                }
            }
        }
        __syncthreads();
    }
}

// sm_61 (no tensor cores) version of qsa_indexer_score_fp8tc_prefill_kernel (EXTENSA_QSA_IDX_SM61=0 = the original,
// whose mma_m16n8k16_f16 is emulated with 32 shuffles per 64 FMAs). Same Q prep (verbatim), same FP8 values, and the
// same per-score arithmetic: the emulated MMA computes each (query-head, key) dot as ONE fmaf chain from 0 over the
// k order 1,0,3,2,..,127,126 (exact FP8 products), then relu((d * qsc) * ksc) per head and (r0 + r1) + (r2 + r3).
// Here each thread runs that chain itself for 4 heads x 2 keys from FP32 shared-memory copies of Q and K, so scores
// are bit-identical. 16 queries x 32 keys per tile; Q (32 KiB) + one union of the Q prep / K tile (16 KiB) = 48 KiB.
__global__ void __launch_bounds__(256, 2)
qsa_indexer_score_fp8_prefill_sm61_kernel(const float* __restrict__ idx_qk_batch,
                                          uint32_t idx_qk_stride,
                                          const float* __restrict__ q_ln,
                                          float* __restrict__ block_scores_batch,
                                          uint32_t scores_stride,
                                          int32_t orig_base_pos,
                                          uint32_t batch,
                                          int32_t budget,
                                          uint32_t idx_heads,
                                          uint32_t idx_dim,
                                          uint32_t n_rot,
                                          float eps,
                                          float theta_scale,
                                          QsaKvView kv,
                                          int32_t rope_delta,
                                          const int32_t* __restrict__ mrope_pos_3d_all) {
    struct PrepSmem {
        alignas(16) uint8_t s_q[16][4][128];  //  8,192 B
        alignas(16) float s_qsc[16][4];       //    256 B
    };
    struct Sm61Smem {
        alignas(16) float s_qf[128][16][4];   // 32,768 B: Q as FP32, [k][query][head]
        union {
            PrepSmem prep;
            alignas(16) float s_kf[128][32];  // 16,384 B: K tile as FP32 (unscaled FP8 values), [k][key]
        } u;
    };
    static_assert(sizeof(Sm61Smem) <= 49152u, "Sm61Smem must fit 48 KiB");
    __shared__ Sm61Smem smx;
    auto& sm = smx.u.prep;

    const uint32_t y_off = blockIdx.y * 16u;
    if (y_off >= batch || idx_heads == 0u || idx_heads > 4u || idx_dim != 128u) return;
    const uint32_t local_batch = min(16u, batch - y_off);
    const int32_t max_seq_signed = orig_base_pos + static_cast<int32_t>(y_off + local_batch);
    if (max_seq_signed <= budget) return;  // Entire 16-token group is dense -> zero work!

    const uint32_t max_blocks = static_cast<uint32_t>(max_seq_signed) >> 2;
    if (blockIdx.x >= ((max_blocks + 31u) >> 5)) return;   // 32-key tiles here

    const float* q_chunk = idx_qk_batch + static_cast<size_t>(y_off) * idx_qk_stride;
    float* scores_chunk = block_scores_batch + static_cast<size_t>(y_off) * scores_stride;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t t4 = lane & 3u;
    const uint32_t half_rot = n_rot >> 1;

    for (uint32_t i = tid; i < 16u * 4u * 32u; i += 256u) {
        reinterpret_cast<uint32_t*>(&sm.s_q[0][0][0])[i] = 0u;
    }
    if (tid < 64u) {
        (&sm.s_qsc[0][0])[tid] = 0.0f;
    }
    const float qln0 = q_ln[lane];
    const float qln1 = q_ln[lane + 32u];
    const float qln2 = q_ln[lane + 64u];
    const float qln3 = q_ln[lane + 96u];
    __syncthreads();

    // 1. 8-warp-parallel in-register RMSNorm + RoPE + FP8-E4M3 Q-prep for 16 tokens x 4 heads.
    const uint32_t total_qh = local_batch * idx_heads;
    for (uint32_t q_idx = wid; q_idx < total_qh; q_idx += 8u) {
        const uint32_t step = q_idx / idx_heads;
        const uint32_t h = q_idx - step * idx_heads;
        const int32_t cur_pos = orig_base_pos + static_cast<int32_t>(y_off + step);
        if (cur_pos + 1 <= budget) continue;

        const float* qr = q_chunk + static_cast<size_t>(step) * idx_qk_stride + static_cast<size_t>(h) * 128u;
        const float x0 = qr[lane];
        const float x1 = qr[lane + 32u];
        const float x2 = qr[lane + 64u];
        const float x3 = qr[lane + 96u];
        const float ss = warp_sum(fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3))));
        const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);
        float y0 = x0 * inv_rms * qln0;
        float y1 = x1 * inv_rms * qln1;
        float y2 = x2 * inv_rms * qln2;
        float y3 = x3 * inv_rms * qln3;

        if (n_rot == 64u) {
            const int32_t p_axis = (mrope_pos_3d_all != nullptr)
                                       ? mrope_pos_3d_all[static_cast<size_t>(cur_pos) * 3u + (lane % 3u)]
                                       : (cur_pos + rope_delta);
            float s_ang, c_ang;
            qsa_rope_sincos(p_axis, lane, theta_scale, s_ang, c_ang);
            const float r0 = y0 * c_ang - y1 * s_ang;
            const float r1 = y0 * s_ang + y1 * c_ang;
            y0 = r0;
            y1 = r1;
        } else if (n_rot > 0u) {
            auto pick_seg = [&](uint32_t seg_idx) -> float {
                return (seg_idx == 0u) ? y0 : ((seg_idx == 1u) ? y1 : ((seg_idx == 2u) ? y2 : y3));
            };
            float ny0 = y0, ny1 = y1, ny2 = y2, ny3 = y3;
#pragma unroll
            for (uint32_t seg = 0u; seg < 4u; ++seg) {
                const uint32_t d = seg * 32u + lane;
                if (d < n_rot) {
                    const uint32_t pair = (d < half_rot) ? d : (d - half_rot);
                    const uint32_t p_seg = pair >> 5;
                    const uint32_t p_lane = pair & 31u;
                    const uint32_t q_seg = (pair + half_rot) >> 5;
                    const uint32_t q_lane = (pair + half_rot) & 31u;
                    const float a = __shfl_sync(0xffffffffu, pick_seg(p_seg), p_lane);
                    const float z = __shfl_sync(0xffffffffu, pick_seg(q_seg), q_lane);
                    const int32_t p_axis = (mrope_pos_3d_all != nullptr)
                                               ? mrope_pos_3d_all[static_cast<size_t>(cur_pos) * 3u + (pair % 3u)]
                                               : (cur_pos + rope_delta);
                    float s_ang, c_ang;
                    qsa_rope_sincos(p_axis, pair, theta_scale, s_ang, c_ang);
                    const float rv = (d < half_rot) ? (a * c_ang - z * s_ang) : (a * s_ang + z * c_ang);
                    if (seg == 0u) ny0 = rv;
                    else if (seg == 1u) ny1 = rv;
                    else if (seg == 2u) ny2 = rv;
                    else ny3 = rv;
                }
            }
            y0 = ny0; y1 = ny1; y2 = ny2; y3 = ny3;
        }

        const float am = warp_max(fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
        const float qsc = fmaxf(am * (1.0f / 448.0f), 1e-12f);
        const float inv_qsc = 1.0f / qsc;
        sm.s_q[step][h][lane + 0u] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(y0 * inv_qsc, __NV_SATFINITE, __NV_E4M3));
        sm.s_q[step][h][lane + 32u] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(y1 * inv_qsc, __NV_SATFINITE, __NV_E4M3));
        sm.s_q[step][h][lane + 64u] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(y2 * inv_qsc, __NV_SATFINITE, __NV_E4M3));
        sm.s_q[step][h][lane + 96u] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(y3 * inv_qsc, __NV_SATFINITE, __NV_E4M3));
        if (lane == 0u) sm.s_qsc[step][h] = qsc;
    }
    __syncthreads();

    // 2. Q to FP32 [k][query][head] (exact: FP8 -> f16 -> f32) and per-thread Q scales.
    for (uint32_t i = tid; i < 128u * 16u * 4u; i += 256u) {
        const uint32_t k = i >> 6;
        const uint32_t qh = i & 63u;
        const uint32_t q = qh >> 2;
        const uint32_t h = qh & 3u;
        const uint32_t k2 = k & ~1u;
        const uint32_t hp = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q[q][h][k2]));
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hp));
        smx.s_qf[k][q][h] = (k & 1u) ? f.y : f.x;
    }
    const uint32_t my_q = (wid << 1) + (lane >> 4);   // query of this thread (2 per warp)
    const uint32_t my_kp = lane & 15u;                // key pair inside the 32-key tile
    float qsc[4];
#pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) qsc[h] = sm.s_qsc[my_q][h];
    bool q_valid = false;
    uint32_t q_blocks = 0u;
    if (my_q < local_batch) {
        const uint32_t sl = static_cast<uint32_t>(orig_base_pos + static_cast<int32_t>(y_off + my_q) + 1);
        q_valid = (static_cast<int32_t>(sl) > budget);
        q_blocks = sl >> 2;
    }
    __syncthreads();   // prep smem is dead from here; the union becomes the K tile

    const uint32_t n_tiles32 = (max_blocks + 31u) >> 5;
    for (uint32_t tile = blockIdx.x; tile < n_tiles32; tile += gridDim.x) {
        const uint32_t gb = tile * 32u;
        // Stage 32 keys x 128 FP8 -> FP32 (thread: 1 key, 16 values; warp w: keys 4w..4w+3).
        {
            const uint32_t kk = tid >> 3;              // 0..31
            const uint32_t c16 = (tid & 7u) * 16u;     // 16-value column block
            const uint32_t g = gb + kk;
            uint4 raw = make_uint4(0u, 0u, 0u, 0u);
            if (g < max_blocks) {
                const uint8_t* ip = kv_layer_idx_fp8_ro(kv, g >> QsaKvView::kPageIdxShift);
                raw = *reinterpret_cast<const uint4*>(ip + static_cast<size_t>(g & QsaKvView::kPageIdxMask) * 128u + c16);
            }
            const uint32_t w4[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
#pragma unroll
                for (uint32_t hw = 0u; hw < 2u; ++hw) {
                    const uint32_t hp = fp8x2_to_f16x2_u32(static_cast<uint16_t>(w4[j] >> (16u * hw)));
                    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hp));
                    smx.u.s_kf[c16 + j * 4u + hw * 2u][kk] = f.x;
                    smx.u.s_kf[c16 + j * 4u + hw * 2u + 1u][kk] = f.y;
                }
            }
        }
        __syncthreads();

        float d[4][2];
#pragma unroll
        for (uint32_t h = 0u; h < 4u; ++h) { d[h][0] = 0.0f; d[h][1] = 0.0f; }
#pragma unroll 4
        for (uint32_t k = 0u; k < 128u; k += 2u) {
            const float4 qa = *reinterpret_cast<const float4*>(&smx.s_qf[k + 1u][my_q][0]);
            const float2 ka = *reinterpret_cast<const float2*>(&smx.u.s_kf[k + 1u][my_kp * 2u]);
            const float4 qb = *reinterpret_cast<const float4*>(&smx.s_qf[k][my_q][0]);
            const float2 kb = *reinterpret_cast<const float2*>(&smx.u.s_kf[k][my_kp * 2u]);
            d[0][0] = fmaf(qb.x, kb.x, fmaf(qa.x, ka.x, d[0][0]));
            d[1][0] = fmaf(qb.y, kb.x, fmaf(qa.y, ka.x, d[1][0]));
            d[2][0] = fmaf(qb.z, kb.x, fmaf(qa.z, ka.x, d[2][0]));
            d[3][0] = fmaf(qb.w, kb.x, fmaf(qa.w, ka.x, d[3][0]));
            d[0][1] = fmaf(qb.x, kb.y, fmaf(qa.x, ka.y, d[0][1]));
            d[1][1] = fmaf(qb.y, kb.y, fmaf(qa.y, ka.y, d[1][1]));
            d[2][1] = fmaf(qb.z, kb.y, fmaf(qa.z, ka.y, d[2][1]));
            d[3][1] = fmaf(qb.w, kb.y, fmaf(qa.w, ka.y, d[3][1]));
        }

        if (q_valid) {
            const uint8_t* ip_any = nullptr;
#pragma unroll
            for (uint32_t c = 0u; c < 2u; ++c) {
                const uint32_t g = gb + my_kp * 2u + c;
                if (g < q_blocks && g < scores_stride) {
                    ip_any = kv_layer_idx_fp8_ro(kv, g >> QsaKvView::kPageIdxShift);
                    const float ksc = f16_to_f32(reinterpret_cast<const uint16_t*>(ip_any + QsaKvView::kIdxFp8ScaleOff)[g & QsaKvView::kPageIdxMask]);
                    const float r0 = fmaxf(0.0f, d[0][c] * qsc[0] * ksc);
                    const float r1 = fmaxf(0.0f, d[1][c] * qsc[1] * ksc);
                    const float r2 = fmaxf(0.0f, d[2][c] * qsc[2] * ksc);
                    const float r3 = fmaxf(0.0f, d[3][c] * qsc[3] * ksc);
                    scores_chunk[static_cast<size_t>(my_q) * scores_stride + g] = (r0 + r1) + (r2 + r3);
                }
            }
        }
        __syncthreads();
    }
}

// sm_61 (no tensor cores) version of qsa_indexer_score_fp8tc_window_kernel for verify windows (batch <= 8;
// EXTENSA_QSA_IDX_WIN_SM61=0 = the original, whose mma_m16n8k16_f16 is emulated with shuffles and whose 32-key tiles
// are loaded synchronously by one warp per key). Same Q prep (the window kernel's, with the contractions nvcc picks
// there pinned by __fmaf_rn/__fmul_rn so the FP8 Q bytes match), same FP8 values, same per-score arithmetic
// as the emulated MMA: each (query, head, key) dot is ONE fmaf chain from 0 over the k order 1,0,3,2,..,127,126 of the
// exact FP8 products, then relu((d * qsc) * ksc) per head and (r0 + r1) + (r2 + r3), so scores are bit-identical.
// Thread = (key, head pair): 128 keys per tile, both lanes of a key run 2 heads each for all queries of the window;
// the next tile's FP8 keys are loaded into registers while the current tile is computed.
// NQ is the window's query count at compile time (8 = any batch <= 8, the first version): with NQ = batch the
// unrolled query loops no longer issue predicated-off FMAs and shared loads for absent queries (same arithmetic).
template <uint32_t NQ>
__global__ void __launch_bounds__(256, 2)
qsa_indexer_score_fp8_window_sm61_kernel(const float* __restrict__ idx_qk_batch,
                                         uint32_t idx_qk_stride,
                                         const float* __restrict__ q_ln,
                                         float* __restrict__ block_scores_batch,
                                         uint32_t scores_stride,
                                         int32_t orig_base_pos,
                                         uint32_t step_off,
                                         uint32_t batch,
                                         int32_t budget,
                                         uint32_t idx_heads,
                                         uint32_t idx_dim,
                                         uint32_t n_rot,
                                         float eps,
                                         float theta_scale,
                                         QsaKvView kv,
                                         uint32_t branch_split,
                                         int32_t rope_delta,
                                         const int32_t* __restrict__ mrope_pos_3d_all,
                                         TreeSpecDesc tree) {
    struct WinSm61Smem {
        alignas(16) uint8_t s_q[8][4][128];    //  4,096 B
        alignas(16) float s_qsc[8][4];         //    128 B
        alignas(16) float s_qf[128][8][4];     // 16,384 B: Q as FP32, [k][query][head]
        alignas(16) uint8_t s_k[128][144];     // 18,432 B: K tile FP8, 144 B rows (conflict-free 16 B reads)
    };
    static_assert(sizeof(WinSm61Smem) <= 49152u, "WinSm61Smem must fit 48 KiB");
    __shared__ WinSm61Smem sm;

    if (batch == 0u || idx_heads == 0u || idx_heads > 4u || idx_dim != 128u) return;
    const uint32_t local_batch = min(8u, batch);
    const float* q_chunk = idx_qk_batch;
    float* scores_chunk = block_scores_batch;
    const uint32_t eff_step_off = step_off;

    const uint32_t max_seq = static_cast<uint32_t>(orig_base_pos + static_cast<int32_t>(eff_step_off + local_batch));
    const uint32_t max_blocks = max_seq >> 2;
    const uint32_t n_tiles = (max_blocks + 127u) >> 7;
    if (blockIdx.x >= n_tiles) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t half_rot = n_rot >> 1;

    for (uint32_t i = tid; i < 8u * 4u * 32u; i += 256u) {
        reinterpret_cast<uint32_t*>(&sm.s_q[0][0][0])[i] = 0u;
    }
    if (tid < 32u) {
        (&sm.s_qsc[0][0])[tid] = 0.0f;
    }
    const float qln0 = q_ln[lane];
    const float qln1 = q_ln[lane + 32u];
    const float qln2 = q_ln[lane + 64u];
    const float qln3 = q_ln[lane + 96u];
    __syncthreads();

    // 1. Q prep as in qsa_indexer_score_fp8tc_window_kernel (rsqrt argument and RoPE contractions pinned).
    const uint32_t total_qh = local_batch * idx_heads;
    for (uint32_t q_idx = wid; q_idx < total_qh; q_idx += 8u) {
        const uint32_t step = q_idx / idx_heads;
        const uint32_t h = q_idx - step * idx_heads;
        const uint32_t gstep = eff_step_off + step;
        const int32_t seq_i = qsa_tree_seq_len(orig_base_pos, gstep, branch_split, tree);
        const int32_t cur_pos = seq_i - 1;
        const uint32_t seq_len = static_cast<uint32_t>(seq_i);
        if (static_cast<int32_t>(seq_len) <= budget) continue;

        const float* qr = q_chunk + static_cast<size_t>(step) * idx_qk_stride + static_cast<size_t>(h) * 128u;
        const float x0 = qr[lane];
        const float x1 = qr[lane + 32u];
        const float x2 = qr[lane + 64u];
        const float x3 = qr[lane + 96u];
        const float ss = warp_sum(fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3))));
        const float inv_rms = rsqrtf(__fmaf_rn(ss, (1.0f / 128.0f), eps));
        float y0 = x0 * inv_rms * qln0;
        float y1 = x1 * inv_rms * qln1;
        float y2 = x2 * inv_rms * qln2;
        float y3 = x3 * inv_rms * qln3;

        if (n_rot == 64u) {
            const int32_t p_axis = (mrope_pos_3d_all != nullptr)
                                       ? mrope_pos_3d_all[static_cast<size_t>(cur_pos) * 3u + (lane % 3u)]
                                       : (cur_pos + rope_delta);
            float s_ang, c_ang;
            qsa_rope_sincos(p_axis, lane, theta_scale, s_ang, c_ang);
            // Contraction pinned to the form the window kernel compiles to (EXTENSA_QSA_IDX_WIN_CHECK: 0 diffs).
            const float r0 = __fmaf_rn(y0, c_ang, -__fmul_rn(y1, s_ang));
            const float r1 = __fmaf_rn(y0, s_ang, __fmul_rn(y1, c_ang));
            y0 = r0;
            y1 = r1;
        } else if (n_rot > 0u) {
            auto pick_seg = [&](uint32_t seg_idx) -> float {
                return (seg_idx == 0u) ? y0 : ((seg_idx == 1u) ? y1 : ((seg_idx == 2u) ? y2 : y3));
            };
            float ny0 = y0, ny1 = y1, ny2 = y2, ny3 = y3;
#pragma unroll
            for (uint32_t seg = 0u; seg < 4u; ++seg) {
                const uint32_t d = seg * 32u + lane;
                if (d < n_rot) {
                    const uint32_t pair = (d < half_rot) ? d : (d - half_rot);
                    const uint32_t p_seg = pair >> 5;
                    const uint32_t p_lane = pair & 31u;
                    const uint32_t q_seg = (pair + half_rot) >> 5;
                    const uint32_t q_lane = (pair + half_rot) & 31u;
                    const float a = __shfl_sync(0xffffffffu, pick_seg(p_seg), p_lane);
                    const float z = __shfl_sync(0xffffffffu, pick_seg(q_seg), q_lane);
                    const int32_t p_axis = (mrope_pos_3d_all != nullptr)
                                               ? mrope_pos_3d_all[static_cast<size_t>(cur_pos) * 3u + (pair % 3u)]
                                               : (cur_pos + rope_delta);
                    float s_ang, c_ang;
                    qsa_rope_sincos(p_axis, pair, theta_scale, s_ang, c_ang);
                    const float rv = (d < half_rot) ? (a * c_ang - z * s_ang) : (a * s_ang + z * c_ang);
                    if (seg == 0u) ny0 = rv;
                    else if (seg == 1u) ny1 = rv;
                    else if (seg == 2u) ny2 = rv;
                    else ny3 = rv;
                }
            }
            y0 = ny0; y1 = ny1; y2 = ny2; y3 = ny3;
        }

        const float am = warp_max(fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
        const float qsc = fmaxf(am * (1.0f / 448.0f), 1e-12f);
        const float inv_qsc = 1.0f / qsc;
        sm.s_q[step][h][lane + 0u] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(y0 * inv_qsc, __NV_SATFINITE, __NV_E4M3));
        sm.s_q[step][h][lane + 32u] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(y1 * inv_qsc, __NV_SATFINITE, __NV_E4M3));
        sm.s_q[step][h][lane + 64u] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(y2 * inv_qsc, __NV_SATFINITE, __NV_E4M3));
        sm.s_q[step][h][lane + 96u] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(y3 * inv_qsc, __NV_SATFINITE, __NV_E4M3));
        if (lane == 0u) sm.s_qsc[step][h] = qsc;
    }
    __syncthreads();

    // 2. Q to FP32 [k][query][head] (exact: FP8 -> f16 -> f32, as the emulated MMA's A operand).
    for (uint32_t i = tid; i < 128u * 8u * 4u; i += 256u) {
        const uint32_t k = i >> 5;
        const uint32_t qh = i & 31u;
        const uint32_t q = qh >> 2;
        const uint32_t h = qh & 3u;
        const uint32_t k2 = k & ~1u;
        const uint32_t hp = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q[q][h][k2]));
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hp));
        sm.s_qf[k][q][h] = (k & 1u) ? f.y : f.x;
    }

    // Per-thread row state, the same validity / row-block rules as the window kernel.
    const uint32_t kl = tid >> 1;          // key inside the 128-key tile
    const uint32_t hp2 = (tid & 1u) * 2u;  // first head of this lane's head pair
    const uint32_t comm_blocks = static_cast<uint32_t>(orig_base_pos + 1) >> 2;
    float qsc_a[8], qsc_b[8];
    uint32_t row_blocks[8];
#pragma unroll
    for (uint32_t q = 0u; q < 8u; ++q) {
        row_blocks[q] = 0u;
        qsc_a[q] = 0.0f;
        qsc_b[q] = 0.0f;
        if (q < NQ && q < local_batch) {
            const uint32_t gs = eff_step_off + q;
            const bool is_b = (branch_split > 0u && gs >= branch_split);
            const uint32_t sl = static_cast<uint32_t>(qsa_tree_seq_len(orig_base_pos, gs, branch_split, tree));
            if (static_cast<int32_t>(sl) > budget) {
                row_blocks[q] = (tree.has_branch() || is_b) ? comm_blocks : (sl >> 2);
                qsc_a[q] = (hp2 < idx_heads) ? sm.s_qsc[q][hp2] : 0.0f;
                qsc_b[q] = (hp2 + 1u < idx_heads) ? sm.s_qsc[q][hp2 + 1u] : 0.0f;
            }
        }
    }

    // 3. Tile-strided loop over 128-key FP8 tiles; next tile prefetched into registers.
    auto load_tile = [&](uint32_t tile, uint4 (&r)[4]) {
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t i = tid + j * 256u;
            const uint32_t g = tile * 128u + (i >> 3);
            r[j] = make_uint4(0u, 0u, 0u, 0u);
            if (g < max_blocks) {
                const uint8_t* ip = kv_layer_idx_fp8_ro(kv, g >> QsaKvView::kPageIdxShift);
                r[j] = *reinterpret_cast<const uint4*>(ip + static_cast<size_t>(g & QsaKvView::kPageIdxMask) * 128u + (i & 7u) * 16u);
            }
        }
    };
    uint4 nxt[4];
    load_tile(blockIdx.x, nxt);
    for (uint32_t tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t i = tid + j * 256u;
            *reinterpret_cast<uint4*>(&sm.s_k[i >> 3][(i & 7u) * 16u]) = nxt[j];
        }
        __syncthreads();
        if (tile + gridDim.x < n_tiles) load_tile(tile + gridDim.x, nxt);

        float da[8], db[8];
#pragma unroll
        for (uint32_t q = 0u; q < 8u; ++q) { da[q] = 0.0f; db[q] = 0.0f; }
#pragma unroll 1
        for (uint32_t c = 0u; c < 8u; ++c) {
            const uint4 raw = *reinterpret_cast<const uint4*>(&sm.s_k[kl][c * 16u]);
            const uint32_t w4[4] = {raw.x, raw.y, raw.z, raw.w};
            float kf[16];
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
#pragma unroll
                for (uint32_t hw = 0u; hw < 2u; ++hw) {
                    const uint32_t hp = fp8x2_to_f16x2_u32(static_cast<uint16_t>(w4[j] >> (16u * hw)));
                    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hp));
                    kf[j * 4u + hw * 2u] = f.x;
                    kf[j * 4u + hw * 2u + 1u] = f.y;
                }
            }
#pragma unroll
            for (uint32_t p = 0u; p < 8u; ++p) {
                const uint32_t k = c * 16u + p * 2u;
                const float ka = kf[p * 2u + 1u];
                const float kb = kf[p * 2u];
#pragma unroll
                for (uint32_t q = 0u; q < 8u; ++q) {
                    if (q < NQ && q < local_batch) {
                        const float2 qa = *reinterpret_cast<const float2*>(&sm.s_qf[k + 1u][q][hp2]);
                        const float2 qb = *reinterpret_cast<const float2*>(&sm.s_qf[k][q][hp2]);
                        da[q] = fmaf(qb.x, kb, fmaf(qa.x, ka, da[q]));
                        db[q] = fmaf(qb.y, kb, fmaf(qa.y, ka, db[q]));
                    }
                }
            }
        }

        const uint32_t g = tile * 128u + kl;
        float ksc = 0.0f;
        if (g < max_blocks) {
            const uint8_t* ip = kv_layer_idx_fp8_ro(kv, g >> QsaKvView::kPageIdxShift);
            ksc = f16_to_f32(reinterpret_cast<const uint16_t*>(ip + QsaKvView::kIdxFp8ScaleOff)[g & QsaKvView::kPageIdxMask]);
        }
#pragma unroll
        for (uint32_t q = 0u; q < 8u; ++q) {
            if (q < NQ && q < local_batch) {
                const float ra = fmaxf(0.0f, da[q] * qsc_a[q] * ksc);
                const float rb = fmaxf(0.0f, db[q] * qsc_b[q] * ksc);
                const float s = ra + rb;
                const float other = __shfl_xor_sync(0xffffffffu, s, 1);
                if (hp2 == 0u && row_blocks[q] != 0u && g < row_blocks[q] && g < scores_stride) {
                    scores_chunk[static_cast<size_t>(q) * scores_stride + g] = s + other;
                }
            }
        }
        __syncthreads();
    }
}

// SPEC-05 A0 Kernel 2: Per-row 4-pass 8-bit radix selection + 256-thread parallel ascending compaction!
__global__ void qsa_indexer_radix_compact_window_kernel(const float* __restrict__ block_scores_batch,
                                                        uint32_t scores_stride,
                                                        int32_t* __restrict__ out_cells_batch,
                                                        int32_t orig_base_pos,
                                                        uint32_t step_off,
                                                        int32_t budget,
                                                        uint32_t branch_split,
                                                        TreeSpecDesc tree,
                                                        const int32_t* __restrict__ base_pos_dev = nullptr) {
    if (base_pos_dev != nullptr) orig_base_pos = *base_pos_dev;
    const uint32_t step = blockIdx.x;
    const uint32_t gstep = step_off + step;
    const bool is_tree = (tree.has_branch() && gstep < tree.n_nodes);
    const bool is_b = !is_tree && (branch_split > 0u && gstep >= branch_split);
    const uint32_t seq_len = static_cast<uint32_t>(qsa_tree_seq_len(orig_base_pos, gstep, branch_split, tree));
    if (static_cast<int32_t>(seq_len) <= budget) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;

    const float* block_scores = block_scores_batch + static_cast<size_t>(step) * scores_stride;
    int32_t* out_cells = out_cells_batch + static_cast<size_t>(step) * static_cast<uint32_t>(budget);

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_meta[11];
    pdl_wait();
    if (!is_tree && !is_b) {
        const uint32_t n_blocks = seq_len >> 2;
        const uint32_t tail_len = seq_len & 3u;
        const uint32_t need_blocks = (static_cast<uint32_t>(budget) - tail_len) >> 2;
        radix_select_and_compact_256<false>(block_scores, n_blocks, need_blocks, seq_len, out_cells, tid, wid, lane, s_hist, s_meta);
    } else {
        const uint32_t comm_seq = static_cast<uint32_t>(orig_base_pos + 1);
        const uint32_t n_blocks = comm_seq >> 2;
        const uint32_t comm_tail_len = comm_seq & 3u;
        const uint32_t b_tail_len = is_tree ? static_cast<uint32_t>(tree.depth[gstep]) : (gstep - branch_split + 1u);
        const uint32_t total_tail = comm_tail_len + b_tail_len;
        const uint32_t need_blocks = (static_cast<uint32_t>(budget) - total_tail) >> 2;
        radix_select_and_compact_256<false>(block_scores, n_blocks, need_blocks, comm_seq, out_cells, tid, wid, lane, s_hist, s_meta);
        if (tid < b_tail_len) {
            out_cells[(need_blocks << 2) + comm_tail_len + tid] = is_tree
                ? (orig_base_pos + static_cast<int32_t>(tree.anc(gstep, tid + 1u)))
                : (orig_base_pos + static_cast<int32_t>(branch_split + tid));
        }
    }
    pdl_trigger();
}

// Phase 8A: Compact block-base radix selector (writes budget >> 2 int32s per token -> 4x less DRAM traffic!).
__global__ void qsa_indexer_radix_compact_blocks_kernel(const float* __restrict__ block_scores_batch,
                                                        uint32_t scores_stride,
                                                        int32_t* __restrict__ out_blocks_batch,
                                                        int32_t orig_base_pos,
                                                        int32_t budget) {
    const uint32_t step = blockIdx.x;
    const uint32_t seq_len = static_cast<uint32_t>(orig_base_pos + static_cast<int32_t>(step) + 1);
    if (static_cast<int32_t>(seq_len) <= budget) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t n_blocks = seq_len >> 2;
    const uint32_t tail_len = seq_len & 3u;
    const uint32_t need_blocks = (static_cast<uint32_t>(budget) - tail_len) >> 2;
    const uint32_t out_stride = static_cast<uint32_t>(budget) >> 2;

    const float* block_scores = block_scores_batch + static_cast<size_t>(step) * scores_stride;
    int32_t* out_blocks = out_blocks_batch + static_cast<size_t>(step) * out_stride;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_meta[11];
    radix_select_and_compact_256<true>(block_scores, n_blocks, need_blocks, seq_len, out_blocks, tid, wid, lane, s_hist, s_meta);
}

// =================================================================================================
// Phase 13B: 100% Bit-Exact Multi-CTA Parallel 11+11+10-Bit Radix Top-K (activated ONLY > 128K!)
// Saturates all 26 SMs on decode (b=1..8) and cuts prefill passes from 4-5 down to 3 with float4!
// =================================================================================================
static constexpr uint32_t kRadixParMaxP = 32u;
static constexpr uint32_t kRadixParBins = 2048u;
static constexpr uint32_t kRadixParMinBlocks = 32768u;  // seq_len > 128K only (0.00% tax <= 128K!)

struct alignas(256) QsaRadixParRowState {
    uint32_t hist[kRadixParBins];          // 8,192 B (cleared on reduce via atomicExch)
    uint32_t part_gt[kRadixParMaxP];       //   128 B
    uint32_t part_eq[kRadixParMaxP];       //   128 B
    uint32_t part_out_off[kRadixParMaxP];  //   128 B
    uint32_t part_eq_take[kRadixParMaxP];  //   128 B
    uint32_t prefix;
    uint32_t rem_need;
    uint32_t exact_done;
    uint32_t done_cnt;
    uint32_t _pad[60];
};
static_assert(sizeof(QsaRadixParRowState) == 8960u, "QsaRadixParRowState must match qsa_radix_par_scratch_bytes");

struct RadixRowGeom {
    bool active;
    bool is_b;
    uint32_t n_blocks;
    uint32_t need_blocks;
    uint32_t comm_tail_len;
    uint32_t b_tail_len;
};

__device__ __forceinline__ RadixRowGeom compute_radix_row_geom(int32_t orig_base_pos,
                                                               uint32_t gstep,
                                                               int32_t budget,
                                                               uint32_t branch_split,
                                                               const TreeSpecDesc& tree = {}) {
    RadixRowGeom g{};
    const bool is_tree = (tree.has_branch() && gstep < tree.n_nodes);
    g.is_b = is_tree || (branch_split > 0u && gstep >= branch_split);
    const uint32_t seq_len = static_cast<uint32_t>(qsa_tree_seq_len(orig_base_pos, gstep, branch_split, tree));
    if (static_cast<int32_t>(seq_len) <= budget) {
        g.active = false;
        return g;
    }
    g.active = true;
    if (!g.is_b) {
        g.n_blocks = seq_len >> 2;
        g.comm_tail_len = seq_len & 3u;
        g.b_tail_len = 0u;
        g.need_blocks = (static_cast<uint32_t>(budget) - g.comm_tail_len) >> 2;
    } else {
        const uint32_t comm_seq = static_cast<uint32_t>(orig_base_pos + 1);
        g.n_blocks = comm_seq >> 2;
        g.comm_tail_len = comm_seq & 3u;
        g.b_tail_len = is_tree ? static_cast<uint32_t>(tree.depth[gstep]) : (gstep - branch_split + 1u);
        const uint32_t total_tail = g.comm_tail_len + g.b_tail_len;
        g.need_blocks = (static_cast<uint32_t>(budget) - total_tail) >> 2;
    }
    return g;
}

__device__ __forceinline__ void hist_add_bin_warp(uint32_t* s_hist, bool active, uint32_t bin, uint32_t lane) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const uint32_t active_mask = __ballot_sync(0xffffffffu, active);
    if (active) {
        const uint32_t peers = __match_any_sync(active_mask, bin);
        if ((__ffs(peers) - 1) == static_cast<int>(lane)) {
            atomicAdd(&s_hist[bin], static_cast<uint32_t>(__popc(peers)));
        }
    }
#else
    (void) lane;
    if (active) {
        atomicAdd(&s_hist[bin], 1u);
    }
#endif
}

__device__ __forceinline__ void compute_aligned_f4_bounds(const float* base_ptr,
                                                          uint32_t start_p,
                                                          uint32_t end_p,
                                                          uint32_t& a_start,
                                                          uint32_t& a_end) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(base_ptr);
    const uint32_t mis = static_cast<uint32_t>((addr >> 2) & 3u);
    const uint32_t lead_rem = (4u - ((mis + start_p) & 3u)) & 3u;
    a_start = min(end_p, start_p + lead_rem);
    const uint32_t tail_rem = (mis + end_p) & 3u;
    a_end = (end_p >= a_start + tail_rem) ? (end_p - tail_rem) : a_start;
}

__global__ void qsa_radix_par_init_kernel(QsaRadixParRowState* __restrict__ states) {
    QsaRadixParRowState* st = states + blockIdx.x;
    const uint32_t tid = threadIdx.x;
    pdl_wait();
    auto* h4 = reinterpret_cast<uint4*>(st->hist);
    h4[tid] = make_uint4(0u, 0u, 0u, 0u);
    h4[tid + 256u] = make_uint4(0u, 0u, 0u, 0u);
    if (tid == 0u) {
        st->prefix = 0u;
        st->rem_need = 0u;
        st->exact_done = 0u;
        st->done_cnt = 0u;
    }
    pdl_trigger();
}

template <int Pass>
__global__ void __launch_bounds__(256, 2)
qsa_radix_par_hist_kernel(const float* __restrict__ block_scores_batch,
                          uint32_t scores_stride,
                          QsaRadixParRowState* __restrict__ states,
                          int32_t orig_base_pos,
                          uint32_t step_off,
                          int32_t budget,
                          uint32_t branch_split,
                          TreeSpecDesc tree) {
    constexpr uint32_t kShift = (Pass == 0) ? 21u : ((Pass == 1) ? 10u : 0u);
    constexpr uint32_t kBins = (Pass == 2) ? 1024u : 2048u;
    constexpr uint32_t kMask = (Pass == 0) ? 0u : ((Pass == 1) ? 0xFFE00000u : 0xFFFFFC00u);
    constexpr uint32_t kBinMask = kBins - 1u;

    const uint32_t p = blockIdx.x;
    const uint32_t P = gridDim.x;
    const uint32_t step = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;

    const RadixRowGeom g = compute_radix_row_geom(orig_base_pos, step_off + step, budget, branch_split, tree);
    if (!g.active || g.need_blocks == 0u) return;

    QsaRadixParRowState* st = states + step;
    pdl_wait();

    uint32_t prefix = 0u;
    uint32_t rem_need = g.need_blocks;
    if constexpr (Pass > 0) {
        if (st->exact_done != 0u) {
            pdl_trigger();
            return;
        }
        prefix = st->prefix;
        rem_need = st->rem_need;
    }

    __shared__ uint32_t s_hist[kBins];
    __shared__ uint32_t s_meta[11];
    __shared__ uint32_t s_is_last;

    for (uint32_t i = tid; i < kBins; i += 256u) {
        s_hist[i] = 0u;
    }
    __syncthreads();

    const float* block_scores = block_scores_batch + static_cast<size_t>(step) * scores_stride;
    const uint32_t part_size = (g.n_blocks + P - 1u) / P;
    const uint32_t start_p = p * part_size;
    const uint32_t end_p = (start_p < g.n_blocks) ? min(g.n_blocks, start_p + part_size) : start_p;

    if (start_p < end_p) {
        uint32_t a_start = 0u, a_end = 0u;
        compute_aligned_f4_bounds(block_scores, start_p, end_p, a_start, a_end);

        if (start_p + tid < a_start) {
            const uint32_t k = f32_to_order_key(block_scores[start_p + tid]);
            if (Pass == 0 || ((k & kMask) == prefix)) {
                atomicAdd(&s_hist[(k >> kShift) & kBinMask], 1u);
            }
        }
        if (a_end + tid < end_p) {
            const uint32_t k = f32_to_order_key(block_scores[a_end + tid]);
            if (Pass == 0 || ((k & kMask) == prefix)) {
                atomicAdd(&s_hist[(k >> kShift) & kBinMask], 1u);
            }
        }

        const uint32_t n_vec = (a_end - a_start) >> 2;
        const uint32_t n_iters = (n_vec + 255u) >> 8;
        const float4* ptr4 = reinterpret_cast<const float4*>(block_scores + a_start);
        for (uint32_t ci = 0u; ci < n_iters; ++ci) {
            const uint32_t vi = ci * 256u + tid;
            const bool valid = (vi < n_vec);
            const float4 v4 = valid ? ptr4[vi] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float vals[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t k = valid ? f32_to_order_key(vals[j]) : 0u;
                const bool active = valid && (Pass == 0 || ((k & kMask) == prefix));
                hist_add_bin_warp(s_hist, active, (k >> kShift) & kBinMask, lane);
            }
        }
    }
    __syncthreads();

    for (uint32_t i = tid; i < kBins; i += 256u) {
        const uint32_t c = s_hist[i];
        if (c != 0u) atomicAdd(&st->hist[i], c);
    }
    __syncthreads();
    __threadfence();

    if (tid == 0u) {
        const uint32_t done = atomicAdd(&st->done_cnt, 1u) + 1u;
        s_is_last = (done == P) ? 1u : 0u;
    }
    __syncthreads();
    if (s_is_last == 0u) {
        pdl_trigger();
        return;
    }

    // Last CTA: reverse suffix scan across kBins (reading + zeroing st->hist via atomicExch for L2 coherence!).
    if (tid == 0u) {
        s_meta[8] = 0u;
        s_meta[9] = 0u;
        s_meta[10] = 0u;
    }
    __syncthreads();

    uint32_t running = 0u;
    constexpr uint32_t kChunks = kBins >> 8;
    for (uint32_t c = 0u; c < kChunks; ++c) {
        const uint32_t b_rev = (kBins - 1u) - (c * 256u + tid);
        const uint32_t cnt = atomicExch(&st->hist[b_rev], 0u);
        uint32_t scan = cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xffffffffu, scan, off);
            if (lane >= static_cast<uint32_t>(off)) scan += up;
        }
        if (lane == 31u) s_meta[wid] = scan;
        __syncthreads();
        uint32_t warp_off = 0u;
        uint32_t chunk_tot = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (w < wid) warp_off += s_meta[w];
            chunk_tot += s_meta[w];
        }
        const uint32_t incl = running + warp_off + scan;
        const uint32_t excl = incl - cnt;
        if (excl < rem_need && incl >= rem_need) {
            s_meta[8] = b_rev;
            s_meta[9] = rem_need - excl;
            s_meta[10] = (incl == rem_need) ? 1u : 0u;
        }
        running += chunk_tot;
        __syncthreads();
    }

    if (tid == 0u) {
        st->prefix = prefix | (s_meta[8] << kShift);
        st->rem_need = s_meta[9];
        st->exact_done = s_meta[10];
        atomicExch(&st->done_cnt, 0u);
    }
    pdl_trigger();
}

__global__ void __launch_bounds__(256, 2)
qsa_radix_par_count_kernel(const float* __restrict__ block_scores_batch,
                           uint32_t scores_stride,
                           QsaRadixParRowState* __restrict__ states,
                           int32_t orig_base_pos,
                           uint32_t step_off,
                           int32_t budget,
                           uint32_t branch_split,
                           TreeSpecDesc tree) {
    const uint32_t p = blockIdx.x;
    const uint32_t P = gridDim.x;
    const uint32_t step = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;

    const RadixRowGeom g = compute_radix_row_geom(orig_base_pos, step_off + step, budget, branch_split, tree);
    if (!g.active || g.need_blocks == 0u) return;

    QsaRadixParRowState* st = states + step;
    pdl_wait();

    const uint32_t thresh = st->prefix;
    const uint32_t eq_quota = st->rem_need;
    const uint32_t exact_done = st->exact_done;

    const float* block_scores = block_scores_batch + static_cast<size_t>(step) * scores_stride;
    const uint32_t part_size = (g.n_blocks + P - 1u) / P;
    const uint32_t start_p = p * part_size;
    const uint32_t end_p = (start_p < g.n_blocks) ? min(g.n_blocks, start_p + part_size) : start_p;

    uint32_t loc_gt = 0u;
    uint32_t loc_eq = 0u;
    if (start_p < end_p) {
        uint32_t a_start = 0u, a_end = 0u;
        compute_aligned_f4_bounds(block_scores, start_p, end_p, a_start, a_end);

        auto tally = [&](float v) {
            const uint32_t k = f32_to_order_key(v);
            if (exact_done != 0u) {
                if (k >= thresh) ++loc_gt;
            } else {
                if (k > thresh) ++loc_gt;
                else if (k == thresh) ++loc_eq;
            }
        };
        if (start_p + tid < a_start) tally(block_scores[start_p + tid]);
        if (a_end + tid < end_p) tally(block_scores[a_end + tid]);

        const uint32_t n_vec = (a_end - a_start) >> 2;
        const float4* ptr4 = reinterpret_cast<const float4*>(block_scores + a_start);
        for (uint32_t vi = tid; vi < n_vec; vi += 256u) {
            const float4 v4 = ptr4[vi];
            tally(v4.x);
            tally(v4.y);
            tally(v4.z);
            tally(v4.w);
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        loc_gt += __shfl_xor_sync(0xffffffffu, loc_gt, off);
        loc_eq += __shfl_xor_sync(0xffffffffu, loc_eq, off);
    }
    __shared__ uint32_t s_gt[8];
    __shared__ uint32_t s_eq[8];
    __shared__ uint32_t s_is_last;
    if (lane == 0u) {
        s_gt[wid] = loc_gt;
        s_eq[wid] = loc_eq;
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t b_gt = 0u, b_eq = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            b_gt += s_gt[w];
            b_eq += s_eq[w];
        }
        st->part_gt[p] = b_gt;
        st->part_eq[p] = b_eq;
        __threadfence();
        const uint32_t done = atomicAdd(&st->done_cnt, 1u) + 1u;
        s_is_last = (done == P) ? 1u : 0u;
    }
    __syncthreads();

    if (s_is_last != 0u && tid < 32u) {
        const uint32_t gt_c = (tid < P) ? __ldcg(&st->part_gt[tid]) : 0u;
        const uint32_t eq_c = (tid < P) ? __ldcg(&st->part_eq[tid]) : 0u;
        uint32_t eq_scan = eq_c;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xffffffffu, eq_scan, off);
            if (tid >= static_cast<uint32_t>(off)) eq_scan += up;
        }
        const uint32_t eq_off = eq_scan - eq_c;
        uint32_t eq_take = 0u;
        if (exact_done == 0u && tid < P && eq_off < eq_quota) {
            const uint32_t rem = eq_quota - eq_off;
            eq_take = (eq_c < rem) ? eq_c : rem;
        }
        const uint32_t tot_c = gt_c + eq_take;
        uint32_t out_scan = tot_c;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xffffffffu, out_scan, off);
            if (tid >= static_cast<uint32_t>(off)) out_scan += up;
        }
        const uint32_t out_off = out_scan - tot_c;
        if (tid < P) {
            st->part_out_off[tid] = out_off;
            st->part_eq_take[tid] = eq_take;
        }
        if (tid == 0u) {
            atomicExch(&st->done_cnt, 0u);
        }
    }
    pdl_trigger();
}

template <bool CompactBlocks>
__global__ void __launch_bounds__(256, 2)
qsa_radix_par_compact_kernel(const float* __restrict__ block_scores_batch,
                             uint32_t scores_stride,
                             const QsaRadixParRowState* __restrict__ states,
                             int32_t* __restrict__ out_batch,
                             int32_t orig_base_pos,
                             uint32_t step_off,
                             int32_t budget,
                             uint32_t branch_split,
                             TreeSpecDesc tree) {
    const uint32_t p = blockIdx.x;
    const uint32_t P = gridDim.x;
    const uint32_t step = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t gstep = step_off + step;
    const RadixRowGeom g = compute_radix_row_geom(orig_base_pos, gstep, budget, branch_split, tree);
    if (!g.active) return;

    const uint32_t out_stride = CompactBlocks ? (static_cast<uint32_t>(budget) >> 2)
                                              : static_cast<uint32_t>(budget);
    int32_t* out_cells = out_batch + static_cast<size_t>(step) * out_stride;

    pdl_wait();
    if constexpr (!CompactBlocks) {
        if (p == 0u) {
            if (tid < g.comm_tail_len) {
                out_cells[(g.need_blocks << 2) + tid] = static_cast<int32_t>((g.n_blocks << 2) + tid);
            }
            if (g.is_b && tid < g.b_tail_len) {
                const bool is_tree = (tree.has_branch() && gstep < tree.n_nodes);
                out_cells[(g.need_blocks << 2) + g.comm_tail_len + tid] = is_tree
                    ? (orig_base_pos + static_cast<int32_t>(tree.anc(gstep, tid + 1u)))
                    : (orig_base_pos + static_cast<int32_t>(branch_split + tid));
            }
        }
    }
    if (g.need_blocks == 0u) {
        pdl_trigger();
        return;
    }

    const QsaRadixParRowState* st = states + step;
    const uint32_t gt_cnt = st->part_gt[p];
    const uint32_t eq_cnt = st->part_eq[p];
    const uint32_t eq_take = st->part_eq_take[p];
    const uint32_t total_take = gt_cnt + eq_take;
    if (total_take == 0u) {
        pdl_trigger();
        return;
    }

    const uint32_t thresh = st->prefix;
    const uint32_t exact_done = st->exact_done;
    const uint32_t mode = (exact_done != 0u || eq_take == eq_cnt) ? 0u : ((eq_take == 0u) ? 1u : 2u);

    const float* block_scores = block_scores_batch + static_cast<size_t>(step) * scores_stride;
    const uint32_t part_size = (g.n_blocks + P - 1u) / P;
    const uint32_t start_p = p * part_size;
    const uint32_t end_p = (start_p < g.n_blocks) ? min(g.n_blocks, start_p + part_size) : start_p;

    __shared__ uint32_t s_meta[24];  // [0..7] & [8..15]: ping-pong take counts; [16..23]: eq scan
    uint32_t out_blocks = st->part_out_off[p];
    uint32_t written = 0u;
    uint32_t eq_so_far = 0u;
    uint32_t chunk_idx = 0u;
    const uint32_t lane_mask = (1u << lane) - 1u;

    for (uint32_t base = start_p; base < end_p && written < total_take; base += 256u, ++chunk_idx) {
        const uint32_t b = base + tid;
        const bool valid = (b < end_p);
        const uint32_t k = valid ? f32_to_order_key(block_scores[b]) : 0u;
        bool take = false;
        if (mode == 0u) {
            take = valid && (k >= thresh);
        } else if (mode == 1u) {
            take = valid && (k > thresh);
        } else {
            const bool is_gt = valid && (k > thresh);
            const bool is_eq = valid && (k == thresh);
            uint32_t chunk_eq = 0u;
            const uint32_t eq_rank = block_exclusive_scan_bool_256(is_eq, wid, lane, &s_meta[16], chunk_eq);
            take = is_gt || (is_eq && (eq_so_far + eq_rank < eq_take));
            eq_so_far += chunk_eq;
        }

        uint32_t* s_w = &s_meta[(chunk_idx & 1u) << 3];
        const uint32_t take_mask = __ballot_sync(0xffffffffu, take);
        if (lane == 0u) s_w[wid] = __popc(take_mask);
        __syncthreads();
        uint32_t warp_off = 0u;
        uint32_t chunk_take = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (w < wid) warp_off += s_w[w];
            chunk_take += s_w[w];
        }
        if (take) {
            const uint32_t intra = __popc(take_mask & lane_mask);
            const uint32_t idx = out_blocks + warp_off + intra;
            const int32_t c0 = static_cast<int32_t>(b << 2);
            if constexpr (CompactBlocks) {
                out_cells[idx] = c0;
            } else {
                const uint32_t dst = idx << 2;
                out_cells[dst + 0u] = c0;
                out_cells[dst + 1u] = c0 + 1;
                out_cells[dst + 2u] = c0 + 2;
                out_cells[dst + 3u] = c0 + 3;
            }
        }
        out_blocks += chunk_take;
        written += chunk_take;
    }
    pdl_trigger();
}

// =================================================================================================
// NVIDIA GVR (Guess-Verify-Refine, arXiv:2604.22312) 100% Bit-Exact Top-K Indexer (0 MiB extra VRAM)
// Replaces 6-launch qsa_radix_par_* (60 launches/r) AND 5-pass single-CTA radix for ctx > 10K with
// 2 PDL launches (Guess + Multi-CTA Collect & SMEM Exact Refine), 1 full pass over block_scores,
// 0/N block-ID diffs vs radix (including exact smallest-index tie-breaking and ascending order!).
// =================================================================================================
static constexpr uint32_t kGvrCandCap = 2048u;
static constexpr uint32_t kGvrMinBlocks = 2560u;

struct alignas(256) QsaGvrRowState {
    uint32_t cand_idx[kGvrCandCap];  // 8,192 B (collected candidate block indices where key >= t0_key)
    uint32_t t0_key;
    uint32_t gt_cnt;
    uint32_t cand_cnt;
    uint32_t done_cnt;
    uint32_t _pad[188];
};
static_assert(sizeof(QsaGvrRowState) == sizeof(QsaRadixParRowState),
              "QsaGvrRowState must fit inside QsaRadixParRowState (0 extra VRAM!)");

__device__ uint32_t g_qsa_gvr_warm_t[16] = {0u};

template <uint32_t MaxChunks>
__device__ __forceinline__ void gvr_radix_select_reg_256(const uint32_t (&reg_k)[MaxChunks],
                                                         const bool (&reg_v)[MaxChunks],
                                                         uint32_t n_chunks,
                                                         uint32_t target_k,
                                                         uint32_t tid,
                                                         uint32_t wid,
                                                         uint32_t lane,
                                                         uint32_t* s_hist,
                                                         uint32_t* s_meta,
                                                         uint32_t& out_thresh,
                                                         uint32_t& out_eq_quota,
                                                         bool& out_exact_done) {
    uint32_t prefix = 0u;
    uint32_t rem_need = target_k;
    bool exact_done = false;
    for (int pass = 0; pass < 4; ++pass) {
        const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
        const uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8u));
        s_hist[tid] = 0u;
        __syncthreads();
        for (uint32_t ci = 0u; ci < n_chunks; ++ci) {
            const uint32_t k = reg_k[ci];
            const bool active = reg_v[ci] && ((k & mask) == prefix);
            hist_add_bin_warp(s_hist, active, (k >> shift) & 0xFFu, lane);
        }
        __syncthreads();
        const uint32_t b_rev = 255u - tid;
        const uint32_t cnt = s_hist[b_rev];
        uint32_t scan = cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xffffffffu, scan, off);
            if (lane >= static_cast<uint32_t>(off)) scan += up;
        }
        if (lane == 31u) s_meta[wid] = scan;
        if (tid == 0u) {
            s_meta[8] = 0u;
            s_meta[9] = 0u;
            s_meta[10] = 0u;
        }
        __syncthreads();
        uint32_t warp_off = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (w < wid) warp_off += s_meta[w];
        }
        const uint32_t incl = warp_off + scan;
        const uint32_t excl = incl - cnt;
        if (excl < rem_need && incl >= rem_need) {
            s_meta[8] = b_rev;
            s_meta[9] = rem_need - excl;
            s_meta[10] = (incl == rem_need) ? 1u : 0u;
        }
        __syncthreads();
        prefix |= (s_meta[8] << shift);
        rem_need = s_meta[9];
        if (s_meta[10] != 0u) {
            exact_done = true;
            break;
        }
    }
    out_thresh = prefix;
    out_eq_quota = rem_need;
    out_exact_done = exact_done;
}

// Launch 1: Warm-start verify + coalesced float4-chunk sample lower-bound threshold guess (~1.5 us).
__global__ void __launch_bounds__(256, 2)
qsa_gvr_guess_kernel(const float* __restrict__ block_scores_batch,
                     uint32_t scores_stride,
                     QsaGvrRowState* __restrict__ states,
                     int32_t orig_base_pos,
                     uint32_t step_off,
                     int32_t budget,
                     uint32_t branch_split,
                     TreeSpecDesc tree,
                     uint32_t warm_slot) {
    const uint32_t step = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;

    const RadixRowGeom g = compute_radix_row_geom(orig_base_pos, step_off + step, budget, branch_split, tree);
    QsaGvrRowState* st = states + step;
    pdl_wait();

    if (!g.active || g.need_blocks == 0u || g.n_blocks == 0u) {
        if (tid == 0u) {
            st->t0_key = 0u;
            st->gt_cnt = 0u;
            st->cand_cnt = 0u;
            st->done_cnt = 0u;
        }
        pdl_trigger();
        return;
    }

    const float* block_scores = block_scores_batch + static_cast<size_t>(step) * scores_stride;
    const bool full_sample = (g.n_blocks <= 4096u);
    const bool use_1k = (!full_sample && g.n_blocks <= 65536u);
    const uint32_t n_samp = full_sample ? g.n_blocks : (use_1k ? 1024u : 4096u);
    const uint32_t n_chunks = (n_samp + 255u) >> 8;

    uint32_t sk[16];
    bool sv[16];
    const uint32_t t_warm = g_qsa_gvr_warm_t[warm_slot & 15u];
    uint32_t loc_warm_ge = 0u;
    if (full_sample) {
        for (uint32_t ci = 0u; ci < 16u; ++ci) {
            const uint32_t s = ci * 256u + tid;
            if (s < n_samp) {
                const uint32_t k = f32_to_order_key(block_scores[s]);
                sk[ci] = k;
                sv[ci] = true;
            } else {
                sk[ci] = 0u;
                sv[ci] = false;
            }
        }
    } else {
        // Sample n_samp/4 stratified 4-float blocks with coprime intra-bucket jitter (zero power-of-2 aliasing!).
        const uint32_t n_grp4 = n_samp >> 2;  // 256 (1K) or 1024 (4K)
        const uint32_t n_blk4 = g.n_blocks >> 2;
        const uint32_t grp_iters = n_grp4 >> 8;  // 1 or 4
        const uint32_t grp_shift = use_1k ? 8u : 10u;
        for (uint32_t gi = 0u; gi < grp_iters; ++gi) {
            const uint32_t s4 = gi * 256u + tid;
            const uint32_t bucket_lo = static_cast<uint32_t>((static_cast<uint64_t>(s4) * n_blk4) >> grp_shift);
            const uint32_t bucket_hi = static_cast<uint32_t>((static_cast<uint64_t>(s4 + 1u) * n_blk4) >> grp_shift);
            const uint32_t span = (bucket_hi > bucket_lo) ? (bucket_hi - bucket_lo) : 1u;
            const uint32_t jitter = ((s4 * 2654435761u) >> 16) % span;
            const uint32_t b_base = (bucket_lo + jitter) << 2;
            const float* p = block_scores + b_base;
            const float v0 = p[0], v1 = p[1], v2 = p[2], v3 = p[3];
            const uint32_t k0 = f32_to_order_key(v0);
            const uint32_t k1 = f32_to_order_key(v1);
            const uint32_t k2 = f32_to_order_key(v2);
            const uint32_t k3 = f32_to_order_key(v3);
            sk[gi * 4u + 0u] = k0; sv[gi * 4u + 0u] = true;
            sk[gi * 4u + 1u] = k1; sv[gi * 4u + 1u] = true;
            sk[gi * 4u + 2u] = k2; sv[gi * 4u + 2u] = true;
            sk[gi * 4u + 3u] = k3; sv[gi * 4u + 3u] = true;
            if (t_warm != 0u) {
                loc_warm_ge += static_cast<uint32_t>(k0 >= t_warm) + static_cast<uint32_t>(k1 >= t_warm) +
                               static_cast<uint32_t>(k2 >= t_warm) + static_cast<uint32_t>(k3 >= t_warm);
            }
        }
    }

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_meta[16];

    // Check if warm-start T_warm lands cleanly inside the safe single-pass acceptance window!
    uint32_t chosen_t0 = 0u;
    bool warm_hit = false;
    const float samp_f = static_cast<float>(n_samp);
    if (!full_sample && t_warm != 0u) {
        uint32_t wg = loc_warm_ge;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) wg += __shfl_xor_sync(0xffffffffu, wg, off);
        if (lane == 0u) s_meta[wid] = wg;
        __syncthreads();
        uint32_t tot_warm = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) tot_warm += s_meta[w];
        const float mu = (static_cast<float>(g.need_blocks) * samp_f) / static_cast<float>(g.n_blocks);
        const float sigma = sqrtf(fmaxf(mu, 1.0f));
        const uint32_t lo_c = static_cast<uint32_t>(ceilf(mu + 3.0f * sigma + 3.0f));
        const uint32_t hi_c = static_cast<uint32_t>(floorf((1650.0f * samp_f) / static_cast<float>(g.n_blocks)));
        if (hi_c >= lo_c && tot_warm >= lo_c && tot_warm <= hi_c) {
            chosen_t0 = t_warm;
            warm_hit = true;
        }
    }

    if (!warm_hit) {
        uint32_t r_target = g.need_blocks;
        if (!full_sample) {
            const float mu = (static_cast<float>(g.need_blocks) * samp_f) / static_cast<float>(g.n_blocks);
            const float sigma = sqrtf(fmaxf(mu, 1.0f));
            const uint32_t lo_c = static_cast<uint32_t>(ceilf(mu + 3.0f * sigma + 3.0f));
            const uint32_t hi_c = static_cast<uint32_t>(floorf((1650.0f * samp_f) / static_cast<float>(g.n_blocks)));
            uint32_t ideal = static_cast<uint32_t>(ceilf(mu + 3.5f * sigma + 5.0f));
            if (hi_c > 0u && ideal > hi_c) {
                ideal = (lo_c <= hi_c) ? ((lo_c + hi_c) >> 1) : hi_c;
            }
            const uint32_t min_r = static_cast<uint32_t>(ceilf(mu)) + 2u;
            if (ideal < min_r) ideal = min_r;
            if (ideal >= n_samp) ideal = n_samp - 1u;
            if (ideal == 0u) ideal = 1u;
            r_target = ideal;
        }
        uint32_t dummy_eq = 0u;
        bool dummy_done = false;
        gvr_radix_select_reg_256<16>(sk, sv, n_chunks, r_target, tid, wid, lane,
                                     s_hist, s_meta, chosen_t0, dummy_eq, dummy_done);
    }

    if (tid == 0u) {
        st->t0_key = chosen_t0;
        st->gt_cnt = 0u;
        st->cand_cnt = 0u;
        st->done_cnt = 0u;
    }
    pdl_trigger();
}

// Launch 2: Multi-CTA single-pass float4 SMEM-buffered collector (1 global atomic/CTA!) + Last-CTA SMEM exact refine!
template <bool CompactBlocks>
__global__ void __launch_bounds__(256, 2)
qsa_gvr_collect_refine_kernel(const float* __restrict__ block_scores_batch,
                              uint32_t scores_stride,
                              QsaGvrRowState* __restrict__ states,
                              int32_t* __restrict__ out_batch,
                              int32_t orig_base_pos,
                              uint32_t step_off,
                              int32_t budget,
                              uint32_t branch_split,
                              TreeSpecDesc tree,
                              uint32_t warm_slot) {
    const uint32_t p = blockIdx.x;
    const uint32_t P = gridDim.x;
    const uint32_t step = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t lane_mask = (1u << lane) - 1u;

    const uint32_t gstep = step_off + step;
    const RadixRowGeom g = compute_radix_row_geom(orig_base_pos, gstep, budget, branch_split, tree);
    if (!g.active) return;

    const uint32_t out_stride = CompactBlocks ? (static_cast<uint32_t>(budget) >> 2)
                                              : static_cast<uint32_t>(budget);
    int32_t* out_cells = out_batch + static_cast<size_t>(step) * out_stride;

    auto write_tails = [&]() {
        if constexpr (!CompactBlocks) {
            if (tid < g.comm_tail_len) {
                out_cells[(g.need_blocks << 2) + tid] = static_cast<int32_t>((g.n_blocks << 2) + tid);
            }
            if (g.is_b && tid < g.b_tail_len) {
                const bool is_tree = (tree.has_branch() && gstep < tree.n_nodes);
                out_cells[(g.need_blocks << 2) + g.comm_tail_len + tid] = is_tree
                    ? (orig_base_pos + static_cast<int32_t>(tree.anc(gstep, tid + 1u)))
                    : (orig_base_pos + static_cast<int32_t>(branch_split + tid));
            }
        }
    };

    pdl_wait();
    if (g.need_blocks == 0u) {
        if (p == 0u) write_tails();
        pdl_trigger();
        return;
    }

    QsaGvrRowState* st = states + step;
    const uint32_t t0 = st->t0_key;
    const float* block_scores = block_scores_batch + static_cast<size_t>(step) * scores_stride;

    const uint32_t part_size = (g.n_blocks + P - 1u) / P;
    const uint32_t start_p = p * part_size;
    const uint32_t end_p = (start_p < g.n_blocks) ? min(g.n_blocks, start_p + part_size) : start_p;

    __shared__ uint32_t s_sel[1024];  // 4,096 B (Phase 1: CTA-local cand buf; Phase 2: sorted selected IDs!)
    __shared__ uint32_t s_hist[256];  // 1,024 B
    __shared__ uint32_t s_meta[16];   //    64 B
    __shared__ uint32_t s_loc_cnt;
    __shared__ uint32_t s_g_base;
    __shared__ uint32_t s_is_last;

    if (tid == 0u) s_loc_cnt = 0u;
    __syncthreads();

    // CTA-local SMEM collector: ZERO global atomics inside the scan loop (flushed once at end of CTA)!
    auto push_smem = [&](bool ge, uint32_t b_idx) {
        const uint32_t m = __ballot_sync(0xffffffffu, ge);
        if (m != 0u) {
            const uint32_t cnt = __popc(m);
            uint32_t base_off = 0u;
            if (lane == 0u) {
                base_off = atomicAdd(&s_loc_cnt, cnt);
            }
            base_off = __shfl_sync(0xffffffffu, base_off, 0);
            if (ge) {
                const uint32_t pos = base_off + __popc(m & lane_mask);
                if (pos < 1024u) {
                    s_sel[pos] = b_idx;
                }
            }
        }
    };

    uint32_t loc_gt = 0u;
    if (start_p < end_p) {
        uint32_t a_start = 0u, a_end = 0u;
        compute_aligned_f4_bounds(block_scores, start_p, end_p, a_start, a_end);

        {
            const uint32_t b_lo = start_p + tid;
            const bool v_lo = (b_lo < a_start);
            const uint32_t k_lo = v_lo ? f32_to_order_key(block_scores[b_lo]) : 0u;
            if (v_lo && k_lo > t0) ++loc_gt;
            push_smem(v_lo && (k_lo >= t0), b_lo);
        }
        {
            const uint32_t b_hi = a_end + tid;
            const bool v_hi = (b_hi < end_p);
            const uint32_t k_hi = v_hi ? f32_to_order_key(block_scores[b_hi]) : 0u;
            if (v_hi && k_hi > t0) ++loc_gt;
            push_smem(v_hi && (k_hi >= t0), b_hi);
        }

        const uint32_t n_vec = (a_end - a_start) >> 2;
        const uint32_t n_iters = (n_vec + 255u) >> 8;
        const float4* ptr4 = reinterpret_cast<const float4*>(block_scores + a_start);
        for (uint32_t ci = 0u; ci < n_iters; ++ci) {
            const uint32_t vi = ci * 256u + tid;
            const bool valid = (vi < n_vec);
            const float4 v4 = valid ? ptr4[vi] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const uint32_t b0 = a_start + (vi << 2);
            const float vals[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t k = valid ? f32_to_order_key(vals[j]) : 0u;
                if (valid && (k > t0)) ++loc_gt;
                push_smem(valid && (k >= t0), b0 + j);
            }
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) loc_gt += __shfl_xor_sync(0xffffffffu, loc_gt, off);
    if (lane == 0u) s_meta[wid] = loc_gt;
    __syncthreads();

    const uint32_t cta_ge = s_loc_cnt;
    if (tid == 0u) {
        uint32_t b_gt = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) b_gt += s_meta[w];
        if (b_gt != 0u) atomicAdd(&st->gt_cnt, b_gt);
        // If a single CTA overflowed its 1024-entry SMEM buffer, mark cand_cnt > kGvrCandCap so Case 2/3 handles it!
        const uint32_t add_ge = (cta_ge <= 1024u) ? cta_ge : (kGvrCandCap + 1u);
        s_g_base = (add_ge != 0u) ? atomicAdd(&st->cand_cnt, add_ge) : 0u;
    }
    __syncthreads();

    if (cta_ge > 0u && cta_ge <= 1024u) {
        const uint32_t g_base = s_g_base;
        if (g_base < kGvrCandCap) {
            const uint32_t copy_n = min(cta_ge, kGvrCandCap - g_base);
            for (uint32_t i = tid; i < copy_n; i += 256u) {
                st->cand_idx[g_base + i] = s_sel[i];
            }
        }
    }
    __syncthreads();
    __threadfence();

    if (tid == 0u) {
        const uint32_t done = atomicAdd(&st->done_cnt, 1u) + 1u;
        s_is_last = (done == P) ? 1u : 0u;
    }
    __syncthreads();
    if (s_is_last == 0u) {
        pdl_trigger();
        return;
    }

    // Last CTA: read L2-coherent counts and execute exact Case 1 / Case 2 / Case 3!
    const uint32_t total_ge = __ldcg(&st->cand_cnt);
    const uint32_t total_gt = __ldcg(&st->gt_cnt);

    // Case 1 (Fast Path, 99.9%+): all Top-K candidates + ties reside in st->cand_idx[0 .. total_ge-1]!
    if (total_ge >= g.need_blocks && total_ge <= kGvrCandCap) {
        const uint32_t n_chunks = (total_ge + 255u) >> 8;
        uint32_t c_idx[8];
        uint32_t c_key[8];
        bool c_valid[8];
        for (uint32_t ci = 0u; ci < 8u; ++ci) {
            const uint32_t pos = ci * 256u + tid;
            if (pos < total_ge) {
                const uint32_t b = __ldcg(&st->cand_idx[pos]);
                c_idx[ci] = b;
                c_key[ci] = f32_to_order_key(block_scores[b]);
                c_valid[ci] = true;
            } else {
                c_idx[ci] = 0u;
                c_key[ci] = 0u;
                c_valid[ci] = false;
            }
        }

        uint32_t thresh = 0u;
        uint32_t eq_quota = 0u;
        bool exact_done = false;
        gvr_radix_select_reg_256<8>(c_key, c_valid, n_chunks, g.need_blocks, tid, wid, lane,
                                    s_hist, s_meta, thresh, eq_quota, exact_done);

        // Update warm-start cache on step 0 (keep t0 if already in sweet spot, else store thresh).
        if (step == 0u && tid == 0u) {
            if (total_ge >= g.need_blocks + 64u && total_ge <= 1650u) {
                g_qsa_gvr_warm_t[warm_slot & 15u] = t0;
            } else {
                g_qsa_gvr_warm_t[warm_slot & 15u] = thresh;
            }
        }

        // Exact smallest-index tie-breaking when multiple candidates tie at thresh!
        uint32_t b_cut = 0xFFFFFFFFu;
        if (!exact_done) {
            uint32_t eq_inv_idx[8];
            bool eq_v[8];
            for (uint32_t ci = 0u; ci < n_chunks; ++ci) {
                const bool is_eq = c_valid[ci] && (c_key[ci] == thresh);
                eq_v[ci] = is_eq;
                eq_inv_idx[ci] = is_eq ? (~c_idx[ci]) : 0u;
            }
            uint32_t inv_cut = 0u;
            uint32_t dummy_eq = 0u;
            bool dummy_done = false;
            gvr_radix_select_reg_256<8>(eq_inv_idx, eq_v, n_chunks, eq_quota, tid, wid, lane,
                                        s_hist, s_meta, inv_cut, dummy_eq, dummy_done);
            b_cut = ~inv_cut;
        }

        const uint32_t P2 = (g.need_blocks <= 512u) ? 512u : 1024u;
        for (uint32_t i = tid; i < P2; i += 256u) s_sel[i] = 0xFFFFFFFFu;
        __syncthreads();

        uint32_t sel_off = 0u;
        for (uint32_t ci = 0u; ci < n_chunks; ++ci) {
            const bool take = c_valid[ci] &&
                ((c_key[ci] > thresh) || (c_key[ci] == thresh && (exact_done || c_idx[ci] <= b_cut)));
            uint32_t chunk_take = 0u;
            const uint32_t take_rank = block_exclusive_scan_bool_256(take, wid, lane, s_meta, chunk_take);
            if (take && (sel_off + take_rank) < P2) {
                s_sel[sel_off + take_rank] = c_idx[ci];
            }
            sel_off += chunk_take;
        }
        __syncthreads();

        // Bitonic sort s_sel[0 .. P2 - 1] ascending in SMEM (~1 us for P2 = 512!).
        for (uint32_t k = 2u; k <= P2; k <<= 1) {
            for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                for (uint32_t i = tid; i < (P2 >> 1); i += 256u) {
                    const uint32_t lo = ((i & ~(j - 1u)) << 1) | (i & (j - 1u));
                    const uint32_t hi = lo | j;
                    const bool dir_asc = ((lo & k) == 0u);
                    const uint32_t a = s_sel[lo];
                    const uint32_t b = s_sel[hi];
                    if ((a > b) == dir_asc) {
                        s_sel[lo] = b;
                        s_sel[hi] = a;
                    }
                }
                __syncthreads();
            }
        }

        for (uint32_t i = tid; i < g.need_blocks; i += 256u) {
            const int32_t c0 = static_cast<int32_t>(s_sel[i] << 2);
            if constexpr (CompactBlocks) {
                out_cells[i] = c0;
            } else {
                const uint32_t dst = i << 2;
                *reinterpret_cast<int4*>(out_cells + dst) = make_int4(c0, c0 + 1, c0 + 2, c0 + 3);
            }
        }
        write_tails();
        pdl_trigger();
        return;
    }

    // Case 2 (Exact Massive-Tie Fast Path): total_gt < K <= total_ge -> t0 IS exact T*!
    if (total_gt < g.need_blocks && total_ge >= g.need_blocks) {
        const uint32_t eq_quota = g.need_blocks - total_gt;
        uint32_t out_blocks = 0u;
        uint32_t eq_so_far = 0u;
        for (uint32_t base = 0u; base < g.n_blocks && out_blocks < g.need_blocks; base += 256u) {
            const uint32_t b = base + tid;
            const bool valid = (b < g.n_blocks);
            const uint32_t k = valid ? f32_to_order_key(block_scores[b]) : 0u;
            const bool is_gt = valid && (k > t0);
            const bool is_eq = valid && (k == t0);
            uint32_t chunk_eq = 0u;
            const uint32_t eq_rank = block_exclusive_scan_bool_256(is_eq, wid, lane, s_meta, chunk_eq);
            const bool take = is_gt || (is_eq && (eq_so_far + eq_rank < eq_quota));
            eq_so_far += chunk_eq;
            uint32_t chunk_take = 0u;
            const uint32_t take_rank = block_exclusive_scan_bool_256(take, wid, lane, s_meta, chunk_take);
            if (take) {
                const int32_t c0 = static_cast<int32_t>(b << 2);
                if constexpr (CompactBlocks) {
                    out_cells[out_blocks + take_rank] = c0;
                } else {
                    const uint32_t dst = (out_blocks + take_rank) << 2;
                    *reinterpret_cast<int4*>(out_cells + dst) = make_int4(c0, c0 + 1, c0 + 2, c0 + 3);
                }
            }
            out_blocks += chunk_take;
        }
        write_tails();
        pdl_trigger();
        return;
    }

    // Case 3 (Ultra-rare exact fallback on adversarial distributions): in-place exact radix select!
    const uint32_t seq_for_radix = (g.n_blocks << 2) + g.comm_tail_len;
    radix_select_and_compact_256<CompactBlocks>(block_scores, g.n_blocks, g.need_blocks, seq_for_radix,
                                                out_cells, tid, wid, lane, s_hist, s_meta);
    if constexpr (!CompactBlocks) {
        if (g.is_b && tid < g.b_tail_len) {
            const bool is_tree = (tree.has_branch() && gstep < tree.n_nodes);
            out_cells[(g.need_blocks << 2) + g.comm_tail_len + tid] = is_tree
                ? (orig_base_pos + static_cast<int32_t>(tree.anc(gstep, tid + 1u)))
                : (orig_base_pos + static_cast<int32_t>(branch_split + tid));
        }
    }
    pdl_trigger();
}

// Phase 13B: 1-CTA-per-row 11+11+10-bit vectorized float4 radix top-k for large-batch prefill (> 128K).
// Cuts memory passes from 4-5 down to 3 (22-bit early-exit + single-barrier ping-pong compaction).
template <bool CompactBlocks>
__global__ void __launch_bounds__(256, 2)
qsa_indexer_radix11_compact_kernel(const float* __restrict__ block_scores_batch,
                                   uint32_t scores_stride,
                                   int32_t* __restrict__ out_batch,
                                   int32_t orig_base_pos,
                                   uint32_t step_off,
                                   int32_t budget,
                                   uint32_t branch_split) {
    const uint32_t step = blockIdx.x;
    const RadixRowGeom g = compute_radix_row_geom(orig_base_pos, step_off + step, budget, branch_split);
    if (!g.active) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t out_stride = CompactBlocks ? (static_cast<uint32_t>(budget) >> 2)
                                              : static_cast<uint32_t>(budget);
    const float* block_scores = block_scores_batch + static_cast<size_t>(step) * scores_stride;
    int32_t* out_cells = out_batch + static_cast<size_t>(step) * out_stride;

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_meta[24];

    uint32_t a_start = 0u, a_end = 0u;
    compute_aligned_f4_bounds(block_scores, 0u, g.n_blocks, a_start, a_end);
    const uint32_t n_vec = (a_end - a_start) >> 2;
    const uint32_t n_iters = (n_vec + 255u) >> 8;
    const float4* ptr4 = reinterpret_cast<const float4*>(block_scores + a_start);

    uint32_t prefix = 0u;
    uint32_t rem_need = g.need_blocks;
    bool exact_done = false;

    for (int pass = 0; pass < 3 && rem_need > 0u; ++pass) {
        const uint32_t shift = (pass == 0) ? 21u : ((pass == 1) ? 10u : 0u);
        const uint32_t nbins = (pass == 2) ? 1024u : 2048u;
        const uint32_t mask = (pass == 0) ? 0u : ((pass == 1) ? 0xFFE00000u : 0xFFFFFC00u);
        const uint32_t bin_mask = nbins - 1u;

        for (uint32_t i = tid; i < nbins; i += 256u) s_hist[i] = 0u;
        __syncthreads();

        if (tid < a_start) {
            const uint32_t k = f32_to_order_key(block_scores[tid]);
            if (pass == 0 || ((k & mask) == prefix)) atomicAdd(&s_hist[(k >> shift) & bin_mask], 1u);
        }
        if (a_end + tid < g.n_blocks) {
            const uint32_t k = f32_to_order_key(block_scores[a_end + tid]);
            if (pass == 0 || ((k & mask) == prefix)) atomicAdd(&s_hist[(k >> shift) & bin_mask], 1u);
        }
        for (uint32_t ci = 0u; ci < n_iters; ++ci) {
            const uint32_t vi = ci * 256u + tid;
            const bool valid = (vi < n_vec);
            const float4 v4 = valid ? ptr4[vi] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float vals[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t k = valid ? f32_to_order_key(vals[j]) : 0u;
                const bool active = valid && (pass == 0 || ((k & mask) == prefix));
                hist_add_bin_warp(s_hist, active, (k >> shift) & bin_mask, lane);
            }
        }
        __syncthreads();

        if (tid == 0u) { s_meta[8] = 0u; s_meta[9] = 0u; s_meta[10] = 0u; }
        __syncthreads();

        uint32_t running = 0u;
        const uint32_t n_chunks = nbins >> 8;
        for (uint32_t c = 0u; c < n_chunks; ++c) {
            const uint32_t b_rev = (nbins - 1u) - (c * 256u + tid);
            const uint32_t cnt = s_hist[b_rev];
            uint32_t scan = cnt;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t up = __shfl_up_sync(0xffffffffu, scan, off);
                if (lane >= static_cast<uint32_t>(off)) scan += up;
            }
            if (lane == 31u) s_meta[wid] = scan;
            __syncthreads();
            uint32_t warp_off = 0u;
            uint32_t chunk_tot = 0u;
#pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                if (w < wid) warp_off += s_meta[w];
                chunk_tot += s_meta[w];
            }
            const uint32_t incl = running + warp_off + scan;
            const uint32_t excl = incl - cnt;
            if (excl < rem_need && incl >= rem_need) {
                s_meta[8] = b_rev;
                s_meta[9] = rem_need - excl;
                s_meta[10] = (incl == rem_need) ? 1u : 0u;
            }
            running += chunk_tot;
            __syncthreads();
        }
        prefix |= (s_meta[8] << shift);
        rem_need = s_meta[9];
        if (s_meta[10] != 0u) {
            exact_done = true;
            break;
        }
    }

    const uint32_t thresh = prefix;
    const uint32_t eq_quota = rem_need;
    uint32_t out_blocks = 0u;
    uint32_t eq_so_far = 0u;
    uint32_t chunk_idx = 0u;
    const uint32_t lane_mask = (1u << lane) - 1u;

    for (uint32_t base = 0u; base < g.n_blocks && out_blocks < g.need_blocks; base += 256u, ++chunk_idx) {
        const uint32_t b = base + tid;
        const bool valid = (b < g.n_blocks);
        const uint32_t k = valid ? f32_to_order_key(block_scores[b]) : 0u;
        bool take = false;
        if (exact_done) {
            take = valid && (k >= thresh);
        } else {
            const bool is_gt = valid && (k > thresh);
            const bool is_eq = valid && (k == thresh);
            uint32_t chunk_eq = 0u;
            const uint32_t eq_rank = block_exclusive_scan_bool_256(is_eq, wid, lane, &s_meta[16], chunk_eq);
            take = is_gt || (is_eq && (eq_so_far + eq_rank < eq_quota));
            eq_so_far += chunk_eq;
        }

        uint32_t* s_w = &s_meta[(chunk_idx & 1u) << 3];
        const uint32_t take_mask = __ballot_sync(0xffffffffu, take);
        if (lane == 0u) s_w[wid] = __popc(take_mask);
        __syncthreads();
        uint32_t warp_off = 0u;
        uint32_t chunk_take = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (w < wid) warp_off += s_w[w];
            chunk_take += s_w[w];
        }
        if (take) {
            const uint32_t intra = __popc(take_mask & lane_mask);
            const uint32_t idx = out_blocks + warp_off + intra;
            const int32_t c0 = static_cast<int32_t>(b << 2);
            if constexpr (CompactBlocks) {
                out_cells[idx] = c0;
            } else {
                const uint32_t dst = idx << 2;
                out_cells[dst + 0u] = c0;
                out_cells[dst + 1u] = c0 + 1;
                out_cells[dst + 2u] = c0 + 2;
                out_cells[dst + 3u] = c0 + 3;
            }
        }
        out_blocks += chunk_take;
    }

    if constexpr (!CompactBlocks) {
        if (tid < g.comm_tail_len) {
            out_cells[(g.need_blocks << 2) + tid] = static_cast<int32_t>((g.n_blocks << 2) + tid);
        }
        if (g.is_b && tid < g.b_tail_len) {
            out_cells[(g.need_blocks << 2) + g.comm_tail_len + tid] =
                orig_base_pos + static_cast<int32_t>(branch_split + tid);
        }
    }
}

// Phase 8B / v0.8 (inspired by qwengine 2.0 commit d134098, tuned for sm_120a 6-CTA/SM occupancy):
// Fused 12-bit + 10-bit + 10-bit Register-Cached Radix Top-K (256 threads = 8 warps, 1 CTA/row).
// Keeps all keys in warp-contiguous registers (reg_k[12], covers n_blocks <= 3072 / L <= 12,288)
// with ONLY 16.2 KiB SMEM -> 6 CTAs/SM = 1,536 threads/SM (100% occupancy on RTX 5060!).
// Fuses the 12-bit MSB histogram (4096 bins) directly into the single float4 load, runs at most
// two 10-bit refinement passes in registers (22-bit early exit), and compacts via 1-barrier
// warp-segment prefix sums!
static constexpr uint32_t kRadix12MaxBlocks = 3072u;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define EXTENSA_RADIX12_MIN_BLOCKS 6
#else
#define EXTENSA_RADIX12_MIN_BLOCKS 4
#endif

template <bool CompactBlocks>
__global__ void __launch_bounds__(256, EXTENSA_RADIX12_MIN_BLOCKS)
qsa_indexer_radix12_fused_kernel(const float* __restrict__ block_scores_batch,
                                 uint32_t scores_stride,
                                 int32_t* __restrict__ out_batch,
                                 int32_t orig_base_pos,
                                 int32_t budget) {
    const uint32_t step = blockIdx.x;
    const uint32_t seq_len = static_cast<uint32_t>(orig_base_pos + static_cast<int32_t>(step) + 1);
    if (static_cast<int32_t>(seq_len) <= budget) return;

    const uint32_t n_blocks = seq_len >> 2;
    const uint32_t tail_len = seq_len & 3u;
    const uint32_t need_blocks = (static_cast<uint32_t>(budget) - tail_len) >> 2;
    const uint32_t out_stride = CompactBlocks ? (static_cast<uint32_t>(budget) >> 2)
                                              : static_cast<uint32_t>(budget);

    const float* block_scores = block_scores_batch + static_cast<size_t>(step) * scores_stride;
    int32_t* out_cells = out_batch + static_cast<size_t>(step) * out_stride;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (need_blocks == 0u) {
        if constexpr (!CompactBlocks) {
            if (tid < tail_len) {
                out_cells[tid] = static_cast<int32_t>((n_blocks << 2) + tid);
            }
        }
        return;
    }

    struct alignas(16) Radix12Smem {
        uint32_t hist[4096];   // 16,384 B (fits 6 CTAs/SM in 99 KiB SMEM!)
        uint32_t warp_cnt[8];  //     32 B
        uint32_t warp_gt[8];   //     32 B
        uint32_t warp_eq[8];   //     32 B
        uint32_t digit[3];     //     12 B
    };
    static_assert(sizeof(Radix12Smem) <= 16640u, "Radix12Smem must fit 6 CTAs/SM in 99 KiB SMEM");
    __shared__ Radix12Smem sh;

    // 1. Clear 4096 histogram bins via 4 uint4 stores/thread across 256 threads.
    auto* hist4 = reinterpret_cast<uint4*>(sh.hist);
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        hist4[tid + i * 256u] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    // 2. Partition [0, n_blocks) into 8 warp-contiguous segments (aligned to 128 elements = 32 float4s).
    const uint32_t seg = (((n_blocks + 7u) >> 3) + 127u) & ~127u;
    const uint32_t seg_begin = wid * seg;
    const uint32_t seg_end = min(n_blocks, seg_begin + seg);
    const uint32_t n_seg = (seg_end > seg_begin) ? (seg_end - seg_begin) : 0u;
    const uint32_t n_chunks = (n_seg + 127u) >> 7;  // 0..3
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(block_scores) & 15u) == 0u);

    uint32_t reg_k[3][4];
#pragma unroll
    for (uint32_t ci = 0u; ci < 3u; ++ci) {
        if (ci < n_chunks) {
            const uint32_t base = seg_begin + ci * 128u + lane * 4u;
            if (aligned16 && base + 4u <= seg_end) {
                const float4 v4 = *reinterpret_cast<const float4*>(block_scores + base);
                const uint32_t k0 = f32_to_order_key(v4.x);
                const uint32_t k1 = f32_to_order_key(v4.y);
                const uint32_t k2 = f32_to_order_key(v4.z);
                const uint32_t k3 = f32_to_order_key(v4.w);
                reg_k[ci][0] = k0; reg_k[ci][1] = k1; reg_k[ci][2] = k2; reg_k[ci][3] = k3;
                atomicAdd(&sh.hist[k0 >> 20], 1u);
                atomicAdd(&sh.hist[k1 >> 20], 1u);
                atomicAdd(&sh.hist[k2 >> 20], 1u);
                atomicAdd(&sh.hist[k3 >> 20], 1u);
            } else {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const uint32_t idx = base + static_cast<uint32_t>(e);
                    if (idx < seg_end) {
                        const uint32_t k = f32_to_order_key(block_scores[idx]);
                        reg_k[ci][e] = k;
                        atomicAdd(&sh.hist[k >> 20], 1u);
                    } else {
                        reg_k[ci][e] = 0u;
                    }
                }
            }
        }
    }
    __syncthreads();

    // 3. 8-warp descending prefix scan over 4096 bins (zero h[16] register array -> <= 40 regs -> 6 CTAs/SM!).
    uint32_t rem_need = need_blocks;
    uint32_t bucket = 0u;
    uint32_t prefix = 0u;
    uint32_t mask = 0u;
    {
        const uint32_t grp_base = (255u - tid) * 4u;
        uint32_t local = 0u;
#pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint4 v = hist4[grp_base + (3u - q)];
            local += (v.w + v.z) + (v.y + v.x);
        }
        uint32_t inclusive = local;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t prev = __shfl_up_sync(0xffffffffu, inclusive, off);
            if (lane >= static_cast<uint32_t>(off)) inclusive += prev;
        }
        if (lane == 31u) sh.warp_cnt[wid] = inclusive;
        if (tid == 0u) { sh.digit[0] = 0u; sh.digit[1] = 0u; sh.digit[2] = 0u; }
        __syncthreads();
        uint32_t greater = inclusive - local;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (w < wid) greater += sh.warp_cnt[w];
        }
        // Only the 1 winning thread (where greater < rem_need <= greater + local) inspects its 16 bins!
        if (greater < rem_need && greater + local >= rem_need) {
#pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint4 v = hist4[grp_base + (3u - q)];
                const uint32_t vals[4] = {v.w, v.z, v.y, v.x};
#pragma unroll
                for (uint32_t b = 0u; b < 4u; ++b) {
                    if (greater < rem_need && greater + vals[b] >= rem_need) {
                        sh.digit[0] = 4095u - (tid * 16u + q * 4u + b);
                        sh.digit[1] = greater;
                        sh.digit[2] = vals[b];
                    }
                    greater += vals[b];
                }
            }
        }
        __syncthreads();
        // Clear lower 1024 bins via 1 uint4 store/thread for upcoming 10-bit pass(es).
        hist4[tid] = make_uint4(0u, 0u, 0u, 0u);
        __syncthreads();
        rem_need -= sh.digit[1];
        bucket = sh.digit[2];
        prefix = sh.digit[0] << 20;
        mask = 0xFFF00000u;
    }

    // 4. At most two 10-bit refinement passes in registers (direct atomicAdd on rare matches!).
    if (bucket != rem_need) {
        for (int shift = 10; shift >= 0; shift -= 10) {
#pragma unroll
            for (uint32_t ci = 0u; ci < 3u; ++ci) {
                if (ci < n_chunks) {
                    const uint32_t base = seg_begin + ci * 128u + lane * 4u;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const uint32_t k = reg_k[ci][e];
                        if ((base + static_cast<uint32_t>(e)) < seg_end && ((k & mask) == prefix)) {
                            atomicAdd(&sh.hist[(k >> shift) & 1023u], 1u);
                        }
                    }
                }
            }
            __syncthreads();
            const uint4 v = hist4[255u - tid];
            const uint32_t local = (v.w + v.z) + (v.y + v.x);
            uint32_t inclusive = local;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t prev = __shfl_up_sync(0xffffffffu, inclusive, off);
                if (lane >= static_cast<uint32_t>(off)) inclusive += prev;
            }
            if (lane == 31u) sh.warp_cnt[wid] = inclusive;
            if (tid == 0u) { sh.digit[0] = 0u; sh.digit[1] = 0u; sh.digit[2] = 0u; }
            __syncthreads();
            uint32_t greater = inclusive - local;
#pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                if (w < wid) greater += sh.warp_cnt[w];
            }
            if (greater < rem_need && greater + local >= rem_need) {
                const uint32_t b_base = 1023u - tid * 4u;
                const uint32_t hs[4] = {v.w, v.z, v.y, v.x};
#pragma unroll
                for (uint32_t b = 0u; b < 4u; ++b) {
                    if (greater < rem_need && greater + hs[b] >= rem_need) {
                        sh.digit[0] = b_base - b;
                        sh.digit[1] = greater;
                        sh.digit[2] = hs[b];
                    }
                    greater += hs[b];
                }
            }
            hist4[tid] = make_uint4(0u, 0u, 0u, 0u);
            __syncthreads();
            rem_need -= sh.digit[1];
            bucket = sh.digit[2];
            prefix |= sh.digit[0] << shift;
            mask |= 1023u << shift;
            if (bucket == rem_need) break;
        }
    }

    // 5. 8-warp register-bitmask segment compaction (strictly ascending, ONLY 1 barrier total!).
    uint32_t gt_mask = 0u;
    uint32_t eq_mask = 0u;
    uint32_t lane_gt = 0u;
    uint32_t lane_eq = 0u;
#pragma unroll
    for (uint32_t ci = 0u; ci < 3u; ++ci) {
        if (ci < n_chunks) {
            const uint32_t base = seg_begin + ci * 128u + lane * 4u;
#pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                const bool ok = (base + e) < seg_end;
                const uint32_t k = ok ? (reg_k[ci][e] & mask) : 0u;
                const bool is_gt = ok && (k > prefix);
                const bool is_eq = ok && (k == prefix);
                if (is_gt) { gt_mask |= (1u << (ci * 4u + e)); ++lane_gt; }
                if (is_eq) { eq_mask |= (1u << (ci * 4u + e)); ++lane_eq; }
            }
        }
    }
    uint32_t w_gt = lane_gt;
    uint32_t w_eq = lane_eq;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        w_gt += __shfl_xor_sync(0xffffffffu, w_gt, off);
        w_eq += __shfl_xor_sync(0xffffffffu, w_eq, off);
    }
    if (lane == 0u) {
        sh.warp_gt[wid] = w_gt;
        sh.warp_eq[wid] = w_eq;
    }
    __syncthreads();

    uint32_t eq_rank = 0u;
    uint32_t slot = 0u;
#pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        if (w < wid) {
            const uint32_t we = sh.warp_eq[w];
            const uint32_t eq_left = (rem_need > eq_rank) ? (rem_need - eq_rank) : 0u;
            slot += sh.warp_gt[w] + min(we, eq_left);
            eq_rank += we;
        }
    }

#pragma unroll
    for (uint32_t ci = 0u; ci < 3u; ++ci) {
        if (ci < n_chunks) {
            const uint32_t g4 = (gt_mask >> (ci * 4u)) & 0xFu;
            const uint32_t e4 = (eq_mask >> (ci * 4u)) & 0xFu;
            const uint32_t my_eq = static_cast<uint32_t>(__popc(e4));
            uint32_t eq_inc = my_eq;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t prev = __shfl_up_sync(0xffffffffu, eq_inc, off);
                if (lane >= static_cast<uint32_t>(off)) eq_inc += prev;
            }
            uint32_t cur_eq = eq_rank + (eq_inc - my_eq);
            uint32_t take4 = g4;
            if (e4 != 0u && cur_eq < rem_need) {
#pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    if ((e4 >> e) & 1u) {
                        if (cur_eq < rem_need) take4 |= (1u << e);
                        ++cur_eq;
                    }
                }
            }
            const uint32_t my_tk = static_cast<uint32_t>(__popc(take4));
            uint32_t tk_inc = my_tk;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t prev = __shfl_up_sync(0xffffffffu, tk_inc, off);
                if (lane >= static_cast<uint32_t>(off)) tk_inc += prev;
            }
            uint32_t dst_blk = slot + (tk_inc - my_tk);
            if (take4 != 0u) {
                const uint32_t base = seg_begin + ci * 128u + lane * 4u;
#pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    if ((take4 >> e) & 1u) {
                        const int32_t c0 = static_cast<int32_t>((base + e) << 2);
                        if constexpr (CompactBlocks) {
                            out_cells[dst_blk++] = c0;
                        } else {
                            const uint32_t dst = (dst_blk++) << 2;
                            *reinterpret_cast<int4*>(out_cells + dst) = make_int4(c0, c0 + 1, c0 + 2, c0 + 3);
                        }
                    }
                }
            }
            slot += __shfl_sync(0xffffffffu, tk_inc, 31);
            eq_rank += __shfl_sync(0xffffffffu, eq_inc, 31);
        }
    }

    if constexpr (!CompactBlocks) {
        if (tid < tail_len) {
            out_cells[(need_blocks << 2) + tid] = static_cast<int32_t>((n_blocks << 2) + tid);
        }
    }
}

#undef EXTENSA_RADIX12_MIN_BLOCKS

// Batched QSA MQA Indexer for large prefill tiles (batch > 8): Grid = batch blocks, Block = 256 threads.
// Uses the same 4-pass 8-bit radix threshold + 256-thread parallel ascending compaction!
__global__ void qsa_indexer_select_window_kernel(const float* __restrict__ idx_qk_batch,
                                                 uint32_t idx_qk_stride,
                                                 const float* __restrict__ q_ln,
                                                 const float* __restrict__ pooled_k,
                                                 float* __restrict__ block_scores_batch,
                                                 uint32_t scores_stride,
                                                 int32_t* __restrict__ out_cells_batch,
                                                 int32_t base_pos,
                                                 int32_t budget,
                                                 uint32_t idx_heads,
                                                 uint32_t idx_dim,
                                                 uint32_t n_rot,
                                                 float eps,
                                                 float theta_scale,
                                                 QsaKvView kv,
                                                 int32_t rope_delta,
                                                 const int32_t* __restrict__ mrope_pos_3d_all) {
    const uint32_t step = blockIdx.x;
    const int32_t cur_pos = base_pos + static_cast<int32_t>(step);
    const uint32_t seq_len = static_cast<uint32_t>(cur_pos + 1);
    if (static_cast<int32_t>(seq_len) <= budget) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_blocks = seq_len >> 2;
    const uint32_t tail_len = seq_len & 3u;
    const uint32_t need_blocks = (static_cast<uint32_t>(budget) - tail_len) >> 2;

    const float* q_raw = idx_qk_batch + static_cast<size_t>(step) * idx_qk_stride;
    float* block_scores = block_scores_batch + static_cast<size_t>(step) * scores_stride;
    int32_t* out_cells = out_cells_batch + static_cast<size_t>(step) * static_cast<uint32_t>(budget);

    // 1. RMSNorm + RoPE all `idx_heads` (4) heads into shared memory s_q[4][128] (2 KB)
    __shared__ float s_q[4][128];
    __shared__ float s_norm[2][128];
    __shared__ float s_red[8];
    const uint32_t half_rot = n_rot >> 1;
    const uint32_t half_blk = tid >> 7;    // 0 or 1 (2 heads in parallel!)
    const uint32_t d = tid & 127u;         // 0..127
    for (uint32_t h0 = 0; h0 < idx_heads; h0 += 2u) {
        const uint32_t h = h0 + half_blk;
        float x = (h < idx_heads && d < idx_dim) ? q_raw[static_cast<size_t>(h) * idx_dim + d] : 0.0f;
        float ss = warp_sum(x * x);
        if (lane == 0) s_red[wid] = ss;
        __syncthreads();
        if (h < idx_heads && d < idx_dim) {
            const uint32_t wbase = half_blk * 4u;
            const float tot = s_red[wbase] + s_red[wbase + 1u] + s_red[wbase + 2u] + s_red[wbase + 3u];
            const float inv_rms = rsqrtf(tot / static_cast<float>(idx_dim) + eps);
            s_norm[half_blk][d] = x * inv_rms * q_ln[d];
        }
        __syncthreads();
        if (h < idx_heads && d < idx_dim) {
            float y = s_norm[half_blk][d];
            if (d < n_rot) {
                const uint32_t pair = (d < half_rot) ? d : (d - half_rot);
                const int32_t p_axis = (mrope_pos_3d_all != nullptr)
                                           ? mrope_pos_3d_all[static_cast<size_t>(cur_pos) * 3u + (pair % 3u)]
                                           : (cur_pos + rope_delta);
                float s_ang, c_ang;
                qsa_rope_sincos(p_axis, pair, theta_scale, s_ang, c_ang);
                const float a = s_norm[half_blk][pair];
                const float z = s_norm[half_blk][pair + half_rot];
                y = (d < half_rot) ? (a * c_ang - z * s_ang) : (a * s_ang + z * c_ang);
            }
            s_q[h][d] = y;
        }
        __syncthreads();
    }

    // 2. Score all `n_blocks` pooled keys across 8 warps (reads pooled_k ONCE per block for all 4 Q heads!)
    for (uint32_t b = wid; b < n_blocks; b += 8u) {
        const float* pk = (kv.pages != nullptr)
            ? (kv_layer_idx_pool_ro(kv, b >> QsaKvView::kPageIdxShift) +
               static_cast<size_t>(b & QsaKvView::kPageIdxMask) * idx_dim)
            : (pooled_k + static_cast<size_t>(b) * idx_dim);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint32_t k = lane; k < idx_dim; k += 32u) {
            const float kv = pk[k];
            a0 = fmaf(kv, s_q[0][k], a0);
            if (idx_heads > 1u) a1 = fmaf(kv, s_q[1][k], a1);
            if (idx_heads > 2u) a2 = fmaf(kv, s_q[2][k], a2);
            if (idx_heads > 3u) a3 = fmaf(kv, s_q[3][k], a3);
        }
        a0 = warp_sum(a0);
        if (idx_heads > 1u) a1 = warp_sum(a1);
        if (idx_heads > 2u) a2 = warp_sum(a2);
        if (idx_heads > 3u) a3 = warp_sum(a3);
        if (lane == 0) {
            block_scores[b] = fmaxf(a0, 0.0f) + fmaxf(a1, 0.0f) + fmaxf(a2, 0.0f) + fmaxf(a3, 0.0f);
        }
    }
    __syncthreads();

    // 3. 4-pass 8-bit radix selection + 256-thread parallel ascending compaction!
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_meta[11];
    radix_select_and_compact_256<false>(block_scores, n_blocks, need_blocks, seq_len, out_cells, tid, wid, lane, s_hist, s_meta);
}

// High-throughput Warp-Parallel Split-KV online-softmax GQA decode over lossless INT8 KV cache
// (dense or sparse selected_cells), fused with sigmoid output gate from q_full[h, 1, d].
// Grid: h_q (16 blocks), Block: 256 (8 warps per head).
// Each warp processes 1/8 of the KV cells with ZERO __syncthreads() inside the KV loop!
// Each lane owns 8 contiguous dims [lane*8 .. lane*8+7] -> single 64-bit (int2) coalesced load per cell!
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610 || __CUDA_ARCH__ == 750)
// sm_61 only helper: pack 4 pre-scaled floats into one int8x4 word (per-64-dim amax quantization for
// the dp4a QSA Q*K dot). Values are quantized AFTER the log2(e)/sqrt(d) pre-scale fold.
__device__ __forceinline__ int32_t pack_i8x4_f32(float a, float b, float c, float d, float inv) {
    auto q1 = [&](float v) -> uint32_t {
        int q = __float2int_rn(v * inv);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
    };
    return static_cast<int32_t>(q1(a) | (q1(b) << 8) | (q1(c) << 16) | (q1(d) << 24));
}
#endif

__global__ void qsa_gqa_decode_i8_gated_kernel(const float* __restrict__ q,
                                               const int8_t* __restrict__ k_cache,
                                               const uint16_t* __restrict__ k_scales,
                                               const int8_t* __restrict__ v_cache,
                                               const uint16_t* __restrict__ v_scales,
                                               const float* __restrict__ q_full,
                                               const int32_t* __restrict__ selected_cells,
                                               float* __restrict__ out,
                                               int32_t n_cells,
                                               uint32_t h_q,
                                               uint32_t h_kv,
                                               uint32_t head_dim,
                                               QsaKvView kv) {
    const uint32_t qh = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;    // 0..7 (8 warps split the KV sequence!)
    const uint32_t lane = tid & 31u;  // 0..31 (each lane owns 8 contiguous dims: lane*8 .. lane*8+7)
    const uint32_t d0 = lane * 8u;
    const uint32_t grp = d0 >> 6;     // 0..3 (all 8 dims lie inside ONE 64-element scale group!)
    const uint32_t kh = qh / (h_q / h_kv);
    const float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));

    const float* q_ptr = q + static_cast<size_t>(qh) * head_dim + d0;
    const float4 q0 = *reinterpret_cast<const float4*>(q_ptr);
    const float4 q1 = *reinterpret_cast<const float4*>(q_ptr + 4u);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610 || __CUDA_ARCH__ == 750)
    // sm_61: per-64-dim-group q8 quantization on the SAME log2(e)/sqrt(d)-pre-scaled values as the
    // window/split2 kernels (bit-identical words -> exact cross-kernel parity); ln2 folds back into
    // q_sc so this kernel's natural-log expf softmax below stays domain-correct.
    const float q_pre = rsqrtf(static_cast<float>(head_dim)) * 1.4426950408889634f;
    const float4 qp0 = make_float4(q0.x * q_pre, q0.y * q_pre, q0.z * q_pre, q0.w * q_pre);
    const float4 qp1 = make_float4(q1.x * q_pre, q1.y * q_pre, q1.z * q_pre, q1.w * q_pre);
    float q_am = fmaxf(fmaxf(fabsf(qp0.x), fabsf(qp0.y)), fmaxf(fabsf(qp0.z), fabsf(qp0.w)));
    q_am = fmaxf(q_am, fmaxf(fabsf(qp1.x), fabsf(qp1.y)));
    q_am = fmaxf(q_am, fmaxf(fabsf(qp1.z), fabsf(qp1.w)));
    q_am = fmaxf(q_am, __shfl_xor_sync(0xffffffffu, q_am, 4));
    q_am = fmaxf(q_am, __shfl_xor_sync(0xffffffffu, q_am, 2));
    q_am = fmaxf(q_am, __shfl_xor_sync(0xffffffffu, q_am, 1));
    const bool q_nz = (q_am > 1e-30f);
    const float q_inv = q_nz ? (127.0f / q_am) : 0.0f;
    const int32_t q_i8_0 = pack_i8x4_f32(qp0.x, qp0.y, qp0.z, qp0.w, q_inv);
    const int32_t q_i8_1 = pack_i8x4_f32(qp1.x, qp1.y, qp1.z, qp1.w, q_inv);
    const float q_sc = q_nz ? ((q_am * (1.0f / 127.0f)) * (1.0f / 1.4426950408889634f)) : 0.0f;
#endif

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    // ZERO __syncthreads() inside this entire loop!
    for (int32_t idx = static_cast<int32_t>(wid); idx < n_cells; idx += 8) {
        const int32_t t = (selected_cells != nullptr) ? selected_cells[idx] : idx;
        float score = 0.0f;
        float k_sc = 0.0f;
        float v_sc_base = 0.0f;
        float fv0, fv1, fv2, fv3, fv4, fv5, fv6, fv7;
        if (kv.q4_kv) {
            float dot = 0.0f;
            const uint8_t* k_row_ptr;
            const uint16_t* ks_ptr;
            const uint8_t* v_row_ptr;
            const uint16_t* vs_ptr;
            const uint32_t half_dim = head_dim >> 1;
            if (kv.pages != nullptr) {
                const uint32_t ut = static_cast<uint32_t>(t);
                const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
                const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kh;
                k_row_ptr = pg + QsaKvView::kQ4KDataOff + row_idx * half_dim;
                ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4KScaleOff) + row_idx * 8u;
                v_row_ptr = pg + QsaKvView::kQ4VDataOff + row_idx * half_dim;
                vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4VScaleOff) + row_idx * 8u;
            } else {
                const size_t row_idx = static_cast<size_t>(t) * h_kv + kh;
                k_row_ptr = reinterpret_cast<const uint8_t*>(k_cache) + row_idx * half_dim;
                ks_ptr = k_scales + row_idx * 8u;
                v_row_ptr = reinterpret_cast<const uint8_t*>(v_cache) + row_idx * half_dim;
                vs_ptr = v_scales + row_idx * 8u;
            }
            const uint32_t grp4 = d0 >> 5;
            k_sc = f16_to_f32(ks_ptr[grp4]);
            const uint32_t pk = reinterpret_cast<const uint32_t*>(k_row_ptr)[lane];
            dot = fmaf(q0.x, decode_i4_nib(pk, 0u), dot);
            dot = fmaf(q0.y, decode_i4_nib(pk, 4u), dot);
            dot = fmaf(q0.z, decode_i4_nib(pk, 8u), dot);
            dot = fmaf(q0.w, decode_i4_nib(pk, 12u), dot);
            dot = fmaf(q1.x, decode_i4_nib(pk, 16u), dot);
            dot = fmaf(q1.y, decode_i4_nib(pk, 20u), dot);
            dot = fmaf(q1.z, decode_i4_nib(pk, 24u), dot);
            dot = fmaf(q1.w, decode_i4_nib(pk, 28u), dot);
            dot *= k_sc;
            score = warp_sum(dot) * inv_sqrt_d;
            v_sc_base = f16_to_f32(vs_ptr[grp4]);
            const uint32_t pv = reinterpret_cast<const uint32_t*>(v_row_ptr)[lane];
            fv0 = decode_i4_nib(pv, 0u);
            fv1 = decode_i4_nib(pv, 4u);
            fv2 = decode_i4_nib(pv, 8u);
            fv3 = decode_i4_nib(pv, 12u);
            fv4 = decode_i4_nib(pv, 16u);
            fv5 = decode_i4_nib(pv, 20u);
            fv6 = decode_i4_nib(pv, 24u);
            fv7 = decode_i4_nib(pv, 28u);
        } else {
            const int8_t* k_row_ptr;
            const uint16_t* ks_ptr;
            const int8_t* v_row_ptr;
            const uint16_t* vs_ptr;
            if (kv.pages != nullptr) {
                const uint32_t ut = static_cast<uint32_t>(t);
                const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
                const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kh;
                k_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kKDataOff) + row_idx * head_dim;
                ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kKScaleOff) + row_idx * 4u;
                v_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kVDataOff) + row_idx * head_dim;
                vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kVScaleOff) + row_idx * 4u;
            } else {
                const size_t row_idx = static_cast<size_t>(t) * h_kv + kh;
                k_row_ptr = k_cache + row_idx * head_dim;
                ks_ptr = k_scales + row_idx * 4u;
                v_row_ptr = v_cache + row_idx * head_dim;
                vs_ptr = v_scales + row_idx * 4u;
            }
            k_sc = f16_to_f32(ks_ptr[grp]);
            const int2 kb = *reinterpret_cast<const int2*>(k_row_ptr + d0);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610 || __CUDA_ARCH__ == 750)
            int32_t d = __dp4a(q_i8_0, kb.x, 0);
            d = __dp4a(q_i8_1, kb.y, d);
            d += __shfl_xor_sync(0xffffffffu, d, 4);
            d += __shfl_xor_sync(0xffffffffu, d, 2);
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            score = static_cast<float>(d) * (q_sc * k_sc);
            score += __shfl_xor_sync(0xffffffffu, score, 8);
            score += __shfl_xor_sync(0xffffffffu, score, 16);
#else
            const int32_t k0 = kb.x;
            const int32_t k1 = kb.y;
            float dot = 0.0f;
            dot = fmaf(q0.x, static_cast<float>(static_cast<int8_t>(k0 & 0xFF)), dot);
            dot = fmaf(q0.y, static_cast<float>(static_cast<int8_t>((k0 >> 8) & 0xFF)), dot);
            dot = fmaf(q0.z, static_cast<float>(static_cast<int8_t>((k0 >> 16) & 0xFF)), dot);
            dot = fmaf(q0.w, static_cast<float>(static_cast<int8_t>((k0 >> 24) & 0xFF)), dot);
            dot = fmaf(q1.x, static_cast<float>(static_cast<int8_t>(k1 & 0xFF)), dot);
            dot = fmaf(q1.y, static_cast<float>(static_cast<int8_t>((k1 >> 8) & 0xFF)), dot);
            dot = fmaf(q1.z, static_cast<float>(static_cast<int8_t>((k1 >> 16) & 0xFF)), dot);
            dot = fmaf(q1.w, static_cast<float>(static_cast<int8_t>((k1 >> 24) & 0xFF)), dot);
            dot *= k_sc;
            score = warp_sum(dot) * inv_sqrt_d;
#endif
            v_sc_base = f16_to_f32(vs_ptr[grp]);
            const int2 vb = *reinterpret_cast<const int2*>(v_row_ptr + d0);
            const int32_t v0 = vb.x;
            const int32_t v1 = vb.y;
            fv0 = static_cast<float>(static_cast<int8_t>(v0 & 0xFF));
            fv1 = static_cast<float>(static_cast<int8_t>((v0 >> 8) & 0xFF));
            fv2 = static_cast<float>(static_cast<int8_t>((v0 >> 16) & 0xFF));
            fv3 = static_cast<float>(static_cast<int8_t>((v0 >> 24) & 0xFF));
            fv4 = static_cast<float>(static_cast<int8_t>(v1 & 0xFF));
            fv5 = static_cast<float>(static_cast<int8_t>((v1 >> 8) & 0xFF));
            fv6 = static_cast<float>(static_cast<int8_t>((v1 >> 16) & 0xFF));
            fv7 = static_cast<float>(static_cast<int8_t>((v1 >> 24) & 0xFF));
        }

        const float new_max = fmaxf(m_max, score);
        const float exp_old = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_max);
        const float exp_cur = expf(score - new_max);
        const float v_sc = v_sc_base * exp_cur;
        o0 = fmaf(fv0, v_sc, o0 * exp_old);
        o1 = fmaf(fv1, v_sc, o1 * exp_old);
        o2 = fmaf(fv2, v_sc, o2 * exp_old);
        o3 = fmaf(fv3, v_sc, o3 * exp_old);
        o4 = fmaf(fv4, v_sc, o4 * exp_old);
        o5 = fmaf(fv5, v_sc, o5 * exp_old);
        o6 = fmaf(fv6, v_sc, o6 * exp_old);
        o7 = fmaf(fv7, v_sc, o7 * exp_old);
        l_sum = l_sum * exp_old + exp_cur;
        m_max = new_max;
    }

    // Merge the 8 warps' partial softmax accumulators in ONE single __syncthreads()!
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][256];
    if (lane == 0) {
        s_m[wid] = m_max;
        s_l[wid] = l_sum;
    }
    s_o[wid][d0 + 0u] = o0;
    s_o[wid][d0 + 1u] = o1;
    s_o[wid][d0 + 2u] = o2;
    s_o[wid][d0 + 3u] = o3;
    s_o[wid][d0 + 4u] = o4;
    s_o[wid][d0 + 5u] = o5;
    s_o[wid][d0 + 6u] = o6;
    s_o[wid][d0 + 7u] = o7;
    __syncthreads();

    // Thread tid (0..255) merges dim `tid` across all 8 warps and applies sigmoid output gate!
    float g_max = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < 8; ++w) g_max = fmaxf(g_max, s_m[w]);

    float g_l = 0.0f;
    float g_o = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) {
            const float scale_w = expf(s_m[w] - g_max);
            g_l += s_l[w] * scale_w;
            g_o += s_o[w][tid] * scale_w;
        }
    }
    const float attn_d = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
    const float gate_raw = q_full[static_cast<size_t>(qh) * 2u * head_dim + head_dim + tid];
    out[static_cast<size_t>(qh) * head_dim + tid] = attn_d * sigmoidf(gate_raw);
}

// Batched exact causal GQA decode over INT8 KV cache + fused sigmoid gate: Grid (h_q, batch), Block 256!
// Runs all `batch` tokens in parallel (96 blocks saturating all 26 SMs, sharing prefix KV cache in L2!).
__global__ void qsa_gqa_decode_i8_gated_window_kernel(const float* __restrict__ q_all,
                                                      const int8_t* __restrict__ k_cache,
                                                      const uint16_t* __restrict__ k_scales,
                                                      const int8_t* __restrict__ v_cache,
                                                      const uint16_t* __restrict__ v_scales,
                                                      const float* __restrict__ q_full_all,
                                                      float* __restrict__ out_all,
                                                      int32_t base_pos,
                                                      uint32_t h_q,
                                                      uint32_t h_kv,
                                                      uint32_t head_dim,
                                                      const int32_t* __restrict__ selected_cells_batch,
                                                      int32_t budget,
                                                      QsaKvView kv,
                                                      uint32_t branch_split,
                                                      TreeSpecDesc tree,
                                                      const int32_t* __restrict__ base_pos_dev = nullptr) {
    if (base_pos_dev != nullptr) base_pos = *base_pos_dev;
    const uint32_t qh = blockIdx.x;
    const uint32_t step = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t d0 = lane * 8u;
    const uint32_t grp = d0 >> 6;
    const uint32_t kh = qh / (h_q / h_kv);
    const float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));
    const int32_t seq_len = qsa_tree_seq_len(base_pos, step, branch_split, tree);
    const bool use_sparse = (selected_cells_batch != nullptr && budget > 0 && seq_len > budget);
    const int32_t* sel = use_sparse ? (selected_cells_batch + static_cast<size_t>(step) * static_cast<uint32_t>(budget)) : nullptr;
    const int32_t total_tail = qsa_tree_total_tail(base_pos, step, branch_split, tree);
    const int32_t n_cells = use_sparse ? (((budget - total_tail) & ~3) + total_tail) : seq_len;

    const float* q_ptr = q_all + (static_cast<size_t>(step) * h_q + qh) * head_dim + d0;
    const float4 q0 = *reinterpret_cast<const float4*>(q_ptr);
    const float4 q1 = *reinterpret_cast<const float4*>(q_ptr + 4u);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610 || __CUDA_ARCH__ == 750)
    // sm_61: same per-64-dim-group q8 quantization as qsa_gqa_decode_i8_gated_kernel (bit-identical
    // words -> exact parity); ln2 folds back for this kernel's natural-log expf softmax.
    const float q_pre = rsqrtf(static_cast<float>(head_dim)) * 1.4426950408889634f;
    const float4 qp0 = make_float4(q0.x * q_pre, q0.y * q_pre, q0.z * q_pre, q0.w * q_pre);
    const float4 qp1 = make_float4(q1.x * q_pre, q1.y * q_pre, q1.z * q_pre, q1.w * q_pre);
    float q_am = fmaxf(fmaxf(fabsf(qp0.x), fabsf(qp0.y)), fmaxf(fabsf(qp0.z), fabsf(qp0.w)));
    q_am = fmaxf(q_am, fmaxf(fabsf(qp1.x), fabsf(qp1.y)));
    q_am = fmaxf(q_am, fmaxf(fabsf(qp1.z), fabsf(qp1.w)));
    q_am = fmaxf(q_am, __shfl_xor_sync(0xffffffffu, q_am, 4));
    q_am = fmaxf(q_am, __shfl_xor_sync(0xffffffffu, q_am, 2));
    q_am = fmaxf(q_am, __shfl_xor_sync(0xffffffffu, q_am, 1));
    const bool q_nz = (q_am > 1e-30f);
    const float q_inv = q_nz ? (127.0f / q_am) : 0.0f;
    const int32_t q_i8_0 = pack_i8x4_f32(qp0.x, qp0.y, qp0.z, qp0.w, q_inv);
    const int32_t q_i8_1 = pack_i8x4_f32(qp1.x, qp1.y, qp1.z, qp1.w, q_inv);
    const float q_sc = q_nz ? ((q_am * (1.0f / 127.0f)) * (1.0f / 1.4426950408889634f)) : 0.0f;
#endif

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    for (int32_t idx = static_cast<int32_t>(wid); idx < n_cells; idx += 8) {
        const int32_t t = (sel != nullptr) ? sel[idx] : qsa_tree_dense_slot(base_pos, step, idx, branch_split, tree);
        float score = 0.0f;
        float k_sc = 0.0f;
        float v_sc_base = 0.0f;
        float fv0, fv1, fv2, fv3, fv4, fv5, fv6, fv7;
        if (kv.q4_kv) {
            float dot = 0.0f;
            const uint8_t* k_row_ptr;
            const uint16_t* ks_ptr;
            const uint8_t* v_row_ptr;
            const uint16_t* vs_ptr;
            const uint32_t half_dim = head_dim >> 1;
            if (kv.pages != nullptr) {
                const uint32_t ut = static_cast<uint32_t>(t);
                const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
                const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kh;
                k_row_ptr = pg + QsaKvView::kQ4KDataOff + row_idx * half_dim;
                ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4KScaleOff) + row_idx * 8u;
                v_row_ptr = pg + QsaKvView::kQ4VDataOff + row_idx * half_dim;
                vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4VScaleOff) + row_idx * 8u;
            } else {
                const size_t row_idx = static_cast<size_t>(t) * h_kv + kh;
                k_row_ptr = reinterpret_cast<const uint8_t*>(k_cache) + row_idx * half_dim;
                ks_ptr = k_scales + row_idx * 8u;
                v_row_ptr = reinterpret_cast<const uint8_t*>(v_cache) + row_idx * half_dim;
                vs_ptr = v_scales + row_idx * 8u;
            }
            const uint32_t grp4 = d0 >> 5;
            k_sc = f16_to_f32(ks_ptr[grp4]);
            const uint32_t pk = reinterpret_cast<const uint32_t*>(k_row_ptr)[lane];
            dot = fmaf(q0.x, decode_i4_nib(pk, 0u), dot);
            dot = fmaf(q0.y, decode_i4_nib(pk, 4u), dot);
            dot = fmaf(q0.z, decode_i4_nib(pk, 8u), dot);
            dot = fmaf(q0.w, decode_i4_nib(pk, 12u), dot);
            dot = fmaf(q1.x, decode_i4_nib(pk, 16u), dot);
            dot = fmaf(q1.y, decode_i4_nib(pk, 20u), dot);
            dot = fmaf(q1.z, decode_i4_nib(pk, 24u), dot);
            dot = fmaf(q1.w, decode_i4_nib(pk, 28u), dot);
            dot *= k_sc;
            score = warp_sum(dot) * inv_sqrt_d;
            v_sc_base = f16_to_f32(vs_ptr[grp4]);
            const uint32_t pv = reinterpret_cast<const uint32_t*>(v_row_ptr)[lane];
            fv0 = decode_i4_nib(pv, 0u);
            fv1 = decode_i4_nib(pv, 4u);
            fv2 = decode_i4_nib(pv, 8u);
            fv3 = decode_i4_nib(pv, 12u);
            fv4 = decode_i4_nib(pv, 16u);
            fv5 = decode_i4_nib(pv, 20u);
            fv6 = decode_i4_nib(pv, 24u);
            fv7 = decode_i4_nib(pv, 28u);
        } else {
            const int8_t* k_row_ptr;
            const uint16_t* ks_ptr;
            const int8_t* v_row_ptr;
            const uint16_t* vs_ptr;
            if (kv.pages != nullptr) {
                const uint32_t ut = static_cast<uint32_t>(t);
                const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
                const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kh;
                k_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kKDataOff) + row_idx * head_dim;
                ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kKScaleOff) + row_idx * 4u;
                v_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kVDataOff) + row_idx * head_dim;
                vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kVScaleOff) + row_idx * 4u;
            } else {
                const size_t row_idx = static_cast<size_t>(t) * h_kv + kh;
                k_row_ptr = k_cache + row_idx * head_dim;
                ks_ptr = k_scales + row_idx * 4u;
                v_row_ptr = v_cache + row_idx * head_dim;
                vs_ptr = v_scales + row_idx * 4u;
            }
            k_sc = f16_to_f32(ks_ptr[grp]);
            const int2 kb = *reinterpret_cast<const int2*>(k_row_ptr + d0);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610 || __CUDA_ARCH__ == 750)
            int32_t d = __dp4a(q_i8_0, kb.x, 0);
            d = __dp4a(q_i8_1, kb.y, d);
            d += __shfl_xor_sync(0xffffffffu, d, 4);
            d += __shfl_xor_sync(0xffffffffu, d, 2);
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            score = static_cast<float>(d) * (q_sc * k_sc);
            score += __shfl_xor_sync(0xffffffffu, score, 8);
            score += __shfl_xor_sync(0xffffffffu, score, 16);
#else
            const int32_t k0 = kb.x;
            const int32_t k1 = kb.y;
            float dot = 0.0f;
            dot = fmaf(q0.x, static_cast<float>(static_cast<int8_t>(k0 & 0xFF)), dot);
            dot = fmaf(q0.y, static_cast<float>(static_cast<int8_t>((k0 >> 8) & 0xFF)), dot);
            dot = fmaf(q0.z, static_cast<float>(static_cast<int8_t>((k0 >> 16) & 0xFF)), dot);
            dot = fmaf(q0.w, static_cast<float>(static_cast<int8_t>((k0 >> 24) & 0xFF)), dot);
            dot = fmaf(q1.x, static_cast<float>(static_cast<int8_t>(k1 & 0xFF)), dot);
            dot = fmaf(q1.y, static_cast<float>(static_cast<int8_t>((k1 >> 8) & 0xFF)), dot);
            dot = fmaf(q1.z, static_cast<float>(static_cast<int8_t>((k1 >> 16) & 0xFF)), dot);
            dot = fmaf(q1.w, static_cast<float>(static_cast<int8_t>((k1 >> 24) & 0xFF)), dot);
            dot *= k_sc;
            score = warp_sum(dot) * inv_sqrt_d;
#endif
            v_sc_base = f16_to_f32(vs_ptr[grp]);
            const int2 vb = *reinterpret_cast<const int2*>(v_row_ptr + d0);
            const int32_t v0 = vb.x;
            const int32_t v1 = vb.y;
            fv0 = static_cast<float>(static_cast<int8_t>(v0 & 0xFF));
            fv1 = static_cast<float>(static_cast<int8_t>((v0 >> 8) & 0xFF));
            fv2 = static_cast<float>(static_cast<int8_t>((v0 >> 16) & 0xFF));
            fv3 = static_cast<float>(static_cast<int8_t>((v0 >> 24) & 0xFF));
            fv4 = static_cast<float>(static_cast<int8_t>(v1 & 0xFF));
            fv5 = static_cast<float>(static_cast<int8_t>((v1 >> 8) & 0xFF));
            fv6 = static_cast<float>(static_cast<int8_t>((v1 >> 16) & 0xFF));
            fv7 = static_cast<float>(static_cast<int8_t>((v1 >> 24) & 0xFF));
        }

        const float new_max = fmaxf(m_max, score);
        const float exp_old = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_max);
        const float exp_cur = expf(score - new_max);
        const float v_sc = v_sc_base * exp_cur;
        o0 = fmaf(fv0, v_sc, o0 * exp_old);
        o1 = fmaf(fv1, v_sc, o1 * exp_old);
        o2 = fmaf(fv2, v_sc, o2 * exp_old);
        o3 = fmaf(fv3, v_sc, o3 * exp_old);
        o4 = fmaf(fv4, v_sc, o4 * exp_old);
        o5 = fmaf(fv5, v_sc, o5 * exp_old);
        o6 = fmaf(fv6, v_sc, o6 * exp_old);
        o7 = fmaf(fv7, v_sc, o7 * exp_old);
        l_sum = l_sum * exp_old + exp_cur;
        m_max = new_max;
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][256];
    if (lane == 0) {
        s_m[wid] = m_max;
        s_l[wid] = l_sum;
    }
    s_o[wid][d0 + 0u] = o0;
    s_o[wid][d0 + 1u] = o1;
    s_o[wid][d0 + 2u] = o2;
    s_o[wid][d0 + 3u] = o3;
    s_o[wid][d0 + 4u] = o4;
    s_o[wid][d0 + 5u] = o5;
    s_o[wid][d0 + 6u] = o6;
    s_o[wid][d0 + 7u] = o7;
    __syncthreads();

    float g_max = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < 8; ++w) g_max = fmaxf(g_max, s_m[w]);

    float g_l = 0.0f;
    float g_o = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) {
            const float scale_w = expf(s_m[w] - g_max);
            g_l += s_l[w] * scale_w;
            g_o += s_o[w][tid] * scale_w;
        }
    }
    const float attn_d = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
    const float* q_full = q_full_all + static_cast<size_t>(step) * h_q * 2u * head_dim;
    const float gate_raw = q_full[static_cast<size_t>(qh) * 2u * head_dim + head_dim + tid];
    out_all[(static_cast<size_t>(step) * h_q + qh) * head_dim + tid] = attn_d * sigmoidf(gate_raw);
}

// Phase 10 Zero-Barrier 4-Head-Per-Warp Split-KV QSA Attention (Grid (h_q/4, batch), Block 256):
// All 8 warps split n_cells in parallel with ZERO __syncthreads() in the K/V loop!
// Each thread holds 4 Q-heads sharing 1 KV head in registers -> 4x LESS L2/GDDR7 K/V traffic AND 4x fewer int8->f32 unpacks!
// Works identically for BOTH dense AND sparse QSA (all 4 Q-heads of token `step` share the exact same selected_cells)!
__global__ void __launch_bounds__(256, 2)
qsa_gqa_decode_i8_gated_q4_window_kernel(const float* __restrict__ q_all,
                                         const int8_t* __restrict__ k_cache,
                                         const uint16_t* __restrict__ k_scales,
                                         const int8_t* __restrict__ v_cache,
                                         const uint16_t* __restrict__ v_scales,
                                         const float* __restrict__ q_full_all,
                                         float* __restrict__ out_all,
                                         int32_t base_pos,
                                         uint32_t h_q,
                                         uint32_t h_kv,
                                         uint32_t head_dim,
                                         const int32_t* __restrict__ selected_cells_batch,
                                         int32_t budget,
                                         QsaKvView kv,
                                         uint32_t branch_split,
                                         TreeSpecDesc tree) {
    const uint32_t qh0 = blockIdx.x * 4u;
    const uint32_t step = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t d0 = lane * 8u;
    const uint32_t grp = d0 >> 6;
    const uint32_t kh = qh0 / (h_q / h_kv);
    const float q_scale = rsqrtf(static_cast<float>(head_dim)) * 1.4426950408889634f;
    const int32_t seq_len = qsa_tree_seq_len(base_pos, step, branch_split, tree);
    const bool use_sparse = (selected_cells_batch != nullptr && budget > 0 && seq_len > budget);
    const int32_t* sel =
        use_sparse ? (selected_cells_batch + static_cast<size_t>(step) * static_cast<uint32_t>(budget)) : nullptr;
    const int32_t total_tail = qsa_tree_total_tail(base_pos, step, branch_split, tree);
    const int32_t n_cells = use_sparse ? (((budget - total_tail) & ~3) + total_tail) : seq_len;

    // Load 4 Q-heads into registers (32 floats) and pre-scale by log2(e)/sqrt(d) ONCE!
    float4 q0[4], q1[4];
#pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
        const float* qp = q_all + (static_cast<size_t>(step) * h_q + (qh0 + h)) * head_dim + d0;
        float4 a = *reinterpret_cast<const float4*>(qp);
        float4 b = *reinterpret_cast<const float4*>(qp + 4u);
        a.x *= q_scale; a.y *= q_scale; a.z *= q_scale; a.w *= q_scale;
        b.x *= q_scale; b.y *= q_scale; b.z *= q_scale; b.w *= q_scale;
        q0[h] = a;
        q1[h] = b;
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610 || __CUDA_ARCH__ == 750)
    // sm_61: quantize each Q-head per 64-dim group (8 lanes = exactly one K scale group) so the
    // Q*K dot becomes 2 __dp4a per (cell, head) instead of 8 FP32 fmaf + full-warp reduce.
    int32_t q_i8_0[4], q_i8_1[4];
    float q_sc[4];
#pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
        float am = fmaxf(fmaxf(fabsf(q0[h].x), fabsf(q0[h].y)),
                         fmaxf(fabsf(q0[h].z), fabsf(q0[h].w)));
        am = fmaxf(am, fmaxf(fabsf(q1[h].x), fabsf(q1[h].y)));
        am = fmaxf(am, fmaxf(fabsf(q1[h].z), fabsf(q1[h].w)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        const bool nz = (am > 1e-30f);
        const float inv = nz ? (127.0f / am) : 0.0f;
        q_i8_0[h] = pack_i8x4_f32(q0[h].x, q0[h].y, q0[h].z, q0[h].w, inv);
        q_i8_1[h] = pack_i8x4_f32(q1[h].x, q1[h].y, q1[h].z, q1[h].w, inv);
        q_sc[h] = nz ? (am * (1.0f / 127.0f)) : 0.0f;  // q_scale is already folded into the values
    }
#endif

    float m_max[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    float l_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o[4][8];
#pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) o[h][j] = 0.0f;
    }

    // ZERO __syncthreads() in the entire K/V loop!
    for (int32_t idx = static_cast<int32_t>(wid); idx < n_cells; idx += 8) {
        const int32_t t = (sel != nullptr) ? sel[idx] : qsa_tree_dense_slot(base_pos, step, idx, branch_split, tree);
        const int8_t* k_row_ptr;
        const uint16_t* ks_ptr;
        const int8_t* v_row_ptr;
        const uint16_t* vs_ptr;
        if (kv.pages != nullptr) {
            const uint32_t ut = static_cast<uint32_t>(t);
            const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
            const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kh;
            k_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kKDataOff) + row_idx * head_dim;
            ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kKScaleOff) + row_idx * 4u;
            v_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kVDataOff) + row_idx * head_dim;
            vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kVScaleOff) + row_idx * 4u;
        } else {
            const size_t row_idx = static_cast<size_t>(t) * h_kv + kh;
            k_row_ptr = k_cache + row_idx * head_dim;
            ks_ptr = k_scales + row_idx * 4u;
            v_row_ptr = v_cache + row_idx * head_dim;
            vs_ptr = v_scales + row_idx * 4u;
        }

        // Unpack K ONCE and reuse across all 4 Q-heads! (sm_61: raw int8 words feed __dp4a.)
        const float k_sc = f16_to_f32(ks_ptr[grp]);
        const int2 kb = *reinterpret_cast<const int2*>(k_row_ptr + d0);
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ != 610 && __CUDA_ARCH__ != 750)
        const float fk0 = static_cast<float>(static_cast<int8_t>(kb.x & 0xFF));
        const float fk1 = static_cast<float>(static_cast<int8_t>((kb.x >> 8) & 0xFF));
        const float fk2 = static_cast<float>(static_cast<int8_t>((kb.x >> 16) & 0xFF));
        const float fk3 = static_cast<float>(static_cast<int8_t>((kb.x >> 24) & 0xFF));
        const float fk4 = static_cast<float>(static_cast<int8_t>(kb.y & 0xFF));
        const float fk5 = static_cast<float>(static_cast<int8_t>((kb.y >> 8) & 0xFF));
        const float fk6 = static_cast<float>(static_cast<int8_t>((kb.y >> 16) & 0xFF));
        const float fk7 = static_cast<float>(static_cast<int8_t>((kb.y >> 24) & 0xFF));
#endif

        // Unpack V ONCE into 8 floats and reuse across all 4 Q-heads!
        const float v_sc_base = f16_to_f32(vs_ptr[grp]);
        const int2 vb = *reinterpret_cast<const int2*>(v_row_ptr + d0);
        const float fv0 = static_cast<float>(static_cast<int8_t>(vb.x & 0xFF));
        const float fv1 = static_cast<float>(static_cast<int8_t>((vb.x >> 8) & 0xFF));
        const float fv2 = static_cast<float>(static_cast<int8_t>((vb.x >> 16) & 0xFF));
        const float fv3 = static_cast<float>(static_cast<int8_t>((vb.x >> 24) & 0xFF));
        const float fv4 = static_cast<float>(static_cast<int8_t>(vb.y & 0xFF));
        const float fv5 = static_cast<float>(static_cast<int8_t>((vb.y >> 8) & 0xFF));
        const float fv6 = static_cast<float>(static_cast<int8_t>((vb.y >> 16) & 0xFF));
        const float fv7 = static_cast<float>(static_cast<int8_t>((vb.y >> 24) & 0xFF));

#pragma unroll
        for (uint32_t h = 0u; h < 4u; ++h) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610 || __CUDA_ARCH__ == 750)
            // sm_61: int8 Q x int8 K via 2 __dp4a + 8-lane group reduce; the 4 per-group partials
            // merge with 2 more shuffles (equivalent to the FP32 warp_sum below).
            int32_t d = __dp4a(q_i8_0[h], kb.x, 0);
            d = __dp4a(q_i8_1[h], kb.y, d);
            d += __shfl_xor_sync(0xffffffffu, d, 4);
            d += __shfl_xor_sync(0xffffffffu, d, 2);
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            float score = static_cast<float>(d) * (q_sc[h] * k_sc);
            score += __shfl_xor_sync(0xffffffffu, score, 8);
            score += __shfl_xor_sync(0xffffffffu, score, 16);
#else
            float dot = 0.0f;
            dot = fmaf(q0[h].x, fk0, dot);
            dot = fmaf(q0[h].y, fk1, dot);
            dot = fmaf(q0[h].z, fk2, dot);
            dot = fmaf(q0[h].w, fk3, dot);
            dot = fmaf(q1[h].x, fk4, dot);
            dot = fmaf(q1[h].y, fk5, dot);
            dot = fmaf(q1[h].z, fk6, dot);
            dot = fmaf(q1[h].w, fk7, dot);
            const float score = warp_sum(dot * k_sc);
#endif
            const float new_max = fmaxf(m_max[h], score);
            const float exp_old = (m_max[h] == -FLT_MAX) ? 0.0f : exp2f(m_max[h] - new_max);
            const float exp_cur = exp2f(score - new_max);
            const float v_sc = v_sc_base * exp_cur;
            o[h][0] = fmaf(fv0, v_sc, o[h][0] * exp_old);
            o[h][1] = fmaf(fv1, v_sc, o[h][1] * exp_old);
            o[h][2] = fmaf(fv2, v_sc, o[h][2] * exp_old);
            o[h][3] = fmaf(fv3, v_sc, o[h][3] * exp_old);
            o[h][4] = fmaf(fv4, v_sc, o[h][4] * exp_old);
            o[h][5] = fmaf(fv5, v_sc, o[h][5] * exp_old);
            o[h][6] = fmaf(fv6, v_sc, o[h][6] * exp_old);
            o[h][7] = fmaf(fv7, v_sc, o[h][7] * exp_old);
            l_sum[h] = l_sum[h] * exp_old + exp_cur;
            m_max[h] = new_max;
        }
    }

    // Reuse ONE 8 KB shared-memory slab sequentially across the 4 Q-heads (only 4 tiny merges total!)
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][256];
    const float* q_full = q_full_all + static_cast<size_t>(step) * h_q * 2u * head_dim;

#pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
        if (lane == 0u) {
            s_m[wid] = m_max[h];
            s_l[wid] = l_sum[h];
        }
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) s_o[wid][d0 + j] = o[h][j];
        __syncthreads();

        float g_max = -FLT_MAX;
#pragma unroll
        for (int w = 0; w < 8; ++w) g_max = fmaxf(g_max, s_m[w]);
        float g_l = 0.0f;
        float g_o = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) {
                const float scale_w = exp2f(s_m[w] - g_max);
                g_l += s_l[w] * scale_w;
                g_o += s_o[w][tid] * scale_w;
            }
        }
        const float attn_d = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
        const uint32_t qh = qh0 + h;
        const float gate_raw = q_full[static_cast<size_t>(qh) * 2u * head_dim + head_dim + tid];
        out_all[(static_cast<size_t>(step) * h_q + qh) * head_dim + tid] = attn_d * sigmoidf(gate_raw);
        if (h < 3u) __syncthreads();
    }
}

// sm_61 score-first variant of qsa_gqa_decode_i8_gated_q4_window_kernel (EXTENSA_QSA_ATT_SF=0 = the original).
// The original spends 5 warp shuffles per (cell, head) on the QK reduction. Here each lane first scores one cell
// for all 4 heads (64-dim int8 groups with __dp4a: exact, then the original's float combine), the scores go
// through shared memory, and the online softmax / V accumulation runs exactly as before (same per-warp cell
// order, same expressions), so the output is bit-identical.
__global__ void __launch_bounds__(256, 2)
qsa_gqa_i8_gated_q4_window_sf_sm61_kernel(const float* __restrict__ q_all,
                                         const int8_t* __restrict__ k_cache,
                                         const uint16_t* __restrict__ k_scales,
                                         const int8_t* __restrict__ v_cache,
                                         const uint16_t* __restrict__ v_scales,
                                         const float* __restrict__ q_full_all,
                                         float* __restrict__ out_all,
                                         int32_t base_pos,
                                         uint32_t h_q,
                                         uint32_t h_kv,
                                         uint32_t head_dim,
                                         const int32_t* __restrict__ selected_cells_batch,
                                         int32_t budget,
                                         QsaKvView kv,
                                         uint32_t branch_split,
                                         TreeSpecDesc tree) {
    const uint32_t qh0 = blockIdx.x * 4u;
    const uint32_t step = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t d0 = lane * 8u;
    const uint32_t grp = d0 >> 6;
    const uint32_t kh = qh0 / (h_q / h_kv);
    const float q_scale = rsqrtf(static_cast<float>(head_dim)) * 1.4426950408889634f;
    const int32_t seq_len = qsa_tree_seq_len(base_pos, step, branch_split, tree);
    const bool use_sparse = (selected_cells_batch != nullptr && budget > 0 && seq_len > budget);
    const int32_t* sel =
        use_sparse ? (selected_cells_batch + static_cast<size_t>(step) * static_cast<uint32_t>(budget)) : nullptr;
    const int32_t total_tail = qsa_tree_total_tail(base_pos, step, branch_split, tree);
    const int32_t n_cells = use_sparse ? (((budget - total_tail) & ~3) + total_tail) : seq_len;

    // Load 4 Q-heads into registers (32 floats) and pre-scale by log2(e)/sqrt(d) ONCE!
    float4 q0[4], q1[4];
#pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
        const float* qp = q_all + (static_cast<size_t>(step) * h_q + (qh0 + h)) * head_dim + d0;
        float4 a = *reinterpret_cast<const float4*>(qp);
        float4 b = *reinterpret_cast<const float4*>(qp + 4u);
        a.x *= q_scale; a.y *= q_scale; a.z *= q_scale; a.w *= q_scale;
        b.x *= q_scale; b.y *= q_scale; b.z *= q_scale; b.w *= q_scale;
        q0[h] = a;
        q1[h] = b;
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610 || __CUDA_ARCH__ == 750)
    // sm_61: quantize each Q-head per 64-dim group (8 lanes = exactly one K scale group) so the
    // Q*K dot becomes 2 __dp4a per (cell, head) instead of 8 FP32 fmaf + full-warp reduce.
    int32_t q_i8_0[4], q_i8_1[4];
    float q_sc[4];
#pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
        float am = fmaxf(fmaxf(fabsf(q0[h].x), fabsf(q0[h].y)),
                         fmaxf(fabsf(q0[h].z), fabsf(q0[h].w)));
        am = fmaxf(am, fmaxf(fabsf(q1[h].x), fabsf(q1[h].y)));
        am = fmaxf(am, fmaxf(fabsf(q1[h].z), fabsf(q1[h].w)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        const bool nz = (am > 1e-30f);
        const float inv = nz ? (127.0f / am) : 0.0f;
        q_i8_0[h] = pack_i8x4_f32(q0[h].x, q0[h].y, q0[h].z, q0[h].w, inv);
        q_i8_1[h] = pack_i8x4_f32(q1[h].x, q1[h].y, q1[h].z, q1[h].w, inv);
        q_sc[h] = nz ? (am * (1.0f / 127.0f)) : 0.0f;  // q_scale is already folded into the values
    }
#endif

    float m_max[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    float l_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o[4][8];
#pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) o[h][j] = 0.0f;
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 610
    // Score-first: Q as int8 words + per-(head, group) scales in shared memory (all warps computed the same values).
    __shared__ __align__(16) int32_t s_qw[4][64];
    __shared__ __align__(16) float s_qs[4][4];
    __shared__ __align__(16) float s_sc[8][32][4];
    __shared__ const int8_t* s_vrow[8][32];
    __shared__ const uint16_t* s_vsp[8][32];
    if (wid == 0u) {
#pragma unroll
        for (uint32_t h = 0u; h < 4u; ++h) {
            s_qw[h][lane * 2u] = q_i8_0[h];
            s_qw[h][lane * 2u + 1u] = q_i8_1[h];
            if ((lane & 7u) == 0u) s_qs[h][grp] = q_sc[h];
        }
    }
    __syncthreads();

    for (int32_t c0 = 0; c0 < n_cells; c0 += 256) {
        // Phase 1: lane j scores cell c0 + wid + 8 j for all 4 heads (the cell this warp visits j-th in the
        // chunk). Per 64-dim group the int dot is exact; score = (s0 + s1) + (s2 + s3) with
        // s_g = float(d_g) * (q_sc_g * k_sc_g) (__fmul_rn: no FMA contraction into the sums, which the
        // original's shuffles prevent): the value every lane held after the xor-8/xor-16 shuffles.
        {
            const int32_t idx = c0 + static_cast<int32_t>(wid + 8u * lane);
            float4 scv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const int8_t* vrow = nullptr;
            const uint16_t* vsp = nullptr;
            if (idx < n_cells) {
                const int32_t t = (sel != nullptr) ? sel[idx] : qsa_tree_dense_slot(base_pos, step, idx, branch_split, tree);
                const int8_t* k_row_ptr;
                const uint16_t* ks_ptr;
                const int8_t* v_row_ptr;
                const uint16_t* vs_ptr;
                if (kv.pages != nullptr) {
                    const uint32_t ut = static_cast<uint32_t>(t);
                    const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
                    const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kh;
                    k_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kKDataOff) + row_idx * head_dim;
                    ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kKScaleOff) + row_idx * 4u;
                    v_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kVDataOff) + row_idx * head_dim;
                    vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kVScaleOff) + row_idx * 4u;
                } else {
                    const size_t row_idx = static_cast<size_t>(t) * h_kv + kh;
                    k_row_ptr = k_cache + row_idx * head_dim;
                    ks_ptr = k_scales + row_idx * 4u;
                    v_row_ptr = v_cache + row_idx * head_dim;
                    vs_ptr = v_scales + row_idx * 4u;
                }
                int32_t dg[4][4];
#pragma unroll
                for (uint32_t h = 0u; h < 4u; ++h) {
#pragma unroll
                    for (uint32_t g = 0u; g < 4u; ++g) dg[h][g] = 0;
                }
                const int4* kr4 = reinterpret_cast<const int4*>(k_row_ptr);
#pragma unroll
                for (uint32_t c = 0u; c < 16u; ++c) {
                    const int4 kw = __ldg(kr4 + c);
#pragma unroll
                    for (uint32_t h = 0u; h < 4u; ++h) {
                        const int4 qw = *reinterpret_cast<const int4*>(&s_qw[h][c * 4u]);
                        int32_t d = dg[h][c >> 2];
                        d = __dp4a(qw.x, kw.x, d);
                        d = __dp4a(qw.y, kw.y, d);
                        d = __dp4a(qw.z, kw.z, d);
                        d = __dp4a(qw.w, kw.w, d);
                        dg[h][c >> 2] = d;
                    }
                }
                const uint2 ksw = *reinterpret_cast<const uint2*>(ks_ptr);
                const float ks0 = f16_to_f32(static_cast<uint16_t>(ksw.x & 0xFFFFu));
                const float ks1 = f16_to_f32(static_cast<uint16_t>(ksw.x >> 16));
                const float ks2 = f16_to_f32(static_cast<uint16_t>(ksw.y & 0xFFFFu));
                const float ks3 = f16_to_f32(static_cast<uint16_t>(ksw.y >> 16));
                float sc[4];
#pragma unroll
                for (uint32_t h = 0u; h < 4u; ++h) {
                    const float s0 = __fmul_rn(static_cast<float>(dg[h][0]), s_qs[h][0] * ks0);
                    const float s1 = __fmul_rn(static_cast<float>(dg[h][1]), s_qs[h][1] * ks1);
                    const float s2 = __fmul_rn(static_cast<float>(dg[h][2]), s_qs[h][2] * ks2);
                    const float s3 = __fmul_rn(static_cast<float>(dg[h][3]), s_qs[h][3] * ks3);
                    sc[h] = (s0 + s1) + (s2 + s3);
                }
                scv = make_float4(sc[0], sc[1], sc[2], sc[3]);
                vrow = v_row_ptr;
                vsp = vs_ptr;
            }
            *reinterpret_cast<float4*>(&s_sc[wid][lane][0]) = scv;
            s_vrow[wid][lane] = vrow;
            s_vsp[wid][lane] = vsp;
            __syncwarp();
        }
        // Phase 2: the unchanged online softmax + V accumulation, same cell order per warp.
        const int32_t n_here = min(32, (n_cells - c0 - static_cast<int32_t>(wid) + 7) >> 3);
        // V of the next cell is loaded while this one is accumulated (pointers from phase 1).
        int2 vb_nx = make_int2(0, 0);
        uint16_t vs_nx = 0u;
        if (n_here > 0) {
            vb_nx = *reinterpret_cast<const int2*>(s_vrow[wid][0] + d0);
            vs_nx = s_vsp[wid][0][grp];
        }
        for (int32_t j = 0; j < n_here; ++j) {
            const int2 vb = vb_nx;
            const float v_sc_base = f16_to_f32(vs_nx);
            if (j + 1 < n_here) {
                vb_nx = *reinterpret_cast<const int2*>(s_vrow[wid][j + 1] + d0);
                vs_nx = s_vsp[wid][j + 1][grp];
            }
            const float fv0 = static_cast<float>(static_cast<int8_t>(vb.x & 0xFF));
            const float fv1 = static_cast<float>(static_cast<int8_t>((vb.x >> 8) & 0xFF));
            const float fv2 = static_cast<float>(static_cast<int8_t>((vb.x >> 16) & 0xFF));
            const float fv3 = static_cast<float>(static_cast<int8_t>((vb.x >> 24) & 0xFF));
            const float fv4 = static_cast<float>(static_cast<int8_t>(vb.y & 0xFF));
            const float fv5 = static_cast<float>(static_cast<int8_t>((vb.y >> 8) & 0xFF));
            const float fv6 = static_cast<float>(static_cast<int8_t>((vb.y >> 16) & 0xFF));
            const float fv7 = static_cast<float>(static_cast<int8_t>((vb.y >> 24) & 0xFF));
            const float4 scv = *reinterpret_cast<const float4*>(&s_sc[wid][j][0]);
            const float sc4[4] = {scv.x, scv.y, scv.z, scv.w};
#pragma unroll
            for (uint32_t h = 0u; h < 4u; ++h) {
                const float score = sc4[h];
                const float new_max = fmaxf(m_max[h], score);
                const float exp_old = (m_max[h] == -FLT_MAX) ? 0.0f : exp2f(m_max[h] - new_max);
                const float exp_cur = exp2f(score - new_max);
                const float v_sc = v_sc_base * exp_cur;
                o[h][0] = fmaf(fv0, v_sc, o[h][0] * exp_old);
                o[h][1] = fmaf(fv1, v_sc, o[h][1] * exp_old);
                o[h][2] = fmaf(fv2, v_sc, o[h][2] * exp_old);
                o[h][3] = fmaf(fv3, v_sc, o[h][3] * exp_old);
                o[h][4] = fmaf(fv4, v_sc, o[h][4] * exp_old);
                o[h][5] = fmaf(fv5, v_sc, o[h][5] * exp_old);
                o[h][6] = fmaf(fv6, v_sc, o[h][6] * exp_old);
                o[h][7] = fmaf(fv7, v_sc, o[h][7] * exp_old);
                l_sum[h] = l_sum[h] * exp_old + exp_cur;
                m_max[h] = new_max;
            }
        }
        __syncwarp();
    }
#endif

    // Reuse ONE 8 KB shared-memory slab sequentially across the 4 Q-heads (only 4 tiny merges total!)
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][256];
    const float* q_full = q_full_all + static_cast<size_t>(step) * h_q * 2u * head_dim;

#pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
        if (lane == 0u) {
            s_m[wid] = m_max[h];
            s_l[wid] = l_sum[h];
        }
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) s_o[wid][d0 + j] = o[h][j];
        __syncthreads();

        float g_max = -FLT_MAX;
#pragma unroll
        for (int w = 0; w < 8; ++w) g_max = fmaxf(g_max, s_m[w]);
        float g_l = 0.0f;
        float g_o = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) {
                const float scale_w = exp2f(s_m[w] - g_max);
                g_l += s_l[w] * scale_w;
                g_o += s_o[w][tid] * scale_w;
            }
        }
        const float attn_d = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
        const uint32_t qh = qh0 + h;
        const float gate_raw = q_full[static_cast<size_t>(qh) * 2u * head_dim + head_dim + tid];
        out_all[(static_cast<size_t>(step) * h_q + qh) * head_dim + tid] = attn_d * sigmoidf(gate_raw);
        if (h < 3u) __syncthreads();
    }
}

// Stage 3B: Split-KV=2 4-Head-Per-Warp QSA Attention (Grid (h_q/4, batch, 2) = 40..64 CTAs on 26 SMs!).
// Eliminates SM under-fill at batch=4..6 and wave tail at batch=7..8, writing 258-float partials per (step, qh, split).
__global__ void __launch_bounds__(256, 2)
qsa_gqa_decode_i8_gated_q4_split2_kernel(const float* __restrict__ q_all,
                                         const int8_t* __restrict__ k_cache,
                                         const uint16_t* __restrict__ k_scales,
                                         const int8_t* __restrict__ v_cache,
                                         const uint16_t* __restrict__ v_scales,
                                         float* __restrict__ split_scratch,
                                         int32_t base_pos,
                                         uint32_t h_q,
                                         uint32_t h_kv,
                                         uint32_t head_dim,
                                         const int32_t* __restrict__ selected_cells_batch,
                                         int32_t budget,
                                         QsaKvView kv,
                                         uint32_t branch_split,
                                         TreeSpecDesc tree) {
    const uint32_t qh0 = blockIdx.x * 4u;
    const uint32_t step = blockIdx.y;
    const uint32_t split = blockIdx.z;  // 0 or 1
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t d0 = lane * 8u;
    const uint32_t grp = d0 >> 6;
    const uint32_t kh = qh0 / (h_q / h_kv);
    const float q_scale = rsqrtf(static_cast<float>(head_dim)) * 1.4426950408889634f;
    const int32_t seq_len = qsa_tree_seq_len(base_pos, step, branch_split, tree);
    const bool use_sparse = (selected_cells_batch != nullptr && budget > 0 && seq_len > budget);
    const int32_t* sel =
        use_sparse ? (selected_cells_batch + static_cast<size_t>(step) * static_cast<uint32_t>(budget)) : nullptr;
    const int32_t total_tail = qsa_tree_total_tail(base_pos, step, branch_split, tree);
    const int32_t n_cells = use_sparse ? (((budget - total_tail) & ~3) + total_tail) : seq_len;

    float4 q0[4], q1[4];
#pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
        const float* qp = q_all + (static_cast<size_t>(step) * h_q + (qh0 + h)) * head_dim + d0;
        float4 a = *reinterpret_cast<const float4*>(qp);
        float4 b = *reinterpret_cast<const float4*>(qp + 4u);
        a.x *= q_scale; a.y *= q_scale; a.z *= q_scale; a.w *= q_scale;
        b.x *= q_scale; b.y *= q_scale; b.z *= q_scale; b.w *= q_scale;
        q0[h] = a;
        q1[h] = b;
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610 || __CUDA_ARCH__ == 750)
    // sm_61: quantize each Q-head per 64-dim group (8 lanes = exactly one K scale group) so the
    // Q*K dot becomes 2 __dp4a per (cell, head) instead of 8 FP32 fmaf + full-warp reduce.
    int32_t q_i8_0[4], q_i8_1[4];
    float q_sc[4];
#pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
        float am = fmaxf(fmaxf(fabsf(q0[h].x), fabsf(q0[h].y)),
                         fmaxf(fabsf(q0[h].z), fabsf(q0[h].w)));
        am = fmaxf(am, fmaxf(fabsf(q1[h].x), fabsf(q1[h].y)));
        am = fmaxf(am, fmaxf(fabsf(q1[h].z), fabsf(q1[h].w)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        const bool nz = (am > 1e-30f);
        const float inv = nz ? (127.0f / am) : 0.0f;
        q_i8_0[h] = pack_i8x4_f32(q0[h].x, q0[h].y, q0[h].z, q0[h].w, inv);
        q_i8_1[h] = pack_i8x4_f32(q1[h].x, q1[h].y, q1[h].z, q1[h].w, inv);
        q_sc[h] = nz ? (am * (1.0f / 127.0f)) : 0.0f;  // q_scale is already folded into the values
    }
#endif

    float m_max[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    float l_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o[4][8];
#pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) o[h][j] = 0.0f;
    }

    for (int32_t idx = static_cast<int32_t>(split * 8u + wid); idx < n_cells; idx += 16) {
        const int32_t t = (sel != nullptr) ? sel[idx] : qsa_tree_dense_slot(base_pos, step, idx, branch_split, tree);
        const int8_t* k_row_ptr;
        const uint16_t* ks_ptr;
        const int8_t* v_row_ptr;
        const uint16_t* vs_ptr;
        if (kv.pages != nullptr) {
            const uint32_t ut = static_cast<uint32_t>(t);
            const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
            const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kh;
            k_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kKDataOff) + row_idx * head_dim;
            ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kKScaleOff) + row_idx * 4u;
            v_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kVDataOff) + row_idx * head_dim;
            vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kVScaleOff) + row_idx * 4u;
        } else {
            const size_t row_idx = static_cast<size_t>(t) * h_kv + kh;
            k_row_ptr = k_cache + row_idx * head_dim;
            ks_ptr = k_scales + row_idx * 4u;
            v_row_ptr = v_cache + row_idx * head_dim;
            vs_ptr = v_scales + row_idx * 4u;
        }

        const float k_sc = f16_to_f32(ks_ptr[grp]);
        const int2 kb = *reinterpret_cast<const int2*>(k_row_ptr + d0);
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ != 610 && __CUDA_ARCH__ != 750)
        const float fk0 = static_cast<float>(static_cast<int8_t>(kb.x & 0xFF));
        const float fk1 = static_cast<float>(static_cast<int8_t>((kb.x >> 8) & 0xFF));
        const float fk2 = static_cast<float>(static_cast<int8_t>((kb.x >> 16) & 0xFF));
        const float fk3 = static_cast<float>(static_cast<int8_t>((kb.x >> 24) & 0xFF));
        const float fk4 = static_cast<float>(static_cast<int8_t>(kb.y & 0xFF));
        const float fk5 = static_cast<float>(static_cast<int8_t>((kb.y >> 8) & 0xFF));
        const float fk6 = static_cast<float>(static_cast<int8_t>((kb.y >> 16) & 0xFF));
        const float fk7 = static_cast<float>(static_cast<int8_t>((kb.y >> 24) & 0xFF));
#endif

        const float v_sc_base = f16_to_f32(vs_ptr[grp]);
        const int2 vb = *reinterpret_cast<const int2*>(v_row_ptr + d0);
        const float fv0 = static_cast<float>(static_cast<int8_t>(vb.x & 0xFF));
        const float fv1 = static_cast<float>(static_cast<int8_t>((vb.x >> 8) & 0xFF));
        const float fv2 = static_cast<float>(static_cast<int8_t>((vb.x >> 16) & 0xFF));
        const float fv3 = static_cast<float>(static_cast<int8_t>((vb.x >> 24) & 0xFF));
        const float fv4 = static_cast<float>(static_cast<int8_t>(vb.y & 0xFF));
        const float fv5 = static_cast<float>(static_cast<int8_t>((vb.y >> 8) & 0xFF));
        const float fv6 = static_cast<float>(static_cast<int8_t>((vb.y >> 16) & 0xFF));
        const float fv7 = static_cast<float>(static_cast<int8_t>((vb.y >> 24) & 0xFF));

#pragma unroll
        for (uint32_t h = 0u; h < 4u; ++h) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610 || __CUDA_ARCH__ == 750)
            // sm_61: int8 Q x int8 K via 2 __dp4a + 8-lane group reduce; the 4 per-group partials
            // merge with 2 more shuffles (equivalent to the FP32 warp_sum below).
            int32_t d = __dp4a(q_i8_0[h], kb.x, 0);
            d = __dp4a(q_i8_1[h], kb.y, d);
            d += __shfl_xor_sync(0xffffffffu, d, 4);
            d += __shfl_xor_sync(0xffffffffu, d, 2);
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            float score = static_cast<float>(d) * (q_sc[h] * k_sc);
            score += __shfl_xor_sync(0xffffffffu, score, 8);
            score += __shfl_xor_sync(0xffffffffu, score, 16);
#else
            float dot = 0.0f;
            dot = fmaf(q0[h].x, fk0, dot);
            dot = fmaf(q0[h].y, fk1, dot);
            dot = fmaf(q0[h].z, fk2, dot);
            dot = fmaf(q0[h].w, fk3, dot);
            dot = fmaf(q1[h].x, fk4, dot);
            dot = fmaf(q1[h].y, fk5, dot);
            dot = fmaf(q1[h].z, fk6, dot);
            dot = fmaf(q1[h].w, fk7, dot);
            const float score = warp_sum(dot * k_sc);
#endif
            const float new_max = fmaxf(m_max[h], score);
            const float exp_old = (m_max[h] == -FLT_MAX) ? 0.0f : exp2f(m_max[h] - new_max);
            const float exp_cur = exp2f(score - new_max);
            const float v_sc = v_sc_base * exp_cur;
            o[h][0] = fmaf(fv0, v_sc, o[h][0] * exp_old);
            o[h][1] = fmaf(fv1, v_sc, o[h][1] * exp_old);
            o[h][2] = fmaf(fv2, v_sc, o[h][2] * exp_old);
            o[h][3] = fmaf(fv3, v_sc, o[h][3] * exp_old);
            o[h][4] = fmaf(fv4, v_sc, o[h][4] * exp_old);
            o[h][5] = fmaf(fv5, v_sc, o[h][5] * exp_old);
            o[h][6] = fmaf(fv6, v_sc, o[h][6] * exp_old);
            o[h][7] = fmaf(fv7, v_sc, o[h][7] * exp_old);
            l_sum[h] = l_sum[h] * exp_old + exp_cur;
            m_max[h] = new_max;
        }
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][256];

#pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
        if (lane == 0u) {
            s_m[wid] = m_max[h];
            s_l[wid] = l_sum[h];
        }
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) s_o[wid][d0 + j] = o[h][j];
        __syncthreads();

        float g_max = -FLT_MAX;
#pragma unroll
        for (int w = 0; w < 8; ++w) g_max = fmaxf(g_max, s_m[w]);
        float g_l = 0.0f;
        float g_o = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) {
                const float scale_w = exp2f(s_m[w] - g_max);
                g_l += s_l[w] * scale_w;
                g_o += s_o[w][tid] * scale_w;
            }
        }
        const uint32_t qh = qh0 + h;
        float* sp = split_scratch + ((static_cast<size_t>(step) * h_q + qh) * 2u + split) * 258u;
        if (tid == 0u) {
            sp[0] = g_max;
            sp[1] = g_l;
        }
        sp[2u + tid] = g_o;
        if (h < 3u) __syncthreads();
    }
}

__global__ void qsa_gqa_decode_i8_gated_merge2_kernel(const float* __restrict__ split_scratch,
                                                      const float* __restrict__ q_full_all,
                                                      float* __restrict__ out_all,
                                                      uint32_t h_q,
                                                      uint32_t head_dim) {
    const uint32_t qh = blockIdx.x;
    const uint32_t step = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const float* s0 = split_scratch + ((static_cast<size_t>(step) * h_q + qh) * 2u + 0u) * 258u;
    const float* s1 = s0 + 258u;
    const float m0 = s0[0], l0 = s0[1];
    const float m1 = s1[0], l1 = s1[1];
    const float g_max = fmaxf(m0, m1);
    const float w0 = (l0 > 0.0f) ? exp2f(m0 - g_max) : 0.0f;
    const float w1 = (l1 > 0.0f) ? exp2f(m1 - g_max) : 0.0f;
    const float g_l = l0 * w0 + l1 * w1;
    const float g_o = s0[2u + tid] * w0 + s1[2u + tid] * w1;
    const float attn_d = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
    const float* q_full = q_full_all + static_cast<size_t>(step) * h_q * 2u * head_dim;
    const float gate_raw = q_full[static_cast<size_t>(qh) * 2u * head_dim + head_dim + tid];
    out_all[(static_cast<size_t>(step) * h_q + qh) * head_dim + tid] = attn_d * sigmoidf(gate_raw);
}

// sm_61 variant of qsa_gqa_decode_i8_gated_q4_split2_kernel for the verify window (EXTENSA_QSA_ATT_S2X=0 restores
// the original). Each warp still walks its cells i0, i0 + 16, ... in the original order with the same per-cell
// arithmetic and online-softmax update, and the warps and splits merge in the same order, so the partials are
// bit-identical. A CTA of the original spends ~1 us per cell on one dependent chain (index -> page -> K/V loads,
// then 5 shuffles per head), so it takes ~120 us at 2,048 cells whatever the batch. Here a warp takes its cells
// two at a time: the 8 int32 dot partials of a lane (2 cells x 4 heads) are reduced over the lane's 8-lane group
// in one transposed butterfly (7 shuffles; integer adds are exact in any order), so each lane holds one (cell,
// head) group sum, the FP32 cross-group adds (xor 8, then xor 16) run once for all 8, and 8 broadcasts hand the
// scores back (float add is commutative, so every group's sum has the same bits). The next pair's loads are
// issued before the current pair's softmax. 102 registers -> 2 CTAs/SM, so the host uses it only when the grid
// fits one wave at 2 CTAs/SM or does not fit one wave of the original's 3.
__global__ void __launch_bounds__(256, 2)
qsa_gqa_decode_i8_gated_q4_split2_x_sm61_kernel(const float* __restrict__ q_all,
                                                const int8_t* __restrict__ k_cache,
                                                const uint16_t* __restrict__ k_scales,
                                                const int8_t* __restrict__ v_cache,
                                                const uint16_t* __restrict__ v_scales,
                                                float* __restrict__ split_scratch,
                                                int32_t base_pos,
                                                uint32_t h_q,
                                                uint32_t h_kv,
                                                uint32_t head_dim,
                                                const int32_t* __restrict__ selected_cells_batch,
                                                int32_t budget,
                                                QsaKvView kv,
                                                uint32_t branch_split,
                                                TreeSpecDesc tree) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610)
    constexpr uint32_t NH = 4u;
    const uint32_t qh0 = blockIdx.x * NH;
    const uint32_t step = blockIdx.y;
    const uint32_t split = blockIdx.z;  // 0 or 1
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t d0 = lane * 8u;
    const uint32_t grp = d0 >> 6;
    const uint32_t kh = qh0 / (h_q / h_kv);
    const float q_scale = rsqrtf(static_cast<float>(head_dim)) * 1.4426950408889634f;
    const int32_t seq_len = qsa_tree_seq_len(base_pos, step, branch_split, tree);
    const bool use_sparse = (selected_cells_batch != nullptr && budget > 0 && seq_len > budget);
    const int32_t* sel =
        use_sparse ? (selected_cells_batch + static_cast<size_t>(step) * static_cast<uint32_t>(budget)) : nullptr;
    const int32_t total_tail = qsa_tree_total_tail(base_pos, step, branch_split, tree);
    const int32_t n_cells = use_sparse ? (((budget - total_tail) & ~3) + total_tail) : seq_len;

    int32_t q_i8_0[NH], q_i8_1[NH];
    float q_sc[NH];
#pragma unroll
    for (uint32_t h = 0u; h < NH; ++h) {
        const float* qp = q_all + (static_cast<size_t>(step) * h_q + (qh0 + h)) * head_dim + d0;
        float4 a = *reinterpret_cast<const float4*>(qp);
        float4 b = *reinterpret_cast<const float4*>(qp + 4u);
        a.x *= q_scale; a.y *= q_scale; a.z *= q_scale; a.w *= q_scale;
        b.x *= q_scale; b.y *= q_scale; b.z *= q_scale; b.w *= q_scale;
        float am = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
        am = fmaxf(am, fmaxf(fabsf(b.x), fabsf(b.y)));
        am = fmaxf(am, fmaxf(fabsf(b.z), fabsf(b.w)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        const bool nz = (am > 1e-30f);
        const float inv = nz ? (127.0f / am) : 0.0f;
        q_i8_0[h] = pack_i8x4_f32(a.x, a.y, a.z, a.w, inv);
        q_i8_1[h] = pack_i8x4_f32(b.x, b.y, b.z, b.w, inv);
        q_sc[h] = nz ? (am * (1.0f / 127.0f)) : 0.0f;
    }
    // After the transposed int reduce of 2 cells x 4 heads, lane holds cell (lane >> 2) & 1, head lane & 3.
    const bool up4 = (lane & 4u) != 0u;
    const bool up2 = (lane & 2u) != 0u;
    const bool up1 = (lane & 1u) != 0u;
    const uint32_t hsel = lane & 3u;
    const float q_sc_mine = (hsel == 0u) ? q_sc[0] : (hsel == 1u) ? q_sc[1] : (hsel == 2u) ? q_sc[2] : q_sc[3];

    float m_max[NH], l_sum[NH];
    float o[NH][8];
#pragma unroll
    for (uint32_t h = 0u; h < NH; ++h) {
        m_max[h] = -FLT_MAX;
        l_sum[h] = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) o[h][j] = 0.0f;
    }

    // Paged K/V addressing in 32-bit offsets from the layer's page base (head_dim is 256 on this path).
    const bool paged = (kv.pages != nullptr);
    const uint64_t layer_off = static_cast<uint64_t>(kv.layer_idx) * kv.layer_stride();
    const uint32_t kv_lane_off = kh * 256u + d0;
    const uint32_t sc_lane_off = (kh * 4u + grp) * 2u;
    auto cell_t = [&](int32_t i) -> int32_t {
        return (sel != nullptr) ? __ldg(sel + i) : qsa_tree_dense_slot(base_pos, step, i, branch_split, tree);
    };
    auto cell_pg = [&](int32_t t) -> const uint8_t* {
        return paged ? (reinterpret_cast<const uint8_t*>(__ldg(reinterpret_cast<const unsigned long long*>(kv.pages) +
                                                                  (static_cast<uint32_t>(t) >> QsaKvView::kPageShift))) +
                         layer_off)
                      : nullptr;
    };
    auto cell_load = [&](int32_t t, const uint8_t* pg, int2& kb, int2& vb, uint16_t& ksr, uint16_t& vsr) {
        if (paged) {
            const uint32_t r = __umul24(static_cast<uint32_t>(t) & QsaKvView::kPageMask, h_kv);
            const uint8_t* kvp = pg + ((r << 8) + kv_lane_off);
            const uint8_t* scp = pg + ((r << 3) + sc_lane_off);
            kb = __ldg(reinterpret_cast<const int2*>(kvp + QsaKvView::kKDataOff));
            vb = __ldg(reinterpret_cast<const int2*>(kvp + QsaKvView::kVDataOff));
            ksr = __ldg(reinterpret_cast<const unsigned short*>(scp + QsaKvView::kKScaleOff));
            vsr = __ldg(reinterpret_cast<const unsigned short*>(scp + QsaKvView::kVScaleOff));
        } else {
            const size_t row_idx = static_cast<size_t>(t) * h_kv + kh;
            kb = *reinterpret_cast<const int2*>(k_cache + row_idx * head_dim + d0);
            vb = *reinterpret_cast<const int2*>(v_cache + row_idx * head_dim + d0);
            ksr = k_scales[row_idx * 4u + grp];
            vsr = v_scales[row_idx * 4u + grp];
        }
    };
    auto softmax = [&](const float (&score)[4], const int2 vb, const float v_sc_base) {
        const float fv0 = static_cast<float>(static_cast<int8_t>(vb.x & 0xFF));
        const float fv1 = static_cast<float>(static_cast<int8_t>((vb.x >> 8) & 0xFF));
        const float fv2 = static_cast<float>(static_cast<int8_t>((vb.x >> 16) & 0xFF));
        const float fv3 = static_cast<float>(static_cast<int8_t>((vb.x >> 24) & 0xFF));
        const float fv4 = static_cast<float>(static_cast<int8_t>(vb.y & 0xFF));
        const float fv5 = static_cast<float>(static_cast<int8_t>((vb.y >> 8) & 0xFF));
        const float fv6 = static_cast<float>(static_cast<int8_t>((vb.y >> 16) & 0xFF));
        const float fv7 = static_cast<float>(static_cast<int8_t>((vb.y >> 24) & 0xFF));
#pragma unroll
        for (uint32_t h = 0u; h < NH; ++h) {
            const float new_max = fmaxf(m_max[h], score[h]);
            const float exp_old = (m_max[h] == -FLT_MAX) ? 0.0f : exp2f(m_max[h] - new_max);
            const float exp_cur = exp2f(score[h] - new_max);
            const float v_sc = v_sc_base * exp_cur;
            o[h][0] = fmaf(fv0, v_sc, o[h][0] * exp_old);
            o[h][1] = fmaf(fv1, v_sc, o[h][1] * exp_old);
            o[h][2] = fmaf(fv2, v_sc, o[h][2] * exp_old);
            o[h][3] = fmaf(fv3, v_sc, o[h][3] * exp_old);
            o[h][4] = fmaf(fv4, v_sc, o[h][4] * exp_old);
            o[h][5] = fmaf(fv5, v_sc, o[h][5] * exp_old);
            o[h][6] = fmaf(fv6, v_sc, o[h][6] * exp_old);
            o[h][7] = fmaf(fv7, v_sc, o[h][7] * exp_old);
            l_sum[h] = l_sum[h] * exp_old + exp_cur;
            m_max[h] = new_max;
        }
    };
    // Scores of 2 cells x 4 heads: the 8 int32 partials of a lane are reduced over its 8-lane group in one
    // transposed butterfly (xor 4: 4 shuffles, xor 2: 2, xor 1: 1), so lane (cell c, head h) holds that group sum.
    auto scores2 = [&](const int2 kb0, const int2 kb1, const uint16_t ks0, const uint16_t ks1,
                       float (&sc0)[4], float (&sc1)[4]) {
        int32_t keep[4];
#pragma unroll
        for (uint32_t h = 0u; h < 4u; ++h) {
            const int32_t d0v = __dp4a(q_i8_1[h], kb0.y, __dp4a(q_i8_0[h], kb0.x, 0));
            const int32_t d1v = __dp4a(q_i8_1[h], kb1.y, __dp4a(q_i8_0[h], kb1.x, 0));
            keep[h] = up4 ? d1v : d0v;
            const int32_t snd = up4 ? d0v : d1v;
            keep[h] += __shfl_xor_sync(0xffffffffu, snd, 4);
        }
        int32_t k2a = up2 ? keep[2] : keep[0];
        int32_t k2b = up2 ? keep[3] : keep[1];
        const int32_t s2a = up2 ? keep[0] : keep[2];
        const int32_t s2b = up2 ? keep[1] : keep[3];
        k2a += __shfl_xor_sync(0xffffffffu, s2a, 2);
        k2b += __shfl_xor_sync(0xffffffffu, s2b, 2);
        int32_t dk = up1 ? k2b : k2a;
        const int32_t s3 = up1 ? k2a : k2b;
        dk += __shfl_xor_sync(0xffffffffu, s3, 1);
        const float k_sc = f16_to_f32(up4 ? ks1 : ks0);
        float sc = static_cast<float>(dk) * (q_sc_mine * k_sc);
        sc += __shfl_xor_sync(0xffffffffu, sc, 8);
        sc += __shfl_xor_sync(0xffffffffu, sc, 16);
#pragma unroll
        for (uint32_t h = 0u; h < 4u; ++h) {
            sc0[h] = __shfl_sync(0xffffffffu, sc, static_cast<int>(h));
            sc1[h] = __shfl_sync(0xffffffffu, sc, static_cast<int>(4u + h));
        }
    };

    // Cells of this warp: i0 + 16 m, taken two at a time (pair p = cells 2p, 2p + 1). Register buffers hold the
    // current pair's K/V; the next pair's K loads are issued once the current scores are done, and each V load right
    // after that cell's softmax; tA holds the next pair's cell indices.
    const int32_t i0 = static_cast<int32_t>(split * 8u + wid);
    int2 kb[2], vb[2];
    uint32_t ksv[2];  // K scale (low 16 bits) | V scale (high 16 bits)
    int32_t tA[2];
#pragma unroll
    for (uint32_t j = 0u; j < 2u; ++j) {
        const int32_t c = i0 + 16 * static_cast<int32_t>(j);
        kb[j] = make_int2(0, 0);
        vb[j] = make_int2(0, 0);
        ksv[j] = 0u;
        if (c < n_cells) {
            const int32_t t0 = cell_t(c);
            uint16_t ks, vs;
            cell_load(t0, cell_pg(t0), kb[j], vb[j], ks, vs);
            ksv[j] = static_cast<uint32_t>(ks) | (static_cast<uint32_t>(vs) << 16);
        }
        tA[j] = (c + 32 < n_cells) ? cell_t(c + 32) : 0;
    }

    for (int32_t c = i0; c < n_cells; c += 32) {
        const uint8_t* pg0 = cell_pg(tA[0]);
        const uint8_t* pg1 = cell_pg(tA[1]);
        float sc0[4], sc1[4];
        scores2(kb[0], kb[1], static_cast<uint16_t>(ksv[0] & 0xFFFFu), static_cast<uint16_t>(ksv[1] & 0xFFFFu), sc0, sc1);
        const float vsc0 = f16_to_f32(static_cast<uint16_t>(ksv[0] >> 16));
        const float vsc1 = f16_to_f32(static_cast<uint16_t>(ksv[1] >> 16));
        const int2 vb0 = vb[0];
        const int2 vb1 = vb[1];
#pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j) {
            const int32_t cn = c + 32 + 16 * static_cast<int32_t>(j);
            if (cn < n_cells) {
                uint16_t ks, vs;
                cell_load(tA[j], j == 0u ? pg0 : pg1, kb[j], vb[j], ks, vs);
                ksv[j] = static_cast<uint32_t>(ks) | (static_cast<uint32_t>(vs) << 16);
            }
            tA[j] = (cn + 32 < n_cells) ? cell_t(cn + 32) : 0;
        }
        softmax(sc0, vb0, vsc0);
        if (c + 16 < n_cells) softmax(sc1, vb1, vsc1);
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][256];

#pragma unroll
    for (uint32_t h = 0u; h < NH; ++h) {
        if (lane == 0u) {
            s_m[wid] = m_max[h];
            s_l[wid] = l_sum[h];
        }
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) s_o[wid][d0 + j] = o[h][j];
        __syncthreads();

        float g_max = -FLT_MAX;
#pragma unroll
        for (int w = 0; w < 8; ++w) g_max = fmaxf(g_max, s_m[w]);
        float g_l = 0.0f;
        float g_o = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) {
                const float scale_w = exp2f(s_m[w] - g_max);
                g_l += s_l[w] * scale_w;
                g_o += s_o[w][tid] * scale_w;
            }
        }
        const uint32_t qh = qh0 + h;
        float* sp = split_scratch + ((static_cast<size_t>(step) * h_q + qh) * 2u + split) * 258u;
        if (tid == 0u) {
            sp[0] = g_max;
            sp[1] = g_l;
        }
        sp[2u + tid] = g_o;
        if (h + 1u < NH) __syncthreads();
    }
#endif
}

// Unified Sparse + Dense Split-KV Tensor-Core Attention for Sign-Magnitude Group-32 INT4 KV!
// Unpacks 4 INT4 nibbles -> 4 FP8-E4M3 bytes in 6 instructions via __byte_perm (int4x4_to_fp8x4).
// Phase 5 cleanup:
//   - Unions s_k[32][272] & XOR-swizzled s_vt_u32[4][64][8] + shared s_sc[8][33] (24 KB -> 14.1 KiB SMEM -> 4+ CTAs/SM!)
//   - Zero SMEM bank conflicts on s_k (68 words/row: 68%32==4), s_vt_u32 (t4^grp), and s_sc[8][33]
//   - 4-token __byte_perm register transpose (16 STS.32 vs 64 bank-conflicted STS.U8!)
//   - 4-warp parallel online softmax (2 Q-heads/warp, 0 idle warps, log2(e) exp2f) overlapped with V loads + PDL!
// Grid: dim3(h_kv=2, n_splits<=32, batch), Block: 128 (4 warps x 64 dims/warp = 2 Group-32 scales/warp).
template <bool SingleSplit = false, bool UseQmmaSf = true>
__global__ void __launch_bounds__(128, 4)
qsa_sparse_splitkv_i4_tc_kernel(const float* __restrict__ q_all,
                                const int8_t* __restrict__ k_cache,
                                const uint16_t* __restrict__ k_scales,
                                const int8_t* __restrict__ v_cache,
                                const uint16_t* __restrict__ v_scales,
                                float* __restrict__ split_scratch,
                                int32_t base_pos,
                                uint32_t h_q,
                                uint32_t h_kv,
                                const int32_t* __restrict__ selected_cells_batch,
                                int32_t budget,
                                int32_t n_cells_override,
                                QsaKvView kv,
                                uint32_t branch_split,
                                TreeSpecDesc tree,
                                const int32_t* __restrict__ base_pos_dev = nullptr,
                                const float* __restrict__ q_full_all = nullptr,
                                float* __restrict__ out_all = nullptr) {
    if (base_pos_dev != nullptr) base_pos = *base_pos_dev;
    union QsaI4TcSmem {
        alignas(16) uint8_t s_q_init[8][256];              //  2,048 B
        struct {
            union {
                alignas(16) uint8_t s_k[32][272];          //  8,704 B (68 words/row -> 0 bank conflicts!)
                alignas(16) uint32_t s_vt_u32[4][64][8];   //  8,192 B (XOR-swizzled -> 0 read bank conflicts!)
            } buf;                                         //  8,704 B
            alignas(16) float s_sp[4][8][33];              //  4,224 B
            alignas(16) float s_sc[8][33];                 //  1,056 B (reused for K scales then V scales!)
            alignas(16) int32_t s_tok[32];                 //    128 B (cached cell indices for current tile)
            alignas(16) float s_al[8];                     //     32 B
        } kv;                                              // 14,144 B TOTAL (was 23,968 B!)
        alignas(16) float s_out[8][256];                   //  8,192 B
    };
    static_assert(sizeof(QsaI4TcSmem) <= 15360u, "QsaI4TcSmem must stay <= 15 KiB for >= 4 CTAs/SM");
    __shared__ QsaI4TcSmem sm;
    __shared__ float s_qsc[8];

    const uint32_t kvh = blockIdx.x;
    const uint32_t sp = blockIdx.y;
    const uint32_t n_splits = gridDim.y;
    const uint32_t step = blockIdx.z;
    const uint32_t tid = threadIdx.x;
    const uint32_t d_grp = tid >> 5;   // 0..3 (64 dims each = 2 group-32 scales)
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;    // 0..7 (GQA head)
    const uint32_t t4 = lane & 3u;

    const int32_t seq_len = qsa_tree_seq_len(base_pos, step, branch_split, tree);
    const bool use_sparse = (n_cells_override > 0)
                                ? (selected_cells_batch != nullptr)
                                : (selected_cells_batch != nullptr && budget > 0 && seq_len > budget);
    const int32_t* sel = use_sparse
                             ? ((n_cells_override > 0)
                                    ? selected_cells_batch
                                    : (selected_cells_batch + static_cast<size_t>(step) * static_cast<uint32_t>(budget)))
                             : nullptr;
    const int32_t total_tail = qsa_tree_total_tail(base_pos, step, branch_split, tree);
    const int32_t n_cells =
        (n_cells_override > 0) ? n_cells_override : (use_sparse ? (((budget - total_tail) & ~3) + total_tail) : seq_len);

    const int32_t per_sp = (n_cells + static_cast<int32_t>(n_splits) - 1) / static_cast<int32_t>(n_splits);
    const int32_t idx_lo = static_cast<int32_t>(sp) * per_sp;
    const int32_t idx_hi = (idx_lo < n_cells) ? min(n_cells, idx_lo + per_sp) : idx_lo;
    const int32_t n_toks = idx_hi - idx_lo;

    pdl_wait();

    if (n_toks <= 0) {
        if constexpr (SingleSplit) {
            for (uint32_t h_loc = d_grp; h_loc < 8u; h_loc += 4u) {
                const uint32_t h_abs = kvh * 8u + h_loc;
                float* dst = out_all + (static_cast<size_t>(step) * h_q + h_abs) * 256u;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) dst[j * 32u + lane] = 0.0f;
            }
        } else if (tid < 8u) {
            const uint32_t qh_w = kvh * 8u + tid;
            float* dst = split_scratch + ((static_cast<size_t>(step) * h_q + qh_w) * n_splits + sp) * 258u;
            dst[0] = -FLT_MAX;
            dst[1] = 0.0f;
        }
        pdl_trigger();
        return;
    }

    // 0. Quantize all 8 GQA Q heads for this (step, kvh) to FP8-E4M3 (pre-scaled by log2(e)/sqrt(256) for exp2f!).
    constexpr float kAttnScaleLog2 = 0.0625f * 1.4426950408889634f;
    for (uint32_t h_loc = d_grp; h_loc < 8u; h_loc += 4u) {
        const uint32_t h_abs = kvh * 8u + h_loc;
        const float* qp = q_all + (static_cast<size_t>(step) * h_q + h_abs) * 256u + lane * 8u;
        const float4 q0 = *reinterpret_cast<const float4*>(qp);
        const float4 q1 = *reinterpret_cast<const float4*>(qp + 4u);
        float qm = fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w)));
        qm = fmaxf(qm, fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
        qm = warp_max(qm);
        const float qsc = fmaxf(qm * (1.0f / 448.0f), 1e-12f);
        const float inv = 1.0f / qsc;
        const uint16_t p0 = f32x2_to_fp8x2_u16(q0.x * inv, q0.y * inv);
        const uint16_t p1 = f32x2_to_fp8x2_u16(q0.z * inv, q0.w * inv);
        const uint16_t p2 = f32x2_to_fp8x2_u16(q1.x * inv, q1.y * inv);
        const uint16_t p3 = f32x2_to_fp8x2_u16(q1.z * inv, q1.w * inv);
        *reinterpret_cast<uint2*>(&sm.s_q_init[h_loc][lane * 8u]) =
            make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                       static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
        if (lane == 0u) s_qsc[h_loc] = qsc * kAttnScaleLog2;
    }
    __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t qa[2][2];
#pragma unroll
    for (uint32_t ki = 0u; ki < 2u; ++ki) {
        const uint32_t ko = d_grp * 64u + ki * 32u;
        qa[ki][0] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[grp][ko + t4 * 4u]);
        qa[ki][1] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[grp][ko + 16u + t4 * 4u]);
    }
#else
    uint32_t qa16[4][2];
#pragma unroll
    for (uint32_t ki = 0u; ki < 4u; ++ki) {
        const uint32_t ko = d_grp * 64u + ki * 16u;
        qa16[ki][0] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[grp][ko + t4 * 2u]));
        qa16[ki][1] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[grp][ko + 8u + t4 * 2u]));
    }
#endif
    const float qsc_sm0 = s_qsc[d_grp * 2u + 0u];
    const float qsc_sm1 = s_qsc[d_grp * 2u + 1u];
    __syncthreads();  // sm.s_q_init is dead -> reuse as sm.kv!

    // Each warp owns 2 Q-heads for 4-warp parallel online softmax (0 idle warps!).
    float m_cur[2] = {-1e30f, -1e30f};
    float l_cur[2] = {0.0f, 0.0f};
    float o[8][2];
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        o[dt][0] = 0.0f;
        o[dt][1] = 0.0f;
    }

    const uint32_t d_w4 = lane >> 3;           // 0..3 (64 dims each)
    const uint32_t d_loc0 = (lane & 7u) * 8u;  // 0, 8, ..., 56 (multiple of 8 -> (d_loc0 + j) & 7 == j!)

    // 1. CTA-uniform loop over 32-token KV tiles.
    for (int32_t off = 0; off < n_toks; off += 32) {
        const int32_t n_t = min(32, n_toks - off);
        // Phase A: Load K + K-scales for 8 consecutive tokens/warp (t_base = d_grp * 8 + 0..7) and cache s_tok[32].
        const int32_t t_base = static_cast<int32_t>(d_grp * 8u);
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
            const int32_t t_loc = t_base + k;
            if (t_loc < n_t) {
                const int32_t idx = idx_lo + off + t_loc;
                const int32_t t = (sel != nullptr) ? sel[idx] : qsa_tree_dense_slot(base_pos, step, idx, branch_split, tree);
                if (lane == 0u) sm.kv.s_tok[t_loc] = t;
                const uint8_t* k_row_ptr;
                const uint16_t* ks_ptr;
                if (kv.pages != nullptr) {
                    const uint32_t ut = static_cast<uint32_t>(t);
                    const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
                    const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kvh;
                    k_row_ptr = pg + QsaKvView::kQ4KDataOff + row_idx * 128u;
                    ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4KScaleOff) + row_idx * 8u;
                } else {
                    const size_t row_idx = static_cast<size_t>(t) * h_kv + kvh;
                    k_row_ptr = reinterpret_cast<const uint8_t*>(k_cache) + row_idx * 128u;
                    ks_ptr = k_scales + row_idx * 8u;
                }
                const uint32_t pk = reinterpret_cast<const uint32_t*>(k_row_ptr)[lane];
                *reinterpret_cast<uint2*>(&sm.kv.buf.s_k[t_loc][lane * 8u]) =
                    make_uint2(int4x4_to_fp8x4(pk & 0xFFFFu), int4x4_to_fp8x4(pk >> 16));
                if (lane < 8u) {
                    sm.kv.s_sc[lane][t_loc] = f16_to_f32(ks_ptr[lane]);
                }
            } else {
                if (lane == 0u) sm.kv.s_tok[t_loc] = -1;
                *reinterpret_cast<uint2*>(&sm.kv.buf.s_k[t_loc][lane * 8u]) = make_uint2(0u, 0u);
                if (lane < 8u) sm.kv.s_sc[lane][t_loc] = 0.0f;
            }
        }
        __syncthreads();

        // Phase B: QK^T via Tensor Cores (0 bank conflicts on s_k[32][272] and s_sc[8][33]!).
        float ps[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
#pragma unroll
        for (uint32_t ki = 0u; ki < 2u; ++ki) {
            const uint32_t ko = d_grp * 64u + ki * 32u;
            const uint32_t g = d_grp * 2u + ki;
#pragma unroll
            for (uint32_t nb = 0u; nb < 4u; ++nb) {
                const uint32_t kr = nb * 8u + grp;
                const uint32_t c0 = nb * 8u + t4 * 2u;
                const uint32_t c1 = c0 + 1u;
                float t0 = 0.0f, t1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.buf.s_k[kr][ko + t4 * 4u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.buf.s_k[kr][ko + 16u + t4 * 4u]);
                mma_m16n8k32_fp8<UseQmmaSf>(t0, t1, d2, d3, qa[ki][0], 0u, qa[ki][1], 0u, b0, b1);
#else
#pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t ks = ko + sub * 16u;
                    const uint32_t b0 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.buf.s_k[kr][ks + t4 * 2u]));
                    const uint32_t b1 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.buf.s_k[kr][ks + 8u + t4 * 2u]));
                    mma_m16n8k16_f16(t0, t1, d2, d3, qa16[ki * 2u + sub][0], 0u, qa16[ki * 2u + sub][1], 0u, b0, b1);
                }
#endif
                ps[nb][0] = fmaf(t0, sm.kv.s_sc[g][c0], ps[nb][0]);
                ps[nb][1] = fmaf(t1, sm.kv.s_sc[g][c1], ps[nb][1]);
            }
        }
#pragma unroll
        for (uint32_t nb = 0u; nb < 4u; ++nb) {
            const uint32_t c0 = nb * 8u + t4 * 2u;
            sm.kv.s_sp[d_grp][grp][c0 + 0u] = ps[nb][0];
            sm.kv.s_sp[d_grp][grp][c0 + 1u] = ps[nb][1];
        }
        __syncthreads();  // s_k & K-scales are now DEAD -> reuse buf for s_vt_u32 & s_sc for V-scales!

        // Phase C1: Issue global V & V-scale loads for our 8 consecutive tokens BEFORE softmax to hide GDDR7/L2 latency!
        uint32_t pv[8];
        uint16_t vs_raw[8];
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
            const int32_t t_loc = t_base + k;
            const int32_t t = sm.kv.s_tok[t_loc];
            if (t >= 0) {
                const uint8_t* v_row_ptr;
                const uint16_t* vs_ptr;
                if (kv.pages != nullptr) {
                    const uint32_t ut = static_cast<uint32_t>(t);
                    const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
                    const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kvh;
                    v_row_ptr = pg + QsaKvView::kQ4VDataOff + row_idx * 128u;
                    vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4VScaleOff) + row_idx * 8u;
                } else {
                    const size_t row_idx = static_cast<size_t>(t) * h_kv + kvh;
                    v_row_ptr = reinterpret_cast<const uint8_t*>(v_cache) + row_idx * 128u;
                    vs_ptr = v_scales + row_idx * 8u;
                }
                pv[k] = reinterpret_cast<const uint32_t*>(v_row_ptr)[lane];
                vs_raw[k] = (lane < 8u) ? vs_ptr[lane] : 0u;
            } else {
                pv[k] = 0u;
                vs_raw[k] = 0u;
            }
        }

        // Phase C2: 4-warp parallel online softmax (2 Q-heads/warp, 32 lanes = 32 tokens, ZERO idle warps!).
        const float qsc_pair[2] = {qsc_sm0, qsc_sm1};
#pragma unroll
        for (uint32_t hi = 0u; hi < 2u; ++hi) {
            const uint32_t h = d_grp * 2u + hi;
            const bool valid_t = (static_cast<int32_t>(lane) < n_t);
            const float s = valid_t
                ? ((sm.kv.s_sp[0][h][lane] + sm.kv.s_sp[1][h][lane] +
                    sm.kv.s_sp[2][h][lane] + sm.kv.s_sp[3][h][lane]) * qsc_pair[hi])
                : -1e30f;
            const float rmax = warp_max(s);
            const bool has = (rmax > -1e29f);
            const float nm = has ? fmaxf(m_cur[hi], rmax) : m_cur[hi];
            const float alpha = has ? ((l_cur[hi] > 0.0f) ? exp2f(m_cur[hi] - nm) : 0.0f) : 1.0f;
            const float e = (has && valid_t) ? exp2f(s - nm) : 0.0f;
            const float rsum = warp_sum(e);
            if (has) {
                l_cur[hi] = fmaf(l_cur[hi], alpha, rsum);
                m_cur[hi] = nm;
            }
            sm.kv.s_sp[0][h][lane] = e;
            if (lane == 0u) sm.kv.s_al[h] = alpha;
        }

        // Phase C3: 4x4 in-register __byte_perm V transpose -> 16 coalesced STS.32 into XOR-swizzled s_vt_u32!
#pragma unroll
        for (uint32_t g4 = 0u; g4 < 2u; ++g4) {
            const uint32_t t4_col = d_grp * 2u + g4;
            const uint32_t p0 = pv[g4 * 4u + 0u];
            const uint32_t p1 = pv[g4 * 4u + 1u];
            const uint32_t p2 = pv[g4 * 4u + 2u];
            const uint32_t p3 = pv[g4 * 4u + 3u];
            {
                const uint32_t a0 = int4x4_to_fp8x4(p0 & 0xFFFFu);
                const uint32_t a1 = int4x4_to_fp8x4(p1 & 0xFFFFu);
                const uint32_t a2 = int4x4_to_fp8x4(p2 & 0xFFFFu);
                const uint32_t a3 = int4x4_to_fp8x4(p3 & 0xFFFFu);
                const uint32_t t01_lo = __byte_perm(a0, a1, 0x5140u);
                const uint32_t t23_lo = __byte_perm(a2, a3, 0x5140u);
                const uint32_t t01_hi = __byte_perm(a0, a1, 0x7362u);
                const uint32_t t23_hi = __byte_perm(a2, a3, 0x7362u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 0u][t4_col ^ 0u] = __byte_perm(t01_lo, t23_lo, 0x5410u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 1u][t4_col ^ 1u] = __byte_perm(t01_lo, t23_lo, 0x7632u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 2u][t4_col ^ 2u] = __byte_perm(t01_hi, t23_hi, 0x5410u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 3u][t4_col ^ 3u] = __byte_perm(t01_hi, t23_hi, 0x7632u);
            }
            {
                const uint32_t a0 = int4x4_to_fp8x4(p0 >> 16);
                const uint32_t a1 = int4x4_to_fp8x4(p1 >> 16);
                const uint32_t a2 = int4x4_to_fp8x4(p2 >> 16);
                const uint32_t a3 = int4x4_to_fp8x4(p3 >> 16);
                const uint32_t t01_lo = __byte_perm(a0, a1, 0x5140u);
                const uint32_t t23_lo = __byte_perm(a2, a3, 0x5140u);
                const uint32_t t01_hi = __byte_perm(a0, a1, 0x7362u);
                const uint32_t t23_hi = __byte_perm(a2, a3, 0x7362u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 4u][t4_col ^ 4u] = __byte_perm(t01_lo, t23_lo, 0x5410u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 5u][t4_col ^ 5u] = __byte_perm(t01_lo, t23_lo, 0x7632u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 6u][t4_col ^ 6u] = __byte_perm(t01_hi, t23_hi, 0x5410u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 7u][t4_col ^ 7u] = __byte_perm(t01_hi, t23_hi, 0x7632u);
            }
        }
        if (lane < 8u) {
#pragma unroll
            for (int32_t k = 0; k < 8; ++k) {
                sm.kv.s_sc[lane][t_base + k] = (vs_raw[k] != 0u) ? f16_to_f32(vs_raw[k]) : 0.0f;
            }
        }
        __syncthreads();

        // Phase D: PV via Tensor Cores (0 bank conflicts on s_vt_u32 & s_sc[8][33]!).
        // Conditional __any_sync O-rescale skip: avoids 16 FMULs whenever no row max grew (bit-exact!).
        const float alpha = sm.kv.s_al[grp];
        if (__any_sync(0xffffffffu, alpha != 1.0f)) {
#pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                o[dt][0] *= alpha;
                o[dt][1] *= alpha;
            }
        }
#pragma unroll
        for (uint32_t g2 = 0u; g2 < 2u; ++g2) {
            const uint32_t g = d_grp * 2u + g2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
            const uint32_t k0 = t4 * 4u;
            const uint32_t k1 = 16u + t4 * 4u;
            float p0[4], p1[4];
            float pmax = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                p0[j] = sm.kv.s_sp[0][grp][k0 + j] * sm.kv.s_sc[g][k0 + j];
                p1[j] = sm.kv.s_sp[0][grp][k1 + j] * sm.kv.s_sc[g][k1 + j];
                pmax = fmaxf(pmax, fmaxf(p0[j], p1[j]));
            }
            pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 1));
            pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 2));
            const float psc = fmaxf(pmax * (1.0f / 448.0f), 1e-12f);
            const float inv_p = (pmax > 0.0f) ? (1.0f / psc) : 0.0f;
            const uint32_t pa0 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0[0] * inv_p, p0[1] * inv_p)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0[2] * inv_p, p0[3] * inv_p)) << 16);
            const uint32_t pa2 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1[0] * inv_p, p1[1] * inv_p)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1[2] * inv_p, p1[3] * inv_p)) << 16);
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t dt = g2 * 4u + sub;
                const uint32_t dv = dt * 8u + grp;
                const uint32_t b0 = sm.kv.buf.s_vt_u32[d_grp][dv][t4 ^ grp];
                const uint32_t b1 = sm.kv.buf.s_vt_u32[d_grp][dv][(4u + t4) ^ grp];
                float t0 = 0.0f, t1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                mma_m16n8k32_fp8<UseQmmaSf>(t0, t1, d2, d3, pa0, 0u, pa2, 0u, b0, b1);
                o[dt][0] = fmaf(t0, psc, o[dt][0]);
                o[dt][1] = fmaf(t1, psc, o[dt][1]);
            }
#else
            float pv_f[2][4];
            float pmax = 0.0f;
#pragma unroll
            for (uint32_t sk = 0u; sk < 2u; ++sk) {
                const uint32_t ka = sk * 16u + t4 * 2u;
                const uint32_t kb = sk * 16u + 8u + t4 * 2u;
                pv_f[sk][0] = sm.kv.s_sp[0][grp][ka + 0u] * sm.kv.s_sc[g][ka + 0u];
                pv_f[sk][1] = sm.kv.s_sp[0][grp][ka + 1u] * sm.kv.s_sc[g][ka + 1u];
                pv_f[sk][2] = sm.kv.s_sp[0][grp][kb + 0u] * sm.kv.s_sc[g][kb + 0u];
                pv_f[sk][3] = sm.kv.s_sp[0][grp][kb + 1u] * sm.kv.s_sc[g][kb + 1u];
                pmax = fmaxf(pmax, fmaxf(fmaxf(pv_f[sk][0], pv_f[sk][1]), fmaxf(pv_f[sk][2], pv_f[sk][3])));
            }
            pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 1));
            pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 2));
            const float psc = fmaxf(pmax * (1.0f / 256.0f), 1e-12f);
            const float inv_p = (pmax > 0.0f) ? (1.0f / psc) : 0.0f;
            uint32_t pa16[2][2];
#pragma unroll
            for (uint32_t sk = 0u; sk < 2u; ++sk) {
                pa16[sk][0] = pack_f32x2_f16x2_u32(pv_f[sk][0] * inv_p, pv_f[sk][1] * inv_p);
                pa16[sk][1] = pack_f32x2_f16x2_u32(pv_f[sk][2] * inv_p, pv_f[sk][3] * inv_p);
            }
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t dt = g2 * 4u + sub;
                const uint32_t dv = dt * 8u + grp;
                float t0 = 0.0f, t1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
                for (uint32_t sk = 0u; sk < 2u; ++sk) {
                    const uint32_t wa = sm.kv.buf.s_vt_u32[d_grp][dv][(sk * 4u + (t4 >> 1)) ^ grp];
                    const uint32_t wb = sm.kv.buf.s_vt_u32[d_grp][dv][(sk * 4u + 2u + (t4 >> 1)) ^ grp];
                    const uint16_t ha = static_cast<uint16_t>((t4 & 1u) ? (wa >> 16) : (wa & 0xFFFFu));
                    const uint16_t hb = static_cast<uint16_t>((t4 & 1u) ? (wb >> 16) : (wb & 0xFFFFu));
                    const uint32_t b0 = fp8x2_to_f16x2_u32(ha);
                    const uint32_t b1 = fp8x2_to_f16x2_u32(hb);
                    mma_m16n8k16_f16(t0, t1, d2, d3, pa16[sk][0], 0u, pa16[sk][1], 0u, b0, b1);
                }
                o[dt][0] = fmaf(t0, psc, o[dt][0]);
                o[dt][1] = fmaf(t1, psc, o[dt][1]);
            }
#endif
        }
        __syncthreads();
    }

    // 2. Epilogue: SingleSplit fuses normalize + sigmoid gate directly to out_all (skips reduce launch!).
    if constexpr (SingleSplit) {
        if (lane == 0u) {
            s_qsc[d_grp * 2u + 0u] = (l_cur[0] > 0.0f) ? (1.0f / l_cur[0]) : 0.0f;
            s_qsc[d_grp * 2u + 1u] = (l_cur[1] > 0.0f) ? (1.0f / l_cur[1]) : 0.0f;
        }
        __syncthreads();  // sm.kv is dead -> reuse as sm.s_out[8][256]!
        const float inv_l = s_qsc[grp];
#pragma unroll
        for (uint32_t dt = 0u; dt < 8u; ++dt) {
            const uint32_t d0 = d_grp * 64u + dt * 8u + t4 * 2u;
            sm.s_out[grp][d0 + 0u] = o[dt][0] * inv_l;
            sm.s_out[grp][d0 + 1u] = o[dt][1] * inv_l;
        }
        __syncthreads();
        const float* q_full = q_full_all + static_cast<size_t>(step) * h_q * 512u;
        for (uint32_t h_loc = d_grp; h_loc < 8u; h_loc += 4u) {
            const uint32_t h_abs = kvh * 8u + h_loc;
            const float* gate_ptr = q_full + static_cast<size_t>(h_abs) * 512u + 256u;
            float* dst = out_all + (static_cast<size_t>(step) * h_q + h_abs) * 256u;
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t d = j * 32u + lane;
                dst[d] = sm.s_out[h_loc][d] * sigmoidf(gate_ptr[d]);
            }
        }
        pdl_trigger();
        return;
    }

    // Multi-split: write split partial (m, l, o[256]) to split_scratch with 100% coalesced 128B warp stores.
    if (lane == 0u) {
#pragma unroll
        for (uint32_t hi = 0u; hi < 2u; ++hi) {
            const uint32_t h_abs = kvh * 8u + d_grp * 2u + hi;
            float* dst = split_scratch + ((static_cast<size_t>(step) * h_q + h_abs) * n_splits + sp) * 258u;
            dst[0] = m_cur[hi];
            dst[1] = l_cur[hi];
        }
    }
    __syncthreads();  // sm.kv is dead -> reuse as sm.s_out[8][256]!
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        const uint32_t d0 = d_grp * 64u + dt * 8u + t4 * 2u;
        sm.s_out[grp][d0 + 0u] = o[dt][0];
        sm.s_out[grp][d0 + 1u] = o[dt][1];
    }
    __syncthreads();
    for (uint32_t h_loc = d_grp; h_loc < 8u; h_loc += 4u) {
        const uint32_t h_abs = kvh * 8u + h_loc;
        float* dst = split_scratch + ((static_cast<size_t>(step) * h_q + h_abs) * n_splits + sp) * 258u + 2u;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            dst[j * 32u + lane] = sm.s_out[h_loc][j * 32u + lane];
        }
    }
    pdl_trigger();
}

// 2-Token Packed m16n8k32 Dense QSA Verify (pos <= 2048) + Optional Single-Split Fused Epilogue!
// Pairs 2 consecutive verify tokens x 8 GQA heads = 16 full MMA rows (0 wasted TC rows, 2x fewer
// Q4 KV loads, INT4->FP8 unpacks, __byte_perm V transposes, and QK/PV MMAs!). Exact per-token causal mask!
// Grid: dim3(h_kv=2, n_splits<=32, (batch+1)/2), Block: 128 (4 warps x 64 dims/warp).
template <bool SingleSplit = false, bool UseQmmaSf = true>
__global__ void __launch_bounds__(128, 3)
qsa_dense_splitkv_2tok_i4_tc_kernel(const float* __restrict__ q_all,
                                    const int8_t* __restrict__ k_cache,
                                    const uint16_t* __restrict__ k_scales,
                                    const int8_t* __restrict__ v_cache,
                                    const uint16_t* __restrict__ v_scales,
                                    float* __restrict__ split_scratch,
                                    int32_t base_pos,
                                    uint32_t batch,
                                    uint32_t h_q,
                                    uint32_t h_kv,
                                    QsaKvView kv,
                                    const float* __restrict__ q_full_all = nullptr,
                                    float* __restrict__ out_all = nullptr) {
    union QsaDense2TokSmem {
        alignas(16) uint8_t s_q_init[2][8][256];           //  4,096 B
        struct {
            union {
                alignas(16) uint8_t s_k[32][272];          //  8,704 B (0 bank conflicts!)
                alignas(16) uint32_t s_vt_u32[4][64][8];   //  8,192 B (XOR-swizzled -> 0 bank conflicts!)
            } buf;                                         //  8,704 B
            alignas(16) float s_sp[4][16][33];             //  8,448 B
            alignas(16) float s_sc[8][33];                 //  1,056 B
            alignas(16) float s_al[16];                    //     64 B
        } kv;                                              // 18,272 B TOTAL (<= 19 KiB -> >= 3-5 CTAs/SM!)
        alignas(16) float s_out[8][256];                   //  8,192 B (reused sequentially for step0 then step1)
    };
    static_assert(sizeof(QsaDense2TokSmem) <= 19456u, "QsaDense2TokSmem must fit >= 3 CTAs/SM");
    __shared__ QsaDense2TokSmem sm;
    __shared__ float s_qsc[16];

    const uint32_t kvh = blockIdx.x;
    const uint32_t sp = blockIdx.y;
    const uint32_t n_splits = gridDim.y;
    const uint32_t step0 = blockIdx.z * 2u;
    if (step0 >= batch) return;
    const uint32_t step1 = step0 + 1u;
    const bool has_q1 = (step1 < batch);

    const uint32_t tid = threadIdx.x;
    const uint32_t d_grp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t t4 = lane & 3u;

    const int32_t seq_len0 = base_pos + static_cast<int32_t>(step0) + 1;
    const int32_t seq_len1 = seq_len0 + 1;
    const int32_t n_cells = has_q1 ? seq_len1 : seq_len0;

    const int32_t per_sp = SingleSplit ? n_cells
                                       : ((n_cells + static_cast<int32_t>(n_splits) - 1) / static_cast<int32_t>(n_splits));
    const int32_t idx_lo = SingleSplit ? 0 : (static_cast<int32_t>(sp) * per_sp);
    const int32_t idx_hi = SingleSplit ? n_cells : ((idx_lo < n_cells) ? min(n_cells, idx_lo + per_sp) : idx_lo);
    const int32_t n_toks = idx_hi - idx_lo;

    pdl_wait();

    if (n_toks <= 0) {
        if constexpr (SingleSplit) {
            for (uint32_t q_i = 0u; q_i < (has_q1 ? 2u : 1u); ++q_i) {
                const uint32_t st = step0 + q_i;
                for (uint32_t h_loc = d_grp; h_loc < 8u; h_loc += 4u) {
                    const uint32_t h_abs = kvh * 8u + h_loc;
                    float* dst = out_all + (static_cast<size_t>(st) * h_q + h_abs) * 256u;
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) dst[j * 32u + lane] = 0.0f;
                }
            }
        } else if (tid < 8u) {
            const uint32_t qh_w = kvh * 8u + tid;
            float* dst0 = split_scratch + ((static_cast<size_t>(step0) * h_q + qh_w) * n_splits + sp) * 258u;
            dst0[0] = -FLT_MAX;
            dst0[1] = 0.0f;
            if (has_q1) {
                float* dst1 = split_scratch + ((static_cast<size_t>(step1) * h_q + qh_w) * n_splits + sp) * 258u;
                dst1[0] = -FLT_MAX;
                dst1[1] = 0.0f;
            }
        }
        pdl_trigger();
        return;
    }

    // 0. Quantize all 8 GQA Q heads for step0 and (if has_q1) step1 to FP8-E4M3 (pre-scaled by log2(e)/16).
    constexpr float kAttnScaleLog2 = 0.0625f * 1.4426950408889634f;
    const uint32_t n_qrows = has_q1 ? 16u : 8u;
    for (uint32_t qr = d_grp; qr < n_qrows; qr += 4u) {
        const uint32_t q_i = qr >> 3;
        const uint32_t h_loc = qr & 7u;
        const uint32_t st = step0 + q_i;
        const uint32_t h_abs = kvh * 8u + h_loc;
        const float* qp = q_all + (static_cast<size_t>(st) * h_q + h_abs) * 256u + lane * 8u;
        const float4 q0 = *reinterpret_cast<const float4*>(qp);
        const float4 q1 = *reinterpret_cast<const float4*>(qp + 4u);
        float qm = fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w)));
        qm = fmaxf(qm, fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
        qm = warp_max(qm);
        const float qsc = fmaxf(qm * (1.0f / 448.0f), 1e-12f);
        const float inv = 1.0f / qsc;
        const uint16_t p0 = f32x2_to_fp8x2_u16(q0.x * inv, q0.y * inv);
        const uint16_t p1 = f32x2_to_fp8x2_u16(q0.z * inv, q0.w * inv);
        const uint16_t p2 = f32x2_to_fp8x2_u16(q1.x * inv, q1.y * inv);
        const uint16_t p3 = f32x2_to_fp8x2_u16(q1.z * inv, q1.w * inv);
        *reinterpret_cast<uint2*>(&sm.s_q_init[q_i][h_loc][lane * 8u]) =
            make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                       static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
        if (lane == 0u) s_qsc[qr] = qsc * kAttnScaleLog2;
    }
    if (!has_q1 && tid < 8u) {
        s_qsc[8u + tid] = 0.0f;
    }
    __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t qa0[2][2], qa1[2][2];
#pragma unroll
    for (uint32_t ki = 0u; ki < 2u; ++ki) {
        const uint32_t ko = d_grp * 64u + ki * 32u;
        qa0[ki][0] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[0][grp][ko + t4 * 4u]);
        qa0[ki][1] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[0][grp][ko + 16u + t4 * 4u]);
        qa1[ki][0] = has_q1 ? *reinterpret_cast<const uint32_t*>(&sm.s_q_init[1][grp][ko + t4 * 4u]) : 0u;
        qa1[ki][1] = has_q1 ? *reinterpret_cast<const uint32_t*>(&sm.s_q_init[1][grp][ko + 16u + t4 * 4u]) : 0u;
    }
#else
    uint32_t qa16_0[4][2], qa16_1[4][2];
#pragma unroll
    for (uint32_t ki = 0u; ki < 4u; ++ki) {
        const uint32_t ko = d_grp * 64u + ki * 16u;
        qa16_0[ki][0] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[0][grp][ko + t4 * 2u]));
        qa16_0[ki][1] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[0][grp][ko + 8u + t4 * 2u]));
        qa16_1[ki][0] = has_q1 ? fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[1][grp][ko + t4 * 2u])) : 0u;
        qa16_1[ki][1] = has_q1 ? fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[1][grp][ko + 8u + t4 * 2u])) : 0u;
    }
#endif
    const float qsc_sm[4] = {
        s_qsc[d_grp * 2u + 0u], s_qsc[d_grp * 2u + 1u],
        s_qsc[8u + d_grp * 2u + 0u], s_qsc[8u + d_grp * 2u + 1u]
    };
    __syncthreads();  // sm.s_q_init is dead -> reuse as sm.kv!

    float m_cur[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_cur[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o0[8][2], o1[8][2];
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        o0[dt][0] = 0.0f; o0[dt][1] = 0.0f;
        o1[dt][0] = 0.0f; o1[dt][1] = 0.0f;
    }

    const uint32_t d_w4 = lane >> 3;
    const uint32_t d_loc0 = (lane & 7u) * 8u;
    const int32_t t_base = static_cast<int32_t>(d_grp * 8u);

    // 1. CTA-uniform loop over shared 32-token dense KV tiles.
    for (int32_t off = 0; off < n_toks; off += 32) {
        const int32_t n_t = min(32, n_toks - off);
        // Phase A: Load K + K-scales ONCE for both verify tokens!
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
            const int32_t t_loc = t_base + k;
            if (t_loc < n_t) {
                const int32_t t = idx_lo + off + t_loc;
                const uint8_t* k_row_ptr;
                const uint16_t* ks_ptr;
                if (kv.pages != nullptr) {
                    const uint32_t ut = static_cast<uint32_t>(t);
                    const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
                    const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kvh;
                    k_row_ptr = pg + QsaKvView::kQ4KDataOff + row_idx * 128u;
                    ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4KScaleOff) + row_idx * 8u;
                } else {
                    const size_t row_idx = static_cast<size_t>(t) * h_kv + kvh;
                    k_row_ptr = reinterpret_cast<const uint8_t*>(k_cache) + row_idx * 128u;
                    ks_ptr = k_scales + row_idx * 8u;
                }
                const uint32_t pk = reinterpret_cast<const uint32_t*>(k_row_ptr)[lane];
                *reinterpret_cast<uint2*>(&sm.kv.buf.s_k[t_loc][lane * 8u]) =
                    make_uint2(int4x4_to_fp8x4(pk & 0xFFFFu), int4x4_to_fp8x4(pk >> 16));
                if (lane < 8u) {
                    sm.kv.s_sc[lane][t_loc] = f16_to_f32(ks_ptr[lane]);
                }
            } else {
                *reinterpret_cast<uint2*>(&sm.kv.buf.s_k[t_loc][lane * 8u]) = make_uint2(0u, 0u);
                if (lane < 8u) sm.kv.s_sc[lane][t_loc] = 0.0f;
            }
        }
        __syncthreads();

        // Phase B: Full 16-row QK^T via Tensor Cores (rows 0..7 = step0, rows 8..15 = step1!).
        float ps0[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        float ps1[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
#pragma unroll
        for (uint32_t ki = 0u; ki < 2u; ++ki) {
            const uint32_t ko = d_grp * 64u + ki * 32u;
            const uint32_t g = d_grp * 2u + ki;
#pragma unroll
            for (uint32_t nb = 0u; nb < 4u; ++nb) {
                const uint32_t kr = nb * 8u + grp;
                const uint32_t c0 = nb * 8u + t4 * 2u;
                const uint32_t c1 = c0 + 1u;
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.buf.s_k[kr][ko + t4 * 4u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.buf.s_k[kr][ko + 16u + t4 * 4u]);
                mma_m16n8k32_fp8<UseQmmaSf>(t0, t1, t2, t3, qa0[ki][0], qa1[ki][0], qa0[ki][1], qa1[ki][1], b0, b1);
#else
#pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t ks = ko + sub * 16u;
                    const uint32_t b0 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.buf.s_k[kr][ks + t4 * 2u]));
                    const uint32_t b1 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.buf.s_k[kr][ks + 8u + t4 * 2u]));
                    mma_m16n8k16_f16(t0, t1, t2, t3,
                                     qa16_0[ki * 2u + sub][0], qa16_1[ki * 2u + sub][0],
                                     qa16_0[ki * 2u + sub][1], qa16_1[ki * 2u + sub][1], b0, b1);
                }
#endif
                const float sc0 = sm.kv.s_sc[g][c0];
                const float sc1 = sm.kv.s_sc[g][c1];
                ps0[nb][0] = fmaf(t0, sc0, ps0[nb][0]);
                ps0[nb][1] = fmaf(t1, sc1, ps0[nb][1]);
                ps1[nb][0] = fmaf(t2, sc0, ps1[nb][0]);
                ps1[nb][1] = fmaf(t3, sc1, ps1[nb][1]);
            }
        }
#pragma unroll
        for (uint32_t nb = 0u; nb < 4u; ++nb) {
            const uint32_t c0 = nb * 8u + t4 * 2u;
            sm.kv.s_sp[d_grp][grp][c0 + 0u] = ps0[nb][0];
            sm.kv.s_sp[d_grp][grp][c0 + 1u] = ps0[nb][1];
            sm.kv.s_sp[d_grp][8u + grp][c0 + 0u] = ps1[nb][0];
            sm.kv.s_sp[d_grp][8u + grp][c0 + 1u] = ps1[nb][1];
        }
        __syncthreads();  // s_k & K-scales dead -> reuse buf for s_vt_u32 & s_sc for V-scales!

        // Phase C1: Issue global V & V-scale loads ONCE for both verify tokens BEFORE softmax!
        uint32_t pv[8];
        uint16_t vs_raw[8];
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
            const int32_t t_loc = t_base + k;
            if (t_loc < n_t) {
                const int32_t t = idx_lo + off + t_loc;
                const uint8_t* v_row_ptr;
                const uint16_t* vs_ptr;
                if (kv.pages != nullptr) {
                    const uint32_t ut = static_cast<uint32_t>(t);
                    const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
                    const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kvh;
                    v_row_ptr = pg + QsaKvView::kQ4VDataOff + row_idx * 128u;
                    vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4VScaleOff) + row_idx * 8u;
                } else {
                    const size_t row_idx = static_cast<size_t>(t) * h_kv + kvh;
                    v_row_ptr = reinterpret_cast<const uint8_t*>(v_cache) + row_idx * 128u;
                    vs_ptr = v_scales + row_idx * 8u;
                }
                pv[k] = reinterpret_cast<const uint32_t*>(v_row_ptr)[lane];
                vs_raw[k] = (lane < 8u) ? vs_ptr[lane] : 0u;
            } else {
                pv[k] = 0u;
                vs_raw[k] = 0u;
            }
        }

        // Phase C2: 4-warp parallel online softmax (4 rows/warp: 2 heads x 2 tokens) with exact causal mask!
        const bool valid_t0 = (static_cast<int32_t>(lane) < n_t) && ((idx_lo + off + static_cast<int32_t>(lane)) < seq_len0);
        const bool valid_t1 = has_q1 && (static_cast<int32_t>(lane) < n_t);
#pragma unroll
        for (uint32_t q_i = 0u; q_i < 2u; ++q_i) {
            const bool valid_t = (q_i == 0u) ? valid_t0 : valid_t1;
#pragma unroll
            for (uint32_t hi = 0u; hi < 2u; ++hi) {
                const uint32_t idx_sm = q_i * 2u + hi;
                const uint32_t h = q_i * 8u + d_grp * 2u + hi;
                const float s = valid_t
                    ? ((sm.kv.s_sp[0][h][lane] + sm.kv.s_sp[1][h][lane] +
                        sm.kv.s_sp[2][h][lane] + sm.kv.s_sp[3][h][lane]) * qsc_sm[idx_sm])
                    : -1e30f;
                const float rmax = warp_max(s);
                const bool has = (rmax > -1e29f);
                const float nm = has ? fmaxf(m_cur[idx_sm], rmax) : m_cur[idx_sm];
                const float alpha = has ? ((l_cur[idx_sm] > 0.0f) ? exp2f(m_cur[idx_sm] - nm) : 0.0f) : 1.0f;
                const float e = (has && valid_t) ? exp2f(s - nm) : 0.0f;
                const float rsum = warp_sum(e);
                if (has) {
                    l_cur[idx_sm] = fmaf(l_cur[idx_sm], alpha, rsum);
                    m_cur[idx_sm] = nm;
                }
                sm.kv.s_sp[0][h][lane] = e;
                if (lane == 0u) sm.kv.s_al[h] = alpha;
            }
        }

        // Phase C3: 4x4 in-register __byte_perm V transpose ONCE for both verify tokens!
#pragma unroll
        for (uint32_t g4 = 0u; g4 < 2u; ++g4) {
            const uint32_t t4_col = d_grp * 2u + g4;
            const uint32_t p0 = pv[g4 * 4u + 0u];
            const uint32_t p1 = pv[g4 * 4u + 1u];
            const uint32_t p2 = pv[g4 * 4u + 2u];
            const uint32_t p3 = pv[g4 * 4u + 3u];
            {
                const uint32_t a0 = int4x4_to_fp8x4(p0 & 0xFFFFu);
                const uint32_t a1 = int4x4_to_fp8x4(p1 & 0xFFFFu);
                const uint32_t a2 = int4x4_to_fp8x4(p2 & 0xFFFFu);
                const uint32_t a3 = int4x4_to_fp8x4(p3 & 0xFFFFu);
                const uint32_t t01_lo = __byte_perm(a0, a1, 0x5140u);
                const uint32_t t23_lo = __byte_perm(a2, a3, 0x5140u);
                const uint32_t t01_hi = __byte_perm(a0, a1, 0x7362u);
                const uint32_t t23_hi = __byte_perm(a2, a3, 0x7362u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 0u][t4_col ^ 0u] = __byte_perm(t01_lo, t23_lo, 0x5410u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 1u][t4_col ^ 1u] = __byte_perm(t01_lo, t23_lo, 0x7632u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 2u][t4_col ^ 2u] = __byte_perm(t01_hi, t23_hi, 0x5410u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 3u][t4_col ^ 3u] = __byte_perm(t01_hi, t23_hi, 0x7632u);
            }
            {
                const uint32_t a0 = int4x4_to_fp8x4(p0 >> 16);
                const uint32_t a1 = int4x4_to_fp8x4(p1 >> 16);
                const uint32_t a2 = int4x4_to_fp8x4(p2 >> 16);
                const uint32_t a3 = int4x4_to_fp8x4(p3 >> 16);
                const uint32_t t01_lo = __byte_perm(a0, a1, 0x5140u);
                const uint32_t t23_lo = __byte_perm(a2, a3, 0x5140u);
                const uint32_t t01_hi = __byte_perm(a0, a1, 0x7362u);
                const uint32_t t23_hi = __byte_perm(a2, a3, 0x7362u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 4u][t4_col ^ 4u] = __byte_perm(t01_lo, t23_lo, 0x5410u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 5u][t4_col ^ 5u] = __byte_perm(t01_lo, t23_lo, 0x7632u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 6u][t4_col ^ 6u] = __byte_perm(t01_hi, t23_hi, 0x5410u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 7u][t4_col ^ 7u] = __byte_perm(t01_hi, t23_hi, 0x7632u);
            }
        }
        if (lane < 8u) {
#pragma unroll
            for (int32_t k = 0; k < 8; ++k) {
                sm.kv.s_sc[lane][t_base + k] = (vs_raw[k] != 0u) ? f16_to_f32(vs_raw[k]) : 0.0f;
            }
        }
        __syncthreads();

        // Phase D: Full 16-row PV via Tensor Cores + conditional __any_sync O-rescale skip!
        const float alpha0 = sm.kv.s_al[grp];
        const float alpha1 = sm.kv.s_al[8u + grp];
        if (__any_sync(0xffffffffu, alpha0 != 1.0f)) {
#pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                o0[dt][0] *= alpha0;
                o0[dt][1] *= alpha0;
            }
        }
        if (has_q1 && __any_sync(0xffffffffu, alpha1 != 1.0f)) {
#pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                o1[dt][0] *= alpha1;
                o1[dt][1] *= alpha1;
            }
        }
#pragma unroll
        for (uint32_t g2 = 0u; g2 < 2u; ++g2) {
            const uint32_t g = d_grp * 2u + g2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
            const uint32_t k0 = t4 * 4u;
            const uint32_t k1 = 16u + t4 * 4u;
            float p0a[4], p0b[4], p1a[4], p1b[4];
            float pmax0 = 0.0f, pmax1 = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float vsc0 = sm.kv.s_sc[g][k0 + j];
                const float vsc1 = sm.kv.s_sc[g][k1 + j];
                p0a[j] = sm.kv.s_sp[0][grp][k0 + j] * vsc0;
                p0b[j] = sm.kv.s_sp[0][grp][k1 + j] * vsc1;
                p1a[j] = sm.kv.s_sp[0][8u + grp][k0 + j] * vsc0;
                p1b[j] = sm.kv.s_sp[0][8u + grp][k1 + j] * vsc1;
                pmax0 = fmaxf(pmax0, fmaxf(p0a[j], p0b[j]));
                pmax1 = fmaxf(pmax1, fmaxf(p1a[j], p1b[j]));
            }
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 1));
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 2));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 1));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 2));
            const float psc0 = fmaxf(pmax0 * (1.0f / 448.0f), 1e-12f);
            const float inv_p0 = (pmax0 > 0.0f) ? (1.0f / psc0) : 0.0f;
            const float psc1 = fmaxf(pmax1 * (1.0f / 448.0f), 1e-12f);
            const float inv_p1 = (pmax1 > 0.0f) ? (1.0f / psc1) : 0.0f;
            const uint32_t pa0 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0a[0] * inv_p0, p0a[1] * inv_p0)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0a[2] * inv_p0, p0a[3] * inv_p0)) << 16);
            const uint32_t pa2 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0b[0] * inv_p0, p0b[1] * inv_p0)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0b[2] * inv_p0, p0b[3] * inv_p0)) << 16);
            const uint32_t pa1 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1a[0] * inv_p1, p1a[1] * inv_p1)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1a[2] * inv_p1, p1a[3] * inv_p1)) << 16);
            const uint32_t pa3 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1b[0] * inv_p1, p1b[1] * inv_p1)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1b[2] * inv_p1, p1b[3] * inv_p1)) << 16);
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t dt = g2 * 4u + sub;
                const uint32_t dv = dt * 8u + grp;
                const uint32_t b0 = sm.kv.buf.s_vt_u32[d_grp][dv][t4 ^ grp];
                const uint32_t b1 = sm.kv.buf.s_vt_u32[d_grp][dv][(4u + t4) ^ grp];
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                mma_m16n8k32_fp8<UseQmmaSf>(t0, t1, t2, t3, pa0, pa1, pa2, pa3, b0, b1);
                o0[dt][0] = fmaf(t0, psc0, o0[dt][0]);
                o0[dt][1] = fmaf(t1, psc0, o0[dt][1]);
                o1[dt][0] = fmaf(t2, psc1, o1[dt][0]);
                o1[dt][1] = fmaf(t3, psc1, o1[dt][1]);
            }
#else
            float pv0[2][4], pv1[2][4];
            float pmax0 = 0.0f, pmax1 = 0.0f;
#pragma unroll
            for (uint32_t sk = 0u; sk < 2u; ++sk) {
                const uint32_t ka = sk * 16u + t4 * 2u;
                const uint32_t kb = sk * 16u + 8u + t4 * 2u;
                const float va0 = sm.kv.s_sc[g][ka + 0u];
                const float va1 = sm.kv.s_sc[g][ka + 1u];
                const float vb0 = sm.kv.s_sc[g][kb + 0u];
                const float vb1 = sm.kv.s_sc[g][kb + 1u];
                pv0[sk][0] = sm.kv.s_sp[0][grp][ka + 0u] * va0;
                pv0[sk][1] = sm.kv.s_sp[0][grp][ka + 1u] * va1;
                pv0[sk][2] = sm.kv.s_sp[0][grp][kb + 0u] * vb0;
                pv0[sk][3] = sm.kv.s_sp[0][grp][kb + 1u] * vb1;
                pv1[sk][0] = sm.kv.s_sp[0][8u + grp][ka + 0u] * va0;
                pv1[sk][1] = sm.kv.s_sp[0][8u + grp][ka + 1u] * va1;
                pv1[sk][2] = sm.kv.s_sp[0][8u + grp][kb + 0u] * vb0;
                pv1[sk][3] = sm.kv.s_sp[0][8u + grp][kb + 1u] * vb1;
                pmax0 = fmaxf(pmax0, fmaxf(fmaxf(pv0[sk][0], pv0[sk][1]), fmaxf(pv0[sk][2], pv0[sk][3])));
                pmax1 = fmaxf(pmax1, fmaxf(fmaxf(pv1[sk][0], pv1[sk][1]), fmaxf(pv1[sk][2], pv1[sk][3])));
            }
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 1));
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 2));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 1));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 2));
            const float psc0 = fmaxf(pmax0 * (1.0f / 256.0f), 1e-12f);
            const float inv_p0 = (pmax0 > 0.0f) ? (1.0f / psc0) : 0.0f;
            const float psc1 = fmaxf(pmax1 * (1.0f / 256.0f), 1e-12f);
            const float inv_p1 = (pmax1 > 0.0f) ? (1.0f / psc1) : 0.0f;
            uint32_t pa16[2][4];
#pragma unroll
            for (uint32_t sk = 0u; sk < 2u; ++sk) {
                pa16[sk][0] = pack_f32x2_f16x2_u32(pv0[sk][0] * inv_p0, pv0[sk][1] * inv_p0);
                pa16[sk][1] = pack_f32x2_f16x2_u32(pv1[sk][0] * inv_p1, pv1[sk][1] * inv_p1);
                pa16[sk][2] = pack_f32x2_f16x2_u32(pv0[sk][2] * inv_p0, pv0[sk][3] * inv_p0);
                pa16[sk][3] = pack_f32x2_f16x2_u32(pv1[sk][2] * inv_p1, pv1[sk][3] * inv_p1);
            }
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t dt = g2 * 4u + sub;
                const uint32_t dv = dt * 8u + grp;
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#pragma unroll
                for (uint32_t sk = 0u; sk < 2u; ++sk) {
                    const uint32_t wa = sm.kv.buf.s_vt_u32[d_grp][dv][(sk * 4u + (t4 >> 1)) ^ grp];
                    const uint32_t wb = sm.kv.buf.s_vt_u32[d_grp][dv][(sk * 4u + 2u + (t4 >> 1)) ^ grp];
                    const uint16_t ha = static_cast<uint16_t>((t4 & 1u) ? (wa >> 16) : (wa & 0xFFFFu));
                    const uint16_t hb = static_cast<uint16_t>((t4 & 1u) ? (wb >> 16) : (wb & 0xFFFFu));
                    const uint32_t b0 = fp8x2_to_f16x2_u32(ha);
                    const uint32_t b1 = fp8x2_to_f16x2_u32(hb);
                    mma_m16n8k16_f16(t0, t1, t2, t3, pa16[sk][0], pa16[sk][1], pa16[sk][2], pa16[sk][3], b0, b1);
                }
                o0[dt][0] = fmaf(t0, psc0, o0[dt][0]);
                o0[dt][1] = fmaf(t1, psc0, o0[dt][1]);
                o1[dt][0] = fmaf(t2, psc1, o1[dt][0]);
                o1[dt][1] = fmaf(t3, psc1, o1[dt][1]);
            }
#endif
        }
        __syncthreads();
    }

    // 2. Epilogue: SingleSplit writes gated output directly (skips reduce!); else writes split partials!
    if constexpr (SingleSplit) {
        if (lane == 0u) {
            s_qsc[d_grp * 2u + 0u] = (l_cur[0] > 0.0f) ? (1.0f / l_cur[0]) : 0.0f;
            s_qsc[d_grp * 2u + 1u] = (l_cur[1] > 0.0f) ? (1.0f / l_cur[1]) : 0.0f;
            s_qsc[8u + d_grp * 2u + 0u] = (l_cur[2] > 0.0f) ? (1.0f / l_cur[2]) : 0.0f;
            s_qsc[8u + d_grp * 2u + 1u] = (l_cur[3] > 0.0f) ? (1.0f / l_cur[3]) : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (uint32_t q_i = 0u; q_i < 2u; ++q_i) {
            if (q_i == 1u && !has_q1) break;
            const float inv_l = s_qsc[q_i * 8u + grp];
#pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                const uint32_t d0 = d_grp * 64u + dt * 8u + t4 * 2u;
                sm.s_out[grp][d0 + 0u] = ((q_i == 0u) ? o0[dt][0] : o1[dt][0]) * inv_l;
                sm.s_out[grp][d0 + 1u] = ((q_i == 0u) ? o0[dt][1] : o1[dt][1]) * inv_l;
            }
            __syncthreads();
            const uint32_t st = step0 + q_i;
            const float* q_full = q_full_all + static_cast<size_t>(st) * h_q * 512u;
            for (uint32_t h_loc = d_grp; h_loc < 8u; h_loc += 4u) {
                const uint32_t h_abs = kvh * 8u + h_loc;
                const float* gate_ptr = q_full + static_cast<size_t>(h_abs) * 512u + 256u;
                float* dst = out_all + (static_cast<size_t>(st) * h_q + h_abs) * 256u;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t d = j * 32u + lane;
                    dst[d] = sm.s_out[h_loc][d] * sigmoidf(gate_ptr[d]);
                }
            }
            if (q_i == 0u && has_q1) __syncthreads();
        }
        pdl_trigger();
        return;
    }

    if (lane == 0u) {
#pragma unroll
        for (uint32_t hi = 0u; hi < 2u; ++hi) {
            const uint32_t h_abs = kvh * 8u + d_grp * 2u + hi;
            float* dst0 = split_scratch + ((static_cast<size_t>(step0) * h_q + h_abs) * n_splits + sp) * 258u;
            dst0[0] = m_cur[hi];
            dst0[1] = l_cur[hi];
            if (has_q1) {
                float* dst1 = split_scratch + ((static_cast<size_t>(step1) * h_q + h_abs) * n_splits + sp) * 258u;
                dst1[0] = m_cur[2u + hi];
                dst1[1] = l_cur[2u + hi];
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (uint32_t q_i = 0u; q_i < 2u; ++q_i) {
        if (q_i == 1u && !has_q1) break;
#pragma unroll
        for (uint32_t dt = 0u; dt < 8u; ++dt) {
            const uint32_t d0 = d_grp * 64u + dt * 8u + t4 * 2u;
            sm.s_out[grp][d0 + 0u] = (q_i == 0u) ? o0[dt][0] : o1[dt][0];
            sm.s_out[grp][d0 + 1u] = (q_i == 0u) ? o0[dt][1] : o1[dt][1];
        }
        __syncthreads();
        const uint32_t st = step0 + q_i;
        for (uint32_t h_loc = d_grp; h_loc < 8u; h_loc += 4u) {
            const uint32_t h_abs = kvh * 8u + h_loc;
            float* dst = split_scratch + ((static_cast<size_t>(st) * h_q + h_abs) * n_splits + sp) * 258u + 2u;
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                dst[j * 32u + lane] = sm.s_out[h_loc][j * 32u + lane];
            }
        }
        if (q_i == 0u && has_q1) __syncthreads();
    }
    pdl_trigger();
}

// Unified Sparse + Dense Split-KV FP16 Tensor-Core Attention for lossless Group-64 INT8 KV!
// Works identically on sm_86, sm_89, sm_120a, and sm_121a (int8 [-127..127] -> FP16 is 100% lossless!).
// Each warp owns 64 dims = exactly ONE INT8 scale group -> 21.4 KiB SMEM, 0 spills, up to 16 splits!
__global__ void __launch_bounds__(128, 3)
qsa_sparse_splitkv_i8_tc_kernel(const float* __restrict__ q_all,
                                const int8_t* __restrict__ k_cache,
                                const uint16_t* __restrict__ k_scales,
                                const int8_t* __restrict__ v_cache,
                                const uint16_t* __restrict__ v_scales,
                                float* __restrict__ split_scratch,
                                int32_t base_pos,
                                uint32_t h_q,
                                uint32_t h_kv,
                                const int32_t* __restrict__ selected_cells_batch,
                                int32_t budget,
                                int32_t n_cells_override,
                                QsaKvView kv,
                                uint32_t branch_split,
                                TreeSpecDesc tree,
                                const int32_t* __restrict__ base_pos_dev = nullptr) {
    if (base_pos_dev != nullptr) base_pos = *base_pos_dev;
    union QsaI8TcSmem {
        alignas(16) uint16_t s_q_init[8][256];      //  4,096 B (__half)
        struct {
            alignas(16) uint16_t s_k[16][264];      //  8,448 B (__half, 16-byte aligned rows)
            alignas(16) uint16_t s_vt[4][64][20];   // 10,240 B (__half, 4-byte aligned rows)
            alignas(16) float s_sp[4][8][17];       //  2,176 B
            alignas(16) float s_al[8];              //     32 B
            alignas(16) float s_ksc[16][4];         //    256 B
            alignas(16) float s_vsc[16][4];         //    256 B
        } kv;                                       // 21,408 B
        alignas(16) float s_out[8][256];            //  8,192 B
    };
    static_assert(sizeof(QsaI8TcSmem) <= 24576u, "QsaI8TcSmem must fit well within 48 KiB");
    __shared__ QsaI8TcSmem sm;
    __shared__ float s_qsc[8];

    const uint32_t kvh = blockIdx.x;
    const uint32_t sp = blockIdx.y;
    const uint32_t n_splits = gridDim.y;
    const uint32_t step = blockIdx.z;
    const uint32_t tid = threadIdx.x;
    const uint32_t d_grp = tid >> 5;   // 0..3 (64 dims each = 1 exact INT8 group-64!)
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;    // 0..7 (GQA head)
    const uint32_t t4 = lane & 3u;
    const uint32_t qh = kvh * 8u + grp;

    const int32_t seq_len = qsa_tree_seq_len(base_pos, step, branch_split, tree);
    const bool use_sparse = (n_cells_override > 0)
                                ? (selected_cells_batch != nullptr)
                                : (selected_cells_batch != nullptr && budget > 0 && seq_len > budget);
    const int32_t* sel = use_sparse
                             ? ((n_cells_override > 0)
                                    ? selected_cells_batch
                                    : (selected_cells_batch + static_cast<size_t>(step) * static_cast<uint32_t>(budget)))
                             : nullptr;
    const int32_t total_tail = qsa_tree_total_tail(base_pos, step, branch_split, tree);
    const int32_t n_cells =
        (n_cells_override > 0) ? n_cells_override : (use_sparse ? (((budget - total_tail) & ~3) + total_tail) : seq_len);

    const int32_t per_sp = (n_cells + static_cast<int32_t>(n_splits) - 1) / static_cast<int32_t>(n_splits);
    const int32_t idx_lo = static_cast<int32_t>(sp) * per_sp;
    const int32_t idx_hi = (idx_lo < n_cells) ? min(n_cells, idx_lo + per_sp) : idx_lo;
    const int32_t n_toks = idx_hi - idx_lo;

    pdl_wait();

    if (n_toks <= 0) {
        if (tid < 8u) {
            const uint32_t qh_w = kvh * 8u + tid;
            float* dst = split_scratch + ((static_cast<size_t>(step) * h_q + qh_w) * n_splits + sp) * 258u;
            dst[0] = -FLT_MAX;
            dst[1] = 0.0f;
        }
        pdl_trigger();
        return;
    }

    // 0. Normalize and convert all 8 GQA Q heads to FP16 (immune to FP16 overflow/underflow).
    for (uint32_t h_loc = d_grp; h_loc < 8u; h_loc += 4u) {
        const uint32_t h_abs = kvh * 8u + h_loc;
        const float* qp = q_all + (static_cast<size_t>(step) * h_q + h_abs) * 256u + lane * 8u;
        const float4 q0 = *reinterpret_cast<const float4*>(qp);
        const float4 q1 = *reinterpret_cast<const float4*>(qp + 4u);
        float qm = fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w)));
        qm = fmaxf(qm, fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
        qm = warp_max(qm);
        const float qsc = fmaxf(qm * (1.0f / 256.0f), 1e-12f);
        const float inv = 1.0f / qsc;
        uint4 out4;
        out4.x = pack_f32x2_f16x2_u32(q0.x * inv, q0.y * inv);
        out4.y = pack_f32x2_f16x2_u32(q0.z * inv, q0.w * inv);
        out4.z = pack_f32x2_f16x2_u32(q1.x * inv, q1.y * inv);
        out4.w = pack_f32x2_f16x2_u32(q1.z * inv, q1.w * inv);
        *reinterpret_cast<uint4*>(&sm.s_q_init[h_loc][lane * 8u]) = out4;
        if (lane == 0u) s_qsc[h_loc] = qsc;
    }
    __syncthreads();

    constexpr float kAttnScaleLog2 = 0.0625f * 1.4426950408889634f;  // log2(e) / sqrt(256)
    const float qsc = s_qsc[grp] * kAttnScaleLog2;

    uint32_t qa16[4][2];
#pragma unroll
    for (uint32_t ki = 0u; ki < 4u; ++ki) {
        const uint32_t ko = d_grp * 64u + ki * 16u;
        qa16[ki][0] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[grp][ko + t4 * 2u]);
        qa16[ki][1] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[grp][ko + 8u + t4 * 2u]);
    }
    __syncthreads();  // sm.s_q_init is dead -> reuse as sm.kv!

    float m_cur = -1e30f;
    float l_cur = 0.0f;
    float o[8][2];
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        o[dt][0] = 0.0f;
        o[dt][1] = 0.0f;
    }

    const uint32_t d_w4 = lane >> 3;
    const uint32_t d_loc0 = (lane & 7u) * 8u;

    // 1. CTA-uniform loop over 16-token KV tiles.
    for (int32_t off = 0; off < n_toks; off += 16) {
        const int32_t n_t = min(16, n_toks - off);
#pragma unroll
        for (int32_t step_l = 0; step_l < 4; ++step_l) {
            const int32_t t_loc = static_cast<int32_t>(d_grp) + step_l * 4;
            if (t_loc < n_t) {
                const int32_t idx = idx_lo + off + t_loc;
                const int32_t t = (sel != nullptr) ? sel[idx] : qsa_tree_dense_slot(base_pos, step, idx, branch_split, tree);
                const int8_t* k_row_ptr;
                const uint16_t* ks_ptr;
                const int8_t* v_row_ptr;
                const uint16_t* vs_ptr;
                if (kv.pages != nullptr) {
                    const uint32_t ut = static_cast<uint32_t>(t);
                    const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
                    const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kvh;
                    k_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kKDataOff) + row_idx * 256u;
                    ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kKScaleOff) + row_idx * 4u;
                    v_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kVDataOff) + row_idx * 256u;
                    vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kVScaleOff) + row_idx * 4u;
                } else {
                    const size_t row_idx = static_cast<size_t>(t) * h_kv + kvh;
                    k_row_ptr = k_cache + row_idx * 256u;
                    ks_ptr = k_scales + row_idx * 4u;
                    v_row_ptr = v_cache + row_idx * 256u;
                    vs_ptr = v_scales + row_idx * 4u;
                }
                const int2 kb = *reinterpret_cast<const int2*>(k_row_ptr + lane * 8u);
                uint4 kh4;
                kh4.x = pack_f32x2_f16x2_u32(static_cast<float>(static_cast<int8_t>(kb.x & 0xFF)),
                                             static_cast<float>(static_cast<int8_t>((kb.x >> 8) & 0xFF)));
                kh4.y = pack_f32x2_f16x2_u32(static_cast<float>(static_cast<int8_t>((kb.x >> 16) & 0xFF)),
                                             static_cast<float>(static_cast<int8_t>((kb.x >> 24) & 0xFF)));
                kh4.z = pack_f32x2_f16x2_u32(static_cast<float>(static_cast<int8_t>(kb.y & 0xFF)),
                                             static_cast<float>(static_cast<int8_t>((kb.y >> 8) & 0xFF)));
                kh4.w = pack_f32x2_f16x2_u32(static_cast<float>(static_cast<int8_t>((kb.y >> 16) & 0xFF)),
                                             static_cast<float>(static_cast<int8_t>((kb.y >> 24) & 0xFF)));
                *reinterpret_cast<uint4*>(&sm.kv.s_k[t_loc][lane * 8u]) = kh4;

                const int2 vb = *reinterpret_cast<const int2*>(v_row_ptr + lane * 8u);
                sm.kv.s_vt[d_w4][d_loc0 + 0u][t_loc] = f32_to_f16(static_cast<float>(static_cast<int8_t>(vb.x & 0xFF)));
                sm.kv.s_vt[d_w4][d_loc0 + 1u][t_loc] = f32_to_f16(static_cast<float>(static_cast<int8_t>((vb.x >> 8) & 0xFF)));
                sm.kv.s_vt[d_w4][d_loc0 + 2u][t_loc] = f32_to_f16(static_cast<float>(static_cast<int8_t>((vb.x >> 16) & 0xFF)));
                sm.kv.s_vt[d_w4][d_loc0 + 3u][t_loc] = f32_to_f16(static_cast<float>(static_cast<int8_t>((vb.x >> 24) & 0xFF)));
                sm.kv.s_vt[d_w4][d_loc0 + 4u][t_loc] = f32_to_f16(static_cast<float>(static_cast<int8_t>(vb.y & 0xFF)));
                sm.kv.s_vt[d_w4][d_loc0 + 5u][t_loc] = f32_to_f16(static_cast<float>(static_cast<int8_t>((vb.y >> 8) & 0xFF)));
                sm.kv.s_vt[d_w4][d_loc0 + 6u][t_loc] = f32_to_f16(static_cast<float>(static_cast<int8_t>((vb.y >> 16) & 0xFF)));
                sm.kv.s_vt[d_w4][d_loc0 + 7u][t_loc] = f32_to_f16(static_cast<float>(static_cast<int8_t>((vb.y >> 24) & 0xFF)));
                if (lane < 4u) {
                    sm.kv.s_ksc[t_loc][lane] = f16_to_f32(ks_ptr[lane]);
                    sm.kv.s_vsc[t_loc][lane] = f16_to_f32(vs_ptr[lane]);
                }
            } else {
                *reinterpret_cast<uint4*>(&sm.kv.s_k[t_loc][lane * 8u]) = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    sm.kv.s_vt[d_w4][d_loc0 + j][t_loc] = 0u;
                }
                if (lane < 4u) {
                    sm.kv.s_ksc[t_loc][lane] = 0.0f;
                    sm.kv.s_vsc[t_loc][lane] = 0.0f;
                }
            }
        }
        __syncthreads();

        // QK^T via FP16 Tensor Cores (all 4 K=16 steps share ONE group-64 scale s_ksc[c][d_grp]).
#pragma unroll
        for (uint32_t nb = 0u; nb < 2u; ++nb) {
            const uint32_t kr = nb * 8u + grp;
            const uint32_t c0 = nb * 8u + t4 * 2u;
            const uint32_t c1 = c0 + 1u;
            float t0 = 0.0f, t1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
            for (uint32_t ki = 0u; ki < 4u; ++ki) {
                const uint32_t ko = d_grp * 64u + ki * 16u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[kr][ko + t4 * 2u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[kr][ko + 8u + t4 * 2u]);
                mma_m16n8k16_f16(t0, t1, d2, d3, qa16[ki][0], 0u, qa16[ki][1], 0u, b0, b1);
            }
            sm.kv.s_sp[d_grp][grp][c0] = t0 * sm.kv.s_ksc[c0][d_grp];
            sm.kv.s_sp[d_grp][grp][c1] = t1 * sm.kv.s_ksc[c1][d_grp];
        }
        __syncthreads();

        // Online softmax on warp 0 (d_grp == 0 is warp-uniform).
        if (d_grp == 0u) {
            float sv[2][2];
            float rmax = -1e30f;
#pragma unroll
            for (uint32_t nb = 0u; nb < 2u; ++nb) {
                const uint32_t c0 = nb * 8u + t4 * 2u;
                const uint32_t c1 = c0 + 1u;
                const float s0 = (sm.kv.s_sp[0][grp][c0] + sm.kv.s_sp[1][grp][c0] +
                                  sm.kv.s_sp[2][grp][c0] + sm.kv.s_sp[3][grp][c0]) * qsc;
                const float s1 = (sm.kv.s_sp[0][grp][c1] + sm.kv.s_sp[1][grp][c1] +
                                  sm.kv.s_sp[2][grp][c1] + sm.kv.s_sp[3][grp][c1]) * qsc;
                sv[nb][0] = (static_cast<int32_t>(c0) < n_t) ? s0 : -1e30f;
                sv[nb][1] = (static_cast<int32_t>(c1) < n_t) ? s1 : -1e30f;
                rmax = fmaxf(rmax, fmaxf(sv[nb][0], sv[nb][1]));
            }
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            const bool has = (rmax > -1e29f);
            const float nm = has ? fmaxf(m_cur, rmax) : m_cur;
            const float alpha = has ? ((l_cur > 0.0f) ? exp2f(m_cur - nm) : 0.0f) : 1.0f;
            float rsum = 0.0f;
#pragma unroll
            for (uint32_t nb = 0u; nb < 2u; ++nb) {
                const uint32_t c0 = nb * 8u + t4 * 2u;
                const uint32_t c1 = c0 + 1u;
                const float e0 = (has && static_cast<int32_t>(c0) < n_t) ? exp2f(sv[nb][0] - nm) : 0.0f;
                const float e1 = (has && static_cast<int32_t>(c1) < n_t) ? exp2f(sv[nb][1] - nm) : 0.0f;
                rsum += e0 + e1;
                sm.kv.s_sp[0][grp][c0] = e0;
                sm.kv.s_sp[0][grp][c1] = e1;
            }
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
            if (has) {
                l_cur = fmaf(l_cur, alpha, rsum);
                m_cur = nm;
            }
            if (t4 == 0u) sm.kv.s_al[grp] = alpha;
        }
        __syncthreads();

        // PV via FP16 Tensor Cores (1 Group-64 V scale per warp = 64 output dims).
        const float alpha = sm.kv.s_al[grp];
        const uint32_t ka = t4 * 2u;
        const uint32_t kb = 8u + t4 * 2u;
        const float p0 = sm.kv.s_sp[0][grp][ka + 0u] * sm.kv.s_vsc[ka + 0u][d_grp];
        const float p1 = sm.kv.s_sp[0][grp][ka + 1u] * sm.kv.s_vsc[ka + 1u][d_grp];
        const float p2 = sm.kv.s_sp[0][grp][kb + 0u] * sm.kv.s_vsc[kb + 0u][d_grp];
        const float p3 = sm.kv.s_sp[0][grp][kb + 1u] * sm.kv.s_vsc[kb + 1u][d_grp];
        float pmax = fmaxf(fmaxf(p0, p1), fmaxf(p2, p3));
        pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 1));
        pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 2));
        const float psc = fmaxf(pmax * (1.0f / 256.0f), 1e-12f);
        const float inv_p = (pmax > 0.0f) ? (1.0f / psc) : 0.0f;
        const uint32_t pa0 = pack_f32x2_f16x2_u32(p0 * inv_p, p1 * inv_p);
        const uint32_t pa2 = pack_f32x2_f16x2_u32(p2 * inv_p, p3 * inv_p);
#pragma unroll
        for (uint32_t dt = 0u; dt < 8u; ++dt) {
            const uint32_t dv = dt * 8u + grp;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_vt[d_grp][dv][ka]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_vt[d_grp][dv][kb]);
            float t0 = 0.0f, t1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            mma_m16n8k16_f16(t0, t1, d2, d3, pa0, 0u, pa2, 0u, b0, b1);
            o[dt][0] = fmaf(t0, psc, o[dt][0] * alpha);
            o[dt][1] = fmaf(t1, psc, o[dt][1] * alpha);
        }
        __syncthreads();
    }

    // 2. Write split partial (m, l, o[256]) to split_scratch.
    if (d_grp == 0u && t4 == 0u) {
        float* dst = split_scratch + ((static_cast<size_t>(step) * h_q + qh) * n_splits + sp) * 258u;
        dst[0] = m_cur;
        dst[1] = l_cur;
    }
    __syncthreads();  // sm.kv is dead -> reuse as sm.s_out[8][256]!
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        const uint32_t d0 = d_grp * 64u + dt * 8u + t4 * 2u;
        sm.s_out[grp][d0 + 0u] = o[dt][0];
        sm.s_out[grp][d0 + 1u] = o[dt][1];
    }
    __syncthreads();
    for (uint32_t h_loc = d_grp; h_loc < 8u; h_loc += 4u) {
        const uint32_t h_abs = kvh * 8u + h_loc;
        float* dst = split_scratch + ((static_cast<size_t>(step) * h_q + h_abs) * n_splits + sp) * 258u + 2u;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            dst[j * 32u + lane] = sm.s_out[h_loc][j * 32u + lane];
        }
    }
    pdl_trigger();
}

// Generalized Split-KV Reduce + Fused Sigmoid Gate for n_splits in [1..32] (Grid: (h_q, batch), Block: 256).
__global__ void qsa_sparse_splitkv_reduce_kernel(const float* __restrict__ split_scratch,
                                                 const float* __restrict__ q_full_all,
                                                 float* __restrict__ out_all,
                                                 uint32_t h_q,
                                                 uint32_t head_dim,
                                                 uint32_t n_splits) {
    const uint32_t qh = blockIdx.x;
    const uint32_t step = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (tid >= head_dim || n_splits == 0u || n_splits > 32u) return;

    __shared__ float s_fac[32];
    __shared__ float s_inv_gl;

    const float* base = split_scratch + (static_cast<size_t>(step) * h_q + qh) * n_splits * 258u;
    pdl_wait();
    // Warp 0 only (tid < 32 is strictly warp-uniform!).
    if (tid < 32u) {
        const bool valid = (tid < n_splits);
        const float m_s = valid ? base[static_cast<size_t>(tid) * 258u + 0u] : -FLT_MAX;
        const float l_s = valid ? base[static_cast<size_t>(tid) * 258u + 1u] : 0.0f;
        const float gm = warp_max((l_s > 0.0f) ? m_s : -FLT_MAX);
        const float f = (valid && l_s > 0.0f) ? exp2f(m_s - gm) : 0.0f;
        s_fac[tid] = f;
        const float gl = warp_sum(l_s * f);
        if (tid == 0u) s_inv_gl = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    }
    __syncthreads();

    float go = 0.0f;
    for (uint32_t sp = 0u; sp < n_splits; ++sp) {
        const float fac = s_fac[sp];
        if (fac > 0.0f) {
            go = fmaf(base[static_cast<size_t>(sp) * 258u + 2u + tid], fac, go);
        }
    }
    const float attn_d = go * s_inv_gl;
    const float* q_full = q_full_all + static_cast<size_t>(step) * h_q * 2u * head_dim;
    const float gate_raw = q_full[static_cast<size_t>(qh) * 2u * head_dim + head_dim + tid];
    out_all[(static_cast<size_t>(step) * h_q + qh) * head_dim + tid] = attn_d * sigmoidf(gate_raw);
    pdl_trigger();
}

// Phase 7C: Zero-bank-conflict swizzle for transposed V tile s_vt[4][520] (64 dims x 8 4-token blocks + 8-word pad).
// Guarantees 0-way SMEM bank conflicts on BOTH 4-token STS.32 writes and PV MMA LDS.32 reads!
__device__ __forceinline__ uint32_t qsa_vt_col_swiz(uint32_t dv, uint32_t col) {
    return col ^ (dv & 4u) ^ ((dv >> 3) & 7u);
}

// Transpose 4 tokens x 8 FP8-E4M3 V elements (packed as 4 x uint32 INT4) into 8 x uint32 (each = 4 tokens for 1 dim)
// and store into s_vt[d_w4] with 0-way SMEM bank conflicts (4x fewer SMEM stores than scalar STS.U8!).
__device__ __forceinline__ void qsa_store_vt_blk4(uint32_t* __restrict__ s_vt_slice,
                                                  uint32_t d_loc0,
                                                  uint32_t b_idx,
                                                  uint32_t pv0,
                                                  uint32_t pv1,
                                                  uint32_t pv2,
                                                  uint32_t pv3) {
    // Low 4 dims (d_loc0 + 0..3)
    const uint32_t u0 = int4x4_to_fp8x4(pv0 & 0xFFFFu);
    const uint32_t u1 = int4x4_to_fp8x4(pv1 & 0xFFFFu);
    const uint32_t u2 = int4x4_to_fp8x4(pv2 & 0xFFFFu);
    const uint32_t u3 = int4x4_to_fp8x4(pv3 & 0xFFFFu);
    const uint32_t a01 = __byte_perm(u0, u1, 0x5140u);
    const uint32_t a23 = __byte_perm(u2, u3, 0x5140u);
    const uint32_t b01 = __byte_perm(u0, u1, 0x7362u);
    const uint32_t b23 = __byte_perm(u2, u3, 0x7362u);
    s_vt_slice[(d_loc0 + 0u) * 8u + qsa_vt_col_swiz(d_loc0 + 0u, b_idx)] = __byte_perm(a01, a23, 0x5410u);
    s_vt_slice[(d_loc0 + 1u) * 8u + qsa_vt_col_swiz(d_loc0 + 1u, b_idx)] = __byte_perm(a01, a23, 0x7632u);
    s_vt_slice[(d_loc0 + 2u) * 8u + qsa_vt_col_swiz(d_loc0 + 2u, b_idx)] = __byte_perm(b01, b23, 0x5410u);
    s_vt_slice[(d_loc0 + 3u) * 8u + qsa_vt_col_swiz(d_loc0 + 3u, b_idx)] = __byte_perm(b01, b23, 0x7632u);

    // High 4 dims (d_loc0 + 4..7)
    const uint32_t h0 = int4x4_to_fp8x4(pv0 >> 16);
    const uint32_t h1 = int4x4_to_fp8x4(pv1 >> 16);
    const uint32_t h2 = int4x4_to_fp8x4(pv2 >> 16);
    const uint32_t h3 = int4x4_to_fp8x4(pv3 >> 16);
    const uint32_t c01 = __byte_perm(h0, h1, 0x5140u);
    const uint32_t c23 = __byte_perm(h2, h3, 0x5140u);
    const uint32_t d01 = __byte_perm(h0, h1, 0x7362u);
    const uint32_t d23 = __byte_perm(h2, h3, 0x7362u);
    s_vt_slice[(d_loc0 + 4u) * 8u + qsa_vt_col_swiz(d_loc0 + 4u, b_idx)] = __byte_perm(c01, c23, 0x5410u);
    s_vt_slice[(d_loc0 + 5u) * 8u + qsa_vt_col_swiz(d_loc0 + 5u, b_idx)] = __byte_perm(c01, c23, 0x7632u);
    s_vt_slice[(d_loc0 + 6u) * 8u + qsa_vt_col_swiz(d_loc0 + 6u, b_idx)] = __byte_perm(d01, d23, 0x5410u);
    s_vt_slice[(d_loc0 + 7u) * 8u + qsa_vt_col_swiz(d_loc0 + 7u, b_idx)] = __byte_perm(d01, d23, 0x7632u);
}

// Prefill 2-Query-per-CTA Dense INT4 Tensor-Core Attention + Fused Sigmoid Output Gate!
// Processes 2 consecutive query tokens (16 GQA heads) per CTA -> 100% M=16 TC utilization, 2x KV reuse,
// 0-bank-conflict s_k[32][272] & swizzled STS.32 s_vt[4][520], 4-token-block page lookup, and ZERO split_scratch!
// Grid: (h_kv, (batch + 1) / 2), Block: 128 (4 warps x 64 dims each = 2 group-32 scales).
template <bool UseQmmaSf = true>
__global__ void __launch_bounds__(128, 3)
qsa_prefill_dense_i4_tc_2q_kernel(const float* __restrict__ q_all,
                                  const int8_t* __restrict__ k_cache,
                                  const uint16_t* __restrict__ k_scales,
                                  const int8_t* __restrict__ v_cache,
                                  const uint16_t* __restrict__ v_scales,
                                  const float* __restrict__ q_full_all,
                                  float* __restrict__ out_all,
                                  int32_t base_pos,
                                  uint32_t batch,
                                  uint32_t h_q,
                                  uint32_t h_kv,
                                  QsaKvView kv) {
    union QsaDense2QSmem {
        alignas(16) uint8_t s_q_init[16][256];      //  4,096 B (2 queries x 8 heads x 256 FP8)
        struct {
            alignas(16) uint8_t s_k[32][272];       //  8,704 B (stride 272B = 68W -> 0-way bank conflicts!)
            alignas(16) uint32_t s_vt[4][520];      //  8,320 B (0-way bank-conflict swizzled 4-token V^T!)
            alignas(16) float s_sp[4][16][33];      //  8,448 B (4 warps x 16 rows x 33 floats)
            alignas(16) float s_al[16];             //     64 B
            alignas(16) float s_ksc4[32][8];        //  1,024 B
            alignas(16) float s_vsc4[32][8];        //  1,024 B
        } kv;                                       // 27,584 B
        alignas(16) float s_out[16][256];           // 16,384 B
    };
    static_assert(sizeof(QsaDense2QSmem) <= 28672u, "QsaDense2QSmem must fit 3 CTAs/SM in 99 KiB SMEM");
    __shared__ QsaDense2QSmem sm;
    __shared__ float s_qsc[16];
    __shared__ float s_inv_l[16];

    const uint32_t kvh = blockIdx.x;
    const uint32_t step0 = blockIdx.y * 2u;
    if (step0 >= batch) return;
    const uint32_t step1 = step0 + 1u;
    const bool has_q1 = (step1 < batch);

    const uint32_t tid = threadIdx.x;
    const uint32_t d_grp = tid >> 5;   // 0..3 (64 dims each = 2 group-32 scales)
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;    // 0..7 (GQA head)
    const uint32_t t4 = lane & 3u;

    const int32_t seq_len0 = base_pos + static_cast<int32_t>(step0) + 1;
    const int32_t seq_len1 = has_q1 ? (seq_len0 + 1) : 0;
    const int32_t n_toks = has_q1 ? seq_len1 : seq_len0;
    if (n_toks <= 0) return;

    // 0. Quantize 2x8 = 16 GQA Q heads to FP8-E4M3.
    for (uint32_t r = d_grp; r < 16u; r += 4u) {
        const uint32_t q_slot = r >> 3;
        const uint32_t h_loc = r & 7u;
        if (q_slot == 0u || has_q1) {
            const uint32_t st = step0 + q_slot;
            const uint32_t h_abs = kvh * 8u + h_loc;
            const float* qp = q_all + (static_cast<size_t>(st) * h_q + h_abs) * 256u + lane * 8u;
            const float4 q0 = *reinterpret_cast<const float4*>(qp);
            const float4 q1 = *reinterpret_cast<const float4*>(qp + 4u);
            float qm = fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w)));
            qm = fmaxf(qm, fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
            qm = warp_max(qm);
            const float qsc = fmaxf(qm * (1.0f / 448.0f), 1e-12f);
            const float inv = 1.0f / qsc;
            const uint16_t p0 = f32x2_to_fp8x2_u16(q0.x * inv, q0.y * inv);
            const uint16_t p1 = f32x2_to_fp8x2_u16(q0.z * inv, q0.w * inv);
            const uint16_t p2 = f32x2_to_fp8x2_u16(q1.x * inv, q1.y * inv);
            const uint16_t p3 = f32x2_to_fp8x2_u16(q1.z * inv, q1.w * inv);
            *reinterpret_cast<uint2*>(&sm.s_q_init[r][lane * 8u]) =
                make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                           static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
            if (lane == 0u) s_qsc[r] = qsc;
        } else {
            *reinterpret_cast<uint2*>(&sm.s_q_init[r][lane * 8u]) = make_uint2(0u, 0u);
            if (lane == 0u) s_qsc[r] = 0.0f;
        }
    }
    __syncthreads();

    constexpr float kAttnScale = 0.0625f;  // 1 / sqrt(256)
    const float qsc0 = s_qsc[grp] * kAttnScale;
    const float qsc1 = s_qsc[8u + grp] * kAttnScale;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t qa[2][4];
#pragma unroll
    for (uint32_t ki = 0u; ki < 2u; ++ki) {
        const uint32_t ko = d_grp * 64u + ki * 32u;
        qa[ki][0] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[grp][ko + t4 * 4u]);
        qa[ki][1] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[8u + grp][ko + t4 * 4u]);
        qa[ki][2] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[grp][ko + 16u + t4 * 4u]);
        qa[ki][3] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[8u + grp][ko + 16u + t4 * 4u]);
    }
#else
    uint32_t qa16[4][4];
#pragma unroll
    for (uint32_t ki = 0u; ki < 4u; ++ki) {
        const uint32_t ko = d_grp * 64u + ki * 16u;
        qa16[ki][0] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[grp][ko + t4 * 2u]));
        qa16[ki][1] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[8u + grp][ko + t4 * 2u]));
        qa16[ki][2] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[grp][ko + 8u + t4 * 2u]));
        qa16[ki][3] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[8u + grp][ko + 8u + t4 * 2u]));
    }
#endif
    __syncthreads();  // sm.s_q_init is dead -> reuse as sm.kv!

    // Warp 0 tracks online softmax state for step0; Warp 1 tracks online softmax state for step1 (parallel!).
    float m_cur = -1e30f;
    float l_cur = 0.0f;
    float o0[8][2];
    float o1[8][2];
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        o0[dt][0] = 0.0f;
        o0[dt][1] = 0.0f;
        o1[dt][0] = 0.0f;
        o1[dt][1] = 0.0f;
    }

    const uint32_t d_w4 = lane >> 3;
    const uint32_t d_loc0 = (lane & 7u) * 8u;
    uint32_t* vt_dst = &sm.kv.s_vt[d_w4][0];

    // 1. CTA-uniform loop over 32-token dense KV tiles (8 contiguous 4-token blocks) shared across step0 & step1.
    for (int32_t off = 0; off < n_toks; off += 32) {
        const int32_t n_t = min(32, n_toks - off);
#pragma unroll
        for (uint32_t step_b = 0u; step_b < 2u; ++step_b) {
            const uint32_t b_idx = d_grp + step_b * 4u;
            const int32_t t_base = static_cast<int32_t>(b_idx * 4u);
            const int32_t abs_base = off + t_base;
            uint32_t pv[4] = {0u, 0u, 0u, 0u};
            if (t_base < n_t) {
                const uint8_t* pg = (kv.pages != nullptr)
                                        ? kv_layer_page_ro(kv, static_cast<uint32_t>(abs_base) >> QsaKvView::kPageShift)
                                        : nullptr;
#pragma unroll
                for (int32_t j = 0; j < 4; ++j) {
                    const int32_t t_loc = t_base + j;
                    if (t_loc < n_t) {
                        const int32_t t = abs_base + j;
                        const uint8_t* k_row_ptr;
                        const uint16_t* ks_ptr;
                        const uint8_t* v_row_ptr;
                        const uint16_t* vs_ptr;
                        if (pg != nullptr) {
                            const size_t row_idx = static_cast<size_t>(static_cast<uint32_t>(t) & QsaKvView::kPageMask) * h_kv + kvh;
                            k_row_ptr = pg + QsaKvView::kQ4KDataOff + row_idx * 128u;
                            ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4KScaleOff) + row_idx * 8u;
                            v_row_ptr = pg + QsaKvView::kQ4VDataOff + row_idx * 128u;
                            vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4VScaleOff) + row_idx * 8u;
                        } else {
                            const size_t row_idx = static_cast<size_t>(t) * h_kv + kvh;
                            k_row_ptr = reinterpret_cast<const uint8_t*>(k_cache) + row_idx * 128u;
                            ks_ptr = k_scales + row_idx * 8u;
                            v_row_ptr = reinterpret_cast<const uint8_t*>(v_cache) + row_idx * 128u;
                            vs_ptr = v_scales + row_idx * 8u;
                        }
                        const uint32_t pk = reinterpret_cast<const uint32_t*>(k_row_ptr)[lane];
                        *reinterpret_cast<uint2*>(&sm.kv.s_k[t_loc][lane * 8u]) =
                            make_uint2(int4x4_to_fp8x4(pk & 0xFFFFu), int4x4_to_fp8x4(pk >> 16));
                        pv[j] = reinterpret_cast<const uint32_t*>(v_row_ptr)[lane];
                        if (lane < 8u) {
                            sm.kv.s_ksc4[t_loc][lane] = f16_to_f32(ks_ptr[lane]);
                            sm.kv.s_vsc4[t_loc][lane] = f16_to_f32(vs_ptr[lane]);
                        }
                    } else {
                        *reinterpret_cast<uint2*>(&sm.kv.s_k[t_loc][lane * 8u]) = make_uint2(0u, 0u);
                        if (lane < 8u) {
                            sm.kv.s_ksc4[t_loc][lane] = 0.0f;
                            sm.kv.s_vsc4[t_loc][lane] = 0.0f;
                        }
                    }
                }
                qsa_store_vt_blk4(vt_dst, d_loc0, b_idx, pv[0], pv[1], pv[2], pv[3]);
            } else {
#pragma unroll
                for (int32_t j = 0; j < 4; ++j) {
                    const int32_t t_loc = t_base + j;
                    *reinterpret_cast<uint2*>(&sm.kv.s_k[t_loc][lane * 8u]) = make_uint2(0u, 0u);
                    if (lane < 8u) {
                        sm.kv.s_ksc4[t_loc][lane] = 0.0f;
                        sm.kv.s_vsc4[t_loc][lane] = 0.0f;
                    }
                }
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    vt_dst[(d_loc0 + j) * 8u + qsa_vt_col_swiz(d_loc0 + j, b_idx)] = 0u;
                }
            }
        }
        __syncthreads();

        // QK^T via full 16x8x32 FP8 Tensor Cores (both step0 and step1 simultaneously, 0-way s_k bank conflicts!).
        float ps0[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        float ps1[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
#pragma unroll
        for (uint32_t ki = 0u; ki < 2u; ++ki) {
            const uint32_t ko = d_grp * 64u + ki * 32u;
            const uint32_t g = d_grp * 2u + ki;
#pragma unroll
            for (uint32_t nb = 0u; nb < 4u; ++nb) {
                const uint32_t kr = nb * 8u + grp;
                const uint32_t c0 = nb * 8u + t4 * 2u;
                const uint32_t c1 = c0 + 1u;
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[kr][ko + t4 * 4u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[kr][ko + 16u + t4 * 4u]);
                mma_m16n8k32_fp8<UseQmmaSf>(t0, t1, t2, t3, qa[ki][0], qa[ki][1], qa[ki][2], qa[ki][3], b0, b1);
#else
#pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t ks = ko + sub * 16u;
                    const uint32_t b0 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.s_k[kr][ks + t4 * 2u]));
                    const uint32_t b1 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.s_k[kr][ks + 8u + t4 * 2u]));
                    const uint32_t qi = ki * 2u + sub;
                    mma_m16n8k16_f16(t0, t1, t2, t3, qa16[qi][0], qa16[qi][1], qa16[qi][2], qa16[qi][3], b0, b1);
                }
#endif
                const float ksc0 = sm.kv.s_ksc4[c0][g];
                const float ksc1 = sm.kv.s_ksc4[c1][g];
                ps0[nb][0] = fmaf(t0, ksc0, ps0[nb][0]);
                ps0[nb][1] = fmaf(t1, ksc1, ps0[nb][1]);
                ps1[nb][0] = fmaf(t2, ksc0, ps1[nb][0]);
                ps1[nb][1] = fmaf(t3, ksc1, ps1[nb][1]);
            }
        }
#pragma unroll
        for (uint32_t nb = 0u; nb < 4u; ++nb) {
            const uint32_t c0 = nb * 8u + t4 * 2u;
            sm.kv.s_sp[d_grp][grp][c0 + 0u] = ps0[nb][0];
            sm.kv.s_sp[d_grp][grp][c0 + 1u] = ps0[nb][1];
            sm.kv.s_sp[d_grp][8u + grp][c0 + 0u] = ps1[nb][0];
            sm.kv.s_sp[d_grp][8u + grp][c0 + 1u] = ps1[nb][1];
        }
        __syncthreads();

        // Parallel online softmax: warp 0 handles step0, warp 1 handles step1 (strictly warp-uniform).
        if (d_grp < 2u) {
            const uint32_t q_slot = d_grp;
            const uint32_t row = q_slot * 8u + grp;
            const float qsc_w = (q_slot == 0u) ? qsc0 : qsc1;
            const int32_t n_t_q = (q_slot == 0u) ? min(32, max(0, seq_len0 - off))
                                                 : (has_q1 ? min(32, max(0, seq_len1 - off)) : 0);
            float sv[4][2];
            float rmax = -1e30f;
#pragma unroll
            for (uint32_t nb = 0u; nb < 4u; ++nb) {
                const uint32_t c0 = nb * 8u + t4 * 2u;
                const uint32_t c1 = c0 + 1u;
                const float s0 = (sm.kv.s_sp[0][row][c0] + sm.kv.s_sp[1][row][c0] +
                                  sm.kv.s_sp[2][row][c0] + sm.kv.s_sp[3][row][c0]) * qsc_w;
                const float s1 = (sm.kv.s_sp[0][row][c1] + sm.kv.s_sp[1][row][c1] +
                                  sm.kv.s_sp[2][row][c1] + sm.kv.s_sp[3][row][c1]) * qsc_w;
                sv[nb][0] = (static_cast<int32_t>(c0) < n_t_q) ? s0 : -1e30f;
                sv[nb][1] = (static_cast<int32_t>(c1) < n_t_q) ? s1 : -1e30f;
                rmax = fmaxf(rmax, fmaxf(sv[nb][0], sv[nb][1]));
            }
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            const bool has = (rmax > -1e29f);
            const float nm = has ? fmaxf(m_cur, rmax) : m_cur;
            const float alpha = has ? ((l_cur > 0.0f) ? __expf(m_cur - nm) : 0.0f) : 1.0f;
            float rsum = 0.0f;
#pragma unroll
            for (uint32_t nb = 0u; nb < 4u; ++nb) {
                const uint32_t c0 = nb * 8u + t4 * 2u;
                const uint32_t c1 = c0 + 1u;
                const float e0 = (has && static_cast<int32_t>(c0) < n_t_q) ? __expf(sv[nb][0] - nm) : 0.0f;
                const float e1 = (has && static_cast<int32_t>(c1) < n_t_q) ? __expf(sv[nb][1] - nm) : 0.0f;
                rsum += e0 + e1;
                sm.kv.s_sp[0][row][c0] = e0;
                sm.kv.s_sp[0][row][c1] = e1;
            }
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
            if (has) {
                l_cur = fmaf(l_cur, alpha, rsum);
                m_cur = nm;
            }
            if (t4 == 0u) sm.kv.s_al[row] = alpha;
        }
        __syncthreads();

        // PV via full 16x8x32 FP8 Tensor Cores (both step0 and step1 simultaneously, 0-way s_vt bank conflicts!).
        const float alpha0 = sm.kv.s_al[grp];
        const float alpha1 = sm.kv.s_al[8u + grp];
#pragma unroll
        for (uint32_t g2 = 0u; g2 < 2u; ++g2) {
            const uint32_t g = d_grp * 2u + g2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
            const uint32_t k0 = t4 * 4u;
            const uint32_t k1 = 16u + t4 * 4u;
            float p0a[4], p0b[4], p1a[4], p1b[4];
            float pmax0 = 0.0f, pmax1 = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float vsc0 = sm.kv.s_vsc4[k0 + j][g];
                const float vsc1 = sm.kv.s_vsc4[k1 + j][g];
                p0a[j] = sm.kv.s_sp[0][grp][k0 + j] * vsc0;
                p0b[j] = sm.kv.s_sp[0][grp][k1 + j] * vsc1;
                p1a[j] = sm.kv.s_sp[0][8u + grp][k0 + j] * vsc0;
                p1b[j] = sm.kv.s_sp[0][8u + grp][k1 + j] * vsc1;
                pmax0 = fmaxf(pmax0, fmaxf(p0a[j], p0b[j]));
                pmax1 = fmaxf(pmax1, fmaxf(p1a[j], p1b[j]));
            }
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 1));
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 2));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 1));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 2));
            const float psc0 = fmaxf(pmax0 * (1.0f / 448.0f), 1e-12f);
            const float inv_p0 = (pmax0 > 0.0f) ? (1.0f / psc0) : 0.0f;
            const float psc1 = fmaxf(pmax1 * (1.0f / 448.0f), 1e-12f);
            const float inv_p1 = (pmax1 > 0.0f) ? (1.0f / psc1) : 0.0f;
            const uint32_t pa0 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0a[0] * inv_p0, p0a[1] * inv_p0)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0a[2] * inv_p0, p0a[3] * inv_p0)) << 16);
            const uint32_t pa2 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0b[0] * inv_p0, p0b[1] * inv_p0)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0b[2] * inv_p0, p0b[3] * inv_p0)) << 16);
            const uint32_t pa1 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1a[0] * inv_p1, p1a[1] * inv_p1)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1a[2] * inv_p1, p1a[3] * inv_p1)) << 16);
            const uint32_t pa3 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1b[0] * inv_p1, p1b[1] * inv_p1)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1b[2] * inv_p1, p1b[3] * inv_p1)) << 16);
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t dt = g2 * 4u + sub;
                const uint32_t dv = dt * 8u + grp;
                const uint32_t b0 = sm.kv.s_vt[d_grp][dv * 8u + qsa_vt_col_swiz(dv, t4)];
                const uint32_t b1 = sm.kv.s_vt[d_grp][dv * 8u + qsa_vt_col_swiz(dv, 4u + t4)];
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                mma_m16n8k32_fp8<UseQmmaSf>(t0, t1, t2, t3, pa0, pa1, pa2, pa3, b0, b1);
                o0[dt][0] = fmaf(t0, psc0, o0[dt][0] * alpha0);
                o0[dt][1] = fmaf(t1, psc0, o0[dt][1] * alpha0);
                o1[dt][0] = fmaf(t2, psc1, o1[dt][0] * alpha1);
                o1[dt][1] = fmaf(t3, psc1, o1[dt][1] * alpha1);
            }
#else
            float pv0[2][4], pv1[2][4];
            float pmax0 = 0.0f, pmax1 = 0.0f;
#pragma unroll
            for (uint32_t sk = 0u; sk < 2u; ++sk) {
                const uint32_t ka = sk * 16u + t4 * 2u;
                const uint32_t kb = sk * 16u + 8u + t4 * 2u;
                const float va0 = sm.kv.s_vsc4[ka + 0u][g];
                const float va1 = sm.kv.s_vsc4[ka + 1u][g];
                const float vb0 = sm.kv.s_vsc4[kb + 0u][g];
                const float vb1 = sm.kv.s_vsc4[kb + 1u][g];
                pv0[sk][0] = sm.kv.s_sp[0][grp][ka + 0u] * va0;
                pv0[sk][1] = sm.kv.s_sp[0][grp][ka + 1u] * va1;
                pv0[sk][2] = sm.kv.s_sp[0][grp][kb + 0u] * vb0;
                pv0[sk][3] = sm.kv.s_sp[0][grp][kb + 1u] * vb1;
                pv1[sk][0] = sm.kv.s_sp[0][8u + grp][ka + 0u] * va0;
                pv1[sk][1] = sm.kv.s_sp[0][8u + grp][ka + 1u] * va1;
                pv1[sk][2] = sm.kv.s_sp[0][8u + grp][kb + 0u] * vb0;
                pv1[sk][3] = sm.kv.s_sp[0][8u + grp][kb + 1u] * vb1;
                pmax0 = fmaxf(pmax0, fmaxf(fmaxf(pv0[sk][0], pv0[sk][1]), fmaxf(pv0[sk][2], pv0[sk][3])));
                pmax1 = fmaxf(pmax1, fmaxf(fmaxf(pv1[sk][0], pv1[sk][1]), fmaxf(pv1[sk][2], pv1[sk][3])));
            }
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 1));
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 2));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 1));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 2));
            const float psc0 = fmaxf(pmax0 * (1.0f / 256.0f), 1e-12f);
            const float inv_p0 = (pmax0 > 0.0f) ? (1.0f / psc0) : 0.0f;
            const float psc1 = fmaxf(pmax1 * (1.0f / 256.0f), 1e-12f);
            const float inv_p1 = (pmax1 > 0.0f) ? (1.0f / psc1) : 0.0f;
            uint32_t pa16[2][4];
#pragma unroll
            for (uint32_t sk = 0u; sk < 2u; ++sk) {
                pa16[sk][0] = pack_f32x2_f16x2_u32(pv0[sk][0] * inv_p0, pv0[sk][1] * inv_p0);
                pa16[sk][1] = pack_f32x2_f16x2_u32(pv1[sk][0] * inv_p1, pv1[sk][1] * inv_p1);
                pa16[sk][2] = pack_f32x2_f16x2_u32(pv0[sk][2] * inv_p0, pv0[sk][3] * inv_p0);
                pa16[sk][3] = pack_f32x2_f16x2_u32(pv1[sk][2] * inv_p1, pv1[sk][3] * inv_p1);
            }
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t dt = g2 * 4u + sub;
                const uint32_t dv = dt * 8u + grp;
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#pragma unroll
                for (uint32_t sk = 0u; sk < 2u; ++sk) {
                    const uint32_t w_lo = sm.kv.s_vt[d_grp][dv * 8u + qsa_vt_col_swiz(dv, sk * 4u + (t4 >> 1))];
                    const uint32_t w_hi = sm.kv.s_vt[d_grp][dv * 8u + qsa_vt_col_swiz(dv, sk * 4u + 2u + (t4 >> 1))];
                    const uint16_t h_lo = (t4 & 1u) ? static_cast<uint16_t>(w_lo >> 16) : static_cast<uint16_t>(w_lo & 0xFFFFu);
                    const uint16_t h_hi = (t4 & 1u) ? static_cast<uint16_t>(w_hi >> 16) : static_cast<uint16_t>(w_hi & 0xFFFFu);
                    const uint32_t b0 = fp8x2_to_f16x2_u32(h_lo);
                    const uint32_t b1 = fp8x2_to_f16x2_u32(h_hi);
                    mma_m16n8k16_f16(t0, t1, t2, t3, pa16[sk][0], pa16[sk][1], pa16[sk][2], pa16[sk][3], b0, b1);
                }
                o0[dt][0] = fmaf(t0, psc0, o0[dt][0] * alpha0);
                o0[dt][1] = fmaf(t1, psc0, o0[dt][1] * alpha0);
                o1[dt][0] = fmaf(t2, psc1, o1[dt][0] * alpha1);
                o1[dt][1] = fmaf(t3, psc1, o1[dt][1] * alpha1);
            }
#endif
        }
        __syncthreads();
    }

    // 2. Direct fused normalization + sigmoid gate into out_all (zero split_scratch!).
    if (d_grp < 2u && t4 == 0u) {
        s_inv_l[d_grp * 8u + grp] = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    }
    __syncthreads();
    const float inv_l0 = s_inv_l[grp];
    const float inv_l1 = s_inv_l[8u + grp];
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        const uint32_t d0 = d_grp * 64u + dt * 8u + t4 * 2u;
        sm.s_out[grp][d0 + 0u] = o0[dt][0] * inv_l0;
        sm.s_out[grp][d0 + 1u] = o0[dt][1] * inv_l0;
        if (has_q1) {
            sm.s_out[8u + grp][d0 + 0u] = o1[dt][0] * inv_l1;
            sm.s_out[8u + grp][d0 + 1u] = o1[dt][1] * inv_l1;
        }
    }
    __syncthreads();
    const uint32_t n_rows = has_q1 ? 16u : 8u;
    for (uint32_t r = d_grp; r < n_rows; r += 4u) {
        const uint32_t q_slot = r >> 3;
        const uint32_t h_loc = r & 7u;
        const uint32_t st = step0 + q_slot;
        const uint32_t h_abs = kvh * 8u + h_loc;
        const float* gate_ptr = q_full_all + (static_cast<size_t>(st) * h_q + h_abs) * 512u + 256u;
        float* dst = out_all + (static_cast<size_t>(st) * h_q + h_abs) * 256u;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t d = j * 32u + lane;
            dst[d] = sm.s_out[r][d] * sigmoidf(gate_ptr[d]);
        }
    }
}

// Phase 7C: 2-Query-per-CTA Exact Sorted-Union Sparse/Mixed INT4 Tensor-Core Attention + Direct Fused Sigmoid Gate!
// Merges 2 consecutive queries' sorted 4-token block lists into shared 32-token KV tiles with exact per-query
// bitmasks -> 100% M=16 FP8 TC utilization, ~1.7-1.9x fewer KV loads/unpacks/MMAs, 0-bank-conflict s_k[32][272]
// and swizzled STS.32 s_vt[4][520], 4x fewer KV page lookups, and parallel 2-warp softmax with ZERO KLD loss!
// Grid: (h_kv, (batch + 1) / 2), Block: 128 (3 CTAs/SM in 99 KiB SMEM).
template <bool UseQmmaSf = true>
__global__ void __launch_bounds__(128, 3)
qsa_prefill_sparse_i4_tc_2q_kernel(const float* __restrict__ q_all,
                                   const int8_t* __restrict__ k_cache,
                                   const uint16_t* __restrict__ k_scales,
                                   const int8_t* __restrict__ v_cache,
                                   const uint16_t* __restrict__ v_scales,
                                   const float* __restrict__ q_full_all,
                                   float* __restrict__ out_all,
                                   int32_t base_pos,
                                   uint32_t batch,
                                   uint32_t h_q,
                                   uint32_t h_kv,
                                   const int32_t* __restrict__ selected_cells_batch,
                                   int32_t budget,
                                   QsaKvView kv) {
    union QsaSparse2QSmem {
        alignas(16) uint8_t s_q_init[16][256];      //  4,096 B
        struct {
            alignas(16) uint8_t s_k[32][272];       //  8,704 B (0-way bank conflicts!)
            alignas(16) uint32_t s_vt[4][520];      //  8,320 B (0-way bank-conflict swizzled 4-token V^T!)
            alignas(16) float s_sp[4][16][33];      //  8,448 B
            alignas(16) float s_al[16];             //     64 B
            alignas(16) float s_ksc4[32][8];        //  1,024 B
            alignas(16) float s_vsc4[32][8];        //  1,024 B
            alignas(16) int32_t s_blk[8];           //     32 B
            uint32_t s_m0;                          //      4 B
            uint32_t s_m1;                          //      4 B
            int32_t s_nb_tile;                      //      4 B
        } kv;                                       // 27,628 B
        alignas(16) float s_out[16][256];           // 16,384 B
    };
    static_assert(sizeof(QsaSparse2QSmem) <= 28672u, "QsaSparse2QSmem must fit 3 CTAs/SM in 99 KiB SMEM");
    __shared__ QsaSparse2QSmem sm;
    __shared__ float s_qsc[16];
    __shared__ float s_inv_l[16];

    const uint32_t kvh = blockIdx.x;
    const uint32_t step0 = blockIdx.y * 2u;
    if (step0 >= batch) return;
    const uint32_t step1 = step0 + 1u;
    const bool has_q1 = (step1 < batch);

    const uint32_t tid = threadIdx.x;
    const uint32_t d_grp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t t4 = lane & 3u;

    const int32_t seq_len0 = base_pos + static_cast<int32_t>(step0) + 1;
    const int32_t seq_len1 = has_q1 ? (seq_len0 + 1) : 0;
    const int32_t max_valid_tok = has_q1 ? seq_len1 : seq_len0;
    if (max_valid_tok <= 0) return;

    const bool use_sp0 = (selected_cells_batch != nullptr && budget > 0 && seq_len0 > budget);
    const bool use_sp1 = (has_q1 && selected_cells_batch != nullptr && budget > 0 && seq_len1 > budget);
    const int32_t* sel0 = use_sp0 ? (selected_cells_batch + static_cast<size_t>(step0) * static_cast<uint32_t>(budget)) : nullptr;
    const int32_t* sel1 = use_sp1 ? (selected_cells_batch + static_cast<size_t>(step1) * static_cast<uint32_t>(budget)) : nullptr;

    const int32_t tail0 = seq_len0 & 3;
    const int32_t tail1 = has_q1 ? (seq_len1 & 3) : 0;
    const int32_t n_blk0 = use_sp0 ? ((budget - tail0) >> 2) : (seq_len0 >> 2);
    const int32_t n_blk1 = has_q1 ? (use_sp1 ? ((budget - tail1) >> 2) : (seq_len1 >> 2)) : 0;
    const int32_t tail_blk = (tail0 > 0) ? (seq_len0 & ~3) : ((tail1 > 0) ? (seq_len1 & ~3) : -1);

    // 0. Quantize 2x8 = 16 GQA Q heads to FP8-E4M3.
    for (uint32_t r = d_grp; r < 16u; r += 4u) {
        const uint32_t q_slot = r >> 3;
        const uint32_t h_loc = r & 7u;
        if (q_slot == 0u || has_q1) {
            const uint32_t st = step0 + q_slot;
            const uint32_t h_abs = kvh * 8u + h_loc;
            const float* qp = q_all + (static_cast<size_t>(st) * h_q + h_abs) * 256u + lane * 8u;
            const float4 q0 = *reinterpret_cast<const float4*>(qp);
            const float4 q1 = *reinterpret_cast<const float4*>(qp + 4u);
            float qm = fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w)));
            qm = fmaxf(qm, fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
            qm = warp_max(qm);
            const float qsc = fmaxf(qm * (1.0f / 448.0f), 1e-12f);
            const float inv = 1.0f / qsc;
            const uint16_t p0 = f32x2_to_fp8x2_u16(q0.x * inv, q0.y * inv);
            const uint16_t p1 = f32x2_to_fp8x2_u16(q0.z * inv, q0.w * inv);
            const uint16_t p2 = f32x2_to_fp8x2_u16(q1.x * inv, q1.y * inv);
            const uint16_t p3 = f32x2_to_fp8x2_u16(q1.z * inv, q1.w * inv);
            *reinterpret_cast<uint2*>(&sm.s_q_init[r][lane * 8u]) =
                make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                           static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
            if (lane == 0u) s_qsc[r] = qsc;
        } else {
            *reinterpret_cast<uint2*>(&sm.s_q_init[r][lane * 8u]) = make_uint2(0u, 0u);
            if (lane == 0u) s_qsc[r] = 0.0f;
        }
    }
    __syncthreads();

    constexpr float kAttnScale = 0.0625f;
    const float qsc0 = s_qsc[grp] * kAttnScale;
    const float qsc1 = s_qsc[8u + grp] * kAttnScale;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t qa[2][4];
#pragma unroll
    for (uint32_t ki = 0u; ki < 2u; ++ki) {
        const uint32_t ko = d_grp * 64u + ki * 32u;
        qa[ki][0] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[grp][ko + t4 * 4u]);
        qa[ki][1] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[8u + grp][ko + t4 * 4u]);
        qa[ki][2] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[grp][ko + 16u + t4 * 4u]);
        qa[ki][3] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[8u + grp][ko + 16u + t4 * 4u]);
    }
#else
    uint32_t qa16[4][4];
#pragma unroll
    for (uint32_t ki = 0u; ki < 4u; ++ki) {
        const uint32_t ko = d_grp * 64u + ki * 16u;
        qa16[ki][0] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[grp][ko + t4 * 2u]));
        qa16[ki][1] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[8u + grp][ko + t4 * 2u]));
        qa16[ki][2] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[grp][ko + 8u + t4 * 2u]));
        qa16[ki][3] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[8u + grp][ko + 8u + t4 * 2u]));
    }
#endif
    __syncthreads();

    float m_cur = -1e30f;
    float l_cur = 0.0f;
    float o0[8][2];
    float o1[8][2];
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        o0[dt][0] = 0.0f;
        o0[dt][1] = 0.0f;
        o1[dt][0] = 0.0f;
        o1[dt][1] = 0.0f;
    }

    const uint32_t d_w4 = lane >> 3;
    const uint32_t d_loc0 = (lane & 7u) * 8u;
    uint32_t* vt_dst = &sm.kv.s_vt[d_w4][0];

    int32_t i0 = 0;
    int32_t i1 = 0;
    bool tail_pending = (tail_blk >= 0);

    // 1. Exact sorted-union 32-token tile loop (up to 8 unique 4-token blocks/tile + shared tail block).
    for (;;) {
        if (tid == 0u) {
            uint32_t m0 = 0u;
            uint32_t m1 = 0u;
            int32_t nb_tile = 0;
            while (nb_tile < 8 && (i0 < n_blk0 || i1 < n_blk1)) {
                const int32_t b0 = (i0 < n_blk0) ? (sel0 ? sel0[i0 * 4] : (i0 * 4)) : 0x7FFFFFFF;
                const int32_t b1 = (i1 < n_blk1) ? (sel1 ? sel1[i1 * 4] : (i1 * 4)) : 0x7FFFFFFF;
                const int32_t bm = (b0 < b1) ? b0 : b1;
                sm.kv.s_blk[nb_tile] = bm;
                if (b0 == bm) {
                    m0 |= (0xFu << (nb_tile * 4));
                    ++i0;
                }
                if (b1 == bm) {
                    m1 |= (0xFu << (nb_tile * 4));
                    ++i1;
                }
                if (tail_pending && bm == tail_blk) {
                    if (tail0 > 0) m0 |= (((1u << tail0) - 1u) << (nb_tile * 4));
                    tail_pending = false;
                }
                ++nb_tile;
            }
            if (nb_tile < 8 && tail_pending) {
                sm.kv.s_blk[nb_tile] = tail_blk;
                if (tail0 > 0) m0 |= (((1u << tail0) - 1u) << (nb_tile * 4));
                if (tail1 > 0) m1 |= (((1u << tail1) - 1u) << (nb_tile * 4));
                tail_pending = false;
                ++nb_tile;
            }
            sm.kv.s_m0 = m0;
            sm.kv.s_m1 = m1;
            sm.kv.s_nb_tile = nb_tile;
        }
        __syncthreads();

        const int32_t nb_tile = sm.kv.s_nb_tile;
        if (nb_tile == 0) break;

#pragma unroll
        for (uint32_t step_b = 0u; step_b < 2u; ++step_b) {
            const uint32_t b_idx = d_grp + step_b * 4u;
            const int32_t t_base = static_cast<int32_t>(b_idx * 4u);
            if (static_cast<int32_t>(b_idx) < nb_tile) {
                const int32_t abs_base = sm.kv.s_blk[b_idx];
                const uint8_t* pg = (kv.pages != nullptr)
                                        ? kv_layer_page_ro(kv, static_cast<uint32_t>(abs_base) >> QsaKvView::kPageShift)
                                        : nullptr;
                uint32_t pv[4] = {0u, 0u, 0u, 0u};
#pragma unroll
                for (int32_t j = 0; j < 4; ++j) {
                    const int32_t t_loc = t_base + j;
                    const int32_t t = abs_base + j;
                    if (t < max_valid_tok) {
                        const uint8_t* k_row_ptr;
                        const uint16_t* ks_ptr;
                        const uint8_t* v_row_ptr;
                        const uint16_t* vs_ptr;
                        if (pg != nullptr) {
                            const size_t row_idx = static_cast<size_t>(static_cast<uint32_t>(t) & QsaKvView::kPageMask) * h_kv + kvh;
                            k_row_ptr = pg + QsaKvView::kQ4KDataOff + row_idx * 128u;
                            ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4KScaleOff) + row_idx * 8u;
                            v_row_ptr = pg + QsaKvView::kQ4VDataOff + row_idx * 128u;
                            vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4VScaleOff) + row_idx * 8u;
                        } else {
                            const size_t row_idx = static_cast<size_t>(t) * h_kv + kvh;
                            k_row_ptr = reinterpret_cast<const uint8_t*>(k_cache) + row_idx * 128u;
                            ks_ptr = k_scales + row_idx * 8u;
                            v_row_ptr = reinterpret_cast<const uint8_t*>(v_cache) + row_idx * 128u;
                            vs_ptr = v_scales + row_idx * 8u;
                        }
                        const uint32_t pk = reinterpret_cast<const uint32_t*>(k_row_ptr)[lane];
                        *reinterpret_cast<uint2*>(&sm.kv.s_k[t_loc][lane * 8u]) =
                            make_uint2(int4x4_to_fp8x4(pk & 0xFFFFu), int4x4_to_fp8x4(pk >> 16));
                        pv[j] = reinterpret_cast<const uint32_t*>(v_row_ptr)[lane];
                        if (lane < 8u) {
                            sm.kv.s_ksc4[t_loc][lane] = f16_to_f32(ks_ptr[lane]);
                            sm.kv.s_vsc4[t_loc][lane] = f16_to_f32(vs_ptr[lane]);
                        }
                    } else {
                        *reinterpret_cast<uint2*>(&sm.kv.s_k[t_loc][lane * 8u]) = make_uint2(0u, 0u);
                        if (lane < 8u) {
                            sm.kv.s_ksc4[t_loc][lane] = 0.0f;
                            sm.kv.s_vsc4[t_loc][lane] = 0.0f;
                        }
                    }
                }
                qsa_store_vt_blk4(vt_dst, d_loc0, b_idx, pv[0], pv[1], pv[2], pv[3]);
            } else {
#pragma unroll
                for (int32_t j = 0; j < 4; ++j) {
                    const int32_t t_loc = t_base + j;
                    *reinterpret_cast<uint2*>(&sm.kv.s_k[t_loc][lane * 8u]) = make_uint2(0u, 0u);
                    if (lane < 8u) {
                        sm.kv.s_ksc4[t_loc][lane] = 0.0f;
                        sm.kv.s_vsc4[t_loc][lane] = 0.0f;
                    }
                }
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    vt_dst[(d_loc0 + j) * 8u + qsa_vt_col_swiz(d_loc0 + j, b_idx)] = 0u;
                }
            }
        }
        __syncthreads();

        // QK^T via full 16x8x32 FP8 Tensor Cores (both step0 and step1 simultaneously, 0-way s_k bank conflicts!).
        float ps0[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        float ps1[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
#pragma unroll
        for (uint32_t ki = 0u; ki < 2u; ++ki) {
            const uint32_t ko = d_grp * 64u + ki * 32u;
            const uint32_t g = d_grp * 2u + ki;
#pragma unroll
            for (uint32_t nb = 0u; nb < 4u; ++nb) {
                const uint32_t kr = nb * 8u + grp;
                const uint32_t c0 = nb * 8u + t4 * 2u;
                const uint32_t c1 = c0 + 1u;
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[kr][ko + t4 * 4u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[kr][ko + 16u + t4 * 4u]);
                mma_m16n8k32_fp8<UseQmmaSf>(t0, t1, t2, t3, qa[ki][0], qa[ki][1], qa[ki][2], qa[ki][3], b0, b1);
#else
#pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t ks = ko + sub * 16u;
                    const uint32_t b0 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.s_k[kr][ks + t4 * 2u]));
                    const uint32_t b1 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.s_k[kr][ks + 8u + t4 * 2u]));
                    const uint32_t qi = ki * 2u + sub;
                    mma_m16n8k16_f16(t0, t1, t2, t3, qa16[qi][0], qa16[qi][1], qa16[qi][2], qa16[qi][3], b0, b1);
                }
#endif
                const float ksc0 = sm.kv.s_ksc4[c0][g];
                const float ksc1 = sm.kv.s_ksc4[c1][g];
                ps0[nb][0] = fmaf(t0, ksc0, ps0[nb][0]);
                ps0[nb][1] = fmaf(t1, ksc1, ps0[nb][1]);
                ps1[nb][0] = fmaf(t2, ksc0, ps1[nb][0]);
                ps1[nb][1] = fmaf(t3, ksc1, ps1[nb][1]);
            }
        }
#pragma unroll
        for (uint32_t nb = 0u; nb < 4u; ++nb) {
            const uint32_t c0 = nb * 8u + t4 * 2u;
            sm.kv.s_sp[d_grp][grp][c0 + 0u] = ps0[nb][0];
            sm.kv.s_sp[d_grp][grp][c0 + 1u] = ps0[nb][1];
            sm.kv.s_sp[d_grp][8u + grp][c0 + 0u] = ps1[nb][0];
            sm.kv.s_sp[d_grp][8u + grp][c0 + 1u] = ps1[nb][1];
        }
        __syncthreads();

        // Parallel online softmax with exact per-query membership bitmasks s_m0 / s_m1!
        if (d_grp < 2u) {
            const uint32_t q_slot = d_grp;
            const uint32_t row = q_slot * 8u + grp;
            const float qsc_w = (q_slot == 0u) ? qsc0 : qsc1;
            const uint32_t mq = (q_slot == 0u) ? sm.kv.s_m0 : sm.kv.s_m1;
            float sv[4][2];
            float rmax = -1e30f;
#pragma unroll
            for (uint32_t nb = 0u; nb < 4u; ++nb) {
                const uint32_t c0 = nb * 8u + t4 * 2u;
                const uint32_t c1 = c0 + 1u;
                const float s0 = (sm.kv.s_sp[0][row][c0] + sm.kv.s_sp[1][row][c0] +
                                  sm.kv.s_sp[2][row][c0] + sm.kv.s_sp[3][row][c0]) * qsc_w;
                const float s1 = (sm.kv.s_sp[0][row][c1] + sm.kv.s_sp[1][row][c1] +
                                  sm.kv.s_sp[2][row][c1] + sm.kv.s_sp[3][row][c1]) * qsc_w;
                sv[nb][0] = ((mq >> c0) & 1u) ? s0 : -1e30f;
                sv[nb][1] = ((mq >> c1) & 1u) ? s1 : -1e30f;
                rmax = fmaxf(rmax, fmaxf(sv[nb][0], sv[nb][1]));
            }
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            const bool has = (rmax > -1e29f);
            const float nm = has ? fmaxf(m_cur, rmax) : m_cur;
            const float alpha = has ? ((l_cur > 0.0f) ? __expf(m_cur - nm) : 0.0f) : 1.0f;
            float rsum = 0.0f;
#pragma unroll
            for (uint32_t nb = 0u; nb < 4u; ++nb) {
                const uint32_t c0 = nb * 8u + t4 * 2u;
                const uint32_t c1 = c0 + 1u;
                const float e0 = (has && ((mq >> c0) & 1u)) ? __expf(sv[nb][0] - nm) : 0.0f;
                const float e1 = (has && ((mq >> c1) & 1u)) ? __expf(sv[nb][1] - nm) : 0.0f;
                rsum += e0 + e1;
                sm.kv.s_sp[0][row][c0] = e0;
                sm.kv.s_sp[0][row][c1] = e1;
            }
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
            if (has) {
                l_cur = fmaf(l_cur, alpha, rsum);
                m_cur = nm;
            }
            if (t4 == 0u) sm.kv.s_al[row] = alpha;
        }
        __syncthreads();

        // PV via full 16x8x32 FP8 Tensor Cores (both step0 and step1 simultaneously, 0-way s_vt bank conflicts!).
        const float alpha0 = sm.kv.s_al[grp];
        const float alpha1 = sm.kv.s_al[8u + grp];
#pragma unroll
        for (uint32_t g2 = 0u; g2 < 2u; ++g2) {
            const uint32_t g = d_grp * 2u + g2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
            const uint32_t k0 = t4 * 4u;
            const uint32_t k1 = 16u + t4 * 4u;
            float p0a[4], p0b[4], p1a[4], p1b[4];
            float pmax0 = 0.0f, pmax1 = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float vsc0 = sm.kv.s_vsc4[k0 + j][g];
                const float vsc1 = sm.kv.s_vsc4[k1 + j][g];
                p0a[j] = sm.kv.s_sp[0][grp][k0 + j] * vsc0;
                p0b[j] = sm.kv.s_sp[0][grp][k1 + j] * vsc1;
                p1a[j] = sm.kv.s_sp[0][8u + grp][k0 + j] * vsc0;
                p1b[j] = sm.kv.s_sp[0][8u + grp][k1 + j] * vsc1;
                pmax0 = fmaxf(pmax0, fmaxf(p0a[j], p0b[j]));
                pmax1 = fmaxf(pmax1, fmaxf(p1a[j], p1b[j]));
            }
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 1));
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 2));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 1));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 2));
            const float psc0 = fmaxf(pmax0 * (1.0f / 448.0f), 1e-12f);
            const float inv_p0 = (pmax0 > 0.0f) ? (1.0f / psc0) : 0.0f;
            const float psc1 = fmaxf(pmax1 * (1.0f / 448.0f), 1e-12f);
            const float inv_p1 = (pmax1 > 0.0f) ? (1.0f / psc1) : 0.0f;
            const uint32_t pa0 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0a[0] * inv_p0, p0a[1] * inv_p0)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0a[2] * inv_p0, p0a[3] * inv_p0)) << 16);
            const uint32_t pa2 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0b[0] * inv_p0, p0b[1] * inv_p0)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0b[2] * inv_p0, p0b[3] * inv_p0)) << 16);
            const uint32_t pa1 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1a[0] * inv_p1, p1a[1] * inv_p1)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1a[2] * inv_p1, p1a[3] * inv_p1)) << 16);
            const uint32_t pa3 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1b[0] * inv_p1, p1b[1] * inv_p1)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1b[2] * inv_p1, p1b[3] * inv_p1)) << 16);
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t dt = g2 * 4u + sub;
                const uint32_t dv = dt * 8u + grp;
                const uint32_t b0 = sm.kv.s_vt[d_grp][dv * 8u + qsa_vt_col_swiz(dv, t4)];
                const uint32_t b1 = sm.kv.s_vt[d_grp][dv * 8u + qsa_vt_col_swiz(dv, 4u + t4)];
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                mma_m16n8k32_fp8<UseQmmaSf>(t0, t1, t2, t3, pa0, pa1, pa2, pa3, b0, b1);
                o0[dt][0] = fmaf(t0, psc0, o0[dt][0] * alpha0);
                o0[dt][1] = fmaf(t1, psc0, o0[dt][1] * alpha0);
                o1[dt][0] = fmaf(t2, psc1, o1[dt][0] * alpha1);
                o1[dt][1] = fmaf(t3, psc1, o1[dt][1] * alpha1);
            }
#else
            float pv0[2][4], pv1[2][4];
            float pmax0 = 0.0f, pmax1 = 0.0f;
#pragma unroll
            for (uint32_t sk = 0u; sk < 2u; ++sk) {
                const uint32_t ka = sk * 16u + t4 * 2u;
                const uint32_t kb = sk * 16u + 8u + t4 * 2u;
                const float va0 = sm.kv.s_vsc4[ka + 0u][g];
                const float va1 = sm.kv.s_vsc4[ka + 1u][g];
                const float vb0 = sm.kv.s_vsc4[kb + 0u][g];
                const float vb1 = sm.kv.s_vsc4[kb + 1u][g];
                pv0[sk][0] = sm.kv.s_sp[0][grp][ka + 0u] * va0;
                pv0[sk][1] = sm.kv.s_sp[0][grp][ka + 1u] * va1;
                pv0[sk][2] = sm.kv.s_sp[0][grp][kb + 0u] * vb0;
                pv0[sk][3] = sm.kv.s_sp[0][grp][kb + 1u] * vb1;
                pv1[sk][0] = sm.kv.s_sp[0][8u + grp][ka + 0u] * va0;
                pv1[sk][1] = sm.kv.s_sp[0][8u + grp][ka + 1u] * va1;
                pv1[sk][2] = sm.kv.s_sp[0][8u + grp][kb + 0u] * vb0;
                pv1[sk][3] = sm.kv.s_sp[0][8u + grp][kb + 1u] * vb1;
                pmax0 = fmaxf(pmax0, fmaxf(fmaxf(pv0[sk][0], pv0[sk][1]), fmaxf(pv0[sk][2], pv0[sk][3])));
                pmax1 = fmaxf(pmax1, fmaxf(fmaxf(pv1[sk][0], pv1[sk][1]), fmaxf(pv1[sk][2], pv1[sk][3])));
            }
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 1));
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 2));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 1));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 2));
            const float psc0 = fmaxf(pmax0 * (1.0f / 256.0f), 1e-12f);
            const float inv_p0 = (pmax0 > 0.0f) ? (1.0f / psc0) : 0.0f;
            const float psc1 = fmaxf(pmax1 * (1.0f / 256.0f), 1e-12f);
            const float inv_p1 = (pmax1 > 0.0f) ? (1.0f / psc1) : 0.0f;
            uint32_t pa16[2][4];
#pragma unroll
            for (uint32_t sk = 0u; sk < 2u; ++sk) {
                pa16[sk][0] = pack_f32x2_f16x2_u32(pv0[sk][0] * inv_p0, pv0[sk][1] * inv_p0);
                pa16[sk][1] = pack_f32x2_f16x2_u32(pv1[sk][0] * inv_p1, pv1[sk][1] * inv_p1);
                pa16[sk][2] = pack_f32x2_f16x2_u32(pv0[sk][2] * inv_p0, pv0[sk][3] * inv_p0);
                pa16[sk][3] = pack_f32x2_f16x2_u32(pv1[sk][2] * inv_p1, pv1[sk][3] * inv_p1);
            }
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t dt = g2 * 4u + sub;
                const uint32_t dv = dt * 8u + grp;
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#pragma unroll
                for (uint32_t sk = 0u; sk < 2u; ++sk) {
                    const uint32_t w_lo = sm.kv.s_vt[d_grp][dv * 8u + qsa_vt_col_swiz(dv, sk * 4u + (t4 >> 1))];
                    const uint32_t w_hi = sm.kv.s_vt[d_grp][dv * 8u + qsa_vt_col_swiz(dv, sk * 4u + 2u + (t4 >> 1))];
                    const uint16_t h_lo = (t4 & 1u) ? static_cast<uint16_t>(w_lo >> 16) : static_cast<uint16_t>(w_lo & 0xFFFFu);
                    const uint16_t h_hi = (t4 & 1u) ? static_cast<uint16_t>(w_hi >> 16) : static_cast<uint16_t>(w_hi & 0xFFFFu);
                    const uint32_t b0 = fp8x2_to_f16x2_u32(h_lo);
                    const uint32_t b1 = fp8x2_to_f16x2_u32(h_hi);
                    mma_m16n8k16_f16(t0, t1, t2, t3, pa16[sk][0], pa16[sk][1], pa16[sk][2], pa16[sk][3], b0, b1);
                }
                o0[dt][0] = fmaf(t0, psc0, o0[dt][0] * alpha0);
                o0[dt][1] = fmaf(t1, psc0, o0[dt][1] * alpha0);
                o1[dt][0] = fmaf(t2, psc1, o1[dt][0] * alpha1);
                o1[dt][1] = fmaf(t3, psc1, o1[dt][1] * alpha1);
            }
#endif
        }
        __syncthreads();
    }

    // 2. Direct fused normalization + sigmoid gate into out_all.
    if (d_grp < 2u && t4 == 0u) {
        s_inv_l[d_grp * 8u + grp] = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    }
    __syncthreads();
    const float inv_l0 = s_inv_l[grp];
    const float inv_l1 = s_inv_l[8u + grp];
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        const uint32_t d0 = d_grp * 64u + dt * 8u + t4 * 2u;
        sm.s_out[grp][d0 + 0u] = o0[dt][0] * inv_l0;
        sm.s_out[grp][d0 + 1u] = o0[dt][1] * inv_l0;
        if (has_q1) {
            sm.s_out[8u + grp][d0 + 0u] = o1[dt][0] * inv_l1;
            sm.s_out[8u + grp][d0 + 1u] = o1[dt][1] * inv_l1;
        }
    }
    __syncthreads();
    const uint32_t n_rows = has_q1 ? 16u : 8u;
    for (uint32_t r = d_grp; r < n_rows; r += 4u) {
        const uint32_t q_slot = r >> 3;
        const uint32_t h_loc = r & 7u;
        const uint32_t st = step0 + q_slot;
        const uint32_t h_abs = kvh * 8u + h_loc;
        const float* gate_ptr = q_full_all + (static_cast<size_t>(st) * h_q + h_abs) * 512u + 256u;
        float* dst = out_all + (static_cast<size_t>(st) * h_q + h_abs) * 256u;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t d = j * 32u + lane;
            dst[d] = sm.s_out[r][d] * sigmoidf(gate_ptr[d]);
        }
    }
}

// Prefill Sparse/Mixed INT4 Tensor-Core Attention + Direct Fused Sigmoid Gate!
// Eliminates split_scratch write+read (1.38 GB saved per 8.4K prompt) and reduce launch,
// removes V transpose local-memory spill, and runs at 4 CTAs/SM (__launch_bounds__(128, 4)).
// Grid: (h_kv, batch), Block: 128.
__global__ void __launch_bounds__(128, 4)
qsa_prefill_sparse_i4_tc_fused_kernel(const float* __restrict__ q_all,
                                      const int8_t* __restrict__ k_cache,
                                      const uint16_t* __restrict__ k_scales,
                                      const int8_t* __restrict__ v_cache,
                                      const uint16_t* __restrict__ v_scales,
                                      const float* __restrict__ q_full_all,
                                      float* __restrict__ out_all,
                                      int32_t base_pos,
                                      uint32_t h_q,
                                      uint32_t h_kv,
                                      const int32_t* __restrict__ selected_cells_batch,
                                      int32_t budget,
                                      QsaKvView kv) {
    union QsaSparseFusedSmem {
        alignas(16) uint8_t s_q_init[8][256];      //  2,048 B
        struct {
            alignas(16) uint8_t s_k[32][256];      //  8,192 B
            alignas(16) uint8_t s_vt[4][64][36];   //  9,216 B
            alignas(16) float s_sp[4][8][33];      //  4,224 B
            alignas(16) float s_al[8];             //     32 B
            alignas(16) float s_ksc4[32][8];       //  1,024 B
            alignas(16) float s_vsc4[32][8];       //  1,024 B
        } kv;                                      // 23,712 B
        alignas(16) float s_out[8][256];           //  8,192 B
    };
    static_assert(sizeof(QsaSparseFusedSmem) <= 24576u, "QsaSparseFusedSmem must fit 4 CTAs/SM in 99 KiB SMEM");
    __shared__ QsaSparseFusedSmem sm;
    __shared__ float s_qsc[8];
    __shared__ float s_inv_l[8];

    const uint32_t kvh = blockIdx.x;
    const uint32_t step = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t d_grp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t t4 = lane & 3u;

    const int32_t seq_len = base_pos + static_cast<int32_t>(step) + 1;
    const bool use_sparse = (selected_cells_batch != nullptr && budget > 0 && seq_len > budget);
    const int32_t* sel = use_sparse ? (selected_cells_batch + static_cast<size_t>(step) * static_cast<uint32_t>(budget))
                                    : nullptr;
    const int32_t total_tail = seq_len & 3;
    const int32_t n_toks = use_sparse ? (((budget - total_tail) & ~3) + total_tail) : seq_len;
    if (n_toks <= 0) return;

    // 0. Quantize all 8 GQA Q heads for this (step, kvh) to FP8-E4M3.
    for (uint32_t h_loc = d_grp; h_loc < 8u; h_loc += 4u) {
        const uint32_t h_abs = kvh * 8u + h_loc;
        const float* qp = q_all + (static_cast<size_t>(step) * h_q + h_abs) * 256u + lane * 8u;
        const float4 q0 = *reinterpret_cast<const float4*>(qp);
        const float4 q1 = *reinterpret_cast<const float4*>(qp + 4u);
        float qm = fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w)));
        qm = fmaxf(qm, fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
        qm = warp_max(qm);
        const float qsc = fmaxf(qm * (1.0f / 448.0f), 1e-12f);
        const float inv = 1.0f / qsc;
        const uint16_t p0 = f32x2_to_fp8x2_u16(q0.x * inv, q0.y * inv);
        const uint16_t p1 = f32x2_to_fp8x2_u16(q0.z * inv, q0.w * inv);
        const uint16_t p2 = f32x2_to_fp8x2_u16(q1.x * inv, q1.y * inv);
        const uint16_t p3 = f32x2_to_fp8x2_u16(q1.z * inv, q1.w * inv);
        *reinterpret_cast<uint2*>(&sm.s_q_init[h_loc][lane * 8u]) =
            make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                       static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
        if (lane == 0u) s_qsc[h_loc] = qsc;
    }
    __syncthreads();

    constexpr float kAttnScale = 0.0625f;
    const float qsc = s_qsc[grp] * kAttnScale;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t qa[2][2];
#pragma unroll
    for (uint32_t ki = 0u; ki < 2u; ++ki) {
        const uint32_t ko = d_grp * 64u + ki * 32u;
        qa[ki][0] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[grp][ko + t4 * 4u]);
        qa[ki][1] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[grp][ko + 16u + t4 * 4u]);
    }
#else
    uint32_t qa16[4][2];
#pragma unroll
    for (uint32_t ki = 0u; ki < 4u; ++ki) {
        const uint32_t ko = d_grp * 64u + ki * 16u;
        qa16[ki][0] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[grp][ko + t4 * 2u]));
        qa16[ki][1] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[grp][ko + 8u + t4 * 2u]));
    }
#endif
    __syncthreads();

    float m_cur = -1e30f;
    float l_cur = 0.0f;
    float o[8][2];
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        o[dt][0] = 0.0f;
        o[dt][1] = 0.0f;
    }

    const uint32_t d_w4 = lane >> 3;
    const uint32_t d_loc0 = (lane & 7u) * 8u;

    for (int32_t off = 0; off < n_toks; off += 32) {
        const int32_t n_t = min(32, n_toks - off);
#pragma unroll
        for (int32_t step_l = 0; step_l < 8; ++step_l) {
            const int32_t t_loc = static_cast<int32_t>(d_grp) + step_l * 4;
            if (t_loc < n_t) {
                const int32_t idx = off + t_loc;
                const int32_t t = (sel != nullptr) ? sel[idx] : idx;
                const uint8_t* k_row_ptr;
                const uint16_t* ks_ptr;
                const uint8_t* v_row_ptr;
                const uint16_t* vs_ptr;
                if (kv.pages != nullptr) {
                    const uint32_t ut = static_cast<uint32_t>(t);
                    const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
                    const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kvh;
                    k_row_ptr = pg + QsaKvView::kQ4KDataOff + row_idx * 128u;
                    ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4KScaleOff) + row_idx * 8u;
                    v_row_ptr = pg + QsaKvView::kQ4VDataOff + row_idx * 128u;
                    vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4VScaleOff) + row_idx * 8u;
                } else {
                    const size_t row_idx = static_cast<size_t>(t) * h_kv + kvh;
                    k_row_ptr = reinterpret_cast<const uint8_t*>(k_cache) + row_idx * 128u;
                    ks_ptr = k_scales + row_idx * 8u;
                    v_row_ptr = reinterpret_cast<const uint8_t*>(v_cache) + row_idx * 128u;
                    vs_ptr = v_scales + row_idx * 8u;
                }
                const uint32_t pk = reinterpret_cast<const uint32_t*>(k_row_ptr)[lane];
                *reinterpret_cast<uint2*>(&sm.kv.s_k[t_loc][lane * 8u]) =
                    make_uint2(int4x4_to_fp8x4(pk & 0xFFFFu), int4x4_to_fp8x4(pk >> 16));
                const uint32_t pv = reinterpret_cast<const uint32_t*>(v_row_ptr)[lane];
                const uint32_t v0 = int4x4_to_fp8x4(pv & 0xFFFFu);
                const uint32_t v1 = int4x4_to_fp8x4(pv >> 16);
                sm.kv.s_vt[d_w4][d_loc0 + 0u][t_loc] = static_cast<uint8_t>(v0 & 0xFFu);
                sm.kv.s_vt[d_w4][d_loc0 + 1u][t_loc] = static_cast<uint8_t>((v0 >> 8) & 0xFFu);
                sm.kv.s_vt[d_w4][d_loc0 + 2u][t_loc] = static_cast<uint8_t>((v0 >> 16) & 0xFFu);
                sm.kv.s_vt[d_w4][d_loc0 + 3u][t_loc] = static_cast<uint8_t>(v0 >> 24);
                sm.kv.s_vt[d_w4][d_loc0 + 4u][t_loc] = static_cast<uint8_t>(v1 & 0xFFu);
                sm.kv.s_vt[d_w4][d_loc0 + 5u][t_loc] = static_cast<uint8_t>((v1 >> 8) & 0xFFu);
                sm.kv.s_vt[d_w4][d_loc0 + 6u][t_loc] = static_cast<uint8_t>((v1 >> 16) & 0xFFu);
                sm.kv.s_vt[d_w4][d_loc0 + 7u][t_loc] = static_cast<uint8_t>(v1 >> 24);
                if (lane < 8u) {
                    sm.kv.s_ksc4[t_loc][lane] = f16_to_f32(ks_ptr[lane]);
                    sm.kv.s_vsc4[t_loc][lane] = f16_to_f32(vs_ptr[lane]);
                }
            } else {
                *reinterpret_cast<uint2*>(&sm.kv.s_k[t_loc][lane * 8u]) = make_uint2(0u, 0u);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    sm.kv.s_vt[d_w4][d_loc0 + j][t_loc] = 0u;
                }
                if (lane < 8u) {
                    sm.kv.s_ksc4[t_loc][lane] = 0.0f;
                    sm.kv.s_vsc4[t_loc][lane] = 0.0f;
                }
            }
        }
        __syncthreads();

        float ps[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
#pragma unroll
        for (uint32_t ki = 0u; ki < 2u; ++ki) {
            const uint32_t ko = d_grp * 64u + ki * 32u;
            const uint32_t g = d_grp * 2u + ki;
#pragma unroll
            for (uint32_t nb = 0u; nb < 4u; ++nb) {
                const uint32_t kr = nb * 8u + grp;
                const uint32_t c0 = nb * 8u + t4 * 2u;
                const uint32_t c1 = c0 + 1u;
                float t0 = 0.0f, t1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[kr][ko + t4 * 4u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[kr][ko + 16u + t4 * 4u]);
                mma_m16n8k32_fp8(t0, t1, d2, d3, qa[ki][0], 0u, qa[ki][1], 0u, b0, b1);
#else
#pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t ks = ko + sub * 16u;
                    const uint32_t b0 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.s_k[kr][ks + t4 * 2u]));
                    const uint32_t b1 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.s_k[kr][ks + 8u + t4 * 2u]));
                    mma_m16n8k16_f16(t0, t1, d2, d3, qa16[ki * 2u + sub][0], 0u, qa16[ki * 2u + sub][1], 0u, b0, b1);
                }
#endif
                ps[nb][0] = fmaf(t0, sm.kv.s_ksc4[c0][g], ps[nb][0]);
                ps[nb][1] = fmaf(t1, sm.kv.s_ksc4[c1][g], ps[nb][1]);
            }
        }
#pragma unroll
        for (uint32_t nb = 0u; nb < 4u; ++nb) {
            const uint32_t c0 = nb * 8u + t4 * 2u;
            sm.kv.s_sp[d_grp][grp][c0 + 0u] = ps[nb][0];
            sm.kv.s_sp[d_grp][grp][c0 + 1u] = ps[nb][1];
        }
        __syncthreads();

        if (d_grp == 0u) {
            float sv[4][2];
            float rmax = -1e30f;
#pragma unroll
            for (uint32_t nb = 0u; nb < 4u; ++nb) {
                const uint32_t c0 = nb * 8u + t4 * 2u;
                const uint32_t c1 = c0 + 1u;
                const float s0 = (sm.kv.s_sp[0][grp][c0] + sm.kv.s_sp[1][grp][c0] +
                                  sm.kv.s_sp[2][grp][c0] + sm.kv.s_sp[3][grp][c0]) * qsc;
                const float s1 = (sm.kv.s_sp[0][grp][c1] + sm.kv.s_sp[1][grp][c1] +
                                  sm.kv.s_sp[2][grp][c1] + sm.kv.s_sp[3][grp][c1]) * qsc;
                sv[nb][0] = (static_cast<int32_t>(c0) < n_t) ? s0 : -1e30f;
                sv[nb][1] = (static_cast<int32_t>(c1) < n_t) ? s1 : -1e30f;
                rmax = fmaxf(rmax, fmaxf(sv[nb][0], sv[nb][1]));
            }
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            const bool has = (rmax > -1e29f);
            const float nm = has ? fmaxf(m_cur, rmax) : m_cur;
            const float alpha = has ? ((l_cur > 0.0f) ? __expf(m_cur - nm) : 0.0f) : 1.0f;
            float rsum = 0.0f;
#pragma unroll
            for (uint32_t nb = 0u; nb < 4u; ++nb) {
                const uint32_t c0 = nb * 8u + t4 * 2u;
                const uint32_t c1 = c0 + 1u;
                const float e0 = (has && static_cast<int32_t>(c0) < n_t) ? __expf(sv[nb][0] - nm) : 0.0f;
                const float e1 = (has && static_cast<int32_t>(c1) < n_t) ? __expf(sv[nb][1] - nm) : 0.0f;
                rsum += e0 + e1;
                sm.kv.s_sp[0][grp][c0] = e0;
                sm.kv.s_sp[0][grp][c1] = e1;
            }
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
            if (has) {
                l_cur = fmaf(l_cur, alpha, rsum);
                m_cur = nm;
            }
            if (t4 == 0u) sm.kv.s_al[grp] = alpha;
        }
        __syncthreads();

        const float alpha = sm.kv.s_al[grp];
#pragma unroll
        for (uint32_t g2 = 0u; g2 < 2u; ++g2) {
            const uint32_t g = d_grp * 2u + g2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
            const uint32_t k0 = t4 * 4u;
            const uint32_t k1 = 16u + t4 * 4u;
            float p0[4], p1[4];
            float pmax = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                p0[j] = sm.kv.s_sp[0][grp][k0 + j] * sm.kv.s_vsc4[k0 + j][g];
                p1[j] = sm.kv.s_sp[0][grp][k1 + j] * sm.kv.s_vsc4[k1 + j][g];
                pmax = fmaxf(pmax, fmaxf(p0[j], p1[j]));
            }
            pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 1));
            pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 2));
            const float psc = fmaxf(pmax * (1.0f / 448.0f), 1e-12f);
            const float inv_p = (pmax > 0.0f) ? (1.0f / psc) : 0.0f;
            const uint32_t pa0 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0[0] * inv_p, p0[1] * inv_p)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0[2] * inv_p, p0[3] * inv_p)) << 16);
            const uint32_t pa2 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1[0] * inv_p, p1[1] * inv_p)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1[2] * inv_p, p1[3] * inv_p)) << 16);
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t dt = g2 * 4u + sub;
                const uint32_t dv = dt * 8u + grp;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_vt[d_grp][dv][t4 * 4u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_vt[d_grp][dv][16u + t4 * 4u]);
                float t0 = 0.0f, t1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                mma_m16n8k32_fp8(t0, t1, d2, d3, pa0, 0u, pa2, 0u, b0, b1);
                o[dt][0] = fmaf(t0, psc, o[dt][0] * alpha);
                o[dt][1] = fmaf(t1, psc, o[dt][1] * alpha);
            }
#else
            float pv_f[2][4];
            float pmax = 0.0f;
#pragma unroll
            for (uint32_t sk = 0u; sk < 2u; ++sk) {
                const uint32_t ka = sk * 16u + t4 * 2u;
                const uint32_t kb = sk * 16u + 8u + t4 * 2u;
                pv_f[sk][0] = sm.kv.s_sp[0][grp][ka + 0u] * sm.kv.s_vsc4[ka + 0u][g];
                pv_f[sk][1] = sm.kv.s_sp[0][grp][ka + 1u] * sm.kv.s_vsc4[ka + 1u][g];
                pv_f[sk][2] = sm.kv.s_sp[0][grp][kb + 0u] * sm.kv.s_vsc4[kb + 0u][g];
                pv_f[sk][3] = sm.kv.s_sp[0][grp][kb + 1u] * sm.kv.s_vsc4[kb + 1u][g];
                pmax = fmaxf(pmax, fmaxf(fmaxf(pv_f[sk][0], pv_f[sk][1]), fmaxf(pv_f[sk][2], pv_f[sk][3])));
            }
            pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 1));
            pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 2));
            const float psc = fmaxf(pmax * (1.0f / 256.0f), 1e-12f);
            const float inv_p = (pmax > 0.0f) ? (1.0f / psc) : 0.0f;
            uint32_t pa16[2][2];
#pragma unroll
            for (uint32_t sk = 0u; sk < 2u; ++sk) {
                pa16[sk][0] = pack_f32x2_f16x2_u32(pv_f[sk][0] * inv_p, pv_f[sk][1] * inv_p);
                pa16[sk][1] = pack_f32x2_f16x2_u32(pv_f[sk][2] * inv_p, pv_f[sk][3] * inv_p);
            }
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t dt = g2 * 4u + sub;
                const uint32_t dv = dt * 8u + grp;
                float t0 = 0.0f, t1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
                for (uint32_t sk = 0u; sk < 2u; ++sk) {
                    const uint32_t ka = sk * 16u + t4 * 2u;
                    const uint32_t kb = sk * 16u + 8u + t4 * 2u;
                    const uint32_t b0 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.s_vt[d_grp][dv][ka]));
                    const uint32_t b1 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.s_vt[d_grp][dv][kb]));
                    mma_m16n8k16_f16(t0, t1, d2, d3, pa16[sk][0], 0u, pa16[sk][1], 0u, b0, b1);
                }
                o[dt][0] = fmaf(t0, psc, o[dt][0] * alpha);
                o[dt][1] = fmaf(t1, psc, o[dt][1] * alpha);
            }
#endif
        }
        __syncthreads();
    }

    if (d_grp == 0u && t4 == 0u) {
        s_inv_l[grp] = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    }
    __syncthreads();
    const float inv_l = s_inv_l[grp];
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        const uint32_t d0 = d_grp * 64u + dt * 8u + t4 * 2u;
        sm.s_out[grp][d0 + 0u] = o[dt][0] * inv_l;
        sm.s_out[grp][d0 + 1u] = o[dt][1] * inv_l;
    }
    __syncthreads();
    for (uint32_t h_loc = d_grp; h_loc < 8u; h_loc += 4u) {
        const uint32_t h_abs = kvh * 8u + h_loc;
        const float* gate_ptr = q_full_all + (static_cast<size_t>(step) * h_q + h_abs) * 512u + 256u;
        float* dst = out_all + (static_cast<size_t>(step) * h_q + h_abs) * 256u;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t d = j * 32u + lane;
            dst[d] = sm.s_out[h_loc][d] * sigmoidf(gate_ptr[d]);
        }
    }
}

// Phase 8A: 4-Query-per-CTA Dense INT4-KV FP8-TC Attention + Fused Sigmoid Output Gate!
// 256 threads = 8 warps = 2 Q-groups (2 tokens = 16 Q rows each) x 4 D-warps (64 dims each).
// Shares ONE unioned s_k/s_vt tile across 4 consecutive queries (32 Q heads = 2x less KV load & dequant vs 2Q/CTA!),
// 1 block per warp (no inner step_b loop), 1 LDG.128 scale load/block, software-pipelined K & V prefetch,
// 8-warp parallel softmax (exp2f), and chunk-size-independent [0, 32, 64, ...] tiling!
// Grid: (h_kv, (batch + 3) / 4), Block: 256.
template <bool Fp8Q, bool Bf16GateOut, bool UseQmmaSf = true>
__global__ void __launch_bounds__(256, 2)
qsa_prefill_dense_i4_tc_4q_kernel(const void* __restrict__ q_in,
                                  const float* __restrict__ q_sc_in,
                                  const int8_t* __restrict__ k_cache,
                                  const uint16_t* __restrict__ k_scales,
                                  const int8_t* __restrict__ v_cache,
                                  const uint16_t* __restrict__ v_scales,
                                  const void* __restrict__ q_full_in,
                                  void* __restrict__ out_in,
                                  int32_t base_pos,
                                  uint32_t batch,
                                  uint32_t h_q,
                                  uint32_t h_kv,
                                  QsaKvView kv) {
    union QsaDense4QSmem {
        alignas(16) uint8_t s_q_init[32][256];      //  8,192 B (only used if !Fp8Q)
        struct {
            union {
                alignas(16) uint8_t s_k[32][272];   //  8,704 B (0-way bank conflicts!)
                alignas(16) uint32_t s_vt[4][520];  //  8,320 B (0-way bank-conflict swizzled V^T!)
            } kv_tile;                              //  8,704 B
            alignas(16) float s_sp[2][4][16][33];   // 16,896 B (2 Q-groups x 4 D-warps x 16 rows x 33)
            alignas(16) float s_al[32];             //    128 B
            alignas(16) uint16_t s_ksc[32][8];      //    512 B (FP16 scales -> 16B aligned rows!)
            alignas(16) uint16_t s_vsc[32][8];      //    512 B
        } kv;                                       // 26,752 B
        alignas(16) float s_out[16][256];           // 16,384 B (two sequential 16-row epilogue passes)
    };
    static_assert(sizeof(QsaDense4QSmem) <= 27648u, "QsaDense4QSmem must fit 3 CTAs/SM in 99 KiB SMEM");
    __shared__ QsaDense4QSmem sm;
    __shared__ float s_qsc[32];
    __shared__ float s_inv_l[32];

    const uint32_t kvh = blockIdx.x;
    const uint32_t step_base = blockIdx.y * 4u;
    if (step_base >= batch) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;       // 0..7
    const uint32_t q_grp = wid >> 2;     // 0 or 1
    const uint32_t d_grp = wid & 3u;     // 0..3 (64 dims each)
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;      // 0..7 (GQA head)
    const uint32_t t4 = lane & 3u;
    const uint32_t h_sub = lane >> 3;    // 0..3 (4-warp softmax head)
    const uint32_t t8 = lane & 7u;       // 0..7 (4-warp softmax col)

    const uint32_t step_a = step_base + q_grp * 2u;
    const uint32_t step_b = step_a + 1u;
    const bool has_a = (step_a < batch);
    const bool has_b = (step_b < batch);

    const int32_t seq_len_a = has_a ? (base_pos + static_cast<int32_t>(step_a) + 1) : 0;
    const int32_t seq_len_b = has_b ? (base_pos + static_cast<int32_t>(step_b) + 1) : 0;
    const uint32_t last_step = min(batch - 1u, step_base + 3u);
    const int32_t n_toks = base_pos + static_cast<int32_t>(last_step) + 1;
    if (n_toks <= 0) return;

    constexpr float kAttnScaleLog2 = 0.0625f * 1.4426950408889634f;  // log2(e) / sqrt(256)

    // 0. Load pre-quantized FP8 Q directly into registers (0 SMEM/barriers!) or quantize FP32 Q.
    const uint32_t sm_row = d_grp * 4u + h_sub;  // 0..15 within q_grp
    const bool sm_is_b = (d_grp >= 2u);
    const uint32_t sm_step = sm_is_b ? step_b : step_a;
    const bool sm_has = sm_is_b ? has_b : has_a;
    const uint32_t sm_h_abs = kvh * 8u + (d_grp & 1u) * 4u + h_sub;
    const int32_t sm_seq_len = sm_is_b ? seq_len_b : seq_len_a;
    float sm_qsc = 0.0f;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t qa[2][4];
#else
    uint32_t qa16[4][4];
#endif

    if constexpr (Fp8Q) {
        const auto* q_fp8_all = static_cast<const uint8_t*>(q_in);
        const uint32_t h_abs = kvh * 8u + grp;
        const uint8_t* qp_a = has_a ? (q_fp8_all + (static_cast<size_t>(step_a) * h_q + h_abs) * 256u) : nullptr;
        const uint8_t* qp_b = has_b ? (q_fp8_all + (static_cast<size_t>(step_b) * h_q + h_abs) * 256u) : nullptr;
        sm_qsc = sm_has ? (q_sc_in[static_cast<size_t>(sm_step) * h_q + sm_h_abs] * kAttnScaleLog2) : 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#pragma unroll
        for (uint32_t ki = 0u; ki < 2u; ++ki) {
            const uint32_t ko = d_grp * 64u + ki * 32u;
            qa[ki][0] = has_a ? *reinterpret_cast<const uint32_t*>(qp_a + ko + t4 * 4u) : 0u;
            qa[ki][1] = has_b ? *reinterpret_cast<const uint32_t*>(qp_b + ko + t4 * 4u) : 0u;
            qa[ki][2] = has_a ? *reinterpret_cast<const uint32_t*>(qp_a + ko + 16u + t4 * 4u) : 0u;
            qa[ki][3] = has_b ? *reinterpret_cast<const uint32_t*>(qp_b + ko + 16u + t4 * 4u) : 0u;
        }
#else
#pragma unroll
        for (uint32_t ki = 0u; ki < 4u; ++ki) {
            const uint32_t ko = d_grp * 64u + ki * 16u;
            qa16[ki][0] = has_a ? fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(qp_a + ko + t4 * 2u)) : 0u;
            qa16[ki][1] = has_b ? fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(qp_b + ko + t4 * 2u)) : 0u;
            qa16[ki][2] = has_a ? fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(qp_a + ko + 8u + t4 * 2u)) : 0u;
            qa16[ki][3] = has_b ? fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(qp_b + ko + 8u + t4 * 2u)) : 0u;
        }
#endif
    } else {
        const auto* q_all = static_cast<const float*>(q_in);
        for (uint32_t r = wid; r < 32u; r += 8u) {
            const uint32_t q_slot = r >> 3;
            const uint32_t h_loc = r & 7u;
            const uint32_t st = step_base + q_slot;
            if (st < batch) {
                const uint32_t h_abs = kvh * 8u + h_loc;
                const float* qp = q_all + (static_cast<size_t>(st) * h_q + h_abs) * 256u + lane * 8u;
                const float4 q0 = *reinterpret_cast<const float4*>(qp);
                const float4 q1 = *reinterpret_cast<const float4*>(qp + 4u);
                float qm = fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w)));
                qm = fmaxf(qm, fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
                qm = warp_max(qm);
                const float qsc = fmaxf(qm * (1.0f / 448.0f), 1e-12f);
                const float inv = 1.0f / qsc;
                const uint16_t p0 = f32x2_to_fp8x2_u16(q0.x * inv, q0.y * inv);
                const uint16_t p1 = f32x2_to_fp8x2_u16(q0.z * inv, q0.w * inv);
                const uint16_t p2 = f32x2_to_fp8x2_u16(q1.x * inv, q1.y * inv);
                const uint16_t p3 = f32x2_to_fp8x2_u16(q1.z * inv, q1.w * inv);
                *reinterpret_cast<uint2*>(&sm.s_q_init[r][lane * 8u]) =
                    make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                               static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
                if (lane == 0u) s_qsc[r] = qsc;
            } else {
                *reinterpret_cast<uint2*>(&sm.s_q_init[r][lane * 8u]) = make_uint2(0u, 0u);
                if (lane == 0u) s_qsc[r] = 0.0f;
            }
        }
        __syncthreads();
        sm_qsc = s_qsc[q_grp * 16u + sm_row] * kAttnScaleLog2;
        const uint32_t r_a = q_grp * 16u + grp;
        const uint32_t r_b = q_grp * 16u + 8u + grp;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#pragma unroll
        for (uint32_t ki = 0u; ki < 2u; ++ki) {
            const uint32_t ko = d_grp * 64u + ki * 32u;
            qa[ki][0] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[r_a][ko + t4 * 4u]);
            qa[ki][1] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[r_b][ko + t4 * 4u]);
            qa[ki][2] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[r_a][ko + 16u + t4 * 4u]);
            qa[ki][3] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[r_b][ko + 16u + t4 * 4u]);
        }
#else
#pragma unroll
        for (uint32_t ki = 0u; ki < 4u; ++ki) {
            const uint32_t ko = d_grp * 64u + ki * 16u;
            qa16[ki][0] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[r_a][ko + t4 * 2u]));
            qa16[ki][1] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[r_b][ko + t4 * 2u]));
            qa16[ki][2] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[r_a][ko + 8u + t4 * 2u]));
            qa16[ki][3] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[r_b][ko + 8u + t4 * 2u]));
        }
#endif
        __syncthreads();
    }

    float m_cur = -1e30f;
    float l_cur = 0.0f;
    float o0[8][2];
    float o1[8][2];
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        o0[dt][0] = 0.0f; o0[dt][1] = 0.0f;
        o1[dt][0] = 0.0f; o1[dt][1] = 0.0f;
    }

    const uint32_t d_w4 = lane >> 3;
    const uint32_t d_loc0 = (lane & 7u) * 8u;
    uint32_t* vt_dst = &sm.kv.kv_tile.s_vt[d_w4][0];
    const uint32_t b_idx = wid;
    const int32_t t_base = static_cast<int32_t>(b_idx * 4u);

    auto load_k_blk = [&](int32_t off_tile, uint32_t pk_out[4], uint4& ksc_out) {
        const int32_t abs_base = off_tile + t_base;
        if (abs_base < n_toks) {
            const uint8_t* pg = (kv.pages != nullptr)
                                    ? kv_layer_page_ro(kv, static_cast<uint32_t>(abs_base) >> QsaKvView::kPageShift)
                                    : nullptr;
            const uint8_t* k_base = pg ? (pg + QsaKvView::kQ4KDataOff) : reinterpret_cast<const uint8_t*>(k_cache);
            const uint16_t* ks_base = pg ? reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4KScaleOff) : k_scales;
#pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
                const int32_t t = abs_base + j;
                if (t < n_toks) {
                    const size_t ridx = static_cast<size_t>(pg ? (static_cast<uint32_t>(t) & QsaKvView::kPageMask)
                                                               : static_cast<uint32_t>(t)) * h_kv + kvh;
                    pk_out[j] = reinterpret_cast<const uint32_t*>(k_base + ridx * 128u)[lane];
                } else {
                    pk_out[j] = 0u;
                }
            }
            if (lane < 4u) {
                const int32_t t = abs_base + static_cast<int32_t>(lane);
                if (t < n_toks) {
                    const size_t ridx = static_cast<size_t>(pg ? (static_cast<uint32_t>(t) & QsaKvView::kPageMask)
                                                               : static_cast<uint32_t>(t)) * h_kv + kvh;
                    ksc_out = *reinterpret_cast<const uint4*>(ks_base + ridx * 8u);
                } else {
                    ksc_out = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            pk_out[0] = 0u; pk_out[1] = 0u; pk_out[2] = 0u; pk_out[3] = 0u;
            if (lane < 4u) ksc_out = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto load_v_blk = [&](int32_t off_tile, uint32_t pv_out[4], uint4& vsc_out) {
        const int32_t abs_base = off_tile + t_base;
        if (abs_base < n_toks) {
            const uint8_t* pg = (kv.pages != nullptr)
                                    ? kv_layer_page_ro(kv, static_cast<uint32_t>(abs_base) >> QsaKvView::kPageShift)
                                    : nullptr;
            const uint8_t* v_base = pg ? (pg + QsaKvView::kQ4VDataOff) : reinterpret_cast<const uint8_t*>(v_cache);
            const uint16_t* vs_base = pg ? reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4VScaleOff) : v_scales;
#pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
                const int32_t t = abs_base + j;
                if (t < n_toks) {
                    const size_t ridx = static_cast<size_t>(pg ? (static_cast<uint32_t>(t) & QsaKvView::kPageMask)
                                                               : static_cast<uint32_t>(t)) * h_kv + kvh;
                    pv_out[j] = reinterpret_cast<const uint32_t*>(v_base + ridx * 128u)[lane];
                } else {
                    pv_out[j] = 0u;
                }
            }
            if (lane < 4u) {
                const int32_t t = abs_base + static_cast<int32_t>(lane);
                if (t < n_toks) {
                    const size_t ridx = static_cast<size_t>(pg ? (static_cast<uint32_t>(t) & QsaKvView::kPageMask)
                                                               : static_cast<uint32_t>(t)) * h_kv + kvh;
                    vsc_out = *reinterpret_cast<const uint4*>(vs_base + ridx * 8u);
                } else {
                    vsc_out = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            pv_out[0] = 0u; pv_out[1] = 0u; pv_out[2] = 0u; pv_out[3] = 0u;
            if (lane < 4u) vsc_out = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    // Prologue: load tile 0 K -> s_k/s_ksc, issue tile 0 V -> kv_reg/sc_reg.
    uint32_t kv_reg[4];
    uint4 sc_reg = make_uint4(0u, 0u, 0u, 0u);
    load_k_blk(0, kv_reg, sc_reg);
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
        *reinterpret_cast<uint2*>(&sm.kv.kv_tile.s_k[t_base + j][lane * 8u]) =
            make_uint2(int4x4_to_fp8x4(kv_reg[j] & 0xFFFFu), int4x4_to_fp8x4(kv_reg[j] >> 16));
    }
    if (lane < 4u) {
        *reinterpret_cast<uint4*>(&sm.kv.s_ksc[t_base + static_cast<int32_t>(lane)][0]) = sc_reg;
    }
    load_v_blk(0, kv_reg, sc_reg);
    __syncthreads();

    // 1. Software-pipelined CTA-uniform loop over 32-token dense KV tiles [0, 32, 64, ...].
    for (int32_t off = 0; off < n_toks; off += 32) {
        // Step 1: QK^T (overlapped with in-flight V prefetch in kv_reg/sc_reg!).
        float ps0[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        float ps1[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
#pragma unroll
        for (uint32_t ki = 0u; ki < 2u; ++ki) {
            const uint32_t ko = d_grp * 64u + ki * 32u;
            const uint32_t g = d_grp * 2u + ki;
#pragma unroll
            for (uint32_t nb = 0u; nb < 4u; ++nb) {
                const uint32_t kr = nb * 8u + grp;
                const uint32_t c0 = nb * 8u + t4 * 2u;
                const uint32_t c1 = c0 + 1u;
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.kv_tile.s_k[kr][ko + t4 * 4u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.kv_tile.s_k[kr][ko + 16u + t4 * 4u]);
                mma_m16n8k32_fp8<UseQmmaSf>(t0, t1, t2, t3, qa[ki][0], qa[ki][1], qa[ki][2], qa[ki][3], b0, b1);
#else
#pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t ks = ko + sub * 16u;
                    const uint32_t b0 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.kv_tile.s_k[kr][ks + t4 * 2u]));
                    const uint32_t b1 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.kv_tile.s_k[kr][ks + 8u + t4 * 2u]));
                    const uint32_t qi = ki * 2u + sub;
                    mma_m16n8k16_f16(t0, t1, t2, t3, qa16[qi][0], qa16[qi][1], qa16[qi][2], qa16[qi][3], b0, b1);
                }
#endif
                const float ksc0 = f16_to_f32(sm.kv.s_ksc[c0][g]);
                const float ksc1 = f16_to_f32(sm.kv.s_ksc[c1][g]);
                ps0[nb][0] = fmaf(t0, ksc0, ps0[nb][0]);
                ps0[nb][1] = fmaf(t1, ksc1, ps0[nb][1]);
                ps1[nb][0] = fmaf(t2, ksc0, ps1[nb][0]);
                ps1[nb][1] = fmaf(t3, ksc1, ps1[nb][1]);
            }
        }
#pragma unroll
        for (uint32_t nb = 0u; nb < 4u; ++nb) {
            const uint32_t c0 = nb * 8u + t4 * 2u;
            sm.kv.s_sp[q_grp][d_grp][grp][c0 + 0u] = ps0[nb][0];
            sm.kv.s_sp[q_grp][d_grp][grp][c0 + 1u] = ps0[nb][1];
            sm.kv.s_sp[q_grp][d_grp][8u + grp][c0 + 0u] = ps1[nb][0];
            sm.kv.s_sp[q_grp][d_grp][8u + grp][c0 + 1u] = ps1[nb][1];
        }
        __syncthreads();  // s_k is dead -> safe to write s_vt; s_sp ready for softmax!

        // Step 2: All 8 warps run parallel softmax (4 heads/warp) + transpose V into unioned s_vt + store s_vsc!
        {
            const int32_t n_t_q = min(32, max(0, sm_seq_len - off));
            float sv[4];
            float rmax = -1e30f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t c = t8 + j * 8u;
                const float s = (sm.kv.s_sp[q_grp][0][sm_row][c] + sm.kv.s_sp[q_grp][1][sm_row][c] +
                                 sm.kv.s_sp[q_grp][2][sm_row][c] + sm.kv.s_sp[q_grp][3][sm_row][c]) * sm_qsc;
                sv[j] = (static_cast<int32_t>(c) < n_t_q) ? s : -1e30f;
                rmax = fmaxf(rmax, sv[j]);
            }
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
            const bool has = (rmax > -1e29f);
            const float nm = has ? fmaxf(m_cur, rmax) : m_cur;
            const float alpha = has ? ((l_cur > 0.0f) ? exp2f(m_cur - nm) : 0.0f) : 1.0f;
            float rsum = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t c = t8 + j * 8u;
                const float e = (has && static_cast<int32_t>(c) < n_t_q) ? exp2f(sv[j] - nm) : 0.0f;
                rsum += e;
                sm.kv.s_sp[q_grp][0][sm_row][c] = e;
            }
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 4);
            if (has) {
                l_cur = fmaf(l_cur, alpha, rsum);
                m_cur = nm;
            }
            if (t8 == 0u) sm.kv.s_al[q_grp * 16u + sm_row] = alpha;
        }
        qsa_store_vt_blk4(vt_dst, d_loc0, b_idx, kv_reg[0], kv_reg[1], kv_reg[2], kv_reg[3]);
        if (lane < 4u) {
            *reinterpret_cast<uint4*>(&sm.kv.s_vsc[t_base + static_cast<int32_t>(lane)][0]) = sc_reg;
        }
        __syncthreads();  // s_vt, s_vsc, s_sp[q_grp][0], s_al all ready!

        // Step 3: Prefetch NEXT tile's K into kv_reg/sc_reg BEFORE PV so L2/DRAM latency hides behind PV MMAs!
        const int32_t next_off = off + 32;
        if (next_off < n_toks) {
            load_k_blk(next_off, kv_reg, sc_reg);
        }

        const float alpha0 = sm.kv.s_al[q_grp * 16u + grp];
        const float alpha1 = sm.kv.s_al[q_grp * 16u + 8u + grp];
        if (__any_sync(0xffffffffu, alpha0 != 1.0f)) {
#pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                o0[dt][0] *= alpha0;
                o0[dt][1] *= alpha0;
            }
        }
        if (__any_sync(0xffffffffu, alpha1 != 1.0f)) {
#pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                o1[dt][0] *= alpha1;
                o1[dt][1] *= alpha1;
            }
        }
#pragma unroll
        for (uint32_t g2 = 0u; g2 < 2u; ++g2) {
            const uint32_t g = d_grp * 2u + g2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
            const uint32_t k0 = t4 * 4u;
            const uint32_t k1 = 16u + t4 * 4u;
            float p0a[4], p0b[4], p1a[4], p1b[4];
            float pmax0 = 0.0f, pmax1 = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float vsc0 = f16_to_f32(sm.kv.s_vsc[k0 + j][g]);
                const float vsc1 = f16_to_f32(sm.kv.s_vsc[k1 + j][g]);
                p0a[j] = sm.kv.s_sp[q_grp][0][grp][k0 + j] * vsc0;
                p0b[j] = sm.kv.s_sp[q_grp][0][grp][k1 + j] * vsc1;
                p1a[j] = sm.kv.s_sp[q_grp][0][8u + grp][k0 + j] * vsc0;
                p1b[j] = sm.kv.s_sp[q_grp][0][8u + grp][k1 + j] * vsc1;
                pmax0 = fmaxf(pmax0, fmaxf(p0a[j], p0b[j]));
                pmax1 = fmaxf(pmax1, fmaxf(p1a[j], p1b[j]));
            }
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 1));
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 2));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 1));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 2));
            const float psc0 = fmaxf(pmax0 * (1.0f / 448.0f), 1e-12f);
            const float inv_p0 = (pmax0 > 0.0f) ? (1.0f / psc0) : 0.0f;
            const float psc1 = fmaxf(pmax1 * (1.0f / 448.0f), 1e-12f);
            const float inv_p1 = (pmax1 > 0.0f) ? (1.0f / psc1) : 0.0f;
            const uint32_t pa0 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0a[0] * inv_p0, p0a[1] * inv_p0)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0a[2] * inv_p0, p0a[3] * inv_p0)) << 16);
            const uint32_t pa2 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0b[0] * inv_p0, p0b[1] * inv_p0)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0b[2] * inv_p0, p0b[3] * inv_p0)) << 16);
            const uint32_t pa1 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1a[0] * inv_p1, p1a[1] * inv_p1)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1a[2] * inv_p1, p1a[3] * inv_p1)) << 16);
            const uint32_t pa3 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1b[0] * inv_p1, p1b[1] * inv_p1)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1b[2] * inv_p1, p1b[3] * inv_p1)) << 16);
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t dt = g2 * 4u + sub;
                const uint32_t dv = dt * 8u + grp;
                const uint32_t b0 = sm.kv.kv_tile.s_vt[d_grp][dv * 8u + qsa_vt_col_swiz(dv, t4)];
                const uint32_t b1 = sm.kv.kv_tile.s_vt[d_grp][dv * 8u + qsa_vt_col_swiz(dv, 4u + t4)];
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                mma_m16n8k32_fp8<UseQmmaSf>(t0, t1, t2, t3, pa0, pa1, pa2, pa3, b0, b1);
                o0[dt][0] = fmaf(t0, psc0, o0[dt][0]);
                o0[dt][1] = fmaf(t1, psc0, o0[dt][1]);
                o1[dt][0] = fmaf(t2, psc1, o1[dt][0]);
                o1[dt][1] = fmaf(t3, psc1, o1[dt][1]);
            }
#else
            float pv0[2][4], pv1[2][4];
            float pmax0 = 0.0f, pmax1 = 0.0f;
#pragma unroll
            for (uint32_t sk = 0u; sk < 2u; ++sk) {
                const uint32_t ka = sk * 16u + t4 * 2u;
                const uint32_t kb = sk * 16u + 8u + t4 * 2u;
                const float va0 = f16_to_f32(sm.kv.s_vsc[ka + 0u][g]);
                const float va1 = f16_to_f32(sm.kv.s_vsc[ka + 1u][g]);
                const float vb0 = f16_to_f32(sm.kv.s_vsc[kb + 0u][g]);
                const float vb1 = f16_to_f32(sm.kv.s_vsc[kb + 1u][g]);
                pv0[sk][0] = sm.kv.s_sp[q_grp][0][grp][ka + 0u] * va0;
                pv0[sk][1] = sm.kv.s_sp[q_grp][0][grp][ka + 1u] * va1;
                pv0[sk][2] = sm.kv.s_sp[q_grp][0][grp][kb + 0u] * vb0;
                pv0[sk][3] = sm.kv.s_sp[q_grp][0][grp][kb + 1u] * vb1;
                pv1[sk][0] = sm.kv.s_sp[q_grp][0][8u + grp][ka + 0u] * va0;
                pv1[sk][1] = sm.kv.s_sp[q_grp][0][8u + grp][ka + 1u] * va1;
                pv1[sk][2] = sm.kv.s_sp[q_grp][0][8u + grp][kb + 0u] * vb0;
                pv1[sk][3] = sm.kv.s_sp[q_grp][0][8u + grp][kb + 1u] * vb1;
                pmax0 = fmaxf(pmax0, fmaxf(fmaxf(pv0[sk][0], pv0[sk][1]), fmaxf(pv0[sk][2], pv0[sk][3])));
                pmax1 = fmaxf(pmax1, fmaxf(fmaxf(pv1[sk][0], pv1[sk][1]), fmaxf(pv1[sk][2], pv1[sk][3])));
            }
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 1));
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 2));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 1));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 2));
            const float psc0 = fmaxf(pmax0 * (1.0f / 256.0f), 1e-12f);
            const float inv_p0 = (pmax0 > 0.0f) ? (1.0f / psc0) : 0.0f;
            const float psc1 = fmaxf(pmax1 * (1.0f / 256.0f), 1e-12f);
            const float inv_p1 = (pmax1 > 0.0f) ? (1.0f / psc1) : 0.0f;
            uint32_t pa16[2][4];
#pragma unroll
            for (uint32_t sk = 0u; sk < 2u; ++sk) {
                pa16[sk][0] = pack_f32x2_f16x2_u32(pv0[sk][0] * inv_p0, pv0[sk][1] * inv_p0);
                pa16[sk][1] = pack_f32x2_f16x2_u32(pv1[sk][0] * inv_p1, pv1[sk][1] * inv_p1);
                pa16[sk][2] = pack_f32x2_f16x2_u32(pv0[sk][2] * inv_p0, pv0[sk][3] * inv_p0);
                pa16[sk][3] = pack_f32x2_f16x2_u32(pv1[sk][2] * inv_p1, pv1[sk][3] * inv_p1);
            }
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t dt = g2 * 4u + sub;
                const uint32_t dv = dt * 8u + grp;
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#pragma unroll
                for (uint32_t sk = 0u; sk < 2u; ++sk) {
                    const uint32_t w_lo = sm.kv.kv_tile.s_vt[d_grp][dv * 8u + qsa_vt_col_swiz(dv, sk * 4u + (t4 >> 1))];
                    const uint32_t w_hi = sm.kv.kv_tile.s_vt[d_grp][dv * 8u + qsa_vt_col_swiz(dv, sk * 4u + 2u + (t4 >> 1))];
                    const uint16_t h_lo = (t4 & 1u) ? static_cast<uint16_t>(w_lo >> 16) : static_cast<uint16_t>(w_lo & 0xFFFFu);
                    const uint16_t h_hi = (t4 & 1u) ? static_cast<uint16_t>(w_hi >> 16) : static_cast<uint16_t>(w_hi & 0xFFFFu);
                    const uint32_t b0 = fp8x2_to_f16x2_u32(h_lo);
                    const uint32_t b1 = fp8x2_to_f16x2_u32(h_hi);
                    mma_m16n8k16_f16(t0, t1, t2, t3, pa16[sk][0], pa16[sk][1], pa16[sk][2], pa16[sk][3], b0, b1);
                }
                o0[dt][0] = fmaf(t0, psc0, o0[dt][0]);
                o0[dt][1] = fmaf(t1, psc0, o0[dt][1]);
                o1[dt][0] = fmaf(t2, psc1, o1[dt][0]);
                o1[dt][1] = fmaf(t3, psc1, o1[dt][1]);
            }
#endif
        }
        __syncthreads();  // PV done reading s_vt!

        // Step 4: Convert prefetched next K -> s_k/s_ksc and issue next V prefetch -> kv_reg/sc_reg!
        if (next_off < n_toks) {
#pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
                *reinterpret_cast<uint2*>(&sm.kv.kv_tile.s_k[t_base + j][lane * 8u]) =
                    make_uint2(int4x4_to_fp8x4(kv_reg[j] & 0xFFFFu), int4x4_to_fp8x4(kv_reg[j] >> 16));
            }
            if (lane < 4u) {
                *reinterpret_cast<uint4*>(&sm.kv.s_ksc[t_base + static_cast<int32_t>(lane)][0]) = sc_reg;
            }
            load_v_blk(next_off, kv_reg, sc_reg);
            __syncthreads();
        }
    }

    // 2. Direct fused normalization + sigmoid output gate into out (2 passes of 16 rows reusing s_out[16][256]).
    if (t8 == 0u) {
        s_inv_l[q_grp * 16u + sm_row] = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    }
    __syncthreads();
    const float inv_l0 = s_inv_l[q_grp * 16u + grp];
    const float inv_l1 = s_inv_l[q_grp * 16u + 8u + grp];

#pragma unroll
    for (uint32_t qg = 0u; qg < 2u; ++qg) {
        const uint32_t qg_step0 = step_base + qg * 2u;
        if (qg_step0 >= batch) break;
        const bool qg_has1 = (qg_step0 + 1u < batch);
        if (q_grp == qg) {
#pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                const uint32_t d0 = d_grp * 64u + dt * 8u + t4 * 2u;
                sm.s_out[grp][d0 + 0u] = o0[dt][0] * inv_l0;
                sm.s_out[grp][d0 + 1u] = o0[dt][1] * inv_l0;
                if (qg_has1) {
                    sm.s_out[8u + grp][d0 + 0u] = o1[dt][0] * inv_l1;
                    sm.s_out[8u + grp][d0 + 1u] = o1[dt][1] * inv_l1;
                }
            }
        }
        __syncthreads();
        const uint32_t n_rows = qg_has1 ? 16u : 8u;
        for (uint32_t r = wid; r < n_rows; r += 8u) {
            const uint32_t q_slot = r >> 3;
            const uint32_t h_loc = r & 7u;
            const uint32_t st = qg_step0 + q_slot;
            const uint32_t h_abs = kvh * 8u + h_loc;
            if constexpr (Bf16GateOut) {
                const uint16_t* gate_ptr = static_cast<const uint16_t*>(q_full_in) +
                                           (static_cast<size_t>(st) * h_q + h_abs) * 512u + 256u;
                uint16_t* dst = static_cast<uint16_t*>(out_in) + (static_cast<size_t>(st) * h_q + h_abs) * 256u;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t d = j * 32u + lane;
                    dst[d] = qsa_f32_to_bf16(sm.s_out[r][d] * qsa_fast_sigmoidf(bf16_to_f32(gate_ptr[d])));
                }
            } else {
                const float* gate_ptr = static_cast<const float*>(q_full_in) +
                                        (static_cast<size_t>(st) * h_q + h_abs) * 512u + 256u;
                float* dst = static_cast<float*>(out_in) + (static_cast<size_t>(st) * h_q + h_abs) * 256u;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t d = j * 32u + lane;
                    dst[d] = sm.s_out[r][d] * qsa_fast_sigmoidf(gate_ptr[d]);
                }
            }
        }
        if (qg == 0u) __syncthreads();
    }
}

// Phase 8A: Pipelined 2-Query-per-CTA Sparse/Mixed INT4-KV FP8-TC Attention + Fused Sigmoid Gate!
// Upgrades over Phase 7C 2Q kernel:
//   1. Unioned s_k / s_vt + FP16 s_ksc / s_vsc -> SMEM 27.6 KB -> 18.8 KB (__launch_bounds__(128, 4) -> 4 CTAs/SM!)
//   2. Coalesced 64-block SMEM staging (s_sel0/s_sel1) + overlapped next-tile merge (eliminates thread-0 stall & 1 barrier!)
//   3. Software-pipelined K (overlapped with PV) & V (overlapped with QK^T) + 1 LDG.128 scale load per block!
//   4. 4-warp parallel softmax (all 4 warps active, exp2f with folded log2(e))!
//   5. Optional pre-quantized FP8 Q, BF16 gate/output, and compact block-base input (4x less block-list traffic)!
// Grid: (h_kv, (batch + 1) / 2), Block: 128.
template <bool Fp8Q, bool Bf16GateOut, bool CompactBlocks, bool Merge16 = true, bool UseQmmaSf = true>
__global__ void __launch_bounds__(128, 4)
qsa_prefill_sparse_i4_tc_2q_v2_kernel(const void* __restrict__ q_in,
                                      const float* __restrict__ q_sc_in,
                                      const int8_t* __restrict__ k_cache,
                                      const uint16_t* __restrict__ k_scales,
                                      const int8_t* __restrict__ v_cache,
                                      const uint16_t* __restrict__ v_scales,
                                      const void* __restrict__ q_full_in,
                                      void* __restrict__ out_in,
                                      int32_t base_pos,
                                      uint32_t batch,
                                      uint32_t h_q,
                                      uint32_t h_kv,
                                      const int32_t* __restrict__ selected_batch,
                                      int32_t budget,
                                      QsaKvView kv) {
    union QsaSparse2QV2Smem {
        alignas(16) uint8_t s_q_init[16][256];      //  4,096 B (only used if !Fp8Q)
        struct {
            union {
                alignas(16) uint8_t s_k[32][272];   //  8,704 B (0-way bank conflicts!)
                alignas(16) uint32_t s_vt[4][520];  //  8,320 B (0-way bank-conflict swizzled V^T!)
            } kv_tile;                              //  8,704 B
            alignas(16) float s_sp[4][16][33];      //  8,448 B
            alignas(16) float s_al[16];             //     64 B
            alignas(16) uint16_t s_ksc[32][8];      //    512 B
            alignas(16) uint16_t s_vsc[32][8];      //    512 B
            alignas(16) int32_t s_blk[2][8];        //     64 B (double-buffered block schedule)
            uint32_t s_m0[2];                       //      8 B
            uint32_t s_m1[2];                       //      8 B
            int32_t s_nb[2];                        //      8 B
            alignas(16) int32_t s_sel0[64];         //    256 B (coalesced 64-block SMEM cache)
            alignas(16) int32_t s_sel1[64];         //    256 B
            int32_t s_i0;                           //      4 B
            int32_t s_i1;                           //      4 B
            int32_t s_tail_pending;                 //      4 B
        } kv;                                       // 18,856 B
        alignas(16) float s_out[16][256];           // 16,384 B
    };
    static_assert(sizeof(QsaSparse2QV2Smem) <= 20480u, "QsaSparse2QV2Smem must fit 4 CTAs/SM in 99 KiB SMEM");
    __shared__ QsaSparse2QV2Smem sm;
    __shared__ float s_qsc[16];
    __shared__ float s_inv_l[16];

    const uint32_t kvh = blockIdx.x;
    const uint32_t step0 = blockIdx.y * 2u;
    if (step0 >= batch) return;
    const uint32_t step1 = step0 + 1u;
    const bool has_q1 = (step1 < batch);

    const uint32_t tid = threadIdx.x;
    const uint32_t d_grp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t t4 = lane & 3u;
    const uint32_t h_sub = lane >> 3;
    const uint32_t t8 = lane & 7u;

    const int32_t seq_len0 = base_pos + static_cast<int32_t>(step0) + 1;
    const int32_t seq_len1 = has_q1 ? (seq_len0 + 1) : 0;
    const int32_t max_valid_tok = has_q1 ? seq_len1 : seq_len0;
    if (max_valid_tok <= 0) return;

    const bool use_sp0 = (selected_batch != nullptr && budget > 0 && seq_len0 > budget);
    const bool use_sp1 = (has_q1 && selected_batch != nullptr && budget > 0 && seq_len1 > budget);
    const size_t sel_stride = CompactBlocks ? static_cast<size_t>(static_cast<uint32_t>(budget) >> 2)
                                            : static_cast<size_t>(static_cast<uint32_t>(budget));
    const int32_t* sel0 = use_sp0 ? (selected_batch + static_cast<size_t>(step0) * sel_stride) : nullptr;
    const int32_t* sel1 = use_sp1 ? (selected_batch + static_cast<size_t>(step1) * sel_stride) : nullptr;

    const int32_t tail0 = seq_len0 & 3;
    const int32_t tail1 = has_q1 ? (seq_len1 & 3) : 0;
    const int32_t n_blk0 = use_sp0 ? ((budget - tail0) >> 2) : (seq_len0 >> 2);
    const int32_t n_blk1 = has_q1 ? (use_sp1 ? ((budget - tail1) >> 2) : (seq_len1 >> 2)) : 0;
    const int32_t tail_blk = (tail0 > 0) ? (seq_len0 & ~3) : ((tail1 > 0) ? (seq_len1 & ~3) : -1);

    constexpr float kAttnScaleLog2 = 0.0625f * 1.4426950408889634f;
    const uint32_t sm_row = d_grp * 4u + h_sub;  // 0..15 (d_grp<2 -> step0, d_grp>=2 -> step1)
    const bool sm_is_q1 = (d_grp >= 2u);
    const uint32_t sm_step = sm_is_q1 ? step1 : step0;
    const bool sm_has = sm_is_q1 ? has_q1 : true;
    const uint32_t sm_h_abs = kvh * 8u + (d_grp & 1u) * 4u + h_sub;
    float sm_qsc = 0.0f;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t qa[2][4];
#else
    uint32_t qa16[4][4];
#endif

    if constexpr (Fp8Q) {
        const auto* q_fp8_all = static_cast<const uint8_t*>(q_in);
        const uint32_t h_abs = kvh * 8u + grp;
        const uint8_t* qp0 = q_fp8_all + (static_cast<size_t>(step0) * h_q + h_abs) * 256u;
        const uint8_t* qp1 = has_q1 ? (q_fp8_all + (static_cast<size_t>(step1) * h_q + h_abs) * 256u) : nullptr;
        sm_qsc = sm_has ? (q_sc_in[static_cast<size_t>(sm_step) * h_q + sm_h_abs] * kAttnScaleLog2) : 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#pragma unroll
        for (uint32_t ki = 0u; ki < 2u; ++ki) {
            const uint32_t ko = d_grp * 64u + ki * 32u;
            qa[ki][0] = *reinterpret_cast<const uint32_t*>(qp0 + ko + t4 * 4u);
            qa[ki][1] = has_q1 ? *reinterpret_cast<const uint32_t*>(qp1 + ko + t4 * 4u) : 0u;
            qa[ki][2] = *reinterpret_cast<const uint32_t*>(qp0 + ko + 16u + t4 * 4u);
            qa[ki][3] = has_q1 ? *reinterpret_cast<const uint32_t*>(qp1 + ko + 16u + t4 * 4u) : 0u;
        }
#else
#pragma unroll
        for (uint32_t ki = 0u; ki < 4u; ++ki) {
            const uint32_t ko = d_grp * 64u + ki * 16u;
            qa16[ki][0] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(qp0 + ko + t4 * 2u));
            qa16[ki][1] = has_q1 ? fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(qp1 + ko + t4 * 2u)) : 0u;
            qa16[ki][2] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(qp0 + ko + 8u + t4 * 2u));
            qa16[ki][3] = has_q1 ? fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(qp1 + ko + 8u + t4 * 2u)) : 0u;
        }
#endif
    } else {
        const auto* q_all = static_cast<const float*>(q_in);
        for (uint32_t r = d_grp; r < 16u; r += 4u) {
            const uint32_t q_slot = r >> 3;
            const uint32_t h_loc = r & 7u;
            if (q_slot == 0u || has_q1) {
                const uint32_t st = step0 + q_slot;
                const uint32_t h_abs = kvh * 8u + h_loc;
                const float* qp = q_all + (static_cast<size_t>(st) * h_q + h_abs) * 256u + lane * 8u;
                const float4 q0 = *reinterpret_cast<const float4*>(qp);
                const float4 q1 = *reinterpret_cast<const float4*>(qp + 4u);
                float qm = fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w)));
                qm = fmaxf(qm, fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
                qm = warp_max(qm);
                const float qsc = fmaxf(qm * (1.0f / 448.0f), 1e-12f);
                const float inv = 1.0f / qsc;
                const uint16_t p0 = f32x2_to_fp8x2_u16(q0.x * inv, q0.y * inv);
                const uint16_t p1 = f32x2_to_fp8x2_u16(q0.z * inv, q0.w * inv);
                const uint16_t p2 = f32x2_to_fp8x2_u16(q1.x * inv, q1.y * inv);
                const uint16_t p3 = f32x2_to_fp8x2_u16(q1.z * inv, q1.w * inv);
                *reinterpret_cast<uint2*>(&sm.s_q_init[r][lane * 8u]) =
                    make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                               static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
                if (lane == 0u) s_qsc[r] = qsc;
            } else {
                *reinterpret_cast<uint2*>(&sm.s_q_init[r][lane * 8u]) = make_uint2(0u, 0u);
                if (lane == 0u) s_qsc[r] = 0.0f;
            }
        }
        __syncthreads();
        sm_qsc = s_qsc[sm_row] * kAttnScaleLog2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#pragma unroll
        for (uint32_t ki = 0u; ki < 2u; ++ki) {
            const uint32_t ko = d_grp * 64u + ki * 32u;
            qa[ki][0] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[grp][ko + t4 * 4u]);
            qa[ki][1] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[8u + grp][ko + t4 * 4u]);
            qa[ki][2] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[grp][ko + 16u + t4 * 4u]);
            qa[ki][3] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[8u + grp][ko + 16u + t4 * 4u]);
        }
#else
#pragma unroll
        for (uint32_t ki = 0u; ki < 4u; ++ki) {
            const uint32_t ko = d_grp * 64u + ki * 16u;
            qa16[ki][0] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[grp][ko + t4 * 2u]));
            qa16[ki][1] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[8u + grp][ko + t4 * 2u]));
            qa16[ki][2] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[grp][ko + 8u + t4 * 2u]));
            qa16[ki][3] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[8u + grp][ko + 8u + t4 * 2u]));
        }
#endif
        __syncthreads();
    }

    float m_cur = -1e30f;
    float l_cur = 0.0f;
    float o0[8][2];
    float o1[8][2];
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        o0[dt][0] = 0.0f; o0[dt][1] = 0.0f;
        o1[dt][0] = 0.0f; o1[dt][1] = 0.0f;
    }

    const uint32_t d_w4 = lane >> 3;
    const uint32_t d_loc0 = (lane & 7u) * 8u;
    uint32_t* vt_dst = &sm.kv.kv_tile.s_vt[d_w4][0];

    int32_t base0 = 0;
    int32_t base1 = 0;

    auto merge_next_tile = [&](uint32_t dst_buf) {
        const int32_t i0_in = sm.kv.s_i0;
        const int32_t i1_in = sm.kv.s_i1;
        const bool tail_pend_in = (sm.kv.s_tail_pending != 0);
        if constexpr (Merge16) {
            const int32_t off0 = i0_in - base0;
            const int32_t off1 = i1_in - base1;
            const bool can_merge16 =
                (i0_in + 8 <= n_blk0) && (i1_in + 8 <= n_blk1) &&
                (off0 >= 0 && off0 + 8 <= 64) && (off1 >= 0 && off1 + 8 <= 64) &&
                (!tail_pend_in || (sm.kv.s_sel0[off0 + 7] < tail_blk && sm.kv.s_sel1[off1 + 7] < tail_blk));
            if (can_merge16) {
                // Parallel 16-lane sorted-union merge (ported from qwengine 2.0 commit 356106b).
                // Inclusion-exclusion rank in A u B: rank(A[i]) = i + |B < A[i]| - |A n B < A[i]|.
                if (tid < 16u) {
                    const uint32_t is_b = tid >> 3;
                    const uint32_t idx = tid & 7u;
                    const int32_t* mine = is_b ? (sm.kv.s_sel1 + off1) : (sm.kv.s_sel0 + off0);
                    const int32_t* other = is_b ? (sm.kv.s_sel0 + off0) : (sm.kv.s_sel1 + off1);
                    const int32_t val = mine[idx];
                    int32_t lo = 0;
                    if (other[lo + 4] < val) lo += 4;
                    if (other[lo + 2] < val) lo += 2;
                    if (other[lo + 1] < val) lo += 1;
                    if (other[lo] < val) lo += 1;
                    const bool has_eq = (lo < 8) && (other[lo] == val);
                    const uint32_t eq_ballot = __ballot_sync(0xFFFFu, has_eq);
                    const uint32_t my_eq_mask = is_b ? (eq_ballot >> 8) : (eq_ballot & 0xFFu);
                    const int32_t dups_before = __popc(my_eq_mask & ((1u << idx) - 1u));
                    const int32_t rank = static_cast<int32_t>(idx) + lo - dups_before;
                    const uint32_t cons = __ballot_sync(0xFFFFu, rank < 8);
                    if (rank < 8 && (!is_b || !has_eq)) {
                        sm.kv.s_blk[dst_buf][rank] = val;
                    }
                    uint32_t m0_lane = (!is_b && rank < 8) ? (0xFu << (rank * 4)) : 0u;
                    uint32_t m1_lane = (is_b && rank < 8) ? (0xFu << (rank * 4)) : 0u;
#pragma unroll
                    for (int sh = 8; sh > 0; sh >>= 1) {
                        m0_lane |= __shfl_xor_sync(0xFFFFu, m0_lane, sh);
                        m1_lane |= __shfl_xor_sync(0xFFFFu, m1_lane, sh);
                    }
                    if (tid == 0u) {
                        sm.kv.s_i0 = i0_in + __popc(cons & 0xFFu);
                        sm.kv.s_i1 = i1_in + __popc(cons >> 8);
                        sm.kv.s_m0[dst_buf] = m0_lane;
                        sm.kv.s_m1[dst_buf] = m1_lane;
                        sm.kv.s_nb[dst_buf] = 8;
                    }
                }
                return;
            }
        }
        if (tid == 0u) {
            int32_t i0 = i0_in;
            int32_t i1 = i1_in;
            bool tail_pend = tail_pend_in;
            uint32_t m0 = 0u;
            uint32_t m1 = 0u;
            int32_t nb_tile = 0;
            while (nb_tile < 8 && (i0 < n_blk0 || i1 < n_blk1)) {
                const int32_t b0 = (i0 < n_blk0) ? sm.kv.s_sel0[i0 - base0] : 0x7FFFFFFF;
                const int32_t b1 = (i1 < n_blk1) ? sm.kv.s_sel1[i1 - base1] : 0x7FFFFFFF;
                const int32_t bm = (b0 < b1) ? b0 : b1;
                sm.kv.s_blk[dst_buf][nb_tile] = bm;
                if (b0 == bm) {
                    m0 |= (0xFu << (nb_tile * 4));
                    ++i0;
                }
                if (b1 == bm) {
                    m1 |= (0xFu << (nb_tile * 4));
                    ++i1;
                }
                if (tail_pend && bm == tail_blk) {
                    if (tail0 > 0) m0 |= (((1u << tail0) - 1u) << (nb_tile * 4));
                    tail_pend = false;
                }
                ++nb_tile;
            }
            if (nb_tile < 8 && tail_pend) {
                sm.kv.s_blk[dst_buf][nb_tile] = tail_blk;
                if (tail0 > 0) m0 |= (((1u << tail0) - 1u) << (nb_tile * 4));
                if (tail1 > 0) m1 |= (((1u << tail1) - 1u) << (nb_tile * 4));
                tail_pend = false;
                ++nb_tile;
            }
            sm.kv.s_i0 = i0;
            sm.kv.s_i1 = i1;
            sm.kv.s_tail_pending = tail_pend ? 1 : 0;
            sm.kv.s_m0[dst_buf] = m0;
            sm.kv.s_m1[dst_buf] = m1;
            sm.kv.s_nb[dst_buf] = nb_tile;
        }
    };

    auto load_k_tile = [&](uint32_t src_buf, int32_t nb_t, uint32_t pk_out[2][4], uint4 ksc_out[2]) {
#pragma unroll
        for (uint32_t step_b = 0u; step_b < 2u; ++step_b) {
            const uint32_t b_idx = d_grp + step_b * 4u;
            if (static_cast<int32_t>(b_idx) < nb_t) {
                const int32_t abs_base = sm.kv.s_blk[src_buf][b_idx];
                const uint8_t* pg = (kv.pages != nullptr)
                                        ? kv_layer_page_ro(kv, static_cast<uint32_t>(abs_base) >> QsaKvView::kPageShift)
                                        : nullptr;
                const uint8_t* k_base = pg ? (pg + QsaKvView::kQ4KDataOff) : reinterpret_cast<const uint8_t*>(k_cache);
                const uint16_t* ks_base = pg ? reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4KScaleOff) : k_scales;
#pragma unroll
                for (int32_t j = 0; j < 4; ++j) {
                    const int32_t t = abs_base + j;
                    if (t < max_valid_tok) {
                        const size_t ridx = static_cast<size_t>(pg ? (static_cast<uint32_t>(t) & QsaKvView::kPageMask)
                                                                   : static_cast<uint32_t>(t)) * h_kv + kvh;
                        pk_out[step_b][j] = reinterpret_cast<const uint32_t*>(k_base + ridx * 128u)[lane];
                    } else {
                        pk_out[step_b][j] = 0u;
                    }
                }
                if (lane < 4u) {
                    const int32_t t = abs_base + static_cast<int32_t>(lane);
                    if (t < max_valid_tok) {
                        const size_t ridx = static_cast<size_t>(pg ? (static_cast<uint32_t>(t) & QsaKvView::kPageMask)
                                                                   : static_cast<uint32_t>(t)) * h_kv + kvh;
                        ksc_out[step_b] = *reinterpret_cast<const uint4*>(ks_base + ridx * 8u);
                    } else {
                        ksc_out[step_b] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            } else {
                pk_out[step_b][0] = 0u; pk_out[step_b][1] = 0u; pk_out[step_b][2] = 0u; pk_out[step_b][3] = 0u;
                if (lane < 4u) ksc_out[step_b] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    auto load_v_tile = [&](uint32_t src_buf, int32_t nb_t, uint32_t pv_out[2][4], uint4 vsc_out[2]) {
#pragma unroll
        for (uint32_t step_b = 0u; step_b < 2u; ++step_b) {
            const uint32_t b_idx = d_grp + step_b * 4u;
            if (static_cast<int32_t>(b_idx) < nb_t) {
                const int32_t abs_base = sm.kv.s_blk[src_buf][b_idx];
                const uint8_t* pg = (kv.pages != nullptr)
                                        ? kv_layer_page_ro(kv, static_cast<uint32_t>(abs_base) >> QsaKvView::kPageShift)
                                        : nullptr;
                const uint8_t* v_base = pg ? (pg + QsaKvView::kQ4VDataOff) : reinterpret_cast<const uint8_t*>(v_cache);
                const uint16_t* vs_base = pg ? reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4VScaleOff) : v_scales;
#pragma unroll
                for (int32_t j = 0; j < 4; ++j) {
                    const int32_t t = abs_base + j;
                    if (t < max_valid_tok) {
                        const size_t ridx = static_cast<size_t>(pg ? (static_cast<uint32_t>(t) & QsaKvView::kPageMask)
                                                                   : static_cast<uint32_t>(t)) * h_kv + kvh;
                        pv_out[step_b][j] = reinterpret_cast<const uint32_t*>(v_base + ridx * 128u)[lane];
                    } else {
                        pv_out[step_b][j] = 0u;
                    }
                }
                if (lane < 4u) {
                    const int32_t t = abs_base + static_cast<int32_t>(lane);
                    if (t < max_valid_tok) {
                        const size_t ridx = static_cast<size_t>(pg ? (static_cast<uint32_t>(t) & QsaKvView::kPageMask)
                                                                   : static_cast<uint32_t>(t)) * h_kv + kvh;
                        vsc_out[step_b] = *reinterpret_cast<const uint4*>(vs_base + ridx * 8u);
                    } else {
                        vsc_out[step_b] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            } else {
                pv_out[step_b][0] = 0u; pv_out[step_b][1] = 0u; pv_out[step_b][2] = 0u; pv_out[step_b][3] = 0u;
                if (lane < 4u) vsc_out[step_b] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    // Prologue: stage first 64 blocks of sel0/sel1 into SMEM, merge tile 0, load tile 0 K -> s_k, prefetch tile 0 V.
    if (tid < 64u) {
        const int32_t idx = static_cast<int32_t>(tid);
        if (idx < n_blk0) {
            sm.kv.s_sel0[tid] = sel0 ? (CompactBlocks ? sel0[idx] : sel0[idx * 4]) : (idx * 4);
        }
    } else {
        const int32_t idx = static_cast<int32_t>(tid - 64u);
        if (idx < n_blk1) {
            sm.kv.s_sel1[tid - 64u] = sel1 ? (CompactBlocks ? sel1[idx] : sel1[idx * 4]) : (idx * 4);
        }
    }
    if (tid == 0u) {
        sm.kv.s_i0 = 0;
        sm.kv.s_i1 = 0;
        sm.kv.s_tail_pending = (tail_blk >= 0) ? 1 : 0;
    }
    __syncthreads();
    merge_next_tile(0u);
    __syncthreads();

    uint32_t kv_reg[2][4];
    uint4 sc_reg[2];
    sc_reg[0] = make_uint4(0u, 0u, 0u, 0u);
    sc_reg[1] = make_uint4(0u, 0u, 0u, 0u);
    uint32_t cur_buf = 0u;
    int32_t cur_nb = sm.kv.s_nb[0];
    if (cur_nb > 0) {
        load_k_tile(0u, cur_nb, kv_reg, sc_reg);
#pragma unroll
        for (uint32_t step_b = 0u; step_b < 2u; ++step_b) {
            const uint32_t t_base = (d_grp + step_b * 4u) * 4u;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                *reinterpret_cast<uint2*>(&sm.kv.kv_tile.s_k[t_base + j][lane * 8u]) =
                    make_uint2(int4x4_to_fp8x4(kv_reg[step_b][j] & 0xFFFFu), int4x4_to_fp8x4(kv_reg[step_b][j] >> 16));
            }
            if (lane < 4u) {
                *reinterpret_cast<uint4*>(&sm.kv.s_ksc[t_base + lane][0]) = sc_reg[step_b];
            }
        }
        load_v_tile(0u, cur_nb, kv_reg, sc_reg);
        __syncthreads();
    }

    // 1. Software-pipelined sorted-union 32-token tile loop.
    while (cur_nb > 0) {
        const uint32_t next_buf = cur_buf ^ 1u;

        // Step 1: QK^T (overlapped with in-flight V prefetch in kv_reg/sc_reg) + coalesced s_sel refill if needed!
        float ps0[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        float ps1[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
#pragma unroll
        for (uint32_t ki = 0u; ki < 2u; ++ki) {
            const uint32_t ko = d_grp * 64u + ki * 32u;
            const uint32_t g = d_grp * 2u + ki;
#pragma unroll
            for (uint32_t nb = 0u; nb < 4u; ++nb) {
                const uint32_t kr = nb * 8u + grp;
                const uint32_t c0 = nb * 8u + t4 * 2u;
                const uint32_t c1 = c0 + 1u;
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.kv_tile.s_k[kr][ko + t4 * 4u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.kv_tile.s_k[kr][ko + 16u + t4 * 4u]);
                mma_m16n8k32_fp8<UseQmmaSf>(t0, t1, t2, t3, qa[ki][0], qa[ki][1], qa[ki][2], qa[ki][3], b0, b1);
#else
#pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t ks = ko + sub * 16u;
                    const uint32_t b0 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.kv_tile.s_k[kr][ks + t4 * 2u]));
                    const uint32_t b1 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.kv_tile.s_k[kr][ks + 8u + t4 * 2u]));
                    const uint32_t qi = ki * 2u + sub;
                    mma_m16n8k16_f16(t0, t1, t2, t3, qa16[qi][0], qa16[qi][1], qa16[qi][2], qa16[qi][3], b0, b1);
                }
#endif
                const float ksc0 = f16_to_f32(sm.kv.s_ksc[c0][g]);
                const float ksc1 = f16_to_f32(sm.kv.s_ksc[c1][g]);
                ps0[nb][0] = fmaf(t0, ksc0, ps0[nb][0]);
                ps0[nb][1] = fmaf(t1, ksc1, ps0[nb][1]);
                ps1[nb][0] = fmaf(t2, ksc0, ps1[nb][0]);
                ps1[nb][1] = fmaf(t3, ksc1, ps1[nb][1]);
            }
        }
#pragma unroll
        for (uint32_t nb = 0u; nb < 4u; ++nb) {
            const uint32_t c0 = nb * 8u + t4 * 2u;
            sm.kv.s_sp[d_grp][grp][c0 + 0u] = ps0[nb][0];
            sm.kv.s_sp[d_grp][grp][c0 + 1u] = ps0[nb][1];
            sm.kv.s_sp[d_grp][8u + grp][c0 + 0u] = ps1[nb][0];
            sm.kv.s_sp[d_grp][8u + grp][c0 + 1u] = ps1[nb][1];
        }
        // Coalesced refill of s_sel0 / s_sel1 before Barrier #1 (only ~1 in 10 tiles!).
        // base0/base1 are CTA-uniform registers so all 4 warps agree on refill without racing on SMEM!
        const int32_t cur_i0 = sm.kv.s_i0;
        const int32_t cur_i1 = sm.kv.s_i1;
        if (base0 + 64 < n_blk0 && cur_i0 + 8 > base0 + 64) {
            if (tid < 64u) {
                const int32_t idx = cur_i0 + static_cast<int32_t>(tid);
                if (idx < n_blk0) {
                    sm.kv.s_sel0[tid] = sel0 ? (CompactBlocks ? sel0[idx] : sel0[idx * 4]) : (idx * 4);
                }
            }
            base0 = cur_i0;
        }
        if (base1 + 64 < n_blk1 && cur_i1 + 8 > base1 + 64) {
            if (tid >= 64u) {
                const int32_t idx = cur_i1 + static_cast<int32_t>(tid - 64u);
                if (idx < n_blk1) {
                    sm.kv.s_sel1[tid - 64u] = sel1 ? (CompactBlocks ? sel1[idx] : sel1[idx * 4]) : (idx * 4);
                }
            }
            base1 = cur_i1;
        }
        __syncthreads();  // s_k is dead -> safe to write s_vt; s_sp & s_sel ready!

        // Step 2: 4-warp parallel softmax + write V -> unioned s_vt/s_vsc + merge NEXT tile into next_buf!
        {
            const uint32_t mq = sm_is_q1 ? sm.kv.s_m1[cur_buf] : sm.kv.s_m0[cur_buf];
            float sv[4];
            float rmax = -1e30f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t c = t8 + j * 8u;
                const float s = (sm.kv.s_sp[0][sm_row][c] + sm.kv.s_sp[1][sm_row][c] +
                                 sm.kv.s_sp[2][sm_row][c] + sm.kv.s_sp[3][sm_row][c]) * sm_qsc;
                sv[j] = ((mq >> c) & 1u) ? s : -1e30f;
                rmax = fmaxf(rmax, sv[j]);
            }
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
            const bool has = (rmax > -1e29f);
            const float nm = has ? fmaxf(m_cur, rmax) : m_cur;
            const float alpha = has ? ((l_cur > 0.0f) ? exp2f(m_cur - nm) : 0.0f) : 1.0f;
            float rsum = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t c = t8 + j * 8u;
                const float e = (has && ((mq >> c) & 1u)) ? exp2f(sv[j] - nm) : 0.0f;
                rsum += e;
                sm.kv.s_sp[0][sm_row][c] = e;
            }
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 4);
            if (has) {
                l_cur = fmaf(l_cur, alpha, rsum);
                m_cur = nm;
            }
            if (t8 == 0u) sm.kv.s_al[sm_row] = alpha;
        }
#pragma unroll
        for (uint32_t step_b = 0u; step_b < 2u; ++step_b) {
            const uint32_t b_idx = d_grp + step_b * 4u;
            qsa_store_vt_blk4(vt_dst, d_loc0, b_idx,
                              kv_reg[step_b][0], kv_reg[step_b][1], kv_reg[step_b][2], kv_reg[step_b][3]);
            if (lane < 4u) {
                *reinterpret_cast<uint4*>(&sm.kv.s_vsc[b_idx * 4u + lane][0]) = sc_reg[step_b];
            }
        }
        merge_next_tile(next_buf);
        __syncthreads();  // s_vt, s_vsc, s_sp[0], s_al, and s_blk[next_buf] all ready!

        // Step 3: Prefetch NEXT tile's K into kv_reg/sc_reg BEFORE PV so L2/DRAM latency hides behind PV MMAs!
        const int32_t next_nb = sm.kv.s_nb[next_buf];
        if (next_nb > 0) {
            load_k_tile(next_buf, next_nb, kv_reg, sc_reg);
        }

        const float alpha0 = sm.kv.s_al[grp];
        const float alpha1 = sm.kv.s_al[8u + grp];
        if (__any_sync(0xffffffffu, alpha0 != 1.0f)) {
#pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                o0[dt][0] *= alpha0;
                o0[dt][1] *= alpha0;
            }
        }
        if (__any_sync(0xffffffffu, alpha1 != 1.0f)) {
#pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                o1[dt][0] *= alpha1;
                o1[dt][1] *= alpha1;
            }
        }
#pragma unroll
        for (uint32_t g2 = 0u; g2 < 2u; ++g2) {
            const uint32_t g = d_grp * 2u + g2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
            const uint32_t k0 = t4 * 4u;
            const uint32_t k1 = 16u + t4 * 4u;
            float p0a[4], p0b[4], p1a[4], p1b[4];
            float pmax0 = 0.0f, pmax1 = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float vsc0 = f16_to_f32(sm.kv.s_vsc[k0 + j][g]);
                const float vsc1 = f16_to_f32(sm.kv.s_vsc[k1 + j][g]);
                p0a[j] = sm.kv.s_sp[0][grp][k0 + j] * vsc0;
                p0b[j] = sm.kv.s_sp[0][grp][k1 + j] * vsc1;
                p1a[j] = sm.kv.s_sp[0][8u + grp][k0 + j] * vsc0;
                p1b[j] = sm.kv.s_sp[0][8u + grp][k1 + j] * vsc1;
                pmax0 = fmaxf(pmax0, fmaxf(p0a[j], p0b[j]));
                pmax1 = fmaxf(pmax1, fmaxf(p1a[j], p1b[j]));
            }
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 1));
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 2));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 1));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 2));
            const float psc0 = fmaxf(pmax0 * (1.0f / 448.0f), 1e-12f);
            const float inv_p0 = (pmax0 > 0.0f) ? (1.0f / psc0) : 0.0f;
            const float psc1 = fmaxf(pmax1 * (1.0f / 448.0f), 1e-12f);
            const float inv_p1 = (pmax1 > 0.0f) ? (1.0f / psc1) : 0.0f;
            const uint32_t pa0 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0a[0] * inv_p0, p0a[1] * inv_p0)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0a[2] * inv_p0, p0a[3] * inv_p0)) << 16);
            const uint32_t pa2 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0b[0] * inv_p0, p0b[1] * inv_p0)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0b[2] * inv_p0, p0b[3] * inv_p0)) << 16);
            const uint32_t pa1 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1a[0] * inv_p1, p1a[1] * inv_p1)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1a[2] * inv_p1, p1a[3] * inv_p1)) << 16);
            const uint32_t pa3 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1b[0] * inv_p1, p1b[1] * inv_p1)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1b[2] * inv_p1, p1b[3] * inv_p1)) << 16);
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t dt = g2 * 4u + sub;
                const uint32_t dv = dt * 8u + grp;
                const uint32_t b0 = sm.kv.kv_tile.s_vt[d_grp][dv * 8u + qsa_vt_col_swiz(dv, t4)];
                const uint32_t b1 = sm.kv.kv_tile.s_vt[d_grp][dv * 8u + qsa_vt_col_swiz(dv, 4u + t4)];
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                mma_m16n8k32_fp8<UseQmmaSf>(t0, t1, t2, t3, pa0, pa1, pa2, pa3, b0, b1);
                o0[dt][0] = fmaf(t0, psc0, o0[dt][0]);
                o0[dt][1] = fmaf(t1, psc0, o0[dt][1]);
                o1[dt][0] = fmaf(t2, psc1, o1[dt][0]);
                o1[dt][1] = fmaf(t3, psc1, o1[dt][1]);
            }
#else
            float pv0[2][4], pv1[2][4];
            float pmax0 = 0.0f, pmax1 = 0.0f;
#pragma unroll
            for (uint32_t sk = 0u; sk < 2u; ++sk) {
                const uint32_t ka = sk * 16u + t4 * 2u;
                const uint32_t kb = sk * 16u + 8u + t4 * 2u;
                const float va0 = f16_to_f32(sm.kv.s_vsc[ka + 0u][g]);
                const float va1 = f16_to_f32(sm.kv.s_vsc[ka + 1u][g]);
                const float vb0 = f16_to_f32(sm.kv.s_vsc[kb + 0u][g]);
                const float vb1 = f16_to_f32(sm.kv.s_vsc[kb + 1u][g]);
                pv0[sk][0] = sm.kv.s_sp[0][grp][ka + 0u] * va0;
                pv0[sk][1] = sm.kv.s_sp[0][grp][ka + 1u] * va1;
                pv0[sk][2] = sm.kv.s_sp[0][grp][kb + 0u] * vb0;
                pv0[sk][3] = sm.kv.s_sp[0][grp][kb + 1u] * vb1;
                pv1[sk][0] = sm.kv.s_sp[0][8u + grp][ka + 0u] * va0;
                pv1[sk][1] = sm.kv.s_sp[0][8u + grp][ka + 1u] * va1;
                pv1[sk][2] = sm.kv.s_sp[0][8u + grp][kb + 0u] * vb0;
                pv1[sk][3] = sm.kv.s_sp[0][8u + grp][kb + 1u] * vb1;
                pmax0 = fmaxf(pmax0, fmaxf(fmaxf(pv0[sk][0], pv0[sk][1]), fmaxf(pv0[sk][2], pv0[sk][3])));
                pmax1 = fmaxf(pmax1, fmaxf(fmaxf(pv1[sk][0], pv1[sk][1]), fmaxf(pv1[sk][2], pv1[sk][3])));
            }
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 1));
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 2));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 1));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 2));
            const float psc0 = fmaxf(pmax0 * (1.0f / 256.0f), 1e-12f);
            const float inv_p0 = (pmax0 > 0.0f) ? (1.0f / psc0) : 0.0f;
            const float psc1 = fmaxf(pmax1 * (1.0f / 256.0f), 1e-12f);
            const float inv_p1 = (pmax1 > 0.0f) ? (1.0f / psc1) : 0.0f;
            uint32_t pa16[2][4];
#pragma unroll
            for (uint32_t sk = 0u; sk < 2u; ++sk) {
                pa16[sk][0] = pack_f32x2_f16x2_u32(pv0[sk][0] * inv_p0, pv0[sk][1] * inv_p0);
                pa16[sk][1] = pack_f32x2_f16x2_u32(pv1[sk][0] * inv_p1, pv1[sk][1] * inv_p1);
                pa16[sk][2] = pack_f32x2_f16x2_u32(pv0[sk][2] * inv_p0, pv0[sk][3] * inv_p0);
                pa16[sk][3] = pack_f32x2_f16x2_u32(pv1[sk][2] * inv_p1, pv1[sk][3] * inv_p1);
            }
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t dt = g2 * 4u + sub;
                const uint32_t dv = dt * 8u + grp;
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#pragma unroll
                for (uint32_t sk = 0u; sk < 2u; ++sk) {
                    const uint32_t w_lo = sm.kv.kv_tile.s_vt[d_grp][dv * 8u + qsa_vt_col_swiz(dv, sk * 4u + (t4 >> 1))];
                    const uint32_t w_hi = sm.kv.kv_tile.s_vt[d_grp][dv * 8u + qsa_vt_col_swiz(dv, sk * 4u + 2u + (t4 >> 1))];
                    const uint16_t h_lo = (t4 & 1u) ? static_cast<uint16_t>(w_lo >> 16) : static_cast<uint16_t>(w_lo & 0xFFFFu);
                    const uint16_t h_hi = (t4 & 1u) ? static_cast<uint16_t>(w_hi >> 16) : static_cast<uint16_t>(w_hi & 0xFFFFu);
                    const uint32_t b0 = fp8x2_to_f16x2_u32(h_lo);
                    const uint32_t b1 = fp8x2_to_f16x2_u32(h_hi);
                    mma_m16n8k16_f16(t0, t1, t2, t3, pa16[sk][0], pa16[sk][1], pa16[sk][2], pa16[sk][3], b0, b1);
                }
                o0[dt][0] = fmaf(t0, psc0, o0[dt][0]);
                o0[dt][1] = fmaf(t1, psc0, o0[dt][1]);
                o1[dt][0] = fmaf(t2, psc1, o1[dt][0]);
                o1[dt][1] = fmaf(t3, psc1, o1[dt][1]);
            }
#endif
        }
        __syncthreads();  // PV done reading s_vt!

        cur_buf = next_buf;
        cur_nb = next_nb;
        if (cur_nb > 0) {
            // Step 4: Convert prefetched K -> s_k/s_ksc and issue next V prefetch -> kv_reg/sc_reg!
#pragma unroll
            for (uint32_t step_b = 0u; step_b < 2u; ++step_b) {
                const uint32_t t_base = (d_grp + step_b * 4u) * 4u;
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    *reinterpret_cast<uint2*>(&sm.kv.kv_tile.s_k[t_base + j][lane * 8u]) =
                        make_uint2(int4x4_to_fp8x4(kv_reg[step_b][j] & 0xFFFFu), int4x4_to_fp8x4(kv_reg[step_b][j] >> 16));
                }
                if (lane < 4u) {
                    *reinterpret_cast<uint4*>(&sm.kv.s_ksc[t_base + lane][0]) = sc_reg[step_b];
                }
            }
            load_v_tile(cur_buf, cur_nb, kv_reg, sc_reg);
            __syncthreads();
        }
    }

    // 2. Direct fused normalization + sigmoid output gate into out_in.
    if (t8 == 0u) {
        s_inv_l[sm_row] = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    }
    __syncthreads();
    const float inv_l0 = s_inv_l[grp];
    const float inv_l1 = s_inv_l[8u + grp];
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        const uint32_t d0 = d_grp * 64u + dt * 8u + t4 * 2u;
        sm.s_out[grp][d0 + 0u] = o0[dt][0] * inv_l0;
        sm.s_out[grp][d0 + 1u] = o0[dt][1] * inv_l0;
        if (has_q1) {
            sm.s_out[8u + grp][d0 + 0u] = o1[dt][0] * inv_l1;
            sm.s_out[8u + grp][d0 + 1u] = o1[dt][1] * inv_l1;
        }
    }
    __syncthreads();
    const uint32_t n_rows = has_q1 ? 16u : 8u;
    for (uint32_t r = d_grp; r < n_rows; r += 4u) {
        const uint32_t q_slot = r >> 3;
        const uint32_t h_loc = r & 7u;
        const uint32_t st = step0 + q_slot;
        const uint32_t h_abs = kvh * 8u + h_loc;
        if constexpr (Bf16GateOut) {
            const uint16_t* gate_ptr = static_cast<const uint16_t*>(q_full_in) +
                                       (static_cast<size_t>(st) * h_q + h_abs) * 512u + 256u;
            uint16_t* dst = static_cast<uint16_t*>(out_in) + (static_cast<size_t>(st) * h_q + h_abs) * 256u;
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t d = j * 32u + lane;
                dst[d] = qsa_f32_to_bf16(sm.s_out[r][d] * qsa_fast_sigmoidf(bf16_to_f32(gate_ptr[d])));
            }
        } else {
            const float* gate_ptr = static_cast<const float*>(q_full_in) +
                                    (static_cast<size_t>(st) * h_q + h_abs) * 512u + 256u;
            float* dst = static_cast<float*>(out_in) + (static_cast<size_t>(st) * h_q + h_abs) * 256u;
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t d = j * 32u + lane;
                dst[d] = sm.s_out[r][d] * qsa_fast_sigmoidf(gate_ptr[d]);
            }
        }
    }
}

// Track D2 / v0.8 (combining qwengine 2.0 native FP8 QK^T swz256_b + ldmatrix.x4 + parallel union merge):
// 4-Query-per-CTA, BN=64 (16 blocks = 64 tokens/tile) Sparse INT4-KV FP8-TC Attention!
// Key upgrades over 2Q BN=32 v2:
//   1. 4Q/CTA (32 Q rows = 2 M=16 pairs) shares KV loads, INT4->FP8 unpacks, and V transposes 2x!
//   2. BN=64 (16 blocks/tile) cuts tile loop iterations, barriers, alpha rescales, and PV fdivs 2x!
//   3. Swizzled 256B FP8 s_q[32][256] + s_k[64][256] with ldmatrix.x4 native FP8 QK^T (0 bank conflicts,
//      0 cross-warp QK^T reduction!).
//   4. Two-level 32-lane warp-parallel 4-way sorted block union merge (zero __syncthreads()!).
//   5. Exact <= 32 KiB SMEM (31.0 KiB -> 3 CTAs/SM = 24 warps/SM on sm_120a!).
__device__ __forceinline__ uint32_t qsa_swz256_b(uint32_t row, uint32_t seg16) {
    return row * 256u + ((seg16 ^ (row & 7u)) << 4);
}

__device__ __forceinline__ uint32_t qsa_vt_col_swiz_bn64(uint32_t dv, uint32_t col) {
    return col ^ ((dv & 6u) << 1) ^ ((dv >> 3) & 3u);
}

__device__ __forceinline__ uint32_t qsa_p_swiz_bn64(uint32_t r, uint32_t chunk4) {
    return (chunk4 ^ ((r & 3u) << 2)) << 2;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ void qsa_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                                const void* ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}
#endif

__device__ __forceinline__ void qsa_store_vt_blk4_bn64(uint32_t* __restrict__ s_vt_slice,
                                                       uint32_t d_loc0,
                                                       uint32_t b_idx,
                                                       uint32_t pv0,
                                                       uint32_t pv1,
                                                       uint32_t pv2,
                                                       uint32_t pv3) {
    const uint32_t u0 = int4x4_to_fp8x4(pv0 & 0xFFFFu);
    const uint32_t u1 = int4x4_to_fp8x4(pv1 & 0xFFFFu);
    const uint32_t u2 = int4x4_to_fp8x4(pv2 & 0xFFFFu);
    const uint32_t u3 = int4x4_to_fp8x4(pv3 & 0xFFFFu);
    const uint32_t a01 = __byte_perm(u0, u1, 0x5140u);
    const uint32_t a23 = __byte_perm(u2, u3, 0x5140u);
    const uint32_t b01 = __byte_perm(u0, u1, 0x7362u);
    const uint32_t b23 = __byte_perm(u2, u3, 0x7362u);
    s_vt_slice[(d_loc0 + 0u) * 16u + qsa_vt_col_swiz_bn64(d_loc0 + 0u, b_idx)] = __byte_perm(a01, a23, 0x5410u);
    s_vt_slice[(d_loc0 + 1u) * 16u + qsa_vt_col_swiz_bn64(d_loc0 + 1u, b_idx)] = __byte_perm(a01, a23, 0x7632u);
    s_vt_slice[(d_loc0 + 2u) * 16u + qsa_vt_col_swiz_bn64(d_loc0 + 2u, b_idx)] = __byte_perm(b01, b23, 0x5410u);
    s_vt_slice[(d_loc0 + 3u) * 16u + qsa_vt_col_swiz_bn64(d_loc0 + 3u, b_idx)] = __byte_perm(b01, b23, 0x7632u);

    const uint32_t h0 = int4x4_to_fp8x4(pv0 >> 16);
    const uint32_t h1 = int4x4_to_fp8x4(pv1 >> 16);
    const uint32_t h2 = int4x4_to_fp8x4(pv2 >> 16);
    const uint32_t h3 = int4x4_to_fp8x4(pv3 >> 16);
    const uint32_t c01 = __byte_perm(h0, h1, 0x5140u);
    const uint32_t c23 = __byte_perm(h2, h3, 0x5140u);
    const uint32_t d01 = __byte_perm(h0, h1, 0x7362u);
    const uint32_t d23 = __byte_perm(h2, h3, 0x7362u);
    s_vt_slice[(d_loc0 + 4u) * 16u + qsa_vt_col_swiz_bn64(d_loc0 + 4u, b_idx)] = __byte_perm(c01, c23, 0x5410u);
    s_vt_slice[(d_loc0 + 5u) * 16u + qsa_vt_col_swiz_bn64(d_loc0 + 5u, b_idx)] = __byte_perm(c01, c23, 0x7632u);
    s_vt_slice[(d_loc0 + 6u) * 16u + qsa_vt_col_swiz_bn64(d_loc0 + 6u, b_idx)] = __byte_perm(d01, d23, 0x5410u);
    s_vt_slice[(d_loc0 + 7u) * 16u + qsa_vt_col_swiz_bn64(d_loc0 + 7u, b_idx)] = __byte_perm(d01, d23, 0x7632u);
}

// Warp-parallel 32-lane sorted union of two strictly increasing 16-element arrays A[0..15] & B[0..15]
// with accompanying bitmasks ma/mb -> top 16 unique ascending elements in dst_val[0..15] & dst_m[0..15].
__device__ __forceinline__ void qsa_warp_merge16_pair(const int32_t* __restrict__ a_val,
                                                      const uint8_t* __restrict__ a_m,
                                                      const int32_t* __restrict__ b_val,
                                                      const uint8_t* __restrict__ b_m,
                                                      uint8_t fixed_ma,
                                                      uint8_t fixed_mb,
                                                      int32_t* __restrict__ dst_val,
                                                      uint8_t* __restrict__ dst_m,
                                                      uint32_t lane) {
    const uint32_t is_b = lane >> 4;
    const uint32_t idx = lane & 15u;
    const int32_t* mine = is_b ? b_val : a_val;
    const int32_t* other = is_b ? a_val : b_val;
    const int32_t val = mine[idx];
    int32_t lo = 0;
    if (other[lo + 8] < val) lo += 8;
    if (other[lo + 4] < val) lo += 4;
    if (other[lo + 2] < val) lo += 2;
    if (other[lo + 1] < val) lo += 1;
    if (other[lo] < val) lo += 1;
    const bool has_eq = (lo < 16) && (other[lo] == val);
    const uint32_t eq_ballot = __ballot_sync(0xffffffffu, has_eq);
    const uint32_t my_eq_mask = is_b ? (eq_ballot >> 16) : (eq_ballot & 0xFFFFu);
    const int32_t dups_before = __popc(my_eq_mask & ((1u << idx) - 1u));
    const int32_t rank = static_cast<int32_t>(idx) + lo - dups_before;
    if (rank < 16 && (!is_b || !has_eq)) {
        const uint8_t my_m = is_b ? (b_m ? b_m[idx] : fixed_mb) : (a_m ? a_m[idx] : fixed_ma);
        uint8_t om = 0u;
        if (has_eq) {
            om = is_b ? (a_m ? a_m[lo] : fixed_ma) : (b_m ? b_m[lo] : fixed_mb);
        }
        dst_val[rank] = val;
        dst_m[rank] = static_cast<uint8_t>(my_m | om);
    }
    __syncwarp();
}

template <bool Fp8Q, bool Bf16GateOut, bool CompactBlocks, bool UseQmmaSf = true>
__global__ void __launch_bounds__(256, 2)
qsa_prefill_sparse_i4_tc_4q_bn64_kernel(const void* __restrict__ q_in,
                                        const float* __restrict__ q_sc_in,
                                        const int8_t* __restrict__ k_cache,
                                        const uint16_t* __restrict__ k_scales,
                                        const int8_t* __restrict__ v_cache,
                                        const uint16_t* __restrict__ v_scales,
                                        const void* __restrict__ q_full_in,
                                        void* __restrict__ out_in,
                                        int32_t base_pos,
                                        uint32_t batch,
                                        uint32_t h_q,
                                        uint32_t h_kv,
                                        const int32_t* __restrict__ selected_batch,
                                        int32_t budget,
                                        QsaKvView kv) {
    union QsaSparse4QBn64Smem {
        struct {
            alignas(16) uint8_t s_q[32][256];       //  8,192 B (swizzled FP8 Q: 4 queries x 8 heads)
            union {
                alignas(16) uint8_t s_k[64][256];   // 16,384 B (disjoint swizzled FP8 K -> 3 barriers/tile!)
                struct {
                    alignas(16) float s_qsc[32];    //    128 B (init only, before first K load)
                    alignas(16) int32_t s_mval[32]; //    128 B (merge only, while s_k is dead!)
                    alignas(16) uint8_t s_mmask[48];//     48 B (merge only, while s_k is dead!)
                } tmp;
            } u_k;                                  // 16,384 B
            alignas(16) uint32_t s_vt[4][1024];     // 16,384 B (disjoint swizzled FP8 V^T)
            alignas(16) uint16_t s_ksc[8][64];      //  1,024 B (transposed FP16 K scales [g][tok] -> LDS.32!)
            alignas(16) uint16_t s_vsc[8][64];      //  1,024 B (transposed FP16 V scales [g][tok] -> LDS.64!)
            alignas(16) uint16_t s_p[32][64];       //  4,096 B (swizzled FP16 softmax probs)
            alignas(16) float s_rmax[2][4][16];     //    512 B (per-N-warp row max)
            alignas(16) float s_rsum[2][4][16];     //    512 B (per-N-warp row sum)
            alignas(16) int32_t s_sel[4][32];       //    512 B (32-block staging x 4 queries)
            alignas(16) int32_t s_blk[2][16];       //    128 B (double-buffered 16-block schedule)
            alignas(16) uint64_t s_mask[2][4];      //     64 B (64-token bitmasks x 4 queries)
            int32_t s_nb[2];                        //      8 B
            int32_t s_i[4];                         //     16 B
            int32_t s_base[4];                      //     16 B
            int32_t s_nblk[4];                      //     16 B
            int32_t s_totblk[4];                    //     16 B
            int32_t s_tblk[4];                      //     16 B
            int32_t s_tlen[4];                      //     16 B
            const int32_t* s_sel_ptr[4];            //     32 B
            int32_t s_min_tblk;                     //      4 B
            uint32_t s_has_q_mask;                  //      4 B
        } kv;                                       // 48,976 B <= 49,152 B (48 KiB static SMEM!)
        alignas(16) float s_out[16][256];           // 16,384 B (epilogue, 2 sequential 16-row passes)
    };
    static_assert(sizeof(QsaSparse4QBn64Smem) <= 49152u, "QsaSparse4QBn64Smem must fit <= 48 KiB static SMEM");
    __shared__ QsaSparse4QBn64Smem sm;

    const uint32_t kvh = blockIdx.x;
    const uint32_t step_base = blockIdx.y * 4u;
    if (step_base >= batch) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;       // 0..7
    const uint32_t qp = wid >> 2;        // 0 or 1 (Q-pair: {q0,q1} or {q2,q3})
    const uint32_t nw = wid & 3u;        // 0..3 (N-warp in QK^T, D-warp in PV!)
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;      // 0..7 (GQA head)
    const uint32_t t4 = lane & 3u;

    const uint32_t last_step = min(batch - 1u, step_base + 3u);
    const int32_t max_valid_tok = base_pos + static_cast<int32_t>(last_step) + 1;
    if (max_valid_tok <= 0) return;

    // Initialize CTA-uniform 4-query metadata in SMEM (0 per-thread stack/register arrays!).
    if (tid == 0u) {
        const size_t sel_stride = CompactBlocks ? static_cast<size_t>(static_cast<uint32_t>(budget) >> 2)
                                                : static_cast<size_t>(static_cast<uint32_t>(budget));
        int32_t mt = 0x7FFFFFFF;
        uint32_t hmask = 0u;
#pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t st = step_base + q;
            const bool hq = (st < batch);
            if (hq) hmask |= (1u << q);
            const int32_t sl = hq ? (base_pos + static_cast<int32_t>(st) + 1) : 0;
            const bool use_sp = hq && (selected_batch != nullptr) && (budget > 0) && (sl > budget);
            sm.kv.s_sel_ptr[q] = use_sp ? (selected_batch + static_cast<size_t>(st) * sel_stride) : nullptr;
            const int32_t tl = hq ? (sl & 3) : 0;
            const int32_t nb = hq ? (use_sp ? ((budget - tl) >> 2) : (sl >> 2)) : 0;
            const int32_t tb = (tl > 0) ? (sl & ~3) : -1;
            sm.kv.s_tlen[q] = tl;
            sm.kv.s_nblk[q] = nb;
            sm.kv.s_tblk[q] = tb;
            sm.kv.s_totblk[q] = nb + ((tl > 0) ? 1 : 0);
            sm.kv.s_i[q] = 0;
            sm.kv.s_base[q] = 0;
            if (tb >= 0 && tb < mt) mt = tb;
        }
        sm.kv.s_min_tblk = mt;
        sm.kv.s_has_q_mask = hmask;
    }

    constexpr float kAttnScaleLog2 = 0.0625f * 1.4426950408889634f;

    // 0. Load pre-quantized FP8 Q or quantize FP32 Q -> swizzled sm.kv.s_q[32][256].
    if constexpr (Fp8Q) {
        const auto* q_fp8_all = static_cast<const uint8_t*>(q_in);
        for (uint32_t r = wid; r < 32u; r += 8u) {
            const uint32_t q_slot = r >> 3;
            const uint32_t h_loc = r & 7u;
            const uint32_t st = step_base + q_slot;
            uint2 v = make_uint2(0u, 0u);
            if (st < batch) {
                const uint32_t h_abs = kvh * 8u + h_loc;
                v = *reinterpret_cast<const uint2*>(q_fp8_all + (static_cast<size_t>(st) * h_q + h_abs) * 256u + lane * 8u);
                if (lane == 0u) sm.kv.u_k.tmp.s_qsc[r] = q_sc_in[static_cast<size_t>(st) * h_q + h_abs] * kAttnScaleLog2;
            } else if (lane == 0u) {
                sm.kv.u_k.tmp.s_qsc[r] = 0.0f;
            }
            *reinterpret_cast<uint2*>(&sm.kv.s_q[0][0] + qsa_swz256_b(r, lane >> 1) + ((lane & 1u) << 3)) = v;
        }
    } else {
        const auto* q_all = static_cast<const float*>(q_in);
        for (uint32_t r = wid; r < 32u; r += 8u) {
            const uint32_t q_slot = r >> 3;
            const uint32_t h_loc = r & 7u;
            const uint32_t st = step_base + q_slot;
            uint2 packed = make_uint2(0u, 0u);
            if (st < batch) {
                const uint32_t h_abs = kvh * 8u + h_loc;
                const float* qp_ptr = q_all + (static_cast<size_t>(st) * h_q + h_abs) * 256u + lane * 8u;
                const float4 q0 = *reinterpret_cast<const float4*>(qp_ptr);
                const float4 q1 = *reinterpret_cast<const float4*>(qp_ptr + 4u);
                float qm = fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w)));
                qm = fmaxf(qm, fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
                qm = warp_max(qm);
                const float qsc = fmaxf(qm * (1.0f / 448.0f), 1e-12f);
                const float inv = 1.0f / qsc;
                const uint16_t p0 = f32x2_to_fp8x2_u16(q0.x * inv, q0.y * inv);
                const uint16_t p1 = f32x2_to_fp8x2_u16(q0.z * inv, q0.w * inv);
                const uint16_t p2 = f32x2_to_fp8x2_u16(q1.x * inv, q1.y * inv);
                const uint16_t p3 = f32x2_to_fp8x2_u16(q1.z * inv, q1.w * inv);
                packed = make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                                    static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
                if (lane == 0u) sm.kv.u_k.tmp.s_qsc[r] = qsc * kAttnScaleLog2;
            } else if (lane == 0u) {
                sm.kv.u_k.tmp.s_qsc[r] = 0.0f;
            }
            *reinterpret_cast<uint2*>(&sm.kv.s_q[0][0] + qsa_swz256_b(r, lane >> 1) + ((lane & 1u) << 3)) = packed;
        }
    }
    __syncthreads();

    // Stage first 32 blocks of sel[0..3] into sm.kv.s_sel[0..3][0..31] (warps 0..3).
    if (wid < 4u) {
        const int32_t idx = static_cast<int32_t>(lane);
        if (idx < sm.kv.s_nblk[wid]) {
            const int32_t* sp = sm.kv.s_sel_ptr[wid];
            sm.kv.s_sel[wid][lane] = sp ? (CompactBlocks ? sp[idx] : sp[idx * 4]) : (idx * 4);
        }
    }
    __syncthreads();

    const float qsc0 = sm.kv.u_k.tmp.s_qsc[qp * 16u + grp];
    const float qsc1 = sm.kv.u_k.tmp.s_qsc[qp * 16u + 8u + grp];

    float m_cur0 = -1e30f;
    float m_cur1 = -1e30f;
    float l_cur0 = 0.0f;
    float l_cur1 = 0.0f;
    float o0[8][2];
    float o1[8][2];
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        o0[dt][0] = 0.0f; o0[dt][1] = 0.0f;
        o1[dt][0] = 0.0f; o1[dt][1] = 0.0f;
    }

    const uint32_t d_w4 = lane >> 3;
    const uint32_t d_loc0 = (lane & 7u) * 8u;
    uint32_t* vt_dst = &sm.kv.s_vt[d_w4][0];

    // Two-level 32-lane warp-parallel 4-way merge (in Warp 0) with exact scalar fallback near list end.
    auto merge_next_tile_4q = [&](uint32_t dst_buf) {
        if (wid != 0u) return;
        const int32_t ci0 = sm.kv.s_i[0];
        const int32_t ci1 = sm.kv.s_i[1];
        const int32_t ci2 = sm.kv.s_i[2];
        const int32_t ci3 = sm.kv.s_i[3];
        const int32_t o_0 = ci0 - sm.kv.s_base[0];
        const int32_t o_1 = ci1 - sm.kv.s_base[1];
        const int32_t o_2 = ci2 - sm.kv.s_base[2];
        const int32_t o_3 = ci3 - sm.kv.s_base[3];
        const int32_t mt = sm.kv.s_min_tblk;
        const bool can_par =
            ((sm.kv.s_has_q_mask & 8u) != 0u) &&
            (ci0 + 16 <= sm.kv.s_nblk[0]) && (ci1 + 16 <= sm.kv.s_nblk[1]) &&
            (ci2 + 16 <= sm.kv.s_nblk[2]) && (ci3 + 16 <= sm.kv.s_nblk[3]) &&
            (o_0 >= 0 && o_0 + 16 <= 32) && (o_1 >= 0 && o_1 + 16 <= 32) &&
            (o_2 >= 0 && o_2 + 16 <= 32) && (o_3 >= 0 && o_3 + 16 <= 32) &&
            (sm.kv.s_sel[0][o_0 + 15] < mt) && (sm.kv.s_sel[1][o_1 + 15] < mt) &&
            (sm.kv.s_sel[2][o_2 + 15] < mt) && (sm.kv.s_sel[3][o_3 + 15] < mt);
        if (can_par) {
            qsa_warp_merge16_pair(sm.kv.s_sel[0] + o_0, nullptr, sm.kv.s_sel[1] + o_1, nullptr,
                                  1u, 2u, &sm.kv.u_k.tmp.s_mval[0], &sm.kv.u_k.tmp.s_mmask[0], lane);
            qsa_warp_merge16_pair(sm.kv.s_sel[2] + o_2, nullptr, sm.kv.s_sel[3] + o_3, nullptr,
                                  4u, 8u, &sm.kv.u_k.tmp.s_mval[16], &sm.kv.u_k.tmp.s_mmask[16], lane);
            qsa_warp_merge16_pair(&sm.kv.u_k.tmp.s_mval[0], &sm.kv.u_k.tmp.s_mmask[0], &sm.kv.u_k.tmp.s_mval[16], &sm.kv.u_k.tmp.s_mmask[16],
                                  0u, 0u, &sm.kv.s_blk[dst_buf][0], &sm.kv.u_k.tmp.s_mmask[32], lane);
            const uint8_t fm = (lane < 16u) ? sm.kv.u_k.tmp.s_mmask[32u + lane] : 0u;
            const uint32_t b0 = __ballot_sync(0xffffffffu, (fm & 1u) != 0u);
            const uint32_t b1 = __ballot_sync(0xffffffffu, (fm & 2u) != 0u);
            const uint32_t b2 = __ballot_sync(0xffffffffu, (fm & 4u) != 0u);
            const uint32_t b3 = __ballot_sync(0xffffffffu, (fm & 8u) != 0u);
            if (lane < 4u) {
                const uint32_t bm16 = (lane == 0u) ? b0 : ((lane == 1u) ? b1 : ((lane == 2u) ? b2 : b3));
                uint64_t m64 = 0ull;
#pragma unroll
                for (uint32_t r = 0u; r < 16u; ++r) {
                    if ((bm16 >> r) & 1u) m64 |= (0xFull << (r * 4u));
                }
                sm.kv.s_mask[dst_buf][lane] = m64;
                sm.kv.s_i[lane] += __popc(bm16);
                if (lane == 0u) sm.kv.s_nb[dst_buf] = 16;
            }
            return;
        }
        if (lane == 0u) {
            int32_t ci[4] = {ci0, ci1, ci2, ci3};
            uint64_t mq[4] = {0ull, 0ull, 0ull, 0ull};
            int32_t nb_tile = 0;
            while (nb_tile < 16) {
                int32_t bv[4];
                int32_t bm = 0x7FFFFFFF;
#pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    if (ci[q] < sm.kv.s_nblk[q]) {
                        bv[q] = sm.kv.s_sel[q][ci[q] - sm.kv.s_base[q]];
                    } else if (ci[q] < sm.kv.s_totblk[q]) {
                        bv[q] = sm.kv.s_tblk[q];
                    } else {
                        bv[q] = 0x7FFFFFFF;
                    }
                    if (bv[q] < bm) bm = bv[q];
                }
                if (bm == 0x7FFFFFFF) break;
                sm.kv.s_blk[dst_buf][nb_tile] = bm;
#pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    if (bv[q] == bm) {
                        const uint64_t nib = (ci[q] < sm.kv.s_nblk[q]) ? 0xFull
                                                                       : ((1ull << sm.kv.s_tlen[q]) - 1ull);
                        mq[q] |= (nib << (nb_tile * 4));
                        ++ci[q];
                    }
                }
                ++nb_tile;
            }
#pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                sm.kv.s_i[q] = ci[q];
                sm.kv.s_mask[dst_buf][q] = mq[q];
            }
            sm.kv.s_nb[dst_buf] = nb_tile;
        }
    };

    // 8 warps load 16 blocks (2 blocks = 8 tokens/warp). Writes K scales directly to disjoint transposed s_ksc!
    auto load_k_tile = [&](uint32_t src_buf, int32_t nb_t, uint32_t pk_out[2][4]) {
#pragma unroll
        for (uint32_t sb = 0u; sb < 2u; ++sb) {
            const uint32_t b_idx = wid + sb * 8u;
            uint4 ks = make_uint4(0u, 0u, 0u, 0u);
            if (static_cast<int32_t>(b_idx) < nb_t) {
                const int32_t abs_base = sm.kv.s_blk[src_buf][b_idx];
                const uint8_t* pg = (kv.pages != nullptr)
                                        ? kv_layer_page_ro(kv, static_cast<uint32_t>(abs_base) >> QsaKvView::kPageShift)
                                        : nullptr;
                const uint8_t* k_base = pg ? (pg + QsaKvView::kQ4KDataOff) : reinterpret_cast<const uint8_t*>(k_cache);
                const uint16_t* ks_base = pg ? reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4KScaleOff) : k_scales;
                const uint32_t loc_base = pg ? (static_cast<uint32_t>(abs_base) & QsaKvView::kPageMask)
                                             : static_cast<uint32_t>(abs_base);
                if (abs_base + 3 < max_valid_tok) {
                    const size_t r0 = static_cast<size_t>(loc_base) * h_kv + kvh;
                    const uint32_t* kp = reinterpret_cast<const uint32_t*>(k_base + r0 * 128u) + lane;
                    const size_t step_u32 = static_cast<size_t>(h_kv) * 32u;
                    pk_out[sb][0] = kp[0u];
                    pk_out[sb][1] = kp[step_u32];
                    pk_out[sb][2] = kp[step_u32 * 2u];
                    pk_out[sb][3] = kp[step_u32 * 3u];
                    if (lane < 4u) {
                        const size_t rs = static_cast<size_t>(loc_base + lane) * h_kv + kvh;
                        ks = *reinterpret_cast<const uint4*>(ks_base + rs * 8u);
                    }
                } else {
#pragma unroll
                    for (int32_t j = 0; j < 4; ++j) {
                        const int32_t t = abs_base + j;
                        if (t < max_valid_tok) {
                            const size_t ridx = static_cast<size_t>(loc_base + static_cast<uint32_t>(j)) * h_kv + kvh;
                            pk_out[sb][j] = reinterpret_cast<const uint32_t*>(k_base + ridx * 128u)[lane];
                        } else {
                            pk_out[sb][j] = 0u;
                        }
                    }
                    if (lane < 4u) {
                        const int32_t t = abs_base + static_cast<int32_t>(lane);
                        if (t < max_valid_tok) {
                            const size_t ridx = static_cast<size_t>(loc_base + lane) * h_kv + kvh;
                            ks = *reinterpret_cast<const uint4*>(ks_base + ridx * 8u);
                        }
                    }
                }
            } else {
                pk_out[sb][0] = 0u; pk_out[sb][1] = 0u; pk_out[sb][2] = 0u; pk_out[sb][3] = 0u;
            }
            if (lane < 4u) {
                const uint32_t tok = b_idx * 4u + lane;
                sm.kv.s_ksc[0][tok] = static_cast<uint16_t>(ks.x & 0xFFFFu);
                sm.kv.s_ksc[1][tok] = static_cast<uint16_t>(ks.x >> 16);
                sm.kv.s_ksc[2][tok] = static_cast<uint16_t>(ks.y & 0xFFFFu);
                sm.kv.s_ksc[3][tok] = static_cast<uint16_t>(ks.y >> 16);
                sm.kv.s_ksc[4][tok] = static_cast<uint16_t>(ks.z & 0xFFFFu);
                sm.kv.s_ksc[5][tok] = static_cast<uint16_t>(ks.z >> 16);
                sm.kv.s_ksc[6][tok] = static_cast<uint16_t>(ks.w & 0xFFFFu);
                sm.kv.s_ksc[7][tok] = static_cast<uint16_t>(ks.w >> 16);
            }
        }
    };

    auto load_v_tile = [&](uint32_t src_buf, int32_t nb_t, uint32_t pv_out[2][4], uint4 vsc_out[2]) {
#pragma unroll
        for (uint32_t sb = 0u; sb < 2u; ++sb) {
            const uint32_t b_idx = wid + sb * 8u;
            if (static_cast<int32_t>(b_idx) < nb_t) {
                const int32_t abs_base = sm.kv.s_blk[src_buf][b_idx];
                const uint8_t* pg = (kv.pages != nullptr)
                                        ? kv_layer_page_ro(kv, static_cast<uint32_t>(abs_base) >> QsaKvView::kPageShift)
                                        : nullptr;
                const uint8_t* v_base = pg ? (pg + QsaKvView::kQ4VDataOff) : reinterpret_cast<const uint8_t*>(v_cache);
                const uint16_t* vs_base = pg ? reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4VScaleOff) : v_scales;
                const uint32_t loc_base = pg ? (static_cast<uint32_t>(abs_base) & QsaKvView::kPageMask)
                                             : static_cast<uint32_t>(abs_base);
                if (abs_base + 3 < max_valid_tok) {
                    const size_t r0 = static_cast<size_t>(loc_base) * h_kv + kvh;
                    const uint32_t* vp = reinterpret_cast<const uint32_t*>(v_base + r0 * 128u) + lane;
                    const size_t step_u32 = static_cast<size_t>(h_kv) * 32u;
                    pv_out[sb][0] = vp[0u];
                    pv_out[sb][1] = vp[step_u32];
                    pv_out[sb][2] = vp[step_u32 * 2u];
                    pv_out[sb][3] = vp[step_u32 * 3u];
                    if (lane < 4u) {
                        const size_t rs = static_cast<size_t>(loc_base + lane) * h_kv + kvh;
                        vsc_out[sb] = *reinterpret_cast<const uint4*>(vs_base + rs * 8u);
                    }
                } else {
#pragma unroll
                    for (int32_t j = 0; j < 4; ++j) {
                        const int32_t t = abs_base + j;
                        if (t < max_valid_tok) {
                            const size_t ridx = static_cast<size_t>(loc_base + static_cast<uint32_t>(j)) * h_kv + kvh;
                            pv_out[sb][j] = reinterpret_cast<const uint32_t*>(v_base + ridx * 128u)[lane];
                        } else {
                            pv_out[sb][j] = 0u;
                        }
                    }
                    if (lane < 4u) {
                        const int32_t t = abs_base + static_cast<int32_t>(lane);
                        if (t < max_valid_tok) {
                            const size_t ridx = static_cast<size_t>(loc_base + lane) * h_kv + kvh;
                            vsc_out[sb] = *reinterpret_cast<const uint4*>(vs_base + ridx * 8u);
                        } else {
                            vsc_out[sb] = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                }
            } else {
                pv_out[sb][0] = 0u; pv_out[sb][1] = 0u; pv_out[sb][2] = 0u; pv_out[sb][3] = 0u;
                if (lane < 4u) vsc_out[sb] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    // Prologue: merge tile 0, load tile 0 K -> swizzled s_k/s_ksc, issue tile 0 V prefetch.
    merge_next_tile_4q(0u);
    __syncthreads();

    uint32_t kv_reg[2][4];
    uint4 vsc_reg[2];
    vsc_reg[0] = make_uint4(0u, 0u, 0u, 0u);
    vsc_reg[1] = make_uint4(0u, 0u, 0u, 0u);
    uint32_t cur_buf = 0u;
    int32_t cur_nb = sm.kv.s_nb[0];
    if (cur_nb > 0) {
        load_k_tile(0u, cur_nb, kv_reg);
#pragma unroll
        for (uint32_t sb = 0u; sb < 2u; ++sb) {
            const uint32_t t_base = (wid + sb * 8u) * 4u;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                *reinterpret_cast<uint2*>(&sm.kv.u_k.s_k[0][0] +
                                          qsa_swz256_b(t_base + j, lane >> 1) + ((lane & 1u) << 3)) =
                    make_uint2(int4x4_to_fp8x4(kv_reg[sb][j] & 0xFFFFu), int4x4_to_fp8x4(kv_reg[sb][j] >> 16));
            }
        }
        load_v_tile(0u, cur_nb, kv_reg, vsc_reg);
        __syncthreads();
    }

    // 1. Main software-pipelined 64-token (16-block) sparse tile loop (ONLY 3 barriers/tile!).
    while (cur_nb > 0) {
        const uint32_t next_buf = cur_buf ^ 1u;

        // Step 1: Full-D native FP8 QK^T + write V -> disjoint s_vt/s_vsc!
        float ps0[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
        float ps1[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
        const uint32_t c_base = nw * 16u + t4 * 2u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        const uint32_t a_mat = lane >> 3;
        const uint32_t a_row = qp * 16u + (lane & 7u) + ((a_mat & 1u) << 3);
        const uint32_t a_half = a_mat >> 1;
        const uint32_t b_mat = lane >> 3;
        const uint32_t b_row = nw * 16u + (lane & 7u) + ((b_mat & 2u) << 2);
        const uint32_t b_half = b_mat & 1u;
#pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) {
            uint32_t qa0, qa1, qa2, qa3, kb0, kb1, kb2, kb3;
            qsa_ldmatrix_x4(qa0, qa1, qa2, qa3, &sm.kv.s_q[0][0] + qsa_swz256_b(a_row, g * 2u + a_half));
            qsa_ldmatrix_x4(kb0, kb1, kb2, kb3, &sm.kv.u_k.s_k[0][0] + qsa_swz256_b(b_row, g * 2u + b_half));
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            mma_m16n8k32_fp8<UseQmmaSf>(t0, t1, t2, t3, qa0, qa1, qa2, qa3, kb0, kb1);
            mma_m16n8k32_fp8<UseQmmaSf>(u0, u1, u2, u3, qa0, qa1, qa2, qa3, kb2, kb3);
            const float2 ks0 = __half22float2(*reinterpret_cast<const __half2*>(&sm.kv.s_ksc[g][c_base]));
            const float2 ks1 = __half22float2(*reinterpret_cast<const __half2*>(&sm.kv.s_ksc[g][c_base + 8u]));
            ps0[0][0] = fmaf(t0, ks0.x, ps0[0][0]);
            ps0[0][1] = fmaf(t1, ks0.y, ps0[0][1]);
            ps1[0][0] = fmaf(t2, ks0.x, ps1[0][0]);
            ps1[0][1] = fmaf(t3, ks0.y, ps1[0][1]);
            ps0[1][0] = fmaf(u0, ks1.x, ps0[1][0]);
            ps0[1][1] = fmaf(u1, ks1.y, ps0[1][1]);
            ps1[1][0] = fmaf(u2, ks1.x, ps1[1][0]);
            ps1[1][1] = fmaf(u3, ks1.y, ps1[1][1]);
        }
#else
        const uint32_t r_a = qp * 16u + grp;
        const uint32_t r_b = qp * 16u + 8u + grp;
#pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) {
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
#pragma unroll
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t seg = g * 2u + sub;
                const uint32_t a0 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.s_q[0][0] + qsa_swz256_b(r_a, seg) + t4 * 2u));
                const uint32_t a1 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.s_q[0][0] + qsa_swz256_b(r_b, seg) + t4 * 2u));
                const uint32_t a2 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.s_q[0][0] + qsa_swz256_b(r_a, seg) + 8u + t4 * 2u));
                const uint32_t a3 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.s_q[0][0] + qsa_swz256_b(r_b, seg) + 8u + t4 * 2u));
                const uint32_t kr0 = nw * 16u + grp;
                const uint32_t kr1 = nw * 16u + 8u + grp;
                const uint32_t b00 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.u_k.s_k[0][0] + qsa_swz256_b(kr0, seg) + t4 * 2u));
                const uint32_t b01 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.u_k.s_k[0][0] + qsa_swz256_b(kr0, seg) + 8u + t4 * 2u));
                const uint32_t b10 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.u_k.s_k[0][0] + qsa_swz256_b(kr1, seg) + t4 * 2u));
                const uint32_t b11 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.u_k.s_k[0][0] + qsa_swz256_b(kr1, seg) + 8u + t4 * 2u));
                mma_m16n8k16_f16(t0, t1, t2, t3, a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f16(u0, u1, u2, u3, a0, a1, a2, a3, b10, b11);
            }
            const float2 ks0 = __half22float2(*reinterpret_cast<const __half2*>(&sm.kv.s_ksc[g][c_base]));
            const float2 ks1 = __half22float2(*reinterpret_cast<const __half2*>(&sm.kv.s_ksc[g][c_base + 8u]));
            ps0[0][0] = fmaf(t0, ks0.x, ps0[0][0]);
            ps0[0][1] = fmaf(t1, ks0.y, ps0[0][1]);
            ps1[0][0] = fmaf(t2, ks0.x, ps1[0][0]);
            ps1[0][1] = fmaf(t3, ks0.y, ps1[0][1]);
            ps0[1][0] = fmaf(u0, ks1.x, ps0[1][0]);
            ps0[1][1] = fmaf(u1, ks1.y, ps0[1][1]);
            ps1[1][0] = fmaf(u2, ks1.x, ps1[1][0]);
            ps1[1][1] = fmaf(u3, ks1.y, ps1[1][1]);
        }
#endif
        const uint64_t mq0 = sm.kv.s_mask[cur_buf][qp * 2u + 0u];
        const uint64_t mq1 = sm.kv.s_mask[cur_buf][qp * 2u + 1u];
        ps0[0][0] = ((mq0 >> (c_base + 0u)) & 1ull) ? (ps0[0][0] * qsc0) : -1e30f;
        ps0[0][1] = ((mq0 >> (c_base + 1u)) & 1ull) ? (ps0[0][1] * qsc0) : -1e30f;
        ps0[1][0] = ((mq0 >> (c_base + 8u)) & 1ull) ? (ps0[1][0] * qsc0) : -1e30f;
        ps0[1][1] = ((mq0 >> (c_base + 9u)) & 1ull) ? (ps0[1][1] * qsc0) : -1e30f;
        ps1[0][0] = ((mq1 >> (c_base + 0u)) & 1ull) ? (ps1[0][0] * qsc1) : -1e30f;
        ps1[0][1] = ((mq1 >> (c_base + 1u)) & 1ull) ? (ps1[0][1] * qsc1) : -1e30f;
        ps1[1][0] = ((mq1 >> (c_base + 8u)) & 1ull) ? (ps1[1][0] * qsc1) : -1e30f;
        ps1[1][1] = ((mq1 >> (c_base + 9u)) & 1ull) ? (ps1[1][1] * qsc1) : -1e30f;

        float rm0 = fmaxf(fmaxf(ps0[0][0], ps0[0][1]), fmaxf(ps0[1][0], ps0[1][1]));
        float rm1 = fmaxf(fmaxf(ps1[0][0], ps1[0][1]), fmaxf(ps1[1][0], ps1[1][1]));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
        if (t4 == 0u) {
            sm.kv.s_rmax[qp][nw][grp] = rm0;
            sm.kv.s_rmax[qp][nw][8u + grp] = rm1;
        }

        // Write V -> disjoint s_vt & s_vsc BEFORE Barrier #1 (kills vsc_reg before softmax/PV!).
#pragma unroll
        for (uint32_t sb = 0u; sb < 2u; ++sb) {
            const uint32_t b_idx = wid + sb * 8u;
            qsa_store_vt_blk4_bn64(vt_dst, d_loc0, b_idx,
                                   kv_reg[sb][0], kv_reg[sb][1], kv_reg[sb][2], kv_reg[sb][3]);
            if (lane < 4u) {
                const uint32_t tok = b_idx * 4u + lane;
                const uint4 vs = vsc_reg[sb];
                sm.kv.s_vsc[0][tok] = static_cast<uint16_t>(vs.x & 0xFFFFu);
                sm.kv.s_vsc[1][tok] = static_cast<uint16_t>(vs.x >> 16);
                sm.kv.s_vsc[2][tok] = static_cast<uint16_t>(vs.y & 0xFFFFu);
                sm.kv.s_vsc[3][tok] = static_cast<uint16_t>(vs.y >> 16);
                sm.kv.s_vsc[4][tok] = static_cast<uint16_t>(vs.z & 0xFFFFu);
                sm.kv.s_vsc[5][tok] = static_cast<uint16_t>(vs.z >> 16);
                sm.kv.s_vsc[6][tok] = static_cast<uint16_t>(vs.w & 0xFFFFu);
                sm.kv.s_vsc[7][tok] = static_cast<uint16_t>(vs.w >> 16);
            }
        }

        // Coalesced refill of s_sel[0..3][0..31] before Barrier #1 (warps 0..3).
        if (wid < 4u) {
            const int32_t ci = sm.kv.s_i[wid];
            const int32_t nb_q = sm.kv.s_nblk[wid];
            if (sm.kv.s_base[wid] + 32 < nb_q && ci + 16 > sm.kv.s_base[wid] + 32) {
                const int32_t idx = ci + static_cast<int32_t>(lane);
                if (idx < nb_q) {
                    const int32_t* sp = sm.kv.s_sel_ptr[wid];
                    sm.kv.s_sel[wid][lane] = sp ? (CompactBlocks ? sp[idx] : sp[idx * 4]) : (idx * 4);
                }
                if (lane == 0u) sm.kv.s_base[wid] = ci;
            }
        }
        __syncthreads();  // Barrier #1: s_k/s_ksc DEAD; s_rmax, s_vt, s_vsc & s_sel READY!

        // Step 2: Register softmax (ps stays in registers!) + store swizzled FP16 s_p + merge next!
        const float gmax0 = fmaxf(fmaxf(sm.kv.s_rmax[qp][0][grp], sm.kv.s_rmax[qp][1][grp]),
                                  fmaxf(sm.kv.s_rmax[qp][2][grp], sm.kv.s_rmax[qp][3][grp]));
        const float gmax1 = fmaxf(fmaxf(sm.kv.s_rmax[qp][0][8u + grp], sm.kv.s_rmax[qp][1][8u + grp]),
                                  fmaxf(sm.kv.s_rmax[qp][2][8u + grp], sm.kv.s_rmax[qp][3][8u + grp]));
        const bool has0 = (gmax0 > -1e29f);
        const bool has1 = (gmax1 > -1e29f);
        const float nm0 = has0 ? fmaxf(m_cur0, gmax0) : m_cur0;
        const float nm1 = has1 ? fmaxf(m_cur1, gmax1) : m_cur1;
        const float alpha0 = has0 ? ((l_cur0 > 0.0f) ? exp2f(m_cur0 - nm0) : 0.0f) : 1.0f;
        const float alpha1 = has1 ? ((l_cur1 > 0.0f) ? exp2f(m_cur1 - nm1) : 0.0f) : 1.0f;
        {
            const float e00 = (has0 && ((mq0 >> (c_base + 0u)) & 1ull)) ? exp2f(ps0[0][0] - nm0) : 0.0f;
            const float e01 = (has0 && ((mq0 >> (c_base + 1u)) & 1ull)) ? exp2f(ps0[0][1] - nm0) : 0.0f;
            const float e02 = (has0 && ((mq0 >> (c_base + 8u)) & 1ull)) ? exp2f(ps0[1][0] - nm0) : 0.0f;
            const float e03 = (has0 && ((mq0 >> (c_base + 9u)) & 1ull)) ? exp2f(ps0[1][1] - nm0) : 0.0f;
            const float e10 = (has1 && ((mq1 >> (c_base + 0u)) & 1ull)) ? exp2f(ps1[0][0] - nm1) : 0.0f;
            const float e11 = (has1 && ((mq1 >> (c_base + 1u)) & 1ull)) ? exp2f(ps1[0][1] - nm1) : 0.0f;
            const float e12 = (has1 && ((mq1 >> (c_base + 8u)) & 1ull)) ? exp2f(ps1[1][0] - nm1) : 0.0f;
            const float e13 = (has1 && ((mq1 >> (c_base + 9u)) & 1ull)) ? exp2f(ps1[1][1] - nm1) : 0.0f;
            const uint32_t r0 = qp * 16u + grp;
            const uint32_t r1 = qp * 16u + 8u + grp;
            const uint32_t c_lo = c_base;
            const uint32_t c_hi = c_base + 8u;
            *reinterpret_cast<uint32_t*>(&sm.kv.s_p[r0][qsa_p_swiz_bn64(r0, c_lo >> 2) + (c_lo & 3u)]) =
                pack_f32x2_f16x2_u32(e00, e01);
            *reinterpret_cast<uint32_t*>(&sm.kv.s_p[r0][qsa_p_swiz_bn64(r0, c_hi >> 2) + (c_hi & 3u)]) =
                pack_f32x2_f16x2_u32(e02, e03);
            *reinterpret_cast<uint32_t*>(&sm.kv.s_p[r1][qsa_p_swiz_bn64(r1, c_lo >> 2) + (c_lo & 3u)]) =
                pack_f32x2_f16x2_u32(e10, e11);
            *reinterpret_cast<uint32_t*>(&sm.kv.s_p[r1][qsa_p_swiz_bn64(r1, c_hi >> 2) + (c_hi & 3u)]) =
                pack_f32x2_f16x2_u32(e12, e13);
            float rs0 = (e00 + e01) + (e02 + e03);
            float rs1 = (e10 + e11) + (e12 + e13);
            rs0 += __shfl_xor_sync(0xffffffffu, rs0, 1);
            rs0 += __shfl_xor_sync(0xffffffffu, rs0, 2);
            rs1 += __shfl_xor_sync(0xffffffffu, rs1, 1);
            rs1 += __shfl_xor_sync(0xffffffffu, rs1, 2);
            if (t4 == 0u) {
                sm.kv.s_rsum[qp][nw][grp] = rs0;
                sm.kv.s_rsum[qp][nw][8u + grp] = rs1;
            }
        }
        merge_next_tile_4q(next_buf);
        __syncthreads();  // Barrier #2: s_p, s_rsum, and s_blk[next_buf] ready!

        // Update register-resident online softmax state directly.
        if (has0) {
            const float gsum0 = (sm.kv.s_rsum[qp][0][grp] + sm.kv.s_rsum[qp][1][grp]) +
                                (sm.kv.s_rsum[qp][2][grp] + sm.kv.s_rsum[qp][3][grp]);
            l_cur0 = fmaf(l_cur0, alpha0, gsum0);
            m_cur0 = nm0;
        }
        if (has1) {
            const float gsum1 = (sm.kv.s_rsum[qp][0][8u + grp] + sm.kv.s_rsum[qp][1][8u + grp]) +
                                (sm.kv.s_rsum[qp][2][8u + grp] + sm.kv.s_rsum[qp][3][8u + grp]);
            l_cur1 = fmaf(l_cur1, alpha1, gsum1);
            m_cur1 = nm1;
        }

        // Step 3: Prefetch NEXT tile's K BEFORE PV (writes disjoint s_ksc directly -> ZERO sc_reg live across PV!).
        const int32_t next_nb = sm.kv.s_nb[next_buf];
        if (next_nb > 0) {
            load_k_tile(next_buf, next_nb, kv_reg);
        }

        // PV across all 64 keys (d_grp = nw in 0..3 owns 64 dims = 2 group-32 slices!).
        // Conditional __any_sync O-rescale skip: avoids 32 FMULs whenever no row max grew (bit-exact!).
        if (__any_sync(0xffffffffu, alpha0 != 1.0f)) {
#pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                o0[dt][0] *= alpha0;
                o0[dt][1] *= alpha0;
            }
        }
        if (__any_sync(0xffffffffu, alpha1 != 1.0f)) {
#pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                o1[dt][0] *= alpha1;
                o1[dt][1] *= alpha1;
            }
        }
        const uint32_t r0 = qp * 16u + grp;
        const uint32_t r1 = qp * 16u + 8u + grp;
#pragma unroll
        for (uint32_t g2 = 0u; g2 < 2u; ++g2) {
            const uint32_t g = nw * 2u + g2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#pragma unroll
            for (uint32_t kh = 0u; kh < 2u; ++kh) {
                const uint32_t c4_a = kh * 8u + t4;
                const uint32_t c4_b = kh * 8u + 4u + t4;
                const uint2 vsa_u = *reinterpret_cast<const uint2*>(&sm.kv.s_vsc[g][c4_a * 4u]);
                const uint2 vsb_u = *reinterpret_cast<const uint2*>(&sm.kv.s_vsc[g][c4_b * 4u]);
                const __half2 vs01 = *reinterpret_cast<const __half2*>(&vsa_u.x);
                const __half2 vs23 = *reinterpret_cast<const __half2*>(&vsa_u.y);
                const __half2 vs45 = *reinterpret_cast<const __half2*>(&vsb_u.x);
                const __half2 vs67 = *reinterpret_cast<const __half2*>(&vsb_u.y);
                uint32_t pa0, pa2, pa1, pa3;
                float psc0, psc1;
                {
                    const uint2 p0a_u = *reinterpret_cast<const uint2*>(&sm.kv.s_p[r0][qsa_p_swiz_bn64(r0, c4_a)]);
                    const uint2 p0b_u = *reinterpret_cast<const uint2*>(&sm.kv.s_p[r0][qsa_p_swiz_bn64(r0, c4_b)]);
                    const __half2 h0a = __hmul2(*reinterpret_cast<const __half2*>(&p0a_u.x), vs01);
                    const __half2 h0b = __hmul2(*reinterpret_cast<const __half2*>(&p0a_u.y), vs23);
                    const __half2 h0c = __hmul2(*reinterpret_cast<const __half2*>(&p0b_u.x), vs45);
                    const __half2 h0d = __hmul2(*reinterpret_cast<const __half2*>(&p0b_u.y), vs67);
                    const float2 fm0 = __half22float2(__hmax2(__hmax2(h0a, h0b), __hmax2(h0c, h0d)));
                    float pmax0 = fmaxf(fm0.x, fm0.y);
                    pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 1));
                    pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 2));
                    psc0 = fmaxf(pmax0 * (1.0f / 448.0f), 1e-12f);
                    const float inv_p0 = (pmax0 > 0.0f) ? __fdividef(1.0f, psc0) : 0.0f;
                    const float2 f0a = __half22float2(h0a), f0b = __half22float2(h0b);
                    const float2 f0c = __half22float2(h0c), f0d = __half22float2(h0d);
                    pa0 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(f0a.x * inv_p0, f0a.y * inv_p0)) |
                          (static_cast<uint32_t>(f32x2_to_fp8x2_u16(f0b.x * inv_p0, f0b.y * inv_p0)) << 16);
                    pa2 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(f0c.x * inv_p0, f0c.y * inv_p0)) |
                          (static_cast<uint32_t>(f32x2_to_fp8x2_u16(f0d.x * inv_p0, f0d.y * inv_p0)) << 16);
                }
                {
                    const uint2 p1a_u = *reinterpret_cast<const uint2*>(&sm.kv.s_p[r1][qsa_p_swiz_bn64(r1, c4_a)]);
                    const uint2 p1b_u = *reinterpret_cast<const uint2*>(&sm.kv.s_p[r1][qsa_p_swiz_bn64(r1, c4_b)]);
                    const __half2 h1a = __hmul2(*reinterpret_cast<const __half2*>(&p1a_u.x), vs01);
                    const __half2 h1b = __hmul2(*reinterpret_cast<const __half2*>(&p1a_u.y), vs23);
                    const __half2 h1c = __hmul2(*reinterpret_cast<const __half2*>(&p1b_u.x), vs45);
                    const __half2 h1d = __hmul2(*reinterpret_cast<const __half2*>(&p1b_u.y), vs67);
                    const float2 fm1 = __half22float2(__hmax2(__hmax2(h1a, h1b), __hmax2(h1c, h1d)));
                    float pmax1 = fmaxf(fm1.x, fm1.y);
                    pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 1));
                    pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 2));
                    psc1 = fmaxf(pmax1 * (1.0f / 448.0f), 1e-12f);
                    const float inv_p1 = (pmax1 > 0.0f) ? __fdividef(1.0f, psc1) : 0.0f;
                    const float2 f1a = __half22float2(h1a), f1b = __half22float2(h1b);
                    const float2 f1c = __half22float2(h1c), f1d = __half22float2(h1d);
                    pa1 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(f1a.x * inv_p1, f1a.y * inv_p1)) |
                          (static_cast<uint32_t>(f32x2_to_fp8x2_u16(f1b.x * inv_p1, f1b.y * inv_p1)) << 16);
                    pa3 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(f1c.x * inv_p1, f1c.y * inv_p1)) |
                          (static_cast<uint32_t>(f32x2_to_fp8x2_u16(f1d.x * inv_p1, f1d.y * inv_p1)) << 16);
                }
                const uint32_t col_lo = kh * 8u + t4;
                const uint32_t col_hi = kh * 8u + 4u + t4;
#pragma unroll
                for (uint32_t sub = 0u; sub < 4u; ++sub) {
                    const uint32_t dt = g2 * 4u + sub;
                    const uint32_t dv = dt * 8u + grp;
                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    const uint32_t b0 = sm.kv.s_vt[nw][dv * 16u + qsa_vt_col_swiz_bn64(dv, col_lo)];
                    const uint32_t b1 = sm.kv.s_vt[nw][dv * 16u + qsa_vt_col_swiz_bn64(dv, col_hi)];
                    mma_m16n8k32_fp8<UseQmmaSf>(t0, t1, t2, t3, pa0, pa1, pa2, pa3, b0, b1);
                    o0[dt][0] = fmaf(t0, psc0, o0[dt][0]);
                    o0[dt][1] = fmaf(t1, psc0, o0[dt][1]);
                    o1[dt][0] = fmaf(t2, psc1, o1[dt][0]);
                    o1[dt][1] = fmaf(t3, psc1, o1[dt][1]);
                }
            }
#else
            float pv0[4][4], pv1[4][4];
            float pmax0 = 0.0f, pmax1 = 0.0f;
#pragma unroll
            for (uint32_t sk = 0u; sk < 4u; ++sk) {
                const uint32_t ka = sk * 16u + t4 * 2u;
                const uint32_t kb = sk * 16u + 8u + t4 * 2u;
                const uint32_t p0a = *reinterpret_cast<const uint32_t*>(&sm.kv.s_p[r0][qsa_p_swiz_bn64(r0, ka >> 2) + (ka & 3u)]);
                const uint32_t p0b = *reinterpret_cast<const uint32_t*>(&sm.kv.s_p[r0][qsa_p_swiz_bn64(r0, kb >> 2) + (kb & 3u)]);
                const uint32_t p1a = *reinterpret_cast<const uint32_t*>(&sm.kv.s_p[r1][qsa_p_swiz_bn64(r1, ka >> 2) + (ka & 3u)]);
                const uint32_t p1b = *reinterpret_cast<const uint32_t*>(&sm.kv.s_p[r1][qsa_p_swiz_bn64(r1, kb >> 2) + (kb & 3u)]);
                const float2 f0a = __half22float2(*reinterpret_cast<const __half2*>(&p0a));
                const float2 f0b = __half22float2(*reinterpret_cast<const __half2*>(&p0b));
                const float2 f1a = __half22float2(*reinterpret_cast<const __half2*>(&p1a));
                const float2 f1b = __half22float2(*reinterpret_cast<const __half2*>(&p1b));
                const float va0 = f16_to_f32(sm.kv.s_vsc[g][ka + 0u]);
                const float va1 = f16_to_f32(sm.kv.s_vsc[g][ka + 1u]);
                const float vb0 = f16_to_f32(sm.kv.s_vsc[g][kb + 0u]);
                const float vb1 = f16_to_f32(sm.kv.s_vsc[g][kb + 1u]);
                pv0[sk][0] = f0a.x * va0; pv0[sk][1] = f0a.y * va1;
                pv0[sk][2] = f0b.x * vb0; pv0[sk][3] = f0b.y * vb1;
                pv1[sk][0] = f1a.x * va0; pv1[sk][1] = f1a.y * va1;
                pv1[sk][2] = f1b.x * vb0; pv1[sk][3] = f1b.y * vb1;
                pmax0 = fmaxf(pmax0, fmaxf(fmaxf(pv0[sk][0], pv0[sk][1]), fmaxf(pv0[sk][2], pv0[sk][3])));
                pmax1 = fmaxf(pmax1, fmaxf(fmaxf(pv1[sk][0], pv1[sk][1]), fmaxf(pv1[sk][2], pv1[sk][3])));
            }
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 1));
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 2));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 1));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 2));
            const float psc0 = fmaxf(pmax0 * (1.0f / 256.0f), 1e-12f);
            const float inv_p0 = (pmax0 > 0.0f) ? (1.0f / psc0) : 0.0f;
            const float psc1 = fmaxf(pmax1 * (1.0f / 256.0f), 1e-12f);
            const float inv_p1 = (pmax1 > 0.0f) ? (1.0f / psc1) : 0.0f;
            uint32_t pa16[4][4];
#pragma unroll
            for (uint32_t sk = 0u; sk < 4u; ++sk) {
                pa16[sk][0] = pack_f32x2_f16x2_u32(pv0[sk][0] * inv_p0, pv0[sk][1] * inv_p0);
                pa16[sk][1] = pack_f32x2_f16x2_u32(pv1[sk][0] * inv_p1, pv1[sk][1] * inv_p1);
                pa16[sk][2] = pack_f32x2_f16x2_u32(pv0[sk][2] * inv_p0, pv0[sk][3] * inv_p0);
                pa16[sk][3] = pack_f32x2_f16x2_u32(pv1[sk][2] * inv_p1, pv1[sk][3] * inv_p1);
            }
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t dt = g2 * 4u + sub;
                const uint32_t dv = dt * 8u + grp;
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#pragma unroll
                for (uint32_t sk = 0u; sk < 4u; ++sk) {
                    const uint32_t w_lo = sm.kv.s_vt[nw][dv * 16u + qsa_vt_col_swiz_bn64(dv, sk * 4u + (t4 >> 1))];
                    const uint32_t w_hi = sm.kv.s_vt[nw][dv * 16u + qsa_vt_col_swiz_bn64(dv, sk * 4u + 2u + (t4 >> 1))];
                    const uint16_t h_lo = (t4 & 1u) ? static_cast<uint16_t>(w_lo >> 16) : static_cast<uint16_t>(w_lo & 0xFFFFu);
                    const uint16_t h_hi = (t4 & 1u) ? static_cast<uint16_t>(w_hi >> 16) : static_cast<uint16_t>(w_hi & 0xFFFFu);
                    const uint32_t b0 = fp8x2_to_f16x2_u32(h_lo);
                    const uint32_t b1 = fp8x2_to_f16x2_u32(h_hi);
                    mma_m16n8k16_f16(t0, t1, t2, t3, pa16[sk][0], pa16[sk][1], pa16[sk][2], pa16[sk][3], b0, b1);
                }
                o0[dt][0] = fmaf(t0, psc0, o0[dt][0]);
                o0[dt][1] = fmaf(t1, psc0, o0[dt][1]);
                o1[dt][0] = fmaf(t2, psc1, o1[dt][0]);
                o1[dt][1] = fmaf(t3, psc1, o1[dt][1]);
            }
#endif
        }

        // Step 4: Write prefetched K -> disjoint s_k (NO barrier needed before writing s_k!) + prefetch V!
        cur_buf = next_buf;
        cur_nb = next_nb;
        if (cur_nb > 0) {
#pragma unroll
            for (uint32_t sb = 0u; sb < 2u; ++sb) {
                const uint32_t t_base = (wid + sb * 8u) * 4u;
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    *reinterpret_cast<uint2*>(&sm.kv.u_k.s_k[0][0] +
                                              qsa_swz256_b(t_base + j, lane >> 1) + ((lane & 1u) << 3)) =
                        make_uint2(int4x4_to_fp8x4(kv_reg[sb][j] & 0xFFFFu), int4x4_to_fp8x4(kv_reg[sb][j] >> 16));
                }
            }
            load_v_tile(cur_buf, cur_nb, kv_reg, vsc_reg);
            __syncthreads();  // Barrier #3: PV done on s_vt/s_vsc AND next s_k/s_ksc ready!
        } else {
            __syncthreads();  // Ensure PV finished before epilogue reuses sm.s_out!
        }
    }

    // 2. Direct fused normalization + sigmoid output gate (2 passes of 16 rows reusing s_out[16][256]).
    const float inv_l0 = (l_cur0 > 0.0f) ? (1.0f / l_cur0) : 0.0f;
    const float inv_l1 = (l_cur1 > 0.0f) ? (1.0f / l_cur1) : 0.0f;

#pragma unroll
    for (uint32_t qg = 0u; qg < 2u; ++qg) {
        const uint32_t qg_step0 = step_base + qg * 2u;
        if (qg_step0 >= batch) break;
        const bool qg_has1 = (qg_step0 + 1u < batch);
        if (qp == qg) {
#pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                const uint32_t d0 = nw * 64u + dt * 8u + t4 * 2u;
                sm.s_out[grp][d0 + 0u] = o0[dt][0] * inv_l0;
                sm.s_out[grp][d0 + 1u] = o0[dt][1] * inv_l0;
                if (qg_has1) {
                    sm.s_out[8u + grp][d0 + 0u] = o1[dt][0] * inv_l1;
                    sm.s_out[8u + grp][d0 + 1u] = o1[dt][1] * inv_l1;
                }
            }
        }
        __syncthreads();
        const uint32_t n_rows = qg_has1 ? 16u : 8u;
        for (uint32_t r = wid; r < n_rows; r += 8u) {
            const uint32_t q_slot = r >> 3;
            const uint32_t h_loc = r & 7u;
            const uint32_t st = qg_step0 + q_slot;
            const uint32_t h_abs = kvh * 8u + h_loc;
            if constexpr (Bf16GateOut) {
                const uint16_t* gate_ptr = static_cast<const uint16_t*>(q_full_in) +
                                           (static_cast<size_t>(st) * h_q + h_abs) * 512u + 256u;
                uint16_t* dst = static_cast<uint16_t*>(out_in) + (static_cast<size_t>(st) * h_q + h_abs) * 256u;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t d = j * 32u + lane;
                    dst[d] = qsa_f32_to_bf16(sm.s_out[r][d] * qsa_fast_sigmoidf(bf16_to_f32(gate_ptr[d])));
                }
            } else {
                const float* gate_ptr = static_cast<const float*>(q_full_in) +
                                        (static_cast<size_t>(st) * h_q + h_abs) * 512u + 256u;
                float* dst = static_cast<float*>(out_in) + (static_cast<size_t>(st) * h_q + h_abs) * 256u;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t d = j * 32u + lane;
                    dst[d] = sm.s_out[r][d] * qsa_fast_sigmoidf(gate_ptr[d]);
                }
            }
        }
        if (qg == 0u) __syncthreads();
    }
}

}  // namespace

bool qsa_prep_qkv_rope_i8(const float* q_full_dev, const float* k_in_dev, const float* v_in_dev,
                          const float* q_norm_dev, const float* k_norm_dev, float* q_out_dev,
                          int8_t* k_cache_i8_dev, uint16_t* k_scales_f16_dev,
                          int8_t* v_cache_i8_dev, uint16_t* v_scales_f16_dev, int32_t pos,
                          uint32_t h_q, uint32_t h_kv, uint32_t head_dim, uint32_t n_rot,
                          float eps, double rope_theta, void* stream, std::string& err, QsaKvView kv,
                          int32_t rope_delta) {
    EXTENSA_ASSERT(!kv.q4_kv || head_dim == 256u);
    EXTENSA_ASSERT(!kv.q4_kv || kv.pages == nullptr || kv.idx_fp8);
    const float theta_scale = qsa_rope_theta_scale_arg(rope_theta, n_rot);
    qsa_prep_qkv_rope_i8_kernel<<<h_q + 2u * h_kv, head_dim, 0, static_cast<cudaStream_t>(stream)>>>(
        q_full_dev, k_in_dev, v_in_dev, q_norm_dev, k_norm_dev, q_out_dev,
        k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
        pos, h_q, h_kv, head_dim, n_rot, eps, theta_scale, kv, rope_delta);
    return check_launch("qsa_prep_qkv_rope_i8", err);
}

bool qsa_indexer_append_k(const float* idx_k_raw_dev, const float* idx_k_ln_dev,
                          float* idx_tail_3x128_dev, float* idx_pooled_k_dev,
                          int32_t pos, uint32_t idx_dim, uint32_t n_rot,
                          float eps, double rope_theta, void* stream, std::string& err, QsaKvView kv,
                          int32_t rope_delta) {
    EXTENSA_ASSERT(!kv.idx_fp8 || (idx_dim == 128u && kv.pages != nullptr));
    const float theta_scale = qsa_rope_theta_scale_arg(rope_theta, n_rot);
    qsa_indexer_append_k_kernel<<<1u, idx_dim, 0, static_cast<cudaStream_t>(stream)>>>(
        idx_k_raw_dev, idx_k_ln_dev, idx_tail_3x128_dev, idx_pooled_k_dev,
        pos, idx_dim, n_rot, eps, theta_scale, kv, rope_delta);
    return check_launch("qsa_indexer_append_k", err);
}

bool qsa_indexer_select(const float* idx_q_raw_dev, const float* idx_q_ln_dev,
                        const float* idx_pooled_k_dev, float* block_scores_dev,
                        int32_t* out_cells_dev, int32_t pos, int32_t budget,
                        uint32_t idx_heads, uint32_t idx_dim, uint32_t n_rot,
                        float eps, double rope_theta, void* stream, std::string& err, QsaKvView kv,
                        int32_t rope_delta, const int32_t* mrope_pos_3d_all_dev,
                        void* par_radix_scratch_dev) {
    // Stage 6B / Upgrade #5: Route single-token sparse decode through fast FP8-TC or tiled + radix-compact path!
    if (idx_heads <= 4u && idx_dim == 128u && pos + 1 > budget) {
        const uint32_t n_blocks = static_cast<uint32_t>(pos + 1) >> 2;
        return qsa_indexer_select_window(idx_q_raw_dev, idx_heads * idx_dim, idx_q_ln_dev, idx_pooled_k_dev,
                                         block_scores_dev, n_blocks + 16u, out_cells_dev, pos, 1u, budget,
                                         idx_heads, idx_dim, n_rot, eps, rope_theta, stream, err, kv, 0u,
                                         rope_delta, mrope_pos_3d_all_dev, false, false, par_radix_scratch_dev);
    }
    EXTENSA_ASSERT(!kv.idx_fp8);
    const uint32_t seq_len = static_cast<uint32_t>(pos + 1);
    const uint32_t n_blocks = seq_len >> 2;
    const uint32_t tail_len = seq_len & 3u;
    const uint32_t need_blocks = static_cast<uint32_t>(budget - static_cast<int32_t>(tail_len)) >> 2;
    const float theta_scale = qsa_rope_theta_scale_arg(rope_theta, n_rot);
    auto cs = static_cast<cudaStream_t>(stream);

    float* q_rot_dev = block_scores_dev + ((n_blocks + 63u) & ~63u);
    qsa_indexer_prep_q_kernel<<<idx_heads, idx_dim, 0, cs>>>(
        idx_q_raw_dev, idx_q_ln_dev, q_rot_dev, pos, idx_dim, n_rot, eps, theta_scale,
        rope_delta, mrope_pos_3d_all_dev);
    if (!check_launch("qsa_indexer_prep_q", err)) return false;

    qsa_indexer_score_kernel<<<n_blocks, 128u, 0, cs>>>(
        q_rot_dev, idx_q_ln_dev, idx_pooled_k_dev, block_scores_dev,
        pos, n_blocks, idx_dim, n_rot, eps, theta_scale, kv);
    if (!check_launch("qsa_indexer_score", err)) return false;

    qsa_indexer_topk_cells_kernel<<<1u, 256u, 0, cs>>>(
        block_scores_dev, n_blocks, need_blocks, seq_len, out_cells_dev);
    return check_launch("qsa_indexer_topk_cells", err);
}

static uint32_t choose_qsa_tc_splits(uint32_t batch, uint32_t h_q, uint32_t max_cells, uint32_t split_scratch_floats) {
    const uint64_t per_split_floats = static_cast<uint64_t>(batch) * h_q * QsaKvView::kSplitStrideFloats;
    if (per_split_floats == 0ull || split_scratch_floats < per_split_floats) return 0u;
    const uint32_t max_fit = static_cast<uint32_t>(split_scratch_floats / per_split_floats);
    uint32_t want = 1u;
    if (batch == 1u) want = 26u;         // 52 CTAs = exact 2 CTAs/SM across 26 SMs
    else if (batch == 2u) want = 20u;    // 80 CTAs (~3 CTAs/SM)
    else if (batch <= 4u) want = 12u;    // 72..96 CTAs (<= 104, 1 wave at 4 CTAs/SM!)
    else if (batch <= 8u) want = 6u;     // 60..96 CTAs (<= 104, 1 wave at 4 CTAs/SM!)
    else if (batch <= 12u) want = 4u;    // 72..96 CTAs (1 wave!)
    else if (batch <= 16u) want = 3u;    // 78..96 CTAs (1 wave!)
    else want = 1u;                      // prefill already saturates 26 SMs
    const uint32_t useful = std::max<uint32_t>(1u, (max_cells + 31u) / 32u);
    const uint32_t capped = std::min<uint32_t>(std::min<uint32_t>(want, max_fit),
                                               std::min<uint32_t>(useful, 32u));
    return std::max<uint32_t>(1u, capped);
}

static int qsa_device_sm() {
    static const int cached = []() -> int {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) != cudaSuccess) return 0;
        if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return 0;
        return prop.major * 10 + prop.minor;
    }();
    return cached;
}

static bool use_legacy_qsa_prefill() {
    if (const char* env = EXTENSA_ENV("EXTENSA_QSA_LEGACY"); env && env[0] == '1' && env[1] == '\0') {
        return true;
    }
    return false;
}

static bool use_qsa_merge16() {
    if (const char* env = EXTENSA_ENV("EXTENSA_QSA_MERGE16"); env && env[0] != '\0') {
        return std::atoi(env) != 0;
    }
    return true;
}

static bool use_qsa_prefill_v2() {
    if (use_legacy_qsa_prefill()) return false;
    if (const char* env = EXTENSA_ENV("EXTENSA_QSA_PREFILL_V2"); env && env[0] != '\0') {
        return std::atoi(env) != 0;
    }
    return qsa_device_sm() >= 89;
}

// EXTENSA_QSA_ATT_SF=0 restores the shuffle-reduced QK scores in the sm_61 4-head QSA window attention.
static bool use_qsa_att_sf() {
    static const bool cached = []() -> bool {
        if (const char* env = std::getenv("EXTENSA_QSA_ATT_SF"); env && env[0] != '\0') {
            return std::atoi(env) != 0;
        }
        return true;
    }();
    return cached;
}

// EXTENSA_QSA_ATT_S2X=0 restores the original split-2 4-head window attention on sm_61 (verify, batch 2..8).
static bool use_qsa_att_s2x() {
    static const bool cached = []() -> bool {
        if (const char* env = std::getenv("EXTENSA_QSA_ATT_S2X"); env && env[0] != '\0') {
            return std::atoi(env) != 0;
        }
        return true;
    }();
    return cached;
}

static uint32_t qsa_sm_count() {
    static const uint32_t sms = []() -> uint32_t {
        int dev = 0, n = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return 0u;
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return 0u;
        return static_cast<uint32_t>(n);
    }();
    return sms;
}

// The S2X kernel runs 2 CTAs/SM, the original 3: use S2X when its grid fits one wave or the original's does not.
static bool qsa_s2x_better(uint32_t ctas) {
    const uint32_t sms = qsa_sm_count();
    return ctas <= 2u * sms || ctas > 3u * sms;
}

static bool use_par_qsa_radix() {
    static const bool cached = []() -> bool {
        if (const char* env = std::getenv("EXTENSA_QSA_RADIX_PAR"); env && env[0] != '\0') {
            return std::atoi(env) != 0;
        }
        return true;
    }();
    return cached;
}

// EXTENSA_QSA_IDX_SM61=0 restores the emulated-MMA FP8 prefill indexer scorer on sm_61 (see the sm_61 kernel).
static bool use_qsa_idx_sm61() {
    static const bool cached = []() -> bool {
        if (const char* env = std::getenv("EXTENSA_QSA_IDX_SM61"); env && env[0] != '\0') {
            return std::atoi(env) != 0;
        }
        return true;
    }();
    return cached;
}

// EXTENSA_QSA_IDX_WIN_NQ=0 runs the sm_61 window scorer for 8 queries whatever the window (the first version).
static bool use_qsa_idx_win_nq() {
    static const bool cached = []() -> bool {
        if (const char* env = std::getenv("EXTENSA_QSA_IDX_WIN_NQ"); env && env[0] != '\0') {
            return std::atoi(env) != 0;
        }
        return true;
    }();
    return cached;
}

// EXTENSA_QSA_IDX_WIN_SM61=0 restores the emulated-MMA FP8 window (verify) indexer scorer on sm_61.
static bool use_qsa_idx_win_sm61() {
    static const bool cached = []() -> bool {
        if (const char* env = std::getenv("EXTENSA_QSA_IDX_WIN_SM61"); env && env[0] != '\0') {
            return std::atoi(env) != 0;
        }
        return true;
    }();
    return cached;
}

// EXTENSA_QSA_IDX_WIN_CHECK=1 (diagnostic): run the old and the new sm_61 window scorer on the same inputs and
// compare all score bytes (sentinel-filled rows); mismatch counts go to stderr every 500 calls.
static bool qsa_idx_win_check() {
    static const bool cached = []() -> bool {
        const char* env = std::getenv("EXTENSA_QSA_IDX_WIN_CHECK");
        return env != nullptr && std::atoi(env) != 0;
    }();
    return cached;
}

__device__ unsigned long long g_idx_win_check[2];  // [words compared, words different]

__global__ void qsa_idx_win_cmp_kernel(const uint32_t* __restrict__ a, const uint32_t* __restrict__ b, size_t n) {
    unsigned long long bad = 0ull;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        bad += (a[i] != b[i]) ? 1ull : 0ull;
    }
    bad = static_cast<unsigned long long>(warp_sum(static_cast<float>(bad)));
    if ((threadIdx.x & 31u) == 0u && bad != 0ull) atomicAdd(&g_idx_win_check[1], bad);
    if (blockIdx.x == 0u && threadIdx.x == 0u) atomicAdd(&g_idx_win_check[0], static_cast<unsigned long long>(n));
}

static bool use_qsa_qmma_sf() {
    if (const char* env = EXTENSA_ENV("EXTENSA_QSA_QMMA_SF"); env && env[0] != '\0') {
        return std::atoi(env) != 0;
    }
    return qsa_device_sm() >= 120;
}

static bool use_qsa_dense_2tok() {
    if (const char* env = EXTENSA_ENV("EXTENSA_QSA_DENSE_2TOK"); env && env[0] != '\0') {
        return std::atoi(env) != 0;
    }
    return true;
}

static bool use_qsa_gvr_topk() {
    if (const char* env = EXTENSA_ENV("EXTENSA_QSA_GVR_TOPK"); env && env[0] != '\0') {
        return std::atoi(env) != 0;
    }
    return true;
}

static uint32_t choose_gvr_p(uint32_t b, uint32_t max_blocks) {
    uint32_t p = 13u;
    if (b <= 2u) p = 26u;
    else if (b == 3u) p = 18u;
    else p = 13u;
    const uint32_t max_useful = std::max<uint32_t>(1u, max_blocks >> 9);
    return std::max<uint32_t>(1u, std::min<uint32_t>(std::min<uint32_t>(p, kRadixParMaxP), max_useful));
}

static uint32_t choose_radix_par_p(uint32_t b, uint32_t max_blocks) {
    uint32_t p = 13u;
    if (b <= 2u) p = 26u;
    else if (b == 3u) p = 18u;
    else p = 13u;
    const uint32_t max_useful = std::max<uint32_t>(1u, max_blocks >> 10);
    return std::max<uint32_t>(1u, std::min<uint32_t>(std::min<uint32_t>(p, kRadixParMaxP), max_useful));
}

// Fallback device scratch (~70 KiB) allocated ONLY if caller passed par_radix_scratch_dev == nullptr
// AND max_blocks > 32768 (seq_len > 128K). Zero bytes allocated on <= 128K or when engine passes qsa_split_buf!
static QsaRadixParRowState* get_lazy_radix_par_scratch(uint32_t rows) {
    if (rows > 8u) return nullptr;
    static std::mutex mu;
    static int cached_dev = -1;
    static QsaRadixParRowState* cached_ptr = nullptr;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return nullptr;
    std::lock_guard<std::mutex> lk(mu);
    if (cached_ptr != nullptr && cached_dev == dev) return cached_ptr;
    QsaRadixParRowState* ptr = nullptr;
    if (cudaMalloc(&ptr, 8u * sizeof(QsaRadixParRowState)) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    if (cached_ptr == nullptr) {
        cached_ptr = ptr;
        cached_dev = dev;
        return cached_ptr;
    }
    // Multi-GPU rare fallback: keep old pointer intact, return fresh only on same dev (shouldn't happen on single GPU).
    (void) cudaFree(ptr);
    return nullptr;
}

static bool launch_radix_par_window_chunk(const float* block_scores_batch_dev,
                                          uint32_t scores_stride,
                                          int32_t* out_batch_dev,
                                          int32_t orig_base_pos,
                                          uint32_t step_off,
                                          uint32_t b,
                                          int32_t budget,
                                          uint32_t branch_split,
                                          bool compact_blocks,
                                          void* par_radix_scratch_dev,
                                          cudaStream_t cs,
                                          std::string& err,
                                          TreeSpecDesc tree = {}) {
    EXTENSA_ASSERT(b >= 1u && b <= 8u);
    auto* states = static_cast<QsaRadixParRowState*>(par_radix_scratch_dev);
    if (states == nullptr) {
        states = get_lazy_radix_par_scratch(b);
    }
    if (states == nullptr) {
        if (compact_blocks) {
            qsa_indexer_radix_compact_blocks_kernel<<<b, 256u, 0, cs>>>(
                block_scores_batch_dev, scores_stride, out_batch_dev, orig_base_pos + static_cast<int32_t>(step_off), budget);
            return check_launch("qsa_indexer_radix_compact_blocks_fb", err);
        }
        return pdl_launch("qsa_indexer_radix_compact_window_fb", err, qsa_indexer_radix_compact_window_kernel,
                          dim3(b), dim3(256u), 0, cs,
                          block_scores_batch_dev, scores_stride, out_batch_dev,
                          orig_base_pos, step_off, budget, branch_split, tree, static_cast<const int32_t*>(nullptr));
    }

    const uint32_t max_blocks = static_cast<uint32_t>(orig_base_pos + static_cast<int32_t>(step_off + b)) >> 2;
    const uint32_t P = choose_radix_par_p(b, max_blocks);

    if (!pdl_launch("qsa_radix_par_init", err, qsa_radix_par_init_kernel,
                    dim3(b), dim3(256u), 0, cs, states)) {
        return false;
    }
    if (!pdl_launch("qsa_radix_par_hist0", err, qsa_radix_par_hist_kernel<0>,
                    dim3(P, b), dim3(256u), 0, cs,
                    block_scores_batch_dev, scores_stride, states, orig_base_pos, step_off, budget, branch_split, tree)) {
        return false;
    }
    if (!pdl_launch("qsa_radix_par_hist1", err, qsa_radix_par_hist_kernel<1>,
                    dim3(P, b), dim3(256u), 0, cs,
                    block_scores_batch_dev, scores_stride, states, orig_base_pos, step_off, budget, branch_split, tree)) {
        return false;
    }
    if (!pdl_launch("qsa_radix_par_hist2", err, qsa_radix_par_hist_kernel<2>,
                    dim3(P, b), dim3(256u), 0, cs,
                    block_scores_batch_dev, scores_stride, states, orig_base_pos, step_off, budget, branch_split, tree)) {
        return false;
    }
    if (!pdl_launch("qsa_radix_par_count", err, qsa_radix_par_count_kernel,
                    dim3(P, b), dim3(256u), 0, cs,
                    block_scores_batch_dev, scores_stride, states, orig_base_pos, step_off, budget, branch_split, tree)) {
        return false;
    }
    if (compact_blocks) {
        return pdl_launch("qsa_radix_par_compact_blk", err, qsa_radix_par_compact_kernel<true>,
                          dim3(P, b), dim3(256u), 0, cs,
                          block_scores_batch_dev, scores_stride, states, out_batch_dev,
                          orig_base_pos, step_off, budget, branch_split, tree);
    }
    return pdl_launch("qsa_radix_par_compact", err, qsa_radix_par_compact_kernel<false>,
                      dim3(P, b), dim3(256u), 0, cs,
                      block_scores_batch_dev, scores_stride, states, out_batch_dev,
                      orig_base_pos, step_off, budget, branch_split, tree);
}

static bool launch_gvr_window_chunk(const float* block_scores_batch_dev,
                                    uint32_t scores_stride,
                                    int32_t* out_batch_dev,
                                    int32_t orig_base_pos,
                                    uint32_t step_off,
                                    uint32_t b,
                                    int32_t budget,
                                    uint32_t branch_split,
                                    bool compact_blocks,
                                    void* par_radix_scratch_dev,
                                    cudaStream_t cs,
                                    std::string& err,
                                    TreeSpecDesc tree = {},
                                    uint32_t warm_slot = 15u) {
    EXTENSA_ASSERT(b >= 1u && b <= 8u);
    auto* states = static_cast<QsaGvrRowState*>(par_radix_scratch_dev);
    if (states == nullptr) {
        states = reinterpret_cast<QsaGvrRowState*>(get_lazy_radix_par_scratch(b));
    }
    if (states == nullptr) {
        if (compact_blocks) {
            qsa_indexer_radix_compact_blocks_kernel<<<b, 256u, 0, cs>>>(
                block_scores_batch_dev, scores_stride, out_batch_dev, orig_base_pos + static_cast<int32_t>(step_off), budget);
            return check_launch("qsa_indexer_radix_compact_blocks_fb", err);
        }
        return pdl_launch("qsa_indexer_radix_compact_window_fb", err, qsa_indexer_radix_compact_window_kernel,
                          dim3(b), dim3(256u), 0, cs,
                          block_scores_batch_dev, scores_stride, out_batch_dev,
                          orig_base_pos, step_off, budget, branch_split, tree, static_cast<const int32_t*>(nullptr));
    }

    const uint32_t max_blocks = static_cast<uint32_t>(orig_base_pos + static_cast<int32_t>(step_off + b)) >> 2;
    const uint32_t P = choose_gvr_p(b, max_blocks);

    if (!pdl_launch("qsa_gvr_guess", err, qsa_gvr_guess_kernel,
                    dim3(b), dim3(256u), 0, cs,
                    block_scores_batch_dev, scores_stride, states, orig_base_pos, step_off,
                    budget, branch_split, tree, warm_slot)) {
        return false;
    }
    if (compact_blocks) {
        return pdl_launch("qsa_gvr_collect_refine_blk", err, qsa_gvr_collect_refine_kernel<true>,
                          dim3(P, b), dim3(256u), 0, cs,
                          block_scores_batch_dev, scores_stride, states, out_batch_dev,
                          orig_base_pos, step_off, budget, branch_split, tree, warm_slot);
    }
    return pdl_launch("qsa_gvr_collect_refine", err, qsa_gvr_collect_refine_kernel<false>,
                      dim3(P, b), dim3(256u), 0, cs,
                      block_scores_batch_dev, scores_stride, states, out_batch_dev,
                      orig_base_pos, step_off, budget, branch_split, tree, warm_slot);
}

static bool launch_idx_score_fp8tc_window(bool use_pdl,
                                          const char* name,
                                          dim3 grid,
                                          cudaStream_t cs,
                                          std::string& err,
                                          bool qmma_sf,
                                          bool use_cp_async,
                                          const float* idx_qk_batch_dev,
                                          uint32_t idx_qk_stride,
                                          const float* idx_q_ln_dev,
                                          float* block_scores_batch_dev,
                                          uint32_t scores_stride,
                                          int32_t orig_base_pos,
                                          uint32_t step_off,
                                          uint32_t batch,
                                          int32_t budget,
                                          uint32_t idx_heads,
                                          uint32_t idx_dim,
                                          uint32_t n_rot,
                                          float eps,
                                          float theta_scale,
                                          QsaKvView kv,
                                          uint32_t branch_split,
                                          int32_t rope_delta,
                                          const int32_t* mrope_pos_3d_all_dev,
                                          TreeSpecDesc tree,
                                          const int32_t* base_pos_dev) {
    auto dispatch = [&](auto fn) -> bool {
        if (use_pdl) {
            return pdl_launch(name, err, fn, grid, dim3(256u), 0, cs,
                              idx_qk_batch_dev, idx_qk_stride, idx_q_ln_dev,
                              block_scores_batch_dev, scores_stride, orig_base_pos, step_off, batch, budget,
                              idx_heads, idx_dim, n_rot, eps, theta_scale, kv, branch_split,
                              rope_delta, mrope_pos_3d_all_dev, tree, base_pos_dev);
        }
        fn<<<grid, 256u, 0, cs>>>(
            idx_qk_batch_dev, idx_qk_stride, idx_q_ln_dev,
            block_scores_batch_dev, scores_stride, orig_base_pos, step_off, batch, budget,
            idx_heads, idx_dim, n_rot, eps, theta_scale, kv, branch_split,
            rope_delta, mrope_pos_3d_all_dev, tree, base_pos_dev);
        return check_launch(name, err);
    };
    if (qmma_sf) {
        return use_cp_async ? dispatch(qsa_indexer_score_fp8tc_window_kernel<true, true>)
                            : dispatch(qsa_indexer_score_fp8tc_window_kernel<true, false>);
    }
    return use_cp_async ? dispatch(qsa_indexer_score_fp8tc_window_kernel<false, true>)
                        : dispatch(qsa_indexer_score_fp8tc_window_kernel<false, false>);
}

static void ensure_qsa_tc_smem_carveout(bool q4_kv) {
    static bool i4_set = false;
    static bool i8_set = false;
    auto set_max = [](const void* fn) {
        (void) cudaFuncSetAttribute(fn,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
    };
    if (q4_kv && !i4_set) {
        set_max(reinterpret_cast<const void*>(qsa_sparse_splitkv_i4_tc_kernel<false, true>));
        set_max(reinterpret_cast<const void*>(qsa_sparse_splitkv_i4_tc_kernel<false, false>));
        set_max(reinterpret_cast<const void*>(qsa_sparse_splitkv_i4_tc_kernel<true, true>));
        set_max(reinterpret_cast<const void*>(qsa_sparse_splitkv_i4_tc_kernel<true, false>));
        set_max(reinterpret_cast<const void*>(qsa_dense_splitkv_2tok_i4_tc_kernel<false, true>));
        set_max(reinterpret_cast<const void*>(qsa_dense_splitkv_2tok_i4_tc_kernel<false, false>));
        set_max(reinterpret_cast<const void*>(qsa_dense_splitkv_2tok_i4_tc_kernel<true, true>));
        set_max(reinterpret_cast<const void*>(qsa_dense_splitkv_2tok_i4_tc_kernel<true, false>));
        set_max(reinterpret_cast<const void*>(qsa_prefill_dense_i4_tc_2q_kernel<true>));
        set_max(reinterpret_cast<const void*>(qsa_prefill_dense_i4_tc_2q_kernel<false>));
        set_max(reinterpret_cast<const void*>(qsa_prefill_sparse_i4_tc_2q_kernel<true>));
        set_max(reinterpret_cast<const void*>(qsa_prefill_sparse_i4_tc_2q_kernel<false>));
        set_max(reinterpret_cast<const void*>(qsa_prefill_sparse_i4_tc_fused_kernel));
        set_max(reinterpret_cast<const void*>(qsa_prefill_dense_i4_tc_4q_kernel<false, false, true>));
        set_max(reinterpret_cast<const void*>(qsa_prefill_dense_i4_tc_4q_kernel<false, false, false>));
        set_max(reinterpret_cast<const void*>(qsa_prefill_dense_i4_tc_4q_kernel<true, true, true>));
        set_max(reinterpret_cast<const void*>(qsa_prefill_dense_i4_tc_4q_kernel<true, true, false>));
        set_max(reinterpret_cast<const void*>(qsa_prefill_sparse_i4_tc_2q_v2_kernel<false, false, false, true, true>));
        set_max(reinterpret_cast<const void*>(qsa_prefill_sparse_i4_tc_2q_v2_kernel<false, false, false, true, false>));
        set_max(reinterpret_cast<const void*>(qsa_prefill_sparse_i4_tc_2q_v2_kernel<false, false, false, false, true>));
        set_max(reinterpret_cast<const void*>(qsa_prefill_sparse_i4_tc_2q_v2_kernel<false, false, false, false, false>));
        set_max(reinterpret_cast<const void*>(qsa_prefill_sparse_i4_tc_2q_v2_kernel<true, true, true, true, true>));
        set_max(reinterpret_cast<const void*>(qsa_prefill_sparse_i4_tc_2q_v2_kernel<true, true, true, true, false>));
        set_max(reinterpret_cast<const void*>(qsa_prefill_sparse_i4_tc_2q_v2_kernel<true, true, true, false, true>));
        set_max(reinterpret_cast<const void*>(qsa_prefill_sparse_i4_tc_2q_v2_kernel<true, true, true, false, false>));
        set_max(reinterpret_cast<const void*>(qsa_prefill_sparse_i4_tc_2q_v2_kernel<true, true, false, true, true>));
        set_max(reinterpret_cast<const void*>(qsa_prefill_sparse_i4_tc_2q_v2_kernel<true, true, false, true, false>));
        set_max(reinterpret_cast<const void*>(qsa_prefill_sparse_i4_tc_2q_v2_kernel<true, true, false, false, true>));
        set_max(reinterpret_cast<const void*>(qsa_prefill_sparse_i4_tc_2q_v2_kernel<true, true, false, false, false>));
        set_max(reinterpret_cast<const void*>(qsa_prefill_sparse_i4_tc_4q_bn64_kernel<false, false, false, true>));
        set_max(reinterpret_cast<const void*>(qsa_prefill_sparse_i4_tc_4q_bn64_kernel<false, false, false, false>));
        set_max(reinterpret_cast<const void*>(qsa_prefill_sparse_i4_tc_4q_bn64_kernel<true, true, true, true>));
        set_max(reinterpret_cast<const void*>(qsa_prefill_sparse_i4_tc_4q_bn64_kernel<true, true, true, false>));
        set_max(reinterpret_cast<const void*>(qsa_prefill_sparse_i4_tc_4q_bn64_kernel<true, true, false, true>));
        set_max(reinterpret_cast<const void*>(qsa_prefill_sparse_i4_tc_4q_bn64_kernel<true, true, false, false>));
        set_max(reinterpret_cast<const void*>(qsa_indexer_radix12_fused_kernel<true>));
        set_max(reinterpret_cast<const void*>(qsa_indexer_radix12_fused_kernel<false>));
        i4_set = true;
    } else if (!q4_kv && !i8_set) {
        set_max(reinterpret_cast<const void*>(qsa_sparse_splitkv_i8_tc_kernel));
        i8_set = true;
    }
}

static bool is_sm61_qsa() {
    static const bool cached = []() -> bool {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return false;
        return prop.major < 7;
    }();
    return cached;
}

bool qsa_gqa_decode_i8_gated(const float* q_dev, const int8_t* k_cache_i8_dev,
                             const uint16_t* k_scales_f16_dev, const int8_t* v_cache_i8_dev,
                             const uint16_t* v_scales_f16_dev, const float* q_full_dev,
                             const int32_t* selected_cells_dev, float* out_dev, int32_t n_cells,
                             uint32_t h_q, uint32_t h_kv, uint32_t head_dim, void* stream, std::string& err,
                             QsaKvView kv, float* split_scratch_dev, uint32_t split_scratch_floats) {
    auto cs = static_cast<cudaStream_t>(stream);
    if (!is_sm61_qsa() && split_scratch_dev != nullptr && split_scratch_floats > 0u &&
        head_dim == 256u && h_q == 16u && h_kv == 2u && n_cells > 0) {
        const uint32_t n_splits = choose_qsa_tc_splits(1u, h_q, static_cast<uint32_t>(n_cells), split_scratch_floats);
        if (n_splits >= 1u) {
            EXTENSA_ASSERT(static_cast<uint64_t>(h_q) * n_splits * QsaKvView::kSplitStrideFloats <= split_scratch_floats);
            ensure_qsa_tc_smem_carveout(kv.q4_kv);
            if (kv.q4_kv) {
                const bool qmma_sf = use_qsa_qmma_sf();
                if (n_splits == 1u && use_qsa_dense_2tok()) {
                    return qmma_sf
                        ? pdl_launch("qsa_sparse_splitkv_i4_tc_1sp", err, qsa_sparse_splitkv_i4_tc_kernel<true, true>,
                                     dim3(h_kv, 1u, 1u), dim3(128u), 0, cs,
                                     q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                                     split_scratch_dev, 0, h_q, h_kv, selected_cells_dev, 0, n_cells, kv, 0u,
                                     TreeSpecDesc{}, static_cast<const int32_t*>(nullptr), q_full_dev, out_dev)
                        : pdl_launch("qsa_sparse_splitkv_i4_tc_1sp", err, qsa_sparse_splitkv_i4_tc_kernel<true, false>,
                                     dim3(h_kv, 1u, 1u), dim3(128u), 0, cs,
                                     q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                                     split_scratch_dev, 0, h_q, h_kv, selected_cells_dev, 0, n_cells, kv, 0u,
                                     TreeSpecDesc{}, static_cast<const int32_t*>(nullptr), q_full_dev, out_dev);
                }
                const bool ok = qmma_sf
                    ? pdl_launch("qsa_sparse_splitkv_i4_tc", err, qsa_sparse_splitkv_i4_tc_kernel<false, true>,
                                 dim3(h_kv, n_splits, 1u), dim3(128u), 0, cs,
                                 q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                                 split_scratch_dev, 0, h_q, h_kv, selected_cells_dev, 0, n_cells, kv, 0u,
                                 TreeSpecDesc{}, static_cast<const int32_t*>(nullptr),
                                 static_cast<const float*>(nullptr), static_cast<float*>(nullptr))
                    : pdl_launch("qsa_sparse_splitkv_i4_tc", err, qsa_sparse_splitkv_i4_tc_kernel<false, false>,
                                 dim3(h_kv, n_splits, 1u), dim3(128u), 0, cs,
                                 q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                                 split_scratch_dev, 0, h_q, h_kv, selected_cells_dev, 0, n_cells, kv, 0u,
                                 TreeSpecDesc{}, static_cast<const int32_t*>(nullptr),
                                 static_cast<const float*>(nullptr), static_cast<float*>(nullptr));
                if (!ok) return false;
            } else {
                if (!pdl_launch("qsa_sparse_splitkv_i8_tc", err, qsa_sparse_splitkv_i8_tc_kernel,
                                dim3(h_kv, n_splits, 1u), dim3(128u), 0, cs,
                                q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                                split_scratch_dev, 0, h_q, h_kv, selected_cells_dev, 0, n_cells, kv, 0u,
                                TreeSpecDesc{}, static_cast<const int32_t*>(nullptr))) {
                    return false;
                }
            }
            return pdl_launch("qsa_sparse_splitkv_reduce", err, qsa_sparse_splitkv_reduce_kernel,
                              dim3(h_q, 1u), dim3(head_dim), 0, cs,
                              split_scratch_dev, q_full_dev, out_dev, h_q, head_dim, n_splits);
        }
    }
    qsa_gqa_decode_i8_gated_kernel<<<h_q, head_dim, 0, cs>>>(
        q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
        q_full_dev, selected_cells_dev, out_dev, n_cells, h_q, h_kv, head_dim, kv);
    return check_launch("qsa_gqa_decode_i8_gated", err);
}

bool qsa_prep_qkv_rope_i8_window(const float* q_full_dev, const float* k_in_dev, const float* v_in_dev,
                                 const float* q_norm_dev, const float* k_norm_dev, float* q_out_dev,
                                 int8_t* k_cache_i8_dev, uint16_t* k_scales_f16_dev,
                                 int8_t* v_cache_i8_dev, uint16_t* v_scales_f16_dev,
                                 int32_t base_pos, uint32_t batch, uint32_t h_q, uint32_t h_kv,
                                 uint32_t head_dim, uint32_t n_rot, float eps, double rope_theta,
                                 void* stream, std::string& err, QsaKvView kv, uint32_t branch_split,
                                 int32_t rope_delta, const int32_t* mrope_pos_3d_all_dev,
                                 TreeSpecDesc tree, const int32_t* base_pos_dev) {
    if (batch == 0) return true;
    EXTENSA_ASSERT(!kv.q4_kv || head_dim == 256u);
    EXTENSA_ASSERT(!kv.q4_kv || kv.pages == nullptr || kv.idx_fp8);
    const float theta_scale = qsa_rope_theta_scale_arg(rope_theta, n_rot);
    return pdl_launch("qsa_prep_qkv_rope_i8_window", err, qsa_prep_qkv_rope_i8_window_kernel,
                      dim3(h_q + 2u * h_kv, batch), dim3(head_dim), 0, static_cast<cudaStream_t>(stream),
                      q_full_dev, k_in_dev, v_in_dev, q_norm_dev, k_norm_dev, q_out_dev,
                      k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                      base_pos, h_q, h_kv, head_dim, n_rot, eps, theta_scale, kv, branch_split,
                      rope_delta, mrope_pos_3d_all_dev, tree, base_pos_dev);
}

bool qsa_prep_qkv_rope_bf16q_fp8_window(const uint16_t* q_full_bf16_dev, const float* k_in_dev, const float* v_in_dev,
                                        const float* q_norm_dev, const float* k_norm_dev,
                                        uint8_t* q_fp8_out_dev, float* q_sc_out_dev,
                                        int8_t* k_cache_i8_dev, uint16_t* k_scales_f16_dev,
                                        int8_t* v_cache_i8_dev, uint16_t* v_scales_f16_dev,
                                        int32_t base_pos, uint32_t batch, uint32_t h_q, uint32_t h_kv,
                                        uint32_t head_dim, uint32_t n_rot, float eps, double rope_theta,
                                        void* stream, std::string& err, QsaKvView kv,
                                        int32_t rope_delta, const int32_t* mrope_pos_3d_all_dev) {
    if (batch == 0u) return true;
    EXTENSA_ASSERT(!kv.q4_kv || head_dim == 256u);
    EXTENSA_ASSERT(!kv.q4_kv || kv.pages == nullptr || kv.idx_fp8);
    const float theta_scale = qsa_rope_theta_scale_arg(rope_theta, n_rot);
    qsa_prep_qkv_rope_bf16q_fp8_window_kernel<<<dim3(h_q + 2u * h_kv, batch), head_dim, 0, static_cast<cudaStream_t>(stream)>>>(
        q_full_bf16_dev, k_in_dev, v_in_dev, q_norm_dev, k_norm_dev, q_fp8_out_dev, q_sc_out_dev,
        k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
        base_pos, h_q, h_kv, head_dim, n_rot, eps, theta_scale, kv, rope_delta, mrope_pos_3d_all_dev);
    return check_launch("qsa_prep_qkv_rope_bf16q_fp8_window", err);
}

bool qsa_indexer_append_k_window(const float* idx_qk_dev, uint32_t idx_qk_stride, uint32_t idx_k_off,
                                 const float* idx_k_ln_dev, float* idx_tail_3x128_dev, float* idx_pooled_k_dev,
                                 int32_t base_pos, uint32_t batch, uint32_t idx_dim, uint32_t n_rot,
                                 float eps, double rope_theta, uint8_t* snap_base_dev,
                                 uint64_t snap_stride_bytes, uint64_t idx_tail_small_off_bytes,
                                 void* stream, std::string& err, QsaKvView kv,
                                 uint32_t branch_split, float* save_k_raw_dev,
                                 int32_t rope_delta, const int32_t* mrope_pos_3d_all_dev,
                                 TreeSpecDesc tree, uint64_t path_packed, const int32_t* base_pos_dev) {
    if (batch == 0) return true;
    EXTENSA_ASSERT(!kv.idx_fp8 || (idx_dim == 128u && kv.pages != nullptr));
    const float theta_scale = qsa_rope_theta_scale_arg(rope_theta, n_rot);
    auto cs = static_cast<cudaStream_t>(stream);
    if (base_pos_dev == nullptr && batch >= 16u && snap_base_dev == nullptr && save_k_raw_dev == nullptr && branch_split == 0u &&
        !tree.has_branch() && path_packed == 0ull && base_pos >= 0 && idx_dim == 128u) {
        const uint32_t ubase = static_cast<uint32_t>(base_pos);
        const uint32_t first_b = ubase >> 2;
        const uint32_t end_b = (ubase + batch) >> 2;
        const uint32_t n_blocks = (end_b > first_b) ? (end_b - first_b) : 0u;
        if (n_blocks > 0u) {
            qsa_indexer_append_k_prefill_par_kernel<<<n_blocks, idx_dim, 0, cs>>>(
                idx_qk_dev, idx_qk_stride, idx_k_off, idx_k_ln_dev, idx_tail_3x128_dev, idx_pooled_k_dev,
                base_pos, idx_dim, n_rot, eps, theta_scale, kv, rope_delta, mrope_pos_3d_all_dev);
            if (!check_launch("qsa_indexer_append_k_prefill_par", err)) return false;
        }
        qsa_indexer_update_tail_prefill_kernel<<<1u, idx_dim, 0, cs>>>(
            idx_qk_dev, idx_qk_stride, idx_k_off, idx_tail_3x128_dev, ubase, batch, idx_dim);
        return check_launch("qsa_indexer_update_tail_prefill", err);
    }
    return pdl_launch("qsa_indexer_append_k_window", err, qsa_indexer_append_k_window_kernel,
                      dim3(1u), dim3(idx_dim), 0, cs,
                      idx_qk_dev, idx_qk_stride, idx_k_off, idx_k_ln_dev, idx_tail_3x128_dev, idx_pooled_k_dev,
                      base_pos, batch, idx_dim, n_rot, eps, theta_scale,
                      snap_base_dev, snap_stride_bytes, idx_tail_small_off_bytes, kv, branch_split, save_k_raw_dev,
                      rope_delta, mrope_pos_3d_all_dev, tree, path_packed, base_pos_dev);
}

bool qsa_compact_branch_b_kv(int8_t* k_cache_i8_dev,
                             uint16_t* k_scales_f16_dev,
                             int8_t* v_cache_i8_dev,
                             uint16_t* v_scales_f16_dev,
                             int32_t base_pos,
                             uint32_t branch_b_start,
                             uint32_t n_move,
                             uint32_t h_kv,
                             uint32_t head_dim,
                             void* stream,
                             std::string& err,
                             QsaKvView kv,
                             uint64_t path_packed) {
    if (n_move == 0u || (path_packed == 0ull && branch_b_start <= 1u)) return true;
    qsa_compact_branch_b_kv_kernel<<<2u * h_kv, head_dim, 0, static_cast<cudaStream_t>(stream)>>>(
        k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
        base_pos, branch_b_start, n_move, h_kv, head_dim, kv, path_packed);
    return check_launch("qsa_compact_branch_b_kv", err);
}

bool qsa_indexer_score_fp8_prefill(const float* idx_qk_batch_dev,
                                   uint32_t idx_qk_stride,
                                   const float* idx_q_ln_dev,
                                   float* block_scores_batch_dev,
                                   uint32_t scores_stride,
                                   int32_t base_pos,
                                   uint32_t batch,
                                   int32_t budget,
                                   uint32_t idx_heads,
                                   uint32_t idx_dim,
                                   uint32_t n_rot,
                                   float eps,
                                   double rope_theta,
                                   void* stream,
                                   std::string& err,
                                   QsaKvView kv,
                                   int32_t rope_delta,
                                   const int32_t* mrope_pos_3d_all_dev) {
    if (batch == 0u) return true;
    EXTENSA_ASSERT(kv.idx_fp8 && idx_heads >= 1u && idx_heads <= 4u && idx_dim == 128u && kv.pages != nullptr);
    if (base_pos + static_cast<int32_t>(batch) <= budget) return true;
    const float theta_scale = qsa_rope_theta_scale_arg(rope_theta, n_rot);
    auto cs = static_cast<cudaStream_t>(stream);
    const bool qmma_sf = use_qsa_qmma_sf();
    if (!use_legacy_qsa_prefill() && batch >= 16u && idx_heads == 4u && is_sm61_qsa() && use_qsa_idx_sm61()) {
        const uint32_t n_groups = (batch + 15u) >> 4;
        const uint32_t max_blocks = static_cast<uint32_t>(base_pos + static_cast<int32_t>(batch)) >> 2;
        const uint32_t n_tiles32 = (max_blocks + 31u) >> 5;
        // ~8 CTAs per SM-pair worth of work: enough CTAs to fill 15-20 SMs at 2 CTAs/SM without a short last wave.
        const uint32_t n_splits = std::max<uint32_t>(1u, std::min<uint32_t>(n_tiles32, (240u + n_groups - 1u) / n_groups));
        qsa_indexer_score_fp8_prefill_sm61_kernel<<<dim3(n_splits, n_groups), 256u, 0, cs>>>(
            idx_qk_batch_dev, idx_qk_stride, idx_q_ln_dev,
            block_scores_batch_dev, scores_stride, base_pos, batch, budget,
            idx_heads, idx_dim, n_rot, eps, theta_scale, kv, rope_delta, mrope_pos_3d_all_dev);
        return check_launch("qsa_indexer_score_fp8_prefill_sm61", err);
    }
    if (!use_legacy_qsa_prefill() && batch >= 16u) {
        const uint32_t n_groups = (batch + 15u) >> 4;
        const uint32_t max_blocks = static_cast<uint32_t>(base_pos + static_cast<int32_t>(batch)) >> 2;
        const uint32_t target_splits = (n_groups >= 32u) ? 2u : ((n_groups >= 16u) ? 4u : 8u);
        const uint32_t n_splits =
            std::max<uint32_t>(1u, std::min<uint32_t>(target_splits, (max_blocks + 63u) >> 6));
        if (qmma_sf) {
            qsa_indexer_score_fp8tc_prefill_kernel<true><<<dim3(n_splits, n_groups), 256u, 0, cs>>>(
                idx_qk_batch_dev, idx_qk_stride, idx_q_ln_dev,
                block_scores_batch_dev, scores_stride, base_pos, batch, budget,
                idx_heads, idx_dim, n_rot, eps, theta_scale, kv, rope_delta, mrope_pos_3d_all_dev);
        } else {
            qsa_indexer_score_fp8tc_prefill_kernel<false><<<dim3(n_splits, n_groups), 256u, 0, cs>>>(
                idx_qk_batch_dev, idx_qk_stride, idx_q_ln_dev,
                block_scores_batch_dev, scores_stride, base_pos, batch, budget,
                idx_heads, idx_dim, n_rot, eps, theta_scale, kv, rope_delta, mrope_pos_3d_all_dev);
        }
        return check_launch("qsa_indexer_score_fp8tc_prefill", err);
    }
    const uint32_t n_groups = (batch + 7u) >> 3;
    const uint32_t max_blocks = static_cast<uint32_t>(base_pos + static_cast<int32_t>(batch)) >> 2;
    const uint32_t target_splits = (n_groups >= 16u) ? 4u : 8u;
    const uint32_t n_splits =
        std::max<uint32_t>(1u, std::min<uint32_t>(target_splits, (max_blocks + 31u) >> 5));
    return launch_idx_score_fp8tc_window(false, "qsa_indexer_score_fp8tc_window_2d",
                                         dim3(n_splits, n_groups), cs, err, qmma_sf, use_qsa_gvr_topk(),
                                         idx_qk_batch_dev, idx_qk_stride, idx_q_ln_dev,
                                         block_scores_batch_dev, scores_stride, base_pos, 0u, batch, budget,
                                         idx_heads, idx_dim, n_rot, eps, theta_scale, kv, 0u,
                                         rope_delta, mrope_pos_3d_all_dev, TreeSpecDesc{}, nullptr);
}

bool qsa_indexer_radix_topk_window(const float* block_scores_batch_dev,
                                   uint32_t scores_stride,
                                   int32_t* out_batch_dev,
                                   int32_t orig_base_pos,
                                   uint32_t step_off,
                                   uint32_t batch,
                                   int32_t budget,
                                   uint32_t branch_split,
                                   bool compact_blocks,
                                   bool force_parallel,
                                   void* par_radix_scratch_dev,
                                   void* stream,
                                   std::string& err) {
    if (batch == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    if (!force_parallel) {
        if (compact_blocks) {
            EXTENSA_ASSERT(branch_split == 0u);
            qsa_indexer_radix_compact_blocks_kernel<<<batch, 256u, 0, cs>>>(
                block_scores_batch_dev, scores_stride, out_batch_dev,
                orig_base_pos + static_cast<int32_t>(step_off), budget);
            return check_launch("qsa_indexer_radix_compact_blocks", err);
        }
        return pdl_launch("qsa_indexer_radix_compact_window", err, qsa_indexer_radix_compact_window_kernel,
                          dim3(batch), dim3(256u), 0, cs,
                          block_scores_batch_dev, scores_stride, out_batch_dev,
                          orig_base_pos, step_off, budget, branch_split, TreeSpecDesc{}, static_cast<const int32_t*>(nullptr));
    }
    if (batch >= 16u) {
        if (compact_blocks) {
            qsa_indexer_radix11_compact_kernel<true><<<batch, 256u, 0, cs>>>(
                block_scores_batch_dev, scores_stride, out_batch_dev,
                orig_base_pos, step_off, budget, branch_split);
            return check_launch("qsa_indexer_radix11_compact_blocks", err);
        }
        qsa_indexer_radix11_compact_kernel<false><<<batch, 256u, 0, cs>>>(
            block_scores_batch_dev, scores_stride, out_batch_dev,
            orig_base_pos, step_off, budget, branch_split);
        return check_launch("qsa_indexer_radix11_compact_window", err);
    }
    const uint32_t out_stride = compact_blocks ? (static_cast<uint32_t>(budget) >> 2)
                                               : static_cast<uint32_t>(budget);
    const bool allow_gvr = use_qsa_gvr_topk() && (budget > 0) && ((budget >> 2) <= 1024);
    for (uint32_t off = 0u; off < batch; off += 8u) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const uint32_t chunk_max_blocks = static_cast<uint32_t>(orig_base_pos + static_cast<int32_t>(step_off + off + b)) >> 2;
        if (allow_gvr && chunk_max_blocks > kGvrMinBlocks) {
            if (!launch_gvr_window_chunk(
                    block_scores_batch_dev + static_cast<size_t>(off) * scores_stride,
                    scores_stride,
                    out_batch_dev + static_cast<size_t>(off) * out_stride,
                    orig_base_pos, step_off + off, b, budget, branch_split,
                    compact_blocks, par_radix_scratch_dev, cs, err)) {
                return false;
            }
        } else {
            if (!launch_radix_par_window_chunk(
                    block_scores_batch_dev + static_cast<size_t>(off) * scores_stride,
                    scores_stride,
                    out_batch_dev + static_cast<size_t>(off) * out_stride,
                    orig_base_pos, step_off + off, b, budget, branch_split,
                    compact_blocks, par_radix_scratch_dev, cs, err)) {
                return false;
            }
        }
    }
    return true;
}

bool qsa_indexer_topk_prefill(const float* block_scores_batch_dev,
                              uint32_t scores_stride,
                              int32_t* out_batch_dev,
                              int32_t base_pos,
                              uint32_t batch,
                              int32_t budget,
                              bool compact_blocks,
                              void* stream,
                              std::string& err,
                              void* par_radix_scratch_dev) {
    if (batch == 0u || base_pos + static_cast<int32_t>(batch) <= budget) return true;
    const uint32_t max_blocks = static_cast<uint32_t>(base_pos + static_cast<int32_t>(batch)) >> 2;
    if (max_blocks > kRadixParMinBlocks && use_par_qsa_radix()) {
        return qsa_indexer_radix_topk_window(block_scores_batch_dev, scores_stride, out_batch_dev,
                                             base_pos, 0u, batch, budget, 0u, compact_blocks,
                                             /*force_parallel=*/true, par_radix_scratch_dev, stream, err);
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (use_qsa_prefill_v2() && max_blocks <= kRadix12MaxBlocks) {
        ensure_qsa_tc_smem_carveout(true);
        if (compact_blocks) {
            qsa_indexer_radix12_fused_kernel<true><<<batch, 256u, 0, cs>>>(
                block_scores_batch_dev, scores_stride, out_batch_dev, base_pos, budget);
            return check_launch("qsa_indexer_radix12_fused_blocks", err);
        }
        qsa_indexer_radix12_fused_kernel<false><<<batch, 256u, 0, cs>>>(
            block_scores_batch_dev, scores_stride, out_batch_dev, base_pos, budget);
        return check_launch("qsa_indexer_radix12_fused_full", err);
    }
    if (compact_blocks) {
        qsa_indexer_radix_compact_blocks_kernel<<<batch, 256u, 0, cs>>>(
            block_scores_batch_dev, scores_stride, out_batch_dev, base_pos, budget);
        return check_launch("qsa_indexer_radix_compact_blocks", err);
    }
    qsa_indexer_radix_compact_window_kernel<<<batch, 256u, 0, cs>>>(
        block_scores_batch_dev, scores_stride, out_batch_dev, base_pos, 0u, budget, 0u, TreeSpecDesc{});
    return check_launch("qsa_indexer_radix_compact_window_full", err);
}

bool qsa_indexer_select_window(const float* idx_qk_batch_dev,
                               uint32_t idx_qk_stride,
                               const float* idx_q_ln_dev,
                               const float* idx_pooled_k_dev,
                               float* block_scores_batch_dev,
                               uint32_t scores_stride,
                               int32_t* out_cells_batch_dev,
                               int32_t base_pos,
                               uint32_t batch,
                               int32_t budget,
                               uint32_t idx_heads,
                               uint32_t idx_dim,
                               uint32_t n_rot,
                               float eps,
                               double rope_theta,
                               void* stream,
                               std::string& err,
                               QsaKvView kv,
                               uint32_t branch_split,
                               int32_t rope_delta,
                               const int32_t* mrope_pos_3d_all_dev,
                               bool scores_full_batch,
                               bool compact_blocks,
                               void* par_radix_scratch_dev,
                               TreeSpecDesc tree,
                               const int32_t* base_pos_dev) {
    if (batch == 0) return true;
    const float theta_scale = qsa_rope_theta_scale_arg(rope_theta, n_rot);
    auto cs = static_cast<cudaStream_t>(stream);
    if (kv.idx_fp8) {
        EXTENSA_ASSERT(idx_heads >= 1u && idx_heads <= 4u && idx_dim == 128u && kv.pages != nullptr);
        const bool qmma_sf = use_qsa_qmma_sf();
        const bool gvr_on = use_qsa_gvr_topk();
        const uint32_t idx_target_splits = gvr_on ? 52u : QsaKvView::kIdxSplits;
        if (base_pos_dev != nullptr && batch <= 8u && !tree.has_branch()) {
            // Graph-capture mode: static 26/52-CTA scorer + static b-CTA radix compact reading *base_pos_dev on GPU!
            if (!launch_idx_score_fp8tc_window(true, "qsa_indexer_score_fp8tc_window",
                                               dim3(idx_target_splits), cs, err, qmma_sf, gvr_on,
                                               idx_qk_batch_dev, idx_qk_stride, idx_q_ln_dev,
                                               block_scores_batch_dev, scores_stride, base_pos, 0u, batch, budget,
                                               idx_heads, idx_dim, n_rot, eps, theta_scale, kv, branch_split,
                                               rope_delta, mrope_pos_3d_all_dev, tree, base_pos_dev)) {
                return false;
            }
            return pdl_launch("qsa_indexer_radix_compact_window", err, qsa_indexer_radix_compact_window_kernel,
                              dim3(batch), dim3(256u), 0, cs,
                              block_scores_batch_dev, scores_stride, out_cells_batch_dev,
                              base_pos, 0u, budget, branch_split, tree, base_pos_dev);
        }
        if (scores_full_batch && batch > 8u && branch_split == 0u && !tree.has_branch()) {
            if (!qsa_indexer_score_fp8_prefill(idx_qk_batch_dev, idx_qk_stride, idx_q_ln_dev,
                                               block_scores_batch_dev, scores_stride, base_pos, batch, budget,
                                               idx_heads, idx_dim, n_rot, eps, rope_theta, stream, err, kv,
                                               rope_delta, mrope_pos_3d_all_dev)) {
                return false;
            }
            return qsa_indexer_topk_prefill(block_scores_batch_dev, scores_stride, out_cells_batch_dev,
                                            base_pos, batch, budget, compact_blocks, stream, err,
                                            par_radix_scratch_dev);
        }
        if (scores_full_batch && batch > 8u) {
            const uint32_t n_groups = (batch + 7u) >> 3;
            const uint32_t max_blocks = static_cast<uint32_t>(base_pos + static_cast<int32_t>(batch)) >> 2;
            const uint32_t target_splits = (n_groups >= 16u) ? 4u : 8u;
            const uint32_t n_splits =
                std::max<uint32_t>(1u, std::min<uint32_t>(target_splits, (max_blocks + 31u) >> 5));
            if (!launch_idx_score_fp8tc_window(false, "qsa_indexer_score_fp8tc_window_2d",
                                               dim3(n_splits, n_groups), cs, err, qmma_sf, gvr_on,
                                               idx_qk_batch_dev, idx_qk_stride, idx_q_ln_dev,
                                               block_scores_batch_dev, scores_stride, base_pos, 0u, batch, budget,
                                               idx_heads, idx_dim, n_rot, eps, theta_scale, kv, branch_split,
                                               rope_delta, mrope_pos_3d_all_dev, tree, nullptr)) {
                return false;
            }
            if (max_blocks > kRadixParMinBlocks && use_par_qsa_radix()) {
                return qsa_indexer_radix_topk_window(block_scores_batch_dev, scores_stride, out_cells_batch_dev,
                                                     base_pos, 0u, batch, budget, branch_split, false,
                                                     /*force_parallel=*/true, par_radix_scratch_dev, stream, err);
            }
            qsa_indexer_radix_compact_window_kernel<<<batch, 256u, 0, cs>>>(
                block_scores_batch_dev, scores_stride, out_cells_batch_dev,
                base_pos, 0u, budget, branch_split, tree);
            return check_launch("qsa_indexer_radix_compact_window_full", err);
        }
        const bool allow_gvr = gvr_on && (budget > 0) && ((budget >> 2) <= 1024);
        const uint32_t warm_slot = kv.layer_idx & 15u;
        for (uint32_t off = 0u; off < batch; off += 8u) {
            const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
            const uint32_t max_blocks = static_cast<uint32_t>(base_pos + static_cast<int32_t>(off + b)) >> 2;
            const uint32_t n_splits =
                std::max<uint32_t>(1u, std::min<uint32_t>(idx_target_splits, (max_blocks + 31u) >> 5));
            auto run_old = [&]() -> bool {
                return launch_idx_score_fp8tc_window(true, "qsa_indexer_score_fp8tc_window",
                                                     dim3(n_splits), cs, err, qmma_sf, gvr_on,
                                                     idx_qk_batch_dev + static_cast<size_t>(off) * idx_qk_stride, idx_qk_stride, idx_q_ln_dev,
                                                     block_scores_batch_dev, scores_stride, base_pos, off, b, budget,
                                                     idx_heads, idx_dim, n_rot, eps, theta_scale, kv, branch_split,
                                                     rope_delta, mrope_pos_3d_all_dev, tree, nullptr);
            };
            if (batch <= 8u && is_sm61_qsa() && !qmma_sf && use_qsa_idx_win_sm61()) {
                const uint32_t n_tiles128 = (max_blocks + 127u) >> 7;
                auto run_new = [&]() -> bool {
                    // With NQ = batch: one wave of 2 CTAs/SM (cold bench, 64K: 30 CTAs beat 15/45/60 at every batch).
                    const uint32_t grid_cap = (use_qsa_idx_win_nq() && qsa_sm_count() > 0u) ? 2u * qsa_sm_count() : 60u;
                    const dim3 grid(std::max<uint32_t>(1u, std::min<uint32_t>(n_tiles128, grid_cap)));
#define EXTENSA_IDX_WIN_SM61_LAUNCH(NQ_)                                                                          \
    qsa_indexer_score_fp8_window_sm61_kernel<NQ_><<<grid, 256u, 0, cs>>>(                                          \
        idx_qk_batch_dev + static_cast<size_t>(off) * idx_qk_stride, idx_qk_stride, idx_q_ln_dev,                 \
        block_scores_batch_dev, scores_stride, base_pos, off, b, budget, idx_heads, idx_dim, n_rot, eps,           \
        theta_scale, kv, branch_split, rope_delta, mrope_pos_3d_all_dev, tree)
                    switch (use_qsa_idx_win_nq() ? b : 8u) {
                        case 1u: EXTENSA_IDX_WIN_SM61_LAUNCH(1u); break;
                        case 2u: EXTENSA_IDX_WIN_SM61_LAUNCH(2u); break;
                        case 3u: EXTENSA_IDX_WIN_SM61_LAUNCH(3u); break;
                        case 4u: EXTENSA_IDX_WIN_SM61_LAUNCH(4u); break;
                        case 5u: EXTENSA_IDX_WIN_SM61_LAUNCH(5u); break;
                        case 6u: EXTENSA_IDX_WIN_SM61_LAUNCH(6u); break;
                        case 7u: EXTENSA_IDX_WIN_SM61_LAUNCH(7u); break;
                        default: EXTENSA_IDX_WIN_SM61_LAUNCH(8u); break;
                    }
#undef EXTENSA_IDX_WIN_SM61_LAUNCH
                    return check_launch("qsa_indexer_score_fp8_window_sm61", err);
                };
                if (qsa_idx_win_check()) {
                    static float* chk = nullptr;
                    static size_t chk_bytes = 0u;
                    static uint64_t chk_calls = 0u;
                    const size_t bytes = static_cast<size_t>(b) * scores_stride * sizeof(float);
                    if (bytes > chk_bytes) {
                        if (chk != nullptr) cudaFree(chk);
                        chk = nullptr;
                        if (cudaMalloc(&chk, bytes) != cudaSuccess) { err = "idx win check alloc"; return false; }
                        chk_bytes = bytes;
                    }
                    if (cudaMemsetAsync(block_scores_batch_dev, 0xA5, bytes, cs) != cudaSuccess) { err = "idx win check memset"; return false; }
                    if (!run_old()) return false;
                    if (cudaMemcpyAsync(chk, block_scores_batch_dev, bytes, cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                        err = "idx win check copy";
                        return false;
                    }
                    if (cudaMemsetAsync(block_scores_batch_dev, 0xA5, bytes, cs) != cudaSuccess) { err = "idx win check memset"; return false; }
                    if (!run_new()) return false;
                    qsa_idx_win_cmp_kernel<<<60u, 256u, 0, cs>>>(reinterpret_cast<const uint32_t*>(chk),
                                                                 reinterpret_cast<const uint32_t*>(block_scores_batch_dev),
                                                                 bytes / 4u);
                    if (!check_launch("qsa_idx_win_cmp", err)) return false;
                    if ((++chk_calls % 500u) == 0u) {
                        unsigned long long h[2] = {0ull, 0ull};
                        (void) cudaStreamSynchronize(cs);
                        (void) cudaMemcpyFromSymbol(h, g_idx_win_check, sizeof(h));
                        std::fprintf(stderr, "[qsa-idx-win-check] calls=%llu words=%llu diff=%llu\n",
                                     static_cast<unsigned long long>(chk_calls), h[0], h[1]);
                    }
                } else if (!run_new()) {
                    return false;
                }
            } else if (!run_old()) {
                return false;
            }
            if (allow_gvr && max_blocks > kGvrMinBlocks) {
                if (!launch_gvr_window_chunk(
                        block_scores_batch_dev, scores_stride,
                        out_cells_batch_dev + static_cast<size_t>(off) * static_cast<uint32_t>(budget),
                        base_pos, off, b, budget, branch_split, /*compact_blocks=*/false,
                        par_radix_scratch_dev, cs, err, tree, warm_slot)) {
                    return false;
                }
            } else if (max_blocks > kRadixParMinBlocks && use_par_qsa_radix()) {
                if (!launch_radix_par_window_chunk(
                        block_scores_batch_dev, scores_stride,
                        out_cells_batch_dev + static_cast<size_t>(off) * static_cast<uint32_t>(budget),
                        base_pos, off, b, budget, branch_split, /*compact_blocks=*/false,
                        par_radix_scratch_dev, cs, err, tree)) {
                    return false;
                }
            } else {
                if (!pdl_launch("qsa_indexer_radix_compact_window", err, qsa_indexer_radix_compact_window_kernel,
                                dim3(b), dim3(256u), 0, cs,
                                block_scores_batch_dev, scores_stride,
                                out_cells_batch_dev + static_cast<size_t>(off) * static_cast<uint32_t>(budget),
                                base_pos, off, budget, branch_split, tree, static_cast<const int32_t*>(nullptr))) {
                    return false;
                }
            }
        }
        return true;
    }
    if (batch <= 16u && idx_heads <= 4u && idx_dim == 128u) {
        for (uint32_t off = 0u; off < batch; off += 8u) {
            const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
            const uint32_t max_blocks = static_cast<uint32_t>(base_pos + static_cast<int32_t>(off + b)) >> 2;
            const uint32_t n_tiles = std::max<uint32_t>(1u, std::min<uint32_t>(128u, (max_blocks + 7u) >> 3));
            qsa_indexer_score_tiled_window_kernel<<<n_tiles, 256u, 0, cs>>>(
                idx_qk_batch_dev + static_cast<size_t>(off) * idx_qk_stride, idx_qk_stride, idx_q_ln_dev, idx_pooled_k_dev,
                block_scores_batch_dev, scores_stride, base_pos, off, b, budget,
                idx_heads, idx_dim, n_rot, eps, theta_scale, kv, branch_split,
                rope_delta, mrope_pos_3d_all_dev, tree);
            if (!check_launch("qsa_indexer_score_tiled_window", err)) return false;
            if (use_qsa_gvr_topk() && (budget > 0) && ((budget >> 2) <= 1024) && max_blocks > kGvrMinBlocks) {
                if (!launch_gvr_window_chunk(
                        block_scores_batch_dev, scores_stride,
                        out_cells_batch_dev + static_cast<size_t>(off) * static_cast<uint32_t>(budget),
                        base_pos, off, b, budget, branch_split, /*compact_blocks=*/false,
                        par_radix_scratch_dev, cs, err, tree, kv.layer_idx & 15u)) {
                    return false;
                }
            } else if (max_blocks > kRadixParMinBlocks && use_par_qsa_radix()) {
                if (!launch_radix_par_window_chunk(
                        block_scores_batch_dev, scores_stride,
                        out_cells_batch_dev + static_cast<size_t>(off) * static_cast<uint32_t>(budget),
                        base_pos, off, b, budget, branch_split, /*compact_blocks=*/false,
                        par_radix_scratch_dev, cs, err, tree)) {
                    return false;
                }
            } else {
                qsa_indexer_radix_compact_window_kernel<<<b, 256u, 0, cs>>>(
                    block_scores_batch_dev, scores_stride,
                    out_cells_batch_dev + static_cast<size_t>(off) * static_cast<uint32_t>(budget),
                    base_pos, off, budget, branch_split, tree);
                if (!check_launch("qsa_indexer_radix_compact_window", err)) return false;
            }
        }
        return true;
    }
    qsa_indexer_select_window_kernel<<<batch, 256u, 0, cs>>>(
        idx_qk_batch_dev, idx_qk_stride, idx_q_ln_dev, idx_pooled_k_dev,
        block_scores_batch_dev, scores_stride, out_cells_batch_dev,
        base_pos, budget, idx_heads, idx_dim, n_rot, eps, theta_scale, kv,
        rope_delta, mrope_pos_3d_all_dev);
    return check_launch("qsa_indexer_select_window", err);
}

bool qsa_gqa_decode_i8_gated_window(const float* q_dev, const int8_t* k_cache_i8_dev,
                                    const uint16_t* k_scales_f16_dev, const int8_t* v_cache_i8_dev,
                                    const uint16_t* v_scales_f16_dev, const float* q_full_dev,
                                    float* out_dev, int32_t base_pos, uint32_t batch,
                                    uint32_t h_q, uint32_t h_kv, uint32_t head_dim,
                                    void* stream, std::string& err,
                                    const int32_t* selected_cells_batch, int32_t budget,
                                    QsaKvView kv,
                                    float* split_scratch_dev,
                                    uint32_t branch_split,
                                    uint32_t split_scratch_floats,
                                    TreeSpecDesc tree,
                                    const int32_t* base_pos_dev) {
    if (batch == 0) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    // Prefill fast paths for INT4 KV: Phase 8A 4Q/CTA dense TC & pipelined 2Q/CTA sparse TC (with EXTENSA_QSA_LEGACY=1 toggle).
    const bool qmma_sf = use_qsa_qmma_sf();
    if (base_pos_dev == nullptr && !is_sm61_qsa() && batch >= 16u && branch_split == 0u && !tree.has_branch() && kv.q4_kv && head_dim == 256u && h_q == 16u && h_kv == 2u) {
        ensure_qsa_tc_smem_carveout(true);
        const bool all_dense =
            (selected_cells_batch == nullptr) || (budget <= 0) ||
            (base_pos + static_cast<int32_t>(batch) <= budget);
        if (use_legacy_qsa_prefill()) {
            if (all_dense) {
                if (qmma_sf) {
                    qsa_prefill_dense_i4_tc_2q_kernel<true><<<dim3(h_kv, (batch + 1u) >> 1), 128u, 0, cs>>>(
                        q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                        q_full_dev, out_dev, base_pos, batch, h_q, h_kv, kv);
                } else {
                    qsa_prefill_dense_i4_tc_2q_kernel<false><<<dim3(h_kv, (batch + 1u) >> 1), 128u, 0, cs>>>(
                        q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                        q_full_dev, out_dev, base_pos, batch, h_q, h_kv, kv);
                }
                return check_launch("qsa_prefill_dense_i4_tc_2q", err);
            }
            if (qmma_sf) {
                qsa_prefill_sparse_i4_tc_2q_kernel<true><<<dim3(h_kv, (batch + 1u) >> 1), 128u, 0, cs>>>(
                    q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                    q_full_dev, out_dev, base_pos, batch, h_q, h_kv, selected_cells_batch, budget, kv);
            } else {
                qsa_prefill_sparse_i4_tc_2q_kernel<false><<<dim3(h_kv, (batch + 1u) >> 1), 128u, 0, cs>>>(
                    q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                    q_full_dev, out_dev, base_pos, batch, h_q, h_kv, selected_cells_batch, budget, kv);
            }
            return check_launch("qsa_prefill_sparse_i4_tc_2q", err);
        }
        if (all_dense) {
            if (qmma_sf) {
                qsa_prefill_dense_i4_tc_4q_kernel<false, false, true><<<dim3(h_kv, (batch + 3u) >> 2), 256u, 0, cs>>>(
                    q_dev, nullptr, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                    q_full_dev, out_dev, base_pos, batch, h_q, h_kv, kv);
            } else {
                qsa_prefill_dense_i4_tc_4q_kernel<false, false, false><<<dim3(h_kv, (batch + 3u) >> 2), 256u, 0, cs>>>(
                    q_dev, nullptr, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                    q_full_dev, out_dev, base_pos, batch, h_q, h_kv, kv);
            }
            return check_launch("qsa_prefill_dense_i4_tc_4q", err);
        }
        if (use_qsa_merge16()) {
            if (qmma_sf) {
                qsa_prefill_sparse_i4_tc_2q_v2_kernel<false, false, false, true, true><<<dim3(h_kv, (batch + 1u) >> 1), 128u, 0, cs>>>(
                    q_dev, nullptr, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                    q_full_dev, out_dev, base_pos, batch, h_q, h_kv, selected_cells_batch, budget, kv);
            } else {
                qsa_prefill_sparse_i4_tc_2q_v2_kernel<false, false, false, true, false><<<dim3(h_kv, (batch + 1u) >> 1), 128u, 0, cs>>>(
                    q_dev, nullptr, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                    q_full_dev, out_dev, base_pos, batch, h_q, h_kv, selected_cells_batch, budget, kv);
            }
            return check_launch("qsa_prefill_sparse_i4_tc_2q_v2_m16", err);
        }
        if (qmma_sf) {
            qsa_prefill_sparse_i4_tc_2q_v2_kernel<false, false, false, false, true><<<dim3(h_kv, (batch + 1u) >> 1), 128u, 0, cs>>>(
                q_dev, nullptr, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                q_full_dev, out_dev, base_pos, batch, h_q, h_kv, selected_cells_batch, budget, kv);
        } else {
            qsa_prefill_sparse_i4_tc_2q_v2_kernel<false, false, false, false, false><<<dim3(h_kv, (batch + 1u) >> 1), 128u, 0, cs>>>(
                q_dev, nullptr, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                q_full_dev, out_dev, base_pos, batch, h_q, h_kv, selected_cells_batch, budget, kv);
        }
        return check_launch("qsa_prefill_sparse_i4_tc_2q_v2", err);
    }
    // 2-Token Packed m16n8k32 Dense QSA Verify (pos <= 2048) + Single-Split Reduce Skip!
    const bool dense_2tok_on = use_qsa_dense_2tok();
    if (base_pos_dev == nullptr && !is_sm61_qsa() && kv.q4_kv && head_dim == 256u && h_q == 16u && h_kv == 2u &&
        branch_split == 0u && !tree.has_branch() && batch >= 2u && batch < 16u && dense_2tok_on) {
        const bool all_dense =
            (selected_cells_batch == nullptr) || (budget <= 0) ||
            (base_pos + static_cast<int32_t>(batch) <= budget);
        if (all_dense && (base_pos + static_cast<int32_t>(batch) >= 48)) {
            const uint32_t max_cells = static_cast<uint32_t>(std::max<int32_t>(1, base_pos + static_cast<int32_t>(batch)));
            const uint32_t n_pairs = (batch + 1u) >> 1;
            uint32_t n_splits = 1u;
            if (max_cells > 32u && split_scratch_dev != nullptr && split_scratch_floats > 0u) {
                const uint64_t per_split_floats = static_cast<uint64_t>(batch) * h_q * QsaKvView::kSplitStrideFloats;
                const uint32_t max_fit = (per_split_floats > 0ull)
                    ? static_cast<uint32_t>(split_scratch_floats / per_split_floats) : 0u;
                if (max_fit >= 2u) {
                    uint32_t want = 6u;
                    if (n_pairs <= 1u) want = 26u;
                    else if (n_pairs <= 2u) want = 20u;
                    else if (n_pairs <= 4u) want = 13u;
                    const uint32_t useful = std::max<uint32_t>(1u, (max_cells + 31u) / 32u);
                    n_splits = std::max<uint32_t>(1u, std::min<uint32_t>(std::min<uint32_t>(want, max_fit),
                                                                         std::min<uint32_t>(useful, 32u)));
                }
            }
            ensure_qsa_tc_smem_carveout(true);
            if (n_splits == 1u) {
                return qmma_sf
                    ? pdl_launch("qsa_dense_splitkv_2tok_i4_tc_1sp", err, qsa_dense_splitkv_2tok_i4_tc_kernel<true, true>,
                                 dim3(h_kv, 1u, n_pairs), dim3(128u), 0, cs,
                                 q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                                 split_scratch_dev, base_pos, batch, h_q, h_kv, kv, q_full_dev, out_dev)
                    : pdl_launch("qsa_dense_splitkv_2tok_i4_tc_1sp", err, qsa_dense_splitkv_2tok_i4_tc_kernel<true, false>,
                                 dim3(h_kv, 1u, n_pairs), dim3(128u), 0, cs,
                                 q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                                 split_scratch_dev, base_pos, batch, h_q, h_kv, kv, q_full_dev, out_dev);
            }
            EXTENSA_ASSERT(static_cast<uint64_t>(batch) * h_q * n_splits * QsaKvView::kSplitStrideFloats <=
                           split_scratch_floats);
            const bool ok = qmma_sf
                ? pdl_launch("qsa_dense_splitkv_2tok_i4_tc", err, qsa_dense_splitkv_2tok_i4_tc_kernel<false, true>,
                             dim3(h_kv, n_splits, n_pairs), dim3(128u), 0, cs,
                             q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                             split_scratch_dev, base_pos, batch, h_q, h_kv, kv,
                             static_cast<const float*>(nullptr), static_cast<float*>(nullptr))
                : pdl_launch("qsa_dense_splitkv_2tok_i4_tc", err, qsa_dense_splitkv_2tok_i4_tc_kernel<false, false>,
                             dim3(h_kv, n_splits, n_pairs), dim3(128u), 0, cs,
                             q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                             split_scratch_dev, base_pos, batch, h_q, h_kv, kv,
                             static_cast<const float*>(nullptr), static_cast<float*>(nullptr));
            if (!ok) return false;
            return pdl_launch("qsa_sparse_splitkv_reduce", err, qsa_sparse_splitkv_reduce_kernel,
                              dim3(h_q, batch), dim3(head_dim), 0, cs,
                              split_scratch_dev, q_full_dev, out_dev, h_q, head_dim, n_splits);
        }
    }
    if (!is_sm61_qsa() && split_scratch_dev != nullptr && split_scratch_floats > 0u &&
        head_dim == 256u && h_q == 16u && h_kv == 2u) {
        const uint32_t max_seq = (base_pos_dev != nullptr)
            ? static_cast<uint32_t>(budget > 0 ? budget : 2048)
            : static_cast<uint32_t>(std::max<int32_t>(1, base_pos + static_cast<int32_t>(batch)));
        const uint32_t max_cells = (selected_cells_batch != nullptr && budget > 0)
                                       ? std::min<uint32_t>(max_seq, static_cast<uint32_t>(budget))
                                       : max_seq;
        const uint32_t n_splits = choose_qsa_tc_splits(batch, h_q, max_cells, split_scratch_floats);
        if (n_splits >= 1u) {
            EXTENSA_ASSERT(static_cast<uint64_t>(batch) * h_q * n_splits * QsaKvView::kSplitStrideFloats <=
                           split_scratch_floats);
            ensure_qsa_tc_smem_carveout(kv.q4_kv);
            if (kv.q4_kv) {
                if (n_splits == 1u && base_pos_dev == nullptr && dense_2tok_on) {
                    return qmma_sf
                        ? pdl_launch("qsa_sparse_splitkv_i4_tc_1sp", err, qsa_sparse_splitkv_i4_tc_kernel<true, true>,
                                     dim3(h_kv, 1u, batch), dim3(128u), 0, cs,
                                     q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                                     split_scratch_dev, base_pos, h_q, h_kv, selected_cells_batch, budget, 0, kv, branch_split,
                                     tree, base_pos_dev, q_full_dev, out_dev)
                        : pdl_launch("qsa_sparse_splitkv_i4_tc_1sp", err, qsa_sparse_splitkv_i4_tc_kernel<true, false>,
                                     dim3(h_kv, 1u, batch), dim3(128u), 0, cs,
                                     q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                                     split_scratch_dev, base_pos, h_q, h_kv, selected_cells_batch, budget, 0, kv, branch_split,
                                     tree, base_pos_dev, q_full_dev, out_dev);
                }
                const bool ok = qmma_sf
                    ? pdl_launch("qsa_sparse_splitkv_i4_tc", err, qsa_sparse_splitkv_i4_tc_kernel<false, true>,
                                 dim3(h_kv, n_splits, batch), dim3(128u), 0, cs,
                                 q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                                 split_scratch_dev, base_pos, h_q, h_kv, selected_cells_batch, budget, 0, kv, branch_split,
                                 tree, base_pos_dev, static_cast<const float*>(nullptr), static_cast<float*>(nullptr))
                    : pdl_launch("qsa_sparse_splitkv_i4_tc", err, qsa_sparse_splitkv_i4_tc_kernel<false, false>,
                                 dim3(h_kv, n_splits, batch), dim3(128u), 0, cs,
                                 q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                                 split_scratch_dev, base_pos, h_q, h_kv, selected_cells_batch, budget, 0, kv, branch_split,
                                 tree, base_pos_dev, static_cast<const float*>(nullptr), static_cast<float*>(nullptr));
                if (!ok) return false;
            } else {
                if (!pdl_launch("qsa_sparse_splitkv_i8_tc", err, qsa_sparse_splitkv_i8_tc_kernel,
                                dim3(h_kv, n_splits, batch), dim3(128u), 0, cs,
                                q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                                split_scratch_dev, base_pos, h_q, h_kv, selected_cells_batch, budget, 0, kv, branch_split,
                                tree, base_pos_dev)) {
                    return false;
                }
            }
            return pdl_launch("qsa_sparse_splitkv_reduce", err, qsa_sparse_splitkv_reduce_kernel,
                              dim3(h_q, batch), dim3(head_dim), 0, cs,
                              split_scratch_dev, q_full_dev, out_dev, h_q, head_dim, n_splits);
        }
    }
    if (kv.q4_kv || base_pos_dev != nullptr) {
        qsa_gqa_decode_i8_gated_window_kernel<<<dim3(h_q, batch), head_dim, 0, cs>>>(
            q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
            q_full_dev, out_dev, base_pos, h_q, h_kv, head_dim, selected_cells_batch, budget, kv, branch_split,
            tree, base_pos_dev);
        return check_launch("qsa_gqa_decode_i8_gated_window", err);
    }
    const uint32_t gqa_ratio = (h_kv > 0u) ? (h_q / h_kv) : 0u;
    if (split_scratch_dev != nullptr && head_dim == 256u && (h_q & 3u) == 0u &&
        (gqa_ratio & 3u) == 0u && gqa_ratio >= 4u && batch >= 2u && batch <= 8u && base_pos >= 256) {
        if (qsa_device_sm() == 61 && use_qsa_att_s2x() && qsa_s2x_better(static_cast<uint32_t>(h_q >> 2) * batch * 2u)) {
            qsa_gqa_decode_i8_gated_q4_split2_x_sm61_kernel<<<dim3(h_q >> 2, batch, 2u), 256u, 0, cs>>>(
                q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                split_scratch_dev, base_pos, h_q, h_kv, head_dim, selected_cells_batch, budget, kv, branch_split, tree);
        } else {
            qsa_gqa_decode_i8_gated_q4_split2_kernel<<<dim3(h_q >> 2, batch, 2u), 256u, 0, cs>>>(
                q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                split_scratch_dev, base_pos, h_q, h_kv, head_dim, selected_cells_batch, budget, kv, branch_split, tree);
        }
        if (!check_launch("qsa_gqa_decode_i8_gated_q4_split2", err)) return false;
        qsa_gqa_decode_i8_gated_merge2_kernel<<<dim3(h_q, batch), head_dim, 0, cs>>>(
            split_scratch_dev, q_full_dev, out_dev, h_q, head_dim);
        return check_launch("qsa_gqa_decode_i8_gated_merge2", err);
    }
    if (head_dim == 256u && (h_q & 3u) == 0u && (gqa_ratio & 3u) == 0u && gqa_ratio >= 4u &&
        (batch >= 16u || (batch >= 2u && base_pos >= 256))) {
        if (is_sm61_qsa() && use_qsa_att_sf()) {
            qsa_gqa_i8_gated_q4_window_sf_sm61_kernel<<<dim3(h_q >> 2, batch), 256u, 0, cs>>>(
                q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                q_full_dev, out_dev, base_pos, h_q, h_kv, head_dim, selected_cells_batch, budget, kv, branch_split, tree);
            return check_launch("qsa_gqa_i8_gated_q4_window_sf_sm61", err);
        }
        qsa_gqa_decode_i8_gated_q4_window_kernel<<<dim3(h_q >> 2, batch), 256u, 0, cs>>>(
            q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
            q_full_dev, out_dev, base_pos, h_q, h_kv, head_dim, selected_cells_batch, budget, kv, branch_split, tree);
        return check_launch("qsa_gqa_decode_i8_gated_q4_window", err);
    }
    qsa_gqa_decode_i8_gated_window_kernel<<<dim3(h_q, batch), head_dim, 0, cs>>>(
        q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
        q_full_dev, out_dev, base_pos, h_q, h_kv, head_dim, selected_cells_batch, budget, kv, branch_split, tree);
    return check_launch("qsa_gqa_decode_i8_gated_window", err);
}

bool qsa_prefill_i4_tc_fp8q_bf16_window(const uint8_t* q_fp8_dev,
                                        const float* q_sc_dev,
                                        const int8_t* k_cache_i8_dev,
                                        const uint16_t* k_scales_f16_dev,
                                        const int8_t* v_cache_i8_dev,
                                        const uint16_t* v_scales_f16_dev,
                                        const uint16_t* q_full_bf16_dev,
                                        uint16_t* out_bf16_dev,
                                        int32_t base_pos,
                                        uint32_t batch,
                                        uint32_t h_q,
                                        uint32_t h_kv,
                                        uint32_t head_dim,
                                        void* stream,
                                        std::string& err,
                                        const int32_t* selected_blocks_batch,
                                        int32_t budget,
                                        QsaKvView kv,
                                        bool compact_blocks) {
    if (batch == 0u) return true;
    EXTENSA_ASSERT(!is_sm61_qsa() && kv.q4_kv && head_dim == 256u && h_q == 16u && h_kv == 2u);
    ensure_qsa_tc_smem_carveout(true);
    auto cs = static_cast<cudaStream_t>(stream);
    const bool qmma_sf = use_qsa_qmma_sf();
    const bool all_dense =
        (selected_blocks_batch == nullptr) || (budget <= 0) ||
        (base_pos + static_cast<int32_t>(batch) <= budget);
    if (all_dense) {
        if (qmma_sf) {
            qsa_prefill_dense_i4_tc_4q_kernel<true, true, true><<<dim3(h_kv, (batch + 3u) >> 2), 256u, 0, cs>>>(
                q_fp8_dev, q_sc_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                q_full_bf16_dev, out_bf16_dev, base_pos, batch, h_q, h_kv, kv);
        } else {
            qsa_prefill_dense_i4_tc_4q_kernel<true, true, false><<<dim3(h_kv, (batch + 3u) >> 2), 256u, 0, cs>>>(
                q_fp8_dev, q_sc_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                q_full_bf16_dev, out_bf16_dev, base_pos, batch, h_q, h_kv, kv);
        }
        return check_launch("qsa_prefill_dense_i4_tc_4q_fp8q", err);
    }
    if (use_qsa_prefill_v2()) {
        if (compact_blocks) {
            if (qmma_sf) {
                qsa_prefill_sparse_i4_tc_4q_bn64_kernel<true, true, true, true><<<dim3(h_kv, (batch + 3u) >> 2), 256u, 0, cs>>>(
                    q_fp8_dev, q_sc_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                    q_full_bf16_dev, out_bf16_dev, base_pos, batch, h_q, h_kv, selected_blocks_batch, budget, kv);
            } else {
                qsa_prefill_sparse_i4_tc_4q_bn64_kernel<true, true, true, false><<<dim3(h_kv, (batch + 3u) >> 2), 256u, 0, cs>>>(
                    q_fp8_dev, q_sc_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                    q_full_bf16_dev, out_bf16_dev, base_pos, batch, h_q, h_kv, selected_blocks_batch, budget, kv);
            }
            return check_launch("qsa_prefill_sparse_i4_tc_4q_bn64_fp8q_blk", err);
        }
        if (qmma_sf) {
            qsa_prefill_sparse_i4_tc_4q_bn64_kernel<true, true, false, true><<<dim3(h_kv, (batch + 3u) >> 2), 256u, 0, cs>>>(
                q_fp8_dev, q_sc_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                q_full_bf16_dev, out_bf16_dev, base_pos, batch, h_q, h_kv, selected_blocks_batch, budget, kv);
        } else {
            qsa_prefill_sparse_i4_tc_4q_bn64_kernel<true, true, false, false><<<dim3(h_kv, (batch + 3u) >> 2), 256u, 0, cs>>>(
                q_fp8_dev, q_sc_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                q_full_bf16_dev, out_bf16_dev, base_pos, batch, h_q, h_kv, selected_blocks_batch, budget, kv);
        }
        return check_launch("qsa_prefill_sparse_i4_tc_4q_bn64_fp8q", err);
    }
    const bool m16 = use_qsa_merge16();
    if (compact_blocks) {
        if (m16) {
            if (qmma_sf) {
                qsa_prefill_sparse_i4_tc_2q_v2_kernel<true, true, true, true, true><<<dim3(h_kv, (batch + 1u) >> 1), 128u, 0, cs>>>(
                    q_fp8_dev, q_sc_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                    q_full_bf16_dev, out_bf16_dev, base_pos, batch, h_q, h_kv, selected_blocks_batch, budget, kv);
            } else {
                qsa_prefill_sparse_i4_tc_2q_v2_kernel<true, true, true, true, false><<<dim3(h_kv, (batch + 1u) >> 1), 128u, 0, cs>>>(
                    q_fp8_dev, q_sc_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                    q_full_bf16_dev, out_bf16_dev, base_pos, batch, h_q, h_kv, selected_blocks_batch, budget, kv);
            }
            return check_launch("qsa_prefill_sparse_i4_tc_2q_v2_fp8q_blk_m16", err);
        }
        if (qmma_sf) {
            qsa_prefill_sparse_i4_tc_2q_v2_kernel<true, true, true, false, true><<<dim3(h_kv, (batch + 1u) >> 1), 128u, 0, cs>>>(
                q_fp8_dev, q_sc_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                q_full_bf16_dev, out_bf16_dev, base_pos, batch, h_q, h_kv, selected_blocks_batch, budget, kv);
        } else {
            qsa_prefill_sparse_i4_tc_2q_v2_kernel<true, true, true, false, false><<<dim3(h_kv, (batch + 1u) >> 1), 128u, 0, cs>>>(
                q_fp8_dev, q_sc_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                q_full_bf16_dev, out_bf16_dev, base_pos, batch, h_q, h_kv, selected_blocks_batch, budget, kv);
        }
        return check_launch("qsa_prefill_sparse_i4_tc_2q_v2_fp8q_blk", err);
    }
    if (m16) {
        if (qmma_sf) {
            qsa_prefill_sparse_i4_tc_2q_v2_kernel<true, true, false, true, true><<<dim3(h_kv, (batch + 1u) >> 1), 128u, 0, cs>>>(
                q_fp8_dev, q_sc_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                q_full_bf16_dev, out_bf16_dev, base_pos, batch, h_q, h_kv, selected_blocks_batch, budget, kv);
        } else {
            qsa_prefill_sparse_i4_tc_2q_v2_kernel<true, true, false, true, false><<<dim3(h_kv, (batch + 1u) >> 1), 128u, 0, cs>>>(
                q_fp8_dev, q_sc_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                q_full_bf16_dev, out_bf16_dev, base_pos, batch, h_q, h_kv, selected_blocks_batch, budget, kv);
        }
        return check_launch("qsa_prefill_sparse_i4_tc_2q_v2_fp8q_m16", err);
    }
    if (qmma_sf) {
        qsa_prefill_sparse_i4_tc_2q_v2_kernel<true, true, false, false, true><<<dim3(h_kv, (batch + 1u) >> 1), 128u, 0, cs>>>(
            q_fp8_dev, q_sc_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
            q_full_bf16_dev, out_bf16_dev, base_pos, batch, h_q, h_kv, selected_blocks_batch, budget, kv);
    } else {
        qsa_prefill_sparse_i4_tc_2q_v2_kernel<true, true, false, false, false><<<dim3(h_kv, (batch + 1u) >> 1), 128u, 0, cs>>>(
            q_fp8_dev, q_sc_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
            q_full_bf16_dev, out_bf16_dev, base_pos, batch, h_q, h_kv, selected_blocks_batch, budget, kv);
    }
    return check_launch("qsa_prefill_sparse_i4_tc_2q_v2_fp8q", err);
}

}  // namespace extensa::models::qwen4_moe::kernels
