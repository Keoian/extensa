#include "gemv_common.cuh"
#include "extensa/core/env_once.hpp"
#include "extensa/ops/gemm.hpp"
#include "extensa/ops/l2.cuh"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <fstream>
#include <mutex>
#include <numeric>
#include <vector>

namespace extensa::ops {
using namespace detail;

namespace {

// -----------------------------------------------------------------------------
// 2-Bit Lloyd-Max __dp4a Screening + Exact FP8 Rescore for 248K lm_head
// -----------------------------------------------------------------------------
constexpr uint32_t kScreenBlocks = 128u;
constexpr uint32_t kScreenWarps = kScreenBlocks * 4u;  // 512 strided warps

__device__ __forceinline__ int warp_sum_i32(int v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    }
    return v;
}

// Stage 0: Per-64-element group quantization of x[b, 0..cols-1] -> int8 x_q8[b, cols],
// float x_gsc[b, cols/64], float x_gbias[b, cols/64] (= -3.0 * group_sum * group_scale).
// Immune to transformer activation outlier channels!
// Grid: (cols/64, batch), Block: 64 threads (1 block per 64-element group).
__global__ void screen_quant_x_kernel(const float* __restrict__ x,
                                      int8_t* __restrict__ x_q8,
                                      float* __restrict__ x_gsc,
                                      float* __restrict__ x_gbias,
                                      uint32_t cols) {
    const uint32_t grp = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;  // 0..63
    const uint32_t ngroups = cols >> 6;
    const size_t base = static_cast<size_t>(b) * cols + static_cast<size_t>(grp) * 64u;
    const float val = x[base + tid];

    const float amax = warp_reduce_max_abs_f32(val);
    __shared__ float s_max[2];
    if ((tid & 31u) == 0) s_max[tid >> 5] = amax;
    __syncthreads();
    const float gmax = fmaxf(s_max[0], s_max[1]);
    const bool g_nz = (gmax > 1e-30f);
    const float sc = g_nz ? (gmax / 127.0f) : 1.0f;
    const float inv = g_nz ? (127.0f / gmax) : 0.0f;

    int q = __float2int_rn(val * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    x_q8[base + tid] = static_cast<int8_t>(q);

    int sp = warp_sum_i32(q);
    __shared__ int s_sum[2];
    if ((tid & 31u) == 0) s_sum[tid >> 5] = sp;
    __syncthreads();
    if (tid == 0) {
        const size_t goff = static_cast<size_t>(b) * ngroups + grp;
        x_gsc[goff] = 2.0f * sc;  // pre-multiplied by 2.0f!
        x_gbias[goff] = -3.0f * static_cast<float>(s_sum[0] + s_sum[1]) * sc;
    }
}

// Stage 1: Low-register (<48 regs -> high occupancy!), outlier-immune per-64-group 2-bit __dp4a screen!
// Processes one uint32 (16 weights) at a time so only 4 live weight regs; keeps top-K in shared memory!
template <int B, int TOPK_PER_WARP>
__global__ void __launch_bounds__(128, 4)
screen_2bit_stage1_kernel(const uint32_t* __restrict__ w_data,
                          const float* __restrict__ w_scales,
                          const int8_t* __restrict__ x_q8,
                          const float* __restrict__ x_gsc,
                          const float* __restrict__ x_gbias,
                          int32_t* __restrict__ out_cand_ids,
                          uint32_t rows,
                          uint32_t cols) {
    extern __shared__ int8_t s_xq_raw[];  // B * cols bytes (max 16 KiB)
    __shared__ float s_best0_v[4][B];
    __shared__ int32_t s_best0_r[4][B];
    __shared__ float s_best1_v[4][B];
    __shared__ int32_t s_best1_r[4][B];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_gid = blockIdx.x * 4u + warp;

    const uint32_t total_u4 = (static_cast<uint32_t>(B) * cols) >> 4;
    const uint4* src_u4 = reinterpret_cast<const uint4*>(x_q8);
    uint4* dst_u4 = reinterpret_cast<uint4*>(s_xq_raw);
    for (uint32_t i = tid; i < total_u4; i += 128u) {
        dst_u4[i] = src_u4[i];
    }
    if (lane == 0) {
#pragma unroll
        for (int b = 0; b < B; ++b) {
            s_best0_v[warp][b] = -1e30f;
            s_best0_r[warp][b] = 0;
            s_best1_v[warp][b] = -1e30f;
            s_best1_r[warp][b] = 0;
        }
    }
    __syncthreads();

    const uint32_t nwords = cols >> 4;    // cols / 16
    const uint32_t ngroups = cols >> 6;   // cols / 64 (32 for cols=2048!)
    const uint32_t x_stride_u4 = cols >> 4;

    // Fast path for cols == 2048 (ngroups == 32): each lane owns 1 exact 64-element group!
    float gsc_lane[B];
    float gbias_lane[B];
    if (lane < ngroups) {
#pragma unroll
        for (int b = 0; b < B; ++b) {
            gsc_lane[b] = x_gsc[static_cast<size_t>(b) * ngroups + lane];
            gbias_lane[b] = x_gbias[static_cast<size_t>(b) * ngroups + lane];
        }
    } else {
#pragma unroll
        for (int b = 0; b < B; ++b) {
            gsc_lane[b] = 0.0f;
            gbias_lane[b] = 0.0f;
        }
    }

    for (uint32_t r = warp_gid; r < rows; r += kScreenWarps) {
        const uint4* row_u4 = reinterpret_cast<const uint4*>(w_data + static_cast<size_t>(r) * nwords);
        float acc[B];
#pragma unroll
        for (int b = 0; b < B; ++b) acc[b] = 0.0f;

        if (lane < ngroups) {
            const uint4 wb = row_u4[lane];
            const uint32_t words[4] = {wb.x, wb.y, wb.z, wb.w};
            const uint32_t xoff = lane * 4u;
            int dot[B];
#pragma unroll
            for (int b = 0; b < B; ++b) dot[b] = 0;

#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t u = words[j];
                const int w0 = static_cast<int>(u & 0x03030303u);
                const int w1 = static_cast<int>((u >> 2) & 0x03030303u);
                const int w2 = static_cast<int>((u >> 4) & 0x03030303u);
                const int w3 = static_cast<int>((u >> 6) & 0x03030303u);
#pragma unroll
                for (int b = 0; b < B; ++b) {
                    const uint4 xv = dst_u4[static_cast<size_t>(b) * x_stride_u4 + xoff + j];
                    int d = dot[b];
                    d = __dp4a(w0, static_cast<int>(xv.x), d);
                    d = __dp4a(w1, static_cast<int>(xv.y), d);
                    d = __dp4a(w2, static_cast<int>(xv.z), d);
                    d = __dp4a(w3, static_cast<int>(xv.w), d);
                    dot[b] = d;
                }
            }
#pragma unroll
            for (int b = 0; b < B; ++b) {
                acc[b] = fmaf(static_cast<float>(dot[b]), gsc_lane[b], gbias_lane[b]);
            }
        }

        const float r_sc = w_scales[r];
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float tot = warp_sum(acc[b]) * r_sc;
            if (lane == 0) {
                if (tot > s_best0_v[warp][b]) {
                    if constexpr (TOPK_PER_WARP >= 2) {
                        s_best1_v[warp][b] = s_best0_v[warp][b];
                        s_best1_r[warp][b] = s_best0_r[warp][b];
                    }
                    s_best0_v[warp][b] = tot;
                    s_best0_r[warp][b] = static_cast<int32_t>(r);
                } else if constexpr (TOPK_PER_WARP >= 2) {
                    if (tot > s_best1_v[warp][b]) {
                        s_best1_v[warp][b] = tot;
                        s_best1_r[warp][b] = static_cast<int32_t>(r);
                    }
                }
            }
        }
    }

    if (lane == 0) {
        constexpr uint32_t n_cand = kScreenWarps * TOPK_PER_WARP;
#pragma unroll
        for (int b = 0; b < B; ++b) {
            out_cand_ids[static_cast<size_t>(b) * n_cand + warp_gid * TOPK_PER_WARP] = s_best0_r[warp][b];
            if constexpr (TOPK_PER_WARP >= 2) {
                out_cand_ids[static_cast<size_t>(b) * n_cand + warp_gid * TOPK_PER_WARP + 1u] = s_best1_r[warp][b];
            }
        }
    }
}

// Stage 2: Exact FP8 rescore of `n_cand` candidate rows for each token in `batch`.
// Grid: (n_cand / 4, batch), Block: (32, 4).
__global__ void screen_rescore_fp8_kernel(const uint8_t* __restrict__ w_fp8,
                                          const float* __restrict__ w_scales,
                                          const float* __restrict__ x,
                                          const int32_t* __restrict__ cand_ids,
                                          float* __restrict__ cand_logits,
                                          uint32_t n_cand,
                                          uint32_t cols) {
    const uint32_t cidx = blockIdx.x * 4u + threadIdx.y;
    const uint32_t b = blockIdx.y;
    if (cidx >= n_cand) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t row = static_cast<uint32_t>(cand_ids[static_cast<size_t>(b) * n_cand + cidx]);
    const uint32_t nvec = cols >> 4;
    const uint4* w_vec = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(row) * cols);
    const float4* x_vec = reinterpret_cast<const float4*>(x + static_cast<size_t>(b) * cols);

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
        cand_logits[static_cast<size_t>(b) * n_cand + cidx] = acc * w_scales[row];
    }
}

// Stage 3a: Exact argmax over `n_cand` rescored logits (1 block/token, 256 threads).
__global__ void screen_argmax_final_kernel(const int32_t* __restrict__ cand_ids,
                                           const float* __restrict__ cand_logits,
                                           int32_t* __restrict__ out_ids,
                                           uint32_t n_cand) {
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const int32_t* ids = cand_ids + static_cast<size_t>(b) * n_cand;
    const float* lg = cand_logits + static_cast<size_t>(b) * n_cand;

    float bv = -1e30f;
    int32_t bi = 0;
    for (uint32_t i = tid; i < n_cand; i += 256u) {
        const float v = lg[i];
        const int32_t id = ids[i];
        if (v > bv || (v == bv && id < bi)) {
            bv = v;
            bi = id;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off, 32);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off, 32);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if ((tid & 31u) == 0) {
        sv[tid >> 5] = bv;
        si[tid >> 5] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        float fv = sv[0];
        int32_t fi = si[0];
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > fv || (sv[w] == fv && si[w] < fi)) {
                fv = sv[w];
                fi = si[w];
            }
        }
        out_ids[b] = fi;
    }
}

// Stage 3b: Exact top-K (id, log_prob) over `n_cand` (<= 1024) rescored logits (1 block/token, 256 threads).
__global__ void screen_topk_lp_final_kernel(const int32_t* __restrict__ cand_ids,
                                            const float* __restrict__ cand_logits,
                                            int32_t* __restrict__ out_ids,
                                            float* __restrict__ out_lp,
                                            uint32_t n_cand,
                                            uint32_t top_k) {
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const int32_t* ids = cand_ids + static_cast<size_t>(b) * n_cand;
    const float* lg = cand_logits + static_cast<size_t>(b) * n_cand;

    __shared__ float s_val[1024];
    __shared__ int32_t s_id[1024];
    float local_max = -1e30f;
    for (uint32_t i = tid; i < n_cand; i += 256u) {
        const float v = lg[i];
        s_val[i] = v;
        s_id[i] = ids[i];
        local_max = fmaxf(local_max, v);
    }
    local_max = warp_reduce_max_f32(local_max);
    __shared__ float s_red[8];
    if ((tid & 31u) == 0) s_red[tid >> 5] = local_max;
    __syncthreads();
    if (tid < 32u) {
        float m = (tid < 8u) ? s_red[tid] : -1e30f;
        m = warp_reduce_max_f32(m);
        if (tid == 0) s_red[0] = m;
    }
    __syncthreads();
    const float max_v = s_red[0];

    float sum_exp = 0.0f;
    for (uint32_t i = tid; i < n_cand; i += 256u) {
        sum_exp += expf(s_val[i] - max_v);
    }
    sum_exp = warp_sum(sum_exp);
    if ((tid & 31u) == 0) s_red[tid >> 5] = sum_exp;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_red[0] = max_v + logf(fmaxf(tot, 1e-30f));
    }
    __syncthreads();
    const float lse = s_red[0];

    // Select exact top_k (<= 16) in shared memory
    __shared__ float wv[8];
    __shared__ int32_t wi[8];
    __shared__ uint32_t wp[8];
    for (uint32_t k = 0; k < top_k; ++k) {
        float bv = -1e30f;
        int32_t bi = 0;
        uint32_t bp = 0;
        for (uint32_t i = tid; i < n_cand; i += 256u) {
            const float v = s_val[i];
            if (v > bv || (v == bv && s_id[i] < bi)) {
                bv = v;
                bi = s_id[i];
                bp = i;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off, 32);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off, 32);
            const uint32_t op = __shfl_xor_sync(0xffffffffu, bp, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
                bp = op;
            }
        }
        if ((tid & 31u) == 0) {
            wv[tid >> 5] = bv;
            wi[tid >> 5] = bi;
            wp[tid >> 5] = bp;
        }
        __syncthreads();
        if (tid == 0) {
            float fv = wv[0];
            int32_t fi = wi[0];
            uint32_t fp = wp[0];
            for (int w = 1; w < 8; ++w) {
                if (wv[w] > fv || (wv[w] == fv && wi[w] < fi)) {
                    fv = wv[w];
                    fi = wi[w];
                    fp = wp[w];
                }
            }
            out_ids[static_cast<size_t>(b) * top_k + k] = fi;
            out_lp[static_cast<size_t>(b) * top_k + k] = fv - lse;
            s_val[fp] = -1e30f;
        }
        __syncthreads();
    }
}

template <int TOPK_PER_WARP>
void launch_screen_stage1(uint32_t batch,
                          const Screen2BitMatrix& screen,
                          const int8_t* x_q8,
                          const float* x_gsc,
                          const float* x_gbias,
                          int32_t* cand_ids,
                          cudaStream_t cs) {
    const size_t smem = static_cast<size_t>(batch) * screen.cols;
    switch (batch) {
        case 1: screen_2bit_stage1_kernel<1, TOPK_PER_WARP><<<kScreenBlocks, 128u, smem, cs>>>(screen.data, screen.row_scales, x_q8, x_gsc, x_gbias, cand_ids, screen.rows, screen.cols); break;
        case 2: screen_2bit_stage1_kernel<2, TOPK_PER_WARP><<<kScreenBlocks, 128u, smem, cs>>>(screen.data, screen.row_scales, x_q8, x_gsc, x_gbias, cand_ids, screen.rows, screen.cols); break;
        case 3: screen_2bit_stage1_kernel<3, TOPK_PER_WARP><<<kScreenBlocks, 128u, smem, cs>>>(screen.data, screen.row_scales, x_q8, x_gsc, x_gbias, cand_ids, screen.rows, screen.cols); break;
        case 4: screen_2bit_stage1_kernel<4, TOPK_PER_WARP><<<kScreenBlocks, 128u, smem, cs>>>(screen.data, screen.row_scales, x_q8, x_gsc, x_gbias, cand_ids, screen.rows, screen.cols); break;
        case 5: screen_2bit_stage1_kernel<5, TOPK_PER_WARP><<<kScreenBlocks, 128u, smem, cs>>>(screen.data, screen.row_scales, x_q8, x_gsc, x_gbias, cand_ids, screen.rows, screen.cols); break;
        case 6: screen_2bit_stage1_kernel<6, TOPK_PER_WARP><<<kScreenBlocks, 128u, smem, cs>>>(screen.data, screen.row_scales, x_q8, x_gsc, x_gbias, cand_ids, screen.rows, screen.cols); break;
        case 7: screen_2bit_stage1_kernel<7, TOPK_PER_WARP><<<kScreenBlocks, 128u, smem, cs>>>(screen.data, screen.row_scales, x_q8, x_gsc, x_gbias, cand_ids, screen.rows, screen.cols); break;
        case 8: screen_2bit_stage1_kernel<8, TOPK_PER_WARP><<<kScreenBlocks, 128u, smem, cs>>>(screen.data, screen.row_scales, x_q8, x_gsc, x_gbias, cand_ids, screen.rows, screen.cols); break;
        default: break;
    }
}

// -----------------------------------------------------------------------------
// Q6_32 Sector-Aligned Q6Block1024 (800 B = exact 25 x 32-B GDDR7 sectors!) TC GEMV
// (Q6Block1024Pod is defined in gemv_common.cuh)
// -----------------------------------------------------------------------------

// Parallel 3-instruction half2 Q6 unpack: unpacks (even, odd) 6-bit weights simultaneously!
// (Reverted q6_h2_unpack_fma: extra nb0/nb1 registers regressed hc/gdn/qsa by +2.4-4.8% on sm_120a.)
__device__ __forceinline__ uint32_t q6_h2_unpack(uint32_t lo_s, uint32_t hi_s, __half2 sc) {
    const uint32_t raw = ((lo_s & 0x000F000Fu) | (hi_s & 0x00300030u)) | 0x64006400u;
    const __half2 h_bias = __floats2half2_rn(1056.0f, 1056.0f);
    const __half2 h_w = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&raw), h_bias), sc);
    return *reinterpret_cast<const uint32_t*>(&h_w);
}

// Single-token Q6Block1024 GEMV: 4 warps/block = 4 rows/block, 100% sector-coalesced!
__global__ void gemv_q6_warp_kernel(const uint8_t* __restrict__ blocks,
                                    const float* __restrict__ r_scales,
                                    const float* __restrict__ x,
                                    float* __restrict__ y,
                                    uint32_t rows,
                                    uint32_t cols) {
    const uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t nblk = cols >> 10;
    const auto* row_blks = reinterpret_cast<const Q6Block1024Pod*>(
        blocks + static_cast<size_t>(row) * nblk * 800ull);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    auto dot4 = [](uint32_t lo_w, uint32_t hi_w, uint32_t j0, uint32_t hi_base, float4 xv) -> float {
        const float q0 = static_cast<float>(static_cast<int>(((lo_w >> (j0 * 4u)) & 0xFu) | (((hi_w >> (hi_base + j0 * 2u)) & 3u) << 4)) - 32);
        const float q1 = static_cast<float>(static_cast<int>(((lo_w >> (16u + j0 * 4u)) & 0xFu) | (((hi_w >> (16u + hi_base + j0 * 2u)) & 3u) << 4)) - 32);
        const float q2 = static_cast<float>(static_cast<int>(((lo_w >> ((j0 + 1u) * 4u)) & 0xFu) | (((hi_w >> (hi_base + (j0 + 1u) * 2u)) & 3u) << 4)) - 32);
        const float q3 = static_cast<float>(static_cast<int>(((lo_w >> (16u + (j0 + 1u) * 4u)) & 0xFu) | (((hi_w >> (16u + hi_base + (j0 + 1u) * 2u)) & 3u) << 4)) - 32);
        return fmaf(q0, xv.x, fmaf(q1, xv.y, fmaf(q2, xv.z, q3 * xv.w)));
    };

    float acc = 0.0f;
    for (uint32_t blk = 0; blk < nblk; ++blk) {
        const Q6Block1024Pod* bp = row_blks + blk;
        const uint32_t p = lane >> 2;  // 0..7
        const uint32_t c = lane & 3u;  // 0..3
        const uint2 hi01 = bp->hi_pair[lane];
        const uint32_t gs_w = reinterpret_cast<const uint32_t*>(bp->gs)[p];
        const float gs0 = ue4m3_to_f32(static_cast<uint8_t>((gs_w >> ((c >> 1) * 8u)) & 0xFFu));
        const float gs1 = ue4m3_to_f32(static_cast<uint8_t>((gs_w >> ((2u + (c >> 1)) * 8u)) & 0xFFu));

        const uint2 lo0 = bp->lo[p * 8u + c];
        const uint32_t xb0 = (blk * 64u + p * 8u + c) * 4u;
        float d0 = dot4(lo0.x, hi01.x, 0u, 0u, x4[xb0 + 0u]) + dot4(lo0.x, hi01.x, 2u, 0u, x4[xb0 + 1u]) +
                   dot4(lo0.y, hi01.x, 0u, 8u, x4[xb0 + 2u]) + dot4(lo0.y, hi01.x, 2u, 8u, x4[xb0 + 3u]);
        acc = fmaf(d0, gs0, acc);

        const uint2 lo1 = bp->lo[p * 8u + 4u + c];
        const uint32_t xb1 = xb0 + 16u;
        float d1 = dot4(lo1.x, hi01.y, 0u, 0u, x4[xb1 + 0u]) + dot4(lo1.x, hi01.y, 2u, 0u, x4[xb1 + 1u]) +
                   dot4(lo1.y, hi01.y, 0u, 8u, x4[xb1 + 2u]) + dot4(lo1.y, hi01.y, 2u, 8u, x4[xb1 + 3u]);
        acc = fmaf(d1, gs1, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0u) y[row] = acc * r_scales[row];
}

// Helper: execute 4 x m16n8k16 FP16 MMA instructions for 16 Q6 weights from (lo0, hi0, sc0) & (lo1, hi1, sc1)!
__device__ __forceinline__ void mma_q6_chunk16(float (&d)[4],
                                               uint2 lo0, uint32_t hi0, __half2 sc0,
                                               uint2 lo1, uint32_t hi1, __half2 sc1,
                                               uint4 xv0, uint4 xv1) {
    mma_m16n8k16_f16(d,
        q6_h2_unpack(lo0.x,       hi0 << 4, sc0),
        q6_h2_unpack(lo1.x,       hi1 << 4, sc1),
        q6_h2_unpack(lo0.x >> 4,  hi0 << 2, sc0),
        q6_h2_unpack(lo1.x >> 4,  hi1 << 2, sc1),
        xv0.x, xv0.y);
    mma_m16n8k16_f16(d,
        q6_h2_unpack(lo0.x >> 8,  hi0,      sc0),
        q6_h2_unpack(lo1.x >> 8,  hi1,      sc1),
        q6_h2_unpack(lo0.x >> 12, hi0 >> 2, sc0),
        q6_h2_unpack(lo1.x >> 12, hi1 >> 2, sc1),
        xv0.z, xv0.w);
    mma_m16n8k16_f16(d,
        q6_h2_unpack(lo0.y,       hi0 >> 4, sc0),
        q6_h2_unpack(lo1.y,       hi1 >> 4, sc1),
        q6_h2_unpack(lo0.y >> 4,  hi0 >> 6, sc0),
        q6_h2_unpack(lo1.y >> 4,  hi1 >> 6, sc1),
        xv1.x, xv1.y);
    mma_m16n8k16_f16(d,
        q6_h2_unpack(lo0.y >> 8,  hi0 >> 8,  sc0),
        q6_h2_unpack(lo1.y >> 8,  hi1 >> 8,  sc1),
        q6_h2_unpack(lo0.y >> 12, hi0 >> 10, sc0),
        q6_h2_unpack(lo1.y >> 12, hi1 >> 10, sc1),
        xv1.z, xv1.w);
}

// Batched Q6Block1024 Blackwell FP16 TC GEMV (large rows: 64 rows/block, ZERO smem, ZERO __syncthreads(), ZERO sector amplification!).
__global__ void __launch_bounds__(128)
gemv_q6_tc_batch8_large_kernel(const uint8_t* __restrict__ blocks,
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

    const uint32_t row_base = (blockIdx.x * 4u + warp) * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

    const uint32_t nblk = cols >> 10;
    const auto* blk_r0 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r0_s) * nblk * 800ull);
    const auto* blk_r1 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r1_s) * nblk * 800ull);

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t blk = 0; blk < nblk; ++blk) {
        const Q6Block1024Pod* bp0 = blk_r0 + blk;
        const Q6Block1024Pod* bp1 = blk_r1 + blk;
        // 4 lanes c=0..3 load 4 x 8B = 32B (EXACT 1 GDDR7 sector!) for all 32 group scales!
        const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
        const uint2 gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];

        for (uint32_t p = 0; p < 8u; ++p) {
            const uint32_t src_lane = (g << 2) | (p >> 1);
            const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
            const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
            // Issue ALL 3 sector loads (hi_pair + lo_even + lo_odd) up front to hide GDDR7 latency!
            const uint2 hi0_ab = bp0->hi_pair[p * 4u + c];
            const uint2 hi1_ab = bp1->hi_pair[p * 4u + c];
            const uint2 lo0_a = bp0->lo[p * 8u + c];
            const uint2 lo1_a = bp1->lo[p * 8u + c];
            const uint2 lo0_b = bp0->lo[p * 8u + 4u + c];
            const uint2 lo1_b = bp1->lo[p * 8u + 4u + c];

            // Even K=64 sub-tile: direct L1 float4 -> clamped half2 -> TC MMA (ZERO smem, ZERO barrier!)
            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u, xv0, xv1);
                const uint32_t sh = (c >> 1) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_chunk16(d, lo0_a, hi0_ab.x, sc0, lo1_a, hi1_ab.x, sc1, xv0, xv1);
            }
            // Odd K=64 sub-tile
            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u, xv0, xv1);
                const uint32_t sh = (2u + (c >> 1)) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_chunk16(d, lo0_b, hi0_ab.y, sc0, lo1_b, hi1_ab.y, sc1, xv0, xv1);
            }
        }
    }

    const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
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

// Batched Q6Block1024 Blackwell FP16 TC GEMV (Split-K 4-warp: 16 rows/block, ZERO sector amplification & ZERO __syncthreads() in K-loop!).
// Supports optional pre-converted FP16 `x_f16` (UseXF16), L1::no_allocate.L2::evict_first weight streaming (StreamHints),
// and PDL v2 weight-preload-before-wait + coherent activation loads + early epilogue trigger (PdlV2).
// Shared peeled-preload Q6_32 TC tile body (16 rows/CTA, batch <= 8):
// Peeling blk=0, p=warp before the loop keeps PDL weight-preload registers out of the main loop
// so ptxas stays <= 64-72 regs/thread (6-8 CTAs/SM) with 0 stack spills!
template <bool UseXF16, bool StreamHints, bool PdlV2>
__device__ __forceinline__ void gemv_q6_tc_batch8_tile_body(const uint8_t* __restrict__ blocks,
                                                            const float* __restrict__ r_scales,
                                                            const float* __restrict__ x,
                                                            const uint16_t* __restrict__ x_f16,
                                                            float* __restrict__ y,
                                                            uint32_t row0,
                                                            uint32_t batch,
                                                            uint32_t rows,
                                                            uint32_t cols,
                                                            uint64_t pol) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

    const uint32_t nblk = cols >> 10;
    const auto* blk_r0 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r0_s) * nblk * 800ull);
    const auto* blk_r1 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r1_s) * nblk * 800ull);

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    auto load_x16 = [&](size_t x_off, uint4& xv0, uint4& xv1) {
        if constexpr (UseXF16) {
            if constexpr (PdlV2) {
                xv0 = ld_coherent_u4(x_f16 + x_off);
                xv1 = ld_coherent_u4(x_f16 + x_off + 8u);
            } else {
                const uint4* xp = reinterpret_cast<const uint4*>(x_f16 + x_off);
                xv0 = xp[0];
                xv1 = xp[1];
            }
        } else {
            if constexpr (PdlV2) {
                load_x_f16_16_clamped_coherent(x + x_off, xv0, xv1);
            } else {
                load_x_f16_16_clamped(x + x_off, xv0, xv1);
            }
        }
    };

    uint32_t blk_start = 0u;
    if constexpr (PdlV2) {
        if (nblk > 0u) {
            // Issue first K=64 constant-weight loads BEFORE griddepcontrol.wait to hide GDDR7 latency!
            const uint2 gs0_0 = ld_w_u2<StreamHints>(reinterpret_cast<const uint2*>(blk_r0->gs) + c, pol);
            const uint2 gs1_0 = ld_w_u2<StreamHints>(reinterpret_cast<const uint2*>(blk_r1->gs) + c, pol);
            const uint2 hi0_0 = ld_w_u2<StreamHints>(blk_r0->hi_pair + warp * 4u + c, pol);
            const uint2 hi1_0 = ld_w_u2<StreamHints>(blk_r1->hi_pair + warp * 4u + c, pol);
            const uint2 lo0_a0 = ld_w_u2<StreamHints>(blk_r0->lo + warp * 8u + c, pol);
            const uint2 lo1_a0 = ld_w_u2<StreamHints>(blk_r1->lo + warp * 8u + c, pol);

            ::extensa::pdl_wait();

            // Immediately consume preloaded K=0..63 sub-tile (frees 12 regs before the main loop!).
            const uint32_t src_lane0 = (g << 2) | (warp >> 1);
            const uint32_t gs0_p0 = __shfl_sync(0xffffffffu, (warp & 1u) ? gs0_0.y : gs0_0.x, src_lane0);
            const uint32_t gs1_p0 = __shfl_sync(0xffffffffu, (warp & 1u) ? gs1_0.y : gs1_0.x, src_lane0);
            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x16(static_cast<size_t>(g) * cols + warp * 128u + c * 16u, xv0, xv1);
                const uint32_t sh = (c >> 1) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p0 >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p0 >> sh) & 0xFFu))));
                mma_q6_chunk16(d, lo0_a0, hi0_0.x, sc0, lo1_a0, hi1_0.x, sc1, xv0, xv1);
            }
            {
                const uint2 lo0_b0 = ld_w_u2<StreamHints>(blk_r0->lo + warp * 8u + 4u + c, pol);
                const uint2 lo1_b0 = ld_w_u2<StreamHints>(blk_r1->lo + warp * 8u + 4u + c, pol);
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x16(static_cast<size_t>(g) * cols + warp * 128u + 64u + c * 16u, xv0, xv1);
                const uint32_t sh = (2u + (c >> 1)) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p0 >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p0 >> sh) & 0xFFu))));
                mma_q6_chunk16(d, lo0_b0, hi0_0.y, sc0, lo1_b0, hi1_0.y, sc1, xv0, xv1);
            }
            // Second pair of blk 0: p = warp + 4
            {
                const uint32_t p = warp + 4u;
                const uint32_t src_lane = (g << 2) | (p >> 1);
                const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_0.y : gs0_0.x, src_lane);
                const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_0.y : gs1_0.x, src_lane);
                const uint2 hi0_ab = ld_w_u2<StreamHints>(blk_r0->hi_pair + p * 4u + c, pol);
                const uint2 hi1_ab = ld_w_u2<StreamHints>(blk_r1->hi_pair + p * 4u + c, pol);
                {
                    const uint2 lo0_a = ld_w_u2<StreamHints>(blk_r0->lo + p * 8u + c, pol);
                    const uint2 lo1_a = ld_w_u2<StreamHints>(blk_r1->lo + p * 8u + c, pol);
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) load_x16(static_cast<size_t>(g) * cols + p * 128u + c * 16u, xv0, xv1);
                    const uint32_t sh = (c >> 1) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_chunk16(d, lo0_a, hi0_ab.x, sc0, lo1_a, hi1_ab.x, sc1, xv0, xv1);
                }
                {
                    const uint2 lo0_b = ld_w_u2<StreamHints>(blk_r0->lo + p * 8u + 4u + c, pol);
                    const uint2 lo1_b = ld_w_u2<StreamHints>(blk_r1->lo + p * 8u + 4u + c, pol);
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) load_x16(static_cast<size_t>(g) * cols + p * 128u + 64u + c * 16u, xv0, xv1);
                    const uint32_t sh = (2u + (c >> 1)) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_chunk16(d, lo0_b, hi0_ab.y, sc0, lo1_b, hi1_ab.y, sc1, xv0, xv1);
                }
            }
            blk_start = 1u;
        } else {
            ::extensa::pdl_wait();
        }
    } else {
        ::extensa::pdl_wait();
    }

    for (uint32_t blk = blk_start; blk < nblk; ++blk) {
        const Q6Block1024Pod* bp0 = blk_r0 + blk;
        const Q6Block1024Pod* bp1 = blk_r1 + blk;
        const uint2 gs0_lane = ld_w_u2<StreamHints>(reinterpret_cast<const uint2*>(bp0->gs) + c, pol);
        const uint2 gs1_lane = ld_w_u2<StreamHints>(reinterpret_cast<const uint2*>(bp1->gs) + c, pol);

        for (uint32_t p = warp; p < 8u; p += 4u) {
            const uint32_t src_lane = (g << 2) | (p >> 1);
            const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
            const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
            const uint2 hi0_ab = ld_w_u2<StreamHints>(bp0->hi_pair + p * 4u + c, pol);
            const uint2 hi1_ab = ld_w_u2<StreamHints>(bp1->hi_pair + p * 4u + c, pol);
            {
                const uint2 lo0_a = ld_w_u2<StreamHints>(bp0->lo + p * 8u + c, pol);
                const uint2 lo1_a = ld_w_u2<StreamHints>(bp1->lo + p * 8u + c, pol);
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x16(static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u, xv0, xv1);
                const uint32_t sh = (c >> 1) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_chunk16(d, lo0_a, hi0_ab.x, sc0, lo1_a, hi1_ab.x, sc1, xv0, xv1);
            }
            {
                const uint2 lo0_b = ld_w_u2<StreamHints>(bp0->lo + p * 8u + 4u + c, pol);
                const uint2 lo1_b = ld_w_u2<StreamHints>(bp1->lo + p * 8u + 4u + c, pol);
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x16(static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u, xv0, xv1);
                const uint32_t sh = (2u + (c >> 1)) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_chunk16(d, lo0_b, hi0_ab.y, sc0, lo1_b, hi1_ab.y, sc1, xv0, xv1);
            }
        }
    }

    if constexpr (PdlV2) {
        ::extensa::pdl_trigger();
    }

    __shared__ float s_red[4][16][8];
    const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    s_red[warp][g + 8u][col0] = d[2];
    s_red[warp][g + 8u][col1] = d[3];
    __syncthreads();

    if (warp == 0u) {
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
    if constexpr (!PdlV2) {
        ::extensa::pdl_trigger();
    }
}

template <bool UseXF16, bool StreamHints, bool PdlV2>
__global__ void __launch_bounds__(128, 6)
gemv_q6_tc_batch8_small_kernel(const uint8_t* __restrict__ blocks,
                               const float* __restrict__ r_scales,
                               const float* __restrict__ x,
                               const uint16_t* __restrict__ x_f16,
                               float* __restrict__ y,
                               uint32_t batch,
                               uint32_t rows,
                               uint32_t cols) {
    const uint64_t pol = stream_evict_policy<StreamHints>();
    gemv_q6_tc_batch8_tile_body<UseXF16, StreamHints, PdlV2>(
        blocks, r_scales, x, x_f16, y, blockIdx.x * 16u, batch, rows, cols, pol);
}

// =============================================================================
// Fused Multi-Projection GDN & QSA Decode Input GEMVs (-90 launches/round!)
// =============================================================================
// GDN: fuses gdn_qkv (Q6) + gdn_z (Q6) + gdn_in_a/b (BF16 tail CTAs, 4 rows/CTA = 1 warp/row, 0 barriers!)
template <bool UseXF16, bool StreamHints, bool PdlV2>
__global__ void __launch_bounds__(128, 6)
gemv_q6_gdn_inputs_fused_kernel(const uint8_t* __restrict__ qkv_blocks,
                                const float* __restrict__ qkv_scales,
                                uint32_t qkv_rows,
                                uint32_t qkv_ctas,
                                const uint8_t* __restrict__ z_blocks,
                                const float* __restrict__ z_scales,
                                uint32_t z_rows,
                                uint32_t z_ctas,
                                const uint16_t* __restrict__ w_in_a,
                                const uint16_t* __restrict__ w_in_b,
                                uint32_t ab_rows,
                                uint32_t a_ctas,
                                const float* __restrict__ x,
                                const uint16_t* __restrict__ x_f16,
                                float* __restrict__ y_qkv,
                                float* __restrict__ y_z,
                                float* __restrict__ y_a,
                                float* __restrict__ y_b,
                                uint32_t batch,
                                uint32_t cols) {
    const uint64_t pol = stream_evict_policy<StreamHints>();
    const uint32_t q6_total_ctas = qkv_ctas + z_ctas;

    // Tail CTAs compute BF16 gdn_in_a and gdn_in_b (4 rows/CTA, 1 warp/row, ZERO barriers!).
    if (blockIdx.x >= q6_total_ctas) {
        const uint32_t tid = threadIdx.x;
        const uint32_t warp = tid >> 5;
        const uint32_t lane = tid & 31u;
        const uint32_t ab_cta = blockIdx.x - q6_total_ctas;
        const bool is_b = (ab_cta >= a_ctas);
        const uint32_t local_cta = is_b ? (ab_cta - a_ctas) : ab_cta;
        const uint32_t row = local_cta * 4u + warp;
        const uint16_t* w_bf16 = is_b ? w_in_b : w_in_a;
        float* y_out = is_b ? y_b : y_a;
        const uint32_t nvec = cols >> 3;
        const uint32_t x_stride4 = cols >> 2;
        const bool row_ok = (row < ab_rows);
        const uint32_t row_s = row_ok ? row : (ab_rows - 1u);
        const uint4* w_vec = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(row_s) * cols);

        uint4 pre_wb = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (PdlV2) {
            if (row_ok && lane < nvec) {
                pre_wb = ld_w_u4<StreamHints>(w_vec + lane, pol);
            }
        }
        ::extensa::pdl_wait();
        if (!row_ok) {
            ::extensa::pdl_trigger();
            return;
        }
        const float4* x_base4 = reinterpret_cast<const float4*>(x);

        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (uint32_t v = lane; v < nvec; v += 32u) {
            const uint4 wb = (PdlV2 && v == lane) ? pre_wb : ld_w_u4<StreamHints>(w_vec + v, pol);
            const float2 a0 = bf16x2_to_f32x2(wb.x);
            const float2 a1 = bf16x2_to_f32x2(wb.y);
            const float2 a2 = bf16x2_to_f32x2(wb.z);
            const float2 a3 = bf16x2_to_f32x2(wb.w);
            const uint32_t xoff = v * 2u;
#pragma unroll
            for (uint32_t b = 0u; b < 8u; ++b) {
                if (b < batch) {
                    const float* xp = reinterpret_cast<const float*>(x_base4 + static_cast<size_t>(b) * x_stride4 + xoff);
                    const float4 x0 = PdlV2 ? ld_coherent_f4(xp) : *reinterpret_cast<const float4*>(xp);
                    const float4 x1 = PdlV2 ? ld_coherent_f4(xp + 4u) : *reinterpret_cast<const float4*>(xp + 4u);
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
        }
        ::extensa::pdl_trigger();
#pragma unroll
        for (uint32_t b = 0u; b < 8u; ++b) {
            if (b < batch) {
                const float tot = warp_sum(acc[b]);
                if (lane == 0u) y_out[static_cast<size_t>(b) * ab_rows + row] = tot;
            }
        }
        return;
    }

    const bool is_z = (blockIdx.x >= qkv_ctas);
    gemv_q6_tc_batch8_tile_body<UseXF16, StreamHints, PdlV2>(
        is_z ? z_blocks : qkv_blocks,
        is_z ? z_scales : qkv_scales,
        x, x_f16,
        is_z ? y_z : y_qkv,
        (is_z ? (blockIdx.x - qkv_ctas) : blockIdx.x) * 16u,
        batch,
        is_z ? z_rows : qkv_rows,
        cols, pol);
}

// QSA: fuses qsa_q + qsa_k + qsa_v + idx_qk (all Q6_32) into 1 launch (-30 launches/round, eliminates 32/40-CTA tail waves!).
template <bool UseXF16, bool StreamHints, bool PdlV2>
__global__ void __launch_bounds__(128, 6)
gemv_q6_qsa_inputs_fused_kernel(const uint8_t* __restrict__ q_blocks,
                                const float* __restrict__ q_scales,
                                uint32_t q_rows,
                                uint32_t c_q,
                                const uint8_t* __restrict__ k_blocks,
                                const float* __restrict__ k_scales,
                                uint32_t k_rows,
                                uint32_t c_qk,
                                const uint8_t* __restrict__ v_blocks,
                                const float* __restrict__ v_scales,
                                uint32_t v_rows,
                                uint32_t c_qkv,
                                const uint8_t* __restrict__ idx_blocks,
                                const float* __restrict__ idx_scales,
                                uint32_t idx_rows,
                                const float* __restrict__ x,
                                const uint16_t* __restrict__ x_f16,
                                float* __restrict__ y_q,
                                float* __restrict__ y_k,
                                float* __restrict__ y_v,
                                float* __restrict__ y_idx,
                                uint32_t batch,
                                uint32_t cols) {
    const uint64_t pol = stream_evict_policy<StreamHints>();
    const uint8_t* blocks;
    const float* r_scales;
    float* y;
    uint32_t rows;
    uint32_t row0;
    if (blockIdx.x < c_q) {
        blocks = q_blocks; r_scales = q_scales; y = y_q; rows = q_rows; row0 = blockIdx.x * 16u;
    } else if (blockIdx.x < c_qk) {
        blocks = k_blocks; r_scales = k_scales; y = y_k; rows = k_rows; row0 = (blockIdx.x - c_q) * 16u;
    } else if (blockIdx.x < c_qkv) {
        blocks = v_blocks; r_scales = v_scales; y = y_v; rows = v_rows; row0 = (blockIdx.x - c_qk) * 16u;
    } else {
        blocks = idx_blocks; r_scales = idx_scales; y = y_idx; rows = idx_rows; row0 = (blockIdx.x - c_qkv) * 16u;
    }
    gemv_q6_tc_batch8_tile_body<UseXF16, StreamHints, PdlV2>(
        blocks, r_scales, x, x_f16, y, row0, batch, rows, cols, pol);
}

// CUDA-Graph-safe indirect-row Q6Block1024 Blackwell FP16 TC GEMV (16 gathered rows/block, 4-warp Split-K).
// Reads *n_rows_dev at runtime so the grid is fixed to ceil(max_rows / 16) and unused tail blocks exit immediately.
__global__ void __launch_bounds__(128)
gemv_q6_tc_batch8_gather_kernel(const uint8_t* __restrict__ blocks,
                                const float* __restrict__ r_scales,
                                const int32_t* __restrict__ row_ids,
                                const uint32_t* __restrict__ n_rows_dev,
                                const float* __restrict__ x,
                                float* __restrict__ y,
                                uint32_t batch,
                                uint32_t max_rows,
                                uint32_t total_rows,
                                uint32_t cols) {
    ::extensa::pdl_wait();
    const uint32_t n_rows = min(max_rows, *n_rows_dev);
    const uint32_t row0 = blockIdx.x * 16u;
    if (row0 >= n_rows) {
        ::extensa::pdl_trigger();
        return;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < n_rows);
    const bool r1_ok = (r1 < n_rows);
    const int32_t id0 = r0_ok ? row_ids[r0] : 0;
    const int32_t id1 = r1_ok ? row_ids[r1] : 0;
    const uint32_t r0_s = (id0 >= 0 && static_cast<uint32_t>(id0) < total_rows) ? static_cast<uint32_t>(id0) : 0u;
    const uint32_t r1_s = (id1 >= 0 && static_cast<uint32_t>(id1) < total_rows) ? static_cast<uint32_t>(id1) : 0u;

    const uint32_t nblk = cols >> 10;
    const auto* blk_r0 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r0_s) * nblk * 800ull);
    const auto* blk_r1 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r1_s) * nblk * 800ull);

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t blk = 0; blk < nblk; ++blk) {
        const Q6Block1024Pod* bp0 = blk_r0 + blk;
        const Q6Block1024Pod* bp1 = blk_r1 + blk;
        const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
        const uint2 gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];

        for (uint32_t p = warp; p < 8u; p += 4u) {
            const uint32_t src_lane = (g << 2) | (p >> 1);
            const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
            const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
            const uint2 hi0_ab = bp0->hi_pair[p * 4u + c];
            const uint2 hi1_ab = bp1->hi_pair[p * 4u + c];
            const uint2 lo0_a = bp0->lo[p * 8u + c];
            const uint2 lo1_a = bp1->lo[p * 8u + c];
            const uint2 lo0_b = bp0->lo[p * 8u + 4u + c];
            const uint2 lo1_b = bp1->lo[p * 8u + 4u + c];

            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u, xv0, xv1);
                const uint32_t sh = (c >> 1) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_chunk16(d, lo0_a, hi0_ab.x, sc0, lo1_a, hi1_ab.x, sc1, xv0, xv1);
            }
            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u, xv0, xv1);
                const uint32_t sh = (2u + (c >> 1)) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_chunk16(d, lo0_b, hi0_ab.y, sc0, lo1_b, hi1_ab.y, sc1, xv0, xv1);
            }
        }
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
            const float sc0 = r_scales[r0_s];
            if (col0 < batch)
                y[static_cast<size_t>(col0) * max_rows + r0] =
                    (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0;
            if (col1 < batch)
                y[static_cast<size_t>(col1) * max_rows + r0] =
                    (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0;
        }
        if (r1_ok) {
            const float sc1 = r_scales[r1_s];
            if (col0 < batch)
                y[static_cast<size_t>(col0) * max_rows + r1] =
                    (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1;
            if (col1 < batch)
                y[static_cast<size_t>(col1) * max_rows + r1] =
                    (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1;
        }
    }
    ::extensa::pdl_trigger();
}

// Zero-loop 16-rows/CTA 4-warp Split-K fused Q6_32 lm_head + exact argmax:
// Identical inner loop & occupancy to gemv_q6_tc_batch8_small_kernel, except warp 0 reduces its 16 rows
// via 3 warp shuffles and writes 1 uint64_t order key per batch column (16x less DRAM traffic than FP32 logits!).
__global__ void __launch_bounds__(128)
gemv_q6_lmhead_argmax_tile16_kernel(const uint8_t* __restrict__ blocks,
                                    const float* __restrict__ r_scales,
                                    const float* __restrict__ x,
                                    uint64_t* __restrict__ cta_best,
                                    uint32_t batch,
                                    uint32_t rows,
                                    uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;

    const uint32_t row0 = blockIdx.x * 16u;
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

    const uint32_t nblk = cols >> 10;
    const auto* blk_r0 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r0_s) * nblk * 800ull);
    const auto* blk_r1 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r1_s) * nblk * 800ull);

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t blk = 0; blk < nblk; ++blk) {
        const Q6Block1024Pod* bp0 = blk_r0 + blk;
        const Q6Block1024Pod* bp1 = blk_r1 + blk;
        const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
        const uint2 gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];

        for (uint32_t p = warp; p < 8u; p += 4u) {
            const uint32_t src_lane = (g << 2) | (p >> 1);
            const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
            const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
            const uint2 hi0_ab = bp0->hi_pair[p * 4u + c];
            const uint2 hi1_ab = bp1->hi_pair[p * 4u + c];
            const uint2 lo0_a = bp0->lo[p * 8u + c];
            const uint2 lo1_a = bp1->lo[p * 8u + c];
            const uint2 lo0_b = bp0->lo[p * 8u + 4u + c];
            const uint2 lo1_b = bp1->lo[p * 8u + 4u + c];

            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u, xv0, xv1);
                const uint32_t sh = (c >> 1) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_chunk16(d, lo0_a, hi0_ab.x, sc0, lo1_a, hi1_ab.x, sc1, xv0, xv1);
            }
            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u, xv0, xv1);
                const uint32_t sh = (2u + (c >> 1)) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_chunk16(d, lo0_b, hi0_ab.y, sc0, lo1_b, hi1_ab.y, sc1, xv0, xv1);
            }
        }
    }

    __shared__ float s_red[4][16][8];
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    s_red[warp][g + 8u][col0] = d[2];
    s_red[warp][g + 8u][col1] = d[3];
    __syncthreads();

    if (warp == 0u) {
        uint64_t best0 = 0ull;
        uint64_t best1 = 0ull;
        if (r0_ok) {
            const float sc0 = r_scales[r0];
            if (col0 < batch) {
                best0 = q6_lmhead_order_key(
                    (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0, r0);
            }
            if (col1 < batch) {
                best1 = q6_lmhead_order_key(
                    (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0, r0);
            }
        }
        if (r1_ok) {
            const float sc1 = r_scales[r1];
            if (col0 < batch) {
                const uint64_t k = q6_lmhead_order_key(
                    (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1, r1);
                if (k > best0) best0 = k;
            }
            if (col1 < batch) {
                const uint64_t k = q6_lmhead_order_key(
                    (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1, r1);
                if (k > best1) best1 = k;
            }
        }
#pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            const uint64_t o0 = __shfl_xor_sync(0xffffffffu, best0, off, 32);
            const uint64_t o1 = __shfl_xor_sync(0xffffffffu, best1, off, 32);
            if (o0 > best0) best0 = o0;
            if (o1 > best1) best1 = o1;
        }
        if (g == 0u) {
            if (col0 < batch) cta_best[static_cast<size_t>(col0) * gridDim.x + blockIdx.x] = best0;
            if (col1 < batch) cta_best[static_cast<size_t>(col1) * gridDim.x + blockIdx.x] = best1;
        }
    }
}

__global__ void __launch_bounds__(256)
gemv_q6_lmhead_argmax_finalize_kernel(const uint64_t* __restrict__ cta_best,
                                      uint32_t num_ctas,
                                      int32_t* __restrict__ out_ids) {
    ::extensa::pdl_wait();
    const uint64_t* cta_best_c = pdl_coherent(cta_best);
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint64_t* row = cta_best_c + static_cast<size_t>(b) * num_ctas;
    uint64_t best = 0ull;
    for (uint32_t i = tid; i < num_ctas; i += 256u) {
        const uint64_t k = row[i];
        if (k > best) best = k;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t o = __shfl_xor_sync(0xffffffffu, best, off, 32);
        if (o > best) best = o;
    }
    __shared__ uint64_t s_w[8];
    if ((tid & 31u) == 0u) s_w[tid >> 5] = best;
    __syncthreads();
    if (tid < 32u) {
        uint64_t wb = (tid < 8u) ? s_w[tid] : 0ull;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const uint64_t o = __shfl_xor_sync(0xffffffffu, wb, off, 32);
            if (o > wb) wb = o;
        }
        if (tid == 0u) out_ids[b] = q6_lmhead_key_to_id(wb);
    }
    ::extensa::pdl_trigger();
}

// Persistent 104-CTA 4-warp Split-K fused Q6_32 lm_head + exact top-K (1 <= batch <= 8, 1 <= top_k <= 64):
// Exact 16-rows/CTA 4-warp Split-K DRAM burst pattern + ballot-filtered warp-0-only candidate collection (8 KB smem)!
template <bool StreamHints, bool PdlV2>
__global__ void __launch_bounds__(128, 4)
gemv_q6_lmhead_topk_persistent_kernel(const uint8_t* __restrict__ blocks,
                                      const float* __restrict__ r_scales,
                                      const uint16_t* __restrict__ x_f16,
                                      uint64_t* __restrict__ cta_topk,
                                      uint32_t batch,
                                      uint32_t top_k,
                                      uint32_t rows,
                                      uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    const uint32_t nblk = cols >> 10;
    const uint32_t row_stride = gridDim.x * 16u;
    const uint64_t pol = stream_evict_policy<StreamHints>();

    __shared__ float s_red[4][16][8];
    __shared__ uint64_t s_cand[8][128];
    __shared__ uint32_t s_cnt[8];
    __shared__ uint64_t s_thresh[8];
    __shared__ uint32_t s_need_compact;

    if (tid < 8u) {
        s_cnt[tid] = 0u;
        s_thresh[tid] = 0ull;
    }
    if (tid == 0u) s_need_compact = 0u;
    if constexpr (PdlV2) ::extensa::pdl_wait();
    const uint16_t* xf16_coh = PdlV2 ? pdl_coherent(x_f16) : x_f16;
    __syncthreads();

    const uint32_t start_row = blockIdx.x * 16u;
    const uint32_t my_steps = (start_row < rows) ? ((rows - start_row + row_stride - 1u) / row_stride) : 0u;

    // Bitmask of the 8 lanes in warp 0 sharing the same `c` (lanes c, c+4, c+8, c+12, c+16, c+20, c+24, c+28)
    const uint32_t c_lane_mask = 0x11111111u << c;
    const uint32_t lower_lane_mask = (1u << lane) - 1u;

    for (uint32_t step = 0u; step < my_steps; ++step) {
        const uint32_t row0 = start_row + step * row_stride;
        const uint32_t r0 = row0 + g;
        const uint32_t r1 = row0 + g + 8u;
        const bool r0_ok = (r0 < rows);
        const bool r1_ok = (r1 < rows);
        const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
        const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

        const auto* blk_r0 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r0_s) * nblk * 800ull);
        const auto* blk_r1 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r1_s) * nblk * 800ull);

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t blk = 0; blk < nblk; ++blk) {
            const Q6Block1024Pod* bp0 = blk_r0 + blk;
            const Q6Block1024Pod* bp1 = blk_r1 + blk;
            const uint2 gs0_lane = ld_w_u2<StreamHints>(reinterpret_cast<const uint2*>(bp0->gs) + c, pol);
            const uint2 gs1_lane = ld_w_u2<StreamHints>(reinterpret_cast<const uint2*>(bp1->gs) + c, pol);

            for (uint32_t p = warp; p < 8u; p += 4u) {
                const uint32_t src_lane = (g << 2) | (p >> 1);
                const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
                const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
                const uint2 hi0_ab = ld_w_u2<StreamHints>(bp0->hi_pair + p * 4u + c, pol);
                const uint2 hi1_ab = ld_w_u2<StreamHints>(bp1->hi_pair + p * 4u + c, pol);
                const uint2 lo0_a = ld_w_u2<StreamHints>(bp0->lo + p * 8u + c, pol);
                const uint2 lo1_a = ld_w_u2<StreamHints>(bp1->lo + p * 8u + c, pol);
                const uint2 lo0_b = ld_w_u2<StreamHints>(bp0->lo + p * 8u + 4u + c, pol);
                const uint2 lo1_b = ld_w_u2<StreamHints>(bp1->lo + p * 8u + 4u + c, pol);

                {
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) {
                        const uint16_t* xp = xf16_coh + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u;
                        xv0 = PdlV2 ? ld_coherent_u4(xp) : reinterpret_cast<const uint4*>(xp)[0];
                        xv1 = PdlV2 ? ld_coherent_u4(xp + 8u) : reinterpret_cast<const uint4*>(xp)[1];
                    }
                    const uint32_t sh = (c >> 1) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_chunk16(d, lo0_a, hi0_ab.x, sc0, lo1_a, hi1_ab.x, sc1, xv0, xv1);
                }
                {
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) {
                        const uint16_t* xp = xf16_coh + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u;
                        xv0 = PdlV2 ? ld_coherent_u4(xp) : reinterpret_cast<const uint4*>(xp)[0];
                        xv1 = PdlV2 ? ld_coherent_u4(xp + 8u) : reinterpret_cast<const uint4*>(xp)[1];
                    }
                    const uint32_t sh = (2u + (c >> 1)) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_chunk16(d, lo0_b, hi0_ab.y, sc0, lo1_b, hi1_ab.y, sc1, xv0, xv1);
                }
            }
        }

        s_red[warp][g][col0] = d[0];
        s_red[warp][g][col1] = d[1];
        s_red[warp][g + 8u][col0] = d[2];
        s_red[warp][g + 8u][col1] = d[3];
        __syncthreads();

        if (warp == 0u) {
            const float sc0 = r0_ok ? r_scales[r0] : 0.0f;
            const float sc1 = r1_ok ? r_scales[r1] : 0.0f;
            const uint64_t th0 = (col0 < batch) ? s_thresh[col0] : ~0ull;
            const uint64_t th1 = (col1 < batch) ? s_thresh[col1] : ~0ull;

            uint64_t k00 = 0ull, k01 = 0ull, k10 = 0ull, k11 = 0ull;
            bool p00 = false, p01 = false, p10 = false, p11 = false;
            if (r0_ok) {
                if (col0 < batch) {
                    const float v = (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0;
                    k00 = q6_lmhead_order_key(v, r0);
                    p00 = (k00 > th0);
                }
                if (col1 < batch) {
                    const float v = (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0;
                    k01 = q6_lmhead_order_key(v, r0);
                    p01 = (k01 > th1);
                }
            }
            if (r1_ok) {
                if (col0 < batch) {
                    const float v = (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1;
                    k10 = q6_lmhead_order_key(v, r1);
                    p10 = (k10 > th0);
                }
                if (col1 < batch) {
                    const float v = (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1;
                    k11 = q6_lmhead_order_key(v, r1);
                    p11 = (k11 > th1);
                }
            }

            // Fast ballot-filtered append (zero atomics! zero writes when no row beats threshold!)
            const uint32_t m00 = __ballot_sync(0xffffffffu, p00) & c_lane_mask;
            const uint32_t m10 = __ballot_sync(0xffffffffu, p10) & c_lane_mask;
            const uint32_t m01 = __ballot_sync(0xffffffffu, p01) & c_lane_mask;
            const uint32_t m11 = __ballot_sync(0xffffffffu, p11) & c_lane_mask;
            if ((m00 | m10) && col0 < batch) {
                const uint32_t base = s_cnt[col0];
                const uint32_t n00 = __popc(m00);
                const uint32_t n10 = __popc(m10);
                if (p00) s_cand[col0][base + __popc(m00 & lower_lane_mask)] = k00;
                if (p10) s_cand[col0][base + n00 + __popc(m10 & lower_lane_mask)] = k10;
                if (g == 0u) {
                    const uint32_t nc = base + n00 + n10;
                    s_cnt[col0] = nc;
                    if (nc >= 112u) s_need_compact = 1u;
                }
            }
            if ((m01 | m11) && col1 < batch) {
                const uint32_t base = s_cnt[col1];
                const uint32_t n01 = __popc(m01);
                const uint32_t n11 = __popc(m11);
                if (p01) s_cand[col1][base + __popc(m01 & lower_lane_mask)] = k01;
                if (p11) s_cand[col1][base + n01 + __popc(m11 & lower_lane_mask)] = k11;
                if (g == 0u) {
                    const uint32_t nc = base + n01 + n11;
                    s_cnt[col1] = nc;
                    if (nc >= 112u) s_need_compact = 1u;
                }
            }
        }
        __syncthreads();

        // Compact only when any column reaches >= 112 (at most 16 added per step -> <= 128 guaranteed!)
        if (s_need_compact) {
            for (uint32_t b = 0u; b < batch; ++b) {
                const uint32_t cnt = s_cnt[b];
                if (cnt > top_k) {
                    if (tid >= cnt) s_cand[b][tid] = 0ull;
                    __syncthreads();
                    bitonic_sort_128_desc_128t(s_cand[b], tid);
                    if (tid == 0u) {
                        s_cnt[b] = top_k;
                        s_thresh[b] = s_cand[b][top_k - 1u];
                    }
                    __syncthreads();
                }
            }
            if (tid == 0u) s_need_compact = 0u;
            __syncthreads();
        }
    }

    for (uint32_t b = 0u; b < batch; ++b) {
        const uint32_t cnt = s_cnt[b];
        if (tid >= cnt) s_cand[b][tid] = 0ull;
        __syncthreads();
        bitonic_sort_128_desc_128t(s_cand[b], tid);
        if (tid < top_k) {
            cta_topk[(static_cast<size_t>(b) * gridDim.x + blockIdx.x) * top_k + tid] = s_cand[b][tid];
        }
        __syncthreads();
    }
    if constexpr (PdlV2) ::extensa::pdl_trigger();
}

__global__ void __launch_bounds__(256)
gemv_q6_lmhead_topk_finalize_kernel(const uint64_t* __restrict__ cta_topk,
                                    uint32_t num_ctas,
                                    uint32_t top_k,
                                    int32_t* __restrict__ out_ids,
                                    float* __restrict__ out_vals) {
    ::extensa::pdl_wait();
    const uint64_t* cta_topk_c = pdl_coherent(cta_topk);
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t total = num_ctas * top_k;
    const uint64_t* in = cta_topk_c + static_cast<size_t>(b) * total;

    __shared__ uint64_t s_buf[256];
    __shared__ uint32_t s_cnt;
    __shared__ uint64_t s_thresh;

    s_buf[tid] = (tid < total) ? ld_coherent_u64(&in[tid]) : 0ull;
    __syncthreads();
    if (tid < 128u) {
        // Inline 256-elem bitonic sort (all 256 threads must participate in __syncthreads!)
    }
    for (uint32_t k_len = 2u; k_len <= 256u; k_len <<= 1) {
        for (uint32_t j_step = k_len >> 1; j_step > 0u; j_step >>= 1) {
            if (tid < 128u) {
                const uint32_t lo = ((tid & ~(j_step - 1u)) << 1) | (tid & (j_step - 1u));
                const uint32_t hi = lo | j_step;
                const bool desc = ((lo & k_len) == 0u);
                const uint64_t a = s_buf[lo];
                const uint64_t bv = s_buf[hi];
                if (desc ? (a < bv) : (a > bv)) {
                    s_buf[lo] = bv;
                    s_buf[hi] = a;
                }
            }
            __syncthreads();
        }
    }
    if (tid == 0u) {
        const uint32_t nc = (total < top_k) ? total : top_k;
        s_cnt = nc;
        s_thresh = (nc >= top_k) ? s_buf[top_k - 1u] : 0ull;
    }
    __syncthreads();

    for (uint32_t base = 256u; base < total; base += 192u) {
        const uint64_t th = s_thresh;
        if (tid < 192u && (base + tid) < total) {
            const uint64_t k = ld_coherent_u64(&in[base + tid]);
            if (k > th) {
                s_buf[atomicAdd(&s_cnt, 1u)] = k;
            }
        }
        __syncthreads();
        const uint32_t cnt = s_cnt;
        if (cnt > top_k) {
            if (tid >= cnt) s_buf[tid] = 0ull;
            __syncthreads();
            for (uint32_t k_len = 2u; k_len <= 256u; k_len <<= 1) {
                for (uint32_t j_step = k_len >> 1; j_step > 0u; j_step >>= 1) {
                    if (tid < 128u) {
                        const uint32_t lo = ((tid & ~(j_step - 1u)) << 1) | (tid & (j_step - 1u));
                        const uint32_t hi = lo | j_step;
                        const bool desc = ((lo & k_len) == 0u);
                        const uint64_t a = s_buf[lo];
                        const uint64_t bv = s_buf[hi];
                        if (desc ? (a < bv) : (a > bv)) {
                            s_buf[lo] = bv;
                            s_buf[hi] = a;
                        }
                    }
                    __syncthreads();
                }
            }
            if (tid == 0u) {
                s_cnt = top_k;
                s_thresh = s_buf[top_k - 1u];
            }
            __syncthreads();
        }
    }

    if (tid < top_k) {
        const uint64_t k = s_buf[tid];
        out_ids[static_cast<size_t>(b) * top_k + tid] = q6_lmhead_key_to_id(k);
        out_vals[static_cast<size_t>(b) * top_k + tid] = q6_lmhead_key_to_f32(k);
    }
    ::extensa::pdl_trigger();
}


// =============================================================================
// Fused 4-way Split-K Q6_32 hc.down + 52-CTA QMMA.SF / 64-CTA FP16-TC hc.up
// =============================================================================
template <bool StreamHints, bool PdlV2, uint32_t SplitK = 4u>
__global__ void __launch_bounds__(128)
hc_down_splitk_q6_tc_kernel(const uint8_t* __restrict__ blocks,
                            const float* __restrict__ r_scales,
                            const float* __restrict__ xn,
                            float* __restrict__ partial,
                            uint32_t batch,
                            const uint16_t* __restrict__ block_inject_bf16,
                            float* __restrict__ inject_out) {
    constexpr uint32_t kRows = 256u;
    constexpr uint32_t kCols = 8192u;
    constexpr uint32_t kNblk = 8u;  // 8192 / 1024
    constexpr uint32_t kBlksPerSlice = kNblk / SplitK;
    constexpr uint32_t kQ6Ctas = 16u * SplitK;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint64_t pol = stream_evict_policy<StreamHints>();

    // Fused tail blocks kQ6Ctas..kQ6Ctas+3 compute block_inject [4, 8192] BF16 dot xn [B, 8192]
    if (blockIdx.x >= kQ6Ctas) {
        const uint32_t r = blockIdx.x - kQ6Ctas;
        const uint16_t* wr = block_inject_bf16 + static_cast<size_t>(r) * kCols;
        uint2 pre_wb = make_uint2(0u, 0u);
        if constexpr (PdlV2) {
            pre_wb = ld_w_u2<StreamHints>(wr + tid * 4u, pol);
            ::extensa::pdl_wait();
        }
        const float* xn_coh = PdlV2 ? pdl_coherent(xn) : xn;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (uint32_t k = tid * 4u; k < kCols; k += 128u * 4u) {
            const uint2 wb = (PdlV2 && k == tid * 4u) ? pre_wb : ld_w_u2<StreamHints>(wr + k, pol);
            const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.x));
            const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.y));
#pragma unroll
            for (uint32_t b = 0; b < 8u; ++b) {
                if (b < batch) {
                    const float* xp = xn_coh + static_cast<size_t>(b) * kCols + k;
                    const float4 xv = PdlV2 ? ld_coherent_f4(xp) : *reinterpret_cast<const float4*>(xp);
                    acc[b] = fmaf(w01.x, xv.x, fmaf(w01.y, xv.y, fmaf(w23.x, xv.z, fmaf(w23.y, xv.w, acc[b]))));
                }
            }
        }
        if constexpr (PdlV2) ::extensa::pdl_trigger();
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
    const uint32_t sk = blockIdx.x >> 4;  // 0..3 (each slice = 2 Q6Block1024 blocks = 2048 cols!)
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;

    const auto* blk_r0 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r0) * kNblk * 800ull);
    const auto* blk_r1 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r1) * kNblk * 800ull);

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t blk0 = sk * kBlksPerSlice;

    uint2 pre_gs0 = make_uint2(0u, 0u), pre_gs1 = make_uint2(0u, 0u);
    uint2 pre_hi0 = make_uint2(0u, 0u), pre_hi1 = make_uint2(0u, 0u);
    uint2 pre_lo0a = make_uint2(0u, 0u), pre_lo1a = make_uint2(0u, 0u);
    uint2 pre_lo0b = make_uint2(0u, 0u), pre_lo1b = make_uint2(0u, 0u);
    if constexpr (PdlV2) {
        const Q6Block1024Pod* bp0 = blk_r0 + blk0;
        const Q6Block1024Pod* bp1 = blk_r1 + blk0;
        pre_gs0 = ld_w_u2<StreamHints>(reinterpret_cast<const uint2*>(bp0->gs) + c, pol);
        pre_gs1 = ld_w_u2<StreamHints>(reinterpret_cast<const uint2*>(bp1->gs) + c, pol);
        pre_hi0 = ld_w_u2<StreamHints>(bp0->hi_pair + warp * 4u + c, pol);
        pre_hi1 = ld_w_u2<StreamHints>(bp1->hi_pair + warp * 4u + c, pol);
        pre_lo0a = ld_w_u2<StreamHints>(bp0->lo + warp * 8u + c, pol);
        pre_lo1a = ld_w_u2<StreamHints>(bp1->lo + warp * 8u + c, pol);
        pre_lo0b = ld_w_u2<StreamHints>(bp0->lo + warp * 8u + 4u + c, pol);
        pre_lo1b = ld_w_u2<StreamHints>(bp1->lo + warp * 8u + 4u + c, pol);
        ::extensa::pdl_wait();
    }
    const float* xn_coh = PdlV2 ? pdl_coherent(xn) : xn;

#pragma unroll
    for (uint32_t bi = 0; bi < kBlksPerSlice; ++bi) {
        const uint32_t blk = blk0 + bi;
        const Q6Block1024Pod* bp0 = blk_r0 + blk;
        const Q6Block1024Pod* bp1 = blk_r1 + blk;
        const uint2 gs0_lane = (PdlV2 && bi == 0u) ? pre_gs0 : ld_w_u2<StreamHints>(reinterpret_cast<const uint2*>(bp0->gs) + c, pol);
        const uint2 gs1_lane = (PdlV2 && bi == 0u) ? pre_gs1 : ld_w_u2<StreamHints>(reinterpret_cast<const uint2*>(bp1->gs) + c, pol);

        for (uint32_t p = warp; p < 8u; p += 4u) {
            const uint32_t src_lane = (g << 2) | (p >> 1);
            const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
            const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
            const bool use_pre = (PdlV2 && bi == 0u && p == warp);
            const uint2 hi0_ab = use_pre ? pre_hi0 : ld_w_u2<StreamHints>(bp0->hi_pair + p * 4u + c, pol);
            const uint2 hi1_ab = use_pre ? pre_hi1 : ld_w_u2<StreamHints>(bp1->hi_pair + p * 4u + c, pol);
            const uint2 lo0_a = use_pre ? pre_lo0a : ld_w_u2<StreamHints>(bp0->lo + p * 8u + c, pol);
            const uint2 lo1_a = use_pre ? pre_lo1a : ld_w_u2<StreamHints>(bp1->lo + p * 8u + c, pol);
            const uint2 lo0_b = use_pre ? pre_lo0b : ld_w_u2<StreamHints>(bp0->lo + p * 8u + 4u + c, pol);
            const uint2 lo1_b = use_pre ? pre_lo1b : ld_w_u2<StreamHints>(bp1->lo + p * 8u + 4u + c, pol);

            // Even K=64 sub-tile: zero-smem direct L1 float4 -> clamped half2 -> TC MMA
            {
                const uint32_t k0 = blk * 1024u + p * 128u;
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) {
                    if constexpr (PdlV2) {
                        load_x_f16_16_clamped_coherent(xn_coh + static_cast<size_t>(g) * kCols + k0 + c * 16u, xv0, xv1);
                    } else {
                        load_x_f16_16_clamped(xn_coh + static_cast<size_t>(g) * kCols + k0 + c * 16u, xv0, xv1);
                    }
                }
                const uint32_t sh = (c >> 1) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_chunk16(d, lo0_a, hi0_ab.x, sc0, lo1_a, hi1_ab.x, sc1, xv0, xv1);
            }
            // Odd K=64 sub-tile
            {
                const uint32_t k0 = blk * 1024u + p * 128u + 64u;
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) {
                    if constexpr (PdlV2) {
                        load_x_f16_16_clamped_coherent(xn_coh + static_cast<size_t>(g) * kCols + k0 + c * 16u, xv0, xv1);
                    } else {
                        load_x_f16_16_clamped(xn_coh + static_cast<size_t>(g) * kCols + k0 + c * 16u, xv0, xv1);
                    }
                }
                const uint32_t sh = (2u + (c >> 1)) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_chunk16(d, lo0_b, hi0_ab.y, sc0, lo1_b, hi1_ab.y, sc1, xv0, xv1);
            }
        }
    }

    if constexpr (PdlV2) ::extensa::pdl_trigger();

    __shared__ float s_red[4][16][8];
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    s_red[warp][g + 8u][col0] = d[2];
    s_red[warp][g + 8u][col1] = d[3];
    __syncthreads();

    if (warp == 0) {
        const float sc0 = r_scales[r0];
        const float sc1 = r_scales[r1];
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

// 4-SHFL branchless 4x4 word transpose across 4 contiguous lanes (c = 0..3):
// Turns one coalesced 16B uint4 load of 64 consecutive FP8 weights across lanes c=0..3
// into two exact m16n8k32 A-operand halves: (o0, o1) for k=0..31 and (o2, o3) for k=32..63!
[[maybe_unused]] __device__ __forceinline__ void transpose_4x4_u32_c4(uint4 w, uint32_t c,
                                                     uint32_t& o0, uint32_t& o1,
                                                     uint32_t& o2, uint32_t& o3) {
    constexpr uint32_t mask = 0xffffffffu;
    const uint32_t s0 = __shfl_xor_sync(mask, (c & 1u) ? w.x : w.y, 1);
    const uint32_t s1 = __shfl_xor_sync(mask, (c & 1u) ? w.z : w.w, 1);
    const uint32_t p0 = (c & 1u) ? s0 : w.x;
    const uint32_t p1 = (c & 1u) ? w.y : s0;
    const uint32_t p2 = (c & 1u) ? s1 : w.z;
    const uint32_t p3 = (c & 1u) ? w.w : s1;
    const uint32_t q0 = __shfl_xor_sync(mask, (c & 2u) ? p0 : p2, 2);
    const uint32_t q1 = __shfl_xor_sync(mask, (c & 2u) ? p1 : p3, 2);
    o0 = (c & 2u) ? q0 : p0;
    o1 = (c & 2u) ? q1 : p1;
    o2 = (c & 2u) ? p2 : q0;
    o3 = (c & 2u) ? p3 : q1;
}

// 52-CTA wave-aligned native dual-residual QMMA.SF hc.up + silu(x/4) + pre_gated_mix (+ optional mixed_f16)!
// Exact 2.00 waves on 26-SM RTX 5060 (vs 2.46 waves for 64 CTAs), 16B streaming weight loads, full PDL.
template <bool StreamHints, bool PdlV2>
__global__ void __launch_bounds__(128, 4)
hc_up_silu_mix_4sk_qmmsf_kernel(const uint8_t* __restrict__ up_data,
                                const float* __restrict__ up_scales,
                                const float* __restrict__ partial,
                                const float* __restrict__ xn,
                                float* __restrict__ mixed,
                                uint16_t* __restrict__ mixed_f16,
                                uint32_t batch) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr uint32_t kLo = 256u;
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kHc = 4u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;   // 0..3 = HC stream c
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    const uint64_t pol = stream_evict_policy<StreamHints>();

    __shared__ uint8_t s_lo_hi[8][272];  // 272 B stride -> 0 bank conflicts
    __shared__ uint8_t s_lo_lo[8][272];
    __shared__ float s_sc_hi[8];
    __shared__ float s_sc_lo[8];
    __shared__ float s_mix[4][16][8];

    // Preload tile 0 first 64B of up_data before pdl_wait() so GDDR7 latency overlaps with hc_down tail!
    uint4 pre_w0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pre_w1 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (PdlV2) {
        if (blockIdx.x < 128u) {
            const uint32_t d_tile = blockIdx.x * 16u;
            const uint32_t r0 = warp * kHidden + d_tile + g;
            const uint32_t r1 = r0 + 8u;
            pre_w0 = ld_w_u4<StreamHints>(up_data + static_cast<size_t>(r0) * kLo + c * 16u, pol);
            pre_w1 = ld_w_u4<StreamHints>(up_data + static_cast<size_t>(r1) * kLo + c * 16u, pol);
        }
        ::extensa::pdl_wait();
    }
    const float* partial_coh = PdlV2 ? pdl_coherent(partial) : partial;
    const float* xn_coh = PdlV2 ? pdl_coherent(xn) : xn;

    // 1. Reduce 4 Split-K slices + silu(x/4) -> dual-residual FP8 in SMEM ONCE per CTA!
    for (uint32_t b = warp; b < 8u; b += 4u) {
        if (b < batch) {
            float vals[8];
            float local_max = 0.0f;
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t k = i * 32u + lane;
                const float p0 = PdlV2 ? ld_coherent_f32(&partial_coh[(static_cast<size_t>(0) * batch + b) * kLo + k])
                                       : partial_coh[(static_cast<size_t>(0) * batch + b) * kLo + k];
                const float p1 = PdlV2 ? ld_coherent_f32(&partial_coh[(static_cast<size_t>(1) * batch + b) * kLo + k])
                                       : partial_coh[(static_cast<size_t>(1) * batch + b) * kLo + k];
                const float p2 = PdlV2 ? ld_coherent_f32(&partial_coh[(static_cast<size_t>(2) * batch + b) * kLo + k])
                                       : partial_coh[(static_cast<size_t>(2) * batch + b) * kLo + k];
                const float p3 = PdlV2 ? ld_coherent_f32(&partial_coh[(static_cast<size_t>(3) * batch + b) * kLo + k])
                                       : partial_coh[(static_cast<size_t>(3) * batch + b) * kLo + k];
                const float v = (p0 + p1 + p2 + p3) * 0.25f;
                const float sv = v / (1.0f + __expf(-v));
                vals[i] = sv;
                local_max = fmaxf(local_max, fabsf(sv));
            }
            const float amax_hi = warp_max(local_max);
            const float sc_hi = (amax_hi > 0.0f) ? (amax_hi * (1.0f / 448.0f)) : 0.0f;
            const float inv_hi = (amax_hi > 0.0f) ? (448.0f / amax_hi) : 0.0f;

            uint8_t q_hi[8];
            float rem[8];
            float rem_max = 0.0f;
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint8_t qh = static_cast<uint8_t>(__nv_cvt_float_to_fp8(vals[i] * inv_hi, __NV_SATFINITE, __NV_E4M3));
                q_hi[i] = qh;
                const float r = vals[i] - fp8_e4m3_to_f32(qh) * sc_hi;
                rem[i] = r;
                rem_max = fmaxf(rem_max, fabsf(r));
            }
            const float amax_lo = warp_max(rem_max);
            const float sc_lo = (amax_lo > 0.0f) ? (amax_lo * (1.0f / 448.0f)) : 0.0f;
            const float inv_lo = (amax_lo > 0.0f) ? (448.0f / amax_lo) : 0.0f;

#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t k = i * 32u + lane;
                s_lo_hi[b][k] = q_hi[i];
                s_lo_lo[b][k] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(rem[i] * inv_lo, __NV_SATFINITE, __NV_E4M3));
            }
            if (lane == 0u) {
                s_sc_hi[b] = sc_hi;
                s_sc_lo[b] = sc_lo;
            }
        } else {
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t k = i * 32u + lane;
                s_lo_hi[b][k] = 0u;
                s_lo_lo[b][k] = 0u;
            }
            if (lane == 0u) {
                s_sc_hi[b] = 0.0f;
                s_sc_lo[b] = 0.0f;
            }
        }
    }
    __syncthreads();

    auto sig = [](float x) -> float { return 1.0f / (1.0f + __expf(-x)); };
    const float sh0 = s_sc_hi[col0], sl0 = s_sc_lo[col0];
    const float sh1 = s_sc_hi[col1], sl1 = s_sc_lo[col1];

    // 2. Wave-strided loop over all 128 hidden-dim tiles of 16 dims (52 CTAs = exact 2.00 waves on 26 SMs!).
    for (uint32_t tile = blockIdx.x; tile < 128u; tile += gridDim.x) {
        const uint32_t d_tile = tile * 16u;
        const uint32_t d0 = d_tile + g;
        const uint32_t d1 = d_tile + g + 8u;
        const uint32_t r0 = warp * kHidden + d0;
        const uint32_t r1 = warp * kHidden + d1;

        const uint8_t* w_r0 = up_data + static_cast<size_t>(r0) * kLo;
        const uint8_t* w_r1 = up_data + static_cast<size_t>(r1) * kLo;

        float d_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float d_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t k0 = 0u; k0 < kLo; k0 += 64u) {
            const bool use_pre = (PdlV2 && tile == blockIdx.x && k0 == 0u);
            const uint4 w0 = use_pre ? pre_w0 : ld_w_u4<StreamHints>(w_r0 + k0 + c * 16u, pol);
            const uint4 w1 = use_pre ? pre_w1 : ld_w_u4<StreamHints>(w_r1 + k0 + c * 16u, pol);
            uint32_t a0_0, a2_0, a0_1, a2_1;
            uint32_t a1_0, a3_0, a1_1, a3_1;
            transpose_4x4_u32_c4(w0, c, a0_0, a2_0, a0_1, a2_1);
            transpose_4x4_u32_c4(w1, c, a1_0, a3_0, a1_1, a3_1);

            {
                const uint32_t bh0 = *reinterpret_cast<const uint32_t*>(&s_lo_hi[g][k0 + c * 4u]);
                const uint32_t bh1 = *reinterpret_cast<const uint32_t*>(&s_lo_hi[g][k0 + 16u + c * 4u]);
                mma_m16n8k32_fp8(d_hi, a0_0, a1_0, a2_0, a3_0, bh0, bh1);
                const uint32_t bl0 = *reinterpret_cast<const uint32_t*>(&s_lo_lo[g][k0 + c * 4u]);
                const uint32_t bl1 = *reinterpret_cast<const uint32_t*>(&s_lo_lo[g][k0 + 16u + c * 4u]);
                mma_m16n8k32_fp8(d_lo, a0_0, a1_0, a2_0, a3_0, bl0, bl1);
            }
            {
                const uint32_t bh0 = *reinterpret_cast<const uint32_t*>(&s_lo_hi[g][k0 + 32u + c * 4u]);
                const uint32_t bh1 = *reinterpret_cast<const uint32_t*>(&s_lo_hi[g][k0 + 48u + c * 4u]);
                mma_m16n8k32_fp8(d_hi, a0_1, a1_1, a2_1, a3_1, bh0, bh1);
                const uint32_t bl0 = *reinterpret_cast<const uint32_t*>(&s_lo_lo[g][k0 + 32u + c * 4u]);
                const uint32_t bl1 = *reinterpret_cast<const uint32_t*>(&s_lo_lo[g][k0 + 48u + c * 4u]);
                mma_m16n8k32_fp8(d_lo, a0_1, a1_1, a2_1, a3_1, bl0, bl1);
            }
        }

        const float sc0 = up_scales[r0];
        const float sc1 = up_scales[r1];
        const float g00 = fmaf(d_hi[0], sh0, d_lo[0] * sl0) * sc0;
        const float g01 = fmaf(d_hi[1], sh1, d_lo[1] * sl1) * sc0;
        const float g10 = fmaf(d_hi[2], sh0, d_lo[2] * sl0) * sc1;
        const float g11 = fmaf(d_hi[3], sh1, d_lo[3] * sl1) * sc1;

        if (col0 < batch) {
            const size_t xbase = (static_cast<size_t>(col0) * kHc + warp) * kHidden;
            const float x0 = PdlV2 ? ld_coherent_f32(&xn_coh[xbase + d0]) : xn_coh[xbase + d0];
            const float x1 = PdlV2 ? ld_coherent_f32(&xn_coh[xbase + d1]) : xn_coh[xbase + d1];
            s_mix[warp][g][col0] = x0 * sig(g00);
            s_mix[warp][g + 8u][col0] = x1 * sig(g10);
        }
        if (col1 < batch) {
            const size_t xbase = (static_cast<size_t>(col1) * kHc + warp) * kHidden;
            const float x0 = PdlV2 ? ld_coherent_f32(&xn_coh[xbase + d0]) : xn_coh[xbase + d0];
            const float x1 = PdlV2 ? ld_coherent_f32(&xn_coh[xbase + d1]) : xn_coh[xbase + d1];
            s_mix[warp][g][col1] = x0 * sig(g01);
            s_mix[warp][g + 8u][col1] = x1 * sig(g11);
        }
        __syncthreads();

        if (warp == 0u) {
            if (col0 < batch) {
                const float m0 = 0.25f * (s_mix[0][g][col0] + s_mix[1][g][col0] + s_mix[2][g][col0] + s_mix[3][g][col0]);
                const float m1 = 0.25f * (s_mix[0][g + 8u][col0] + s_mix[1][g + 8u][col0] + s_mix[2][g + 8u][col0] + s_mix[3][g + 8u][col0]);
                mixed[static_cast<size_t>(col0) * kHidden + d0] = m0;
                mixed[static_cast<size_t>(col0) * kHidden + d1] = m1;
                if (mixed_f16 != nullptr) {
                    mixed_f16[static_cast<size_t>(col0) * kHidden + d0] = f32_to_f16_clamped(m0);
                    mixed_f16[static_cast<size_t>(col0) * kHidden + d1] = f32_to_f16_clamped(m1);
                }
            }
            if (col1 < batch) {
                const float m0 = 0.25f * (s_mix[0][g][col1] + s_mix[1][g][col1] + s_mix[2][g][col1] + s_mix[3][g][col1]);
                const float m1 = 0.25f * (s_mix[0][g + 8u][col1] + s_mix[1][g + 8u][col1] + s_mix[2][g + 8u][col1] + s_mix[3][g + 8u][col1]);
                mixed[static_cast<size_t>(col1) * kHidden + d0] = m0;
                mixed[static_cast<size_t>(col1) * kHidden + d1] = m1;
                if (mixed_f16 != nullptr) {
                    mixed_f16[static_cast<size_t>(col1) * kHidden + d0] = f32_to_f16_clamped(m0);
                    mixed_f16[static_cast<size_t>(col1) * kHidden + d1] = f32_to_f16_clamped(m1);
                }
            }
        }
        if (tile + gridDim.x < 128u) __syncthreads();
    }
    if constexpr (PdlV2) ::extensa::pdl_trigger();
#else
    (void) up_data; (void) up_scales; (void) partial; (void) xn;
    (void) mixed; (void) mixed_f16; (void) batch;
#endif
}

// Persistent / 2-tile hc.up + silu(x/4) + pre_gated_mix (parameterized by WaveAlign for 78-CTA 26-SM wave balance!)
template <bool StreamHints, bool PdlV2, bool WaveAlign = false>
__global__ void __launch_bounds__(128)
hc_up_silu_mix_4sk_fp8_tc_kernel(const uint8_t* __restrict__ up_data,
                                 const float* __restrict__ up_scales,
                                 const float* __restrict__ partial,
                                 const float* __restrict__ xn,
                                 float* __restrict__ mixed,
                                 uint16_t* __restrict__ mixed_f16,
                                 uint32_t batch) {
    constexpr uint32_t kLo = 256u;
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kHc = 4u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;   // 0..3 = HC stream c
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint64_t pol = stream_evict_policy<StreamHints>();

    if constexpr (PdlV2) ::extensa::pdl_wait();
    const float* partial_coh = PdlV2 ? pdl_coherent(partial) : partial;
    const float* xn_coh = PdlV2 ? pdl_coherent(xn) : xn;

    // 1. Reduce 4 Split-K slices + silu(x/4) -> FP16 in shared memory ONCE per CTA.
    __shared__ uint16_t s_lo[8][264];
    for (uint32_t idx = tid; idx < 8u * kLo; idx += 128u) {
        const uint32_t b = idx >> 8;
        const uint32_t k = idx & 255u;
        if (b < batch) {
            float sum = 0.0f;
#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                const float* sp = &partial_coh[(static_cast<size_t>(s) * batch + b) * kLo + k];
                sum += PdlV2 ? ld_coherent_f32(sp) : *sp;
            }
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

    // 2. WaveAlign=true: persistent stride over 128 tiles across exact 3*SMs (78 CTAs on 26-SM RTX 5060)!
    //    WaveAlign=false: legacy 2 consecutive 16-row tiles per CTA (64 CTAs).
    const uint32_t t_beg = WaveAlign ? blockIdx.x : (blockIdx.x * 2u);
    const uint32_t t_end = WaveAlign ? 128u : (blockIdx.x * 2u + 2u);
    const uint32_t t_step = WaveAlign ? gridDim.x : 1u;
    for (uint32_t tile_idx = t_beg; tile_idx < t_end; tile_idx += t_step) {
        const uint32_t d_tile = tile_idx * 16u;
        const uint32_t d0 = d_tile + g;
        const uint32_t d1 = d_tile + g + 8u;
        const uint32_t r0 = warp * kHidden + d0;
        const uint32_t r1 = warp * kHidden + d1;

        const uint8_t* w_r0 = up_data + static_cast<size_t>(r0) * kLo;
        const uint8_t* w_r1 = up_data + static_cast<size_t>(r1) * kLo;

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t k0 = 0; k0 < kLo; k0 += 64u) {
            const uint4 w0 = ld_w_u4<StreamHints>(w_r0 + k0 + c * 16u, pol);
            const uint4 w1 = ld_w_u4<StreamHints>(w_r1 + k0 + c * 16u, pol);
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

        const float sc0 = up_scales[r0];
        const float sc1 = up_scales[r1];
        if (col0 < batch) {
            const size_t xbase = (static_cast<size_t>(col0) * kHc + warp) * kHidden;
            const float x0 = PdlV2 ? ld_coherent_f32(&xn_coh[xbase + d0]) : xn_coh[xbase + d0];
            const float x1 = PdlV2 ? ld_coherent_f32(&xn_coh[xbase + d1]) : xn_coh[xbase + d1];
            s_mix[warp][g][col0] = x0 * sig(d[0] * sc0);
            s_mix[warp][g + 8u][col0] = x1 * sig(d[2] * sc1);
        }
        if (col1 < batch) {
            const size_t xbase = (static_cast<size_t>(col1) * kHc + warp) * kHidden;
            const float x0 = PdlV2 ? ld_coherent_f32(&xn_coh[xbase + d0]) : xn_coh[xbase + d0];
            const float x1 = PdlV2 ? ld_coherent_f32(&xn_coh[xbase + d1]) : xn_coh[xbase + d1];
            s_mix[warp][g][col1] = x0 * sig(d[1] * sc0);
            s_mix[warp][g + 8u][col1] = x1 * sig(d[3] * sc1);
        }
        __syncthreads();

        if (warp == 0) {
            if (col0 < batch) {
                const float m0 = 0.25f * (s_mix[0][g][col0] + s_mix[1][g][col0] + s_mix[2][g][col0] + s_mix[3][g][col0]);
                const float m1 = 0.25f * (s_mix[0][g + 8u][col0] + s_mix[1][g + 8u][col0] + s_mix[2][g + 8u][col0] + s_mix[3][g + 8u][col0]);
                mixed[static_cast<size_t>(col0) * kHidden + d0] = m0;
                mixed[static_cast<size_t>(col0) * kHidden + d1] = m1;
                if (mixed_f16 != nullptr) {
                    mixed_f16[static_cast<size_t>(col0) * kHidden + d0] = f32_to_f16_clamped(m0);
                    mixed_f16[static_cast<size_t>(col0) * kHidden + d1] = f32_to_f16_clamped(m1);
                }
            }
            if (col1 < batch) {
                const float m0 = 0.25f * (s_mix[0][g][col1] + s_mix[1][g][col1] + s_mix[2][g][col1] + s_mix[3][g][col1]);
                const float m1 = 0.25f * (s_mix[0][g + 8u][col1] + s_mix[1][g + 8u][col1] + s_mix[2][g + 8u][col1] + s_mix[3][g + 8u][col1]);
                mixed[static_cast<size_t>(col1) * kHidden + d0] = m0;
                mixed[static_cast<size_t>(col1) * kHidden + d1] = m1;
                if (mixed_f16 != nullptr) {
                    mixed_f16[static_cast<size_t>(col1) * kHidden + d0] = f32_to_f16_clamped(m0);
                    mixed_f16[static_cast<size_t>(col1) * kHidden + d1] = f32_to_f16_clamped(m1);
                }
            }
        }
        if (tile_idx + t_step < t_end) __syncthreads();
    }
    if constexpr (PdlV2) ::extensa::pdl_trigger();
}

// =============================================================================
// D5a: Wave-Matched 1-Launch Fused Decode HC (hc_down + block_inject + hc_up + gated mix)
// =============================================================================
// Uses a self-resetting generation-based __threadfence() global barrier (100% Linux & Windows WDDM safe,
// zero cooperative-launch limits, zero cudaMemset, 100% CUDA-Graph-capture-safe!).
// Launches exactly `grid = min(2 * sm_count, max_resident_ctas)` CTAs (e.g. 52 CTAs on RTX 5060).
// On sm_89+, hc.up uses native FP8-TC mma_m16n8k32_fp8 with dual-residual FP8 activation split
// (zero FP8->FP16 unpacks, >8-bit mantissa accuracy -> max abs err ~1e-4); falls back to FP16-TC on < sm_89.
__device__ uint32_t g_hc_barrier_arrived = 0u;
__device__ uint32_t g_hc_barrier_gen = 0u;

__global__ void __launch_bounds__(128, 4)
hc_fused_1launch_q6_fp8_kernel(const uint8_t* __restrict__ down_blocks,
                               const float* __restrict__ down_r_scales,
                               const uint8_t* __restrict__ up_data,
                               const float* __restrict__ up_scales,
                               const float* __restrict__ xn,
                               float* __restrict__ partial,
                               float* __restrict__ mixed,
                               uint16_t* __restrict__ mixed_f16,
                               uint32_t batch,
                               const uint16_t* __restrict__ block_inject_bf16,
                               float* __restrict__ inject_out) {
    constexpr uint32_t kLo = 256u;
    constexpr uint32_t kCols = 8192u;
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kHc = 4u;
    constexpr uint32_t kNblk = 8u;  // 8192 / 1024

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;

    __shared__ float s_red[4][16][8];  // Reused across Phase 1 (hc_down/inject) & Phase 2 (s_mix)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    __shared__ uint8_t s_lo_hi[8][272];  // 272 B stride -> exact 0-bank-conflict across g=0..7, c=0..3!
    __shared__ uint8_t s_lo_lo[8][272];
    __shared__ float s_sc_hi[8];
    __shared__ float s_sc_lo[8];
#else
    __shared__ uint16_t s_lo_f16[8][264];
#endif

    ::extensa::pdl_wait();

    // -------------------------------------------------------------------------
    // Phase 1: 4-way Split-K Q6 hc.down (64 tiles) + optional block_inject (4 tiles)
    // -------------------------------------------------------------------------
    const bool has_inject = (block_inject_bf16 != nullptr && inject_out != nullptr);
    const uint32_t n_p1_tiles = has_inject ? 68u : 64u;

    for (uint32_t p1 = blockIdx.x; p1 < n_p1_tiles; p1 += gridDim.x) {
        if (p1 >= 64u) {
            const uint32_t r = p1 - 64u;
            const uint16_t* wr = block_inject_bf16 + static_cast<size_t>(r) * kCols;
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (uint32_t k = tid * 4u; k < kCols; k += 128u * 4u) {
                const uint2 wb = *reinterpret_cast<const uint2*>(wr + k);
                const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.x));
                const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.y));
#pragma unroll
                for (uint32_t b = 0u; b < 8u; ++b) {
                    if (b < batch) {
                        const float4 xv = *reinterpret_cast<const float4*>(xn + static_cast<size_t>(b) * kCols + k);
                        acc[b] = fmaf(w01.x, xv.x, fmaf(w01.y, xv.y, fmaf(w23.x, xv.z, fmaf(w23.y, xv.w, acc[b]))));
                    }
                }
            }
#pragma unroll
            for (uint32_t b = 0u; b < 8u; ++b) {
                if (b < batch) {
                    const float ws = warp_sum(acc[b]);
                    if (lane == 0u) s_red[warp][0][b] = ws;
                }
            }
            __syncthreads();
            if (tid < batch) {
                inject_out[static_cast<size_t>(tid) * 4u + r] =
                    s_red[0][0][tid] + s_red[1][0][tid] + s_red[2][0][tid] + s_red[3][0][tid];
            }
            __syncthreads();
            continue;
        }

        const uint32_t row0 = (p1 & 15u) * 16u;
        const uint32_t sk = p1 >> 4;  // 0..3 (2 blocks = 2048 cols per slice)
        const uint32_t r0 = row0 + g;
        const uint32_t r1 = row0 + g + 8u;

        const auto* blk_r0 = reinterpret_cast<const Q6Block1024Pod*>(down_blocks + static_cast<size_t>(r0) * kNblk * 800ull);
        const auto* blk_r1 = reinterpret_cast<const Q6Block1024Pod*>(down_blocks + static_cast<size_t>(r1) * kNblk * 800ull);

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint32_t blk0 = sk * 2u;
#pragma unroll
        for (uint32_t bi = 0u; bi < 2u; ++bi) {
            const uint32_t blk = blk0 + bi;
            const Q6Block1024Pod* bp0 = blk_r0 + blk;
            const Q6Block1024Pod* bp1 = blk_r1 + blk;
            const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
            const uint2 gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];

            for (uint32_t p = warp; p < 8u; p += 4u) {
                const uint32_t src_lane = (g << 2) | (p >> 1);
                const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
                const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
                const uint2 hi0_ab = bp0->hi_pair[p * 4u + c];
                const uint2 hi1_ab = bp1->hi_pair[p * 4u + c];
                const uint2 lo0_a = bp0->lo[p * 8u + c];
                const uint2 lo1_a = bp1->lo[p * 8u + c];
                const uint2 lo0_b = bp0->lo[p * 8u + 4u + c];
                const uint2 lo1_b = bp1->lo[p * 8u + 4u + c];

                {
                    const uint32_t k0 = blk * 1024u + p * 128u;
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) load_x_f16_16_clamped(xn + static_cast<size_t>(g) * kCols + k0 + c * 16u, xv0, xv1);
                    const uint32_t sh = (c >> 1) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_chunk16(d, lo0_a, hi0_ab.x, sc0, lo1_a, hi1_ab.x, sc1, xv0, xv1);
                }
                {
                    const uint32_t k0 = blk * 1024u + p * 128u + 64u;
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) load_x_f16_16_clamped(xn + static_cast<size_t>(g) * kCols + k0 + c * 16u, xv0, xv1);
                    const uint32_t sh = (2u + (c >> 1)) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_chunk16(d, lo0_b, hi0_ab.y, sc0, lo1_b, hi1_ab.y, sc1, xv0, xv1);
                }
            }
        }

        s_red[warp][g][col0] = d[0];
        s_red[warp][g][col1] = d[1];
        s_red[warp][g + 8u][col0] = d[2];
        s_red[warp][g + 8u][col1] = d[3];
        __syncthreads();

        if (warp == 0u) {
            const float sc0 = down_r_scales[r0];
            const float sc1 = down_r_scales[r1];
            const size_t sk_base = static_cast<size_t>(sk) * batch * kLo;
            if (col0 < batch) {
                partial[sk_base + static_cast<size_t>(col0) * kLo + r0] =
                    (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0;
                partial[sk_base + static_cast<size_t>(col0) * kLo + r1] =
                    (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1;
            }
            if (col1 < batch) {
                partial[sk_base + static_cast<size_t>(col1) * kLo + r0] =
                    (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0;
                partial[sk_base + static_cast<size_t>(col1) * kLo + r1] =
                    (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1;
            }
        }
        __syncthreads();
    }

    // -------------------------------------------------------------------------
    // Lightweight self-resetting grid arrival barrier (no cooperative launch!)
    // -------------------------------------------------------------------------
    if (tid == 0u) {
        const uint32_t cur_gen = *static_cast<const volatile uint32_t*>(&g_hc_barrier_gen);
        __threadfence();
        const uint32_t arr = atomicAdd(&g_hc_barrier_arrived, 1u) + 1u;
        if (arr == gridDim.x) {
            atomicExch(&g_hc_barrier_arrived, 0u);
            __threadfence();
            atomicExch(&g_hc_barrier_gen, cur_gen + 1u);
        } else {
            while (*static_cast<const volatile uint32_t*>(&g_hc_barrier_gen) == cur_gen) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                __nanosleep(32);
#endif
            }
        }
        __threadfence();
    }
    __syncthreads();

    // -------------------------------------------------------------------------
    // Phase 2: Reduce 4 Split-K slices + silu(x/4) ONCE per CTA -> hc.up + pre_gated_mix
    // -------------------------------------------------------------------------
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    for (uint32_t b = warp; b < 8u; b += 4u) {
        if (b < batch) {
            float vals[8];
            float local_max = 0.0f;
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t k = i * 32u + lane;
                const float sum = partial[(static_cast<size_t>(0) * batch + b) * kLo + k]
                                + partial[(static_cast<size_t>(1) * batch + b) * kLo + k]
                                + partial[(static_cast<size_t>(2) * batch + b) * kLo + k]
                                + partial[(static_cast<size_t>(3) * batch + b) * kLo + k];
                const float v = sum * 0.25f;
                const float sv = v / (1.0f + expf(-v));
                vals[i] = sv;
                local_max = fmaxf(local_max, fabsf(sv));
            }
            const float amax_hi = warp_max(local_max);
            const float sc_hi = (amax_hi > 0.0f) ? (amax_hi / 448.0f) : 0.0f;
            const float inv_hi = (amax_hi > 0.0f) ? (448.0f / amax_hi) : 0.0f;

            uint8_t q_hi[8];
            float rem[8];
            float rem_max = 0.0f;
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint8_t qh = static_cast<uint8_t>(__nv_cvt_float_to_fp8(vals[i] * inv_hi, __NV_SATFINITE, __NV_E4M3));
                q_hi[i] = qh;
                const float r = vals[i] - fp8_e4m3_to_f32(qh) * sc_hi;
                rem[i] = r;
                rem_max = fmaxf(rem_max, fabsf(r));
            }
            const float amax_lo = warp_max(rem_max);
            const float sc_lo = (amax_lo > 0.0f) ? (amax_lo / 448.0f) : 0.0f;
            const float inv_lo = (amax_lo > 0.0f) ? (448.0f / amax_lo) : 0.0f;

#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t k = i * 32u + lane;
                s_lo_hi[b][k] = q_hi[i];
                s_lo_lo[b][k] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(rem[i] * inv_lo, __NV_SATFINITE, __NV_E4M3));
            }
            if (lane == 0u) {
                s_sc_hi[b] = sc_hi;
                s_sc_lo[b] = sc_lo;
            }
        } else {
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t k = i * 32u + lane;
                s_lo_hi[b][k] = 0u;
                s_lo_lo[b][k] = 0u;
            }
            if (lane == 0u) {
                s_sc_hi[b] = 0.0f;
                s_sc_lo[b] = 0.0f;
            }
        }
    }
    __syncthreads();
#else
    for (uint32_t idx = tid; idx < 8u * kLo; idx += 128u) {
        const uint32_t b = idx >> 8;
        const uint32_t k = idx & 255u;
        if (b < batch) {
            const float sum = partial[(static_cast<size_t>(0) * batch + b) * kLo + k]
                            + partial[(static_cast<size_t>(1) * batch + b) * kLo + k]
                            + partial[(static_cast<size_t>(2) * batch + b) * kLo + k]
                            + partial[(static_cast<size_t>(3) * batch + b) * kLo + k];
            const float v = sum * 0.25f;
            s_lo_f16[b][k] = f32_to_f16_clamped(v / (1.0f + expf(-v)));
        } else {
            s_lo_f16[b][k] = 0u;
        }
    }
    __syncthreads();
#endif

    auto sig = [](float x) -> float { return 1.0f / (1.0f + expf(-x)); };

    // 128 hidden-dim tiles of 16 dims (x 4 warps = 4 HC streams = 64 output rows/tile), wave-strided across gridDim.x!
    for (uint32_t tile = blockIdx.x; tile < 128u; tile += gridDim.x) {
        const uint32_t d_tile = tile * 16u;
        const uint32_t d0 = d_tile + g;
        const uint32_t d1 = d_tile + g + 8u;
        const uint32_t r0 = warp * kHidden + d0;
        const uint32_t r1 = warp * kHidden + d1;

        const uint8_t* w_r0 = up_data + static_cast<size_t>(r0) * kLo;
        const uint8_t* w_r1 = up_data + static_cast<size_t>(r1) * kLo;

        const float sc0 = up_scales[r0];
        const float sc1 = up_scales[r1];
        float g00, g01, g10, g11;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        float d_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float d_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t k0 = 0u; k0 < kLo; k0 += 32u) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(w_r0 + k0 + c * 4u);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(w_r0 + k0 + 16u + c * 4u);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(w_r1 + k0 + c * 4u);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(w_r1 + k0 + 16u + c * 4u);

            const uint32_t bh0 = *reinterpret_cast<const uint32_t*>(&s_lo_hi[g][k0 + c * 4u]);
            const uint32_t bh1 = *reinterpret_cast<const uint32_t*>(&s_lo_hi[g][k0 + 16u + c * 4u]);
            mma_m16n8k32_fp8(d_hi, a0, a1, a2, a3, bh0, bh1);

            const uint32_t bl0 = *reinterpret_cast<const uint32_t*>(&s_lo_lo[g][k0 + c * 4u]);
            const uint32_t bl1 = *reinterpret_cast<const uint32_t*>(&s_lo_lo[g][k0 + 16u + c * 4u]);
            mma_m16n8k32_fp8(d_lo, a0, a1, a2, a3, bl0, bl1);
        }
        const float sh0 = s_sc_hi[col0], sl0 = s_sc_lo[col0];
        const float sh1 = s_sc_hi[col1], sl1 = s_sc_lo[col1];
        g00 = fmaf(d_hi[0], sh0, d_lo[0] * sl0) * sc0;
        g01 = fmaf(d_hi[1], sh1, d_lo[1] * sl1) * sc0;
        g10 = fmaf(d_hi[2], sh0, d_lo[2] * sl0) * sc1;
        g11 = fmaf(d_hi[3], sh1, d_lo[3] * sl1) * sc1;
#else
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t k0 = 0u; k0 < kLo; k0 += 64u) {
            const uint4 w0 = *reinterpret_cast<const uint4*>(w_r0 + k0 + c * 16u);
            const uint4 w1 = *reinterpret_cast<const uint4*>(w_r1 + k0 + c * 16u);
            const uint4* sx_ptr = reinterpret_cast<const uint4*>(&s_lo_f16[g][k0 + c * 16u]);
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
        g00 = d[0] * sc0;
        g01 = d[1] * sc0;
        g10 = d[2] * sc1;
        g11 = d[3] * sc1;
#endif

        if (col0 < batch) {
            const size_t xbase = (static_cast<size_t>(col0) * kHc + warp) * kHidden;
            s_red[warp][g][col0] = xn[xbase + d0] * sig(g00);
            s_red[warp][g + 8u][col0] = xn[xbase + d1] * sig(g10);
        }
        if (col1 < batch) {
            const size_t xbase = (static_cast<size_t>(col1) * kHc + warp) * kHidden;
            s_red[warp][g][col1] = xn[xbase + d0] * sig(g01);
            s_red[warp][g + 8u][col1] = xn[xbase + d1] * sig(g11);
        }
        __syncthreads();

        if (warp == 0u) {
            if (col0 < batch) {
                const float m0 = 0.25f * (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]);
                const float m1 = 0.25f * (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]);
                mixed[static_cast<size_t>(col0) * kHidden + d0] = m0;
                mixed[static_cast<size_t>(col0) * kHidden + d1] = m1;
                if (mixed_f16 != nullptr) {
                    mixed_f16[static_cast<size_t>(col0) * kHidden + d0] = f32_to_f16_clamped(m0);
                    mixed_f16[static_cast<size_t>(col0) * kHidden + d1] = f32_to_f16_clamped(m1);
                }
            }
            if (col1 < batch) {
                const float m0 = 0.25f * (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]);
                const float m1 = 0.25f * (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]);
                mixed[static_cast<size_t>(col1) * kHidden + d0] = m0;
                mixed[static_cast<size_t>(col1) * kHidden + d1] = m1;
                if (mixed_f16 != nullptr) {
                    mixed_f16[static_cast<size_t>(col1) * kHidden + d0] = f32_to_f16_clamped(m0);
                    mixed_f16[static_cast<size_t>(col1) * kHidden + d1] = f32_to_f16_clamped(m1);
                }
            }
        }
        if (tile + gridDim.x < 128u) __syncthreads();
    }

    ::extensa::pdl_trigger();
}

std::atomic<int> g_hc_1launch_override{-1};
std::atomic<int> g_lmhead_r2_override{-1};
std::atomic<int> g_lmhead_lo2_inc_override{-1};
std::atomic<int> g_hc_up_fp8tc_override{-1};
std::atomic<int> g_stream_hints_override{-1};
std::atomic<int> g_q6_fuse_inputs_override{-1};
std::atomic<int> g_pdl_v2_override{-1};
std::atomic<int> g_redux_f32_override{-1};
std::atomic<int> g_lmhead_cluster_override{-1};
std::atomic<int> g_hc_wave_align_override{-1};

template <bool UseRedux>
__global__ void redux_f32_reduce_warps_kernel(const float* __restrict__ in,
                                              float* __restrict__ out_max,
                                              float* __restrict__ out_max_abs,
                                              uint32_t num_warps) {
    const uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    if (warp_id >= num_warps) return;
    const float v = in[static_cast<size_t>(warp_id) * 32u + lane];
    const float mv = warp_reduce_max_f32<UseRedux>(v);
    const float ma = warp_reduce_max_abs_f32<UseRedux>(v);
    if (lane == 0u) {
        out_max[warp_id] = mv;
        out_max_abs[warp_id] = ma;
    }
}

int current_device_cc() {
    static std::mutex mu;
    static int cached_dev = -1;
    static int cached_cc = 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    std::lock_guard<std::mutex> lk(mu);
    if (dev == cached_dev && cached_cc > 0) return cached_cc;
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        return 0;
    }
    cached_dev = dev;
    cached_cc = major * 10 + minor;
    return cached_cc;
}

uint32_t hc_up_qmmsf_grid_for_current_device() {
    static std::mutex mu;
    static int cached_dev = -1;
    static uint32_t cached_grid = 52u;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 52u;
    std::lock_guard<std::mutex> lk(mu);
    if (dev == cached_dev) return cached_grid;
    int sm_count = 0;
    if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sm_count <= 0) {
        return 52u;
    }
    uint32_t g = static_cast<uint32_t>(sm_count) * 2u;
    if (g > 128u) g = 128u;
    if (g == 0u) g = 52u;
    cached_dev = dev;
    cached_grid = g;
    return g;
}

uint32_t hc_1launch_grid_for_current_device() {
    static std::mutex mu;
    static int cached_dev = -1;
    static uint32_t cached_grid = 0u;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0u;
    std::lock_guard<std::mutex> lk(mu);
    if (dev == cached_dev && cached_grid > 0u) return cached_grid;
    int sm_count = 0;
    int max_bpsm = 0;
    if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sm_count <= 0) {
        return 0u;
    }
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_bpsm, hc_fused_1launch_q6_fp8_kernel, 128, 0) != cudaSuccess ||
        max_bpsm <= 0) {
        return 0u;
    }
    const uint32_t max_res = static_cast<uint32_t>(sm_count) * static_cast<uint32_t>(max_bpsm);
    const uint32_t target = static_cast<uint32_t>(sm_count) * 2u;
    // Cap at 68 CTAs (or 128 max) while guaranteeing every launched CTA is simultaneously resident!
    uint32_t g = (target < max_res) ? target : max_res;
    if (g > 128u) g = 128u;
    cached_dev = dev;
    cached_grid = g;
    return g;
}



// =============================================================================
// Phase 9A: Zero-Extra-VRAM Split-Plane Q6_32 & Bit-Exact Screened lm_head
// =============================================================================
// Repacks Q6Block1024Pod (800 B/blk) in-place into two contiguous planes (EXACT same 800 B/blk!):
//   Plane 0 (68%): rows * nblk * 544 B = Q6ScreenBlock1024Pod { uint2 hi4[64]; uint8_t gs[32]; }
//   Plane 1 (32%): rows * nblk * 256 B = Q6Lo2Block1024Pod    { uint2 lo2_pair[32]; }

struct Q6ScreenBlock1024Pod {
    uint2 hi4[64];   // 512 B: 16 exact 32-B sectors (half2-interleaved bits 5..2)
    uint8_t gs[32];  //  32 B:  1 exact 32-B sector  (32 FP8-E4M3 group scales)
};
static_assert(sizeof(Q6ScreenBlock1024Pod) == 544);

struct Q6Lo2Block1024Pod {
    uint2 lo2_pair[32];  // 256 B: 8 exact 32-B sectors (paired K=64 even/odd bits 1..0)
};
static_assert(sizeof(Q6Lo2Block1024Pod) == 256);

struct Q6BitPlaneEntry {
    const void* blocks{nullptr};
    uint32_t total_rows{0};
    uint32_t cols{0};
    bool is_hi3{false};
    uint16_t* r_err_f16{nullptr};  // [total_rows] FP16 exact ||w_exact - w_screen||_2 (rounded UP)
};

// D5b 3-bit / 3-plane-aligned split-plane Q6_32 layout (EXACT same 800 B/blk = 25 x 32-B sectors!):
//   Plane 0 (52%): rows * nblk * 416 B = Q6Hi3ScreenBlock1024Pod { uint2 hi2_pair[32]; uint32_t b3_pair[32]; uint8_t gs[32]; }
//   Plane 1 (48%): rows * nblk * 384 B = Q6Lo3Block1024Pod       { uint2 lo2_pair[32]; uint32_t b2_pair[32]; }
struct Q6Hi3ScreenBlock1024Pod {
    uint2 hi2_pair[32];   // 256 B: 8 exact 32-B sectors (paired K=64 even/odd bits 5..4)
    uint32_t b3_pair[32]; // 128 B: 4 exact 32-B sectors (paired K=64 even/odd bit 3)
    uint8_t gs[32];       //  32 B: 1 exact 32-B sector  (32 FP8-E4M3 group scales)
};
static_assert(sizeof(Q6Hi3ScreenBlock1024Pod) == 416);

struct Q6Lo3Block1024Pod {
    uint2 lo2_pair[32];   // 256 B: 8 exact 32-B sectors (paired K=64 even/odd bits 1..0)
    uint32_t b2_pair[32]; // 128 B: 4 exact 32-B sectors (paired K=64 even/odd bit 2)
};
static_assert(sizeof(Q6Lo3Block1024Pod) == 384);

std::mutex g_q6_bp_mu;
std::vector<Q6BitPlaneEntry> g_q6_bp_entries;

bool lookup_q6_bitplane_info(const Q6Matrix& w,
                             uint32_t& out_total_rows,
                             bool& out_is_hi3,
                             const uint16_t*& out_r_err_f16) {
    if (w.blocks == nullptr || w.bf16_ref != nullptr) return false;
    std::lock_guard<std::mutex> lk(g_q6_bp_mu);
    for (const auto& e : g_q6_bp_entries) {
        if (e.blocks == static_cast<const void*>(w.blocks) && e.cols == w.cols && w.rows <= e.total_rows) {
            out_total_rows = e.total_rows;
            out_is_hi3 = e.is_hi3;
            out_r_err_f16 = e.r_err_f16;
            return true;
        }
    }
    return false;
}

bool lookup_q6_bitplane(const Q6Matrix& w, uint32_t& out_total_rows) {
    bool is_hi3 = false;
    const uint16_t* r_err = nullptr;
    return lookup_q6_bitplane_info(w, out_total_rows, is_hi3, r_err);
}

__device__ __forceinline__ uint32_t f32_to_ordered_u32(float v) {
    if (isnan(v)) v = -INFINITY;
    if (v == 0.0f) v = 0.0f;
    const uint32_t bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ float ordered_u32_to_f32(uint32_t ordered) {
    const uint32_t bits = (ordered & 0x80000000u) ? (ordered ^ 0x80000000u) : ~ordered;
    return __uint_as_float(bits);
}

__device__ __forceinline__ void bitonic_sort_128_desc_u32_128t(uint32_t* s_arr, uint32_t tid) {
    for (uint32_t k_len = 2u; k_len <= 128u; k_len <<= 1) {
        for (uint32_t j_step = k_len >> 1; j_step > 0u; j_step >>= 1) {
            if (tid < 64u) {
                const uint32_t lo = ((tid & ~(j_step - 1u)) << 1) | (tid & (j_step - 1u));
                const uint32_t hi = lo | j_step;
                const bool desc = ((lo & k_len) == 0u);
                const uint32_t a = s_arr[lo];
                const uint32_t b = s_arr[hi];
                if (desc ? (a < b) : (a > b)) {
                    s_arr[lo] = b;
                    s_arr[hi] = a;
                }
            }
            __syncthreads();
        }
    }
}

// Exact midpoint FP16 unpack for 3-bit hi3 (bits 5..3): 0x6007 = 512.0 + 3.5 (ULP=0.5), minus 544.0 = hi3*8 + 3.5 - 32.0!
__device__ __forceinline__ uint32_t q6_hi3_only_h2_unpack(uint32_t hi2_s, uint32_t b3_s, __half2 sc) {
    const uint32_t raw = (((hi2_s & 0x00030003u) << 5) | ((b3_s & 0x00010001u) << 4)) | 0x60076007u;
    const __half2 h_bias = __floats2half2_rn(544.0f, 544.0f);
    const __half2 h_w = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&raw), h_bias), sc);
    return *reinterpret_cast<const uint32_t*>(&h_w);
}

// 0-ULP bit-exact 6-bit unpack from hi3 (hi2+b3) + lo3 (b2+lo2): identical FP16 arithmetic to Q6Block1024Pod!
__device__ __forceinline__ uint32_t q6_hi3lo3_h2_unpack(uint32_t hi2_s, uint32_t b3_s,
                                                        uint32_t b2_s, uint32_t lo2_s, __half2 sc) {
    const uint32_t raw = (((hi2_s & 0x00030003u) << 4) | ((b3_s & 0x00010001u) << 3) |
                          ((b2_s & 0x00010001u) << 2) | (lo2_s & 0x00030003u)) | 0x64006400u;
    const __half2 h_bias = __floats2half2_rn(1056.0f, 1056.0f);
    const __half2 h_w = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&raw), h_bias), sc);
    return *reinterpret_cast<const uint32_t*>(&h_w);
}

__device__ __forceinline__ void mma_q6_hi3_chunk16(float (&d)[4],
                                                   uint32_t hi2_0, uint32_t b3_0, __half2 sc0,
                                                   uint32_t hi2_1, uint32_t b3_1, __half2 sc1,
                                                   uint4 xv0, uint4 xv1) {
    mma_m16n8k16_f16(d,
        q6_hi3_only_h2_unpack(hi2_0,       b3_0,      sc0),
        q6_hi3_only_h2_unpack(hi2_1,       b3_1,      sc1),
        q6_hi3_only_h2_unpack(hi2_0 >> 2,  b3_0 >> 1, sc0),
        q6_hi3_only_h2_unpack(hi2_1 >> 2,  b3_1 >> 1, sc1),
        xv0.x, xv0.y);
    mma_m16n8k16_f16(d,
        q6_hi3_only_h2_unpack(hi2_0 >> 4,  b3_0 >> 2, sc0),
        q6_hi3_only_h2_unpack(hi2_1 >> 4,  b3_1 >> 2, sc1),
        q6_hi3_only_h2_unpack(hi2_0 >> 6,  b3_0 >> 3, sc0),
        q6_hi3_only_h2_unpack(hi2_1 >> 6,  b3_1 >> 3, sc1),
        xv0.z, xv0.w);
    mma_m16n8k16_f16(d,
        q6_hi3_only_h2_unpack(hi2_0 >> 8,  b3_0 >> 4, sc0),
        q6_hi3_only_h2_unpack(hi2_1 >> 8,  b3_1 >> 4, sc1),
        q6_hi3_only_h2_unpack(hi2_0 >> 10, b3_0 >> 5, sc0),
        q6_hi3_only_h2_unpack(hi2_1 >> 10, b3_1 >> 5, sc1),
        xv1.x, xv1.y);
    mma_m16n8k16_f16(d,
        q6_hi3_only_h2_unpack(hi2_0 >> 12, b3_0 >> 6, sc0),
        q6_hi3_only_h2_unpack(hi2_1 >> 12, b3_1 >> 6, sc1),
        q6_hi3_only_h2_unpack(hi2_0 >> 14, b3_0 >> 7, sc0),
        q6_hi3_only_h2_unpack(hi2_1 >> 14, b3_1 >> 7, sc1),
        xv1.z, xv1.w);
}

__device__ __forceinline__ void mma_q6_hi3lo3_chunk16(float (&d)[4],
                                                      uint32_t hi2_0, uint32_t b3_0, uint32_t b2_0, uint32_t lo2_0, __half2 sc0,
                                                      uint32_t hi2_1, uint32_t b3_1, uint32_t b2_1, uint32_t lo2_1, __half2 sc1,
                                                      uint4 xv0, uint4 xv1) {
    mma_m16n8k16_f16(d,
        q6_hi3lo3_h2_unpack(hi2_0,       b3_0,      b2_0,      lo2_0,       sc0),
        q6_hi3lo3_h2_unpack(hi2_1,       b3_1,      b2_1,      lo2_1,       sc1),
        q6_hi3lo3_h2_unpack(hi2_0 >> 2,  b3_0 >> 1, b2_0 >> 1, lo2_0 >> 2,  sc0),
        q6_hi3lo3_h2_unpack(hi2_1 >> 2,  b3_1 >> 1, b2_1 >> 1, lo2_1 >> 2,  sc1),
        xv0.x, xv0.y);
    mma_m16n8k16_f16(d,
        q6_hi3lo3_h2_unpack(hi2_0 >> 4,  b3_0 >> 2, b2_0 >> 2, lo2_0 >> 4,  sc0),
        q6_hi3lo3_h2_unpack(hi2_1 >> 4,  b3_1 >> 2, b2_1 >> 2, lo2_1 >> 4,  sc1),
        q6_hi3lo3_h2_unpack(hi2_0 >> 6,  b3_0 >> 3, b2_0 >> 3, lo2_0 >> 6,  sc0),
        q6_hi3lo3_h2_unpack(hi2_1 >> 6,  b3_1 >> 3, b2_1 >> 3, lo2_1 >> 6,  sc1),
        xv0.z, xv0.w);
    mma_m16n8k16_f16(d,
        q6_hi3lo3_h2_unpack(hi2_0 >> 8,  b3_0 >> 4, b2_0 >> 4, lo2_0 >> 8,  sc0),
        q6_hi3lo3_h2_unpack(hi2_1 >> 8,  b3_1 >> 4, b2_1 >> 4, lo2_1 >> 8,  sc1),
        q6_hi3lo3_h2_unpack(hi2_0 >> 10, b3_0 >> 5, b2_0 >> 5, lo2_0 >> 10, sc0),
        q6_hi3lo3_h2_unpack(hi2_1 >> 10, b3_1 >> 5, b2_1 >> 5, lo2_1 >> 10, sc1),
        xv1.x, xv1.y);
    mma_m16n8k16_f16(d,
        q6_hi3lo3_h2_unpack(hi2_0 >> 12, b3_0 >> 6, b2_0 >> 6, lo2_0 >> 12, sc0),
        q6_hi3lo3_h2_unpack(hi2_1 >> 12, b3_1 >> 6, b2_1 >> 6, lo2_1 >> 12, sc1),
        q6_hi3lo3_h2_unpack(hi2_0 >> 14, b3_0 >> 7, b2_0 >> 7, lo2_0 >> 14, sc0),
        q6_hi3lo3_h2_unpack(hi2_1 >> 14, b3_1 >> 7, b2_1 >> 7, lo2_1 >> 14, sc1),
        xv1.z, xv1.w);
}

__device__ __forceinline__ uint32_t q6_bp_h2_unpack(uint32_t hi4_s, uint32_t lo2_s, __half2 sc) {
    const uint32_t raw = (((hi4_s & 0x000F000Fu) << 2) | (lo2_s & 0x00030003u)) | 0x64006400u;
    const __half2 h_bias = __floats2half2_rn(1056.0f, 1056.0f);
    const __half2 h_w = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&raw), h_bias), sc);
    return *reinterpret_cast<const uint32_t*>(&h_w);
}

__device__ __forceinline__ uint32_t q6_hi4_only_h2_unpack(uint32_t hi4_s, __half2 sc) {
    const uint32_t raw = ((hi4_s & 0x000F000Fu) << 2) | 0x64006400u;
    const __half2 h_bias = __floats2half2_rn(1056.0f, 1056.0f);
    const __half2 h_w = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&raw), h_bias), sc);
    return *reinterpret_cast<const uint32_t*>(&h_w);
}

__device__ __forceinline__ void mma_q6_bp_chunk16(float (&d)[4],
                                                  uint2 hi4_0, uint32_t lo2_0, __half2 sc0,
                                                  uint2 hi4_1, uint32_t lo2_1, __half2 sc1,
                                                  uint4 xv0, uint4 xv1) {
    mma_m16n8k16_f16(d,
        q6_bp_h2_unpack(hi4_0.x,       lo2_0,       sc0),
        q6_bp_h2_unpack(hi4_1.x,       lo2_1,       sc1),
        q6_bp_h2_unpack(hi4_0.x >> 4,  lo2_0 >> 2,  sc0),
        q6_bp_h2_unpack(hi4_1.x >> 4,  lo2_1 >> 2,  sc1),
        xv0.x, xv0.y);
    mma_m16n8k16_f16(d,
        q6_bp_h2_unpack(hi4_0.x >> 8,  lo2_0 >> 4,  sc0),
        q6_bp_h2_unpack(hi4_1.x >> 8,  lo2_1 >> 4,  sc1),
        q6_bp_h2_unpack(hi4_0.x >> 12, lo2_0 >> 6,  sc0),
        q6_bp_h2_unpack(hi4_1.x >> 12, lo2_1 >> 6,  sc1),
        xv0.z, xv0.w);
    mma_m16n8k16_f16(d,
        q6_bp_h2_unpack(hi4_0.y,       lo2_0 >> 8,  sc0),
        q6_bp_h2_unpack(hi4_1.y,       lo2_1 >> 8,  sc1),
        q6_bp_h2_unpack(hi4_0.y >> 4,  lo2_0 >> 10, sc0),
        q6_bp_h2_unpack(hi4_1.y >> 4,  lo2_1 >> 10, sc1),
        xv1.x, xv1.y);
    mma_m16n8k16_f16(d,
        q6_bp_h2_unpack(hi4_0.y >> 8,  lo2_0 >> 12, sc0),
        q6_bp_h2_unpack(hi4_1.y >> 8,  lo2_1 >> 12, sc1),
        q6_bp_h2_unpack(hi4_0.y >> 12, lo2_0 >> 14, sc0),
        q6_bp_h2_unpack(hi4_1.y >> 12, lo2_1 >> 14, sc1),
        xv1.z, xv1.w);
}

__device__ __forceinline__ void mma_q6_hi4_chunk16(float (&d)[4],
                                                   uint2 hi4_0, __half2 sc0,
                                                   uint2 hi4_1, __half2 sc1,
                                                   uint4 xv0, uint4 xv1) {
    mma_m16n8k16_f16(d,
        q6_hi4_only_h2_unpack(hi4_0.x,       sc0),
        q6_hi4_only_h2_unpack(hi4_1.x,       sc1),
        q6_hi4_only_h2_unpack(hi4_0.x >> 4,  sc0),
        q6_hi4_only_h2_unpack(hi4_1.x >> 4,  sc1),
        xv0.x, xv0.y);
    mma_m16n8k16_f16(d,
        q6_hi4_only_h2_unpack(hi4_0.x >> 8,  sc0),
        q6_hi4_only_h2_unpack(hi4_1.x >> 8,  sc1),
        q6_hi4_only_h2_unpack(hi4_0.x >> 12, sc0),
        q6_hi4_only_h2_unpack(hi4_1.x >> 12, sc1),
        xv0.z, xv0.w);
    mma_m16n8k16_f16(d,
        q6_hi4_only_h2_unpack(hi4_0.y,       sc0),
        q6_hi4_only_h2_unpack(hi4_1.y,       sc1),
        q6_hi4_only_h2_unpack(hi4_0.y >> 4,  sc0),
        q6_hi4_only_h2_unpack(hi4_1.y >> 4,  sc1),
        xv1.x, xv1.y);
    mma_m16n8k16_f16(d,
        q6_hi4_only_h2_unpack(hi4_0.y >> 8,  sc0),
        q6_hi4_only_h2_unpack(hi4_1.y >> 8,  sc1),
        q6_hi4_only_h2_unpack(hi4_0.y >> 12, sc0),
        q6_hi4_only_h2_unpack(hi4_1.y >> 12, sc1),
        xv1.z, xv1.w);
}

// Exact centered 2-bit residual unpack: lo2 in {0,1,2,3} -> (lo2 - 1.5) * sc in FP16 (0 rounding error for normal FP8 sc!).
// 0x6000 = 512.0 (ULP = 0.5), so 0x6000 | (lo2 << 1) = 512 + lo2; minus 513.5 (0x6003, exact) = lo2 - 1.5!
__device__ __forceinline__ uint32_t q6_lo2_centered_h2_unpack(uint32_t lo2_s, __half2 sc) {
    const uint32_t raw = ((lo2_s & 0x00030003u) << 1) | 0x60006000u;
    const __half2 h_bias = __floats2half2_rn(513.5f, 513.5f);
    const __half2 h_w = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&raw), h_bias), sc);
    return *reinterpret_cast<const uint32_t*>(&h_w);
}

__device__ __forceinline__ void mma_q6_lo2_centered_chunk16(float (&d)[4],
                                                            uint32_t lo2_0, __half2 sc0,
                                                            uint32_t lo2_1, __half2 sc1,
                                                            uint4 xv0, uint4 xv1) {
    mma_m16n8k16_f16(d,
        q6_lo2_centered_h2_unpack(lo2_0,       sc0),
        q6_lo2_centered_h2_unpack(lo2_1,       sc1),
        q6_lo2_centered_h2_unpack(lo2_0 >> 2,  sc0),
        q6_lo2_centered_h2_unpack(lo2_1 >> 2,  sc1),
        xv0.x, xv0.y);
    mma_m16n8k16_f16(d,
        q6_lo2_centered_h2_unpack(lo2_0 >> 4,  sc0),
        q6_lo2_centered_h2_unpack(lo2_1 >> 4,  sc1),
        q6_lo2_centered_h2_unpack(lo2_0 >> 6,  sc0),
        q6_lo2_centered_h2_unpack(lo2_1 >> 6,  sc1),
        xv0.z, xv0.w);
    mma_m16n8k16_f16(d,
        q6_lo2_centered_h2_unpack(lo2_0 >> 8,  sc0),
        q6_lo2_centered_h2_unpack(lo2_1 >> 8,  sc1),
        q6_lo2_centered_h2_unpack(lo2_0 >> 10, sc0),
        q6_lo2_centered_h2_unpack(lo2_1 >> 10, sc1),
        xv1.x, xv1.y);
    mma_m16n8k16_f16(d,
        q6_lo2_centered_h2_unpack(lo2_0 >> 12, sc0),
        q6_lo2_centered_h2_unpack(lo2_1 >> 12, sc1),
        q6_lo2_centered_h2_unpack(lo2_0 >> 14, sc0),
        q6_lo2_centered_h2_unpack(lo2_1 >> 14, sc1),
        xv1.z, xv1.w);
}

__device__ __forceinline__ uint16_t f32_to_f16_round_up_safe(float v) {
    if (isnan(v) || v > 65504.0f) return 0x7C00u;  // +inf: always survives
    if (v < -65504.0f) {
        const __half h = __float2half_rn(-65504.0f);
        return *reinterpret_cast<const uint16_t*>(&h);
    }
    const __half h = __float2half_ru(v);
    return *reinterpret_cast<const uint16_t*>(&h);
}

// Repack chunk of Q6Block1024Pod -> Q6ScreenBlock1024Pod (hi4+gs) + Q6Lo2Block1024Pod (lo2_pair).
// Grid: (chunk_rows, nblk), Block: 64 threads (1 thread per 16-weight chunk).
__global__ void q6_repack_chunk_kernel(const Q6Block1024Pod* __restrict__ src_blks,
                                       Q6ScreenBlock1024Pod* __restrict__ dst_p0,
                                       Q6Lo2Block1024Pod* __restrict__ dst_p1,
                                       uint32_t chunk_rows,
                                       uint32_t nblk) {
    const uint32_t r = blockIdx.x;
    const uint32_t blk = blockIdx.y;
    if (r >= chunk_rows || blk >= nblk) return;
    const uint32_t chk = threadIdx.x;  // 0..63
    const size_t bidx = static_cast<size_t>(r) * nblk + blk;
    const Q6Block1024Pod* sp = src_blks + bidx;
    Q6ScreenBlock1024Pod* p0 = dst_p0 + bidx;
    Q6Lo2Block1024Pod* p1 = dst_p1 + bidx;

    const uint32_t p = chk >> 3;
    const uint32_t q_half = (chk >> 2) & 1u;
    const uint32_t c = chk & 3u;
    const uint2 lo = sp->lo[chk];
    const uint2 hi_pair = sp->hi_pair[p * 4u + c];
    const uint32_t hi_w = q_half ? hi_pair.y : hi_pair.x;

    uint32_t hi4_x = 0u, hi4_y = 0u, lo2_w = 0u;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t ue0 = ((lo.x >> (j * 4u)) & 0xFu) | (((hi_w >> (j * 2u)) & 3u) << 4);
        const uint32_t uo0 = ((lo.x >> (16u + j * 4u)) & 0xFu) | (((hi_w >> (16u + j * 2u)) & 3u) << 4);
        const uint32_t ue1 = ((lo.y >> (j * 4u)) & 0xFu) | (((hi_w >> (8u + j * 2u)) & 3u) << 4);
        const uint32_t uo1 = ((lo.y >> (16u + j * 4u)) & 0xFu) | (((hi_w >> (24u + j * 2u)) & 3u) << 4);
        hi4_x |= (((ue0 >> 2) & 0xFu) << (j * 4u)) | (((uo0 >> 2) & 0xFu) << (16u + j * 4u));
        hi4_y |= (((ue1 >> 2) & 0xFu) << (j * 4u)) | (((uo1 >> 2) & 0xFu) << (16u + j * 4u));
        lo2_w |= ((ue0 & 3u) << (j * 2u)) | ((uo0 & 3u) << (16u + j * 2u)) |
                 ((ue1 & 3u) << (8u + j * 2u)) | ((uo1 & 3u) << (24u + j * 2u));
    }

    p0->hi4[chk] = make_uint2(hi4_x, hi4_y);
    __shared__ uint32_t s_lo2[64];
    s_lo2[chk] = lo2_w;
    __syncthreads();

    if (chk < 32u) {
        p0->gs[chk] = sp->gs[chk];
        const uint32_t p2 = chk >> 2;
        const uint32_t c2 = chk & 3u;
        p1->lo2_pair[chk] = make_uint2(s_lo2[p2 * 8u + c2], s_lo2[p2 * 8u + 4u + c2]);
    }
}

// Single-token bit-plane Q6 GEMV (exact fallback for forward_token / prefill / copy_logits).
__global__ void gemv_q6_bp_warp_kernel(const Q6ScreenBlock1024Pod* __restrict__ p0_base,
                                       const Q6Lo2Block1024Pod* __restrict__ p1_base,
                                       const float* __restrict__ r_scales,
                                       const float* __restrict__ x,
                                       float* __restrict__ y,
                                       uint32_t rows,
                                       uint32_t cols) {
    const uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t nblk = cols >> 10;
    const Q6ScreenBlock1024Pod* row_p0 = p0_base + static_cast<size_t>(row) * nblk;
    const Q6Lo2Block1024Pod* row_p1 = p1_base + static_cast<size_t>(row) * nblk;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    auto dot4_bp = [](uint32_t hi4_w, uint32_t lo2_w, uint32_t j0, uint32_t lo_base, float4 xv) -> float {
        const float q0 = static_cast<float>(static_cast<int>((((hi4_w >> (j0 * 4u)) & 0xFu) << 2) | ((lo2_w >> (lo_base + j0 * 2u)) & 3u)) - 32);
        const float q1 = static_cast<float>(static_cast<int>((((hi4_w >> (16u + j0 * 4u)) & 0xFu) << 2) | ((lo2_w >> (16u + lo_base + j0 * 2u)) & 3u)) - 32);
        const float q2 = static_cast<float>(static_cast<int>((((hi4_w >> ((j0 + 1u) * 4u)) & 0xFu) << 2) | ((lo2_w >> (lo_base + (j0 + 1u) * 2u)) & 3u)) - 32);
        const float q3 = static_cast<float>(static_cast<int>((((hi4_w >> (16u + (j0 + 1u) * 4u)) & 0xFu) << 2) | ((lo2_w >> (16u + lo_base + (j0 + 1u) * 2u)) & 3u)) - 32);
        return fmaf(q0, xv.x, fmaf(q1, xv.y, fmaf(q2, xv.z, q3 * xv.w)));
    };

    float acc = 0.0f;
    for (uint32_t blk = 0; blk < nblk; ++blk) {
        const Q6ScreenBlock1024Pod* bp0 = row_p0 + blk;
        const Q6Lo2Block1024Pod* bp1 = row_p1 + blk;
        const uint32_t p = lane >> 2;
        const uint32_t c = lane & 3u;
        const uint2 lo01 = bp1->lo2_pair[lane];
        const uint32_t gs_w = reinterpret_cast<const uint32_t*>(bp0->gs)[p];
        const float gs0 = ue4m3_to_f32(static_cast<uint8_t>((gs_w >> ((c >> 1) * 8u)) & 0xFFu));
        const float gs1 = ue4m3_to_f32(static_cast<uint8_t>((gs_w >> ((2u + (c >> 1)) * 8u)) & 0xFFu));

        const uint2 h0 = bp0->hi4[p * 8u + c];
        const uint32_t xb0 = (blk * 64u + p * 8u + c) * 4u;
        float d0 = dot4_bp(h0.x, lo01.x, 0u, 0u, x4[xb0 + 0u]) + dot4_bp(h0.x, lo01.x, 2u, 0u, x4[xb0 + 1u]) +
                   dot4_bp(h0.y, lo01.x, 0u, 8u, x4[xb0 + 2u]) + dot4_bp(h0.y, lo01.x, 2u, 8u, x4[xb0 + 3u]);
        acc = fmaf(d0, gs0, acc);

        const uint2 h1 = bp0->hi4[p * 8u + 4u + c];
        const uint32_t xb1 = xb0 + 16u;
        float d1 = dot4_bp(h1.x, lo01.y, 0u, 0u, x4[xb1 + 0u]) + dot4_bp(h1.x, lo01.y, 2u, 0u, x4[xb1 + 1u]) +
                   dot4_bp(h1.y, lo01.y, 0u, 8u, x4[xb1 + 2u]) + dot4_bp(h1.y, lo01.y, 2u, 8u, x4[xb1 + 3u]);
        acc = fmaf(d1, gs1, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0u) y[row] = acc * r_scales[row];
}

// Batched bit-plane Q6 FP16 TC GEMV (0-ULP identical to gemv_q6_tc_batch8_small_kernel).
__global__ void __launch_bounds__(128)
gemv_q6_bp_tc_batch8_small_kernel(const Q6ScreenBlock1024Pod* __restrict__ p0_base,
                                  const Q6Lo2Block1024Pod* __restrict__ p1_base,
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

    const uint32_t nblk = cols >> 10;
    const Q6ScreenBlock1024Pod* p0_r0 = p0_base + static_cast<size_t>(r0_s) * nblk;
    const Q6ScreenBlock1024Pod* p0_r1 = p0_base + static_cast<size_t>(r1_s) * nblk;
    const Q6Lo2Block1024Pod* p1_r0 = p1_base + static_cast<size_t>(r0_s) * nblk;
    const Q6Lo2Block1024Pod* p1_r1 = p1_base + static_cast<size_t>(r1_s) * nblk;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    ::extensa::pdl_wait();

    for (uint32_t blk = 0; blk < nblk; ++blk) {
        const Q6ScreenBlock1024Pod* bp0 = p0_r0 + blk;
        const Q6ScreenBlock1024Pod* bp1 = p0_r1 + blk;
        const Q6Lo2Block1024Pod* lp0 = p1_r0 + blk;
        const Q6Lo2Block1024Pod* lp1 = p1_r1 + blk;
        const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
        const uint2 gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];

        for (uint32_t p = warp; p < 8u; p += 4u) {
            const uint32_t src_lane = (g << 2) | (p >> 1);
            const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
            const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
            const uint2 lo0_ab = lp0->lo2_pair[p * 4u + c];
            const uint2 lo1_ab = lp1->lo2_pair[p * 4u + c];
            const uint2 hi0_a = bp0->hi4[p * 8u + c];
            const uint2 hi1_a = bp1->hi4[p * 8u + c];
            const uint2 hi0_b = bp0->hi4[p * 8u + 4u + c];
            const uint2 hi1_b = bp1->hi4[p * 8u + 4u + c];

            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u, xv0, xv1);
                const uint32_t sh = (c >> 1) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_bp_chunk16(d, hi0_a, lo0_ab.x, sc0, hi1_a, lo1_ab.x, sc1, xv0, xv1);
            }
            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u, xv0, xv1);
                const uint32_t sh = (2u + (c >> 1)) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_bp_chunk16(d, hi0_b, lo0_ab.y, sc0, hi1_b, lo1_ab.y, sc1, xv0, xv1);
            }
        }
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

// Gather bit-plane Q6 FP16 TC GEMV (for DFlash2 dynamic supplement inside draft_graph_exec_).
__global__ void __launch_bounds__(128)
gemv_q6_bp_tc_batch8_gather_kernel(const Q6ScreenBlock1024Pod* __restrict__ p0_base,
                                   const Q6Lo2Block1024Pod* __restrict__ p1_base,
                                   const float* __restrict__ r_scales,
                                   const int32_t* __restrict__ row_ids,
                                   const uint32_t* __restrict__ n_rows_dev,
                                   const float* __restrict__ x,
                                   float* __restrict__ y,
                                   uint32_t batch,
                                   uint32_t max_rows,
                                   uint32_t total_rows,
                                   uint32_t cols) {
    ::extensa::pdl_wait();
    const uint32_t n_rows = min(max_rows, *n_rows_dev);
    const uint32_t row0 = blockIdx.x * 16u;
    if (row0 >= n_rows) {
        ::extensa::pdl_trigger();
        return;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < n_rows);
    const bool r1_ok = (r1 < n_rows);
    const int32_t id0 = r0_ok ? row_ids[r0] : 0;
    const int32_t id1 = r1_ok ? row_ids[r1] : 0;
    const uint32_t r0_s = (id0 >= 0 && static_cast<uint32_t>(id0) < total_rows) ? static_cast<uint32_t>(id0) : 0u;
    const uint32_t r1_s = (id1 >= 0 && static_cast<uint32_t>(id1) < total_rows) ? static_cast<uint32_t>(id1) : 0u;

    const uint32_t nblk = cols >> 10;
    const Q6ScreenBlock1024Pod* p0_r0 = p0_base + static_cast<size_t>(r0_s) * nblk;
    const Q6ScreenBlock1024Pod* p0_r1 = p0_base + static_cast<size_t>(r1_s) * nblk;
    const Q6Lo2Block1024Pod* p1_r0 = p1_base + static_cast<size_t>(r0_s) * nblk;
    const Q6Lo2Block1024Pod* p1_r1 = p1_base + static_cast<size_t>(r1_s) * nblk;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t blk = 0; blk < nblk; ++blk) {
        const Q6ScreenBlock1024Pod* bp0 = p0_r0 + blk;
        const Q6ScreenBlock1024Pod* bp1 = p0_r1 + blk;
        const Q6Lo2Block1024Pod* lp0 = p1_r0 + blk;
        const Q6Lo2Block1024Pod* lp1 = p1_r1 + blk;
        const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
        const uint2 gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];

        for (uint32_t p = warp; p < 8u; p += 4u) {
            const uint32_t src_lane = (g << 2) | (p >> 1);
            const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
            const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
            const uint2 lo0_ab = lp0->lo2_pair[p * 4u + c];
            const uint2 lo1_ab = lp1->lo2_pair[p * 4u + c];
            const uint2 hi0_a = bp0->hi4[p * 8u + c];
            const uint2 hi1_a = bp1->hi4[p * 8u + c];
            const uint2 hi0_b = bp0->hi4[p * 8u + 4u + c];
            const uint2 hi1_b = bp1->hi4[p * 8u + 4u + c];

            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u, xv0, xv1);
                const uint32_t sh = (c >> 1) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_bp_chunk16(d, hi0_a, lo0_ab.x, sc0, hi1_a, lo1_ab.x, sc1, xv0, xv1);
            }
            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u, xv0, xv1);
                const uint32_t sh = (2u + (c >> 1)) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_bp_chunk16(d, hi0_b, lo0_ab.y, sc0, hi1_b, lo1_ab.y, sc1, xv0, xv1);
            }
        }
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
            const float sc0 = r_scales[r0_s];
            if (col0 < batch)
                y[static_cast<size_t>(col0) * max_rows + r0] =
                    (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0;
            if (col1 < batch)
                y[static_cast<size_t>(col1) * max_rows + r0] =
                    (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0;
        }
        if (r1_ok) {
            const float sc1 = r_scales[r1_s];
            if (col0 < batch)
                y[static_cast<size_t>(col0) * max_rows + r1] =
                    (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1;
            if (col1 < batch)
                y[static_cast<size_t>(col1) * max_rows + r1] =
                    (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1;
        }
    }
    ::extensa::pdl_trigger();
}

// Full unscreened bit-plane Q6 lm_head argmax (for EXTENSA_SCREENED_LMHEAD=0 parity & A/B testing).
__global__ void __launch_bounds__(128)
gemv_q6_bp_lmhead_argmax_tile16_kernel(const Q6ScreenBlock1024Pod* __restrict__ p0_base,
                                       const Q6Lo2Block1024Pod* __restrict__ p1_base,
                                       const float* __restrict__ r_scales,
                                       const float* __restrict__ x,
                                       uint64_t* __restrict__ cta_best,
                                       uint32_t batch,
                                       uint32_t rows,
                                       uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;

    const uint32_t row0 = blockIdx.x * 16u;
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

    const uint32_t nblk = cols >> 10;
    const Q6ScreenBlock1024Pod* p0_r0 = p0_base + static_cast<size_t>(r0_s) * nblk;
    const Q6ScreenBlock1024Pod* p0_r1 = p0_base + static_cast<size_t>(r1_s) * nblk;
    const Q6Lo2Block1024Pod* p1_r0 = p1_base + static_cast<size_t>(r0_s) * nblk;
    const Q6Lo2Block1024Pod* p1_r1 = p1_base + static_cast<size_t>(r1_s) * nblk;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t blk = 0; blk < nblk; ++blk) {
        const Q6ScreenBlock1024Pod* bp0 = p0_r0 + blk;
        const Q6ScreenBlock1024Pod* bp1 = p0_r1 + blk;
        const Q6Lo2Block1024Pod* lp0 = p1_r0 + blk;
        const Q6Lo2Block1024Pod* lp1 = p1_r1 + blk;
        const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
        const uint2 gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];

        for (uint32_t p = warp; p < 8u; p += 4u) {
            const uint32_t src_lane = (g << 2) | (p >> 1);
            const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
            const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
            const uint2 lo0_ab = lp0->lo2_pair[p * 4u + c];
            const uint2 lo1_ab = lp1->lo2_pair[p * 4u + c];
            const uint2 hi0_a = bp0->hi4[p * 8u + c];
            const uint2 hi1_a = bp1->hi4[p * 8u + c];
            const uint2 hi0_b = bp0->hi4[p * 8u + 4u + c];
            const uint2 hi1_b = bp1->hi4[p * 8u + 4u + c];

            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u, xv0, xv1);
                const uint32_t sh = (c >> 1) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_bp_chunk16(d, hi0_a, lo0_ab.x, sc0, hi1_a, lo1_ab.x, sc1, xv0, xv1);
            }
            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u, xv0, xv1);
                const uint32_t sh = (2u + (c >> 1)) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_bp_chunk16(d, hi0_b, lo0_ab.y, sc0, hi1_b, lo1_ab.y, sc1, xv0, xv1);
            }
        }
    }

    __shared__ float s_red[4][16][8];
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    s_red[warp][g + 8u][col0] = d[2];
    s_red[warp][g + 8u][col1] = d[3];
    __syncthreads();

    if (warp == 0u) {
        uint64_t best0 = 0ull;
        uint64_t best1 = 0ull;
        if (r0_ok) {
            const float sc0 = r_scales[r0];
            if (col0 < batch) {
                best0 = q6_lmhead_order_key(
                    (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0, r0);
            }
            if (col1 < batch) {
                best1 = q6_lmhead_order_key(
                    (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0, r0);
            }
        }
        if (r1_ok) {
            const float sc1 = r_scales[r1];
            if (col0 < batch) {
                const uint64_t k = q6_lmhead_order_key(
                    (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1, r1);
                if (k > best0) best0 = k;
            }
            if (col1 < batch) {
                const uint64_t k = q6_lmhead_order_key(
                    (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1, r1);
                if (k > best1) best1 = k;
            }
        }
#pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            const uint64_t o0 = __shfl_xor_sync(0xffffffffu, best0, off, 32);
            const uint64_t o1 = __shfl_xor_sync(0xffffffffu, best1, off, 32);
            if (o0 > best0) best0 = o0;
            if (o1 > best1) best1 = o1;
        }
        if (g == 0u) {
            if (col0 < batch) cta_best[static_cast<size_t>(col0) * gridDim.x + blockIdx.x] = best0;
            if (col1 < batch) cta_best[static_cast<size_t>(col1) * gridDim.x + blockIdx.x] = best1;
        }
    }
}

// Full unscreened bit-plane Q6 lm_head top-K (for EXTENSA_SCREENED_LMHEAD=0 parity & A/B testing).
template <bool StreamHints, bool PdlV2>
__global__ void __launch_bounds__(128, 4)
gemv_q6_bp_lmhead_topk_persistent_kernel(const Q6ScreenBlock1024Pod* __restrict__ p0_base,
                                         const Q6Lo2Block1024Pod* __restrict__ p1_base,
                                         const float* __restrict__ r_scales,
                                         const uint16_t* __restrict__ x_f16,
                                         uint64_t* __restrict__ cta_topk,
                                         uint32_t batch,
                                         uint32_t top_k,
                                         uint32_t rows,
                                         uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    const uint32_t nblk = cols >> 10;
    const uint32_t row_stride = gridDim.x * 16u;
    const uint64_t pol = stream_evict_policy<StreamHints>();

    __shared__ float s_red[4][16][8];
    __shared__ uint64_t s_cand[8][128];
    __shared__ uint32_t s_cnt[8];
    __shared__ uint64_t s_thresh[8];
    __shared__ uint32_t s_need_compact;

    if (tid < 8u) {
        s_cnt[tid] = 0u;
        s_thresh[tid] = 0ull;
    }
    if (tid == 0u) s_need_compact = 0u;
    if constexpr (PdlV2) ::extensa::pdl_wait();
    const uint16_t* xf16_coh = PdlV2 ? pdl_coherent(x_f16) : x_f16;
    __syncthreads();

    const uint32_t start_row = blockIdx.x * 16u;
    const uint32_t my_steps = (start_row < rows) ? ((rows - start_row + row_stride - 1u) / row_stride) : 0u;
    const uint32_t c_lane_mask = 0x11111111u << c;
    const uint32_t lower_lane_mask = (1u << lane) - 1u;

    for (uint32_t step = 0u; step < my_steps; ++step) {
        const uint32_t row0 = start_row + step * row_stride;
        const uint32_t r0 = row0 + g;
        const uint32_t r1 = row0 + g + 8u;
        const bool r0_ok = (r0 < rows);
        const bool r1_ok = (r1 < rows);
        const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
        const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

        const Q6ScreenBlock1024Pod* p0_r0 = p0_base + static_cast<size_t>(r0_s) * nblk;
        const Q6ScreenBlock1024Pod* p0_r1 = p0_base + static_cast<size_t>(r1_s) * nblk;
        const Q6Lo2Block1024Pod* p1_r0 = p1_base + static_cast<size_t>(r0_s) * nblk;
        const Q6Lo2Block1024Pod* p1_r1 = p1_base + static_cast<size_t>(r1_s) * nblk;

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t blk = 0; blk < nblk; ++blk) {
            const Q6ScreenBlock1024Pod* bp0 = p0_r0 + blk;
            const Q6ScreenBlock1024Pod* bp1 = p0_r1 + blk;
            const Q6Lo2Block1024Pod* lp0 = p1_r0 + blk;
            const Q6Lo2Block1024Pod* lp1 = p1_r1 + blk;
            const uint2 gs0_lane = ld_w_u2<StreamHints>(reinterpret_cast<const uint2*>(bp0->gs) + c, pol);
            const uint2 gs1_lane = ld_w_u2<StreamHints>(reinterpret_cast<const uint2*>(bp1->gs) + c, pol);

            for (uint32_t p = warp; p < 8u; p += 4u) {
                const uint32_t src_lane = (g << 2) | (p >> 1);
                const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
                const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
                const uint2 lo0_ab = ld_w_u2<StreamHints>(lp0->lo2_pair + p * 4u + c, pol);
                const uint2 lo1_ab = ld_w_u2<StreamHints>(lp1->lo2_pair + p * 4u + c, pol);
                const uint2 hi0_a = ld_w_u2<StreamHints>(bp0->hi4 + p * 8u + c, pol);
                const uint2 hi1_a = ld_w_u2<StreamHints>(bp1->hi4 + p * 8u + c, pol);
                const uint2 hi0_b = ld_w_u2<StreamHints>(bp0->hi4 + p * 8u + 4u + c, pol);
                const uint2 hi1_b = ld_w_u2<StreamHints>(bp1->hi4 + p * 8u + 4u + c, pol);

                {
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) {
                        const uint16_t* xp = xf16_coh + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u;
                        xv0 = PdlV2 ? ld_coherent_u4(xp) : reinterpret_cast<const uint4*>(xp)[0];
                        xv1 = PdlV2 ? ld_coherent_u4(xp + 8u) : reinterpret_cast<const uint4*>(xp)[1];
                    }
                    const uint32_t sh = (c >> 1) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_bp_chunk16(d, hi0_a, lo0_ab.x, sc0, hi1_a, lo1_ab.x, sc1, xv0, xv1);
                }
                {
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) {
                        const uint16_t* xp = xf16_coh + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u;
                        xv0 = PdlV2 ? ld_coherent_u4(xp) : reinterpret_cast<const uint4*>(xp)[0];
                        xv1 = PdlV2 ? ld_coherent_u4(xp + 8u) : reinterpret_cast<const uint4*>(xp)[1];
                    }
                    const uint32_t sh = (2u + (c >> 1)) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_bp_chunk16(d, hi0_b, lo0_ab.y, sc0, hi1_b, lo1_ab.y, sc1, xv0, xv1);
                }
            }
        }

        s_red[warp][g][col0] = d[0];
        s_red[warp][g][col1] = d[1];
        s_red[warp][g + 8u][col0] = d[2];
        s_red[warp][g + 8u][col1] = d[3];
        __syncthreads();

        if (warp == 0u) {
            const float sc0 = r0_ok ? r_scales[r0] : 0.0f;
            const float sc1 = r1_ok ? r_scales[r1] : 0.0f;
            const uint64_t th0 = (col0 < batch) ? s_thresh[col0] : ~0ull;
            const uint64_t th1 = (col1 < batch) ? s_thresh[col1] : ~0ull;

            uint64_t k00 = 0ull, k01 = 0ull, k10 = 0ull, k11 = 0ull;
            bool p00 = false, p01 = false, p10 = false, p11 = false;
            if (r0_ok) {
                if (col0 < batch) {
                    const float v = (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0;
                    k00 = q6_lmhead_order_key(v, r0);
                    p00 = (k00 > th0);
                }
                if (col1 < batch) {
                    const float v = (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0;
                    k01 = q6_lmhead_order_key(v, r0);
                    p01 = (k01 > th1);
                }
            }
            if (r1_ok) {
                if (col0 < batch) {
                    const float v = (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1;
                    k10 = q6_lmhead_order_key(v, r1);
                    p10 = (k10 > th0);
                }
                if (col1 < batch) {
                    const float v = (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1;
                    k11 = q6_lmhead_order_key(v, r1);
                    p11 = (k11 > th1);
                }
            }

            const uint32_t m00 = __ballot_sync(0xffffffffu, p00) & c_lane_mask;
            const uint32_t m10 = __ballot_sync(0xffffffffu, p10) & c_lane_mask;
            const uint32_t m01 = __ballot_sync(0xffffffffu, p01) & c_lane_mask;
            const uint32_t m11 = __ballot_sync(0xffffffffu, p11) & c_lane_mask;
            if ((m00 | m10) && col0 < batch) {
                const uint32_t base = s_cnt[col0];
                const uint32_t n00 = __popc(m00);
                const uint32_t n10 = __popc(m10);
                if (p00) s_cand[col0][base + __popc(m00 & lower_lane_mask)] = k00;
                if (p10) s_cand[col0][base + n00 + __popc(m10 & lower_lane_mask)] = k10;
                if (g == 0u) {
                    const uint32_t nc = base + n00 + n10;
                    s_cnt[col0] = nc;
                    if (nc >= 112u) s_need_compact = 1u;
                }
            }
            if ((m01 | m11) && col1 < batch) {
                const uint32_t base = s_cnt[col1];
                const uint32_t n01 = __popc(m01);
                const uint32_t n11 = __popc(m11);
                if (p01) s_cand[col1][base + __popc(m01 & lower_lane_mask)] = k01;
                if (p11) s_cand[col1][base + n01 + __popc(m11 & lower_lane_mask)] = k11;
                if (g == 0u) {
                    const uint32_t nc = base + n01 + n11;
                    s_cnt[col1] = nc;
                    if (nc >= 112u) s_need_compact = 1u;
                }
            }
        }
        __syncthreads();

        if (s_need_compact) {
            for (uint32_t b = 0u; b < batch; ++b) {
                const uint32_t cnt = s_cnt[b];
                if (cnt > top_k) {
                    if (tid >= cnt) s_cand[b][tid] = 0ull;
                    __syncthreads();
                    bitonic_sort_128_desc_128t(s_cand[b], tid);
                    if (tid == 0u) {
                        s_cnt[b] = top_k;
                        s_thresh[b] = s_cand[b][top_k - 1u];
                    }
                    __syncthreads();
                }
            }
            if (tid == 0u) s_need_compact = 0u;
            __syncthreads();
        }
    }

    for (uint32_t b = 0u; b < batch; ++b) {
        const uint32_t cnt = s_cnt[b];
        if (tid >= cnt) s_cand[b][tid] = 0ull;
        __syncthreads();
        bitonic_sort_128_desc_128t(s_cand[b], tid);
        if (tid < top_k) {
            cta_topk[(static_cast<size_t>(b) * gridDim.x + blockIdx.x) * top_k + tid] = s_cand[b][tid];
        }
        __syncthreads();
    }
    if constexpr (PdlV2) ::extensa::pdl_trigger();
}

// -----------------------------------------------------------------------------
// Stage 0: Pre-convert x[B, cols] -> clamped FP16 x_f16 and per-32-group sum/abs_sum
// Grid: batch, Block: 128 threads (4 warps, each warp handles 1 exact 32-element group/iter).
// -----------------------------------------------------------------------------
__global__ void q6_screen_prep_x_kernel(const float* __restrict__ x,
                                        uint16_t* __restrict__ x_f16,
                                        float* __restrict__ x_gsum,
                                        float* __restrict__ x_gabs,
                                        uint32_t* __restrict__ n_union_dev,
                                        uint32_t cols) {
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t ngrp = cols >> 5;

    if (b == 0u && tid == 0u) *n_union_dev = 0u;

    for (uint32_t gr = warp; gr < ngrp; gr += 4u) {
        const uint32_t k = gr * 32u + lane;
        const float val = x[static_cast<size_t>(b) * cols + k];
        const float vc = fminf(fmaxf(val, -65504.0f), 65504.0f);
        const __half h = __float2half_rn(vc);
        x_f16[static_cast<size_t>(b) * cols + k] = *reinterpret_cast<const uint16_t*>(&h);
        const float vh = __half2float(h);
        const float gs = warp_sum(vh);
        const float ga = warp_sum(fabsf(vh));
        if (lane == 0u) {
            x_gsum[static_cast<size_t>(b) * ngrp + gr] = 1.5f * gs;
            // 1.5625 = 1.5 (exact 2-bit residual half-width) + 0.0625 (provable bound on FP16 unpack + FP32 accum error)
            x_gabs[static_cast<size_t>(b) * ngrp + gr] = 1.5625f * ga;
        }
    }
}

// -----------------------------------------------------------------------------
// Stage 1A: Pass 1 Screened Greedy Argmax (reads ONLY Plane 0: hi4 + gs = 68% of bytes!)
// Writes sector-coalesced ub_f16[b, r] (rounded UP) and tracks per-CTA best centre & best lower bound.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 4)
q6_screen_pass1_argmax_kernel(const Q6ScreenBlock1024Pod* __restrict__ p0_base,
                              const float* __restrict__ r_scales,
                              const uint16_t* __restrict__ x_f16,
                              const float* __restrict__ x_gsum,
                              const float* __restrict__ x_gabs,
                              uint16_t* __restrict__ ub_f16,
                              uint64_t* __restrict__ cta_best_c,
                              uint64_t* __restrict__ cta_best_lb,
                              uint32_t batch,
                              uint32_t rows,
                              uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    const uint32_t nblk = cols >> 10;
    const uint32_t ngrp = cols >> 5;
    const uint32_t row_stride = gridDim.x * 16u;

    __shared__ float s_xgsum[8][64];
    __shared__ float s_xgabs[8][64];
    __shared__ float s_red_c[4][16][8];
    __shared__ float s_red_m[4][16][8];

    const bool use_smem_g = (ngrp <= 64u);
    if (use_smem_g) {
        const uint32_t tot = batch * ngrp;
        for (uint32_t idx = tid; idx < tot; idx += 128u) {
            const uint32_t b = idx / ngrp;
            const uint32_t gr = idx - b * ngrp;
            s_xgsum[b][gr] = x_gsum[idx];
            s_xgabs[b][gr] = x_gabs[idx];
        }
        __syncthreads();
    }

    uint64_t best_c0 = 0ull, best_c1 = 0ull;
    uint64_t best_lb0 = 0ull, best_lb1 = 0ull;

    const uint32_t start_row = blockIdx.x * 16u;
    const uint32_t my_steps = (start_row < rows) ? ((rows - start_row + row_stride - 1u) / row_stride) : 0u;

    for (uint32_t step = 0u; step < my_steps; ++step) {
        const uint32_t row0 = start_row + step * row_stride;
        const uint32_t r0 = row0 + g;
        const uint32_t r1 = row0 + g + 8u;
        const bool r0_ok = (r0 < rows);
        const bool r1_ok = (r1 < rows);
        const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
        const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

        const Q6ScreenBlock1024Pod* p0_r0 = p0_base + static_cast<size_t>(r0_s) * nblk;
        const Q6ScreenBlock1024Pod* p0_r1 = p0_base + static_cast<size_t>(r1_s) * nblk;

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float m[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (uint32_t blk = 0; blk < nblk; ++blk) {
            const Q6ScreenBlock1024Pod* bp0 = p0_r0 + blk;
            const Q6ScreenBlock1024Pod* bp1 = p0_r1 + blk;
            const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
            const uint2 gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];

            for (uint32_t p = warp; p < 8u; p += 4u) {
                const uint32_t src_lane = (g << 2) | (p >> 1);
                const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
                const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
                const uint2 hi0_a = bp0->hi4[p * 8u + c];
                const uint2 hi1_a = bp1->hi4[p * 8u + c];
                const uint2 hi0_b = bp0->hi4[p * 8u + 4u + c];
                const uint2 hi1_b = bp1->hi4[p * 8u + 4u + c];

                {
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) {
                        const uint4* xp = reinterpret_cast<const uint4*>(
                            x_f16 + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u);
                        xv0 = xp[0];
                        xv1 = xp[1];
                    }
                    const uint32_t sh = (c >> 1) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_hi4_chunk16(d, hi0_a, sc0, hi1_a, sc1, xv0, xv1);
                }
                {
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) {
                        const uint4* xp = reinterpret_cast<const uint4*>(
                            x_f16 + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u);
                        xv0 = xp[0];
                        xv1 = xp[1];
                    }
                    const uint32_t sh = (2u + (c >> 1)) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_hi4_chunk16(d, hi0_b, sc0, hi1_b, sc1, xv0, xv1);
                }

                // Accumulate exact 4-group bias into d[0..3] and margin into m[0..3]
                const uint32_t gbase = blk * 32u + p * 4u;
                const float g0_0 = fp8_e4m3_to_f32(static_cast<uint8_t>(gs0_p & 0xFFu));
                const float g0_1 = fp8_e4m3_to_f32(static_cast<uint8_t>((gs0_p >> 8) & 0xFFu));
                const float g0_2 = fp8_e4m3_to_f32(static_cast<uint8_t>((gs0_p >> 16) & 0xFFu));
                const float g0_3 = fp8_e4m3_to_f32(static_cast<uint8_t>((gs0_p >> 24) & 0xFFu));
                const float g1_0 = fp8_e4m3_to_f32(static_cast<uint8_t>(gs1_p & 0xFFu));
                const float g1_1 = fp8_e4m3_to_f32(static_cast<uint8_t>((gs1_p >> 8) & 0xFFu));
                const float g1_2 = fp8_e4m3_to_f32(static_cast<uint8_t>((gs1_p >> 16) & 0xFFu));
                const float g1_3 = fp8_e4m3_to_f32(static_cast<uint8_t>((gs1_p >> 24) & 0xFFu));

                if (col0 < batch) {
                    const float* gs_p = use_smem_g ? (s_xgsum[col0] + gbase) : (x_gsum + static_cast<size_t>(col0) * ngrp + gbase);
                    const float* ga_p = use_smem_g ? (s_xgabs[col0] + gbase) : (x_gabs + static_cast<size_t>(col0) * ngrp + gbase);
                    const float s0 = gs_p[0], s1 = gs_p[1], s2 = gs_p[2], s3 = gs_p[3];
                    const float a0 = ga_p[0], a1 = ga_p[1], a2 = ga_p[2], a3 = ga_p[3];
                    d[0] = fmaf(g0_0, s0, fmaf(g0_1, s1, fmaf(g0_2, s2, fmaf(g0_3, s3, d[0]))));
                    d[2] = fmaf(g1_0, s0, fmaf(g1_1, s1, fmaf(g1_2, s2, fmaf(g1_3, s3, d[2]))));
                    m[0] = fmaf(fabsf(g0_0), a0, fmaf(fabsf(g0_1), a1, fmaf(fabsf(g0_2), a2, fmaf(fabsf(g0_3), a3, m[0]))));
                    m[2] = fmaf(fabsf(g1_0), a0, fmaf(fabsf(g1_1), a1, fmaf(fabsf(g1_2), a2, fmaf(fabsf(g1_3), a3, m[2]))));
                }
                if (col1 < batch) {
                    const float* gs_p = use_smem_g ? (s_xgsum[col1] + gbase) : (x_gsum + static_cast<size_t>(col1) * ngrp + gbase);
                    const float* ga_p = use_smem_g ? (s_xgabs[col1] + gbase) : (x_gabs + static_cast<size_t>(col1) * ngrp + gbase);
                    const float s0 = gs_p[0], s1 = gs_p[1], s2 = gs_p[2], s3 = gs_p[3];
                    const float a0 = ga_p[0], a1 = ga_p[1], a2 = ga_p[2], a3 = ga_p[3];
                    d[1] = fmaf(g0_0, s0, fmaf(g0_1, s1, fmaf(g0_2, s2, fmaf(g0_3, s3, d[1]))));
                    d[3] = fmaf(g1_0, s0, fmaf(g1_1, s1, fmaf(g1_2, s2, fmaf(g1_3, s3, d[3]))));
                    m[1] = fmaf(fabsf(g0_0), a0, fmaf(fabsf(g0_1), a1, fmaf(fabsf(g0_2), a2, fmaf(fabsf(g0_3), a3, m[1]))));
                    m[3] = fmaf(fabsf(g1_0), a0, fmaf(fabsf(g1_1), a1, fmaf(fabsf(g1_2), a2, fmaf(fabsf(g1_3), a3, m[3]))));
                }
            }
        }

        s_red_c[warp][g][col0] = d[0];
        s_red_c[warp][g][col1] = d[1];
        s_red_c[warp][g + 8u][col0] = d[2];
        s_red_c[warp][g + 8u][col1] = d[3];
        s_red_m[warp][g][col0] = m[0];
        s_red_m[warp][g][col1] = m[1];
        s_red_m[warp][g + 8u][col0] = m[2];
        s_red_m[warp][g + 8u][col1] = m[3];
        __syncthreads();

        if (warp == 0u) {
            if (r0_ok) {
                const float sc0 = r_scales[r0];
                const float asc0 = fabsf(sc0);
                if (col0 < batch) {
                    const float cv = (s_red_c[0][g][col0] + s_red_c[1][g][col0] + s_red_c[2][g][col0] + s_red_c[3][g][col0]) * sc0;
                    const float mv = (s_red_m[0][g][col0] + s_red_m[1][g][col0] + s_red_m[2][g][col0] + s_red_m[3][g][col0]) * asc0 + 1e-4f + 1e-5f * fabsf(cv);
                    ub_f16[static_cast<size_t>(col0) * rows + r0] = f32_to_f16_round_up_safe(cv + mv);
                    const uint64_t kc = q6_lmhead_order_key(cv, r0);
                    const uint64_t kl = q6_lmhead_order_key(cv - mv, r0);
                    if (kc > best_c0) best_c0 = kc;
                    if (kl > best_lb0) best_lb0 = kl;
                }
                if (col1 < batch) {
                    const float cv = (s_red_c[0][g][col1] + s_red_c[1][g][col1] + s_red_c[2][g][col1] + s_red_c[3][g][col1]) * sc0;
                    const float mv = (s_red_m[0][g][col1] + s_red_m[1][g][col1] + s_red_m[2][g][col1] + s_red_m[3][g][col1]) * asc0 + 1e-4f + 1e-5f * fabsf(cv);
                    ub_f16[static_cast<size_t>(col1) * rows + r0] = f32_to_f16_round_up_safe(cv + mv);
                    const uint64_t kc = q6_lmhead_order_key(cv, r0);
                    const uint64_t kl = q6_lmhead_order_key(cv - mv, r0);
                    if (kc > best_c1) best_c1 = kc;
                    if (kl > best_lb1) best_lb1 = kl;
                }
            }
            if (r1_ok) {
                const float sc1 = r_scales[r1];
                const float asc1 = fabsf(sc1);
                if (col0 < batch) {
                    const float cv = (s_red_c[0][g + 8u][col0] + s_red_c[1][g + 8u][col0] + s_red_c[2][g + 8u][col0] + s_red_c[3][g + 8u][col0]) * sc1;
                    const float mv = (s_red_m[0][g + 8u][col0] + s_red_m[1][g + 8u][col0] + s_red_m[2][g + 8u][col0] + s_red_m[3][g + 8u][col0]) * asc1 + 1e-4f + 1e-5f * fabsf(cv);
                    ub_f16[static_cast<size_t>(col0) * rows + r1] = f32_to_f16_round_up_safe(cv + mv);
                    const uint64_t kc = q6_lmhead_order_key(cv, r1);
                    const uint64_t kl = q6_lmhead_order_key(cv - mv, r1);
                    if (kc > best_c0) best_c0 = kc;
                    if (kl > best_lb0) best_lb0 = kl;
                }
                if (col1 < batch) {
                    const float cv = (s_red_c[0][g + 8u][col1] + s_red_c[1][g + 8u][col1] + s_red_c[2][g + 8u][col1] + s_red_c[3][g + 8u][col1]) * sc1;
                    const float mv = (s_red_m[0][g + 8u][col1] + s_red_m[1][g + 8u][col1] + s_red_m[2][g + 8u][col1] + s_red_m[3][g + 8u][col1]) * asc1 + 1e-4f + 1e-5f * fabsf(cv);
                    ub_f16[static_cast<size_t>(col1) * rows + r1] = f32_to_f16_round_up_safe(cv + mv);
                    const uint64_t kc = q6_lmhead_order_key(cv, r1);
                    const uint64_t kl = q6_lmhead_order_key(cv - mv, r1);
                    if (kc > best_c1) best_c1 = kc;
                    if (kl > best_lb1) best_lb1 = kl;
                }
            }
        }
        if (step + 1u < my_steps) __syncthreads();
    }

    if (warp == 0u) {
#pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            const uint64_t oc0 = __shfl_xor_sync(0xffffffffu, best_c0, off, 32);
            const uint64_t oc1 = __shfl_xor_sync(0xffffffffu, best_c1, off, 32);
            const uint64_t ol0 = __shfl_xor_sync(0xffffffffu, best_lb0, off, 32);
            const uint64_t ol1 = __shfl_xor_sync(0xffffffffu, best_lb1, off, 32);
            if (oc0 > best_c0) best_c0 = oc0;
            if (oc1 > best_c1) best_c1 = oc1;
            if (ol0 > best_lb0) best_lb0 = ol0;
            if (ol1 > best_lb1) best_lb1 = ol1;
        }
        if (g == 0u) {
            if (col0 < batch) {
                cta_best_c[static_cast<size_t>(col0) * gridDim.x + blockIdx.x] = best_c0;
                cta_best_lb[static_cast<size_t>(col0) * gridDim.x + blockIdx.x] = best_lb0;
            }
            if (col1 < batch) {
                cta_best_c[static_cast<size_t>(col1) * gridDim.x + blockIdx.x] = best_c1;
                cta_best_lb[static_cast<size_t>(col1) * gridDim.x + blockIdx.x] = best_lb1;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Stage 1B: Pass 1 Screened Top-K (reads ONLY Plane 0: hi4 + gs = 68% of bytes!)
// Writes ub_f16[b, r] (rounded UP) and collects per-CTA top-K highest-centre rows as seeds.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 4)
q6_screen_pass1_topk_kernel(const Q6ScreenBlock1024Pod* __restrict__ p0_base,
                            const float* __restrict__ r_scales,
                            const uint16_t* __restrict__ x_f16,
                            const float* __restrict__ x_gsum,
                            const float* __restrict__ x_gabs,
                            uint16_t* __restrict__ ub_f16,
                            uint64_t* __restrict__ cta_topk_c,
                            uint32_t batch,
                            uint32_t top_k,
                            uint32_t rows,
                            uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    const uint32_t nblk = cols >> 10;
    const uint32_t ngrp = cols >> 5;
    const uint32_t row_stride = gridDim.x * 16u;

    __shared__ float s_xgsum[8][64];
    __shared__ float s_xgabs[8][64];
    __shared__ float s_red_c[4][16][8];
    __shared__ float s_red_m[4][16][8];
    __shared__ uint64_t s_cand[8][128];
    __shared__ uint32_t s_cnt[8];
    __shared__ uint64_t s_thresh[8];
    __shared__ uint32_t s_need_compact;

    if (tid < 8u) {
        s_cnt[tid] = 0u;
        s_thresh[tid] = 0ull;
    }
    if (tid == 0u) s_need_compact = 0u;

    const bool use_smem_g = (ngrp <= 64u);
    if (use_smem_g) {
        const uint32_t tot = batch * ngrp;
        for (uint32_t idx = tid; idx < tot; idx += 128u) {
            const uint32_t b = idx / ngrp;
            const uint32_t gr = idx - b * ngrp;
            s_xgsum[b][gr] = x_gsum[idx];
            s_xgabs[b][gr] = x_gabs[idx];
        }
    }
    __syncthreads();

    const uint32_t start_row = blockIdx.x * 16u;
    const uint32_t my_steps = (start_row < rows) ? ((rows - start_row + row_stride - 1u) / row_stride) : 0u;
    const uint32_t c_lane_mask = 0x11111111u << c;
    const uint32_t lower_lane_mask = (1u << lane) - 1u;

    for (uint32_t step = 0u; step < my_steps; ++step) {
        const uint32_t row0 = start_row + step * row_stride;
        const uint32_t r0 = row0 + g;
        const uint32_t r1 = row0 + g + 8u;
        const bool r0_ok = (r0 < rows);
        const bool r1_ok = (r1 < rows);
        const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
        const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

        const Q6ScreenBlock1024Pod* p0_r0 = p0_base + static_cast<size_t>(r0_s) * nblk;
        const Q6ScreenBlock1024Pod* p0_r1 = p0_base + static_cast<size_t>(r1_s) * nblk;

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float m[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (uint32_t blk = 0; blk < nblk; ++blk) {
            const Q6ScreenBlock1024Pod* bp0 = p0_r0 + blk;
            const Q6ScreenBlock1024Pod* bp1 = p0_r1 + blk;
            const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
            const uint2 gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];

            for (uint32_t p = warp; p < 8u; p += 4u) {
                const uint32_t src_lane = (g << 2) | (p >> 1);
                const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
                const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
                const uint2 hi0_a = bp0->hi4[p * 8u + c];
                const uint2 hi1_a = bp1->hi4[p * 8u + c];
                const uint2 hi0_b = bp0->hi4[p * 8u + 4u + c];
                const uint2 hi1_b = bp1->hi4[p * 8u + 4u + c];

                {
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) {
                        const uint4* xp = reinterpret_cast<const uint4*>(
                            x_f16 + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u);
                        xv0 = xp[0];
                        xv1 = xp[1];
                    }
                    const uint32_t sh = (c >> 1) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_hi4_chunk16(d, hi0_a, sc0, hi1_a, sc1, xv0, xv1);
                }
                {
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) {
                        const uint4* xp = reinterpret_cast<const uint4*>(
                            x_f16 + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u);
                        xv0 = xp[0];
                        xv1 = xp[1];
                    }
                    const uint32_t sh = (2u + (c >> 1)) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_hi4_chunk16(d, hi0_b, sc0, hi1_b, sc1, xv0, xv1);
                }

                const uint32_t gbase = blk * 32u + p * 4u;
                const float g0_0 = fp8_e4m3_to_f32(static_cast<uint8_t>(gs0_p & 0xFFu));
                const float g0_1 = fp8_e4m3_to_f32(static_cast<uint8_t>((gs0_p >> 8) & 0xFFu));
                const float g0_2 = fp8_e4m3_to_f32(static_cast<uint8_t>((gs0_p >> 16) & 0xFFu));
                const float g0_3 = fp8_e4m3_to_f32(static_cast<uint8_t>((gs0_p >> 24) & 0xFFu));
                const float g1_0 = fp8_e4m3_to_f32(static_cast<uint8_t>(gs1_p & 0xFFu));
                const float g1_1 = fp8_e4m3_to_f32(static_cast<uint8_t>((gs1_p >> 8) & 0xFFu));
                const float g1_2 = fp8_e4m3_to_f32(static_cast<uint8_t>((gs1_p >> 16) & 0xFFu));
                const float g1_3 = fp8_e4m3_to_f32(static_cast<uint8_t>((gs1_p >> 24) & 0xFFu));

                if (col0 < batch) {
                    const float* gs_p = use_smem_g ? (s_xgsum[col0] + gbase) : (x_gsum + static_cast<size_t>(col0) * ngrp + gbase);
                    const float* ga_p = use_smem_g ? (s_xgabs[col0] + gbase) : (x_gabs + static_cast<size_t>(col0) * ngrp + gbase);
                    const float s0 = gs_p[0], s1 = gs_p[1], s2 = gs_p[2], s3 = gs_p[3];
                    const float a0 = ga_p[0], a1 = ga_p[1], a2 = ga_p[2], a3 = ga_p[3];
                    d[0] = fmaf(g0_0, s0, fmaf(g0_1, s1, fmaf(g0_2, s2, fmaf(g0_3, s3, d[0]))));
                    d[2] = fmaf(g1_0, s0, fmaf(g1_1, s1, fmaf(g1_2, s2, fmaf(g1_3, s3, d[2]))));
                    m[0] = fmaf(fabsf(g0_0), a0, fmaf(fabsf(g0_1), a1, fmaf(fabsf(g0_2), a2, fmaf(fabsf(g0_3), a3, m[0]))));
                    m[2] = fmaf(fabsf(g1_0), a0, fmaf(fabsf(g1_1), a1, fmaf(fabsf(g1_2), a2, fmaf(fabsf(g1_3), a3, m[2]))));
                }
                if (col1 < batch) {
                    const float* gs_p = use_smem_g ? (s_xgsum[col1] + gbase) : (x_gsum + static_cast<size_t>(col1) * ngrp + gbase);
                    const float* ga_p = use_smem_g ? (s_xgabs[col1] + gbase) : (x_gabs + static_cast<size_t>(col1) * ngrp + gbase);
                    const float s0 = gs_p[0], s1 = gs_p[1], s2 = gs_p[2], s3 = gs_p[3];
                    const float a0 = ga_p[0], a1 = ga_p[1], a2 = ga_p[2], a3 = ga_p[3];
                    d[1] = fmaf(g0_0, s0, fmaf(g0_1, s1, fmaf(g0_2, s2, fmaf(g0_3, s3, d[1]))));
                    d[3] = fmaf(g1_0, s0, fmaf(g1_1, s1, fmaf(g1_2, s2, fmaf(g1_3, s3, d[3]))));
                    m[1] = fmaf(fabsf(g0_0), a0, fmaf(fabsf(g0_1), a1, fmaf(fabsf(g0_2), a2, fmaf(fabsf(g0_3), a3, m[1]))));
                    m[3] = fmaf(fabsf(g1_0), a0, fmaf(fabsf(g1_1), a1, fmaf(fabsf(g1_2), a2, fmaf(fabsf(g1_3), a3, m[3]))));
                }
            }
        }

        s_red_c[warp][g][col0] = d[0];
        s_red_c[warp][g][col1] = d[1];
        s_red_c[warp][g + 8u][col0] = d[2];
        s_red_c[warp][g + 8u][col1] = d[3];
        s_red_m[warp][g][col0] = m[0];
        s_red_m[warp][g][col1] = m[1];
        s_red_m[warp][g + 8u][col0] = m[2];
        s_red_m[warp][g + 8u][col1] = m[3];
        __syncthreads();

        if (warp == 0u) {
            const float sc0 = r0_ok ? r_scales[r0] : 0.0f;
            const float asc0 = fabsf(sc0);
            const float sc1 = r1_ok ? r_scales[r1] : 0.0f;
            const float asc1 = fabsf(sc1);
            const uint64_t th0 = (col0 < batch) ? s_thresh[col0] : ~0ull;
            const uint64_t th1 = (col1 < batch) ? s_thresh[col1] : ~0ull;

            uint64_t k00 = 0ull, k01 = 0ull, k10 = 0ull, k11 = 0ull;
            bool p00 = false, p01 = false, p10 = false, p11 = false;
            if (r0_ok) {
                if (col0 < batch) {
                    const float cv = (s_red_c[0][g][col0] + s_red_c[1][g][col0] + s_red_c[2][g][col0] + s_red_c[3][g][col0]) * sc0;
                    const float mv = (s_red_m[0][g][col0] + s_red_m[1][g][col0] + s_red_m[2][g][col0] + s_red_m[3][g][col0]) * asc0 + 1e-4f + 1e-5f * fabsf(cv);
                    ub_f16[static_cast<size_t>(col0) * rows + r0] = f32_to_f16_round_up_safe(cv + mv);
                    k00 = q6_lmhead_order_key(cv, r0);
                    p00 = (k00 > th0);
                }
                if (col1 < batch) {
                    const float cv = (s_red_c[0][g][col1] + s_red_c[1][g][col1] + s_red_c[2][g][col1] + s_red_c[3][g][col1]) * sc0;
                    const float mv = (s_red_m[0][g][col1] + s_red_m[1][g][col1] + s_red_m[2][g][col1] + s_red_m[3][g][col1]) * asc0 + 1e-4f + 1e-5f * fabsf(cv);
                    ub_f16[static_cast<size_t>(col1) * rows + r0] = f32_to_f16_round_up_safe(cv + mv);
                    k01 = q6_lmhead_order_key(cv, r0);
                    p01 = (k01 > th1);
                }
            }
            if (r1_ok) {
                if (col0 < batch) {
                    const float cv = (s_red_c[0][g + 8u][col0] + s_red_c[1][g + 8u][col0] + s_red_c[2][g + 8u][col0] + s_red_c[3][g + 8u][col0]) * sc1;
                    const float mv = (s_red_m[0][g + 8u][col0] + s_red_m[1][g + 8u][col0] + s_red_m[2][g + 8u][col0] + s_red_m[3][g + 8u][col0]) * asc1 + 1e-4f + 1e-5f * fabsf(cv);
                    ub_f16[static_cast<size_t>(col0) * rows + r1] = f32_to_f16_round_up_safe(cv + mv);
                    k10 = q6_lmhead_order_key(cv, r1);
                    p10 = (k10 > th0);
                }
                if (col1 < batch) {
                    const float cv = (s_red_c[0][g + 8u][col1] + s_red_c[1][g + 8u][col1] + s_red_c[2][g + 8u][col1] + s_red_c[3][g + 8u][col1]) * sc1;
                    const float mv = (s_red_m[0][g + 8u][col1] + s_red_m[1][g + 8u][col1] + s_red_m[2][g + 8u][col1] + s_red_m[3][g + 8u][col1]) * asc1 + 1e-4f + 1e-5f * fabsf(cv);
                    ub_f16[static_cast<size_t>(col1) * rows + r1] = f32_to_f16_round_up_safe(cv + mv);
                    k11 = q6_lmhead_order_key(cv, r1);
                    p11 = (k11 > th1);
                }
            }

            const uint32_t m00 = __ballot_sync(0xffffffffu, p00) & c_lane_mask;
            const uint32_t m10 = __ballot_sync(0xffffffffu, p10) & c_lane_mask;
            const uint32_t m01 = __ballot_sync(0xffffffffu, p01) & c_lane_mask;
            const uint32_t m11 = __ballot_sync(0xffffffffu, p11) & c_lane_mask;
            if ((m00 | m10) && col0 < batch) {
                const uint32_t base = s_cnt[col0];
                const uint32_t n00 = __popc(m00);
                const uint32_t n10 = __popc(m10);
                if (p00) s_cand[col0][base + __popc(m00 & lower_lane_mask)] = k00;
                if (p10) s_cand[col0][base + n00 + __popc(m10 & lower_lane_mask)] = k10;
                if (g == 0u) {
                    const uint32_t nc = base + n00 + n10;
                    s_cnt[col0] = nc;
                    if (nc >= 112u) s_need_compact = 1u;
                }
            }
            if ((m01 | m11) && col1 < batch) {
                const uint32_t base = s_cnt[col1];
                const uint32_t n01 = __popc(m01);
                const uint32_t n11 = __popc(m11);
                if (p01) s_cand[col1][base + __popc(m01 & lower_lane_mask)] = k01;
                if (p11) s_cand[col1][base + n01 + __popc(m11 & lower_lane_mask)] = k11;
                if (g == 0u) {
                    const uint32_t nc = base + n01 + n11;
                    s_cnt[col1] = nc;
                    if (nc >= 112u) s_need_compact = 1u;
                }
            }
        }
        __syncthreads();

        if (s_need_compact) {
            for (uint32_t b = 0u; b < batch; ++b) {
                const uint32_t cnt = s_cnt[b];
                if (cnt > top_k) {
                    if (tid >= cnt) s_cand[b][tid] = 0ull;
                    __syncthreads();
                    bitonic_sort_128_desc_128t(s_cand[b], tid);
                    if (tid == 0u) {
                        s_cnt[b] = top_k;
                        s_thresh[b] = s_cand[b][top_k - 1u];
                    }
                    __syncthreads();
                }
            }
            if (tid == 0u) s_need_compact = 0u;
            __syncthreads();
        }
    }

    for (uint32_t b = 0u; b < batch; ++b) {
        const uint32_t cnt = s_cnt[b];
        if (tid >= cnt) s_cand[b][tid] = 0ull;
        __syncthreads();
        bitonic_sort_128_desc_128t(s_cand[b], tid);
        if (tid < top_k) {
            cta_topk_c[(static_cast<size_t>(b) * gridDim.x + blockIdx.x) * top_k + tid] = s_cand[b][tid];
        }
        __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// Stage 2: Exact Seed Threshold Evaluation (1..24 CTAs, ~4 us total!)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
q6_screen_argmax_seed_merge_kernel(const uint64_t* __restrict__ cta_best_c,
                                   const uint64_t* __restrict__ cta_best_lb,
                                   uint32_t num_ctas,
                                   int32_t* __restrict__ seed_ids,
                                   float* __restrict__ thr_f32) {
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint64_t* rc = cta_best_c + static_cast<size_t>(b) * num_ctas;
    const uint64_t* rl = cta_best_lb + static_cast<size_t>(b) * num_ctas;
    uint64_t bc = 0ull, bl = 0ull;
    for (uint32_t i = tid; i < num_ctas; i += 256u) {
        const uint64_t kc = rc[i];
        const uint64_t kl = rl[i];
        if (kc > bc) bc = kc;
        if (kl > bl) bl = kl;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t oc = __shfl_xor_sync(0xffffffffu, bc, off, 32);
        const uint64_t ol = __shfl_xor_sync(0xffffffffu, bl, off, 32);
        if (oc > bc) bc = oc;
        if (ol > bl) bl = ol;
    }
    __shared__ uint64_t s_c[8], s_l[8];
    if ((tid & 31u) == 0u) {
        s_c[tid >> 5] = bc;
        s_l[tid >> 5] = bl;
    }
    __syncthreads();
    if (tid < 32u) {
        uint64_t wc = (tid < 8u) ? s_c[tid] : 0ull;
        uint64_t wl = (tid < 8u) ? s_l[tid] : 0ull;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const uint64_t oc = __shfl_xor_sync(0xffffffffu, wc, off, 32);
            const uint64_t ol = __shfl_xor_sync(0xffffffffu, wl, off, 32);
            if (oc > wc) wc = oc;
            if (ol > wl) wl = ol;
        }
        if (tid == 0u) {
            seed_ids[b] = q6_lmhead_key_to_id(wc);
            thr_f32[b] = (wl != 0ull) ? q6_lmhead_key_to_f32(wl) : -FLT_MAX;
        }
    }
}

// Evaluate exact Q6 dot product of the 1 best-centre seed row per batch element (1 CTA total for all B<=8!).
__global__ void __launch_bounds__(128)
q6_screen_eval_seeds_argmax_kernel(const Q6ScreenBlock1024Pod* __restrict__ p0_base,
                                   const Q6Lo2Block1024Pod* __restrict__ p1_base,
                                   const float* __restrict__ r_scales,
                                   const uint16_t* __restrict__ x_f16,
                                   const int32_t* __restrict__ seed_ids,
                                   float* __restrict__ thr_f32,
                                   uint32_t batch,
                                   uint32_t rows,
                                   uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;

    const int32_t sid = (g < batch) ? seed_ids[g] : 0;
    const uint32_t r0_s = (sid >= 0 && static_cast<uint32_t>(sid) < rows) ? static_cast<uint32_t>(sid) : 0u;
    const uint32_t nblk = cols >> 10;
    const Q6ScreenBlock1024Pod* p0_r0 = p0_base + static_cast<size_t>(r0_s) * nblk;
    const Q6Lo2Block1024Pod* p1_r0 = p1_base + static_cast<size_t>(r0_s) * nblk;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t blk = 0; blk < nblk; ++blk) {
        const Q6ScreenBlock1024Pod* bp0 = p0_r0 + blk;
        const Q6Lo2Block1024Pod* lp0 = p1_r0 + blk;
        const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];

        for (uint32_t p = warp; p < 8u; p += 4u) {
            const uint32_t src_lane = (g << 2) | (p >> 1);
            const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
            const uint2 lo0_ab = lp0->lo2_pair[p * 4u + c];
            const uint2 hi0_a = bp0->hi4[p * 8u + c];
            const uint2 hi0_b = bp0->hi4[p * 8u + 4u + c];

            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) {
                    const uint4* xp = reinterpret_cast<const uint4*>(
                        x_f16 + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u);
                    xv0 = xp[0];
                    xv1 = xp[1];
                }
                const uint32_t sh = (c >> 1) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                mma_q6_bp_chunk16(d, hi0_a, lo0_ab.x, sc0, hi0_a, lo0_ab.x, sc0, xv0, xv1);
            }
            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) {
                    const uint4* xp = reinterpret_cast<const uint4*>(
                        x_f16 + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u);
                    xv0 = xp[0];
                    xv1 = xp[1];
                }
                const uint32_t sh = (2u + (c >> 1)) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                mma_q6_bp_chunk16(d, hi0_b, lo0_ab.y, sc0, hi0_b, lo0_ab.y, sc0, xv0, xv1);
            }
        }
    }

    __shared__ float s_red[4][8][8];
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    __syncthreads();

    if (warp == 0u && c == 0u && g < batch) {
        const float exact_v = (s_red[0][g][g] + s_red[1][g][g] + s_red[2][g][g] + s_red[3][g][g]) * r_scales[r0_s];
        const float best_t = fmaxf(thr_f32[g], exact_v);
        thr_f32[g] = (isfinite(best_t) && best_t > -65504.0f) ? nextafterf(best_t, -FLT_MAX) : -INFINITY;
    }
}

// Evaluate exact Q6 dot product of the top-K seed rows for each batch element (Grid: (ceil(top_k/16), batch)).
__global__ void __launch_bounds__(128)
q6_screen_eval_seeds_topk_kernel(const Q6ScreenBlock1024Pod* __restrict__ p0_base,
                                 const Q6Lo2Block1024Pod* __restrict__ p1_base,
                                 const float* __restrict__ r_scales,
                                 const uint16_t* __restrict__ x_f16,
                                 const int32_t* __restrict__ seed_ids,
                                 float* __restrict__ seed_vals,
                                 uint32_t top_k,
                                 uint32_t rows,
                                 uint32_t cols) {
    ::extensa::pdl_wait();
    const uint16_t* xf16_c = pdl_coherent(x_f16);
    const int32_t* sids_c = pdl_coherent(seed_ids);
    const uint32_t b_idx = blockIdx.y;
    const uint32_t s_base = blockIdx.x * 16u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t s0 = s_base + g;
    const uint32_t s1 = s_base + g + 8u;
    const bool s0_ok = (s0 < top_k);
    const bool s1_ok = (s1 < top_k);
    const int32_t id0 = s0_ok ? static_cast<int32_t>(ld_coherent_u32(reinterpret_cast<const uint32_t*>(&sids_c[static_cast<size_t>(b_idx) * top_k + s0]))) : 0;
    const int32_t id1 = s1_ok ? static_cast<int32_t>(ld_coherent_u32(reinterpret_cast<const uint32_t*>(&sids_c[static_cast<size_t>(b_idx) * top_k + s1]))) : 0;
    const uint32_t r0_s = (id0 >= 0 && static_cast<uint32_t>(id0) < rows) ? static_cast<uint32_t>(id0) : 0u;
    const uint32_t r1_s = (id1 >= 0 && static_cast<uint32_t>(id1) < rows) ? static_cast<uint32_t>(id1) : 0u;

    const uint32_t nblk = cols >> 10;
    const Q6ScreenBlock1024Pod* p0_r0 = p0_base + static_cast<size_t>(r0_s) * nblk;
    const Q6ScreenBlock1024Pod* p0_r1 = p0_base + static_cast<size_t>(r1_s) * nblk;
    const Q6Lo2Block1024Pod* p1_r0 = p1_base + static_cast<size_t>(r0_s) * nblk;
    const Q6Lo2Block1024Pod* p1_r1 = p1_base + static_cast<size_t>(r1_s) * nblk;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t blk = 0; blk < nblk; ++blk) {
        const Q6ScreenBlock1024Pod* bp0 = p0_r0 + blk;
        const Q6ScreenBlock1024Pod* bp1 = p0_r1 + blk;
        const Q6Lo2Block1024Pod* lp0 = p1_r0 + blk;
        const Q6Lo2Block1024Pod* lp1 = p1_r1 + blk;
        const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
        const uint2 gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];

        for (uint32_t p = warp; p < 8u; p += 4u) {
            const uint32_t src_lane = (g << 2) | (p >> 1);
            const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
            const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
            const uint2 lo0_ab = lp0->lo2_pair[p * 4u + c];
            const uint2 lo1_ab = lp1->lo2_pair[p * 4u + c];
            const uint2 hi0_a = bp0->hi4[p * 8u + c];
            const uint2 hi1_a = bp1->hi4[p * 8u + c];
            const uint2 hi0_b = bp0->hi4[p * 8u + 4u + c];
            const uint2 hi1_b = bp1->hi4[p * 8u + 4u + c];

            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g == 0u) {
                    const uint16_t* xp = xf16_c + static_cast<size_t>(b_idx) * cols + blk * 1024u + p * 128u + c * 16u;
                    xv0 = ld_coherent_u4(xp);
                    xv1 = ld_coherent_u4(xp + 8u);
                }
                const uint32_t sh = (c >> 1) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_bp_chunk16(d, hi0_a, lo0_ab.x, sc0, hi1_a, lo1_ab.x, sc1, xv0, xv1);
            }
            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g == 0u) {
                    const uint16_t* xp = xf16_c + static_cast<size_t>(b_idx) * cols + blk * 1024u + p * 128u + 64u + c * 16u;
                    xv0 = ld_coherent_u4(xp);
                    xv1 = ld_coherent_u4(xp + 8u);
                }
                const uint32_t sh = (2u + (c >> 1)) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_bp_chunk16(d, hi0_b, lo0_ab.y, sc0, hi1_b, lo1_ab.y, sc1, xv0, xv1);
            }
        }
    }

    __shared__ float s_red[4][16];
    if (c == 0u) {
        s_red[warp][g] = d[0];
        s_red[warp][g + 8u] = d[2];
    }
    __syncthreads();

    if (warp == 0u && c == 0u) {
        if (s0_ok) {
            seed_vals[static_cast<size_t>(b_idx) * top_k + s0] =
                (s_red[0][g] + s_red[1][g] + s_red[2][g] + s_red[3][g]) * r_scales[r0_s];
        }
        if (s1_ok) {
            seed_vals[static_cast<size_t>(b_idx) * top_k + s1] =
                (s_red[0][g + 8u] + s_red[1][g + 8u] + s_red[2][g + 8u] + s_red[3][g + 8u]) * r_scales[r1_s];
        }
    }
    ::extensa::pdl_trigger();
}

__global__ void __launch_bounds__(64)
q6_screen_topk_min_thr_kernel(const int32_t* __restrict__ seed_ids,
                              const float* __restrict__ seed_vals,
                              float* __restrict__ thr_f32,
                              uint32_t top_k,
                              uint32_t rows) {
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (rows < top_k) {
        if (tid == 0u) thr_f32[b] = -INFINITY;
        return;
    }
    float v = FLT_MAX;
    bool valid = true;
    if (tid < top_k) {
        const int32_t id = seed_ids[static_cast<size_t>(b) * top_k + tid];
        v = seed_vals[static_cast<size_t>(b) * top_k + tid];
        if (id < 0 || static_cast<uint32_t>(id) >= rows || !isfinite(v)) valid = false;
    }
    __shared__ float s_min[64];
    __shared__ uint32_t s_ok;
    if (tid == 0u) s_ok = 1u;
    s_min[tid] = v;
    __syncthreads();
    if (!valid) atomicAnd(&s_ok, 0u);
    __syncthreads();
    if (tid == 0u) {
        if (!s_ok) {
            thr_f32[b] = -INFINITY;
            return;
        }
        float mv = s_min[0];
        for (uint32_t i = 1u; i < top_k; ++i) mv = fminf(mv, s_min[i]);
        thr_f32[b] = (isfinite(mv) && mv > -65504.0f) ? nextafterf(mv, -FLT_MAX) : -INFINITY;
    }
}

// -----------------------------------------------------------------------------
// Stage 3: Warp-Aggregated Coalesced Survivor Compaction (union across batch!)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
q6_screen_compact_survivors_kernel(const uint16_t* __restrict__ ub_f16,
                                   const float* __restrict__ thr_f32,
                                   int32_t* __restrict__ union_surv_ids,
                                   uint32_t* __restrict__ n_union_dev,
                                   uint32_t batch,
                                   uint32_t rows) {
    float thr[8];
#pragma unroll
    for (uint32_t b = 0u; b < 8u; ++b) {
        thr[b] = (b < batch) ? thr_f32[b] : INFINITY;
    }
    const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
    const uint32_t stride = gridDim.x * 256u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t lower_mask = (1u << lane) - 1u;

    for (uint32_t r = tid; r < rows; r += stride) {
        bool surv = false;
        for (uint32_t b = 0u; b < batch; ++b) {
            const uint16_t bits = ub_f16[static_cast<size_t>(b) * rows + r];
            const float uv = __half2float(__ushort_as_half(bits));
            if (uv >= thr[b] || isnan(uv)) {
                surv = true;
                break;
            }
        }
        const uint32_t mask = __ballot_sync(0xffffffffu, surv);
        if (mask != 0u) {
            uint32_t base = 0u;
            if (lane == 0u) base = atomicAdd(n_union_dev, static_cast<uint32_t>(__popc(mask)));
            base = __shfl_sync(0xffffffffu, base, 0);
            if (surv) {
                union_surv_ids[base + __popc(mask & lower_mask)] = static_cast<int32_t>(r);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Stage 4A: Exact Pass 2 Survivor Rescore for Argmax (identical FP16-TC FP32 order!)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 4)
q6_screen_rescore_argmax_kernel(const Q6ScreenBlock1024Pod* __restrict__ p0_base,
                                const Q6Lo2Block1024Pod* __restrict__ p1_base,
                                const float* __restrict__ r_scales,
                                const uint16_t* __restrict__ x_f16,
                                const int32_t* __restrict__ surv_ids,
                                const uint32_t* __restrict__ n_surv_dev,
                                uint64_t* __restrict__ cta_best,
                                uint32_t batch,
                                uint32_t rows,
                                uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    const uint32_t nblk = cols >> 10;
    const uint32_t n_surv = *n_surv_dev;
    const uint32_t row_stride = gridDim.x * 16u;

    __shared__ float s_red[4][16][8];
    uint64_t best0 = 0ull, best1 = 0ull;

    const uint32_t start = blockIdx.x * 16u;
    const uint32_t my_steps = (start < n_surv) ? ((n_surv - start + row_stride - 1u) / row_stride) : 0u;

    for (uint32_t step = 0u; step < my_steps; ++step) {
        const uint32_t idx0 = start + step * row_stride;
        const uint32_t i0 = idx0 + g;
        const uint32_t i1 = idx0 + g + 8u;
        const bool ok0 = (i0 < n_surv);
        const bool ok1 = (i1 < n_surv);
        const uint32_t r0 = ok0 ? static_cast<uint32_t>(surv_ids[i0]) : 0u;
        const uint32_t r1 = ok1 ? static_cast<uint32_t>(surv_ids[i1]) : 0u;
        const uint32_t r0_s = (r0 < rows) ? r0 : 0u;
        const uint32_t r1_s = (r1 < rows) ? r1 : 0u;

        const Q6ScreenBlock1024Pod* p0_r0 = p0_base + static_cast<size_t>(r0_s) * nblk;
        const Q6ScreenBlock1024Pod* p0_r1 = p0_base + static_cast<size_t>(r1_s) * nblk;
        const Q6Lo2Block1024Pod* p1_r0 = p1_base + static_cast<size_t>(r0_s) * nblk;
        const Q6Lo2Block1024Pod* p1_r1 = p1_base + static_cast<size_t>(r1_s) * nblk;

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t blk = 0; blk < nblk; ++blk) {
            const Q6ScreenBlock1024Pod* bp0 = p0_r0 + blk;
            const Q6ScreenBlock1024Pod* bp1 = p0_r1 + blk;
            const Q6Lo2Block1024Pod* lp0 = p1_r0 + blk;
            const Q6Lo2Block1024Pod* lp1 = p1_r1 + blk;
            const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
            const uint2 gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];

            for (uint32_t p = warp; p < 8u; p += 4u) {
                const uint32_t src_lane = (g << 2) | (p >> 1);
                const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
                const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
                const uint2 lo0_ab = lp0->lo2_pair[p * 4u + c];
                const uint2 lo1_ab = lp1->lo2_pair[p * 4u + c];
                const uint2 hi0_a = bp0->hi4[p * 8u + c];
                const uint2 hi1_a = bp1->hi4[p * 8u + c];
                const uint2 hi0_b = bp0->hi4[p * 8u + 4u + c];
                const uint2 hi1_b = bp1->hi4[p * 8u + 4u + c];

                {
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) {
                        const uint4* xp = reinterpret_cast<const uint4*>(
                            x_f16 + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u);
                        xv0 = xp[0];
                        xv1 = xp[1];
                    }
                    const uint32_t sh = (c >> 1) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_bp_chunk16(d, hi0_a, lo0_ab.x, sc0, hi1_a, lo1_ab.x, sc1, xv0, xv1);
                }
                {
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) {
                        const uint4* xp = reinterpret_cast<const uint4*>(
                            x_f16 + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u);
                        xv0 = xp[0];
                        xv1 = xp[1];
                    }
                    const uint32_t sh = (2u + (c >> 1)) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_bp_chunk16(d, hi0_b, lo0_ab.y, sc0, hi1_b, lo1_ab.y, sc1, xv0, xv1);
                }
            }
        }

        s_red[warp][g][col0] = d[0];
        s_red[warp][g][col1] = d[1];
        s_red[warp][g + 8u][col0] = d[2];
        s_red[warp][g + 8u][col1] = d[3];
        __syncthreads();

        if (warp == 0u) {
            if (ok0) {
                const float sc0 = r_scales[r0_s];
                if (col0 < batch) {
                    const uint64_t k = q6_lmhead_order_key(
                        (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0, r0_s);
                    if (k > best0) best0 = k;
                }
                if (col1 < batch) {
                    const uint64_t k = q6_lmhead_order_key(
                        (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0, r0_s);
                    if (k > best1) best1 = k;
                }
            }
            if (ok1) {
                const float sc1 = r_scales[r1_s];
                if (col0 < batch) {
                    const uint64_t k = q6_lmhead_order_key(
                        (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1, r1_s);
                    if (k > best0) best0 = k;
                }
                if (col1 < batch) {
                    const uint64_t k = q6_lmhead_order_key(
                        (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1, r1_s);
                    if (k > best1) best1 = k;
                }
            }
        }
        if (step + 1u < my_steps) __syncthreads();
    }

    if (warp == 0u) {
#pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            const uint64_t o0 = __shfl_xor_sync(0xffffffffu, best0, off, 32);
            const uint64_t o1 = __shfl_xor_sync(0xffffffffu, best1, off, 32);
            if (o0 > best0) best0 = o0;
            if (o1 > best1) best1 = o1;
        }
        if (g == 0u) {
            if (col0 < batch) cta_best[static_cast<size_t>(col0) * gridDim.x + blockIdx.x] = best0;
            if (col1 < batch) cta_best[static_cast<size_t>(col1) * gridDim.x + blockIdx.x] = best1;
        }
    }
}

// -----------------------------------------------------------------------------
// Stage 4B: Exact Pass 2 Survivor Rescore for Top-K (identical FP16-TC FP32 order!)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 4)
q6_screen_rescore_topk_kernel(const Q6ScreenBlock1024Pod* __restrict__ p0_base,
                              const Q6Lo2Block1024Pod* __restrict__ p1_base,
                              const float* __restrict__ r_scales,
                              const uint16_t* __restrict__ x_f16,
                              const int32_t* __restrict__ surv_ids,
                              const uint32_t* __restrict__ n_surv_dev,
                              uint64_t* __restrict__ cta_topk,
                              uint32_t batch,
                              uint32_t top_k,
                              uint32_t rows,
                              uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    const uint32_t nblk = cols >> 10;
    const uint32_t n_surv = *n_surv_dev;
    const uint32_t row_stride = gridDim.x * 16u;

    __shared__ float s_red[4][16][8];
    __shared__ uint64_t s_cand[8][128];
    __shared__ uint32_t s_cnt[8];
    __shared__ uint64_t s_thresh[8];
    __shared__ uint32_t s_need_compact;

    if (tid < 8u) {
        s_cnt[tid] = 0u;
        s_thresh[tid] = 0ull;
    }
    if (tid == 0u) s_need_compact = 0u;
    __syncthreads();

    const uint32_t start = blockIdx.x * 16u;
    const uint32_t my_steps = (start < n_surv) ? ((n_surv - start + row_stride - 1u) / row_stride) : 0u;
    const uint32_t c_lane_mask = 0x11111111u << c;
    const uint32_t lower_lane_mask = (1u << lane) - 1u;

    for (uint32_t step = 0u; step < my_steps; ++step) {
        const uint32_t idx0 = start + step * row_stride;
        const uint32_t i0 = idx0 + g;
        const uint32_t i1 = idx0 + g + 8u;
        const bool ok0 = (i0 < n_surv);
        const bool ok1 = (i1 < n_surv);
        const uint32_t r0 = ok0 ? static_cast<uint32_t>(surv_ids[i0]) : 0u;
        const uint32_t r1 = ok1 ? static_cast<uint32_t>(surv_ids[i1]) : 0u;
        const uint32_t r0_s = (r0 < rows) ? r0 : 0u;
        const uint32_t r1_s = (r1 < rows) ? r1 : 0u;

        const Q6ScreenBlock1024Pod* p0_r0 = p0_base + static_cast<size_t>(r0_s) * nblk;
        const Q6ScreenBlock1024Pod* p0_r1 = p0_base + static_cast<size_t>(r1_s) * nblk;
        const Q6Lo2Block1024Pod* p1_r0 = p1_base + static_cast<size_t>(r0_s) * nblk;
        const Q6Lo2Block1024Pod* p1_r1 = p1_base + static_cast<size_t>(r1_s) * nblk;

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t blk = 0; blk < nblk; ++blk) {
            const Q6ScreenBlock1024Pod* bp0 = p0_r0 + blk;
            const Q6ScreenBlock1024Pod* bp1 = p0_r1 + blk;
            const Q6Lo2Block1024Pod* lp0 = p1_r0 + blk;
            const Q6Lo2Block1024Pod* lp1 = p1_r1 + blk;
            const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
            const uint2 gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];

            for (uint32_t p = warp; p < 8u; p += 4u) {
                const uint32_t src_lane = (g << 2) | (p >> 1);
                const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
                const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
                const uint2 lo0_ab = lp0->lo2_pair[p * 4u + c];
                const uint2 lo1_ab = lp1->lo2_pair[p * 4u + c];
                const uint2 hi0_a = bp0->hi4[p * 8u + c];
                const uint2 hi1_a = bp1->hi4[p * 8u + c];
                const uint2 hi0_b = bp0->hi4[p * 8u + 4u + c];
                const uint2 hi1_b = bp1->hi4[p * 8u + 4u + c];

                {
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) {
                        const uint4* xp = reinterpret_cast<const uint4*>(
                            x_f16 + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u);
                        xv0 = xp[0];
                        xv1 = xp[1];
                    }
                    const uint32_t sh = (c >> 1) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_bp_chunk16(d, hi0_a, lo0_ab.x, sc0, hi1_a, lo1_ab.x, sc1, xv0, xv1);
                }
                {
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) {
                        const uint4* xp = reinterpret_cast<const uint4*>(
                            x_f16 + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u);
                        xv0 = xp[0];
                        xv1 = xp[1];
                    }
                    const uint32_t sh = (2u + (c >> 1)) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_bp_chunk16(d, hi0_b, lo0_ab.y, sc0, hi1_b, lo1_ab.y, sc1, xv0, xv1);
                }
            }
        }

        s_red[warp][g][col0] = d[0];
        s_red[warp][g][col1] = d[1];
        s_red[warp][g + 8u][col0] = d[2];
        s_red[warp][g + 8u][col1] = d[3];
        __syncthreads();

        if (warp == 0u) {
            const float sc0 = ok0 ? r_scales[r0_s] : 0.0f;
            const float sc1 = ok1 ? r_scales[r1_s] : 0.0f;
            const uint64_t th0 = (col0 < batch) ? s_thresh[col0] : ~0ull;
            const uint64_t th1 = (col1 < batch) ? s_thresh[col1] : ~0ull;

            uint64_t k00 = 0ull, k01 = 0ull, k10 = 0ull, k11 = 0ull;
            bool p00 = false, p01 = false, p10 = false, p11 = false;
            if (ok0) {
                if (col0 < batch) {
                    const float v = (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0;
                    k00 = q6_lmhead_order_key(v, r0_s);
                    p00 = (k00 > th0);
                }
                if (col1 < batch) {
                    const float v = (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0;
                    k01 = q6_lmhead_order_key(v, r0_s);
                    p01 = (k01 > th1);
                }
            }
            if (ok1) {
                if (col0 < batch) {
                    const float v = (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1;
                    k10 = q6_lmhead_order_key(v, r1_s);
                    p10 = (k10 > th0);
                }
                if (col1 < batch) {
                    const float v = (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1;
                    k11 = q6_lmhead_order_key(v, r1_s);
                    p11 = (k11 > th1);
                }
            }

            const uint32_t m00 = __ballot_sync(0xffffffffu, p00) & c_lane_mask;
            const uint32_t m10 = __ballot_sync(0xffffffffu, p10) & c_lane_mask;
            const uint32_t m01 = __ballot_sync(0xffffffffu, p01) & c_lane_mask;
            const uint32_t m11 = __ballot_sync(0xffffffffu, p11) & c_lane_mask;
            if ((m00 | m10) && col0 < batch) {
                const uint32_t base = s_cnt[col0];
                const uint32_t n00 = __popc(m00);
                const uint32_t n10 = __popc(m10);
                if (p00) s_cand[col0][base + __popc(m00 & lower_lane_mask)] = k00;
                if (p10) s_cand[col0][base + n00 + __popc(m10 & lower_lane_mask)] = k10;
                if (g == 0u) {
                    const uint32_t nc = base + n00 + n10;
                    s_cnt[col0] = nc;
                    if (nc >= 112u) s_need_compact = 1u;
                }
            }
            if ((m01 | m11) && col1 < batch) {
                const uint32_t base = s_cnt[col1];
                const uint32_t n01 = __popc(m01);
                const uint32_t n11 = __popc(m11);
                if (p01) s_cand[col1][base + __popc(m01 & lower_lane_mask)] = k01;
                if (p11) s_cand[col1][base + n01 + __popc(m11 & lower_lane_mask)] = k11;
                if (g == 0u) {
                    const uint32_t nc = base + n01 + n11;
                    s_cnt[col1] = nc;
                    if (nc >= 112u) s_need_compact = 1u;
                }
            }
        }
        __syncthreads();

        if (s_need_compact) {
            for (uint32_t b = 0u; b < batch; ++b) {
                const uint32_t cnt = s_cnt[b];
                if (cnt > top_k) {
                    if (tid >= cnt) s_cand[b][tid] = 0ull;
                    __syncthreads();
                    bitonic_sort_128_desc_128t(s_cand[b], tid);
                    if (tid == 0u) {
                        s_cnt[b] = top_k;
                        s_thresh[b] = s_cand[b][top_k - 1u];
                    }
                    __syncthreads();
                }
            }
            if (tid == 0u) s_need_compact = 0u;
            __syncthreads();
        }
    }

    for (uint32_t b = 0u; b < batch; ++b) {
        const uint32_t cnt = s_cnt[b];
        if (tid >= cnt) s_cand[b][tid] = 0ull;
        __syncthreads();
        bitonic_sort_128_desc_128t(s_cand[b], tid);
        if (tid < top_k) {
            cta_topk[(static_cast<size_t>(b) * gridDim.x + blockIdx.x) * top_k + tid] = s_cand[b][tid];
        }
        __syncthreads();
    }
}

// =============================================================================
// Phase 2 (EXTENSA_LMHEAD_LO2_INC=1): Zero-Extra-VRAM lo2-Only Incremental Screened lm_head
// =============================================================================
// Fixes the T=0.7 (top_k=40) screening cliff with 0 MiB extra VRAM & 0-ULP bit-exactness:
//   - Stage 0.5 (rows>=32768, top_k>1): 2048-row exact warmup primes d_global_lb_u32 (~7 us)
//   - Stage 1 (Pass 1): reads ONLY Plane 0 (hi4+gs, 544 B/blk) + evict_first + live d_global_lb
//     pruning, storing surv_cv_f32 + surv_ub_f16 inside ub_f16's budget (eliminates ub_f16 scan!)
//   - Stage 3 (Pass 2): reads ONLY lo2_pair (256 B) + gs (32 B) = 288 B/blk (2.78x fewer bytes!)
//     for 99.8% of survivors; finalists within margin of s_thr[b] get exact 0-ULP mma_q6_bp polish.

// Shared 16-row Q6 bit-plane MMA tile evaluator:
//   Mode 0: Plane 0 only (hi4 + gs + x_gsum/x_gabs -> d[4], m[4])
//   Mode 1: Plane 1 incremental only (lo2_pair + gs = 288 B/blk -> d[4])
//   Mode 2: Exact full Plane 0 + Plane 1 (hi4 + lo2_pair + gs = 800 B/blk -> d[4])
template <int Mode, bool StreamHints, bool PdlV2>
__device__ __forceinline__ void q6_bp_tile16_mma(const Q6ScreenBlock1024Pod* __restrict__ p0_base,
                                                 const Q6Lo2Block1024Pod* __restrict__ p1_base,
                                                 const uint16_t* __restrict__ xf16_coh,
                                                 const float* __restrict__ xgsum_coh,
                                                 const float* __restrict__ xgabs_coh,
                                                 const float (*s_xgsum)[64],
                                                 const float (*s_xgabs)[64],
                                                 bool use_smem_g,
                                                 uint32_t r0_s,
                                                 uint32_t r1_s,
                                                 uint32_t batch,
                                                 uint32_t cols,
                                                 uint64_t pol,
                                                 float (&d)[4],
                                                 float (&m)[4]) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    const uint32_t nblk = cols >> 10;
    const uint32_t ngrp = cols >> 5;

    const Q6ScreenBlock1024Pod* p0_r0 = p0_base + static_cast<size_t>(r0_s) * nblk;
    const Q6ScreenBlock1024Pod* p0_r1 = p0_base + static_cast<size_t>(r1_s) * nblk;
    const Q6Lo2Block1024Pod* p1_r0 = (Mode != 0) ? (p1_base + static_cast<size_t>(r0_s) * nblk) : nullptr;
    const Q6Lo2Block1024Pod* p1_r1 = (Mode != 0) ? (p1_base + static_cast<size_t>(r1_s) * nblk) : nullptr;

    d[0] = 0.0f; d[1] = 0.0f; d[2] = 0.0f; d[3] = 0.0f;
    if constexpr (Mode == 0) { m[0] = 0.0f; m[1] = 0.0f; m[2] = 0.0f; m[3] = 0.0f; }

    for (uint32_t blk = 0u; blk < nblk; ++blk) {
        const Q6ScreenBlock1024Pod* bp0 = p0_r0 + blk;
        const Q6ScreenBlock1024Pod* bp1 = p0_r1 + blk;
        const uint2 gs0_lane = ld_w_u2<StreamHints>(reinterpret_cast<const uint2*>(bp0->gs) + c, pol);
        const uint2 gs1_lane = ld_w_u2<StreamHints>(reinterpret_cast<const uint2*>(bp1->gs) + c, pol);

        for (uint32_t p = warp; p < 8u; p += 4u) {
            const uint32_t src_lane = (g << 2) | (p >> 1);
            const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
            const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);

            uint2 lo0_ab = make_uint2(0u, 0u), lo1_ab = make_uint2(0u, 0u);
            uint2 hi0_a = make_uint2(0u, 0u), hi1_a = make_uint2(0u, 0u);
            uint2 hi0_b = make_uint2(0u, 0u), hi1_b = make_uint2(0u, 0u);
            if constexpr (Mode != 0) {
                lo0_ab = ld_w_u2<StreamHints>((p1_r0 + blk)->lo2_pair + p * 4u + c, pol);
                lo1_ab = ld_w_u2<StreamHints>((p1_r1 + blk)->lo2_pair + p * 4u + c, pol);
            }
            if constexpr (Mode != 1) {
                hi0_a = ld_w_u2<StreamHints>(bp0->hi4 + p * 8u + c, pol);
                hi1_a = ld_w_u2<StreamHints>(bp1->hi4 + p * 8u + c, pol);
                hi0_b = ld_w_u2<StreamHints>(bp0->hi4 + p * 8u + 4u + c, pol);
                hi1_b = ld_w_u2<StreamHints>(bp1->hi4 + p * 8u + 4u + c, pol);
            }
            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) {
                    const uint16_t* xp = xf16_coh + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u;
                    xv0 = PdlV2 ? ld_coherent_u4(xp) : reinterpret_cast<const uint4*>(xp)[0];
                    xv1 = PdlV2 ? ld_coherent_u4(xp + 8u) : reinterpret_cast<const uint4*>(xp)[1];
                }
                const uint32_t sh = (c >> 1) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                if constexpr (Mode == 0)      mma_q6_hi4_chunk16(d, hi0_a, sc0, hi1_a, sc1, xv0, xv1);
                else if constexpr (Mode == 1) mma_q6_lo2_centered_chunk16(d, lo0_ab.x, sc0, lo1_ab.x, sc1, xv0, xv1);
                else                          mma_q6_bp_chunk16(d, hi0_a, lo0_ab.x, sc0, hi1_a, lo1_ab.x, sc1, xv0, xv1);
            }
            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) {
                    const uint16_t* xp = xf16_coh + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u;
                    xv0 = PdlV2 ? ld_coherent_u4(xp) : reinterpret_cast<const uint4*>(xp)[0];
                    xv1 = PdlV2 ? ld_coherent_u4(xp + 8u) : reinterpret_cast<const uint4*>(xp)[1];
                }
                const uint32_t sh = (2u + (c >> 1)) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                if constexpr (Mode == 0)      mma_q6_hi4_chunk16(d, hi0_b, sc0, hi1_b, sc1, xv0, xv1);
                else if constexpr (Mode == 1) mma_q6_lo2_centered_chunk16(d, lo0_ab.y, sc0, lo1_ab.y, sc1, xv0, xv1);
                else                          mma_q6_bp_chunk16(d, hi0_b, lo0_ab.y, sc0, hi1_b, lo1_ab.y, sc1, xv0, xv1);
            }
            if constexpr (Mode == 0) {
                const uint32_t gbase = blk * 32u + p * 4u;
                const float g0_0 = fp8_e4m3_to_f32(static_cast<uint8_t>(gs0_p & 0xFFu));
                const float g0_1 = fp8_e4m3_to_f32(static_cast<uint8_t>((gs0_p >> 8) & 0xFFu));
                const float g0_2 = fp8_e4m3_to_f32(static_cast<uint8_t>((gs0_p >> 16) & 0xFFu));
                const float g0_3 = fp8_e4m3_to_f32(static_cast<uint8_t>((gs0_p >> 24) & 0xFFu));
                const float g1_0 = fp8_e4m3_to_f32(static_cast<uint8_t>(gs1_p & 0xFFu));
                const float g1_1 = fp8_e4m3_to_f32(static_cast<uint8_t>((gs1_p >> 8) & 0xFFu));
                const float g1_2 = fp8_e4m3_to_f32(static_cast<uint8_t>((gs1_p >> 16) & 0xFFu));
                const float g1_3 = fp8_e4m3_to_f32(static_cast<uint8_t>((gs1_p >> 24) & 0xFFu));
                if (col0 < batch) {
                    const float* gs_p = use_smem_g ? (s_xgsum[col0] + gbase) : (xgsum_coh + static_cast<size_t>(col0) * ngrp + gbase);
                    const float* ga_p = use_smem_g ? (s_xgabs[col0] + gbase) : (xgabs_coh + static_cast<size_t>(col0) * ngrp + gbase);
                    d[0] = fmaf(g0_0, gs_p[0], fmaf(g0_1, gs_p[1], fmaf(g0_2, gs_p[2], fmaf(g0_3, gs_p[3], d[0]))));
                    d[2] = fmaf(g1_0, gs_p[0], fmaf(g1_1, gs_p[1], fmaf(g1_2, gs_p[2], fmaf(g1_3, gs_p[3], d[2]))));
                    m[0] = fmaf(fabsf(g0_0), ga_p[0], fmaf(fabsf(g0_1), ga_p[1], fmaf(fabsf(g0_2), ga_p[2], fmaf(fabsf(g0_3), ga_p[3], m[0]))));
                    m[2] = fmaf(fabsf(g1_0), ga_p[0], fmaf(fabsf(g1_1), ga_p[1], fmaf(fabsf(g1_2), ga_p[2], fmaf(fabsf(g1_3), ga_p[3], m[2]))));
                }
                if (col1 < batch) {
                    const float* gs_p = use_smem_g ? (s_xgsum[col1] + gbase) : (xgsum_coh + static_cast<size_t>(col1) * ngrp + gbase);
                    const float* ga_p = use_smem_g ? (s_xgabs[col1] + gbase) : (xgabs_coh + static_cast<size_t>(col1) * ngrp + gbase);
                    d[1] = fmaf(g0_0, gs_p[0], fmaf(g0_1, gs_p[1], fmaf(g0_2, gs_p[2], fmaf(g0_3, gs_p[3], d[1]))));
                    d[3] = fmaf(g1_0, gs_p[0], fmaf(g1_1, gs_p[1], fmaf(g1_2, gs_p[2], fmaf(g1_3, gs_p[3], d[3]))));
                    m[1] = fmaf(fabsf(g0_0), ga_p[0], fmaf(fabsf(g0_1), ga_p[1], fmaf(fabsf(g0_2), ga_p[2], fmaf(fabsf(g0_3), ga_p[3], m[1]))));
                    m[3] = fmaf(fabsf(g1_0), ga_p[0], fmaf(fabsf(g1_1), ga_p[1], fmaf(fabsf(g1_2), ga_p[2], fmaf(fabsf(g1_3), ga_p[3], m[3]))));
                }
            }
        }
    }
}

__device__ __forceinline__ void q6_cta_topk_compact(uint64_t (&s_cand)[8][128],
                                                    uint32_t (&s_cnt)[8],
                                                    uint64_t (&s_thresh)[8],
                                                    uint32_t& s_need_compact,
                                                    uint32_t batch,
                                                    uint32_t top_k) {
    const uint32_t tid = threadIdx.x;
    for (uint32_t b = 0u; b < batch; ++b) {
        const uint32_t cnt = s_cnt[b];
        if (cnt > top_k) {
            if (tid >= cnt) s_cand[b][tid] = 0ull;
            __syncthreads();
            bitonic_sort_128_desc_128t(s_cand[b], tid);
            if (tid == 0u) {
                s_cnt[b] = top_k;
                s_thresh[b] = s_cand[b][top_k - 1u];
            }
            __syncthreads();
        }
    }
    if (tid == 0u) s_need_compact = 0u;
    __syncthreads();
}

__device__ __forceinline__ void q6_cta_topk_flush(uint64_t (&s_cand)[8][128],
                                                  const uint32_t (&s_cnt)[8],
                                                  uint64_t* __restrict__ cta_topk,
                                                  uint32_t batch,
                                                  uint32_t top_k) {
    const uint32_t tid = threadIdx.x;
    for (uint32_t b = 0u; b < batch; ++b) {
        if (tid >= s_cnt[b]) s_cand[b][tid] = 0ull;
        __syncthreads();
        bitonic_sort_128_desc_128t(s_cand[b], tid);
        if (tid < top_k) cta_topk[(static_cast<size_t>(b) * gridDim.x + blockIdx.x) * top_k + tid] = s_cand[b][tid];
        __syncthreads();
    }
}

__global__ void q6_screen_lo2inc_prep_x_kernel(const float* __restrict__ x,
                                               uint16_t* __restrict__ x_f16,
                                               float* __restrict__ x_gsum,
                                               float* __restrict__ x_gabs,
                                               uint32_t* __restrict__ d_global_lb_u32,
                                               uint32_t* __restrict__ n_union_dev,
                                               uint32_t* __restrict__ n_true_surv_dev,
                                               uint32_t cols) {
    ::extensa::pdl_wait();
    const float* x_coh = pdl_coherent(x);
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t ngrp = cols >> 5;

    if (b == 0u && tid < 8u) d_global_lb_u32[tid] = 0x007FFFFFu;
    if (b == 0u && tid == 0u) { *n_union_dev = 0u; *n_true_surv_dev = 0u; }

    for (uint32_t gr = warp; gr < ngrp; gr += 4u) {
        const uint32_t k = gr * 32u + lane;
        const float val = ld_coherent_f32(&x_coh[static_cast<size_t>(b) * cols + k]);
        const __half h = __float2half_rn(fminf(fmaxf(val, -65504.0f), 65504.0f));
        x_f16[static_cast<size_t>(b) * cols + k] = *reinterpret_cast<const uint16_t*>(&h);
        const float vh = __half2float(h);
        const float gs = warp_sum(vh);
        const float ga = warp_sum(fabsf(vh));
        if (lane == 0u) {
            x_gsum[static_cast<size_t>(b) * ngrp + gr] = 1.5f * gs;
            x_gabs[static_cast<size_t>(b) * ngrp + gr] = 1.505f * ga;
        }
    }
    ::extensa::pdl_trigger();
}

// Stage 0.5A: Exact p0+p1 warmup scan on rows [0, warmup_rows) to prime d_global_lb_u32 before Pass 1.
template <bool StreamHints, bool PdlV2>
__global__ void __launch_bounds__(128, 4)
q6_screen_lo2inc_warmup_topk_kernel(const Q6ScreenBlock1024Pod* __restrict__ p0_base,
                                    const Q6Lo2Block1024Pod* __restrict__ p1_base,
                                    const float* __restrict__ r_scales,
                                    const uint16_t* __restrict__ x_f16,
                                    uint64_t* __restrict__ cta_topk,
                                    uint32_t batch,
                                    uint32_t top_k,
                                    uint32_t warmup_rows,
                                    uint32_t cols) {
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, c = lane & 3u;
    const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
    const uint64_t pol = stream_evict_policy<StreamHints>();

    __shared__ float s_red[4][16][8];
    __shared__ uint64_t s_cand[8][128];
    __shared__ uint32_t s_cnt[8];
    __shared__ uint64_t s_thresh[8];
    __shared__ uint32_t s_need_compact;
    if (tid < 8u) { s_cnt[tid] = 0u; s_thresh[tid] = 0ull; }
    if (tid == 0u) s_need_compact = 0u;
    if constexpr (PdlV2) ::extensa::pdl_wait();
    const uint16_t* xf16_coh = PdlV2 ? pdl_coherent(x_f16) : x_f16;
    __syncthreads();

    const uint32_t total_tiles = (warmup_rows + 15u) >> 4;
    const uint32_t tiles_per_cta = (total_tiles + gridDim.x - 1u) / gridDim.x;
    const uint32_t t_begin = blockIdx.x * tiles_per_cta;
    const uint32_t t_end = min(total_tiles, t_begin + tiles_per_cta);
    const uint32_t c_lane_mask = 0x11111111u << c, lower_lane_mask = (1u << lane) - 1u;

    for (uint32_t t = t_begin; t < t_end; ++t) {
        const uint32_t r0 = t * 16u + g, r1 = r0 + 8u;
        const bool r0_ok = (r0 < warmup_rows), r1_ok = (r1 < warmup_rows);
        float d[4], m_unused[4];
        q6_bp_tile16_mma<2, StreamHints, PdlV2>(
            p0_base, p1_base, xf16_coh, nullptr, nullptr, nullptr, nullptr, false,
            r0_ok ? r0 : (warmup_rows - 1u), r1_ok ? r1 : (warmup_rows - 1u), batch, cols, pol, d, m_unused);
        s_red[warp][g][col0] = d[0]; s_red[warp][g][col1] = d[1];
        s_red[warp][g + 8u][col0] = d[2]; s_red[warp][g + 8u][col1] = d[3];
        __syncthreads();
        if (warp == 0u) {
            const float sc0 = r0_ok ? r_scales[r0] : 0.0f, sc1 = r1_ok ? r_scales[r1] : 0.0f;
            const uint64_t th0 = (col0 < batch) ? s_thresh[col0] : ~0ull;
            const uint64_t th1 = (col1 < batch) ? s_thresh[col1] : ~0ull;
            uint64_t k00 = 0ull, k01 = 0ull, k10 = 0ull, k11 = 0ull;
            bool p00 = false, p01 = false, p10 = false, p11 = false;
            if (r0_ok && col0 < batch) { k00 = q6_lmhead_order_key((s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0, r0); p00 = (k00 > th0); }
            if (r0_ok && col1 < batch) { k01 = q6_lmhead_order_key((s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0, r0); p01 = (k01 > th1); }
            if (r1_ok && col0 < batch) { k10 = q6_lmhead_order_key((s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1, r1); p10 = (k10 > th0); }
            if (r1_ok && col1 < batch) { k11 = q6_lmhead_order_key((s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1, r1); p11 = (k11 > th1); }
            const uint32_t m00 = __ballot_sync(0xffffffffu, p00) & c_lane_mask, m10 = __ballot_sync(0xffffffffu, p10) & c_lane_mask;
            const uint32_t m01 = __ballot_sync(0xffffffffu, p01) & c_lane_mask, m11 = __ballot_sync(0xffffffffu, p11) & c_lane_mask;
            if ((m00 | m10) && col0 < batch) {
                const uint32_t base = s_cnt[col0], n00 = __popc(m00), n10 = __popc(m10);
                if (p00) s_cand[col0][base + __popc(m00 & lower_lane_mask)] = k00;
                if (p10) s_cand[col0][base + n00 + __popc(m10 & lower_lane_mask)] = k10;
                if (g == 0u) { const uint32_t nc = base + n00 + n10; s_cnt[col0] = nc; if (nc >= 112u) s_need_compact = 1u; }
            }
            if ((m01 | m11) && col1 < batch) {
                const uint32_t base = s_cnt[col1], n01 = __popc(m01), n11 = __popc(m11);
                if (p01) s_cand[col1][base + __popc(m01 & lower_lane_mask)] = k01;
                if (p11) s_cand[col1][base + n01 + __popc(m11 & lower_lane_mask)] = k11;
                if (g == 0u) { const uint32_t nc = base + n01 + n11; s_cnt[col1] = nc; if (nc >= 112u) s_need_compact = 1u; }
            }
        }
        __syncthreads();
        if (s_need_compact) q6_cta_topk_compact(s_cand, s_cnt, s_thresh, s_need_compact, batch, top_k);
    }
    q6_cta_topk_flush(s_cand, s_cnt, cta_topk, batch, top_k);
    if constexpr (PdlV2) ::extensa::pdl_trigger();
}

__device__ __forceinline__ void bitonic_sort_256_desc_256t(uint64_t* s_buf, uint32_t tid) {
    for (uint32_t k_len = 2u; k_len <= 256u; k_len <<= 1) {
        for (uint32_t j_step = k_len >> 1; j_step > 0u; j_step >>= 1) {
            if (tid < 128u) {
                const uint32_t lo = ((tid & ~(j_step - 1u)) << 1) | (tid & (j_step - 1u));
                const uint32_t hi = lo | j_step;
                const uint64_t a = s_buf[lo], bv = s_buf[hi];
                if (((lo & k_len) == 0u) ? (a < bv) : (a > bv)) { s_buf[lo] = bv; s_buf[hi] = a; }
            }
            __syncthreads();
        }
    }
}

// Stage 0.5B: Merge warmup CTA top-K -> warmup_keys[b, top_k] & seed d_global_lb_u32[b].
__global__ void __launch_bounds__(256)
q6_screen_lo2inc_warmup_finalize_kernel(const uint64_t* __restrict__ cta_topk,
                                        uint32_t num_ctas,
                                        uint32_t top_k,
                                        uint64_t* __restrict__ warmup_keys,
                                        uint32_t* __restrict__ d_global_lb_u32) {
    ::extensa::pdl_wait();
    const uint64_t* in = pdl_coherent(cta_topk) + static_cast<size_t>(blockIdx.x) * (num_ctas * top_k);
    const uint32_t tid = threadIdx.x, total = num_ctas * top_k;
    __shared__ uint64_t s_buf[256];
    __shared__ uint32_t s_cnt;
    __shared__ uint64_t s_thresh;
    s_buf[tid] = (tid < total) ? ld_coherent_u64(&in[tid]) : 0ull;
    __syncthreads();
    bitonic_sort_256_desc_256t(s_buf, tid);
    if (tid == 0u) {
        const uint32_t nc = (total < top_k) ? total : top_k;
        s_cnt = nc;
        s_thresh = (nc >= top_k) ? s_buf[top_k - 1u] : 0ull;
    }
    __syncthreads();
    for (uint32_t base = 256u; base < total; base += 192u) {
        const uint64_t th = s_thresh;
        if (tid < 192u && (base + tid) < total) {
            const uint64_t k = ld_coherent_u64(&in[base + tid]);
            if (k > th) s_buf[atomicAdd(&s_cnt, 1u)] = k;
        }
        __syncthreads();
        if (s_cnt > top_k) {
            if (tid >= s_cnt) s_buf[tid] = 0ull;
            __syncthreads();
            bitonic_sort_256_desc_256t(s_buf, tid);
            if (tid == 0u) { s_cnt = top_k; s_thresh = s_buf[top_k - 1u]; }
            __syncthreads();
        }
    }
    if (tid < top_k) warmup_keys[static_cast<size_t>(blockIdx.x) * top_k + tid] = s_buf[tid];
    if (tid == 0u && total >= top_k && s_buf[top_k - 1u] != 0ull) {
        const float kth = q6_lmhead_key_to_f32(s_buf[top_k - 1u]);
        if (isfinite(kth) && kth > -65504.0f) d_global_lb_u32[blockIdx.x] = f32_to_ordered_u32(nextafterf(kth, -FLT_MAX));
    }
    ::extensa::pdl_trigger();
}

// Stage 1 (lo2-inc): Merged Pass 1 (IsTopK=false -> argmax, IsTopK=true -> top-K).
// Reads ONLY Plane 0 (hi4+gs, 544 B/blk), prunes against live d_global_lb_u32, stores cv_f32 + ub_f16 for survivors.
template <bool IsTopK, bool StreamHints, bool PdlV2, bool NeedLbSort>
__global__ void __launch_bounds__(128, 4)
q6_screen_lo2inc_pass1_kernel(const Q6ScreenBlock1024Pod* __restrict__ p0_base,
                              const float* __restrict__ r_scales,
                              const uint16_t* __restrict__ x_f16,
                              const float* __restrict__ x_gsum,
                              const float* __restrict__ x_gabs,
                              uint32_t* __restrict__ d_global_lb_u32,
                              int32_t* __restrict__ union_surv_ids,
                              float* __restrict__ surv_cv_f32,
                              uint16_t* __restrict__ surv_ub_f16,
                              uint32_t* __restrict__ n_union_dev,
                              uint64_t* __restrict__ cta_cand_out,
                              uint32_t max_inc_surv,
                              uint32_t start_row_all,
                              uint32_t batch,
                              uint32_t top_k,
                              uint32_t rows,
                              uint32_t cols) {
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, c = lane & 3u;
    const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
    const uint32_t ngrp = cols >> 5;
    const uint64_t pol = stream_evict_policy<StreamHints>();

    __shared__ float s_xgsum[8][64], s_xgabs[8][64];
    __shared__ float s_red_c[4][16][8], s_red_m[4][16][8];
    __shared__ uint64_t s_cand[IsTopK ? 8 : 1][IsTopK ? 128 : 1];
    __shared__ uint32_t s_cnt[IsTopK ? 8 : 1];
    __shared__ uint64_t s_thresh[IsTopK ? 8 : 1];
    __shared__ uint32_t s_lb_cand[(IsTopK && NeedLbSort) ? 8 : 1][(IsTopK && NeedLbSort) ? 128 : 1];
    __shared__ uint32_t s_lb_cnt[(IsTopK && NeedLbSort) ? 8 : 1];
    __shared__ uint32_t s_lb_thresh[(IsTopK && NeedLbSort) ? 8 : 1];
    __shared__ uint32_t s_lb_primed[(IsTopK && NeedLbSort) ? 8 : 1];
    __shared__ uint32_t s_need_compact, s_need_lb_compact;

    if (tid < 8u) {
        if constexpr (IsTopK) {
            s_cnt[tid] = 0u; s_thresh[tid] = 0ull;
            if constexpr (NeedLbSort) { s_lb_cnt[tid] = 0u; s_lb_thresh[tid] = 0x007FFFFFu; s_lb_primed[tid] = 0u; }
        }
    }
    if (tid == 0u) { s_need_compact = 0u; s_need_lb_compact = 0u; }
    if constexpr (PdlV2) ::extensa::pdl_wait();
    const uint16_t* xf16_coh = PdlV2 ? pdl_coherent(x_f16) : x_f16;
    const float* xgsum_coh = PdlV2 ? pdl_coherent(x_gsum) : x_gsum;
    const float* xgabs_coh = PdlV2 ? pdl_coherent(x_gabs) : x_gabs;

    const bool use_smem_g = (ngrp <= 64u);
    if (use_smem_g) {
        const uint32_t tot = batch * ngrp;
        for (uint32_t idx = tid; idx < tot; idx += 128u) {
            const uint32_t b = idx / ngrp, gr = idx - b * ngrp;
            s_xgsum[b][gr] = PdlV2 ? ld_coherent_f32(&xgsum_coh[idx]) : xgsum_coh[idx];
            s_xgabs[b][gr] = PdlV2 ? ld_coherent_f32(&xgabs_coh[idx]) : xgabs_coh[idx];
        }
    }
    __syncthreads();

    uint64_t best_c0 = 0ull, best_c1 = 0ull;
    uint32_t local_lb0 = (col0 < batch) ? ld_coherent_u32(&d_global_lb_u32[col0]) : 0x007FFFFFu;
    uint32_t local_lb1 = (col1 < batch) ? ld_coherent_u32(&d_global_lb_u32[col1]) : 0x007FFFFFu;

    const uint32_t rem_rows = (rows > start_row_all) ? (rows - start_row_all) : 0u;
    const uint32_t total_tiles = (rem_rows + 15u) >> 4;
    const uint32_t tiles_per_cta = (total_tiles + gridDim.x - 1u) / gridDim.x;
    const uint32_t t_begin = blockIdx.x * tiles_per_cta;
    const uint32_t t_end = min(total_tiles, t_begin + tiles_per_cta);
    const uint32_t c_lane_mask = 0x11111111u << c, lower_lane_mask = (1u << lane) - 1u, lower_g_mask = (1u << (g << 2)) - 1u;

    for (uint32_t t = t_begin; t < t_end; ++t) {
        const uint32_t r0 = start_row_all + t * 16u + g, r1 = r0 + 8u;
        const bool r0_ok = (r0 < rows), r1_ok = (r1 < rows);
        float d[4], m[4];
        q6_bp_tile16_mma<0, StreamHints, PdlV2>(
            p0_base, nullptr, xf16_coh, xgsum_coh, xgabs_coh, s_xgsum, s_xgabs, use_smem_g,
            r0_ok ? r0 : (rows - 1u), r1_ok ? r1 : (rows - 1u), batch, cols, pol, d, m);

        s_red_c[warp][g][col0] = d[0]; s_red_c[warp][g][col1] = d[1];
        s_red_c[warp][g + 8u][col0] = d[2]; s_red_c[warp][g + 8u][col1] = d[3];
        s_red_m[warp][g][col0] = m[0]; s_red_m[warp][g][col1] = m[1];
        s_red_m[warp][g + 8u][col0] = m[2]; s_red_m[warp][g + 8u][col1] = m[3];
        __syncthreads();

        if (warp == 0u) {
            if constexpr (!IsTopK || NeedLbSort) {
                if (col0 < batch) { const uint32_t glb = *static_cast<const volatile uint32_t*>(&d_global_lb_u32[col0]); if (glb > local_lb0) local_lb0 = glb; }
                if (col1 < batch) { const uint32_t glb = *static_cast<const volatile uint32_t*>(&d_global_lb_u32[col1]); if (glb > local_lb1) local_lb1 = glb; }
            }
            const float lb_f0 = ordered_u32_to_f32(local_lb0), lb_f1 = ordered_u32_to_f32(local_lb1);
            const float sc0 = r0_ok ? r_scales[r0] : 0.0f, asc0 = fabsf(sc0);
            const float sc1 = r1_ok ? r_scales[r1] : 0.0f, asc1 = fabsf(sc1);

            uint64_t th0 = ~0ull, th1 = ~0ull, k00 = 0ull, k01 = 0ull, k10 = 0ull, k11 = 0ull;
            uint32_t lth0 = ~0u, lth1 = ~0u, lu00 = 0x007FFFFFu, lu01 = 0x007FFFFFu, lu10 = 0x007FFFFFu, lu11 = 0x007FFFFFu;
            bool p00 = false, p01 = false, p10 = false, p11 = false, lp00 = false, lp01 = false, lp10 = false, lp11 = false;
            if constexpr (IsTopK) {
                if (col0 < batch) th0 = s_thresh[col0];
                if (col1 < batch) th1 = s_thresh[col1];
                if constexpr (NeedLbSort) { if (col0 < batch) lth0 = s_lb_thresh[col0]; if (col1 < batch) lth1 = s_lb_thresh[col1]; }
            }
            float cv00 = 0.0f, cv01 = 0.0f, cv10 = 0.0f, cv11 = 0.0f;
            float ub00 = -INFINITY, ub01 = -INFINITY, ub10 = -INFINITY, ub11 = -INFINITY;
            uint32_t new_lb0 = local_lb0, new_lb1 = local_lb1;

            auto eval_pt = [&](bool ok, uint32_t row, uint32_t rg, uint32_t col, float sc, float asc,
                               uint64_t th, uint32_t lth, float& cv, float& ub, uint64_t& key, bool& pk,
                               uint32_t& lu, bool& lpk, uint64_t& best_c, uint32_t& nlb) {
                if (!ok || col >= batch) return;
                cv = (s_red_c[0][rg][col] + s_red_c[1][rg][col] + s_red_c[2][rg][col] + s_red_c[3][rg][col]) * sc;
                const float mv = (s_red_m[0][rg][col] + s_red_m[1][rg][col] + s_red_m[2][rg][col] + s_red_m[3][rg][col]) * asc + 1e-4f + 1e-5f * fabsf(cv);
                ub = cv + mv;
                key = q6_lmhead_order_key(cv, row);
                if constexpr (IsTopK) {
                    pk = (key > th);
                    if constexpr (NeedLbSort) {
                        const float lb = cv - mv;
                        if (isfinite(lb) && lb > -65504.0f) { lu = f32_to_ordered_u32(nextafterf(lb, -FLT_MAX)); lpk = (lu > lth); }
                    }
                } else {
                    if (key > best_c) best_c = key;
                    const float lb = cv - mv;
                    if (isfinite(lb) && lb > -65504.0f) { const uint32_t lbu = f32_to_ordered_u32(nextafterf(lb, -FLT_MAX)); if (lbu > nlb) nlb = lbu; }
                }
            };
            eval_pt(r0_ok, r0, g,      col0, sc0, asc0, th0, lth0, cv00, ub00, k00, p00, lu00, lp00, best_c0, new_lb0);
            eval_pt(r0_ok, r0, g,      col1, sc0, asc0, th1, lth1, cv01, ub01, k01, p01, lu01, lp01, best_c1, new_lb1);
            eval_pt(r1_ok, r1, g + 8u, col0, sc1, asc1, th0, lth0, cv10, ub10, k10, p10, lu10, lp10, best_c0, new_lb0);
            eval_pt(r1_ok, r1, g + 8u, col1, sc1, asc1, th1, lth1, cv11, ub11, k11, p11, lu11, lp11, best_c1, new_lb1);

            if constexpr (!IsTopK) {
#pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    new_lb0 = max(new_lb0, __shfl_xor_sync(0xffffffffu, new_lb0, off, 32));
                    new_lb1 = max(new_lb1, __shfl_xor_sync(0xffffffffu, new_lb1, off, 32));
                }
                if (new_lb0 > local_lb0) { local_lb0 = new_lb0; if (g == 0u && col0 < batch) atomicMax(&d_global_lb_u32[col0], new_lb0); }
                if (new_lb1 > local_lb1) { local_lb1 = new_lb1; if (g == 0u && col1 < batch) atomicMax(&d_global_lb_u32[col1], new_lb1); }
            }

            const float lf0 = IsTopK ? lb_f0 : ordered_u32_to_f32(local_lb0);
            const float lf1 = IsTopK ? lb_f1 : ordered_u32_to_f32(local_lb1);
            int s0_i = (r0_ok && ((col0 < batch && (ub00 >= lf0 || !isfinite(ub00))) || (col1 < batch && (ub01 >= lf1 || !isfinite(ub01))))) ? 1 : 0;
            s0_i |= __shfl_xor_sync(0xffffffffu, s0_i, 1); s0_i |= __shfl_xor_sync(0xffffffffu, s0_i, 2);
            const bool s0 = (s0_i != 0);
            int s1_i = (r1_ok && ((col0 < batch && (ub10 >= lf0 || !isfinite(ub10))) || (col1 < batch && (ub11 >= lf1 || !isfinite(ub11))))) ? 1 : 0;
            s1_i |= __shfl_xor_sync(0xffffffffu, s1_i, 1); s1_i |= __shfl_xor_sync(0xffffffffu, s1_i, 2);
            const bool s1 = (s1_i != 0);

            const uint32_t sm0 = __ballot_sync(0xffffffffu, c == 0u && s0), sm1 = __ballot_sync(0xffffffffu, c == 0u && s1);
            const uint32_t sn0 = __popc(sm0), sn1 = __popc(sm1);
            if (sn0 + sn1 > 0u) {
                uint32_t base = 0u;
                if (lane == 0u) base = atomicAdd(n_union_dev, sn0 + sn1);
                base = __shfl_sync(0xffffffffu, base, 0);
                if (s0) {
                    const uint32_t pos = base + __popc(sm0 & lower_g_mask);
                    if (c == 0u) union_surv_ids[pos] = static_cast<int32_t>(r0);
                    if (pos < max_inc_surv) {
                        if (col0 < batch) { surv_cv_f32[static_cast<size_t>(pos) * batch + col0] = cv00; surv_ub_f16[static_cast<size_t>(pos) * batch + col0] = f32_to_f16_round_up_safe(ub00); }
                        if (col1 < batch) { surv_cv_f32[static_cast<size_t>(pos) * batch + col1] = cv01; surv_ub_f16[static_cast<size_t>(pos) * batch + col1] = f32_to_f16_round_up_safe(ub01); }
                    }
                }
                if (s1) {
                    const uint32_t pos = base + sn0 + __popc(sm1 & lower_g_mask);
                    if (c == 0u) union_surv_ids[pos] = static_cast<int32_t>(r1);
                    if (pos < max_inc_surv) {
                        if (col0 < batch) { surv_cv_f32[static_cast<size_t>(pos) * batch + col0] = cv10; surv_ub_f16[static_cast<size_t>(pos) * batch + col0] = f32_to_f16_round_up_safe(ub10); }
                        if (col1 < batch) { surv_cv_f32[static_cast<size_t>(pos) * batch + col1] = cv11; surv_ub_f16[static_cast<size_t>(pos) * batch + col1] = f32_to_f16_round_up_safe(ub11); }
                    }
                }
            }

            if constexpr (IsTopK) {
                const uint32_t m00 = __ballot_sync(0xffffffffu, p00) & c_lane_mask, m10 = __ballot_sync(0xffffffffu, p10) & c_lane_mask;
                const uint32_t m01 = __ballot_sync(0xffffffffu, p01) & c_lane_mask, m11 = __ballot_sync(0xffffffffu, p11) & c_lane_mask;
                if ((m00 | m10) && col0 < batch) {
                    const uint32_t base = s_cnt[col0], n00 = __popc(m00), n10 = __popc(m10);
                    if (p00) s_cand[col0][base + __popc(m00 & lower_lane_mask)] = k00;
                    if (p10) s_cand[col0][base + n00 + __popc(m10 & lower_lane_mask)] = k10;
                    if (g == 0u) { const uint32_t nc = base + n00 + n10; s_cnt[col0] = nc; if (nc >= 112u) s_need_compact = 1u; }
                }
                if ((m01 | m11) && col1 < batch) {
                    const uint32_t base = s_cnt[col1], n01 = __popc(m01), n11 = __popc(m11);
                    if (p01) s_cand[col1][base + __popc(m01 & lower_lane_mask)] = k01;
                    if (p11) s_cand[col1][base + n01 + __popc(m11 & lower_lane_mask)] = k11;
                    if (g == 0u) { const uint32_t nc = base + n01 + n11; s_cnt[col1] = nc; if (nc >= 112u) s_need_compact = 1u; }
                }
                if constexpr (NeedLbSort) {
                    const uint32_t lm00 = __ballot_sync(0xffffffffu, lp00) & c_lane_mask, lm10 = __ballot_sync(0xffffffffu, lp10) & c_lane_mask;
                    const uint32_t lm01 = __ballot_sync(0xffffffffu, lp01) & c_lane_mask, lm11 = __ballot_sync(0xffffffffu, lp11) & c_lane_mask;
                    if ((lm00 | lm10) && col0 < batch) {
                        const uint32_t base = s_lb_cnt[col0], n00 = __popc(lm00), n10 = __popc(lm10);
                        if (lp00) s_lb_cand[col0][base + __popc(lm00 & lower_lane_mask)] = lu00;
                        if (lp10) s_lb_cand[col0][base + n00 + __popc(lm10 & lower_lane_mask)] = lu10;
                        if (g == 0u) { const uint32_t nc = base + n00 + n10; s_lb_cnt[col0] = nc; if (nc >= 112u || (!s_lb_primed[col0] && nc >= top_k)) s_need_lb_compact = 1u; }
                    }
                    if ((lm01 | lm11) && col1 < batch) {
                        const uint32_t base = s_lb_cnt[col1], n01 = __popc(lm01), n11 = __popc(lm11);
                        if (lp01) s_lb_cand[col1][base + __popc(lm01 & lower_lane_mask)] = lu01;
                        if (lp11) s_lb_cand[col1][base + n01 + __popc(lm11 & lower_lane_mask)] = lu11;
                        if (g == 0u) { const uint32_t nc = base + n01 + n11; s_lb_cnt[col1] = nc; if (nc >= 112u || (!s_lb_primed[col1] && nc >= top_k)) s_need_lb_compact = 1u; }
                    }
                }
            }
        }
        __syncthreads();
        if constexpr (IsTopK) {
            if (s_need_compact) q6_cta_topk_compact(s_cand, s_cnt, s_thresh, s_need_compact, batch, top_k);
            if constexpr (NeedLbSort) {
                if (s_need_lb_compact) {
                    for (uint32_t b = 0u; b < batch; ++b) {
                        const uint32_t cnt = s_lb_cnt[b];
                        if (cnt >= top_k) {
                            if (tid >= cnt) s_lb_cand[b][tid] = 0x007FFFFFu;
                            __syncthreads();
                            bitonic_sort_128_desc_u32_128t(s_lb_cand[b], tid);
                            if (tid == 0u) {
                                s_lb_cnt[b] = top_k;
                                const uint32_t kth = s_lb_cand[b][top_k - 1u];
                                s_lb_thresh[b] = kth; s_lb_primed[b] = 1u;
                                if (kth > 0x007FFFFFu) atomicMax(&d_global_lb_u32[b], kth);
                            }
                            __syncthreads();
                        }
                    }
                    if (tid == 0u) s_need_lb_compact = 0u;
                    __syncthreads();
                }
            }
        }
    }

    if constexpr (IsTopK) {
        q6_cta_topk_flush(s_cand, s_cnt, cta_cand_out, batch, top_k);
    } else if (warp == 0u) {
#pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            best_c0 = max(best_c0, __shfl_xor_sync(0xffffffffu, best_c0, off, 32));
            best_c1 = max(best_c1, __shfl_xor_sync(0xffffffffu, best_c1, off, 32));
        }
        if (g == 0u) {
            if (col0 < batch) cta_cand_out[static_cast<size_t>(col0) * gridDim.x + blockIdx.x] = best_c0;
            if (col1 < batch) cta_cand_out[static_cast<size_t>(col1) * gridDim.x + blockIdx.x] = best_c1;
        }
    }
    if constexpr (PdlV2) ::extensa::pdl_trigger();
}

// Stage 2A (lo2-inc): Merge argmax seeds across CTAs, compute exact p0+p1 logit, emit thr_f32 + seed_keys.
__global__ void __launch_bounds__(128)
q6_screen_lo2inc_eval_seeds_argmax_kernel(const Q6ScreenBlock1024Pod* __restrict__ p0_base,
                                          const Q6Lo2Block1024Pod* __restrict__ p1_base,
                                          const float* __restrict__ r_scales,
                                          const uint16_t* __restrict__ x_f16,
                                          const uint64_t* __restrict__ cta_best_c,
                                          const uint32_t* __restrict__ d_global_lb_u32,
                                          uint32_t num_ctas,
                                          float* __restrict__ thr_f32,
                                          uint64_t* __restrict__ seed_keys,
                                          uint32_t batch,
                                          uint32_t rows,
                                          uint32_t cols) {
    ::extensa::pdl_wait();
    const uint16_t* xf16_c = pdl_coherent(x_f16);
    const uint64_t* cbest_c = pdl_coherent(cta_best_c);
    const uint32_t* glb_c = pdl_coherent(d_global_lb_u32);
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, c = lane & 3u;
    const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;

    __shared__ int32_t s_seed_id[8];
    __shared__ float s_red[4][16][8];
    if (tid < 8u) {
        uint64_t best = 0ull;
        if (tid < batch) {
            const uint64_t* row = cbest_c + static_cast<size_t>(tid) * num_ctas;
            for (uint32_t i = 0u; i < num_ctas; ++i) best = max(best, ld_coherent_u64(&row[i]));
        }
        s_seed_id[tid] = (tid < batch && best != 0ull) ? q6_lmhead_key_to_id(best) : 0;
    }
    __syncthreads();

    const uint32_t r0_s = (g < batch && s_seed_id[g] >= 0 && static_cast<uint32_t>(s_seed_id[g]) < rows)
                              ? static_cast<uint32_t>(s_seed_id[g]) : 0u;
    float d[4], m_unused[4];
    q6_bp_tile16_mma<2, false, true>(
        p0_base, p1_base, xf16_c, nullptr, nullptr, nullptr, nullptr, false,
        r0_s, 0u, batch, cols, 0ull, d, m_unused);
    s_red[warp][g][col0] = d[0]; s_red[warp][g][col1] = d[1];
    __syncthreads();
    if (tid < batch) {
        const float v = (s_red[0][tid][tid] + s_red[1][tid][tid] + s_red[2][tid][tid] + s_red[3][tid][tid]) * r_scales[s_seed_id[tid]];
        const float glb = ordered_u32_to_f32(ld_coherent_u32(&glb_c[tid]));
        const float best_t = (isfinite(v) && v > glb) ? v : glb;
        thr_f32[tid] = (isfinite(best_t) && best_t > -65504.0f) ? nextafterf(best_t, -FLT_MAX) : -INFINITY;
        seed_keys[tid] = q6_lmhead_order_key(v, static_cast<uint32_t>(s_seed_id[tid]));
    }
    ::extensa::pdl_trigger();
}

// Stage 2B (lo2-inc): Tightest provable exact top-K threshold = max(d_global_lb, min(seed_vals)).
__global__ void __launch_bounds__(64)
q6_screen_lo2inc_topk_thr_kernel(const int32_t* __restrict__ seed_ids,
                                 const float* __restrict__ seed_vals,
                                 const uint32_t* __restrict__ d_global_lb_u32,
                                 float* __restrict__ thr_f32,
                                 uint32_t top_k,
                                 uint32_t rows) {
    ::extensa::pdl_wait();
    const int32_t* sids_c = pdl_coherent(seed_ids);
    const float* svals_c = pdl_coherent(seed_vals);
    const uint32_t* glb_c = pdl_coherent(d_global_lb_u32);
    const uint32_t b = blockIdx.x, tid = threadIdx.x;
    if (rows < top_k) { if (tid == 0u) thr_f32[b] = -INFINITY; ::extensa::pdl_trigger(); return; }
    float v = FLT_MAX;
    bool valid = true;
    if (tid < top_k) {
        const int32_t id = ld_coherent_i32(&sids_c[static_cast<size_t>(b) * top_k + tid]);
        v = ld_coherent_f32(&svals_c[static_cast<size_t>(b) * top_k + tid]);
        if (id < 0 || static_cast<uint32_t>(id) >= rows || !isfinite(v)) valid = false;
    }
    __shared__ float s_min[64];
    __shared__ uint32_t s_ok;
    if (tid == 0u) s_ok = 1u;
    s_min[tid] = v;
    __syncthreads();
    if (!valid) atomicAnd(&s_ok, 0u);
    __syncthreads();
    if (tid == 0u) {
        float best_t = ordered_u32_to_f32(ld_coherent_u32(&glb_c[b]));
        if (s_ok) {
            float mv = s_min[0];
            for (uint32_t i = 1u; i < top_k; ++i) mv = fminf(mv, s_min[i]);
            if (isfinite(mv) && mv > best_t) best_t = mv;
        }
        thr_f32[b] = (isfinite(best_t) && best_t > -65504.0f) ? nextafterf(best_t, -FLT_MAX) : -INFINITY;
    }
    ::extensa::pdl_trigger();
}

// Stage 3 (lo2-inc): Merged Pass 2 Incremental Rescore (reads ONLY lo2_pair 256 B + gs 32 B = 288 B/blk!).
// Finalists within margin of s_thr[b] (~0.2%) get exact 0-ULP mma_q6_bp polish -> 100% bit-exact (0 ULP)!
template <bool IsTopK, bool StreamHints, bool PdlV2>
__global__ void __launch_bounds__(128, 4)
q6_screen_lo2inc_rescore_kernel(const Q6ScreenBlock1024Pod* __restrict__ p0_base,
                                const Q6Lo2Block1024Pod* __restrict__ p1_base,
                                const float* __restrict__ r_scales,
                                const uint16_t* __restrict__ x_f16,
                                const int32_t* __restrict__ surv_ids,
                                const float* __restrict__ surv_cv_f32,
                                const uint16_t* __restrict__ surv_ub_f16,
                                const uint32_t* __restrict__ n_surv_dev,
                                const float* __restrict__ thr_f32,
                                const uint64_t* __restrict__ init_keys,
                                uint32_t* __restrict__ n_true_surv_dev,
                                uint64_t* __restrict__ cta_out,
                                uint32_t max_inc_surv,
                                uint32_t batch,
                                uint32_t top_k,
                                uint32_t rows,
                                uint32_t cols) {
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, c = lane & 3u;
    const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
    const uint64_t pol = stream_evict_policy<StreamHints>();

    if constexpr (PdlV2) ::extensa::pdl_wait();
    const uint16_t* xf16_coh = PdlV2 ? pdl_coherent(x_f16) : x_f16;
    const int32_t* sids_coh = PdlV2 ? pdl_coherent(surv_ids) : surv_ids;
    const float* scv_coh = PdlV2 ? pdl_coherent(surv_cv_f32) : surv_cv_f32;
    const uint16_t* sub_coh = PdlV2 ? pdl_coherent(surv_ub_f16) : surv_ub_f16;
    const uint32_t n_surv = PdlV2 ? ld_coherent_u32(pdl_coherent(n_surv_dev)) : *n_surv_dev;
    const float* thr_coh = PdlV2 ? pdl_coherent(thr_f32) : thr_f32;

    __shared__ float s_thr[8], s_red[4][16][8];
    __shared__ uint32_t s_live_inc[16], s_tmp_inc[16], s_inc_cnt, s_full_cnt, s_tinc_cnt, s_tfull_cnt;
    __shared__ int32_t s_live_full[32], s_tmp_full[16];
    __shared__ uint64_t s_cand[IsTopK ? 8 : 1][IsTopK ? 128 : 1];
    __shared__ uint32_t s_cnt[IsTopK ? 8 : 1];
    __shared__ uint64_t s_thresh[IsTopK ? 8 : 1];
    __shared__ uint32_t s_need_compact;

    if (tid < 8u) {
        s_thr[tid] = (tid < batch) ? (PdlV2 ? ld_coherent_f32(&thr_coh[tid]) : thr_coh[tid]) : INFINITY;
        if constexpr (IsTopK) { s_cnt[tid] = 0u; s_thresh[tid] = 0ull; }
    }
    if (tid == 0u) { s_inc_cnt = 0u; s_full_cnt = 0u; s_need_compact = 0u; }
    __syncthreads();

    uint64_t best0 = 0ull, best1 = 0ull;
    if (blockIdx.x == 0u && init_keys != nullptr) {
        const uint64_t* ik_coh = PdlV2 ? pdl_coherent(init_keys) : init_keys;
        if constexpr (IsTopK) {
            for (uint32_t b = 0u; b < batch; ++b) {
                if (tid < top_k) s_cand[b][tid] = PdlV2 ? ld_coherent_u64(&ik_coh[static_cast<size_t>(b) * top_k + tid])
                                                        : ik_coh[static_cast<size_t>(b) * top_k + tid];
                if (tid == 0u) {
                    s_cnt[b] = top_k;
                    s_thresh[b] = PdlV2 ? ld_coherent_u64(&ik_coh[static_cast<size_t>(b) * top_k + (top_k - 1u)])
                                        : ik_coh[static_cast<size_t>(b) * top_k + (top_k - 1u)];
                }
            }
            __syncthreads();
        } else if (warp == 0u && g == 0u) {
            if (col0 < batch) best0 = PdlV2 ? ld_coherent_u64(&ik_coh[col0]) : ik_coh[col0];
            if (col1 < batch) best1 = PdlV2 ? ld_coherent_u64(&ik_coh[col1]) : ik_coh[col1];
        }
    }

    const uint32_t c_lane_mask = 0x11111111u << c, lower_lane_mask = (1u << lane) - 1u;

    auto eval_full_tile = [&](uint32_t n_act) {
        const bool ok0 = (g < n_act), ok1 = ((g + 8u) < n_act);
        const int32_t id0 = ok0 ? s_live_full[g] : 0, id1 = ok1 ? s_live_full[g + 8u] : 0;
        const uint32_t r0_s = (ok0 && id0 >= 0 && static_cast<uint32_t>(id0) < rows) ? static_cast<uint32_t>(id0) : 0u;
        const uint32_t r1_s = (ok1 && id1 >= 0 && static_cast<uint32_t>(id1) < rows) ? static_cast<uint32_t>(id1) : 0u;
        float d[4], m_unused[4];
        q6_bp_tile16_mma<2, StreamHints, PdlV2>(
            p0_base, p1_base, xf16_coh, nullptr, nullptr, nullptr, nullptr, false,
            r0_s, r1_s, batch, cols, pol, d, m_unused);
        s_red[warp][g][col0] = d[0]; s_red[warp][g][col1] = d[1];
        s_red[warp][g + 8u][col0] = d[2]; s_red[warp][g + 8u][col1] = d[3];
        __syncthreads();

        if (warp == 0u) {
            const float sc0 = ok0 ? r_scales[r0_s] : 0.0f, sc1 = ok1 ? r_scales[r1_s] : 0.0f;
            float v00 = 0.0f, v01 = 0.0f, v10 = 0.0f, v11 = 0.0f;
            if (ok0 && col0 < batch) v00 = (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0;
            if (ok0 && col1 < batch) v01 = (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0;
            if (ok1 && col0 < batch) v10 = (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1;
            if (ok1 && col1 < batch) v11 = (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1;
            if constexpr (IsTopK) {
                const uint64_t th0 = (col0 < batch) ? s_thresh[col0] : ~0ull, th1 = (col1 < batch) ? s_thresh[col1] : ~0ull;
                uint64_t k00 = 0ull, k01 = 0ull, k10 = 0ull, k11 = 0ull;
                bool p00 = false, p01 = false, p10 = false, p11 = false;
                if (ok0 && col0 < batch) { k00 = q6_lmhead_order_key(v00, r0_s); p00 = (k00 > th0); }
                if (ok0 && col1 < batch) { k01 = q6_lmhead_order_key(v01, r0_s); p01 = (k01 > th1); }
                if (ok1 && col0 < batch) { k10 = q6_lmhead_order_key(v10, r1_s); p10 = (k10 > th0); }
                if (ok1 && col1 < batch) { k11 = q6_lmhead_order_key(v11, r1_s); p11 = (k11 > th1); }
                const uint32_t m00 = __ballot_sync(0xffffffffu, p00) & c_lane_mask, m10 = __ballot_sync(0xffffffffu, p10) & c_lane_mask;
                const uint32_t m01 = __ballot_sync(0xffffffffu, p01) & c_lane_mask, m11 = __ballot_sync(0xffffffffu, p11) & c_lane_mask;
                if ((m00 | m10) && col0 < batch) {
                    const uint32_t base = s_cnt[col0], n00 = __popc(m00), n10 = __popc(m10);
                    if (p00) s_cand[col0][base + __popc(m00 & lower_lane_mask)] = k00;
                    if (p10) s_cand[col0][base + n00 + __popc(m10 & lower_lane_mask)] = k10;
                    if (g == 0u) { const uint32_t nc = base + n00 + n10; s_cnt[col0] = nc; if (nc >= 112u) s_need_compact = 1u; }
                }
                if ((m01 | m11) && col1 < batch) {
                    const uint32_t base = s_cnt[col1], n01 = __popc(m01), n11 = __popc(m11);
                    if (p01) s_cand[col1][base + __popc(m01 & lower_lane_mask)] = k01;
                    if (p11) s_cand[col1][base + n01 + __popc(m11 & lower_lane_mask)] = k11;
                    if (g == 0u) { const uint32_t nc = base + n01 + n11; s_cnt[col1] = nc; if (nc >= 112u) s_need_compact = 1u; }
                }
            } else {
                if (ok0 && col0 < batch) best0 = max(best0, q6_lmhead_order_key(v00, r0_s));
                if (ok0 && col1 < batch) best1 = max(best1, q6_lmhead_order_key(v01, r0_s));
                if (ok1 && col0 < batch) best0 = max(best0, q6_lmhead_order_key(v10, r1_s));
                if (ok1 && col1 < batch) best1 = max(best1, q6_lmhead_order_key(v11, r1_s));
            }
        }
        __syncthreads();
        if constexpr (IsTopK) {
            if (s_need_compact) q6_cta_topk_compact(s_cand, s_cnt, s_thresh, s_need_compact, batch, top_k);
        }
    };

    auto eval_inc_tile = [&](uint32_t n_act) {
        const bool ok0 = (g < n_act), ok1 = ((g + 8u) < n_act);
        const uint32_t idx0 = ok0 ? s_live_inc[g] : 0u, idx1 = ok1 ? s_live_inc[g + 8u] : 0u;
        const int32_t id0 = ok0 ? (PdlV2 ? ld_coherent_i32(&sids_coh[idx0]) : sids_coh[idx0]) : 0;
        const int32_t id1 = ok1 ? (PdlV2 ? ld_coherent_i32(&sids_coh[idx1]) : sids_coh[idx1]) : 0;
        const uint32_t r0_s = (ok0 && id0 >= 0 && static_cast<uint32_t>(id0) < rows) ? static_cast<uint32_t>(id0) : 0u;
        const uint32_t r1_s = (ok1 && id1 >= 0 && static_cast<uint32_t>(id1) < rows) ? static_cast<uint32_t>(id1) : 0u;
        float d[4], m_unused[4];
        q6_bp_tile16_mma<1, StreamHints, PdlV2>(
            p0_base, p1_base, xf16_coh, nullptr, nullptr, nullptr, nullptr, false,
            r0_s, r1_s, batch, cols, pol, d, m_unused);
        s_red[warp][g][col0] = d[0]; s_red[warp][g][col1] = d[1];
        s_red[warp][g + 8u][col0] = d[2]; s_red[warp][g + 8u][col1] = d[3];
        __syncthreads();

        if (warp == 0u) {
            float v00 = -INFINITY, v01 = -INFINITY, v10 = -INFINITY, v11 = -INFINITY;
            const float sc0 = ok0 ? r_scales[r0_s] : 0.0f, sc1 = ok1 ? r_scales[r1_s] : 0.0f;
            if (ok0 && col0 < batch) v00 = (PdlV2 ? ld_coherent_f32(&scv_coh[static_cast<size_t>(idx0) * batch + col0]) : scv_coh[static_cast<size_t>(idx0) * batch + col0]) + (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0;
            if (ok0 && col1 < batch) v01 = (PdlV2 ? ld_coherent_f32(&scv_coh[static_cast<size_t>(idx0) * batch + col1]) : scv_coh[static_cast<size_t>(idx0) * batch + col1]) + (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0;
            if (ok1 && col0 < batch) v10 = (PdlV2 ? ld_coherent_f32(&scv_coh[static_cast<size_t>(idx1) * batch + col0]) : scv_coh[static_cast<size_t>(idx1) * batch + col0]) + (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1;
            if (ok1 && col1 < batch) v11 = (PdlV2 ? ld_coherent_f32(&scv_coh[static_cast<size_t>(idx1) * batch + col1]) : scv_coh[static_cast<size_t>(idx1) * batch + col1]) + (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1;
            int f0_i = (ok0 && ((col0 < batch && (!isfinite(v00) || v00 >= s_thr[col0] - (2e-3f + 1e-4f * fabsf(v00)))) ||
                                (col1 < batch && (!isfinite(v01) || v01 >= s_thr[col1] - (2e-3f + 1e-4f * fabsf(v01)))))) ? 1 : 0;
            f0_i |= __shfl_xor_sync(0xffffffffu, f0_i, 1); f0_i |= __shfl_xor_sync(0xffffffffu, f0_i, 2);
            const bool f0 = (f0_i != 0);
            int f1_i = (ok1 && ((col0 < batch && (!isfinite(v10) || v10 >= s_thr[col0] - (2e-3f + 1e-4f * fabsf(v10)))) ||
                                (col1 < batch && (!isfinite(v11) || v11 >= s_thr[col1] - (2e-3f + 1e-4f * fabsf(v11)))))) ? 1 : 0;
            f1_i |= __shfl_xor_sync(0xffffffffu, f1_i, 1); f1_i |= __shfl_xor_sync(0xffffffffu, f1_i, 2);
            const bool f1 = (f1_i != 0);
            const uint32_t fm0 = __ballot_sync(0xffffffffu, c == 0u && f0), fm1 = __ballot_sync(0xffffffffu, c == 0u && f1);
            const uint32_t fn0 = __popc(fm0), fn1 = __popc(fm1);
            if (fn0 + fn1 > 0u) {
                const uint32_t fbase = s_full_cnt, lgm = (1u << (g << 2)) - 1u;
                if (c == 0u && f0) s_live_full[fbase + __popc(fm0 & lgm)] = static_cast<int32_t>(r0_s);
                if (c == 0u && f1) s_live_full[fbase + fn0 + __popc(fm1 & lgm)] = static_cast<int32_t>(r1_s);
                if (lane == 0u) s_full_cnt = fbase + fn0 + fn1;
            }
        }
        __syncthreads();
        if (s_full_cnt >= 16u) {
            eval_full_tile(16u);
            const uint32_t rem = s_full_cnt - 16u;
            if (tid < rem) s_live_full[tid] = s_live_full[16u + tid];
            if (tid == 0u) s_full_cnt = rem;
            __syncthreads();
        }
    };

    const uint32_t stride = gridDim.x * 16u;
    for (uint32_t idx_base = blockIdx.x * 16u; idx_base < n_surv; idx_base += stride) {
        if (warp == 0u) {
            bool keep_inc = false, keep_full = false;
            const uint32_t idx = idx_base + lane;
            if (lane < 16u && idx < n_surv) {
                if (idx < max_inc_surv) {
                    const uint16_t* ubp = sub_coh + static_cast<size_t>(idx) * batch;
                    for (uint32_t b = 0u; b < batch; ++b) {
                        const uint16_t ub_raw = PdlV2 ? ld_coherent_u16(&ubp[b]) : ubp[b];
                        const float uv = __half2float(__ushort_as_half(ub_raw));
                        if (uv >= s_thr[b] || isnan(uv)) { keep_inc = true; break; }
                    }
                } else {
                    keep_full = true;
                }
            }
            const uint32_t mi = __ballot_sync(0xffffffffu, keep_inc), mf = __ballot_sync(0xffffffffu, keep_full);
            const uint32_t ni = __popc(mi), nf = __popc(mf);
            if (keep_inc) s_tmp_inc[__popc(mi & ((1u << lane) - 1u))] = idx;
            if (keep_full) s_tmp_full[__popc(mf & ((1u << lane) - 1u))] = PdlV2 ? ld_coherent_i32(&sids_coh[idx]) : sids_coh[idx];
            if (lane == 0u) { s_tinc_cnt = ni; s_tfull_cnt = nf; if (ni + nf > 0u) atomicAdd(n_true_surv_dev, ni + nf); }
        }
        __syncthreads();
        if (s_tinc_cnt > 0u) {
            const uint32_t lc = s_inc_cnt, ti = s_tinc_cnt;
            if (lc + ti >= 16u) {
                const uint32_t need = 16u - lc;
                if (tid < need) s_live_inc[lc + tid] = s_tmp_inc[tid];
                __syncthreads();
                eval_inc_tile(16u);
                const uint32_t rem = ti - need;
                if (tid < rem) s_live_inc[tid] = s_tmp_inc[need + tid];
                if (tid == 0u) s_inc_cnt = rem;
                __syncthreads();
            } else {
                if (tid < ti) s_live_inc[lc + tid] = s_tmp_inc[tid];
                if (tid == 0u) s_inc_cnt = lc + ti;
                __syncthreads();
            }
        }
        if (s_tfull_cnt > 0u) {
            const uint32_t lc = s_full_cnt, tf = s_tfull_cnt;
            if (lc + tf >= 16u) {
                const uint32_t need = 16u - lc;
                if (tid < need) s_live_full[lc + tid] = s_tmp_full[tid];
                __syncthreads();
                eval_full_tile(16u);
                const uint32_t rem = tf - need;
                if (tid < rem) s_live_full[tid] = s_tmp_full[need + tid];
                if (tid == 0u) s_full_cnt = rem;
                __syncthreads();
            } else {
                if (tid < tf) s_live_full[lc + tid] = s_tmp_full[tid];
                if (tid == 0u) s_full_cnt = lc + tf;
                __syncthreads();
            }
        }
    }
    if (s_inc_cnt > 0u) eval_inc_tile(s_inc_cnt);
    if (s_full_cnt > 0u) eval_full_tile(s_full_cnt);

    if constexpr (IsTopK) {
        q6_cta_topk_flush(s_cand, s_cnt, cta_out, batch, top_k);
    } else if (warp == 0u) {
#pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            best0 = max(best0, __shfl_xor_sync(0xffffffffu, best0, off, 32));
            best1 = max(best1, __shfl_xor_sync(0xffffffffu, best1, off, 32));
        }
        if (g == 0u) {
            if (col0 < batch) cta_out[static_cast<size_t>(col0) * gridDim.x + blockIdx.x] = best0;
            if (col1 < batch) cta_out[static_cast<size_t>(col1) * gridDim.x + blockIdx.x] = best1;
        }
    }
    if constexpr (PdlV2) ::extensa::pdl_trigger();
}

// Device-side bit-exactness check comparing QMMA.SF vs legacy QMMA on 16x8x64 deterministic FP8-E4M3 inputs.
__global__ void qmmsf_bitexact_check_kernel(float* __restrict__ max_abs_diff_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const uint32_t lane = threadIdx.x & 31u;
    float d_sf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d_lg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto mk_fp8x4 = [](uint32_t seed) -> uint32_t {
        uint32_t out = 0u;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t h = (seed * 2654435761u + i * 747796405u) >> 24;
            // Avoid NaN (0x7f, 0xff) and keep representative finite FP8-E4M3 codes (sign + exp 0..14 + mant 0..7)
            const uint8_t b = static_cast<uint8_t>((h & 0x80u) | ((h & 0x78u) == 0x78u ? 0x70u : (h & 0x7Fu)));
            out |= (static_cast<uint32_t>(b) << (i * 8u));
        }
        return out;
    };
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t a0 = mk_fp8x4(lane * 13u + k * 97u + 1u);
        const uint32_t a1 = mk_fp8x4(lane * 17u + k * 101u + 2u);
        const uint32_t a2 = mk_fp8x4(lane * 19u + k * 103u + 3u);
        const uint32_t a3 = mk_fp8x4(lane * 23u + k * 107u + 4u);
        const uint32_t b0 = mk_fp8x4(lane * 29u + k * 109u + 5u);
        const uint32_t b1 = mk_fp8x4(lane * 31u + k * 113u + 6u);
        mma_m16n8k32_fp8(d_sf, a0, a1, a2, a3, b0, b1);
        mma_m16n8k32_fp8_legacy(d_lg, a0, a1, a2, a3, b0, b1);
    }
    float mx = fmaxf(fmaxf(fabsf(d_sf[0] - d_lg[0]), fabsf(d_sf[1] - d_lg[1])),
                     fmaxf(fabsf(d_sf[2] - d_lg[2]), fabsf(d_sf[3] - d_lg[3])));
    mx = warp_max(mx);
    if (lane == 0u) *max_abs_diff_out = mx;
#else
    if (threadIdx.x == 0u) *max_abs_diff_out = 0.0f;
#endif
}

// =============================================================================
// D5b: Exact ||r||_2 Cauchy-Schwarz 3-Bit (hi3+gs / lo3) Bit-Exact Screened lm_head
// =============================================================================
__device__ __forceinline__ double warp_sum_f64(double v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    }
    return v;
}

// Repack chunk of Q6Block1024Pod (800 B) -> Q6Hi3ScreenBlock1024Pod (416 B) + Q6Lo3Block1024Pod (384 B).
// Grid: (chunk_rows, nblk), Block: 64 threads (1 thread per 16-weight chunk).
__global__ void q6_repack_hi3_chunk_kernel(const Q6Block1024Pod* __restrict__ src_blks,
                                           Q6Hi3ScreenBlock1024Pod* __restrict__ dst_p0,
                                           Q6Lo3Block1024Pod* __restrict__ dst_p1,
                                           uint32_t chunk_rows,
                                           uint32_t nblk) {
    const uint32_t r = blockIdx.x;
    const uint32_t blk = blockIdx.y;
    if (r >= chunk_rows || blk >= nblk) return;
    const uint32_t chk = threadIdx.x;  // 0..63
    const size_t bidx = static_cast<size_t>(r) * nblk + blk;
    const Q6Block1024Pod* sp = src_blks + bidx;
    Q6Hi3ScreenBlock1024Pod* p0 = dst_p0 + bidx;
    Q6Lo3Block1024Pod* p1 = dst_p1 + bidx;

    const uint32_t p = chk >> 3;
    const uint32_t q_half = (chk >> 2) & 1u;
    const uint32_t c = chk & 3u;
    const uint2 lo = sp->lo[chk];
    const uint2 hi_pair = sp->hi_pair[p * 4u + c];
    const uint32_t hi_w = q_half ? hi_pair.y : hi_pair.x;

    uint32_t lo2_w = 0u;
    uint32_t b3_half = 0u;  // bits 0..7 (even), bits 16..23 (odd)
    uint32_t b2_half = 0u;  // bits 0..7 (even), bits 16..23 (odd)
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t ue0 = ((lo.x >> (j * 4u)) & 0xFu) | (((hi_w >> (j * 2u)) & 3u) << 4);
        const uint32_t uo0 = ((lo.x >> (16u + j * 4u)) & 0xFu) | (((hi_w >> (16u + j * 2u)) & 3u) << 4);
        const uint32_t ue1 = ((lo.y >> (j * 4u)) & 0xFu) | (((hi_w >> (8u + j * 2u)) & 3u) << 4);
        const uint32_t uo1 = ((lo.y >> (16u + j * 4u)) & 0xFu) | (((hi_w >> (24u + j * 2u)) & 3u) << 4);

        lo2_w |= ((ue0 & 3u) << (j * 2u)) | ((uo0 & 3u) << (16u + j * 2u)) |
                 ((ue1 & 3u) << (8u + j * 2u)) | ((uo1 & 3u) << (24u + j * 2u));

        b3_half |= (((ue0 >> 3) & 1u) << j) | (((ue1 >> 3) & 1u) << (4u + j)) |
                   (((uo0 >> 3) & 1u) << (16u + j)) | (((uo1 >> 3) & 1u) << (20u + j));
        b2_half |= (((ue0 >> 2) & 1u) << j) | (((ue1 >> 2) & 1u) << (4u + j)) |
                   (((uo0 >> 2) & 1u) << (16u + j)) | (((uo1 >> 2) & 1u) << (20u + j));
    }

    __shared__ uint32_t s_lo2[64];
    __shared__ uint32_t s_b3[64];
    __shared__ uint32_t s_b2[64];
    s_lo2[chk] = lo2_w;
    s_b3[chk] = b3_half;
    s_b2[chk] = b2_half;
    __syncthreads();

    if (chk < 32u) {
        p0->hi2_pair[chk] = sp->hi_pair[chk];
        p0->gs[chk] = sp->gs[chk];
        const uint32_t p2 = chk >> 2;
        const uint32_t c2 = chk & 3u;
        const uint32_t idx_a = p2 * 8u + c2;
        const uint32_t idx_b = p2 * 8u + 4u + c2;
        p0->b3_pair[chk] = s_b3[idx_a] | (s_b3[idx_b] << 8);
        p1->lo2_pair[chk] = make_uint2(s_lo2[idx_a], s_lo2[idx_b]);
        p1->b2_pair[chk] = s_b2[idx_a] | (s_b2[idx_b] << 8);
    }
}

// Compute exact per-row residual L2 norm R_err[row] = ||w_exact_h - w_screen_h||_2 (rounded UP to FP16).
// Grid: ceil(rows / 4), Block: (32, 4) (1 warp per vocab row).
__global__ void q6_hi3_compute_r_err_kernel(const Q6Hi3ScreenBlock1024Pod* __restrict__ p0_base,
                                            const Q6Lo3Block1024Pod* __restrict__ p1_base,
                                            const float* __restrict__ r_scales,
                                            uint16_t* __restrict__ r_err_f16,
                                            uint32_t rows,
                                            uint32_t cols) {
    const uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t nblk = cols >> 10;
    const uint32_t p = lane >> 2;
    const uint32_t c = lane & 3u;

    const Q6Hi3ScreenBlock1024Pod* row_p0 = p0_base + static_cast<size_t>(row) * nblk;
    const Q6Lo3Block1024Pod* row_p1 = p1_base + static_cast<size_t>(row) * nblk;

    auto chunk_err_sq = [](uint32_t hi2_w, uint32_t b3_s, uint32_t b2_s, uint32_t lo2_w, __half sc_h) -> double {
        double acc = 0.0;
        const __half h_bias_ex = __float2half_rn(1056.0f);
        const __half h_bias_sc = __float2half_rn(544.0f);
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t sh2 = i * 2u;
            const uint32_t ue = (((hi2_w >> sh2) & 3u) << 4) | (((b3_s >> i) & 1u) << 3) |
                                (((b2_s >> i) & 1u) << 2) | ((lo2_w >> sh2) & 3u);
            const uint32_t uo = (((hi2_w >> (16u + sh2)) & 3u) << 4) | (((b3_s >> (16u + i)) & 1u) << 3) |
                                (((b2_s >> (16u + i)) & 1u) << 2) | ((lo2_w >> (16u + sh2)) & 3u);

            const __half we_ex = __hmul(__hsub(__ushort_as_half(static_cast<uint16_t>(0x6400u | ue)), h_bias_ex), sc_h);
            const __half we_sc = __hmul(__hsub(__ushort_as_half(static_cast<uint16_t>(0x6007u | ((ue >> 3) << 4))), h_bias_sc), sc_h);
            const double de = static_cast<double>(__half2float(we_ex)) - static_cast<double>(__half2float(we_sc));

            const __half wo_ex = __hmul(__hsub(__ushort_as_half(static_cast<uint16_t>(0x6400u | uo)), h_bias_ex), sc_h);
            const __half wo_sc = __hmul(__hsub(__ushort_as_half(static_cast<uint16_t>(0x6007u | ((uo >> 3) << 4))), h_bias_sc), sc_h);
            const double do_ = static_cast<double>(__half2float(wo_ex)) - static_cast<double>(__half2float(wo_sc));

            acc += de * de + do_ * do_;
        }
        return acc;
    };

    double sum_sq = 0.0;
    for (uint32_t blk = 0u; blk < nblk; ++blk) {
        const Q6Hi3ScreenBlock1024Pod* bp0 = row_p0 + blk;
        const Q6Lo3Block1024Pod* bp1 = row_p1 + blk;
        const uint2 hi2_ab = bp0->hi2_pair[lane];
        const uint32_t b3_ab = bp0->b3_pair[lane];
        const uint2 lo2_ab = bp1->lo2_pair[lane];
        const uint32_t b2_ab = bp1->b2_pair[lane];
        const uint32_t gs_w = reinterpret_cast<const uint32_t*>(bp0->gs)[p];
        const __half sc0 = __half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs_w >> ((c >> 1) * 8u)) & 0xFFu)));
        const __half sc1 = __half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs_w >> ((2u + (c >> 1)) * 8u)) & 0xFFu)));

        sum_sq += chunk_err_sq(hi2_ab.x, b3_ab, b2_ab, lo2_ab.x, sc0);
        sum_sq += chunk_err_sq(hi2_ab.y, b3_ab >> 8, b2_ab >> 8, lo2_ab.y, sc1);
    }
    sum_sq = warp_sum_f64(sum_sq);
    if (lane == 0u) {
        const double r_exact = fabs(static_cast<double>(r_scales[row])) * sqrt(sum_sq);
        const double r_safe = r_exact * 1.002 + 1e-7;
        uint16_t out_bits = 0x7C00u;  // +inf conservative fallback
        if (isfinite(r_safe) && r_safe <= 65504.0) {
            __half h = __float2half_ru(static_cast<float>(r_safe));
            uint16_t hb = *reinterpret_cast<const uint16_t*>(&h);
            if (static_cast<double>(__half2float(h)) < r_safe && hb < 0x7C00u) {
                ++hb;
            }
            out_bits = hb;
        }
        r_err_f16[row] = out_bits;
    }
}

// Single-token exact hi3+lo3 Q6 GEMV (fallback for forward_token / prefill / copy_logits).
__global__ void gemv_q6_hi3_warp_kernel(const Q6Hi3ScreenBlock1024Pod* __restrict__ p0_base,
                                        const Q6Lo3Block1024Pod* __restrict__ p1_base,
                                        const float* __restrict__ r_scales,
                                        const float* __restrict__ x,
                                        float* __restrict__ y,
                                        uint32_t rows,
                                        uint32_t cols) {
    const uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t nblk = cols >> 10;
    const Q6Hi3ScreenBlock1024Pod* row_p0 = p0_base + static_cast<size_t>(row) * nblk;
    const Q6Lo3Block1024Pod* row_p1 = p1_base + static_cast<size_t>(row) * nblk;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    auto dot4_h3 = [](uint32_t hi2_w, uint32_t b3_s, uint32_t b2_s, uint32_t lo2_w, uint32_t i0, float4 xv) -> float {
        const uint32_t s0 = i0 * 2u;
        const uint32_t s1 = (i0 + 1u) * 2u;
        const float q0 = static_cast<float>(static_cast<int>(
            (((hi2_w >> s0) & 3u) << 4) | (((b3_s >> i0) & 1u) << 3) | (((b2_s >> i0) & 1u) << 2) | ((lo2_w >> s0) & 3u)) - 32);
        const float q1 = static_cast<float>(static_cast<int>(
            (((hi2_w >> (16u + s0)) & 3u) << 4) | (((b3_s >> (16u + i0)) & 1u) << 3) | (((b2_s >> (16u + i0)) & 1u) << 2) | ((lo2_w >> (16u + s0)) & 3u)) - 32);
        const float q2 = static_cast<float>(static_cast<int>(
            (((hi2_w >> s1) & 3u) << 4) | (((b3_s >> (i0 + 1u)) & 1u) << 3) | (((b2_s >> (i0 + 1u)) & 1u) << 2) | ((lo2_w >> s1) & 3u)) - 32);
        const float q3 = static_cast<float>(static_cast<int>(
            (((hi2_w >> (16u + s1)) & 3u) << 4) | (((b3_s >> (17u + i0)) & 1u) << 3) | (((b2_s >> (17u + i0)) & 1u) << 2) | ((lo2_w >> (16u + s1)) & 3u)) - 32);
        return fmaf(q0, xv.x, fmaf(q1, xv.y, fmaf(q2, xv.z, q3 * xv.w)));
    };

    float acc = 0.0f;
    for (uint32_t blk = 0u; blk < nblk; ++blk) {
        const Q6Hi3ScreenBlock1024Pod* bp0 = row_p0 + blk;
        const Q6Lo3Block1024Pod* bp1 = row_p1 + blk;
        const uint32_t p = lane >> 2;
        const uint32_t c = lane & 3u;
        const uint2 hi2_ab = bp0->hi2_pair[lane];
        const uint32_t b3_ab = bp0->b3_pair[lane];
        const uint2 lo2_ab = bp1->lo2_pair[lane];
        const uint32_t b2_ab = bp1->b2_pair[lane];
        const uint32_t gs_w = reinterpret_cast<const uint32_t*>(bp0->gs)[p];
        const float gs0 = ue4m3_to_f32(static_cast<uint8_t>((gs_w >> ((c >> 1) * 8u)) & 0xFFu));
        const float gs1 = ue4m3_to_f32(static_cast<uint8_t>((gs_w >> ((2u + (c >> 1)) * 8u)) & 0xFFu));

        const uint32_t xb0 = (blk * 64u + p * 8u + c) * 4u;
        const float d0 = dot4_h3(hi2_ab.x, b3_ab, b2_ab, lo2_ab.x, 0u, x4[xb0 + 0u]) +
                         dot4_h3(hi2_ab.x, b3_ab, b2_ab, lo2_ab.x, 2u, x4[xb0 + 1u]) +
                         dot4_h3(hi2_ab.x, b3_ab, b2_ab, lo2_ab.x, 4u, x4[xb0 + 2u]) +
                         dot4_h3(hi2_ab.x, b3_ab, b2_ab, lo2_ab.x, 6u, x4[xb0 + 3u]);
        acc = fmaf(d0, gs0, acc);

        const uint32_t xb1 = xb0 + 16u;
        const float d1 = dot4_h3(hi2_ab.y, b3_ab >> 8, b2_ab >> 8, lo2_ab.y, 0u, x4[xb1 + 0u]) +
                         dot4_h3(hi2_ab.y, b3_ab >> 8, b2_ab >> 8, lo2_ab.y, 2u, x4[xb1 + 1u]) +
                         dot4_h3(hi2_ab.y, b3_ab >> 8, b2_ab >> 8, lo2_ab.y, 4u, x4[xb1 + 2u]) +
                         dot4_h3(hi2_ab.y, b3_ab >> 8, b2_ab >> 8, lo2_ab.y, 6u, x4[xb1 + 3u]);
        acc = fmaf(d1, gs1, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0u) y[row] = acc * r_scales[row];
}

// Batched exact hi3+lo3 Q6 FP16 TC GEMV (0-ULP identical to gemv_q6_tc_batch8_small_kernel).
__global__ void __launch_bounds__(128)
gemv_q6_hi3_tc_batch8_small_kernel(const Q6Hi3ScreenBlock1024Pod* __restrict__ p0_base,
                                   const Q6Lo3Block1024Pod* __restrict__ p1_base,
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

    const uint32_t nblk = cols >> 10;
    const Q6Hi3ScreenBlock1024Pod* p0_r0 = p0_base + static_cast<size_t>(r0_s) * nblk;
    const Q6Hi3ScreenBlock1024Pod* p0_r1 = p0_base + static_cast<size_t>(r1_s) * nblk;
    const Q6Lo3Block1024Pod* p1_r0 = p1_base + static_cast<size_t>(r0_s) * nblk;
    const Q6Lo3Block1024Pod* p1_r1 = p1_base + static_cast<size_t>(r1_s) * nblk;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    ::extensa::pdl_wait();

    for (uint32_t blk = 0u; blk < nblk; ++blk) {
        const Q6Hi3ScreenBlock1024Pod* bp0 = p0_r0 + blk;
        const Q6Hi3ScreenBlock1024Pod* bp1 = p0_r1 + blk;
        const Q6Lo3Block1024Pod* lp0 = p1_r0 + blk;
        const Q6Lo3Block1024Pod* lp1 = p1_r1 + blk;
        const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
        const uint2 gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];

        for (uint32_t p = warp; p < 8u; p += 4u) {
            const uint32_t src_lane = (g << 2) | (p >> 1);
            const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
            const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
            const uint2 hi2_0 = bp0->hi2_pair[p * 4u + c];
            const uint2 hi2_1 = bp1->hi2_pair[p * 4u + c];
            const uint32_t b3_0 = bp0->b3_pair[p * 4u + c];
            const uint32_t b3_1 = bp1->b3_pair[p * 4u + c];
            const uint2 lo2_0 = lp0->lo2_pair[p * 4u + c];
            const uint2 lo2_1 = lp1->lo2_pair[p * 4u + c];
            const uint32_t b2_0 = lp0->b2_pair[p * 4u + c];
            const uint32_t b2_1 = lp1->b2_pair[p * 4u + c];

            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u, xv0, xv1);
                const uint32_t sh = (c >> 1) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_hi3lo3_chunk16(d, hi2_0.x, b3_0, b2_0, lo2_0.x, sc0,
                                         hi2_1.x, b3_1, b2_1, lo2_1.x, sc1, xv0, xv1);
            }
            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u, xv0, xv1);
                const uint32_t sh = (2u + (c >> 1)) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_hi3lo3_chunk16(d, hi2_0.y, b3_0 >> 8, b2_0 >> 8, lo2_0.y, sc0,
                                         hi2_1.y, b3_1 >> 8, b2_1 >> 8, lo2_1.y, sc1, xv0, xv1);
            }
        }
    }

    __shared__ float s_red[4][16][8];
    const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    s_red[warp][g + 8u][col0] = d[2];
    s_red[warp][g + 8u][col1] = d[3];
    __syncthreads();

    if (warp == 0u) {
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

// Gather exact hi3+lo3 Q6 FP16 TC GEMV (for DFlash2 dynamic supplement inside draft_graph_exec_).
__global__ void __launch_bounds__(128)
gemv_q6_hi3_tc_batch8_gather_kernel(const Q6Hi3ScreenBlock1024Pod* __restrict__ p0_base,
                                    const Q6Lo3Block1024Pod* __restrict__ p1_base,
                                    const float* __restrict__ r_scales,
                                    const int32_t* __restrict__ row_ids,
                                    const uint32_t* __restrict__ n_rows_dev,
                                    const float* __restrict__ x,
                                    float* __restrict__ y,
                                    uint32_t batch,
                                    uint32_t max_rows,
                                    uint32_t total_rows,
                                    uint32_t cols) {
    ::extensa::pdl_wait();
    const uint32_t n_rows = min(max_rows, *n_rows_dev);
    const uint32_t row0 = blockIdx.x * 16u;
    if (row0 >= n_rows) {
        ::extensa::pdl_trigger();
        return;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < n_rows);
    const bool r1_ok = (r1 < n_rows);
    const int32_t id0 = r0_ok ? row_ids[r0] : 0;
    const int32_t id1 = r1_ok ? row_ids[r1] : 0;
    const uint32_t r0_s = (id0 >= 0 && static_cast<uint32_t>(id0) < total_rows) ? static_cast<uint32_t>(id0) : 0u;
    const uint32_t r1_s = (id1 >= 0 && static_cast<uint32_t>(id1) < total_rows) ? static_cast<uint32_t>(id1) : 0u;

    const uint32_t nblk = cols >> 10;
    const Q6Hi3ScreenBlock1024Pod* p0_r0 = p0_base + static_cast<size_t>(r0_s) * nblk;
    const Q6Hi3ScreenBlock1024Pod* p0_r1 = p0_base + static_cast<size_t>(r1_s) * nblk;
    const Q6Lo3Block1024Pod* p1_r0 = p1_base + static_cast<size_t>(r0_s) * nblk;
    const Q6Lo3Block1024Pod* p1_r1 = p1_base + static_cast<size_t>(r1_s) * nblk;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t blk = 0u; blk < nblk; ++blk) {
        const Q6Hi3ScreenBlock1024Pod* bp0 = p0_r0 + blk;
        const Q6Hi3ScreenBlock1024Pod* bp1 = p0_r1 + blk;
        const Q6Lo3Block1024Pod* lp0 = p1_r0 + blk;
        const Q6Lo3Block1024Pod* lp1 = p1_r1 + blk;
        const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
        const uint2 gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];

        for (uint32_t p = warp; p < 8u; p += 4u) {
            const uint32_t src_lane = (g << 2) | (p >> 1);
            const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
            const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
            const uint2 hi2_0 = bp0->hi2_pair[p * 4u + c];
            const uint2 hi2_1 = bp1->hi2_pair[p * 4u + c];
            const uint32_t b3_0 = bp0->b3_pair[p * 4u + c];
            const uint32_t b3_1 = bp1->b3_pair[p * 4u + c];
            const uint2 lo2_0 = lp0->lo2_pair[p * 4u + c];
            const uint2 lo2_1 = lp1->lo2_pair[p * 4u + c];
            const uint32_t b2_0 = lp0->b2_pair[p * 4u + c];
            const uint32_t b2_1 = lp1->b2_pair[p * 4u + c];

            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u, xv0, xv1);
                const uint32_t sh = (c >> 1) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_hi3lo3_chunk16(d, hi2_0.x, b3_0, b2_0, lo2_0.x, sc0,
                                         hi2_1.x, b3_1, b2_1, lo2_1.x, sc1, xv0, xv1);
            }
            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u, xv0, xv1);
                const uint32_t sh = (2u + (c >> 1)) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_hi3lo3_chunk16(d, hi2_0.y, b3_0 >> 8, b2_0 >> 8, lo2_0.y, sc0,
                                         hi2_1.y, b3_1 >> 8, b2_1 >> 8, lo2_1.y, sc1, xv0, xv1);
            }
        }
    }

    __shared__ float s_red[4][16][8];
    const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    s_red[warp][g + 8u][col0] = d[2];
    s_red[warp][g + 8u][col1] = d[3];
    __syncthreads();

    if (warp == 0u) {
        if (r0_ok) {
            const float sc0 = r_scales[r0_s];
            if (col0 < batch)
                y[static_cast<size_t>(col0) * max_rows + r0] =
                    (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0;
            if (col1 < batch)
                y[static_cast<size_t>(col1) * max_rows + r0] =
                    (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0;
        }
        if (r1_ok) {
            const float sc1 = r_scales[r1_s];
            if (col0 < batch)
                y[static_cast<size_t>(col0) * max_rows + r1] =
                    (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1;
            if (col1 < batch)
                y[static_cast<size_t>(col1) * max_rows + r1] =
                    (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1;
        }
    }
    ::extensa::pdl_trigger();
}

// Full unscreened hi3+lo3 Q6 lm_head argmax.
__global__ void __launch_bounds__(128)
gemv_q6_hi3_lmhead_argmax_tile16_kernel(const Q6Hi3ScreenBlock1024Pod* __restrict__ p0_base,
                                        const Q6Lo3Block1024Pod* __restrict__ p1_base,
                                        const float* __restrict__ r_scales,
                                        const float* __restrict__ x,
                                        uint64_t* __restrict__ cta_best,
                                        uint32_t batch,
                                        uint32_t rows,
                                        uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;

    const uint32_t row0 = blockIdx.x * 16u;
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

    const uint32_t nblk = cols >> 10;
    const Q6Hi3ScreenBlock1024Pod* p0_r0 = p0_base + static_cast<size_t>(r0_s) * nblk;
    const Q6Hi3ScreenBlock1024Pod* p0_r1 = p0_base + static_cast<size_t>(r1_s) * nblk;
    const Q6Lo3Block1024Pod* p1_r0 = p1_base + static_cast<size_t>(r0_s) * nblk;
    const Q6Lo3Block1024Pod* p1_r1 = p1_base + static_cast<size_t>(r1_s) * nblk;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t blk = 0u; blk < nblk; ++blk) {
        const Q6Hi3ScreenBlock1024Pod* bp0 = p0_r0 + blk;
        const Q6Hi3ScreenBlock1024Pod* bp1 = p0_r1 + blk;
        const Q6Lo3Block1024Pod* lp0 = p1_r0 + blk;
        const Q6Lo3Block1024Pod* lp1 = p1_r1 + blk;
        const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
        const uint2 gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];

        for (uint32_t p = warp; p < 8u; p += 4u) {
            const uint32_t src_lane = (g << 2) | (p >> 1);
            const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
            const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
            const uint2 hi2_0 = bp0->hi2_pair[p * 4u + c];
            const uint2 hi2_1 = bp1->hi2_pair[p * 4u + c];
            const uint32_t b3_0 = bp0->b3_pair[p * 4u + c];
            const uint32_t b3_1 = bp1->b3_pair[p * 4u + c];
            const uint2 lo2_0 = lp0->lo2_pair[p * 4u + c];
            const uint2 lo2_1 = lp1->lo2_pair[p * 4u + c];
            const uint32_t b2_0 = lp0->b2_pair[p * 4u + c];
            const uint32_t b2_1 = lp1->b2_pair[p * 4u + c];

            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u, xv0, xv1);
                const uint32_t sh = (c >> 1) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_hi3lo3_chunk16(d, hi2_0.x, b3_0, b2_0, lo2_0.x, sc0,
                                         hi2_1.x, b3_1, b2_1, lo2_1.x, sc1, xv0, xv1);
            }
            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u, xv0, xv1);
                const uint32_t sh = (2u + (c >> 1)) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_hi3lo3_chunk16(d, hi2_0.y, b3_0 >> 8, b2_0 >> 8, lo2_0.y, sc0,
                                         hi2_1.y, b3_1 >> 8, b2_1 >> 8, lo2_1.y, sc1, xv0, xv1);
            }
        }
    }

    __shared__ float s_red[4][16][8];
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    s_red[warp][g + 8u][col0] = d[2];
    s_red[warp][g + 8u][col1] = d[3];
    __syncthreads();

    if (warp == 0u) {
        uint64_t best0 = 0ull, best1 = 0ull;
        if (r0_ok) {
            const float sc0 = r_scales[r0];
            if (col0 < batch)
                best0 = q6_lmhead_order_key((s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0, r0);
            if (col1 < batch)
                best1 = q6_lmhead_order_key((s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0, r0);
        }
        if (r1_ok) {
            const float sc1 = r_scales[r1];
            if (col0 < batch) {
                const uint64_t k = q6_lmhead_order_key((s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1, r1);
                if (k > best0) best0 = k;
            }
            if (col1 < batch) {
                const uint64_t k = q6_lmhead_order_key((s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1, r1);
                if (k > best1) best1 = k;
            }
        }
#pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            const uint64_t o0 = __shfl_xor_sync(0xffffffffu, best0, off, 32);
            const uint64_t o1 = __shfl_xor_sync(0xffffffffu, best1, off, 32);
            if (o0 > best0) best0 = o0;
            if (o1 > best1) best1 = o1;
        }
        if (g == 0u) {
            if (col0 < batch) cta_best[static_cast<size_t>(col0) * gridDim.x + blockIdx.x] = best0;
            if (col1 < batch) cta_best[static_cast<size_t>(col1) * gridDim.x + blockIdx.x] = best1;
        }
    }
}

// Full unscreened hi3+lo3 Q6 lm_head top-K.
__global__ void __launch_bounds__(128, 4)
gemv_q6_hi3_lmhead_topk_persistent_kernel(const Q6Hi3ScreenBlock1024Pod* __restrict__ p0_base,
                                          const Q6Lo3Block1024Pod* __restrict__ p1_base,
                                          const float* __restrict__ r_scales,
                                          const uint16_t* __restrict__ x_f16,
                                          uint64_t* __restrict__ cta_topk,
                                          uint32_t batch,
                                          uint32_t top_k,
                                          uint32_t rows,
                                          uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    const uint32_t nblk = cols >> 10;
    const uint32_t row_stride = gridDim.x * 16u;

    __shared__ float s_red[4][16][8];
    __shared__ uint64_t s_cand[8][128];
    __shared__ uint32_t s_cnt[8];
    __shared__ uint64_t s_thresh[8];
    __shared__ uint32_t s_need_compact;

    if (tid < 8u) {
        s_cnt[tid] = 0u;
        s_thresh[tid] = 0ull;
    }
    if (tid == 0u) s_need_compact = 0u;
    __syncthreads();

    const uint32_t start_row = blockIdx.x * 16u;
    const uint32_t my_steps = (start_row < rows) ? ((rows - start_row + row_stride - 1u) / row_stride) : 0u;
    const uint32_t c_lane_mask = 0x11111111u << c;
    const uint32_t lower_lane_mask = (1u << lane) - 1u;

    for (uint32_t step = 0u; step < my_steps; ++step) {
        const uint32_t row0 = start_row + step * row_stride;
        const uint32_t r0 = row0 + g;
        const uint32_t r1 = row0 + g + 8u;
        const bool r0_ok = (r0 < rows);
        const bool r1_ok = (r1 < rows);
        const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
        const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

        const Q6Hi3ScreenBlock1024Pod* p0_r0 = p0_base + static_cast<size_t>(r0_s) * nblk;
        const Q6Hi3ScreenBlock1024Pod* p0_r1 = p0_base + static_cast<size_t>(r1_s) * nblk;
        const Q6Lo3Block1024Pod* p1_r0 = p1_base + static_cast<size_t>(r0_s) * nblk;
        const Q6Lo3Block1024Pod* p1_r1 = p1_base + static_cast<size_t>(r1_s) * nblk;

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t blk = 0u; blk < nblk; ++blk) {
            const Q6Hi3ScreenBlock1024Pod* bp0 = p0_r0 + blk;
            const Q6Hi3ScreenBlock1024Pod* bp1 = p0_r1 + blk;
            const Q6Lo3Block1024Pod* lp0 = p1_r0 + blk;
            const Q6Lo3Block1024Pod* lp1 = p1_r1 + blk;
            const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
            const uint2 gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];

            for (uint32_t p = warp; p < 8u; p += 4u) {
                const uint32_t src_lane = (g << 2) | (p >> 1);
                const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
                const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
                const uint2 hi2_0 = bp0->hi2_pair[p * 4u + c];
                const uint2 hi2_1 = bp1->hi2_pair[p * 4u + c];
                const uint32_t b3_0 = bp0->b3_pair[p * 4u + c];
                const uint32_t b3_1 = bp1->b3_pair[p * 4u + c];
                const uint2 lo2_0 = lp0->lo2_pair[p * 4u + c];
                const uint2 lo2_1 = lp1->lo2_pair[p * 4u + c];
                const uint32_t b2_0 = lp0->b2_pair[p * 4u + c];
                const uint32_t b2_1 = lp1->b2_pair[p * 4u + c];

                {
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) {
                        const uint4* xp = reinterpret_cast<const uint4*>(
                            x_f16 + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u);
                        xv0 = xp[0]; xv1 = xp[1];
                    }
                    const uint32_t sh = (c >> 1) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_hi3lo3_chunk16(d, hi2_0.x, b3_0, b2_0, lo2_0.x, sc0,
                                             hi2_1.x, b3_1, b2_1, lo2_1.x, sc1, xv0, xv1);
                }
                {
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) {
                        const uint4* xp = reinterpret_cast<const uint4*>(
                            x_f16 + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u);
                        xv0 = xp[0]; xv1 = xp[1];
                    }
                    const uint32_t sh = (2u + (c >> 1)) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_hi3lo3_chunk16(d, hi2_0.y, b3_0 >> 8, b2_0 >> 8, lo2_0.y, sc0,
                                             hi2_1.y, b3_1 >> 8, b2_1 >> 8, lo2_1.y, sc1, xv0, xv1);
                }
            }
        }

        s_red[warp][g][col0] = d[0];
        s_red[warp][g][col1] = d[1];
        s_red[warp][g + 8u][col0] = d[2];
        s_red[warp][g + 8u][col1] = d[3];
        __syncthreads();

        if (warp == 0u) {
            const float sc0 = r0_ok ? r_scales[r0] : 0.0f;
            const float sc1 = r1_ok ? r_scales[r1] : 0.0f;
            const uint64_t th0 = (col0 < batch) ? s_thresh[col0] : ~0ull;
            const uint64_t th1 = (col1 < batch) ? s_thresh[col1] : ~0ull;

            uint64_t k00 = 0ull, k01 = 0ull, k10 = 0ull, k11 = 0ull;
            bool p00 = false, p01 = false, p10 = false, p11 = false;
            if (r0_ok) {
                if (col0 < batch) {
                    const float v = (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0;
                    k00 = q6_lmhead_order_key(v, r0);
                    p00 = (k00 > th0);
                }
                if (col1 < batch) {
                    const float v = (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0;
                    k01 = q6_lmhead_order_key(v, r0);
                    p01 = (k01 > th1);
                }
            }
            if (r1_ok) {
                if (col0 < batch) {
                    const float v = (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1;
                    k10 = q6_lmhead_order_key(v, r1);
                    p10 = (k10 > th0);
                }
                if (col1 < batch) {
                    const float v = (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1;
                    k11 = q6_lmhead_order_key(v, r1);
                    p11 = (k11 > th1);
                }
            }

            const uint32_t m00 = __ballot_sync(0xffffffffu, p00) & c_lane_mask;
            const uint32_t m10 = __ballot_sync(0xffffffffu, p10) & c_lane_mask;
            const uint32_t m01 = __ballot_sync(0xffffffffu, p01) & c_lane_mask;
            const uint32_t m11 = __ballot_sync(0xffffffffu, p11) & c_lane_mask;
            if ((m00 | m10) && col0 < batch) {
                const uint32_t base = s_cnt[col0];
                const uint32_t n00 = __popc(m00);
                const uint32_t n10 = __popc(m10);
                if (p00) s_cand[col0][base + __popc(m00 & lower_lane_mask)] = k00;
                if (p10) s_cand[col0][base + n00 + __popc(m10 & lower_lane_mask)] = k10;
                if (g == 0u) {
                    const uint32_t nc = base + n00 + n10;
                    s_cnt[col0] = nc;
                    if (nc >= 112u) s_need_compact = 1u;
                }
            }
            if ((m01 | m11) && col1 < batch) {
                const uint32_t base = s_cnt[col1];
                const uint32_t n01 = __popc(m01);
                const uint32_t n11 = __popc(m11);
                if (p01) s_cand[col1][base + __popc(m01 & lower_lane_mask)] = k01;
                if (p11) s_cand[col1][base + n01 + __popc(m11 & lower_lane_mask)] = k11;
                if (g == 0u) {
                    const uint32_t nc = base + n01 + n11;
                    s_cnt[col1] = nc;
                    if (nc >= 112u) s_need_compact = 1u;
                }
            }
        }
        __syncthreads();

        if (s_need_compact) {
            for (uint32_t b = 0u; b < batch; ++b) {
                const uint32_t cnt = s_cnt[b];
                if (cnt > top_k) {
                    if (tid >= cnt) s_cand[b][tid] = 0ull;
                    __syncthreads();
                    bitonic_sort_128_desc_128t(s_cand[b], tid);
                    if (tid == 0u) {
                        s_cnt[b] = top_k;
                        s_thresh[b] = s_cand[b][top_k - 1u];
                    }
                    __syncthreads();
                }
            }
            if (tid == 0u) s_need_compact = 0u;
            __syncthreads();
        }
    }

    for (uint32_t b = 0u; b < batch; ++b) {
        const uint32_t cnt = s_cnt[b];
        if (tid >= cnt) s_cand[b][tid] = 0ull;
        __syncthreads();
        bitonic_sort_128_desc_128t(s_cand[b], tid);
        if (tid < top_k) {
            cta_topk[(static_cast<size_t>(b) * gridDim.x + blockIdx.x) * top_k + tid] = s_cand[b][tid];
        }
        __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// D5b Stage 0: Pre-convert x[B, cols] -> clamped FP16 x_f16 and compute conservative ||x_f16[b]||_2!
// Also zeroes n_union, n_true_surv, and initializes d_global_lb_u32[0..7] to ordered(-INFINITY).
// Grid: batch, Block: 128 threads.
// -----------------------------------------------------------------------------
__global__ void q6_screen_r2_prep_x_kernel(const float* __restrict__ x,
                                           uint16_t* __restrict__ x_f16,
                                           float* __restrict__ x_l2,
                                           uint32_t* __restrict__ d_global_lb_u32,
                                           uint32_t* __restrict__ n_union_dev,
                                           uint32_t* __restrict__ n_true_surv_dev,
                                           uint32_t cols) {
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (b == 0u && tid < 8u) {
        d_global_lb_u32[tid] = 0x007FFFFFu;  // f32_to_ordered_u32(-INFINITY)
    }
    if (b == 0u && tid == 0u) {
        *n_union_dev = 0u;
        *n_true_surv_dev = 0u;
    }

    double sum_sq = 0.0;
    for (uint32_t k = tid; k < cols; k += 128u) {
        const float val = x[static_cast<size_t>(b) * cols + k];
        const float vc = fminf(fmaxf(val, -65504.0f), 65504.0f);
        const __half h = __float2half_rn(vc);
        x_f16[static_cast<size_t>(b) * cols + k] = *reinterpret_cast<const uint16_t*>(&h);
        const double vh = static_cast<double>(__half2float(h));
        sum_sq += vh * vh;
    }
    sum_sq = warp_sum_f64(sum_sq);
    __shared__ double s_wsq[4];
    if (lane == 0u) s_wsq[warp] = sum_sq;
    __syncthreads();
    if (tid == 0u) {
        const double tot = s_wsq[0] + s_wsq[1] + s_wsq[2] + s_wsq[3];
        // Multiply by 1.0002 to guarantee strict upper bound on ||x_f16[b]||_2!
        x_l2[b] = static_cast<float>(sqrt(tot) * 1.0002);
    }
}

// -----------------------------------------------------------------------------
// D5b Stage 1A: Pass 1 Screened Greedy Argmax (reads ONLY Plane 0 hi3+gs = 52% bytes + R_err_f16!)
// ZERO fp8_to_f32, ZERO m[] FMAs, ZERO ub_f16 full-vocab writes, live d_global_lb pruning!
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 4)
q6_screen_r2_pass1_argmax_kernel(const Q6Hi3ScreenBlock1024Pod* __restrict__ p0_base,
                                 const float* __restrict__ r_scales,
                                 const uint16_t* __restrict__ r_err_f16,
                                 const uint16_t* __restrict__ x_f16,
                                 const float* __restrict__ x_l2,
                                 uint32_t* __restrict__ d_global_lb_u32,
                                 int32_t* __restrict__ union_surv_ids,
                                 uint16_t* __restrict__ surv_ub_f16,
                                 uint32_t* __restrict__ n_union_dev,
                                 uint64_t* __restrict__ cta_best_c,
                                 uint32_t batch,
                                 uint32_t rows,
                                 uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    const uint32_t nblk = cols >> 10;

    __shared__ float s_xl2[8];
    __shared__ float s_red_c[4][16][8];
    if (tid < 8u) {
        s_xl2[tid] = (tid < batch) ? x_l2[tid] : 0.0f;
    }
    __syncthreads();

    const float xl2_0 = s_xl2[col0];
    const float xl2_1 = s_xl2[col1];
    uint64_t best_c0 = 0ull, best_c1 = 0ull;
    uint32_t local_lb_u32_0 = 0x007FFFFFu;
    uint32_t local_lb_u32_1 = 0x007FFFFFu;

    // Contiguous chunk per CTA: step 0 probes gridDim.x evenly spaced points across [0..rows)
    // to warm d_global_lb immediately while keeping each CTA's memory access sequential!
    const uint32_t total_tiles = (rows + 15u) >> 4;
    const uint32_t tiles_per_cta = (total_tiles + gridDim.x - 1u) / gridDim.x;
    const uint32_t t_begin = blockIdx.x * tiles_per_cta;
    const uint32_t t_end = min(total_tiles, t_begin + tiles_per_cta);
    const uint32_t lower_g_mask = (1u << (g << 2)) - 1u;

    for (uint32_t t = t_begin; t < t_end; ++t) {
        const uint32_t row0 = t * 16u;
        const uint32_t r0 = row0 + g;
        const uint32_t r1 = row0 + g + 8u;
        const bool r0_ok = (r0 < rows);
        const bool r1_ok = (r1 < rows);
        const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
        const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

        const Q6Hi3ScreenBlock1024Pod* p0_r0 = p0_base + static_cast<size_t>(r0_s) * nblk;
        const Q6Hi3ScreenBlock1024Pod* p0_r1 = p0_base + static_cast<size_t>(r1_s) * nblk;

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t blk = 0u; blk < nblk; ++blk) {
            const Q6Hi3ScreenBlock1024Pod* bp0 = p0_r0 + blk;
            const Q6Hi3ScreenBlock1024Pod* bp1 = p0_r1 + blk;
            const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
            const uint2 gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];

            for (uint32_t p = warp; p < 8u; p += 4u) {
                const uint32_t src_lane = (g << 2) | (p >> 1);
                const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
                const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
                const uint2 hi2_0 = bp0->hi2_pair[p * 4u + c];
                const uint2 hi2_1 = bp1->hi2_pair[p * 4u + c];
                const uint32_t b3_0 = bp0->b3_pair[p * 4u + c];
                const uint32_t b3_1 = bp1->b3_pair[p * 4u + c];

                {
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) {
                        const uint4* xp = reinterpret_cast<const uint4*>(
                            x_f16 + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u);
                        xv0 = xp[0]; xv1 = xp[1];
                    }
                    const uint32_t sh = (c >> 1) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_hi3_chunk16(d, hi2_0.x, b3_0, sc0, hi2_1.x, b3_1, sc1, xv0, xv1);
                }
                {
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) {
                        const uint4* xp = reinterpret_cast<const uint4*>(
                            x_f16 + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u);
                        xv0 = xp[0]; xv1 = xp[1];
                    }
                    const uint32_t sh = (2u + (c >> 1)) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_hi3_chunk16(d, hi2_0.y, b3_0 >> 8, sc0, hi2_1.y, b3_1 >> 8, sc1, xv0, xv1);
                }
            }
        }

        s_red_c[warp][g][col0] = d[0];
        s_red_c[warp][g][col1] = d[1];
        s_red_c[warp][g + 8u][col0] = d[2];
        s_red_c[warp][g + 8u][col1] = d[3];
        __syncthreads();

        if (warp == 0u) {
            // Refresh live global lower bound from L2 every tile (cheap cache-volatile read)
            if (col0 < batch) {
                const uint32_t glb = *static_cast<const volatile uint32_t*>(&d_global_lb_u32[col0]);
                if (glb > local_lb_u32_0) local_lb_u32_0 = glb;
            }
            if (col1 < batch) {
                const uint32_t glb = *static_cast<const volatile uint32_t*>(&d_global_lb_u32[col1]);
                if (glb > local_lb_u32_1) local_lb_u32_1 = glb;
            }

            float ub00 = -INFINITY, ub01 = -INFINITY, ub10 = -INFINITY, ub11 = -INFINITY;
            uint32_t cand_lb0 = local_lb_u32_0;
            uint32_t cand_lb1 = local_lb_u32_1;

            if (r0_ok) {
                const float sc0 = r_scales[r0];
                const float re0 = __half2float(__ushort_as_half(r_err_f16[r0]));
                if (col0 < batch) {
                    const float cv = (s_red_c[0][g][col0] + s_red_c[1][g][col0] + s_red_c[2][g][col0] + s_red_c[3][g][col0]) * sc0;
                    const float mv = fmaf(re0, xl2_0, 1e-4f + 2e-5f * fabsf(cv));
                    ub00 = cv + mv;
                    const float lb = cv - mv;
                    const uint64_t kc = q6_lmhead_order_key(cv, r0);
                    if (kc > best_c0) best_c0 = kc;
                    if (isfinite(lb) && lb > -65504.0f) {
                        const uint32_t lu = f32_to_ordered_u32(nextafterf(lb, -FLT_MAX));
                        if (lu > cand_lb0) cand_lb0 = lu;
                    }
                }
                if (col1 < batch) {
                    const float cv = (s_red_c[0][g][col1] + s_red_c[1][g][col1] + s_red_c[2][g][col1] + s_red_c[3][g][col1]) * sc0;
                    const float mv = fmaf(re0, xl2_1, 1e-4f + 2e-5f * fabsf(cv));
                    ub01 = cv + mv;
                    const float lb = cv - mv;
                    const uint64_t kc = q6_lmhead_order_key(cv, r0);
                    if (kc > best_c1) best_c1 = kc;
                    if (isfinite(lb) && lb > -65504.0f) {
                        const uint32_t lu = f32_to_ordered_u32(nextafterf(lb, -FLT_MAX));
                        if (lu > cand_lb1) cand_lb1 = lu;
                    }
                }
            }
            if (r1_ok) {
                const float sc1 = r_scales[r1];
                const float re1 = __half2float(__ushort_as_half(r_err_f16[r1]));
                if (col0 < batch) {
                    const float cv = (s_red_c[0][g + 8u][col0] + s_red_c[1][g + 8u][col0] + s_red_c[2][g + 8u][col0] + s_red_c[3][g + 8u][col0]) * sc1;
                    const float mv = fmaf(re1, xl2_0, 1e-4f + 2e-5f * fabsf(cv));
                    ub10 = cv + mv;
                    const float lb = cv - mv;
                    const uint64_t kc = q6_lmhead_order_key(cv, r1);
                    if (kc > best_c0) best_c0 = kc;
                    if (isfinite(lb) && lb > -65504.0f) {
                        const uint32_t lu = f32_to_ordered_u32(nextafterf(lb, -FLT_MAX));
                        if (lu > cand_lb0) cand_lb0 = lu;
                    }
                }
                if (col1 < batch) {
                    const float cv = (s_red_c[0][g + 8u][col1] + s_red_c[1][g + 8u][col1] + s_red_c[2][g + 8u][col1] + s_red_c[3][g + 8u][col1]) * sc1;
                    const float mv = fmaf(re1, xl2_1, 1e-4f + 2e-5f * fabsf(cv));
                    ub11 = cv + mv;
                    const float lb = cv - mv;
                    const uint64_t kc = q6_lmhead_order_key(cv, r1);
                    if (kc > best_c1) best_c1 = kc;
                    if (isfinite(lb) && lb > -65504.0f) {
                        const uint32_t lu = f32_to_ordered_u32(nextafterf(lb, -FLT_MAX));
                        if (lu > cand_lb1) cand_lb1 = lu;
                    }
                }
            }

            // Reduce cand_lb across the 8 rows (g = 0..7) for each batch column c, and publish if improved!
#pragma unroll
            for (int off = 16; off >= 4; off >>= 1) {
                const uint32_t o0 = __shfl_xor_sync(0xffffffffu, cand_lb0, off, 32);
                const uint32_t o1 = __shfl_xor_sync(0xffffffffu, cand_lb1, off, 32);
                if (o0 > cand_lb0) cand_lb0 = o0;
                if (o1 > cand_lb1) cand_lb1 = o1;
            }
            if (cand_lb0 > local_lb_u32_0) {
                local_lb_u32_0 = cand_lb0;
                if (g == 0u && col0 < batch) atomicMax(&d_global_lb_u32[col0], cand_lb0);
            }
            if (cand_lb1 > local_lb_u32_1) {
                local_lb_u32_1 = cand_lb1;
                if (g == 0u && col1 < batch) atomicMax(&d_global_lb_u32[col1], cand_lb1);
            }

            const float lb_f0 = ordered_u32_to_f32(local_lb_u32_0);
            const float lb_f1 = ordered_u32_to_f32(local_lb_u32_1);

            int s0_i = (r0_ok && ((col0 < batch && (ub00 >= lb_f0 || !isfinite(ub00))) ||
                                  (col1 < batch && (ub01 >= lb_f1 || !isfinite(ub01))))) ? 1 : 0;
            s0_i |= __shfl_xor_sync(0xffffffffu, s0_i, 1);
            s0_i |= __shfl_xor_sync(0xffffffffu, s0_i, 2);
            const bool s0 = (s0_i != 0);

            int s1_i = (r1_ok && ((col0 < batch && (ub10 >= lb_f0 || !isfinite(ub10))) ||
                                  (col1 < batch && (ub11 >= lb_f1 || !isfinite(ub11))))) ? 1 : 0;
            s1_i |= __shfl_xor_sync(0xffffffffu, s1_i, 1);
            s1_i |= __shfl_xor_sync(0xffffffffu, s1_i, 2);
            const bool s1 = (s1_i != 0);

            const uint32_t m0 = __ballot_sync(0xffffffffu, c == 0u && s0);
            const uint32_t m1 = __ballot_sync(0xffffffffu, c == 0u && s1);
            const uint32_t n0 = __popc(m0);
            const uint32_t n1 = __popc(m1);
            if (n0 + n1 > 0u) {
                uint32_t base = 0u;
                if (lane == 0u) base = atomicAdd(n_union_dev, n0 + n1);
                base = __shfl_sync(0xffffffffu, base, 0);
                if (s0) {
                    const uint32_t pos = base + __popc(m0 & lower_g_mask);
                    if (c == 0u) union_surv_ids[pos] = static_cast<int32_t>(r0);
                    if (col0 < batch) surv_ub_f16[static_cast<size_t>(pos) * batch + col0] = f32_to_f16_round_up_safe(ub00);
                    if (col1 < batch) surv_ub_f16[static_cast<size_t>(pos) * batch + col1] = f32_to_f16_round_up_safe(ub01);
                }
                if (s1) {
                    const uint32_t pos = base + n0 + __popc(m1 & lower_g_mask);
                    if (c == 0u) union_surv_ids[pos] = static_cast<int32_t>(r1);
                    if (col0 < batch) surv_ub_f16[static_cast<size_t>(pos) * batch + col0] = f32_to_f16_round_up_safe(ub10);
                    if (col1 < batch) surv_ub_f16[static_cast<size_t>(pos) * batch + col1] = f32_to_f16_round_up_safe(ub11);
                }
            }
        }
        if (t + 1u < t_end) __syncthreads();
    }

    if (warp == 0u) {
#pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            const uint64_t oc0 = __shfl_xor_sync(0xffffffffu, best_c0, off, 32);
            const uint64_t oc1 = __shfl_xor_sync(0xffffffffu, best_c1, off, 32);
            if (oc0 > best_c0) best_c0 = oc0;
            if (oc1 > best_c1) best_c1 = oc1;
        }
        if (g == 0u) {
            if (col0 < batch) cta_best_c[static_cast<size_t>(col0) * gridDim.x + blockIdx.x] = best_c0;
            if (col1 < batch) cta_best_c[static_cast<size_t>(col1) * gridDim.x + blockIdx.x] = best_c1;
        }
    }
}

// -----------------------------------------------------------------------------
// D5b Stage 2A: Single-CTA merged seed-merge + exact hi3+lo3 seed evaluation (~3 us)!
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128)
q6_screen_r2_eval_seeds_argmax_kernel(const Q6Hi3ScreenBlock1024Pod* __restrict__ p0_base,
                                      const Q6Lo3Block1024Pod* __restrict__ p1_base,
                                      const float* __restrict__ r_scales,
                                      const uint16_t* __restrict__ x_f16,
                                      const uint64_t* __restrict__ cta_best_c,
                                      const uint32_t* __restrict__ d_global_lb_u32,
                                      uint32_t num_ctas,
                                      float* __restrict__ thr_f32,
                                      uint32_t batch,
                                      uint32_t rows,
                                      uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;

    __shared__ int32_t s_seed_id[8];
    for (uint32_t b = warp; b < batch; b += 4u) {
        const uint64_t* rc = cta_best_c + static_cast<size_t>(b) * num_ctas;
        uint64_t bc = 0ull;
        for (uint32_t i = lane; i < num_ctas; i += 32u) {
            const uint64_t kc = rc[i];
            if (kc > bc) bc = kc;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint64_t oc = __shfl_xor_sync(0xffffffffu, bc, off, 32);
            if (oc > bc) bc = oc;
        }
        if (lane == 0u) s_seed_id[b] = q6_lmhead_key_to_id(bc);
    }
    __syncthreads();

    const int32_t sid = (g < batch) ? s_seed_id[g] : 0;
    const uint32_t r0_s = (sid >= 0 && static_cast<uint32_t>(sid) < rows) ? static_cast<uint32_t>(sid) : 0u;
    const uint32_t nblk = cols >> 10;
    const Q6Hi3ScreenBlock1024Pod* p0_r0 = p0_base + static_cast<size_t>(r0_s) * nblk;
    const Q6Lo3Block1024Pod* p1_r0 = p1_base + static_cast<size_t>(r0_s) * nblk;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t blk = 0u; blk < nblk; ++blk) {
        const Q6Hi3ScreenBlock1024Pod* bp0 = p0_r0 + blk;
        const Q6Lo3Block1024Pod* lp0 = p1_r0 + blk;
        const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];

        for (uint32_t p = warp; p < 8u; p += 4u) {
            const uint32_t src_lane = (g << 2) | (p >> 1);
            const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
            const uint2 hi2_0 = bp0->hi2_pair[p * 4u + c];
            const uint32_t b3_0 = bp0->b3_pair[p * 4u + c];
            const uint2 lo2_0 = lp0->lo2_pair[p * 4u + c];
            const uint32_t b2_0 = lp0->b2_pair[p * 4u + c];

            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) {
                    const uint4* xp = reinterpret_cast<const uint4*>(
                        x_f16 + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u);
                    xv0 = xp[0]; xv1 = xp[1];
                }
                const uint32_t sh = (c >> 1) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                mma_q6_hi3lo3_chunk16(d, hi2_0.x, b3_0, b2_0, lo2_0.x, sc0,
                                         hi2_0.x, b3_0, b2_0, lo2_0.x, sc0, xv0, xv1);
            }
            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) {
                    const uint4* xp = reinterpret_cast<const uint4*>(
                        x_f16 + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u);
                    xv0 = xp[0]; xv1 = xp[1];
                }
                const uint32_t sh = (2u + (c >> 1)) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                mma_q6_hi3lo3_chunk16(d, hi2_0.y, b3_0 >> 8, b2_0 >> 8, lo2_0.y, sc0,
                                         hi2_0.y, b3_0 >> 8, b2_0 >> 8, lo2_0.y, sc0, xv0, xv1);
            }
        }
    }

    __shared__ float s_red[4][8][8];
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    __syncthreads();

    if (warp == 0u && c == 0u && g < batch) {
        const float exact_v = (s_red[0][g][g] + s_red[1][g][g] + s_red[2][g][g] + s_red[3][g][g]) * r_scales[r0_s];
        const float lb_v = ordered_u32_to_f32(d_global_lb_u32[g]);
        const float best_t = fmaxf(lb_v, exact_v);
        thr_f32[g] = (isfinite(best_t) && best_t > -65504.0f) ? nextafterf(best_t, -FLT_MAX) : -INFINITY;
    }
}

// -----------------------------------------------------------------------------
// D5b Stage 3A: Filtered exact hi3+lo3 Pass 2 Survivor Rescore for Argmax!
// Skips stale Pass-1 rows using surv_ub_f16 BEFORE touching weights, packs 16 live rows/MMA!
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 4)
q6_screen_r2_rescore_argmax_kernel(const Q6Hi3ScreenBlock1024Pod* __restrict__ p0_base,
                                   const Q6Lo3Block1024Pod* __restrict__ p1_base,
                                   const float* __restrict__ r_scales,
                                   const uint16_t* __restrict__ x_f16,
                                   const int32_t* __restrict__ surv_ids,
                                   const uint16_t* __restrict__ surv_ub_f16,
                                   const uint32_t* __restrict__ n_surv_dev,
                                   const float* __restrict__ thr_f32,
                                   uint32_t* __restrict__ n_true_surv_dev,
                                   uint64_t* __restrict__ cta_best,
                                   uint32_t batch,
                                   uint32_t rows,
                                   uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    const uint32_t nblk = cols >> 10;
    const uint32_t n_surv = *n_surv_dev;

    __shared__ float s_thr[8];
    __shared__ int32_t s_live[16];
    __shared__ int32_t s_tmp[16];
    __shared__ uint32_t s_live_cnt;
    __shared__ uint32_t s_tmp_cnt;
    __shared__ float s_red[4][16][8];

    if (tid < 8u) s_thr[tid] = (tid < batch) ? thr_f32[tid] : INFINITY;
    if (tid == 0u) s_live_cnt = 0u;
    __syncthreads();

    uint64_t best0 = 0ull, best1 = 0ull;

    auto eval_live_tile = [&](uint32_t n_act) {
        const bool ok0 = (g < n_act);
        const bool ok1 = ((g + 8u) < n_act);
        const int32_t id0 = ok0 ? s_live[g] : 0;
        const int32_t id1 = ok1 ? s_live[g + 8u] : 0;
        const uint32_t r0_s = (ok0 && id0 >= 0 && static_cast<uint32_t>(id0) < rows) ? static_cast<uint32_t>(id0) : 0u;
        const uint32_t r1_s = (ok1 && id1 >= 0 && static_cast<uint32_t>(id1) < rows) ? static_cast<uint32_t>(id1) : 0u;

        const Q6Hi3ScreenBlock1024Pod* p0_r0 = p0_base + static_cast<size_t>(r0_s) * nblk;
        const Q6Hi3ScreenBlock1024Pod* p0_r1 = p0_base + static_cast<size_t>(r1_s) * nblk;
        const Q6Lo3Block1024Pod* p1_r0 = p1_base + static_cast<size_t>(r0_s) * nblk;
        const Q6Lo3Block1024Pod* p1_r1 = p1_base + static_cast<size_t>(r1_s) * nblk;

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t blk = 0u; blk < nblk; ++blk) {
            const Q6Hi3ScreenBlock1024Pod* bp0 = p0_r0 + blk;
            const Q6Hi3ScreenBlock1024Pod* bp1 = p0_r1 + blk;
            const Q6Lo3Block1024Pod* lp0 = p1_r0 + blk;
            const Q6Lo3Block1024Pod* lp1 = p1_r1 + blk;
            const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
            const uint2 gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];

            for (uint32_t p = warp; p < 8u; p += 4u) {
                const uint32_t src_lane = (g << 2) | (p >> 1);
                const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
                const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
                const uint2 hi2_0 = bp0->hi2_pair[p * 4u + c];
                const uint2 hi2_1 = bp1->hi2_pair[p * 4u + c];
                const uint32_t b3_0 = bp0->b3_pair[p * 4u + c];
                const uint32_t b3_1 = bp1->b3_pair[p * 4u + c];
                const uint2 lo2_0 = lp0->lo2_pair[p * 4u + c];
                const uint2 lo2_1 = lp1->lo2_pair[p * 4u + c];
                const uint32_t b2_0 = lp0->b2_pair[p * 4u + c];
                const uint32_t b2_1 = lp1->b2_pair[p * 4u + c];

                {
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) {
                        const uint4* xp = reinterpret_cast<const uint4*>(
                            x_f16 + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u);
                        xv0 = xp[0]; xv1 = xp[1];
                    }
                    const uint32_t sh = (c >> 1) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_hi3lo3_chunk16(d, hi2_0.x, b3_0, b2_0, lo2_0.x, sc0,
                                             hi2_1.x, b3_1, b2_1, lo2_1.x, sc1, xv0, xv1);
                }
                {
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) {
                        const uint4* xp = reinterpret_cast<const uint4*>(
                            x_f16 + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u);
                        xv0 = xp[0]; xv1 = xp[1];
                    }
                    const uint32_t sh = (2u + (c >> 1)) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_hi3lo3_chunk16(d, hi2_0.y, b3_0 >> 8, b2_0 >> 8, lo2_0.y, sc0,
                                             hi2_1.y, b3_1 >> 8, b2_1 >> 8, lo2_1.y, sc1, xv0, xv1);
                }
            }
        }

        s_red[warp][g][col0] = d[0];
        s_red[warp][g][col1] = d[1];
        s_red[warp][g + 8u][col0] = d[2];
        s_red[warp][g + 8u][col1] = d[3];
        __syncthreads();

        if (warp == 0u) {
            if (ok0) {
                const float sc0 = r_scales[r0_s];
                if (col0 < batch) {
                    const uint64_t k = q6_lmhead_order_key(
                        (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0, r0_s);
                    if (k > best0) best0 = k;
                }
                if (col1 < batch) {
                    const uint64_t k = q6_lmhead_order_key(
                        (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0, r0_s);
                    if (k > best1) best1 = k;
                }
            }
            if (ok1) {
                const float sc1 = r_scales[r1_s];
                if (col0 < batch) {
                    const uint64_t k = q6_lmhead_order_key(
                        (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1, r1_s);
                    if (k > best0) best0 = k;
                }
                if (col1 < batch) {
                    const uint64_t k = q6_lmhead_order_key(
                        (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1, r1_s);
                    if (k > best1) best1 = k;
                }
            }
        }
        __syncthreads();
    };

    const uint32_t stride = gridDim.x * 16u;
    for (uint32_t idx_base = blockIdx.x * 16u; idx_base < n_surv; idx_base += stride) {
        if (warp == 0u) {
            bool keep = false;
            const uint32_t idx = idx_base + lane;
            if (lane < 16u && idx < n_surv) {
                const uint16_t* ubp = surv_ub_f16 + static_cast<size_t>(idx) * batch;
                for (uint32_t b = 0u; b < batch; ++b) {
                    const float uv = __half2float(__ushort_as_half(ubp[b]));
                    if (uv >= s_thr[b] || isnan(uv)) {
                        keep = true;
                        break;
                    }
                }
            }
            const uint32_t mask = __ballot_sync(0xffffffffu, keep);
            const uint32_t n_keep = __popc(mask);
            if (keep) {
                s_tmp[__popc(mask & ((1u << lane) - 1u))] = surv_ids[idx];
            }
            if (lane == 0u) {
                s_tmp_cnt = n_keep;
                if (n_keep > 0u) atomicAdd(n_true_surv_dev, n_keep);
            }
        }
        __syncthreads();

        const uint32_t tc = s_tmp_cnt;
        if (tc > 0u) {
            const uint32_t lc = s_live_cnt;
            if (lc + tc >= 16u) {
                const uint32_t need = 16u - lc;
                if (tid < need) s_live[lc + tid] = s_tmp[tid];
                __syncthreads();
                eval_live_tile(16u);
                const uint32_t rem = tc - need;
                if (tid < rem) s_live[tid] = s_tmp[need + tid];
                if (tid == 0u) s_live_cnt = rem;
                __syncthreads();
            } else {
                if (tid < tc) s_live[lc + tid] = s_tmp[tid];
                if (tid == 0u) s_live_cnt = lc + tc;
                __syncthreads();
            }
        }
    }

    if (s_live_cnt > 0u) {
        eval_live_tile(s_live_cnt);
    }

    if (warp == 0u) {
#pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            const uint64_t o0 = __shfl_xor_sync(0xffffffffu, best0, off, 32);
            const uint64_t o1 = __shfl_xor_sync(0xffffffffu, best1, off, 32);
            if (o0 > best0) best0 = o0;
            if (o1 > best1) best1 = o1;
        }
        if (g == 0u) {
            if (col0 < batch) cta_best[static_cast<size_t>(col0) * gridDim.x + blockIdx.x] = best0;
            if (col1 < batch) cta_best[static_cast<size_t>(col1) * gridDim.x + blockIdx.x] = best1;
        }
    }
}

// -----------------------------------------------------------------------------
// D5b Stage 1B: Pass 1 Screened Top-K (hi3+gs = 52% bytes + R_err_f16 + live K-th d_global_lb!)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 4)
q6_screen_r2_pass1_topk_kernel(const Q6Hi3ScreenBlock1024Pod* __restrict__ p0_base,
                               const float* __restrict__ r_scales,
                               const uint16_t* __restrict__ r_err_f16,
                               const uint16_t* __restrict__ x_f16,
                               const float* __restrict__ x_l2,
                               uint32_t* __restrict__ d_global_lb_u32,
                               int32_t* __restrict__ union_surv_ids,
                               uint16_t* __restrict__ surv_ub_f16,
                               uint32_t* __restrict__ n_union_dev,
                               uint64_t* __restrict__ cta_topk_c,
                               uint32_t batch,
                               uint32_t top_k,
                               uint32_t rows,
                               uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    const uint32_t nblk = cols >> 10;

    __shared__ float s_xl2[8];
    __shared__ float s_red_c[4][16][8];
    __shared__ uint64_t s_cand[8][128];
    __shared__ uint32_t s_cnt[8];
    __shared__ uint64_t s_thresh[8];
    __shared__ uint32_t s_lb_cand[8][128];
    __shared__ uint32_t s_lb_cnt[8];
    __shared__ uint32_t s_lb_thresh[8];
    __shared__ uint32_t s_lb_primed[8];
    __shared__ uint32_t s_need_compact;
    __shared__ uint32_t s_need_lb_compact;

    if (tid < 8u) {
        s_xl2[tid] = (tid < batch) ? x_l2[tid] : 0.0f;
        s_cnt[tid] = 0u;
        s_thresh[tid] = 0ull;
        s_lb_cnt[tid] = 0u;
        s_lb_thresh[tid] = 0x007FFFFFu;
        s_lb_primed[tid] = 0u;
    }
    if (tid == 0u) {
        s_need_compact = 0u;
        s_need_lb_compact = 0u;
    }
    __syncthreads();

    const float xl2_0 = s_xl2[col0];
    const float xl2_1 = s_xl2[col1];
    uint32_t local_lb_u32_0 = 0x007FFFFFu;
    uint32_t local_lb_u32_1 = 0x007FFFFFu;

    const uint32_t total_tiles = (rows + 15u) >> 4;
    const uint32_t tiles_per_cta = (total_tiles + gridDim.x - 1u) / gridDim.x;
    const uint32_t t_begin = blockIdx.x * tiles_per_cta;
    const uint32_t t_end = min(total_tiles, t_begin + tiles_per_cta);
    const uint32_t c_lane_mask = 0x11111111u << c;
    const uint32_t lower_lane_mask = (1u << lane) - 1u;

    for (uint32_t t = t_begin; t < t_end; ++t) {
        const uint32_t row0 = t * 16u;
        const uint32_t r0 = row0 + g;
        const uint32_t r1 = row0 + g + 8u;
        const bool r0_ok = (r0 < rows);
        const bool r1_ok = (r1 < rows);
        const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
        const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

        const Q6Hi3ScreenBlock1024Pod* p0_r0 = p0_base + static_cast<size_t>(r0_s) * nblk;
        const Q6Hi3ScreenBlock1024Pod* p0_r1 = p0_base + static_cast<size_t>(r1_s) * nblk;

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t blk = 0u; blk < nblk; ++blk) {
            const Q6Hi3ScreenBlock1024Pod* bp0 = p0_r0 + blk;
            const Q6Hi3ScreenBlock1024Pod* bp1 = p0_r1 + blk;
            const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
            const uint2 gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];

            for (uint32_t p = warp; p < 8u; p += 4u) {
                const uint32_t src_lane = (g << 2) | (p >> 1);
                const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
                const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
                const uint2 hi2_0 = bp0->hi2_pair[p * 4u + c];
                const uint2 hi2_1 = bp1->hi2_pair[p * 4u + c];
                const uint32_t b3_0 = bp0->b3_pair[p * 4u + c];
                const uint32_t b3_1 = bp1->b3_pair[p * 4u + c];

                {
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) {
                        const uint4* xp = reinterpret_cast<const uint4*>(
                            x_f16 + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u);
                        xv0 = xp[0]; xv1 = xp[1];
                    }
                    const uint32_t sh = (c >> 1) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_hi3_chunk16(d, hi2_0.x, b3_0, sc0, hi2_1.x, b3_1, sc1, xv0, xv1);
                }
                {
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) {
                        const uint4* xp = reinterpret_cast<const uint4*>(
                            x_f16 + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u);
                        xv0 = xp[0]; xv1 = xp[1];
                    }
                    const uint32_t sh = (2u + (c >> 1)) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_hi3_chunk16(d, hi2_0.y, b3_0 >> 8, sc0, hi2_1.y, b3_1 >> 8, sc1, xv0, xv1);
                }
            }
        }

        s_red_c[warp][g][col0] = d[0];
        s_red_c[warp][g][col1] = d[1];
        s_red_c[warp][g + 8u][col0] = d[2];
        s_red_c[warp][g + 8u][col1] = d[3];
        __syncthreads();

        if (warp == 0u) {
            if (col0 < batch) {
                const uint32_t glb = *static_cast<const volatile uint32_t*>(&d_global_lb_u32[col0]);
                if (glb > local_lb_u32_0) local_lb_u32_0 = glb;
            }
            if (col1 < batch) {
                const uint32_t glb = *static_cast<const volatile uint32_t*>(&d_global_lb_u32[col1]);
                if (glb > local_lb_u32_1) local_lb_u32_1 = glb;
            }
            const float lb_f0 = ordered_u32_to_f32(local_lb_u32_0);
            const float lb_f1 = ordered_u32_to_f32(local_lb_u32_1);

            const float sc0 = r0_ok ? r_scales[r0] : 0.0f;
            const float re0 = r0_ok ? __half2float(__ushort_as_half(r_err_f16[r0])) : 0.0f;
            const float sc1 = r1_ok ? r_scales[r1] : 0.0f;
            const float re1 = r1_ok ? __half2float(__ushort_as_half(r_err_f16[r1])) : 0.0f;
            const uint64_t th0 = (col0 < batch) ? s_thresh[col0] : ~0ull;
            const uint64_t th1 = (col1 < batch) ? s_thresh[col1] : ~0ull;
            const uint32_t lth0 = (col0 < batch) ? s_lb_thresh[col0] : ~0u;
            const uint32_t lth1 = (col1 < batch) ? s_lb_thresh[col1] : ~0u;

            uint64_t k00 = 0ull, k01 = 0ull, k10 = 0ull, k11 = 0ull;
            bool p00 = false, p01 = false, p10 = false, p11 = false;
            uint32_t lu00 = 0x007FFFFFu, lu01 = 0x007FFFFFu, lu10 = 0x007FFFFFu, lu11 = 0x007FFFFFu;
            bool lp00 = false, lp01 = false, lp10 = false, lp11 = false;
            float ub00 = -INFINITY, ub01 = -INFINITY, ub10 = -INFINITY, ub11 = -INFINITY;

            if (r0_ok) {
                if (col0 < batch) {
                    const float cv = (s_red_c[0][g][col0] + s_red_c[1][g][col0] + s_red_c[2][g][col0] + s_red_c[3][g][col0]) * sc0;
                    const float mv = fmaf(re0, xl2_0, 1e-4f + 2e-5f * fabsf(cv));
                    ub00 = cv + mv;
                    const float lb = cv - mv;
                    k00 = q6_lmhead_order_key(cv, r0);
                    p00 = (k00 > th0);
                    if (isfinite(lb) && lb > -65504.0f) {
                        lu00 = f32_to_ordered_u32(nextafterf(lb, -FLT_MAX));
                        lp00 = (lu00 > lth0);
                    }
                }
                if (col1 < batch) {
                    const float cv = (s_red_c[0][g][col1] + s_red_c[1][g][col1] + s_red_c[2][g][col1] + s_red_c[3][g][col1]) * sc0;
                    const float mv = fmaf(re0, xl2_1, 1e-4f + 2e-5f * fabsf(cv));
                    ub01 = cv + mv;
                    const float lb = cv - mv;
                    k01 = q6_lmhead_order_key(cv, r0);
                    p01 = (k01 > th1);
                    if (isfinite(lb) && lb > -65504.0f) {
                        lu01 = f32_to_ordered_u32(nextafterf(lb, -FLT_MAX));
                        lp01 = (lu01 > lth1);
                    }
                }
            }
            if (r1_ok) {
                if (col0 < batch) {
                    const float cv = (s_red_c[0][g + 8u][col0] + s_red_c[1][g + 8u][col0] + s_red_c[2][g + 8u][col0] + s_red_c[3][g + 8u][col0]) * sc1;
                    const float mv = fmaf(re1, xl2_0, 1e-4f + 2e-5f * fabsf(cv));
                    ub10 = cv + mv;
                    const float lb = cv - mv;
                    k10 = q6_lmhead_order_key(cv, r1);
                    p10 = (k10 > th0);
                    if (isfinite(lb) && lb > -65504.0f) {
                        lu10 = f32_to_ordered_u32(nextafterf(lb, -FLT_MAX));
                        lp10 = (lu10 > lth0);
                    }
                }
                if (col1 < batch) {
                    const float cv = (s_red_c[0][g + 8u][col1] + s_red_c[1][g + 8u][col1] + s_red_c[2][g + 8u][col1] + s_red_c[3][g + 8u][col1]) * sc1;
                    const float mv = fmaf(re1, xl2_1, 1e-4f + 2e-5f * fabsf(cv));
                    ub11 = cv + mv;
                    const float lb = cv - mv;
                    k11 = q6_lmhead_order_key(cv, r1);
                    p11 = (k11 > th1);
                    if (isfinite(lb) && lb > -65504.0f) {
                        lu11 = f32_to_ordered_u32(nextafterf(lb, -FLT_MAX));
                        lp11 = (lu11 > lth1);
                    }
                }
            }

            // Live survivor emission (pruned against K-th global lower bound!)
            int s0_i = (r0_ok && ((col0 < batch && (ub00 >= lb_f0 || !isfinite(ub00))) ||
                                  (col1 < batch && (ub01 >= lb_f1 || !isfinite(ub01))))) ? 1 : 0;
            s0_i |= __shfl_xor_sync(0xffffffffu, s0_i, 1);
            s0_i |= __shfl_xor_sync(0xffffffffu, s0_i, 2);
            const bool s0 = (s0_i != 0);

            int s1_i = (r1_ok && ((col0 < batch && (ub10 >= lb_f0 || !isfinite(ub10))) ||
                                  (col1 < batch && (ub11 >= lb_f1 || !isfinite(ub11))))) ? 1 : 0;
            s1_i |= __shfl_xor_sync(0xffffffffu, s1_i, 1);
            s1_i |= __shfl_xor_sync(0xffffffffu, s1_i, 2);
            const bool s1 = (s1_i != 0);

            const uint32_t sm0 = __ballot_sync(0xffffffffu, c == 0u && s0);
            const uint32_t sm1 = __ballot_sync(0xffffffffu, c == 0u && s1);
            const uint32_t sn0 = __popc(sm0);
            const uint32_t sn1 = __popc(sm1);
            const uint32_t lower_g_mask = (1u << (g << 2)) - 1u;
            if (sn0 + sn1 > 0u) {
                uint32_t base = 0u;
                if (lane == 0u) base = atomicAdd(n_union_dev, sn0 + sn1);
                base = __shfl_sync(0xffffffffu, base, 0);
                if (s0) {
                    const uint32_t pos = base + __popc(sm0 & lower_g_mask);
                    if (c == 0u) union_surv_ids[pos] = static_cast<int32_t>(r0);
                    if (col0 < batch) surv_ub_f16[static_cast<size_t>(pos) * batch + col0] = f32_to_f16_round_up_safe(ub00);
                    if (col1 < batch) surv_ub_f16[static_cast<size_t>(pos) * batch + col1] = f32_to_f16_round_up_safe(ub01);
                }
                if (s1) {
                    const uint32_t pos = base + sn0 + __popc(sm1 & lower_g_mask);
                    if (c == 0u) union_surv_ids[pos] = static_cast<int32_t>(r1);
                    if (col0 < batch) surv_ub_f16[static_cast<size_t>(pos) * batch + col0] = f32_to_f16_round_up_safe(ub10);
                    if (col1 < batch) surv_ub_f16[static_cast<size_t>(pos) * batch + col1] = f32_to_f16_round_up_safe(ub11);
                }
            }

            // Collect per-CTA top-K center seeds
            const uint32_t m00 = __ballot_sync(0xffffffffu, p00) & c_lane_mask;
            const uint32_t m10 = __ballot_sync(0xffffffffu, p10) & c_lane_mask;
            const uint32_t m01 = __ballot_sync(0xffffffffu, p01) & c_lane_mask;
            const uint32_t m11 = __ballot_sync(0xffffffffu, p11) & c_lane_mask;
            if ((m00 | m10) && col0 < batch) {
                const uint32_t base = s_cnt[col0];
                const uint32_t n00 = __popc(m00);
                const uint32_t n10 = __popc(m10);
                if (p00) s_cand[col0][base + __popc(m00 & lower_lane_mask)] = k00;
                if (p10) s_cand[col0][base + n00 + __popc(m10 & lower_lane_mask)] = k10;
                if (g == 0u) {
                    const uint32_t nc = base + n00 + n10;
                    s_cnt[col0] = nc;
                    if (nc >= 112u) s_need_compact = 1u;
                }
            }
            if ((m01 | m11) && col1 < batch) {
                const uint32_t base = s_cnt[col1];
                const uint32_t n01 = __popc(m01);
                const uint32_t n11 = __popc(m11);
                if (p01) s_cand[col1][base + __popc(m01 & lower_lane_mask)] = k01;
                if (p11) s_cand[col1][base + n01 + __popc(m11 & lower_lane_mask)] = k11;
                if (g == 0u) {
                    const uint32_t nc = base + n01 + n11;
                    s_cnt[col1] = nc;
                    if (nc >= 112u) s_need_compact = 1u;
                }
            }

            // Collect per-CTA top-K lower bounds (from disjoint rows -> valid K-th exact LB!)
            const uint32_t lm00 = __ballot_sync(0xffffffffu, lp00) & c_lane_mask;
            const uint32_t lm10 = __ballot_sync(0xffffffffu, lp10) & c_lane_mask;
            const uint32_t lm01 = __ballot_sync(0xffffffffu, lp01) & c_lane_mask;
            const uint32_t lm11 = __ballot_sync(0xffffffffu, lp11) & c_lane_mask;
            if ((lm00 | lm10) && col0 < batch) {
                const uint32_t base = s_lb_cnt[col0];
                const uint32_t n00 = __popc(lm00);
                const uint32_t n10 = __popc(lm10);
                if (lp00) s_lb_cand[col0][base + __popc(lm00 & lower_lane_mask)] = lu00;
                if (lp10) s_lb_cand[col0][base + n00 + __popc(lm10 & lower_lane_mask)] = lu10;
                if (g == 0u) {
                    const uint32_t nc = base + n00 + n10;
                    s_lb_cnt[col0] = nc;
                    if (nc >= 112u || (!s_lb_primed[col0] && nc >= top_k)) s_need_lb_compact = 1u;
                }
            }
            if ((lm01 | lm11) && col1 < batch) {
                const uint32_t base = s_lb_cnt[col1];
                const uint32_t n01 = __popc(lm01);
                const uint32_t n11 = __popc(lm11);
                if (lp01) s_lb_cand[col1][base + __popc(lm01 & lower_lane_mask)] = lu01;
                if (lp11) s_lb_cand[col1][base + n01 + __popc(lm11 & lower_lane_mask)] = lu11;
                if (g == 0u) {
                    const uint32_t nc = base + n01 + n11;
                    s_lb_cnt[col1] = nc;
                    if (nc >= 112u || (!s_lb_primed[col1] && nc >= top_k)) s_need_lb_compact = 1u;
                }
            }
        }
        __syncthreads();

        if (s_need_compact) {
            for (uint32_t b = 0u; b < batch; ++b) {
                const uint32_t cnt = s_cnt[b];
                if (cnt > top_k) {
                    if (tid >= cnt) s_cand[b][tid] = 0ull;
                    __syncthreads();
                    bitonic_sort_128_desc_128t(s_cand[b], tid);
                    if (tid == 0u) {
                        s_cnt[b] = top_k;
                        s_thresh[b] = s_cand[b][top_k - 1u];
                    }
                    __syncthreads();
                }
            }
            if (tid == 0u) s_need_compact = 0u;
            __syncthreads();
        }
        if (s_need_lb_compact) {
            for (uint32_t b = 0u; b < batch; ++b) {
                const uint32_t cnt = s_lb_cnt[b];
                if (cnt >= top_k) {
                    if (tid >= cnt) s_lb_cand[b][tid] = 0x007FFFFFu;
                    __syncthreads();
                    bitonic_sort_128_desc_u32_128t(s_lb_cand[b], tid);
                    if (tid == 0u) {
                        s_lb_cnt[b] = top_k;
                        const uint32_t kth = s_lb_cand[b][top_k - 1u];
                        s_lb_thresh[b] = kth;
                        s_lb_primed[b] = 1u;
                        if (kth > 0x007FFFFFu) {
                            atomicMax(&d_global_lb_u32[b], kth);
                        }
                    }
                    __syncthreads();
                }
            }
            if (tid == 0u) s_need_lb_compact = 0u;
            __syncthreads();
        }
    }

    for (uint32_t b = 0u; b < batch; ++b) {
        const uint32_t cnt = s_cnt[b];
        if (tid >= cnt) s_cand[b][tid] = 0ull;
        __syncthreads();
        bitonic_sort_128_desc_128t(s_cand[b], tid);
        if (tid < top_k) {
            cta_topk_c[(static_cast<size_t>(b) * gridDim.x + blockIdx.x) * top_k + tid] = s_cand[b][tid];
        }
        __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// D5b Stage 2B: Exact hi3+lo3 seed evaluation for top-K seeds.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128)
q6_screen_r2_eval_seeds_topk_kernel(const Q6Hi3ScreenBlock1024Pod* __restrict__ p0_base,
                                    const Q6Lo3Block1024Pod* __restrict__ p1_base,
                                    const float* __restrict__ r_scales,
                                    const uint16_t* __restrict__ x_f16,
                                    const int32_t* __restrict__ seed_ids,
                                    float* __restrict__ seed_vals,
                                    uint32_t top_k,
                                    uint32_t rows,
                                    uint32_t cols) {
    const uint32_t b_idx = blockIdx.y;
    const uint32_t s_base = blockIdx.x * 16u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t s0 = s_base + g;
    const uint32_t s1 = s_base + g + 8u;
    const bool s0_ok = (s0 < top_k);
    const bool s1_ok = (s1 < top_k);
    const int32_t id0 = s0_ok ? seed_ids[static_cast<size_t>(b_idx) * top_k + s0] : 0;
    const int32_t id1 = s1_ok ? seed_ids[static_cast<size_t>(b_idx) * top_k + s1] : 0;
    const uint32_t r0_s = (id0 >= 0 && static_cast<uint32_t>(id0) < rows) ? static_cast<uint32_t>(id0) : 0u;
    const uint32_t r1_s = (id1 >= 0 && static_cast<uint32_t>(id1) < rows) ? static_cast<uint32_t>(id1) : 0u;

    const uint32_t nblk = cols >> 10;
    const Q6Hi3ScreenBlock1024Pod* p0_r0 = p0_base + static_cast<size_t>(r0_s) * nblk;
    const Q6Hi3ScreenBlock1024Pod* p0_r1 = p0_base + static_cast<size_t>(r1_s) * nblk;
    const Q6Lo3Block1024Pod* p1_r0 = p1_base + static_cast<size_t>(r0_s) * nblk;
    const Q6Lo3Block1024Pod* p1_r1 = p1_base + static_cast<size_t>(r1_s) * nblk;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t blk = 0u; blk < nblk; ++blk) {
        const Q6Hi3ScreenBlock1024Pod* bp0 = p0_r0 + blk;
        const Q6Hi3ScreenBlock1024Pod* bp1 = p0_r1 + blk;
        const Q6Lo3Block1024Pod* lp0 = p1_r0 + blk;
        const Q6Lo3Block1024Pod* lp1 = p1_r1 + blk;
        const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
        const uint2 gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];

        for (uint32_t p = warp; p < 8u; p += 4u) {
            const uint32_t src_lane = (g << 2) | (p >> 1);
            const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
            const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
            const uint2 hi2_0 = bp0->hi2_pair[p * 4u + c];
            const uint2 hi2_1 = bp1->hi2_pair[p * 4u + c];
            const uint32_t b3_0 = bp0->b3_pair[p * 4u + c];
            const uint32_t b3_1 = bp1->b3_pair[p * 4u + c];
            const uint2 lo2_0 = lp0->lo2_pair[p * 4u + c];
            const uint2 lo2_1 = lp1->lo2_pair[p * 4u + c];
            const uint32_t b2_0 = lp0->b2_pair[p * 4u + c];
            const uint32_t b2_1 = lp1->b2_pair[p * 4u + c];

            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g == 0u) {
                    const uint4* xp = reinterpret_cast<const uint4*>(
                        x_f16 + static_cast<size_t>(b_idx) * cols + blk * 1024u + p * 128u + c * 16u);
                    xv0 = xp[0]; xv1 = xp[1];
                }
                const uint32_t sh = (c >> 1) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_hi3lo3_chunk16(d, hi2_0.x, b3_0, b2_0, lo2_0.x, sc0,
                                         hi2_1.x, b3_1, b2_1, lo2_1.x, sc1, xv0, xv1);
            }
            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g == 0u) {
                    const uint4* xp = reinterpret_cast<const uint4*>(
                        x_f16 + static_cast<size_t>(b_idx) * cols + blk * 1024u + p * 128u + 64u + c * 16u);
                    xv0 = xp[0]; xv1 = xp[1];
                }
                const uint32_t sh = (2u + (c >> 1)) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_hi3lo3_chunk16(d, hi2_0.y, b3_0 >> 8, b2_0 >> 8, lo2_0.y, sc0,
                                         hi2_1.y, b3_1 >> 8, b2_1 >> 8, lo2_1.y, sc1, xv0, xv1);
            }
        }
    }

    __shared__ float s_red[4][16];
    if (c == 0u) {
        s_red[warp][g] = d[0];
        s_red[warp][g + 8u] = d[2];
    }
    __syncthreads();

    if (warp == 0u && c == 0u) {
        if (s0_ok)
            seed_vals[static_cast<size_t>(b_idx) * top_k + s0] = (s_red[0][g] + s_red[1][g] + s_red[2][g] + s_red[3][g]) * r_scales[r0_s];
        if (s1_ok)
            seed_vals[static_cast<size_t>(b_idx) * top_k + s1] = (s_red[0][g + 8u] + s_red[1][g + 8u] + s_red[2][g + 8u] + s_red[3][g + 8u]) * r_scales[r1_s];
    }
}

// -----------------------------------------------------------------------------
// D5b Stage 3B: Filtered exact hi3+lo3 Pass 2 Survivor Rescore for Top-K!
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 4)
q6_screen_r2_rescore_topk_kernel(const Q6Hi3ScreenBlock1024Pod* __restrict__ p0_base,
                                 const Q6Lo3Block1024Pod* __restrict__ p1_base,
                                 const float* __restrict__ r_scales,
                                 const uint16_t* __restrict__ x_f16,
                                 const int32_t* __restrict__ surv_ids,
                                 const uint16_t* __restrict__ surv_ub_f16,
                                 const uint32_t* __restrict__ n_surv_dev,
                                 const float* __restrict__ thr_f32,
                                 uint32_t* __restrict__ n_true_surv_dev,
                                 uint64_t* __restrict__ cta_topk,
                                 uint32_t batch,
                                 uint32_t top_k,
                                 uint32_t rows,
                                 uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    const uint32_t nblk = cols >> 10;
    const uint32_t n_surv = *n_surv_dev;

    __shared__ float s_thr[8];
    __shared__ int32_t s_live[16];
    __shared__ int32_t s_tmp[16];
    __shared__ uint32_t s_live_cnt;
    __shared__ uint32_t s_tmp_cnt;
    __shared__ float s_red[4][16][8];
    __shared__ uint64_t s_cand[8][128];
    __shared__ uint32_t s_cnt[8];
    __shared__ uint64_t s_thresh[8];
    __shared__ uint32_t s_need_compact;

    if (tid < 8u) {
        s_thr[tid] = (tid < batch) ? thr_f32[tid] : INFINITY;
        s_cnt[tid] = 0u;
        s_thresh[tid] = 0ull;
    }
    if (tid == 0u) {
        s_live_cnt = 0u;
        s_need_compact = 0u;
    }
    __syncthreads();

    const uint32_t c_lane_mask = 0x11111111u << c;
    const uint32_t lower_lane_mask = (1u << lane) - 1u;

    auto eval_live_tile = [&](uint32_t n_act) {
        const bool ok0 = (g < n_act);
        const bool ok1 = ((g + 8u) < n_act);
        const int32_t id0 = ok0 ? s_live[g] : 0;
        const int32_t id1 = ok1 ? s_live[g + 8u] : 0;
        const uint32_t r0_s = (ok0 && id0 >= 0 && static_cast<uint32_t>(id0) < rows) ? static_cast<uint32_t>(id0) : 0u;
        const uint32_t r1_s = (ok1 && id1 >= 0 && static_cast<uint32_t>(id1) < rows) ? static_cast<uint32_t>(id1) : 0u;

        const Q6Hi3ScreenBlock1024Pod* p0_r0 = p0_base + static_cast<size_t>(r0_s) * nblk;
        const Q6Hi3ScreenBlock1024Pod* p0_r1 = p0_base + static_cast<size_t>(r1_s) * nblk;
        const Q6Lo3Block1024Pod* p1_r0 = p1_base + static_cast<size_t>(r0_s) * nblk;
        const Q6Lo3Block1024Pod* p1_r1 = p1_base + static_cast<size_t>(r1_s) * nblk;

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t blk = 0u; blk < nblk; ++blk) {
            const Q6Hi3ScreenBlock1024Pod* bp0 = p0_r0 + blk;
            const Q6Hi3ScreenBlock1024Pod* bp1 = p0_r1 + blk;
            const Q6Lo3Block1024Pod* lp0 = p1_r0 + blk;
            const Q6Lo3Block1024Pod* lp1 = p1_r1 + blk;
            const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
            const uint2 gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];

            for (uint32_t p = warp; p < 8u; p += 4u) {
                const uint32_t src_lane = (g << 2) | (p >> 1);
                const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
                const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
                const uint2 hi2_0 = bp0->hi2_pair[p * 4u + c];
                const uint2 hi2_1 = bp1->hi2_pair[p * 4u + c];
                const uint32_t b3_0 = bp0->b3_pair[p * 4u + c];
                const uint32_t b3_1 = bp1->b3_pair[p * 4u + c];
                const uint2 lo2_0 = lp0->lo2_pair[p * 4u + c];
                const uint2 lo2_1 = lp1->lo2_pair[p * 4u + c];
                const uint32_t b2_0 = lp0->b2_pair[p * 4u + c];
                const uint32_t b2_1 = lp1->b2_pair[p * 4u + c];

                {
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) {
                        const uint4* xp = reinterpret_cast<const uint4*>(
                            x_f16 + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u);
                        xv0 = xp[0]; xv1 = xp[1];
                    }
                    const uint32_t sh = (c >> 1) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_hi3lo3_chunk16(d, hi2_0.x, b3_0, b2_0, lo2_0.x, sc0,
                                             hi2_1.x, b3_1, b2_1, lo2_1.x, sc1, xv0, xv1);
                }
                {
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) {
                        const uint4* xp = reinterpret_cast<const uint4*>(
                            x_f16 + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u);
                        xv0 = xp[0]; xv1 = xp[1];
                    }
                    const uint32_t sh = (2u + (c >> 1)) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_hi3lo3_chunk16(d, hi2_0.y, b3_0 >> 8, b2_0 >> 8, lo2_0.y, sc0,
                                             hi2_1.y, b3_1 >> 8, b2_1 >> 8, lo2_1.y, sc1, xv0, xv1);
                }
            }
        }

        s_red[warp][g][col0] = d[0];
        s_red[warp][g][col1] = d[1];
        s_red[warp][g + 8u][col0] = d[2];
        s_red[warp][g + 8u][col1] = d[3];
        __syncthreads();

        if (warp == 0u) {
            const float sc0 = ok0 ? r_scales[r0_s] : 0.0f;
            const float sc1 = ok1 ? r_scales[r1_s] : 0.0f;
            const uint64_t th0 = (col0 < batch) ? s_thresh[col0] : ~0ull;
            const uint64_t th1 = (col1 < batch) ? s_thresh[col1] : ~0ull;

            uint64_t k00 = 0ull, k01 = 0ull, k10 = 0ull, k11 = 0ull;
            bool p00 = false, p01 = false, p10 = false, p11 = false;
            if (ok0) {
                if (col0 < batch) {
                    const float v = (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0;
                    k00 = q6_lmhead_order_key(v, r0_s);
                    p00 = (k00 > th0);
                }
                if (col1 < batch) {
                    const float v = (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0;
                    k01 = q6_lmhead_order_key(v, r0_s);
                    p01 = (k01 > th1);
                }
            }
            if (ok1) {
                if (col0 < batch) {
                    const float v = (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1;
                    k10 = q6_lmhead_order_key(v, r1_s);
                    p10 = (k10 > th0);
                }
                if (col1 < batch) {
                    const float v = (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1;
                    k11 = q6_lmhead_order_key(v, r1_s);
                    p11 = (k11 > th1);
                }
            }

            const uint32_t m00 = __ballot_sync(0xffffffffu, p00) & c_lane_mask;
            const uint32_t m10 = __ballot_sync(0xffffffffu, p10) & c_lane_mask;
            const uint32_t m01 = __ballot_sync(0xffffffffu, p01) & c_lane_mask;
            const uint32_t m11 = __ballot_sync(0xffffffffu, p11) & c_lane_mask;
            if ((m00 | m10) && col0 < batch) {
                const uint32_t base = s_cnt[col0];
                const uint32_t n00 = __popc(m00);
                const uint32_t n10 = __popc(m10);
                if (p00) s_cand[col0][base + __popc(m00 & lower_lane_mask)] = k00;
                if (p10) s_cand[col0][base + n00 + __popc(m10 & lower_lane_mask)] = k10;
                if (g == 0u) {
                    const uint32_t nc = base + n00 + n10;
                    s_cnt[col0] = nc;
                    if (nc >= 112u) s_need_compact = 1u;
                }
            }
            if ((m01 | m11) && col1 < batch) {
                const uint32_t base = s_cnt[col1];
                const uint32_t n01 = __popc(m01);
                const uint32_t n11 = __popc(m11);
                if (p01) s_cand[col1][base + __popc(m01 & lower_lane_mask)] = k01;
                if (p11) s_cand[col1][base + n01 + __popc(m11 & lower_lane_mask)] = k11;
                if (g == 0u) {
                    const uint32_t nc = base + n01 + n11;
                    s_cnt[col1] = nc;
                    if (nc >= 112u) s_need_compact = 1u;
                }
            }
        }
        __syncthreads();

        if (s_need_compact) {
            for (uint32_t b = 0u; b < batch; ++b) {
                const uint32_t cnt = s_cnt[b];
                if (cnt > top_k) {
                    if (tid >= cnt) s_cand[b][tid] = 0ull;
                    __syncthreads();
                    bitonic_sort_128_desc_128t(s_cand[b], tid);
                    if (tid == 0u) {
                        s_cnt[b] = top_k;
                        s_thresh[b] = s_cand[b][top_k - 1u];
                    }
                    __syncthreads();
                }
            }
            if (tid == 0u) s_need_compact = 0u;
            __syncthreads();
        }
    };

    const uint32_t stride = gridDim.x * 16u;
    for (uint32_t idx_base = blockIdx.x * 16u; idx_base < n_surv; idx_base += stride) {
        if (warp == 0u) {
            bool keep = false;
            const uint32_t idx = idx_base + lane;
            if (lane < 16u && idx < n_surv) {
                const uint16_t* ubp = surv_ub_f16 + static_cast<size_t>(idx) * batch;
                for (uint32_t b = 0u; b < batch; ++b) {
                    const float uv = __half2float(__ushort_as_half(ubp[b]));
                    if (uv >= s_thr[b] || isnan(uv)) {
                        keep = true;
                        break;
                    }
                }
            }
            const uint32_t mask = __ballot_sync(0xffffffffu, keep);
            const uint32_t n_keep = __popc(mask);
            if (keep) {
                s_tmp[__popc(mask & ((1u << lane) - 1u))] = surv_ids[idx];
            }
            if (lane == 0u) {
                s_tmp_cnt = n_keep;
                if (n_keep > 0u) atomicAdd(n_true_surv_dev, n_keep);
            }
        }
        __syncthreads();

        const uint32_t tc = s_tmp_cnt;
        if (tc > 0u) {
            const uint32_t lc = s_live_cnt;
            if (lc + tc >= 16u) {
                const uint32_t need = 16u - lc;
                if (tid < need) s_live[lc + tid] = s_tmp[tid];
                __syncthreads();
                eval_live_tile(16u);
                const uint32_t rem = tc - need;
                if (tid < rem) s_live[tid] = s_tmp[need + tid];
                if (tid == 0u) s_live_cnt = rem;
                __syncthreads();
            } else {
                if (tid < tc) s_live[lc + tid] = s_tmp[tid];
                if (tid == 0u) s_live_cnt = lc + tc;
                __syncthreads();
            }
        }
    }

    if (s_live_cnt > 0u) {
        eval_live_tile(s_live_cnt);
    }

    for (uint32_t b = 0u; b < batch; ++b) {
        const uint32_t cnt = s_cnt[b];
        if (tid >= cnt) s_cand[b][tid] = 0ull;
        __syncthreads();
        bitonic_sort_128_desc_128t(s_cand[b], tid);
        if (tid < top_k) {
            cta_topk[(static_cast<size_t>(b) * gridDim.x + blockIdx.x) * top_k + tid] = s_cand[b][tid];
        }
        __syncthreads();
    }
}

}  // namespace

bool screened_lmhead_enabled() {
    const char* env = EXTENSA_ENV("EXTENSA_SCREENED_LMHEAD");
    if (env != nullptr && env[0] != '\0') {
        return std::atoi(env) != 0;
    }
    return true;
}

bool screened_lmhead_topk_enabled() {
    if (!screened_lmhead_enabled()) return false;
    const char* env = EXTENSA_ENV("EXTENSA_SCREENED_LMHEAD_TOPK");
    if (env != nullptr && env[0] != '\0') {
        return std::atoi(env) != 0;
    }
    return false;
}

bool q6_is_bitplane(const Q6Matrix& w) {
    uint32_t total_rows = 0u;
    return lookup_q6_bitplane(w, total_rows);
}

bool q6_is_bitplane_hi4(const Q6Matrix& w) {
    uint32_t total_rows = 0u;
    bool is_hi3 = false;
    const uint16_t* r_err = nullptr;
    return lookup_q6_bitplane_info(w, total_rows, is_hi3, r_err) && !is_hi3;
}

bool q6_is_bitplane_hi3(const Q6Matrix& w) {
    uint32_t total_rows = 0u;
    bool is_hi3 = false;
    const uint16_t* r_err = nullptr;
    return lookup_q6_bitplane_info(w, total_rows, is_hi3, r_err) && is_hi3;
}

void q6_unregister_bitplane(const void* blocks_ptr) {
    if (!blocks_ptr) return;
    std::lock_guard<std::mutex> lk(g_q6_bp_mu);
    for (auto it = g_q6_bp_entries.begin(); it != g_q6_bp_entries.end();) {
        if (it->blocks == blocks_ptr) {
            if (it->r_err_f16 != nullptr) {
                (void) cudaFree(it->r_err_f16);
                (void) cudaGetLastError();
            }
            it = g_q6_bp_entries.erase(it);
        } else {
            ++it;
        }
    }
}

void q6_clear_bitplane_registry() {
    std::lock_guard<std::mutex> lk(g_q6_bp_mu);
    for (auto& e : g_q6_bp_entries) {
        if (e.r_err_f16 != nullptr) {
            (void) cudaFree(e.r_err_f16);
            (void) cudaGetLastError();
            e.r_err_f16 = nullptr;
        }
    }
    g_q6_bp_entries.clear();
}

bool q6_repack_bitplane_inplace(const Q6Matrix& w, void* stream, std::string& err) {
    if (w.rows == 0u || w.cols == 0u || w.blocks == nullptr || w.bf16_ref != nullptr) return true;
    if ((w.cols & 1023u) != 0u) {
        err = "q6_repack_bitplane_inplace requires cols % 1024 == 0";
        return false;
    }
    if (detail::sm61_device()) return true;  // Keep Q6Block1024Pod intact for sm_61 kernels.
    {
        uint32_t existing_rows = 0u;
        if (lookup_q6_bitplane(w, existing_rows) && existing_rows == w.rows) {
            return true;  // Idempotent!
        }
    }

    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t nblk = w.cols >> 10;
    const uint32_t chunk_rows = (w.rows < 4096u) ? w.rows : 4096u;
    const bool use_hi3 = lmhead_r2_enabled();

    if (use_hi3) {
        const size_t lo3_total_bytes = static_cast<size_t>(w.rows) * nblk * sizeof(Q6Lo3Block1024Pod);
        const size_t hi3_chunk_bytes = static_cast<size_t>(chunk_rows) * nblk * sizeof(Q6Hi3ScreenBlock1024Pod);
        const size_t r_err_bytes = static_cast<size_t>(w.rows) * sizeof(uint16_t);

        void* tmp_lo3_raw = nullptr;
        void* tmp_hi3_raw = nullptr;
        uint16_t* r_err_dev = nullptr;
        if (cudaMalloc(&tmp_lo3_raw, lo3_total_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            return true;  // Graceful fallback on ultra-tight VRAM: stay standard Q6Block1024Pod.
        }
        if (cudaMalloc(&tmp_hi3_raw, hi3_chunk_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            (void) cudaFree(tmp_lo3_raw);
            return true;
        }
        if (cudaMalloc(reinterpret_cast<void**>(&r_err_dev), r_err_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            (void) cudaFree(tmp_hi3_raw);
            (void) cudaFree(tmp_lo3_raw);
            return true;
        }

        auto* src_all = reinterpret_cast<const Q6Block1024Pod*>(w.blocks);
        auto* dst_p0_all = reinterpret_cast<Q6Hi3ScreenBlock1024Pod*>(w.blocks);
        auto* tmp_hi3 = static_cast<Q6Hi3ScreenBlock1024Pod*>(tmp_hi3_raw);
        auto* tmp_lo3 = static_cast<Q6Lo3Block1024Pod*>(tmp_lo3_raw);

        cudaError_t ce = cudaSuccess;
        for (uint32_t r0 = 0u; r0 < w.rows; r0 += chunk_rows) {
            const uint32_t cur = ((w.rows - r0) < chunk_rows) ? (w.rows - r0) : chunk_rows;
            q6_repack_hi3_chunk_kernel<<<dim3(cur, nblk), 64u, 0, cs>>>(
                src_all + static_cast<size_t>(r0) * nblk,
                tmp_hi3,
                tmp_lo3 + static_cast<size_t>(r0) * nblk,
                cur,
                nblk);
            ce = cudaGetLastError();
            if (ce != cudaSuccess) break;
            // Write range [r0*416, (r0+cur)*416) is strictly < (r0+cur)*800, so unread source rows >= r0+cur are untouched!
            ce = cudaMemcpyAsync(dst_p0_all + static_cast<size_t>(r0) * nblk,
                                 tmp_hi3,
                                 static_cast<size_t>(cur) * nblk * sizeof(Q6Hi3ScreenBlock1024Pod),
                                 cudaMemcpyDeviceToDevice,
                                 cs);
            if (ce != cudaSuccess) break;
        }
        auto* dst_p1_all = reinterpret_cast<Q6Lo3Block1024Pod*>(
            w.blocks + static_cast<size_t>(w.rows) * nblk * sizeof(Q6Hi3ScreenBlock1024Pod));
        if (ce == cudaSuccess) {
            ce = cudaMemcpyAsync(dst_p1_all, tmp_lo3, lo3_total_bytes, cudaMemcpyDeviceToDevice, cs);
        }
        if (ce == cudaSuccess) {
            const dim3 rgrid((w.rows + 3u) / 4u);
            const dim3 rblk(32u, 4u);
            q6_hi3_compute_r_err_kernel<<<rgrid, rblk, 0, cs>>>(
                dst_p0_all, dst_p1_all, w.row_scales, r_err_dev, w.rows, w.cols);
            ce = cudaGetLastError();
        }
        if (ce == cudaSuccess) {
            ce = cudaStreamSynchronize(cs);
        }
        (void) cudaFree(tmp_hi3_raw);
        (void) cudaFree(tmp_lo3_raw);
        if (ce != cudaSuccess) {
            (void) cudaFree(r_err_dev);
            err = std::string("q6_repack_bitplane_inplace(hi3) failed: ") + cudaGetErrorString(ce);
            return false;
        }

        {
            std::lock_guard<std::mutex> lk(g_q6_bp_mu);
            bool updated = false;
            for (auto& e : g_q6_bp_entries) {
                if (e.blocks == static_cast<const void*>(w.blocks)) {
                    if (e.r_err_f16 != nullptr) {
                        (void) cudaFree(e.r_err_f16);
                        (void) cudaGetLastError();
                    }
                    e.total_rows = w.rows;
                    e.cols = w.cols;
                    e.is_hi3 = true;
                    e.r_err_f16 = r_err_dev;
                    updated = true;
                    break;
                }
            }
            if (!updated) {
                g_q6_bp_entries.push_back(Q6BitPlaneEntry{
                    static_cast<const void*>(w.blocks), w.rows, w.cols, true, r_err_dev});
            }
        }
        return true;
    }

    const size_t lo2_total_bytes = static_cast<size_t>(w.rows) * nblk * sizeof(Q6Lo2Block1024Pod);
    const size_t hi4_chunk_bytes = static_cast<size_t>(chunk_rows) * nblk * sizeof(Q6ScreenBlock1024Pod);

    void* tmp_lo2_raw = nullptr;
    void* tmp_hi4_raw = nullptr;
    if (cudaMalloc(&tmp_lo2_raw, lo2_total_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;  // Graceful fallback on ultra-tight VRAM: stay standard Q6Block1024Pod.
    }
    if (cudaMalloc(&tmp_hi4_raw, hi4_chunk_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        (void) cudaFree(tmp_lo2_raw);
        return true;
    }

    auto* src_all = reinterpret_cast<const Q6Block1024Pod*>(w.blocks);
    auto* dst_p0_all = reinterpret_cast<Q6ScreenBlock1024Pod*>(w.blocks);
    auto* tmp_hi4 = static_cast<Q6ScreenBlock1024Pod*>(tmp_hi4_raw);
    auto* tmp_lo2 = static_cast<Q6Lo2Block1024Pod*>(tmp_lo2_raw);

    cudaError_t ce = cudaSuccess;
    for (uint32_t r0 = 0u; r0 < w.rows; r0 += chunk_rows) {
        const uint32_t cur = ((w.rows - r0) < chunk_rows) ? (w.rows - r0) : chunk_rows;
        q6_repack_chunk_kernel<<<dim3(cur, nblk), 64u, 0, cs>>>(
            src_all + static_cast<size_t>(r0) * nblk,
            tmp_hi4,
            tmp_lo2 + static_cast<size_t>(r0) * nblk,
            cur,
            nblk);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) break;
        // Write range [r0*544, (r0+cur)*544) is strictly < (r0+cur)*800, so unread source rows >= r0+cur are untouched!
        ce = cudaMemcpyAsync(dst_p0_all + static_cast<size_t>(r0) * nblk,
                             tmp_hi4,
                             static_cast<size_t>(cur) * nblk * sizeof(Q6ScreenBlock1024Pod),
                             cudaMemcpyDeviceToDevice,
                             cs);
        if (ce != cudaSuccess) break;
    }
    if (ce == cudaSuccess) {
        auto* dst_p1_all = reinterpret_cast<Q6Lo2Block1024Pod*>(
            w.blocks + static_cast<size_t>(w.rows) * nblk * sizeof(Q6ScreenBlock1024Pod));
        ce = cudaMemcpyAsync(dst_p1_all, tmp_lo2, lo2_total_bytes, cudaMemcpyDeviceToDevice, cs);
    }
    if (ce == cudaSuccess) {
        ce = cudaStreamSynchronize(cs);
    }
    (void) cudaFree(tmp_hi4_raw);
    (void) cudaFree(tmp_lo2_raw);
    if (ce != cudaSuccess) {
        err = std::string("q6_repack_bitplane_inplace failed: ") + cudaGetErrorString(ce);
        return false;
    }

    {
        std::lock_guard<std::mutex> lk(g_q6_bp_mu);
        bool updated = false;
        for (auto& e : g_q6_bp_entries) {
            if (e.blocks == static_cast<const void*>(w.blocks)) {
                if (e.r_err_f16 != nullptr) {
                    (void) cudaFree(e.r_err_f16);
                    (void) cudaGetLastError();
                }
                e.total_rows = w.rows;
                e.cols = w.cols;
                e.is_hi3 = false;
                e.r_err_f16 = nullptr;
                updated = true;
                break;
            }
        }
        if (!updated) {
            g_q6_bp_entries.push_back(Q6BitPlaneEntry{
                static_cast<const void*>(w.blocks), w.rows, w.cols, false, nullptr});
        }
    }
    return true;
}

uint64_t gemv_q6_lmhead_screen_scratch_bytes(uint32_t rows, uint32_t cols, uint32_t max_batch, uint32_t max_top_k) {
    const uint32_t b = (max_batch > 8u) ? 8u : ((max_batch == 0u) ? 1u : max_batch);
    const uint32_t k = (max_top_k > 64u) ? 64u : ((max_top_k == 0u) ? 1u : max_top_k);
    const uint32_t max_tiles = (rows + 15u) / 16u;
    const uint32_t num_ctas = (max_tiles < 104u) ? ((max_tiles == 0u) ? 1u : max_tiles) : 104u;
    const uint32_t ngrp = cols >> 5;
    auto a256 = [](uint64_t n) { return (n + 255ull) & ~255ull; };

    uint64_t total = 0ull;
    total += a256(static_cast<uint64_t>(b) * cols * sizeof(uint16_t));           // x_f16
    total += a256(static_cast<uint64_t>(b) * ngrp * sizeof(float));              // x_gsum
    total += a256(static_cast<uint64_t>(b) * ngrp * sizeof(float));              // x_gabs
    total += a256(static_cast<uint64_t>(num_ctas) * b * k * sizeof(uint64_t));   // cta_cand / final cta_topk
    total += a256(static_cast<uint64_t>(num_ctas) * b * sizeof(uint64_t));       // cta_lb
    total += a256(static_cast<uint64_t>(b) * k * sizeof(int32_t));               // seed_ids
    total += a256(static_cast<uint64_t>(b) * k * sizeof(float));                 // seed_vals
    total += a256(8ull * sizeof(float));                                         // thr_f32
    total += a256(sizeof(uint32_t));                                             // n_union
    total += a256(static_cast<uint64_t>(b) * rows * sizeof(uint16_t));           // ub_f16
    total += a256(static_cast<uint64_t>(rows) * sizeof(int32_t));                // union_surv_ids
    return total;
}

bool gemv_q6_lmhead_screened_argmax_batch(const Q6Matrix& w,
                                          const float* x_dev,
                                          uint32_t batch,
                                          void* scratch_dev,
                                          int32_t* out_ids_dev,
                                          void* stream,
                                          std::string& err,
                                          uint32_t* out_survivors_dev) {
    if (batch == 0u || w.rows == 0u) return true;
    if ((w.cols & 1023u) != 0u || !scratch_dev || !out_ids_dev) {
        err = "gemv_q6_lmhead_screened_argmax_batch invalid args";
        return false;
    }
    uint32_t total_rows = 0u;
    bool is_hi3 = false;
    const uint16_t* r_err_f16 = nullptr;
    if (detail::sm61_device() || w.bf16_ref != nullptr || !lookup_q6_bitplane_info(w, total_rows, is_hi3, r_err_f16)) {
        for (uint32_t off = 0u; off < batch; off += 8u) {
            const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
            if (!gemv_q6_lmhead_argmax_batch(w, x_dev + static_cast<size_t>(off) * w.cols, b,
                                             scratch_dev, out_ids_dev + off, stream, err)) {
                return false;
            }
        }
        return true;
    }

    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t nblk = w.cols >> 10;
    const uint32_t max_tiles = (w.rows + 15u) / 16u;
    const uint32_t num_ctas = (max_tiles < 104u) ? max_tiles : 104u;
    auto a256 = [](uint64_t n) { return (n + 255ull) & ~255ull; };

    if (is_hi3 && r_err_f16 != nullptr) {
        const auto* p0_base = reinterpret_cast<const Q6Hi3ScreenBlock1024Pod*>(w.blocks);
        const auto* p1_base = reinterpret_cast<const Q6Lo3Block1024Pod*>(
            w.blocks + static_cast<size_t>(total_rows) * nblk * sizeof(Q6Hi3ScreenBlock1024Pod));
        for (uint32_t off = 0u; off < batch; off += 8u) {
            const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
            const float* xb = x_dev + static_cast<size_t>(off) * w.cols;
            int32_t* out_b = out_ids_dev + off;

            auto* base = static_cast<uint8_t*>(scratch_dev);
            uint64_t pos = 0ull;
            auto* x_f16 = reinterpret_cast<uint16_t*>(base + pos);
            pos += a256(static_cast<uint64_t>(b) * w.cols * sizeof(uint16_t));
            auto* x_l2 = reinterpret_cast<float*>(base + pos);
            pos += a256(8ull * sizeof(float));
            auto* d_global_lb_u32 = reinterpret_cast<uint32_t*>(base + pos);
            pos += a256(8ull * sizeof(uint32_t));
            auto* cta_cand = reinterpret_cast<uint64_t*>(base + pos);
            pos += a256(static_cast<uint64_t>(num_ctas) * b * sizeof(uint64_t));
            auto* thr_f32 = reinterpret_cast<float*>(base + pos);
            pos += a256(8ull * sizeof(float));
            auto* n_union = reinterpret_cast<uint32_t*>(base + pos);
            pos += a256(sizeof(uint32_t));
            auto* n_true_surv = reinterpret_cast<uint32_t*>(base + pos);
            pos += a256(sizeof(uint32_t));
            auto* surv_ub_f16 = reinterpret_cast<uint16_t*>(base + pos);
            pos += a256(static_cast<uint64_t>(b) * w.rows * sizeof(uint16_t));
            auto* union_surv_ids = reinterpret_cast<int32_t*>(base + pos);

            q6_screen_r2_prep_x_kernel<<<b, 128u, 0, cs>>>(xb, x_f16, x_l2, d_global_lb_u32, n_union, n_true_surv, w.cols);
            q6_screen_r2_pass1_argmax_kernel<<<num_ctas, 128u, 0, cs>>>(
                p0_base, w.row_scales, r_err_f16, x_f16, x_l2, d_global_lb_u32,
                union_surv_ids, surv_ub_f16, n_union, cta_cand, b, w.rows, w.cols);
            q6_screen_r2_eval_seeds_argmax_kernel<<<1u, 128u, 0, cs>>>(
                p0_base, p1_base, w.row_scales, x_f16, cta_cand, d_global_lb_u32, num_ctas, thr_f32, b, w.rows, w.cols);
            q6_screen_r2_rescore_argmax_kernel<<<num_ctas, 128u, 0, cs>>>(
                p0_base, p1_base, w.row_scales, x_f16, union_surv_ids, surv_ub_f16, n_union, thr_f32,
                n_true_surv, cta_cand, b, w.rows, w.cols);
            gemv_q6_lmhead_argmax_finalize_kernel<<<b, 256u, 0, cs>>>(cta_cand, num_ctas, out_b);
            if (out_survivors_dev != nullptr && off == 0u) {
                const cudaError_t mc = cudaMemcpyAsync(out_survivors_dev, n_true_surv, sizeof(uint32_t), cudaMemcpyDeviceToDevice, cs);
                if (mc != cudaSuccess) {
                    err = std::string("gemv_q6_lmhead_screened_argmax_batch(r2) surv copy: ") + cudaGetErrorString(mc);
                    return false;
                }
            }
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) {
                err = std::string("gemv_q6_lmhead_screened_argmax_batch(r2) launch: ") + cudaGetErrorString(e);
                return false;
            }
        }
        return true;
    }

    const uint32_t ngrp = w.cols >> 5;
    const auto* p0_base = reinterpret_cast<const Q6ScreenBlock1024Pod*>(w.blocks);
    const auto* p1_base = reinterpret_cast<const Q6Lo2Block1024Pod*>(
        w.blocks + static_cast<size_t>(total_rows) * nblk * sizeof(Q6ScreenBlock1024Pod));
    const bool use_lo2_inc = lmhead_lo2_inc_enabled();
    const bool use_sh = stream_hints_enabled();
    const bool use_pdl_v2 = pdl_v2_enabled();
    const uint32_t compact_ctas = ((w.rows + 255u) / 256u < 520u) ? ((w.rows + 255u) / 256u) : 520u;

    for (uint32_t off = 0u; off < batch; off += 8u) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * w.cols;
        int32_t* out_b = out_ids_dev + off;

        auto* base = static_cast<uint8_t*>(scratch_dev);
        uint64_t pos = 0ull;
        auto* x_f16 = reinterpret_cast<uint16_t*>(base + pos);
        pos += a256(static_cast<uint64_t>(b) * w.cols * sizeof(uint16_t));
        auto* x_gsum = reinterpret_cast<float*>(base + pos);
        pos += a256(static_cast<uint64_t>(b) * ngrp * sizeof(float));
        auto* x_gabs = reinterpret_cast<float*>(base + pos);
        pos += a256(static_cast<uint64_t>(b) * ngrp * sizeof(float));
        auto* cta_cand = reinterpret_cast<uint64_t*>(base + pos);
        pos += a256(static_cast<uint64_t>(num_ctas) * b * sizeof(uint64_t));
        auto* cta_lb = reinterpret_cast<uint64_t*>(base + pos);
        const uint64_t cta_lb_bytes = a256(static_cast<uint64_t>(num_ctas) * b * sizeof(uint64_t));
        pos += cta_lb_bytes;
        auto* seed_ids = reinterpret_cast<int32_t*>(base + pos);
        pos += a256(static_cast<uint64_t>(b) * sizeof(int32_t));
        auto* thr_f32 = reinterpret_cast<float*>(base + pos);
        pos += a256(8ull * sizeof(float));
        auto* n_union = reinterpret_cast<uint32_t*>(base + pos);
        pos += a256(sizeof(uint32_t));
        auto* ub_f16 = reinterpret_cast<uint16_t*>(base + pos);
        const uint64_t ub_buf_bytes = a256(static_cast<uint64_t>(b) * w.rows * sizeof(uint16_t));
        pos += ub_buf_bytes;
        auto* union_surv_ids = reinterpret_cast<int32_t*>(base + pos);

        if (use_lo2_inc) {
            auto* d_global_lb_u32 = reinterpret_cast<uint32_t*>(cta_lb);
            auto* seed_keys = reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(cta_lb) + 64ull);
            auto* n_true_surv = n_union + 1u;
            const uint32_t max_inc_surv = (ub_buf_bytes > 512ull)
                ? static_cast<uint32_t>((ub_buf_bytes - 256ull) / (static_cast<uint64_t>(b) * 6ull))
                : 0u;
            auto* surv_cv_f32 = reinterpret_cast<float*>(ub_f16);
            auto* surv_ub_f16 = reinterpret_cast<uint16_t*>(
                reinterpret_cast<uint8_t*>(ub_f16) + a256(static_cast<uint64_t>(max_inc_surv) * b * sizeof(float)));

            auto launch_lo2inc_arg = [&](auto sh_tag, auto pdl_tag) -> bool {
                constexpr bool SH = decltype(sh_tag)::value;
                constexpr bool PDL = decltype(pdl_tag)::value;
                if (PDL) {
                    if (!::extensa::pdl_launch("q6_screen_lo2inc_prep_x", err, q6_screen_lo2inc_prep_x_kernel,
                                               dim3(b), dim3(128u), 0, cs,
                                               xb, x_f16, x_gsum, x_gabs, d_global_lb_u32, n_union, n_true_surv, w.cols)) return false;
                    if (!::extensa::pdl_launch("q6_screen_lo2inc_pass1_argmax", err, q6_screen_lo2inc_pass1_kernel<false, SH, true, false>,
                                               dim3(num_ctas), dim3(128u), 0, cs,
                                               p0_base, w.row_scales, x_f16, x_gsum, x_gabs, d_global_lb_u32,
                                               union_surv_ids, surv_cv_f32, surv_ub_f16, n_union, cta_cand,
                                               max_inc_surv, 0u, b, 1u, w.rows, w.cols)) return false;
                    if (!::extensa::pdl_launch("q6_screen_lo2inc_eval_seeds_argmax", err, q6_screen_lo2inc_eval_seeds_argmax_kernel,
                                               dim3(1u), dim3(128u), 0, cs,
                                               p0_base, p1_base, w.row_scales, x_f16, cta_cand, d_global_lb_u32,
                                               num_ctas, thr_f32, seed_keys, b, w.rows, w.cols)) return false;
                    if (!::extensa::pdl_launch("q6_screen_lo2inc_rescore_argmax", err, q6_screen_lo2inc_rescore_kernel<false, SH, true>,
                                               dim3(num_ctas), dim3(128u), 0, cs,
                                               p0_base, p1_base, w.row_scales, x_f16, union_surv_ids, surv_cv_f32, surv_ub_f16,
                                               n_union, thr_f32, seed_keys, n_true_surv, cta_cand,
                                               max_inc_surv, b, 1u, w.rows, w.cols)) return false;
                    if (!::extensa::pdl_launch("gemv_q6_lmhead_argmax_finalize", err, gemv_q6_lmhead_argmax_finalize_kernel,
                                               dim3(b), dim3(256u), 0, cs, cta_cand, num_ctas, out_b)) return false;
                } else {
                    q6_screen_lo2inc_prep_x_kernel<<<b, 128u, 0, cs>>>(
                        xb, x_f16, x_gsum, x_gabs, d_global_lb_u32, n_union, n_true_surv, w.cols);
                    q6_screen_lo2inc_pass1_kernel<false, SH, false, false><<<num_ctas, 128u, 0, cs>>>(
                        p0_base, w.row_scales, x_f16, x_gsum, x_gabs, d_global_lb_u32,
                        union_surv_ids, surv_cv_f32, surv_ub_f16, n_union, cta_cand,
                        max_inc_surv, 0u, b, 1u, w.rows, w.cols);
                    q6_screen_lo2inc_eval_seeds_argmax_kernel<<<1u, 128u, 0, cs>>>(
                        p0_base, p1_base, w.row_scales, x_f16, cta_cand, d_global_lb_u32,
                        num_ctas, thr_f32, seed_keys, b, w.rows, w.cols);
                    q6_screen_lo2inc_rescore_kernel<false, SH, false><<<num_ctas, 128u, 0, cs>>>(
                        p0_base, p1_base, w.row_scales, x_f16, union_surv_ids, surv_cv_f32, surv_ub_f16,
                        n_union, thr_f32, seed_keys, n_true_surv, cta_cand,
                        max_inc_surv, b, 1u, w.rows, w.cols);
                    gemv_q6_lmhead_argmax_finalize_kernel<<<b, 256u, 0, cs>>>(cta_cand, num_ctas, out_b);
                    const cudaError_t e = cudaGetLastError();
                    if (e != cudaSuccess) {
                        err = std::string("gemv_q6_lmhead_screened_argmax_batch(lo2inc) launch: ") + cudaGetErrorString(e);
                        return false;
                    }
                }
                return true;
            };
            bool ok = false;
            if (use_sh && use_pdl_v2) ok = launch_lo2inc_arg(std::true_type{}, std::true_type{});
            else if (use_sh)          ok = launch_lo2inc_arg(std::true_type{}, std::false_type{});
            else if (use_pdl_v2)      ok = launch_lo2inc_arg(std::false_type{}, std::true_type{});
            else                      ok = launch_lo2inc_arg(std::false_type{}, std::false_type{});
            if (!ok) return false;
            if (out_survivors_dev != nullptr && off == 0u) {
                const cudaError_t mc = cudaMemcpyAsync(out_survivors_dev, n_true_surv, sizeof(uint32_t), cudaMemcpyDeviceToDevice, cs);
                if (mc != cudaSuccess) {
                    err = std::string("gemv_q6_lmhead_screened_argmax_batch(lo2inc) surv copy: ") + cudaGetErrorString(mc);
                    return false;
                }
            }
            continue;
        }

        q6_screen_prep_x_kernel<<<b, 128u, 0, cs>>>(xb, x_f16, x_gsum, x_gabs, n_union, w.cols);
        q6_screen_pass1_argmax_kernel<<<num_ctas, 128u, 0, cs>>>(
            p0_base, w.row_scales, x_f16, x_gsum, x_gabs, ub_f16, cta_cand, cta_lb, b, w.rows, w.cols);
        q6_screen_argmax_seed_merge_kernel<<<b, 256u, 0, cs>>>(cta_cand, cta_lb, num_ctas, seed_ids, thr_f32);
        q6_screen_eval_seeds_argmax_kernel<<<1u, 128u, 0, cs>>>(
            p0_base, p1_base, w.row_scales, x_f16, seed_ids, thr_f32, b, w.rows, w.cols);
        q6_screen_compact_survivors_kernel<<<compact_ctas, 256u, 0, cs>>>(
            ub_f16, thr_f32, union_surv_ids, n_union, b, w.rows);
        q6_screen_rescore_argmax_kernel<<<num_ctas, 128u, 0, cs>>>(
            p0_base, p1_base, w.row_scales, x_f16, union_surv_ids, n_union, cta_cand, b, w.rows, w.cols);
        gemv_q6_lmhead_argmax_finalize_kernel<<<b, 256u, 0, cs>>>(cta_cand, num_ctas, out_b);
        if (out_survivors_dev != nullptr && off == 0u) {
            const cudaError_t mc = cudaMemcpyAsync(out_survivors_dev, n_union, sizeof(uint32_t), cudaMemcpyDeviceToDevice, cs);
            if (mc != cudaSuccess) {
                err = std::string("gemv_q6_lmhead_screened_argmax_batch surv copy: ") + cudaGetErrorString(mc);
                return false;
            }
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("gemv_q6_lmhead_screened_argmax_batch launch: ") + cudaGetErrorString(e);
            return false;
        }
    }
    return true;
}

bool gemv_q6_lmhead_screened_topk_batch(const Q6Matrix& w,
                                        const float* x_dev,
                                        uint32_t batch,
                                        uint32_t top_k,
                                        void* scratch_dev,
                                        int32_t* out_ids_dev,
                                        float* out_vals_dev,
                                        void* stream,
                                        std::string& err,
                                        uint32_t* out_survivors_dev) {
    if (batch == 0u || w.rows == 0u) return true;
    if (top_k == 0u || top_k > 64u || (w.cols & 1023u) != 0u || !scratch_dev || !out_ids_dev || !out_vals_dev) {
        err = "gemv_q6_lmhead_screened_topk_batch invalid args";
        return false;
    }
    uint32_t total_rows = 0u;
    bool is_hi3 = false;
    const uint16_t* r_err_f16 = nullptr;
    if (detail::sm61_device() || w.bf16_ref != nullptr || !lookup_q6_bitplane_info(w, total_rows, is_hi3, r_err_f16)) {
        for (uint32_t off = 0u; off < batch; off += 8u) {
            const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
            if (!gemv_q6_lmhead_topk_batch(w, x_dev + static_cast<size_t>(off) * w.cols, b, top_k,
                                           scratch_dev,
                                           out_ids_dev + static_cast<size_t>(off) * top_k,
                                           out_vals_dev + static_cast<size_t>(off) * top_k,
                                           stream, err)) {
                return false;
            }
        }
        return true;
    }

    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t nblk = w.cols >> 10;
    const uint32_t max_tiles = (w.rows + 15u) / 16u;
    const uint32_t num_ctas = (max_tiles < 104u) ? max_tiles : 104u;
    const uint32_t seed_tiles = (top_k + 15u) / 16u;
    auto a256 = [](uint64_t n) { return (n + 255ull) & ~255ull; };

    if (is_hi3 && r_err_f16 != nullptr) {
        const auto* p0_base = reinterpret_cast<const Q6Hi3ScreenBlock1024Pod*>(w.blocks);
        const auto* p1_base = reinterpret_cast<const Q6Lo3Block1024Pod*>(
            w.blocks + static_cast<size_t>(total_rows) * nblk * sizeof(Q6Hi3ScreenBlock1024Pod));
        for (uint32_t off = 0u; off < batch; off += 8u) {
            const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
            const float* xb = x_dev + static_cast<size_t>(off) * w.cols;
            int32_t* ids_b = out_ids_dev + static_cast<size_t>(off) * top_k;
            float* vals_b = out_vals_dev + static_cast<size_t>(off) * top_k;

            auto* base = static_cast<uint8_t*>(scratch_dev);
            uint64_t pos = 0ull;
            auto* x_f16 = reinterpret_cast<uint16_t*>(base + pos);
            pos += a256(static_cast<uint64_t>(b) * w.cols * sizeof(uint16_t));
            auto* x_l2 = reinterpret_cast<float*>(base + pos);
            pos += a256(8ull * sizeof(float));
            auto* d_global_lb_u32 = reinterpret_cast<uint32_t*>(base + pos);
            pos += a256(8ull * sizeof(uint32_t));
            auto* cta_cand = reinterpret_cast<uint64_t*>(base + pos);
            pos += a256(static_cast<uint64_t>(num_ctas) * b * top_k * sizeof(uint64_t));
            auto* seed_ids = reinterpret_cast<int32_t*>(base + pos);
            pos += a256(static_cast<uint64_t>(b) * top_k * sizeof(int32_t));
            auto* seed_vals = reinterpret_cast<float*>(base + pos);
            pos += a256(static_cast<uint64_t>(b) * top_k * sizeof(float));
            auto* thr_f32 = reinterpret_cast<float*>(base + pos);
            pos += a256(8ull * sizeof(float));
            auto* n_union = reinterpret_cast<uint32_t*>(base + pos);
            pos += a256(sizeof(uint32_t));
            auto* n_true_surv = reinterpret_cast<uint32_t*>(base + pos);
            pos += a256(sizeof(uint32_t));
            auto* surv_ub_f16 = reinterpret_cast<uint16_t*>(base + pos);
            pos += a256(static_cast<uint64_t>(b) * w.rows * sizeof(uint16_t));
            auto* union_surv_ids = reinterpret_cast<int32_t*>(base + pos);

            q6_screen_r2_prep_x_kernel<<<b, 128u, 0, cs>>>(xb, x_f16, x_l2, d_global_lb_u32, n_union, n_true_surv, w.cols);
            q6_screen_r2_pass1_topk_kernel<<<num_ctas, 128u, 0, cs>>>(
                p0_base, w.row_scales, r_err_f16, x_f16, x_l2, d_global_lb_u32,
                union_surv_ids, surv_ub_f16, n_union, cta_cand, b, top_k, w.rows, w.cols);
            gemv_q6_lmhead_topk_finalize_kernel<<<b, 256u, 0, cs>>>(cta_cand, num_ctas, top_k, seed_ids, seed_vals);
            q6_screen_r2_eval_seeds_topk_kernel<<<dim3(seed_tiles, b), 128u, 0, cs>>>(
                p0_base, p1_base, w.row_scales, x_f16, seed_ids, seed_vals, top_k, w.rows, w.cols);
            q6_screen_topk_min_thr_kernel<<<b, 64u, 0, cs>>>(seed_ids, seed_vals, thr_f32, top_k, w.rows);
            q6_screen_r2_rescore_topk_kernel<<<num_ctas, 128u, 0, cs>>>(
                p0_base, p1_base, w.row_scales, x_f16, union_surv_ids, surv_ub_f16, n_union, thr_f32,
                n_true_surv, cta_cand, b, top_k, w.rows, w.cols);
            gemv_q6_lmhead_topk_finalize_kernel<<<b, 256u, 0, cs>>>(cta_cand, num_ctas, top_k, ids_b, vals_b);
            if (out_survivors_dev != nullptr && off == 0u) {
                const cudaError_t mc = cudaMemcpyAsync(out_survivors_dev, n_true_surv, sizeof(uint32_t), cudaMemcpyDeviceToDevice, cs);
                if (mc != cudaSuccess) {
                    err = std::string("gemv_q6_lmhead_screened_topk_batch(r2) surv copy: ") + cudaGetErrorString(mc);
                    return false;
                }
            }
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) {
                err = std::string("gemv_q6_lmhead_screened_topk_batch(r2) launch: ") + cudaGetErrorString(e);
                return false;
            }
        }
        return true;
    }

    const uint32_t ngrp = w.cols >> 5;
    const auto* p0_base = reinterpret_cast<const Q6ScreenBlock1024Pod*>(w.blocks);
    const auto* p1_base = reinterpret_cast<const Q6Lo2Block1024Pod*>(
        w.blocks + static_cast<size_t>(total_rows) * nblk * sizeof(Q6ScreenBlock1024Pod));
    const bool use_lo2_inc = lmhead_lo2_inc_enabled();
    const bool use_sh = stream_hints_enabled();
    const bool use_pdl_v2 = pdl_v2_enabled();
    const uint32_t compact_ctas = ((w.rows + 255u) / 256u < 520u) ? ((w.rows + 255u) / 256u) : 520u;

    for (uint32_t off = 0u; off < batch; off += 8u) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * w.cols;
        int32_t* ids_b = out_ids_dev + static_cast<size_t>(off) * top_k;
        float* vals_b = out_vals_dev + static_cast<size_t>(off) * top_k;

        auto* base = static_cast<uint8_t*>(scratch_dev);
        uint64_t pos = 0ull;
        auto* x_f16 = reinterpret_cast<uint16_t*>(base + pos);
        pos += a256(static_cast<uint64_t>(b) * w.cols * sizeof(uint16_t));
        auto* x_gsum = reinterpret_cast<float*>(base + pos);
        pos += a256(static_cast<uint64_t>(b) * ngrp * sizeof(float));
        auto* x_gabs = reinterpret_cast<float*>(base + pos);
        pos += a256(static_cast<uint64_t>(b) * ngrp * sizeof(float));
        auto* cta_cand = reinterpret_cast<uint64_t*>(base + pos);
        pos += a256(static_cast<uint64_t>(num_ctas) * b * top_k * sizeof(uint64_t));
        auto* cta_lb_buf = base + pos;
        pos += a256(static_cast<uint64_t>(num_ctas) * b * sizeof(uint64_t));
        auto* seed_ids = reinterpret_cast<int32_t*>(base + pos);
        pos += a256(static_cast<uint64_t>(b) * top_k * sizeof(int32_t));
        auto* seed_vals = reinterpret_cast<float*>(base + pos);
        pos += a256(static_cast<uint64_t>(b) * top_k * sizeof(float));
        auto* thr_f32 = reinterpret_cast<float*>(base + pos);
        pos += a256(8ull * sizeof(float));
        auto* n_union = reinterpret_cast<uint32_t*>(base + pos);
        pos += a256(sizeof(uint32_t));
        auto* ub_f16 = reinterpret_cast<uint16_t*>(base + pos);
        const uint64_t ub_buf_bytes = a256(static_cast<uint64_t>(b) * w.rows * sizeof(uint16_t));
        pos += ub_buf_bytes;
        auto* union_surv_ids = reinterpret_cast<int32_t*>(base + pos);

        if (use_lo2_inc) {
            auto* d_global_lb_u32 = reinterpret_cast<uint32_t*>(cta_lb_buf);
            const bool do_warmup = (w.rows >= 32768u && top_k > 1u);
            const uint32_t warmup_rows = do_warmup ? 2048u : 0u;
            const uint32_t warmup_ctas = 32u;
            uint64_t* warmup_keys = do_warmup ? reinterpret_cast<uint64_t*>(cta_lb_buf + 256ull) : nullptr;
            auto* n_true_surv = n_union + 1u;
            const uint32_t max_inc_surv = (ub_buf_bytes > 512ull)
                ? static_cast<uint32_t>((ub_buf_bytes - 256ull) / (static_cast<uint64_t>(b) * 6ull))
                : 0u;
            auto* surv_cv_f32 = reinterpret_cast<float*>(ub_f16);
            auto* surv_ub_f16 = reinterpret_cast<uint16_t*>(
                reinterpret_cast<uint8_t*>(ub_f16) + a256(static_cast<uint64_t>(max_inc_surv) * b * sizeof(float)));

            auto launch_lo2inc_tk = [&](auto sh_tag, auto pdl_tag) -> bool {
                constexpr bool SH = decltype(sh_tag)::value;
                constexpr bool PDL = decltype(pdl_tag)::value;
                if (PDL) {
                    if (!::extensa::pdl_launch("q6_screen_lo2inc_prep_x", err, q6_screen_lo2inc_prep_x_kernel,
                                               dim3(b), dim3(128u), 0, cs,
                                               xb, x_f16, x_gsum, x_gabs, d_global_lb_u32, n_union, n_true_surv, w.cols)) return false;
                    if (do_warmup) {
                        if (!::extensa::pdl_launch("q6_screen_lo2inc_warmup_topk", err, q6_screen_lo2inc_warmup_topk_kernel<SH, true>,
                                                   dim3(warmup_ctas), dim3(128u), 0, cs,
                                                   p0_base, p1_base, w.row_scales, x_f16, cta_cand,
                                                   b, top_k, warmup_rows, w.cols)) return false;
                        if (!::extensa::pdl_launch("q6_screen_lo2inc_warmup_finalize", err, q6_screen_lo2inc_warmup_finalize_kernel,
                                                   dim3(b), dim3(256u), 0, cs,
                                                   cta_cand, warmup_ctas, top_k, warmup_keys, d_global_lb_u32)) return false;
                    }
                    if (do_warmup) {
                        if (!::extensa::pdl_launch("q6_screen_lo2inc_pass1_topk", err, q6_screen_lo2inc_pass1_kernel<true, SH, true, false>,
                                                   dim3(num_ctas), dim3(128u), 0, cs,
                                                   p0_base, w.row_scales, x_f16, x_gsum, x_gabs, d_global_lb_u32,
                                                   union_surv_ids, surv_cv_f32, surv_ub_f16, n_union, cta_cand,
                                                   max_inc_surv, warmup_rows, b, top_k, w.rows, w.cols)) return false;
                    } else {
                        if (!::extensa::pdl_launch("q6_screen_lo2inc_pass1_topk", err, q6_screen_lo2inc_pass1_kernel<true, SH, true, true>,
                                                   dim3(num_ctas), dim3(128u), 0, cs,
                                                   p0_base, w.row_scales, x_f16, x_gsum, x_gabs, d_global_lb_u32,
                                                   union_surv_ids, surv_cv_f32, surv_ub_f16, n_union, cta_cand,
                                                   max_inc_surv, warmup_rows, b, top_k, w.rows, w.cols)) return false;
                    }
                    if (!::extensa::pdl_launch("gemv_q6_lmhead_topk_finalize_seeds", err, gemv_q6_lmhead_topk_finalize_kernel,
                                               dim3(b), dim3(256u), 0, cs,
                                               cta_cand, num_ctas, top_k, seed_ids, seed_vals)) return false;
                    if (!::extensa::pdl_launch("q6_screen_eval_seeds_topk", err, q6_screen_eval_seeds_topk_kernel,
                                               dim3(seed_tiles, b), dim3(128u), 0, cs,
                                               p0_base, p1_base, w.row_scales, x_f16, seed_ids, seed_vals, top_k, w.rows, w.cols)) return false;
                    if (!::extensa::pdl_launch("q6_screen_lo2inc_topk_thr", err, q6_screen_lo2inc_topk_thr_kernel,
                                               dim3(b), dim3(64u), 0, cs,
                                               seed_ids, seed_vals, d_global_lb_u32, thr_f32, top_k, w.rows)) return false;
                    if (!::extensa::pdl_launch("q6_screen_lo2inc_rescore_topk", err, q6_screen_lo2inc_rescore_kernel<true, SH, true>,
                                               dim3(num_ctas), dim3(128u), 0, cs,
                                               p0_base, p1_base, w.row_scales, x_f16, union_surv_ids, surv_cv_f32, surv_ub_f16,
                                               n_union, thr_f32, warmup_keys, n_true_surv, cta_cand,
                                               max_inc_surv, b, top_k, w.rows, w.cols)) return false;
                    if (!::extensa::pdl_launch("gemv_q6_lmhead_topk_finalize", err, gemv_q6_lmhead_topk_finalize_kernel,
                                               dim3(b), dim3(256u), 0, cs,
                                               cta_cand, num_ctas, top_k, ids_b, vals_b)) return false;
                } else {
                    q6_screen_lo2inc_prep_x_kernel<<<b, 128u, 0, cs>>>(
                        xb, x_f16, x_gsum, x_gabs, d_global_lb_u32, n_union, n_true_surv, w.cols);
                    if (do_warmup) {
                        q6_screen_lo2inc_warmup_topk_kernel<SH, false><<<warmup_ctas, 128u, 0, cs>>>(
                            p0_base, p1_base, w.row_scales, x_f16, cta_cand, b, top_k, warmup_rows, w.cols);
                        q6_screen_lo2inc_warmup_finalize_kernel<<<b, 256u, 0, cs>>>(
                            cta_cand, warmup_ctas, top_k, warmup_keys, d_global_lb_u32);
                    }
                    if (do_warmup) {
                        q6_screen_lo2inc_pass1_kernel<true, SH, false, false><<<num_ctas, 128u, 0, cs>>>(
                            p0_base, w.row_scales, x_f16, x_gsum, x_gabs, d_global_lb_u32,
                            union_surv_ids, surv_cv_f32, surv_ub_f16, n_union, cta_cand,
                            max_inc_surv, warmup_rows, b, top_k, w.rows, w.cols);
                    } else {
                        q6_screen_lo2inc_pass1_kernel<true, SH, false, true><<<num_ctas, 128u, 0, cs>>>(
                            p0_base, w.row_scales, x_f16, x_gsum, x_gabs, d_global_lb_u32,
                            union_surv_ids, surv_cv_f32, surv_ub_f16, n_union, cta_cand,
                            max_inc_surv, warmup_rows, b, top_k, w.rows, w.cols);
                    }
                    gemv_q6_lmhead_topk_finalize_kernel<<<b, 256u, 0, cs>>>(cta_cand, num_ctas, top_k, seed_ids, seed_vals);
                    q6_screen_eval_seeds_topk_kernel<<<dim3(seed_tiles, b), 128u, 0, cs>>>(
                        p0_base, p1_base, w.row_scales, x_f16, seed_ids, seed_vals, top_k, w.rows, w.cols);
                    q6_screen_lo2inc_topk_thr_kernel<<<b, 64u, 0, cs>>>(
                        seed_ids, seed_vals, d_global_lb_u32, thr_f32, top_k, w.rows);
                    q6_screen_lo2inc_rescore_kernel<true, SH, false><<<num_ctas, 128u, 0, cs>>>(
                        p0_base, p1_base, w.row_scales, x_f16, union_surv_ids, surv_cv_f32, surv_ub_f16,
                        n_union, thr_f32, warmup_keys, n_true_surv, cta_cand,
                        max_inc_surv, b, top_k, w.rows, w.cols);
                    gemv_q6_lmhead_topk_finalize_kernel<<<b, 256u, 0, cs>>>(cta_cand, num_ctas, top_k, ids_b, vals_b);
                    const cudaError_t e = cudaGetLastError();
                    if (e != cudaSuccess) {
                        err = std::string("gemv_q6_lmhead_screened_topk_batch(lo2inc) launch: ") + cudaGetErrorString(e);
                        return false;
                    }
                }
                return true;
            };
            bool ok = false;
            if (use_sh && use_pdl_v2) ok = launch_lo2inc_tk(std::true_type{}, std::true_type{});
            else if (use_sh)          ok = launch_lo2inc_tk(std::true_type{}, std::false_type{});
            else if (use_pdl_v2)      ok = launch_lo2inc_tk(std::false_type{}, std::true_type{});
            else                      ok = launch_lo2inc_tk(std::false_type{}, std::false_type{});
            if (!ok) return false;
            if (out_survivors_dev != nullptr && off == 0u) {
                const cudaError_t mc = cudaMemcpyAsync(out_survivors_dev, n_true_surv, sizeof(uint32_t), cudaMemcpyDeviceToDevice, cs);
                if (mc != cudaSuccess) {
                    err = std::string("gemv_q6_lmhead_screened_topk_batch(lo2inc) surv copy: ") + cudaGetErrorString(mc);
                    return false;
                }
            }
            continue;
        }

        q6_screen_prep_x_kernel<<<b, 128u, 0, cs>>>(xb, x_f16, x_gsum, x_gabs, n_union, w.cols);
        q6_screen_pass1_topk_kernel<<<num_ctas, 128u, 0, cs>>>(
            p0_base, w.row_scales, x_f16, x_gsum, x_gabs, ub_f16, cta_cand, b, top_k, w.rows, w.cols);
        gemv_q6_lmhead_topk_finalize_kernel<<<b, 256u, 0, cs>>>(cta_cand, num_ctas, top_k, seed_ids, seed_vals);
        q6_screen_eval_seeds_topk_kernel<<<dim3(seed_tiles, b), 128u, 0, cs>>>(
            p0_base, p1_base, w.row_scales, x_f16, seed_ids, seed_vals, top_k, w.rows, w.cols);
        q6_screen_topk_min_thr_kernel<<<b, 64u, 0, cs>>>(seed_ids, seed_vals, thr_f32, top_k, w.rows);
        q6_screen_compact_survivors_kernel<<<compact_ctas, 256u, 0, cs>>>(
            ub_f16, thr_f32, union_surv_ids, n_union, b, w.rows);
        q6_screen_rescore_topk_kernel<<<num_ctas, 128u, 0, cs>>>(
            p0_base, p1_base, w.row_scales, x_f16, union_surv_ids, n_union, cta_cand, b, top_k, w.rows, w.cols);
        gemv_q6_lmhead_topk_finalize_kernel<<<b, 256u, 0, cs>>>(cta_cand, num_ctas, top_k, ids_b, vals_b);
        if (out_survivors_dev != nullptr && off == 0u) {
            const cudaError_t mc = cudaMemcpyAsync(out_survivors_dev, n_union, sizeof(uint32_t), cudaMemcpyDeviceToDevice, cs);
            if (mc != cudaSuccess) {
                err = std::string("gemv_q6_lmhead_screened_topk_batch surv copy: ") + cudaGetErrorString(mc);
                return false;
            }
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("gemv_q6_lmhead_screened_topk_batch launch: ") + cudaGetErrorString(e);
            return false;
        }
    }
    return true;
}

bool gemv_q6(const Q6Matrix& w, const float* x_dev, float* y_dev, void* stream, std::string& err) {
    if (w.bf16_ref != nullptr) {
        return gemv_bf16(w.bf16_ref, x_dev, y_dev, w.rows, w.cols, stream, err);
    }
    if (w.is_nvfp4()) {
        return gemv_nvfp4(w.as_nvfp4(), x_dev, y_dev, stream, err);
    }
    if ((w.cols & 1023u) != 0) {
        err = "gemv_q6 requires cols % 1024 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const dim3 block(32u, 4u);
    const dim3 grid((w.rows + 3u) / 4u);
    uint32_t total_rows = 0u;
    bool is_hi3 = false;
    const uint16_t* r_err = nullptr;
    if (lookup_q6_bitplane_info(w, total_rows, is_hi3, r_err)) {
        const uint32_t nblk = w.cols >> 10;
        if (is_hi3) {
            const auto* p0 = reinterpret_cast<const Q6Hi3ScreenBlock1024Pod*>(w.blocks);
            const auto* p1 = reinterpret_cast<const Q6Lo3Block1024Pod*>(
                w.blocks + static_cast<size_t>(total_rows) * nblk * sizeof(Q6Hi3ScreenBlock1024Pod));
            gemv_q6_hi3_warp_kernel<<<grid, block, 0, cs>>>(p0, p1, w.row_scales, x_dev, y_dev, w.rows, w.cols);
        } else {
            const auto* p0 = reinterpret_cast<const Q6ScreenBlock1024Pod*>(w.blocks);
            const auto* p1 = reinterpret_cast<const Q6Lo2Block1024Pod*>(
                w.blocks + static_cast<size_t>(total_rows) * nblk * sizeof(Q6ScreenBlock1024Pod));
            gemv_q6_bp_warp_kernel<<<grid, block, 0, cs>>>(p0, p1, w.row_scales, x_dev, y_dev, w.rows, w.cols);
        }
    } else {
        gemv_q6_warp_kernel<<<grid, block, 0, cs>>>(
            w.blocks, w.row_scales, x_dev, y_dev, w.rows, w.cols);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_q6 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool gemv_q6_batch(const Q6Matrix& w,
                   const float* x_dev,
                   float* y_dev,
                   uint32_t batch,
                   void* stream,
                   std::string& err,
                   const uint16_t* x_f16_dev) {
    if (batch == 0) return true;
    if (w.bf16_ref != nullptr) {
        return gemv_bf16_batch(w.bf16_ref, x_dev, y_dev, batch, w.rows, w.cols, stream, err);
    }
    if (w.is_nvfp4()) {
        return gemv_nvfp4_batch(w.as_nvfp4(), x_dev, y_dev, batch, stream, err);
    }
    if (batch == 1) return gemv_q6(w, x_dev, y_dev, stream, err);
    if ((w.cols & 1023u) != 0) {
        err = "gemv_q6_batch requires cols % 1024 == 0";
        return false;
    }
    if (detail::sm61_device()) {
        return detail::gemv_q6_batch_sm61(w, x_dev, y_dev, batch, stream, err);
    }
    uint32_t total_rows = 0u;
    bool is_hi3 = false;
    const uint16_t* r_err = nullptr;
    const bool is_bp = lookup_q6_bitplane_info(w, total_rows, is_hi3, r_err);
    const uint32_t nblk = w.cols >> 10;
    const auto* p0 = (is_bp && !is_hi3) ? reinterpret_cast<const Q6ScreenBlock1024Pod*>(w.blocks) : nullptr;
    const auto* p1 = (is_bp && !is_hi3) ? reinterpret_cast<const Q6Lo2Block1024Pod*>(
                                              w.blocks + static_cast<size_t>(total_rows) * nblk * sizeof(Q6ScreenBlock1024Pod))
                                        : nullptr;
    const auto* p0_h3 = (is_bp && is_hi3) ? reinterpret_cast<const Q6Hi3ScreenBlock1024Pod*>(w.blocks) : nullptr;
    const auto* p1_h3 = (is_bp && is_hi3) ? reinterpret_cast<const Q6Lo3Block1024Pod*>(
                                                w.blocks + static_cast<size_t>(total_rows) * nblk * sizeof(Q6Hi3ScreenBlock1024Pod))
                                          : nullptr;
    const bool use_sh = stream_hints_enabled();
    const bool use_pdl_v2 = pdl_v2_enabled();
    auto cs = static_cast<cudaStream_t>(stream);
    uint32_t off = 0;
    while (off < batch) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * w.cols;
        const uint16_t* xf16_b = (x_f16_dev != nullptr) ? (x_f16_dev + static_cast<size_t>(off) * w.cols) : nullptr;
        float* yb = y_dev + static_cast<size_t>(off) * w.rows;
        if (b == 1) {
            if (!gemv_q6(w, xb, yb, stream, err)) return false;
        } else if (is_bp && is_hi3) {
            const uint32_t grid = (w.rows + 15u) / 16u;
            if (!::extensa::pdl_launch("gemv_q6_hi3_batch", err, gemv_q6_hi3_tc_batch8_small_kernel,
                                       dim3(grid), dim3(128u), 0, cs,
                                       p0_h3, p1_h3, w.row_scales, xb, yb, b, w.rows, w.cols)) {
                return false;
            }
        } else if (is_bp) {
            const uint32_t grid = (w.rows + 15u) / 16u;
            if (!::extensa::pdl_launch("gemv_q6_bp_batch", err, gemv_q6_bp_tc_batch8_small_kernel,
                                       dim3(grid), dim3(128u), 0, cs,
                                       p0, p1, w.row_scales, xb, yb, b, w.rows, w.cols)) {
                return false;
            }
        } else if (w.cols >= 1024u) {
            const uint32_t grid = (w.rows + 15u) / 16u;
            auto launch_small = [&](auto xf16_tag, auto sh_tag, auto pdl_tag) -> bool {
                constexpr bool XF16 = decltype(xf16_tag)::value;
                constexpr bool SH = decltype(sh_tag)::value;
                constexpr bool PDL = decltype(pdl_tag)::value;
                return ::extensa::pdl_launch("gemv_q6_batch", err, gemv_q6_tc_batch8_small_kernel<XF16, SH, PDL>,
                                             dim3(grid), dim3(128u), 0, cs,
                                             w.blocks, w.row_scales, xb, xf16_b, yb, b, w.rows, w.cols);
            };
            const bool xf = (xf16_b != nullptr);
            bool ok = false;
            if (xf) {
                if (use_sh && use_pdl_v2) ok = launch_small(std::true_type{}, std::true_type{}, std::true_type{});
                else if (use_sh)          ok = launch_small(std::true_type{}, std::true_type{}, std::false_type{});
                else if (use_pdl_v2)      ok = launch_small(std::true_type{}, std::false_type{}, std::true_type{});
                else                      ok = launch_small(std::true_type{}, std::false_type{}, std::false_type{});
            } else {
                if (use_sh && use_pdl_v2) ok = launch_small(std::false_type{}, std::true_type{}, std::true_type{});
                else if (use_sh)          ok = launch_small(std::false_type{}, std::true_type{}, std::false_type{});
                else if (use_pdl_v2)      ok = launch_small(std::false_type{}, std::false_type{}, std::true_type{});
                else                      ok = launch_small(std::false_type{}, std::false_type{}, std::false_type{});
            }
            if (!ok) return false;
        } else {
            const uint32_t grid = (w.rows + 63u) / 64u;
            gemv_q6_tc_batch8_large_kernel<<<grid, 128u, 0, cs>>>(
                w.blocks, w.row_scales, xb, yb, b, w.rows, w.cols);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) {
                err = std::string("gemv_q6_batch launch: ") + cudaGetErrorString(e);
                return false;
            }
        }
        off += b;
    }
    return true;
}

bool gemv_q6_gdn_inputs_fused(const Q6Matrix& w_qkv,
                              const Q6Matrix& w_z,
                              const uint16_t* w_in_a_bf16,
                              const uint16_t* w_in_b_bf16,
                              uint32_t ab_rows,
                              const float* x_dev,
                              float* y_qkv_dev,
                              float* y_z_dev,
                              float* y_a_dev,
                              float* y_b_dev,
                              uint32_t batch,
                              void* stream,
                              std::string& err,
                              const uint16_t* x_f16_dev) {
    if (batch == 0u) return true;
    const uint32_t cols = w_qkv.cols;
    if (w_z.cols != cols || (cols & 1023u) != 0u || ab_rows == 0u) {
        err = "gemv_q6_gdn_inputs_fused: invalid dimensions";
        return false;
    }
    const bool can_fuse = q6_fuse_inputs_enabled() && !detail::sm61_device() &&
                          w_qkv.bf16_ref == nullptr && w_z.bf16_ref == nullptr &&
                          !w_qkv.is_nvfp4() && !w_z.is_nvfp4() &&
                          !q6_is_bitplane(w_qkv) && !q6_is_bitplane(w_z) &&
                          w_in_a_bf16 != nullptr && w_in_b_bf16 != nullptr;
    if (!can_fuse) {
        bool multi = false;
        if (detail::sm61_device()) {
            const Q6Matrix* ws[2] = {&w_qkv, &w_z};
            float* ys[2] = {y_qkv_dev, y_z_dev};
            if (!detail::gemv_q6_multi_batch_sm61(ws, ys, 2u, x_dev, batch, stream, err, multi)) return false;
        }
        if (!multi) {
            if (!gemv_q6_batch(w_qkv, x_dev, y_qkv_dev, batch, stream, err, x_f16_dev)) return false;
            if (!gemv_q6_batch(w_z, x_dev, y_z_dev, batch, stream, err, x_f16_dev)) return false;
        }
        for (uint32_t off = 0u; off < batch; off += 8u) {
            const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
            if (!gemv_bf16_pair_batch(w_in_a_bf16, w_in_b_bf16,
                                      x_dev + static_cast<size_t>(off) * cols,
                                      y_a_dev + static_cast<size_t>(off) * ab_rows,
                                      y_b_dev + static_cast<size_t>(off) * ab_rows,
                                      b, ab_rows, cols, stream, err)) {
                return false;
            }
        }
        return true;
    }

    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t qkv_ctas = (w_qkv.rows + 15u) / 16u;
    const uint32_t z_ctas = (w_z.rows + 15u) / 16u;
    const uint32_t a_ctas = (ab_rows + 3u) / 4u;
    const uint32_t total_grid = qkv_ctas + z_ctas + 2u * a_ctas;
    const bool use_sh = stream_hints_enabled();
    const bool use_pdl_v2 = pdl_v2_enabled();

    for (uint32_t off = 0u; off < batch; off += 8u) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * cols;
        const uint16_t* xf16_b = (x_f16_dev != nullptr) ? (x_f16_dev + static_cast<size_t>(off) * cols) : nullptr;
        float* yqkv_b = y_qkv_dev + static_cast<size_t>(off) * w_qkv.rows;
        float* yz_b = y_z_dev + static_cast<size_t>(off) * w_z.rows;
        float* ya_b = y_a_dev + static_cast<size_t>(off) * ab_rows;
        float* yb_b = y_b_dev + static_cast<size_t>(off) * ab_rows;
        auto launch = [&](auto xf_tag, auto sh_tag, auto pdl_tag) -> bool {
            constexpr bool XF = decltype(xf_tag)::value;
            constexpr bool SH = decltype(sh_tag)::value;
            constexpr bool PDL = decltype(pdl_tag)::value;
            return ::extensa::pdl_launch("gemv_q6_gdn_inputs_fused", err,
                                         gemv_q6_gdn_inputs_fused_kernel<XF, SH, PDL>,
                                         dim3(total_grid), dim3(128u), 0, cs,
                                         w_qkv.blocks, w_qkv.row_scales, w_qkv.rows, qkv_ctas,
                                         w_z.blocks, w_z.row_scales, w_z.rows, z_ctas,
                                         w_in_a_bf16, w_in_b_bf16, ab_rows, a_ctas,
                                         xb, xf16_b, yqkv_b, yz_b, ya_b, yb_b, b, cols);
        };
        const bool xf = (xf16_b != nullptr);
        bool ok = false;
        if (xf) {
            if (use_sh && use_pdl_v2) ok = launch(std::true_type{}, std::true_type{}, std::true_type{});
            else if (use_sh)          ok = launch(std::true_type{}, std::true_type{}, std::false_type{});
            else if (use_pdl_v2)      ok = launch(std::true_type{}, std::false_type{}, std::true_type{});
            else                      ok = launch(std::true_type{}, std::false_type{}, std::false_type{});
        } else {
            if (use_sh && use_pdl_v2) ok = launch(std::false_type{}, std::true_type{}, std::true_type{});
            else if (use_sh)          ok = launch(std::false_type{}, std::true_type{}, std::false_type{});
            else if (use_pdl_v2)      ok = launch(std::false_type{}, std::false_type{}, std::true_type{});
            else                      ok = launch(std::false_type{}, std::false_type{}, std::false_type{});
        }
        if (!ok) return false;
    }
    return true;
}

bool gemv_q6_qsa_inputs_fused(const Q6Matrix& w_q,
                              const Q6Matrix& w_k,
                              const Q6Matrix& w_v,
                              const Q6Matrix& w_idx,
                              const float* x_dev,
                              float* y_q_dev,
                              float* y_k_dev,
                              float* y_v_dev,
                              float* y_idx_dev,
                              uint32_t batch,
                              void* stream,
                              std::string& err,
                              const uint16_t* x_f16_dev) {
    if (batch == 0u) return true;
    const uint32_t cols = w_q.cols;
    if (w_k.cols != cols || w_v.cols != cols || w_idx.cols != cols || (cols & 1023u) != 0u) {
        err = "gemv_q6_qsa_inputs_fused: invalid dimensions";
        return false;
    }
    const bool can_fuse = q6_fuse_inputs_enabled() && !detail::sm61_device() &&
                          w_q.bf16_ref == nullptr && w_k.bf16_ref == nullptr &&
                          w_v.bf16_ref == nullptr && w_idx.bf16_ref == nullptr &&
                          !w_q.is_nvfp4() && !w_k.is_nvfp4() && !w_v.is_nvfp4() && !w_idx.is_nvfp4() &&
                          !q6_is_bitplane(w_q) && !q6_is_bitplane(w_k) && !q6_is_bitplane(w_v) && !q6_is_bitplane(w_idx);
    if (!can_fuse) {
        if (detail::sm61_device()) {
            const Q6Matrix* ws[4] = {&w_q, &w_k, &w_v, &w_idx};
            float* ys[4] = {y_q_dev, y_k_dev, y_v_dev, y_idx_dev};
            bool multi = false;
            if (!detail::gemv_q6_multi_batch_sm61(ws, ys, 4u, x_dev, batch, stream, err, multi)) return false;
            if (multi) return true;
        }
        if (!gemv_q6_batch(w_q, x_dev, y_q_dev, batch, stream, err, x_f16_dev)) return false;
        if (!gemv_q6_batch(w_k, x_dev, y_k_dev, batch, stream, err, x_f16_dev)) return false;
        if (!gemv_q6_batch(w_v, x_dev, y_v_dev, batch, stream, err, x_f16_dev)) return false;
        return gemv_q6_batch(w_idx, x_dev, y_idx_dev, batch, stream, err, x_f16_dev);
    }

    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t c_q = (w_q.rows + 15u) / 16u;
    const uint32_t c_qk = c_q + (w_k.rows + 15u) / 16u;
    const uint32_t c_qkv = c_qk + (w_v.rows + 15u) / 16u;
    const uint32_t total_grid = c_qkv + (w_idx.rows + 15u) / 16u;
    const bool use_sh = stream_hints_enabled();
    const bool use_pdl_v2 = pdl_v2_enabled();

    for (uint32_t off = 0u; off < batch; off += 8u) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * cols;
        const uint16_t* xf16_b = (x_f16_dev != nullptr) ? (x_f16_dev + static_cast<size_t>(off) * cols) : nullptr;
        float* yq_b = y_q_dev + static_cast<size_t>(off) * w_q.rows;
        float* yk_b = y_k_dev + static_cast<size_t>(off) * w_k.rows;
        float* yv_b = y_v_dev + static_cast<size_t>(off) * w_v.rows;
        float* yidx_b = y_idx_dev + static_cast<size_t>(off) * w_idx.rows;
        auto launch = [&](auto xf_tag, auto sh_tag, auto pdl_tag) -> bool {
            constexpr bool XF = decltype(xf_tag)::value;
            constexpr bool SH = decltype(sh_tag)::value;
            constexpr bool PDL = decltype(pdl_tag)::value;
            return ::extensa::pdl_launch("gemv_q6_qsa_inputs_fused", err,
                                         gemv_q6_qsa_inputs_fused_kernel<XF, SH, PDL>,
                                         dim3(total_grid), dim3(128u), 0, cs,
                                         w_q.blocks, w_q.row_scales, w_q.rows, c_q,
                                         w_k.blocks, w_k.row_scales, w_k.rows, c_qk,
                                         w_v.blocks, w_v.row_scales, w_v.rows, c_qkv,
                                         w_idx.blocks, w_idx.row_scales, w_idx.rows,
                                         xb, xf16_b, yq_b, yk_b, yv_b, yidx_b, b, cols);
        };
        const bool xf = (xf16_b != nullptr);
        bool ok = false;
        if (xf) {
            if (use_sh && use_pdl_v2) ok = launch(std::true_type{}, std::true_type{}, std::true_type{});
            else if (use_sh)          ok = launch(std::true_type{}, std::true_type{}, std::false_type{});
            else if (use_pdl_v2)      ok = launch(std::true_type{}, std::false_type{}, std::true_type{});
            else                      ok = launch(std::true_type{}, std::false_type{}, std::false_type{});
        } else {
            if (use_sh && use_pdl_v2) ok = launch(std::false_type{}, std::true_type{}, std::true_type{});
            else if (use_sh)          ok = launch(std::false_type{}, std::true_type{}, std::false_type{});
            else if (use_pdl_v2)      ok = launch(std::false_type{}, std::false_type{}, std::true_type{});
            else                      ok = launch(std::false_type{}, std::false_type{}, std::false_type{});
        }
        if (!ok) return false;
    }
    return true;
}

bool gemv_q6_gather_batch(const Q6Matrix& w,
                          const int32_t* row_ids_dev,
                          const uint32_t* n_rows_dev,
                          uint32_t max_rows,
                          const float* x_dev,
                          float* y_dev,
                          uint32_t batch,
                          void* stream,
                          std::string& err) {
    if (batch == 0 || max_rows == 0) return true;
    if ((w.cols & 1023u) != 0) {
        err = "gemv_q6_gather_batch requires cols % 1024 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (detail::sm61_device()) {
        return detail::gemv_q6_gather_batch_sm61(w, row_ids_dev, n_rows_dev, max_rows, x_dev, y_dev, batch, cs, err);
    }
    uint32_t total_rows = 0u;
    bool is_hi3 = false;
    const uint16_t* r_err = nullptr;
    const bool is_bp = lookup_q6_bitplane_info(w, total_rows, is_hi3, r_err);
    const uint32_t nblk = w.cols >> 10;
    const auto* p0 = (is_bp && !is_hi3) ? reinterpret_cast<const Q6ScreenBlock1024Pod*>(w.blocks) : nullptr;
    const auto* p1 = (is_bp && !is_hi3) ? reinterpret_cast<const Q6Lo2Block1024Pod*>(
                                              w.blocks + static_cast<size_t>(total_rows) * nblk * sizeof(Q6ScreenBlock1024Pod))
                                        : nullptr;
    const auto* p0_h3 = (is_bp && is_hi3) ? reinterpret_cast<const Q6Hi3ScreenBlock1024Pod*>(w.blocks) : nullptr;
    const auto* p1_h3 = (is_bp && is_hi3) ? reinterpret_cast<const Q6Lo3Block1024Pod*>(
                                                w.blocks + static_cast<size_t>(total_rows) * nblk * sizeof(Q6Hi3ScreenBlock1024Pod))
                                          : nullptr;
    const uint32_t grid = (max_rows + 15u) / 16u;
    uint32_t off = 0;
    while (off < batch) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * w.cols;
        float* yb = y_dev + static_cast<size_t>(off) * max_rows;
        if (is_bp && is_hi3) {
            if (!::extensa::pdl_launch("gemv_q6_hi3_gather_batch", err, gemv_q6_hi3_tc_batch8_gather_kernel,
                                       dim3(grid), dim3(128u), 0, cs,
                                       p0_h3, p1_h3, w.row_scales, row_ids_dev, n_rows_dev, xb, yb, b, max_rows, w.rows, w.cols)) {
                return false;
            }
        } else if (is_bp) {
            if (!::extensa::pdl_launch("gemv_q6_bp_gather_batch", err, gemv_q6_bp_tc_batch8_gather_kernel,
                                       dim3(grid), dim3(128u), 0, cs,
                                       p0, p1, w.row_scales, row_ids_dev, n_rows_dev, xb, yb, b, max_rows, w.rows, w.cols)) {
                return false;
            }
        } else if (!::extensa::pdl_launch("gemv_q6_gather_batch", err, gemv_q6_tc_batch8_gather_kernel,
                                          dim3(grid), dim3(128u), 0, cs,
                                          w.blocks, w.row_scales, row_ids_dev, n_rows_dev, xb, yb, b, max_rows, w.rows, w.cols)) {
            return false;
        }
        off += b;
    }
    return true;
}

bool gemv_q6_lmhead_argmax_batch(const Q6Matrix& w,
                                 const float* x_dev,
                                 uint32_t batch,
                                 void* scratch_dev,
                                 int32_t* out_ids_dev,
                                 void* stream,
                                 std::string& err) {
    if (batch == 0) return true;
    if (batch > 8u || (w.cols & 1023u) != 0 || !scratch_dev) {
        err = "gemv_q6_lmhead_argmax_batch invalid args";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    auto* cta_best = static_cast<uint64_t*>(scratch_dev);
    const uint32_t num_ctas = (w.rows + 15u) / 16u;
    uint32_t total_rows = 0u;
    bool is_hi3 = false;
    const uint16_t* r_err = nullptr;
    if (detail::sm61_device()) {
        if (!detail::gemv_q6_lmhead_argmax_tile16_sm61(w, x_dev, batch, cta_best, num_ctas, cs, err)) return false;
    } else if (lookup_q6_bitplane_info(w, total_rows, is_hi3, r_err)) {
        const uint32_t nblk = w.cols >> 10;
        if (is_hi3) {
            const auto* p0 = reinterpret_cast<const Q6Hi3ScreenBlock1024Pod*>(w.blocks);
            const auto* p1 = reinterpret_cast<const Q6Lo3Block1024Pod*>(
                w.blocks + static_cast<size_t>(total_rows) * nblk * sizeof(Q6Hi3ScreenBlock1024Pod));
            gemv_q6_hi3_lmhead_argmax_tile16_kernel<<<num_ctas, 128u, 0, cs>>>(
                p0, p1, w.row_scales, x_dev, cta_best, batch, w.rows, w.cols);
        } else {
            const auto* p0 = reinterpret_cast<const Q6ScreenBlock1024Pod*>(w.blocks);
            const auto* p1 = reinterpret_cast<const Q6Lo2Block1024Pod*>(
                w.blocks + static_cast<size_t>(total_rows) * nblk * sizeof(Q6ScreenBlock1024Pod));
            gemv_q6_bp_lmhead_argmax_tile16_kernel<<<num_ctas, 128u, 0, cs>>>(
                p0, p1, w.row_scales, x_dev, cta_best, batch, w.rows, w.cols);
        }
    } else {
        gemv_q6_lmhead_argmax_tile16_kernel<<<num_ctas, 128u, 0, cs>>>(
            w.blocks, w.row_scales, x_dev, cta_best, batch, w.rows, w.cols);
    }
    gemv_q6_lmhead_argmax_finalize_kernel<<<batch, 256u, 0, cs>>>(cta_best, num_ctas, out_ids_dev);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_q6_lmhead_argmax_batch launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool gemv_q6_lmhead_topk_batch(const Q6Matrix& w,
                               const float* x_dev,
                               uint32_t batch,
                               uint32_t top_k,
                               void* scratch_dev,
                               int32_t* out_ids_dev,
                               float* out_vals_dev,
                               void* stream,
                               std::string& err) {
    if (batch == 0) return true;
    if (batch > 8u || top_k == 0u || top_k > 64u || (w.cols & 1023u) != 0 || !scratch_dev) {
        err = "gemv_q6_lmhead_topk_batch invalid args";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    auto* x_f16 = static_cast<uint16_t*>(scratch_dev);
    const size_t x_f16_bytes = (static_cast<size_t>(batch) * w.cols * sizeof(uint16_t) + 255ull) & ~255ull;
    auto* cta_topk = reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(scratch_dev) + x_f16_bytes);

    const uint32_t max_tiles = (w.rows + 15u) / 16u;
    const uint32_t num_ctas = (max_tiles < 104u) ? max_tiles : 104u;
    uint32_t total_rows = 0u;
    bool is_hi3 = false;
    const uint16_t* r_err = nullptr;
    if (detail::sm61_device()) {
        if (!detail::gemv_q6_lmhead_topk_persistent_sm61(w, x_dev, cta_topk, batch, top_k, num_ctas, cs, err)) {
            return false;
        }
    } else {
        const uint32_t total_x = batch * w.cols;
        launch_f32_to_f16_vec(x_dev, x_f16, total_x, cs);
        const bool use_sh = stream_hints_enabled();
        const bool use_pdl_v2 = pdl_v2_enabled();
        if (lookup_q6_bitplane_info(w, total_rows, is_hi3, r_err)) {
            const uint32_t nblk = w.cols >> 10;
            if (is_hi3) {
                const auto* p0 = reinterpret_cast<const Q6Hi3ScreenBlock1024Pod*>(w.blocks);
                const auto* p1 = reinterpret_cast<const Q6Lo3Block1024Pod*>(
                    w.blocks + static_cast<size_t>(total_rows) * nblk * sizeof(Q6Hi3ScreenBlock1024Pod));
                gemv_q6_hi3_lmhead_topk_persistent_kernel<<<num_ctas, 128u, 0, cs>>>(
                    p0, p1, w.row_scales, x_f16, cta_topk, batch, top_k, w.rows, w.cols);
            } else {
                const auto* p0 = reinterpret_cast<const Q6ScreenBlock1024Pod*>(w.blocks);
                const auto* p1 = reinterpret_cast<const Q6Lo2Block1024Pod*>(
                    w.blocks + static_cast<size_t>(total_rows) * nblk * sizeof(Q6ScreenBlock1024Pod));
                auto launch_bp = [&](auto sh_tag, auto pdl_tag) -> bool {
                    constexpr bool SH = decltype(sh_tag)::value;
                    constexpr bool PDL = decltype(pdl_tag)::value;
                    if (PDL) {
                        return ::extensa::pdl_launch("gemv_q6_bp_lmhead_topk_persistent", err,
                                                     gemv_q6_bp_lmhead_topk_persistent_kernel<SH, true>,
                                                     dim3(num_ctas), dim3(128u), 0, cs,
                                                     p0, p1, w.row_scales, x_f16, cta_topk, batch, top_k, w.rows, w.cols);
                    }
                    gemv_q6_bp_lmhead_topk_persistent_kernel<SH, false><<<num_ctas, 128u, 0, cs>>>(
                        p0, p1, w.row_scales, x_f16, cta_topk, batch, top_k, w.rows, w.cols);
                    return true;
                };
                bool ok = false;
                if (use_sh && use_pdl_v2) ok = launch_bp(std::true_type{}, std::true_type{});
                else if (use_sh)          ok = launch_bp(std::true_type{}, std::false_type{});
                else if (use_pdl_v2)      ok = launch_bp(std::false_type{}, std::true_type{});
                else                      ok = launch_bp(std::false_type{}, std::false_type{});
                if (!ok) return false;
            }
        } else {
            auto launch_raw = [&](auto sh_tag, auto pdl_tag) -> bool {
                constexpr bool SH = decltype(sh_tag)::value;
                constexpr bool PDL = decltype(pdl_tag)::value;
                if (PDL) {
                    return ::extensa::pdl_launch("gemv_q6_lmhead_topk_persistent", err,
                                                 gemv_q6_lmhead_topk_persistent_kernel<SH, true>,
                                                 dim3(num_ctas), dim3(128u), 0, cs,
                                                 w.blocks, w.row_scales, x_f16, cta_topk, batch, top_k, w.rows, w.cols);
                }
                gemv_q6_lmhead_topk_persistent_kernel<SH, false><<<num_ctas, 128u, 0, cs>>>(
                    w.blocks, w.row_scales, x_f16, cta_topk, batch, top_k, w.rows, w.cols);
                return true;
            };
            bool ok = false;
            if (use_sh && use_pdl_v2) ok = launch_raw(std::true_type{}, std::true_type{});
            else if (use_sh)          ok = launch_raw(std::true_type{}, std::false_type{});
            else if (use_pdl_v2)      ok = launch_raw(std::false_type{}, std::true_type{});
            else                      ok = launch_raw(std::false_type{}, std::false_type{});
            if (!ok) return false;
        }
    }
    if (pdl_v2_enabled() && !detail::sm61_device()) {
        return ::extensa::pdl_launch("gemv_q6_lmhead_topk_finalize", err, gemv_q6_lmhead_topk_finalize_kernel,
                                     dim3(batch), dim3(256u), 0, cs, cta_topk, num_ctas, top_k, out_ids_dev, out_vals_dev);
    }
    gemv_q6_lmhead_topk_finalize_kernel<<<batch, 256u, 0, cs>>>(cta_topk, num_ctas, top_k, out_ids_dev, out_vals_dev);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_q6_lmhead_topk_batch launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

uint64_t lm_head_screen_scratch_bytes(uint32_t max_batch, uint32_t cols) {
    // x_q8 [B, cols] + x_gsc [B, cols/64] + x_gbias [B, cols/64] + cand_ids [B, 1024] + cand_logits [B, 1024]
    return static_cast<uint64_t>(max_batch) * (cols + 512u + 1024u * 8u) + 4096u;
}

bool lm_head_screen_argmax_batch(const Screen2BitMatrix& screen,
                                 const Fp8Matrix& exact_fp8,
                                 const float* x_dev,
                                 uint32_t batch,
                                 int32_t* out_ids_dev,
                                 void* scratch_dev,
                                 void* stream,
                                 std::string& err) {
    if (batch == 0 || batch > 8u || (screen.cols & 63u) != 0 || screen.cols > 2048u) {
        err = "lm_head_screen_argmax_batch: invalid batch or cols";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    auto* base = static_cast<uint8_t*>(scratch_dev);
    auto* x_q8 = reinterpret_cast<int8_t*>(base);
    uint64_t off = (static_cast<uint64_t>(batch) * screen.cols + 255ull) & ~255ull;
    const uint32_t ngroups = screen.cols >> 6;
    auto* x_gsc = reinterpret_cast<float*>(base + off);
    off += (static_cast<uint64_t>(batch) * ngroups * sizeof(float) + 255ull) & ~255ull;
    auto* x_gbias = reinterpret_cast<float*>(base + off);
    off += (static_cast<uint64_t>(batch) * ngroups * sizeof(float) + 255ull) & ~255ull;
    auto* cand_ids = reinterpret_cast<int32_t*>(base + off);
    constexpr uint32_t n_cand = kScreenWarps;
    off += (static_cast<uint64_t>(batch) * n_cand * sizeof(int32_t) + 255ull) & ~255ull;
    auto* cand_logits = reinterpret_cast<float*>(base + off);

    screen_quant_x_kernel<<<dim3(ngroups, batch), 64u, 0, cs>>>(x_dev, x_q8, x_gsc, x_gbias, screen.cols);
    launch_screen_stage1<1>(batch, screen, x_q8, x_gsc, x_gbias, cand_ids, cs);
    screen_rescore_fp8_kernel<<<dim3(n_cand / 4u, batch), dim3(32u, 4u), 0, cs>>>(
        exact_fp8.data, exact_fp8.row_scales, x_dev, cand_ids, cand_logits, n_cand, screen.cols);
    screen_argmax_final_kernel<<<batch, 256u, 0, cs>>>(cand_ids, cand_logits, out_ids_dev, n_cand);

    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("lm_head_screen_argmax_batch launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool lm_head_screen_topk_logprobs_batch(const Screen2BitMatrix& screen,
                                        const Fp8Matrix& exact_fp8,
                                        const float* x_dev,
                                        uint32_t batch,
                                        uint32_t top_k,
                                        int32_t* out_ids_dev,
                                        float* out_lp_dev,
                                        void* scratch_dev,
                                        void* stream,
                                        std::string& err) {
    if (batch == 0 || batch > 8u || top_k == 0 || top_k > 32u || (screen.cols & 63u) != 0 || screen.cols > 2048u) {
        err = "lm_head_screen_topk_logprobs_batch: invalid args";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    auto* base = static_cast<uint8_t*>(scratch_dev);
    auto* x_q8 = reinterpret_cast<int8_t*>(base);
    uint64_t off = (static_cast<uint64_t>(batch) * screen.cols + 255ull) & ~255ull;
    const uint32_t ngroups = screen.cols >> 6;
    auto* x_gsc = reinterpret_cast<float*>(base + off);
    off += (static_cast<uint64_t>(batch) * ngroups * sizeof(float) + 255ull) & ~255ull;
    auto* x_gbias = reinterpret_cast<float*>(base + off);
    off += (static_cast<uint64_t>(batch) * ngroups * sizeof(float) + 255ull) & ~255ull;
    auto* cand_ids = reinterpret_cast<int32_t*>(base + off);
    constexpr uint32_t n_cand = kScreenWarps * 2u;  // 1024 strided candidates/token!
    off += (static_cast<uint64_t>(batch) * n_cand * sizeof(int32_t) + 255ull) & ~255ull;
    auto* cand_logits = reinterpret_cast<float*>(base + off);

    screen_quant_x_kernel<<<dim3(ngroups, batch), 64u, 0, cs>>>(x_dev, x_q8, x_gsc, x_gbias, screen.cols);
    launch_screen_stage1<2>(batch, screen, x_q8, x_gsc, x_gbias, cand_ids, cs);
    screen_rescore_fp8_kernel<<<dim3(n_cand / 4u, batch), dim3(32u, 4u), 0, cs>>>(
        exact_fp8.data, exact_fp8.row_scales, x_dev, cand_ids, cand_logits, n_cand, screen.cols);
    screen_topk_lp_final_kernel<<<batch, 256u, 0, cs>>>(
        cand_ids, cand_logits, out_ids_dev, out_lp_dev, n_cand, top_k);

    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("lm_head_screen_topk_logprobs_batch launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool hc_1launch_enabled() {
    const int ov = g_hc_1launch_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    const char* env = EXTENSA_ENV("EXTENSA_HC_1LAUNCH");
    if (env != nullptr && env[0] != '\0') {
        return std::atoi(env) != 0;
    }
    return false;
}

void hc_1launch_set_override(int mode) {
    g_hc_1launch_override.store(mode, std::memory_order_relaxed);
}

bool lmhead_r2_enabled() {
    const int ov = g_lmhead_r2_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    const char* env = EXTENSA_ENV("EXTENSA_LMHEAD_R2");
    if (env != nullptr && env[0] != '\0') {
        return std::atoi(env) != 0;
    }
    return false;
}

void lmhead_r2_set_override(int mode) {
    g_lmhead_r2_override.store(mode, std::memory_order_relaxed);
}

bool lmhead_lo2_inc_enabled() {
    const int ov = g_lmhead_lo2_inc_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    const char* env = EXTENSA_ENV("EXTENSA_LMHEAD_LO2_INC");
    if (env != nullptr && env[0] != '\0') return std::atoi(env) != 0;
    return false;
}

void lmhead_lo2_inc_set_override(int mode) {
    g_lmhead_lo2_inc_override.store(mode, std::memory_order_relaxed);
}

bool hc_up_fp8tc_enabled() {
    const int cc = current_device_cc();
    if (cc < 89) return false;
    const int ov = g_hc_up_fp8tc_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    const char* env = EXTENSA_ENV("EXTENSA_HC_UP_FP8TC");
    if (env != nullptr && env[0] != '\0') return std::atoi(env) != 0;
    return false;
}

void hc_up_fp8tc_set_override(int mode) {
    g_hc_up_fp8tc_override.store(mode, std::memory_order_relaxed);
}

bool stream_hints_enabled() {
    const int ov = g_stream_hints_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    const char* env = EXTENSA_ENV("EXTENSA_STREAM_HINTS");
    if (env != nullptr && env[0] != '\0') return std::atoi(env) != 0;
    return false;
}

void stream_hints_set_override(int mode) {
    g_stream_hints_override.store(mode, std::memory_order_relaxed);
}

bool q6_fuse_inputs_enabled() {
    const int ov = g_q6_fuse_inputs_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    const char* env = EXTENSA_ENV("EXTENSA_Q6_FUSE_INPUTS");
    if (env != nullptr && env[0] != '\0') return std::atoi(env) != 0;
    return true;
}

void q6_fuse_inputs_set_override(int mode) {
    g_q6_fuse_inputs_override.store(mode, std::memory_order_relaxed);
}

bool pdl_v2_enabled() {
    if (!::extensa::pdl_enabled()) return false;
    const int ov = g_pdl_v2_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    const char* env = EXTENSA_ENV("EXTENSA_PDL_V2");
    if (env != nullptr && env[0] != '\0') return std::atoi(env) != 0;
    return current_device_cc() >= 120;
}

void pdl_v2_set_override(int mode) {
    g_pdl_v2_override.store(mode, std::memory_order_relaxed);
}

bool redux_f32_enabled() {
    const int ov = g_redux_f32_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    const char* env = EXTENSA_ENV("EXTENSA_REDUX_F32");
    if (env != nullptr && env[0] != '\0') return std::atoi(env) != 0;
    return false;
}

void redux_f32_set_override(int mode) {
    g_redux_f32_override.store(mode, std::memory_order_relaxed);
}

bool lmhead_cluster_enabled() {
    const int ov = g_lmhead_cluster_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    const char* env = EXTENSA_ENV("EXTENSA_LMHEAD_CLUSTER");
    if (env != nullptr && env[0] != '\0') return std::atoi(env) != 0;
    return false;
}

void lmhead_cluster_set_override(int mode) {
    g_lmhead_cluster_override.store(mode, std::memory_order_relaxed);
}

bool hc_wave_align_enabled() {
    const int ov = g_hc_wave_align_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    const char* env = EXTENSA_ENV("EXTENSA_HC_WAVE_ALIGN");
    if (env != nullptr && env[0] != '\0') return std::atoi(env) != 0;
    return false;
}

void hc_wave_align_set_override(int mode) {
    g_hc_wave_align_override.store(mode, std::memory_order_relaxed);
}

bool redux_f32_reduce_warps(const float* in_dev,
                            float* out_max_dev,
                            float* out_max_abs_dev,
                            uint32_t num_warps,
                            bool use_redux,
                            void* stream,
                            std::string& err) {
    if (num_warps == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t threads = 256u;
    const uint32_t warps_per_cta = threads >> 5;
    const uint32_t grid = (num_warps + warps_per_cta - 1u) / warps_per_cta;
    if (use_redux) {
        redux_f32_reduce_warps_kernel<true><<<grid, threads, 0, cs>>>(in_dev, out_max_dev, out_max_abs_dev, num_warps);
    } else {
        redux_f32_reduce_warps_kernel<false><<<grid, threads, 0, cs>>>(in_dev, out_max_dev, out_max_abs_dev, num_warps);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("redux_f32_reduce_warps: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool qmmsf_bitexact_check(float* max_abs_diff_out, void* stream, std::string& err) {
    if (!max_abs_diff_out) {
        err = "qmmsf_bitexact_check: null output";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    float* d_out = nullptr;
    cudaError_t e = cudaMalloc(&d_out, sizeof(float));
    if (e != cudaSuccess) {
        err = std::string("qmmsf_bitexact_check malloc: ") + cudaGetErrorString(e);
        return false;
    }
    qmmsf_bitexact_check_kernel<<<1u, 32u, 0, cs>>>(d_out);
    e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaMemcpyAsync(max_abs_diff_out, d_out, sizeof(float), cudaMemcpyDeviceToHost, cs);
    if (e == cudaSuccess) e = cudaStreamSynchronize(cs);
    (void) cudaFree(d_out);
    if (e != cudaSuccess) {
        err = std::string("qmmsf_bitexact_check: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool hc_read_fused_q6_fp8_batch(const Q6Matrix& down,
                                const Fp8Matrix& up,
                                const float* xn_dev,
                                float* partial_dev,
                                float* mixed_dev,
                                uint32_t batch,
                                void* stream,
                                std::string& err,
                                const uint16_t* block_inject_bf16,
                                float* inject_out_dev,
                                uint16_t* mixed_f16_dev,
                                bool inject_std_order,
                                uint8_t* q8pkt16_dev,
                                bool* q8pkt16_written) {
    if (q8pkt16_written != nullptr) *q8pkt16_written = false;
    if (batch == 0 || batch > 8u || down.rows != 256u || down.cols != 8192u || up.rows != 8192u || up.cols != 256u) {
        err = "hc_read_fused_q6_fp8_batch: invalid dimensions or batch";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (detail::sm61_device() && !down.is_nvfp4() && !up.is_nvfp4() && !up.is_q6_256()) {
        if (!detail::hc_read_fused_q6_fp8_batch_sm61(
                down, up, xn_dev, partial_dev, mixed_dev, batch, cs, err, block_inject_bf16, inject_out_dev,
                inject_std_order, q8pkt16_dev, q8pkt16_written)) {
            return false;
        }
        if (mixed_f16_dev != nullptr) {
            launch_f32_to_f16_vec(mixed_dev, mixed_f16_dev, batch * 2048u, cs);
        }
        return true;
    }
    // D5a: Wave-matched 1-launch fused decode HC (Q6 down + optional block_inject + FP8-TC up + gated mix + PDL).
    if (!down.is_nvfp4() && !up.is_nvfp4() && !up.is_q6_256() && down.bf16_ref == nullptr && up.bf16_ref == nullptr &&
        !detail::sm61_device() && hc_1launch_enabled()) {
        const uint32_t grid = hc_1launch_grid_for_current_device();
        if (grid > 0u) {
            return ::extensa::pdl_launch("hc_fused_1launch_q6_fp8", err, hc_fused_1launch_q6_fp8_kernel,
                                         dim3(grid), dim3(128u), 0, cs,
                                         down.blocks, down.row_scales,
                                         up.data, up.row_scales,
                                         xn_dev, partial_dev, mixed_dev, mixed_f16_dev, batch,
                                         block_inject_bf16, inject_out_dev);
        }
    }
    const bool use_sh = stream_hints_enabled();
    const bool use_pdl_v2 = pdl_v2_enabled();
    if (down.is_nvfp4()) {
        if (!detail::launch_hc_down_splitk_nvfp4(
                down.as_nvfp4(), xn_dev, partial_dev, batch, cs, err, block_inject_bf16, inject_out_dev)) {
            return false;
        }
    } else {
        const uint32_t grid_down = (block_inject_bf16 != nullptr && inject_out_dev != nullptr) ? 68u : 64u;
        auto launch_down = [&](auto sh_tag, auto pdl_tag) -> bool {
            constexpr bool SH = decltype(sh_tag)::value;
            constexpr bool PDL = decltype(pdl_tag)::value;
            return ::extensa::pdl_launch("hc_down_splitk_q6", err, hc_down_splitk_q6_tc_kernel<SH, PDL>,
                                         dim3(grid_down), dim3(128u), 0, cs,
                                         down.blocks, down.row_scales, xn_dev, partial_dev, batch,
                                         block_inject_bf16, inject_out_dev);
        };
        bool ok = false;
        if (use_sh && use_pdl_v2) ok = launch_down(std::true_type{}, std::true_type{});
        else if (use_sh)          ok = launch_down(std::true_type{}, std::false_type{});
        else if (use_pdl_v2)      ok = launch_down(std::false_type{}, std::true_type{});
        else                      ok = launch_down(std::false_type{}, std::false_type{});
        if (!ok) return false;
    }
    if (up.is_nvfp4()) {
        if (!detail::launch_hc_up_silu_mix_4sk_nvfp4(up.as_nvfp4(), partial_dev, xn_dev, mixed_dev, batch, cs, err)) return false;
        if (mixed_f16_dev != nullptr) launch_f32_to_f16_vec(mixed_dev, mixed_f16_dev, batch * 2048u, cs);
        return true;
    }
    if (up.is_q6_256()) {
        if (!detail::launch_hc_up_silu_mix_4sk_q6_256(up, partial_dev, xn_dev, mixed_dev, batch, cs, err)) return false;
        if (mixed_f16_dev != nullptr) launch_f32_to_f16_vec(mixed_dev, mixed_f16_dev, batch * 2048u, cs);
        return true;
    }
    if (hc_up_fp8tc_enabled()) {
        const uint32_t grid_up = hc_up_qmmsf_grid_for_current_device();
        auto launch_up_sf = [&](auto sh_tag, auto pdl_tag) -> bool {
            constexpr bool SH = decltype(sh_tag)::value;
            constexpr bool PDL = decltype(pdl_tag)::value;
            return ::extensa::pdl_launch("hc_up_silu_mix_4sk_qmmsf", err, hc_up_silu_mix_4sk_qmmsf_kernel<SH, PDL>,
                                         dim3(grid_up), dim3(128u), 0, cs,
                                         up.data, up.row_scales, partial_dev, xn_dev, mixed_dev, mixed_f16_dev, batch);
        };
        if (use_sh && use_pdl_v2) return launch_up_sf(std::true_type{}, std::true_type{});
        if (use_sh)               return launch_up_sf(std::true_type{}, std::false_type{});
        if (use_pdl_v2)           return launch_up_sf(std::false_type{}, std::true_type{});
        return launch_up_sf(std::false_type{}, std::false_type{});
    }
    const bool use_wa_up = hc_wave_align_enabled();
    const uint32_t grid_up_wa = []() -> uint32_t {
        int dev = 0, sms = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
            const uint32_t g = static_cast<uint32_t>(sms) * 3u;
            return (g > 128u) ? 128u : g;  // 78 CTAs = exact 3.00 waves on 26-SM RTX 5060!
        }
        return 78u;
    }();
    auto launch_up_f16 = [&](auto sh_tag, auto pdl_tag, auto wa_tag) -> bool {
        constexpr bool SH = decltype(sh_tag)::value;
        constexpr bool PDL = decltype(pdl_tag)::value;
        constexpr bool WA = decltype(wa_tag)::value;
        return ::extensa::pdl_launch(WA ? "hc_up_silu_mix_4sk_wa" : "hc_up_silu_mix_4sk", err,
                                     hc_up_silu_mix_4sk_fp8_tc_kernel<SH, PDL, WA>,
                                     dim3(WA ? grid_up_wa : 64u), dim3(128u), 0, cs,
                                     up.data, up.row_scales, partial_dev, xn_dev, mixed_dev, mixed_f16_dev, batch);
    };
    auto dispatch_up_wa = [&](auto wa_tag) -> bool {
        if (use_sh && use_pdl_v2) return launch_up_f16(std::true_type{}, std::true_type{}, wa_tag);
        if (use_sh)               return launch_up_f16(std::true_type{}, std::false_type{}, wa_tag);
        if (use_pdl_v2)           return launch_up_f16(std::false_type{}, std::true_type{}, wa_tag);
        return launch_up_f16(std::false_type{}, std::false_type{}, wa_tag);
    };
    return use_wa_up ? dispatch_up_wa(std::true_type{}) : dispatch_up_wa(std::false_type{});
}

// =============================================================================
// Track D1: Fused FP8-TC Hyper-Connection Prefill (hc.up + silu + gated mix)
// =============================================================================
// Eliminates materializing d_t_hc_gate_bf16 (21+ GB R/W at 8.4K prefill) and fuses
// silu_scale_quant + hc.up FP8-TC GEMM + gr_pre_gated_mix into ONE single kernel launch!
// Respects exact native FP8 weight format (!up.is_nvfp4() && !up.is_q6_256() && !up.bf16_ref).
namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890

__device__ __forceinline__ unsigned hcpf_smem_addr(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void hcpf_ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                                 unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void hcpf_ldmatrix_x2(unsigned& r0, unsigned& r1, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

__device__ __forceinline__ void hcpf_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int Groups>
__device__ __forceinline__ void hcpf_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" : : "n"(Groups) : "memory");
}

__device__ __forceinline__ void hcpf_mma_fp8_e4m3(float& c0, float& c1, float& c2, float& c3,
                                                  unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                                  unsigned b0, unsigned b1) {
#if __CUDA_ARCH__ >= 1200
    const unsigned unit_sc = 0x7f7f7f7fu;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(unit_sc), "r"(unit_sc));
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ int hcpf_swz128(int row, int seg16) {
    return row * 128 + ((seg16 ^ (row & 7)) << 4);
}

__device__ __forceinline__ int hcpf_swz256(int row, int seg16) {
    return row * 256 + ((seg16 ^ (row & 7)) << 4);
}

__device__ __forceinline__ uint32_t hcpf_pack_fp8x4(float a, float b, float c, float d) {
    const uint16_t lo = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
    const uint16_t hi = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

#endif  // __CUDA_ARCH__ >= 890

// Track D1 Fused FP8-TC HC Prefill Kernel V3 (Blackwell sm_120a + Ada sm_89):
// Fuses silu(hc_lo/4) + FP8 quantize + W_up[8192,256] FP8-TC GEMM + gr_pre_gated_mix
// (0.25 * sum_{c=0..3} xn_bf16[t,c,d] * sigmoid(gate[t,c,d])) into ONE launch!
// Tile: BT=64 tokens x BD=64 hidden dims x BK=128 (ONLY 2 K-steps/c, 8 total steps across c=0..3!),
// 8 warps = 4M (16 tokens/warp) x 2N (32 hidden/warp = 4 x n8), 256 CTAs @ B=512 (98.5% wave efficiency on 26 SMs!).
// - Overlaps 128B-coalesced cp.async16 of xn_bf16[c] directly behind ks=0 FP8-TC MMA (ZERO extra barriers!).
// - Computes C = lo_fp8[64,256] @ W_up[c,64,256]^T so BF16x2 SMEM reads of xn are 32-bit aligned, 0 bank conflict!
// - SMEM: lo_fp8 (16 KiB) + W[2][64x128] (16 KiB) + xn[64][72] (9 KiB) + lo_sc (256 B) = 41.25 KiB -> 2 CTAs/SM!
// - Epilogue: 128B-coalesced float4 (mixed_f32) and uint2 (mixed_bf16) stores!
template <bool DiscardXnL2>
__global__ void __launch_bounds__(256, 2)
hc_up_silu_mix_prefill_fp8_tc_kernel(const uint8_t* __restrict__ up_data,
                                     const float* __restrict__ up_scales,
                                     const float* __restrict__ hc_lo_f32,
                                     const uint16_t* __restrict__ xn_bf16,
                                     float* __restrict__ mixed_f32,
                                     uint16_t* __restrict__ mixed_bf16,
                                     uint32_t batch) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kLo = 256u;

    const uint32_t d0 = blockIdx.x * 64u;
    const uint32_t b0 = blockIdx.y * 64u;
    if (b0 >= batch) return;
    const uint32_t tc = (batch - b0 < 64u) ? (batch - b0) : 64u;

    struct PipeSmem {
        alignas(128) uint8_t lo_fp8[64 * 256];  // 16384 B
        alignas(128) uint8_t w[2][64 * 128];    // 16384 B
        alignas(16) uint16_t xn[64][72];        //  9216 B (144 B/row -> 16B-aligned for cp.async16!)
        alignas(16) float lo_sc[64];            //   256 B
    };
    struct EpiSmem {
        float out[64][68];                      // 17408 B <= 42240 B
    };
    static_assert(sizeof(EpiSmem) <= sizeof(PipeSmem), "HC prefill epilogue fits inside pipeline SMEM");
    __shared__ union {
        PipeSmem pipe;
        EpiSmem epi;
    } smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mg = lane >> 2;
    const int mc = lane & 3;
    const int wm = warp >> 1;  // 0..3 -> 16 tokens/warp
    const int wn = warp & 1;   // 0..1 -> 32 hidden/warp (4 x n8)
    const int wm_base = wm * 16;
    const int wn_base = wn * 32;

    // Async weight + xn_bf16 stagers:
    // 256 threads = 32 rows x 8 segs of 16B (exact 128B row!), each thread loads 2 rows (r and r+32)!
    const int lr = tid >> 3;  // 0..31
    const int lc = tid & 7;   // 0..7 (8 contiguous lanes = exact 128B cacheline!)
    const uint64_t pol_norm = l2::policy<l2::Evict::normal>();
    const uint64_t pol_first = l2::policy<l2::Evict::first>();

    auto stage_w_nocommit = [&](int stage, int step) {
        const uint32_t c_s = static_cast<uint32_t>(step >> 1);
        const uint32_t ks_s = static_cast<uint32_t>(step & 1);
        const size_t base_r0 = static_cast<size_t>(c_s * kHidden + d0 + static_cast<uint32_t>(lr)) * kLo
                             + static_cast<size_t>(ks_s) * 128u + static_cast<size_t>(lc) * 16u;
        const size_t base_r1 = base_r0 + static_cast<size_t>(32u) * kLo;
        l2::cp_async16<l2::Evict::normal>(smem.pipe.w[stage] + hcpf_swz128(lr, lc), up_data + base_r0, pol_norm);
        l2::cp_async16<l2::Evict::normal>(smem.pipe.w[stage] + hcpf_swz128(lr + 32, lc), up_data + base_r1, pol_norm);
    };
    auto stage_xn_nocommit = [&](uint32_t c_s) {
        const int r0 = lr;
        const int r1 = lr + 32;
        const uint16_t* p0 = xn_bf16 + (static_cast<size_t>(b0 + static_cast<uint32_t>(r0)) * 4u + c_s) * kHidden + d0 + lc * 8;
        const uint16_t* p1 = xn_bf16 + (static_cast<size_t>(b0 + static_cast<uint32_t>(r1)) * 4u + c_s) * kHidden + d0 + lc * 8;
        l2::cp_async16_z<l2::Evict::first>(&smem.pipe.xn[r0][lc * 8], p0, (static_cast<uint32_t>(r0) < tc) ? 16 : 0, pol_first);
        l2::cp_async16_z<l2::Evict::first>(&smem.pipe.xn[r1][lc * 8], p1, (static_cast<uint32_t>(r1) < tc) ? 16 : 0, pol_first);
    };

    // Kick off W[c=0, ks=0] and W[c=0, ks=1]+xn[c=0] immediately so they overlap with Phase 1 silu+quant!
    stage_w_nocommit(0, 0);
    hcpf_cp_commit();
    stage_w_nocommit(1, 1);
    stage_xn_nocommit(0u);
    hcpf_cp_commit();

    // Phase 1: Fused silu(hc_lo / 4) + rowwise FP8-E4M3 quantize into swizzled SMEM (8 tokens/warp).
    {
        const int seg = lane >> 1;   // 0..15
        const int half = lane & 1;   // 0..1
#pragma unroll
        for (int ti = 0; ti < 8; ++ti) {
            const int t = warp * 8 + ti;
            uint8_t* dst_ptr = smem.pipe.lo_fp8 + hcpf_swz256(t, seg) + (half << 3);
            if (static_cast<uint32_t>(t) < tc) {
                const float* row_in = hc_lo_f32 + static_cast<size_t>(b0 + static_cast<uint32_t>(t)) * kLo + lane * 8;
                const float4 f0 = *reinterpret_cast<const float4*>(row_in);
                const float4 f1 = *reinterpret_cast<const float4*>(row_in + 4);
                auto silu4 = [](float v) -> float {
                    const float x = v * 0.25f;
                    return x / (1.0f + expf(-x));
                };
                const float s0 = silu4(f0.x), s1 = silu4(f0.y), s2 = silu4(f0.z), s3 = silu4(f0.w);
                const float s4 = silu4(f1.x), s5 = silu4(f1.y), s6 = silu4(f1.z), s7 = silu4(f1.w);
                float amax = fmaxf(fmaxf(fabsf(s0), fabsf(s1)), fmaxf(fabsf(s2), fabsf(s3)));
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(s4), fabsf(s5)), fmaxf(fabsf(s6), fabsf(s7))));
                amax = warp_max(amax);
                const float sc = (amax > 0.0f) ? fmaxf(amax * (1.0f / 448.0f), 1e-30f) : 1.0f;
                const float inv = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
                if (lane == 0) smem.pipe.lo_sc[t] = sc;
                const uint2 packed = make_uint2(hcpf_pack_fp8x4(s0 * inv, s1 * inv, s2 * inv, s3 * inv),
                                                hcpf_pack_fp8x4(s4 * inv, s5 * inv, s6 * inv, s7 * inv));
                *reinterpret_cast<uint2*>(dst_ptr) = packed;
            } else {
                if (lane == 0) smem.pipe.lo_sc[t] = 0.0f;
                *reinterpret_cast<uint2*>(dst_ptr) = make_uint2(0u, 0u);
            }
        }
    }

    const int t0 = wm_base + mg;
    const int t1 = t0 + 8;
    const bool warp_active = (static_cast<uint32_t>(wm_base) < tc);
    const bool t0_valid = (static_cast<uint32_t>(t0) < tc);
    const bool t1_valid = (static_cast<uint32_t>(t1) < tc);

    float mix_acc[4][4] = {};

    // Phase 2: Stream over c = 0..3 (ONLY 2 BK=128 steps per c -> 16 barriers total, xn 100% hidden behind ks=0 MMA!)
#pragma unroll 1
    for (uint32_t c = 0u; c < 4u; ++c) {
        float g_acc[4][4] = {};

        // --- ks = 0 (K = 0..127, stage = 0) ---
        hcpf_cp_wait<1>();
        __syncthreads();
        const float sc0 = t0_valid ? smem.pipe.lo_sc[t0] : 0.0f;
        const float sc1 = t1_valid ? smem.pipe.lo_sc[t1] : 0.0f;
        if (warp_active) {
            const uint8_t* ws_p = smem.pipe.w[0];
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                unsigned a0, a1, a2, a3;
                const int ar = wm_base + (lane & 15);
                const int aseg = kk * 2 + (lane >> 4);
                hcpf_ldmatrix_x4(a0, a1, a2, a3, hcpf_smem_addr(smem.pipe.lo_fp8 + hcpf_swz256(ar, aseg)));
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int br = wn_base + nt * 8 + (lane & 7);
                    const int bseg = kk * 2 + ((lane >> 3) & 1);
                    unsigned b0_r, b1_r;
                    hcpf_ldmatrix_x2(b0_r, b1_r, hcpf_smem_addr(ws_p + hcpf_swz128(br, bseg)));
                    hcpf_mma_fp8_e4m3(g_acc[nt][0], g_acc[nt][1], g_acc[nt][2], g_acc[nt][3],
                                      a0, a1, a2, a3, b0_r, b1_r);
                }
            }
        }
        __syncthreads();
        if (c + 1u < 4u) {
            stage_w_nocommit(0, static_cast<int>((c + 1u) * 2u));
            hcpf_cp_commit();
        }

        // --- ks = 1 (K = 128..255, stage = 1; xn[c] arrived in this SAME cp.async group!) ---
        if (c + 1u < 4u) hcpf_cp_wait<1>();
        else hcpf_cp_wait<0>();
        __syncthreads();
        if constexpr (DiscardXnL2) {
            // xn[c] cp.async reads are guaranteed complete! Discard the 64 exact 128B cachelines from L2!
            if (lc == 0) {
                if (static_cast<uint32_t>(lr) < tc) {
                    l2::discard_l2_128B(xn_bf16 + (static_cast<size_t>(b0 + static_cast<uint32_t>(lr)) * 4u + c) * kHidden + d0);
                }
                if (static_cast<uint32_t>(lr + 32) < tc) {
                    l2::discard_l2_128B(xn_bf16 + (static_cast<size_t>(b0 + static_cast<uint32_t>(lr + 32)) * 4u + c) * kHidden + d0);
                }
            }
        }
        if (warp_active) {
            const uint8_t* ws_p = smem.pipe.w[1];
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                unsigned a0, a1, a2, a3;
                const int ar = wm_base + (lane & 15);
                const int aseg = 8 + kk * 2 + (lane >> 4);
                hcpf_ldmatrix_x4(a0, a1, a2, a3, hcpf_smem_addr(smem.pipe.lo_fp8 + hcpf_swz256(ar, aseg)));
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int br = wn_base + nt * 8 + (lane & 7);
                    const int bseg = kk * 2 + ((lane >> 3) & 1);
                    unsigned b0_r, b1_r;
                    hcpf_ldmatrix_x2(b0_r, b1_r, hcpf_smem_addr(ws_p + hcpf_swz128(br, bseg)));
                    hcpf_mma_fp8_e4m3(g_acc[nt][0], g_acc[nt][1], g_acc[nt][2], g_acc[nt][3],
                                      a0, a1, a2, a3, b0_r, b1_r);
                }
            }

            // Fuse xn_bf16[c] * sigmoid(gate) directly from SMEM (32-bit aligned BF16x2 loads, 0 bank conflicts!)
            const float* ws_c = up_scales + c * kHidden + d0 + wn_base + mc * 2;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int d_col = wn_base + nt * 8 + mc * 2;
                const float2 ws = *reinterpret_cast<const float2*>(ws_c + nt * 8);
                if (t0_valid) {
                    const uint32_t xb0 = *reinterpret_cast<const uint32_t*>(&smem.pipe.xn[t0][d_col]);
                    const float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xb0));
                    mix_acc[nt][0] = fmaf(xf0.x, 1.0f / (1.0f + expf(-(g_acc[nt][0] * ws.x * sc0))), mix_acc[nt][0]);
                    mix_acc[nt][1] = fmaf(xf0.y, 1.0f / (1.0f + expf(-(g_acc[nt][1] * ws.y * sc0))), mix_acc[nt][1]);
                }
                if (t1_valid) {
                    const uint32_t xb1 = *reinterpret_cast<const uint32_t*>(&smem.pipe.xn[t1][d_col]);
                    const float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xb1));
                    mix_acc[nt][2] = fmaf(xf1.x, 1.0f / (1.0f + expf(-(g_acc[nt][2] * ws.x * sc1))), mix_acc[nt][2]);
                    mix_acc[nt][3] = fmaf(xf1.y, 1.0f / (1.0f + expf(-(g_acc[nt][3] * ws.y * sc1))), mix_acc[nt][3]);
                }
            }
        }
        __syncthreads();
        if (c + 1u < 4u) {
            stage_w_nocommit(1, static_cast<int>((c + 1u) * 2u + 1u));
            stage_xn_nocommit(c + 1u);
            hcpf_cp_commit();
        }
    }

    // Phase 3: 128B-coalesced epilogue write of 0.25f * mix_acc via dead pipeline SMEM!
    if (warp_active) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int d_col = wn_base + nt * 8 + mc * 2;
            if (t0_valid) {
                smem.epi.out[t0][d_col] = mix_acc[nt][0] * 0.25f;
                smem.epi.out[t0][d_col + 1] = mix_acc[nt][1] * 0.25f;
            }
            if (t1_valid) {
                smem.epi.out[t1][d_col] = mix_acc[nt][2] * 0.25f;
                smem.epi.out[t1][d_col + 1] = mix_acc[nt][3] * 0.25f;
            }
        }
    }
    __syncthreads();

    const uint32_t t_base = static_cast<uint32_t>(tid) >> 4;  // 0..15
    const uint32_t vec4 = static_cast<uint32_t>(tid) & 15u;   // 0..15 (16 x float4 = 64 floats = 256B coalesced!)
    for (uint32_t t = t_base; t < tc; t += 16u) {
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
    (void) up_data; (void) up_scales; (void) hc_lo_f32; (void) xn_bf16;
    (void) mixed_f32; (void) mixed_bf16; (void) batch;
    __trap();
#endif
}

// L2-hot single-pass BF16 [batch, 2048] -> rowwise FP8-E4M3 + scale quantizer (with optional L2 discard of temp BF16).
template <bool DiscardSrcL2>
__global__ void __launch_bounds__(256, 4)
hc_quant_bf16_2048_to_fp8_l2_kernel(const uint16_t* __restrict__ src_bf16,
                                    uint8_t* __restrict__ dst_fp8,
                                    float* __restrict__ dst_scales) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;  // 0..255, each owns 8 contiguous BF16 (16B); 8 lanes = 128B line!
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
    amax = warp_max(amax);
    __shared__ float sm[8];
    if ((tid & 31u) == 0u) sm[tid >> 5] = amax;
    __syncthreads();
    if (tid < 32u) {
        float m = warp_max((tid < 8u) ? sm[tid] : 0.0f);
        if (tid == 0u) sm[0] = m;
    }
    __syncthreads();
    const float rmax = sm[0];
    const float sc = (rmax > 0.0f) ? fmaxf(rmax * (1.0f / 448.0f), 1e-30f) : 1.0f;
    const float inv = (rmax > 0.0f) ? (1.0f / sc) : 0.0f;
    if (tid == 0u) dst_scales[row] = sc;

    const uint2 packed = make_uint2(hcpf_pack_fp8x4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv),
                                    hcpf_pack_fp8x4(f2.x * inv, f2.y * inv, f3.x * inv, f3.y * inv));
    *reinterpret_cast<uint2*>(dst_fp8 + static_cast<size_t>(row) * 2048u + tid * 8u) = packed;
#else
    (void) src_bf16; (void) dst_fp8; (void) dst_scales;
    __trap();
#endif
}

}  // namespace

bool prefill_hc_fp8tc_enabled() {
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
    if (s_cc < 89) return false;
    if (const char* env_v = std::getenv("EXTENSA_PREFILL_HC_FP8TC"); env_v && env_v[0] != '\0') {
        return std::atoi(env_v) != 0;
    }
    return false;  // Opt-in: live 8.4K RTX 5060 A/B showed cublasLt FP8 HC faster by ~25-36 ms
}

bool hc_up_silu_mix_quant_prefill_fp8_tc(const Fp8Matrix& up,
                                         const float* hc_lo_f32_dev,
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
        err = "hc_up_silu_mix_quant_prefill_fp8_tc: requires hidden=2048, hc=4, up=[8192,256]";
        return false;
    }
    if (up.is_nvfp4() || up.is_q6_256() || up.bf16_ref != nullptr) {
        err = "hc_up_silu_mix_quant_prefill_fp8_tc: requires native FP8 up weights";
        return false;
    }
    const bool want_fp8 = (mixed_fp8_dev != nullptr && mixed_scales_dev != nullptr);
    const bool using_tmp_bf16 = want_fp8 && (mixed_bf16_dev == nullptr);
    uint16_t* bf16_dst = using_tmp_bf16 ? tmp_mixed_bf16_dev : mixed_bf16_dev;
    if (want_fp8 && bf16_dst == nullptr) {
        err = "hc_up_silu_mix_quant_prefill_fp8_tc: tmp_mixed_bf16_dev required when mixed_fp8_dev is set without mixed_bf16_dev";
        return false;
    }

    auto cs = static_cast<cudaStream_t>(stream);
    const dim3 grid(32u, (batch + 63u) / 64u);
    const bool do_discard = discard_xn_l2 && prefill_l2_discard_enabled();
    if (do_discard) {
        hc_up_silu_mix_prefill_fp8_tc_kernel<true><<<grid, 256u, 0, cs>>>(
            up.data, up.row_scales, hc_lo_f32_dev, xn_bf16_dev, mixed_f32_dev, bf16_dst, batch);
    } else {
        hc_up_silu_mix_prefill_fp8_tc_kernel<false><<<grid, 256u, 0, cs>>>(
            up.data, up.row_scales, hc_lo_f32_dev, xn_bf16_dev, mixed_f32_dev, bf16_dst, batch);
    }
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("hc_up_silu_mix_prefill_fp8_tc_kernel: ") + cudaGetErrorString(ce);
        return false;
    }

    if (want_fp8) {
        if (using_tmp_bf16 && do_discard) {
            hc_quant_bf16_2048_to_fp8_l2_kernel<true><<<batch, 256u, 0, cs>>>(bf16_dst, mixed_fp8_dev, mixed_scales_dev);
        } else {
            hc_quant_bf16_2048_to_fp8_l2_kernel<false><<<batch, 256u, 0, cs>>>(bf16_dst, mixed_fp8_dev, mixed_scales_dev);
        }
        ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            err = std::string("hc_quant_bf16_2048_to_fp8_l2_kernel: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    return true;
}

// =============================================================================
// Wave 2 Deliverable 1: 2-Stage Exact Clustered Cauchy-Schwarz lm_head + SpecVocab
// =============================================================================
namespace {

enum class Q6LayoutKind : int { Raw = 0, Hi4Lo2 = 1, Hi3Lo3 = 2 };

struct Q6ViewDev {
    const uint8_t* blocks{nullptr};
    const void* p0{nullptr};
    const void* p1{nullptr};
    const float* r_scales{nullptr};
    uint32_t rows{0};
    uint32_t cols{0};
    Q6LayoutKind layout{Q6LayoutKind::Raw};
};

Q6ViewDev make_q6_view(const Q6Matrix& w) {
    Q6ViewDev v{};
    v.blocks = w.blocks;
    v.r_scales = w.row_scales;
    v.rows = w.rows;
    v.cols = w.cols;
    uint32_t total_rows = 0u;
    bool is_hi3 = false;
    const uint16_t* r_err = nullptr;
    if (lookup_q6_bitplane_info(w, total_rows, is_hi3, r_err)) {
        const uint32_t nblk = w.cols >> 10;
        if (is_hi3) {
            v.layout = Q6LayoutKind::Hi3Lo3;
            v.p0 = w.blocks;
            v.p1 = w.blocks + static_cast<size_t>(total_rows) * nblk * sizeof(Q6Hi3ScreenBlock1024Pod);
        } else {
            v.layout = Q6LayoutKind::Hi4Lo2;
            v.p0 = w.blocks;
            v.p1 = w.blocks + static_cast<size_t>(total_rows) * nblk * sizeof(Q6ScreenBlock1024Pod);
        }
    } else {
        v.layout = Q6LayoutKind::Raw;
    }
    return v;
}

// Unpack 16 Q6 weights for a single (row, blk, p, sub, c) using the EXACT same q6_*_h2_unpack as TC MMA!
template <Q6LayoutKind Layout>
__device__ __forceinline__ void q6_unpack_chunk16_f32(const Q6ViewDev& wv,
                                                      uint32_t row,
                                                      uint32_t blk,
                                                      uint32_t p,
                                                      uint32_t sub,
                                                      uint32_t c,
                                                      float r_scale,
                                                      float (&out16)[16]) {
    const uint32_t nblk = wv.cols >> 10;
    const size_t bidx = static_cast<size_t>(row) * nblk + blk;
    uint32_t h2[8];
    if constexpr (Layout == Q6LayoutKind::Raw) {
        const auto* bp = reinterpret_cast<const Q6Block1024Pod*>(wv.blocks) + bidx;
        const uint2 hi_ab = bp->hi_pair[p * 4u + c];
        const uint32_t hi = sub ? hi_ab.y : hi_ab.x;
        const uint2 lo = bp->lo[p * 8u + sub * 4u + c];
        const uint8_t gsb = bp->gs[p * 4u + sub * 2u + (c >> 1)];
        const __half2 sc = __half2half2(__half(fp8_e4m3_to_halfraw(gsb)));
        h2[0] = q6_h2_unpack(lo.x,        hi << 4,  sc);
        h2[1] = q6_h2_unpack(lo.x >> 4,   hi << 2,  sc);
        h2[2] = q6_h2_unpack(lo.x >> 8,   hi,       sc);
        h2[3] = q6_h2_unpack(lo.x >> 12,  hi >> 2,  sc);
        h2[4] = q6_h2_unpack(lo.y,        hi >> 4,  sc);
        h2[5] = q6_h2_unpack(lo.y >> 4,   hi >> 6,  sc);
        h2[6] = q6_h2_unpack(lo.y >> 8,   hi >> 8,  sc);
        h2[7] = q6_h2_unpack(lo.y >> 12,  hi >> 10, sc);
    } else if constexpr (Layout == Q6LayoutKind::Hi4Lo2) {
        const auto* bp = reinterpret_cast<const Q6ScreenBlock1024Pod*>(wv.p0) + bidx;
        const auto* lp = reinterpret_cast<const Q6Lo2Block1024Pod*>(wv.p1) + bidx;
        const uint2 hi4 = bp->hi4[p * 8u + sub * 4u + c];
        const uint2 lo2_ab = lp->lo2_pair[p * 4u + c];
        const uint32_t lo2 = sub ? lo2_ab.y : lo2_ab.x;
        const uint8_t gsb = bp->gs[p * 4u + sub * 2u + (c >> 1)];
        const __half2 sc = __half2half2(__half(fp8_e4m3_to_halfraw(gsb)));
        h2[0] = q6_bp_h2_unpack(hi4.x,       lo2,       sc);
        h2[1] = q6_bp_h2_unpack(hi4.x >> 4,  lo2 >> 2,  sc);
        h2[2] = q6_bp_h2_unpack(hi4.x >> 8,  lo2 >> 4,  sc);
        h2[3] = q6_bp_h2_unpack(hi4.x >> 12, lo2 >> 6,  sc);
        h2[4] = q6_bp_h2_unpack(hi4.y,       lo2 >> 8,  sc);
        h2[5] = q6_bp_h2_unpack(hi4.y >> 4,  lo2 >> 10, sc);
        h2[6] = q6_bp_h2_unpack(hi4.y >> 8,  lo2 >> 12, sc);
        h2[7] = q6_bp_h2_unpack(hi4.y >> 12, lo2 >> 14, sc);
    } else {
        const auto* bp = reinterpret_cast<const Q6Hi3ScreenBlock1024Pod*>(wv.p0) + bidx;
        const auto* lp = reinterpret_cast<const Q6Lo3Block1024Pod*>(wv.p1) + bidx;
        const uint2 hi2_ab = bp->hi2_pair[p * 4u + c];
        const uint32_t hi2 = sub ? hi2_ab.y : hi2_ab.x;
        const uint32_t b3 = sub ? (bp->b3_pair[p * 4u + c] >> 8) : bp->b3_pair[p * 4u + c];
        const uint2 lo2_ab = lp->lo2_pair[p * 4u + c];
        const uint32_t lo2 = sub ? lo2_ab.y : lo2_ab.x;
        const uint32_t b2 = sub ? (lp->b2_pair[p * 4u + c] >> 8) : lp->b2_pair[p * 4u + c];
        const uint8_t gsb = bp->gs[p * 4u + sub * 2u + (c >> 1)];
        const __half2 sc = __half2half2(__half(fp8_e4m3_to_halfraw(gsb)));
        h2[0] = q6_hi3lo3_h2_unpack(hi2,       b3,      b2,      lo2,       sc);
        h2[1] = q6_hi3lo3_h2_unpack(hi2 >> 2,  b3 >> 1, b2 >> 1, lo2 >> 2,  sc);
        h2[2] = q6_hi3lo3_h2_unpack(hi2 >> 4,  b3 >> 2, b2 >> 2, lo2 >> 4,  sc);
        h2[3] = q6_hi3lo3_h2_unpack(hi2 >> 6,  b3 >> 3, b2 >> 3, lo2 >> 6,  sc);
        h2[4] = q6_hi3lo3_h2_unpack(hi2 >> 8,  b3 >> 4, b2 >> 4, lo2 >> 8,  sc);
        h2[5] = q6_hi3lo3_h2_unpack(hi2 >> 10, b3 >> 5, b2 >> 5, lo2 >> 10, sc);
        h2[6] = q6_hi3lo3_h2_unpack(hi2 >> 12, b3 >> 6, b2 >> 6, lo2 >> 12, sc);
        h2[7] = q6_hi3lo3_h2_unpack(hi2 >> 14, b3 >> 7, b2 >> 7, lo2 >> 14, sc);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float2 fv = __half22float2(*reinterpret_cast<const __half2*>(&h2[i]));
        out16[2 * i + 0] = fv.x * r_scale;
        out16[2 * i + 1] = fv.y * r_scale;
    }
}

// Dequantize a subset (or contiguous slice) of Q6 rows to FP16 + FP32 squared norm for fast GPU k-means.
template <Q6LayoutKind Layout>
__global__ void __launch_bounds__(128)
q6_cluster_dequant_f16_kernel(Q6ViewDev wv,
                              const int32_t* __restrict__ row_ids,
                              uint32_t base_row,
                              uint32_t n_rows,
                              uint16_t* __restrict__ dst_f16,
                              float* __restrict__ dst_n2) {
    const uint32_t local_r = blockIdx.x;
    if (local_r >= n_rows) return;
    const uint32_t row = (row_ids != nullptr) ? static_cast<uint32_t>(row_ids[base_row + local_r]) : (base_row + local_r);
    const uint32_t tid = threadIdx.x;  // 0..127 -> 64 chunks of 16 weights per 1024-blk
    const uint32_t nblk = wv.cols >> 10;
    const float rsc = wv.r_scales[row];
    uint16_t* out_r = dst_f16 + static_cast<size_t>(local_r) * wv.cols;

    float n2 = 0.0f;
    for (uint32_t blk = 0u; blk < nblk; ++blk) {
        for (uint32_t chk = tid; chk < 64u; chk += 128u) {
            const uint32_t p = chk >> 3;
            const uint32_t sub = (chk >> 2) & 1u;
            const uint32_t c = chk & 3u;
            float vals[16];
            q6_unpack_chunk16_f32<Layout>(wv, row, blk, p, sub, c, rsc, vals);
            const uint32_t col0 = blk * 1024u + p * 128u + sub * 64u + c * 16u;
#pragma unroll
            for (uint32_t i = 0u; i < 16u; i += 2u) {
                n2 = fmaf(vals[i], vals[i], fmaf(vals[i + 1u], vals[i + 1u], n2));
                const __half2 h2 = __floats2half2_rn(fminf(fmaxf(vals[i], -65504.0f), 65504.0f),
                                                     fminf(fmaxf(vals[i + 1u], -65504.0f), 65504.0f));
                *reinterpret_cast<uint32_t*>(out_r + col0 + i) = *reinterpret_cast<const uint32_t*>(&h2);
            }
        }
    }
    n2 = warp_sum(n2);
    __shared__ float s_w[4];
    if ((tid & 31u) == 0u) s_w[tid >> 5] = n2;
    __syncthreads();
    if (tid == 0u && dst_n2 != nullptr) {
        dst_n2[local_r] = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    }
}

// Fast FP16-TC L2 nearest-centroid assignment (16 rows/CTA, 4 warps Split-K across K centroids).
__global__ void __launch_bounds__(128)
q6_cluster_assign_l2_f16_tc_kernel(const uint16_t* __restrict__ rows_f16,
                                   const uint16_t* __restrict__ cent_f16,
                                   const float* __restrict__ cent_n2,
                                   uint32_t n_rows,
                                   uint32_t n_cent,
                                   uint32_t cols,
                                   uint32_t* __restrict__ out_assign) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t row0 = blockIdx.x * 16u;
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const uint32_t r0_s = (r0 < n_rows) ? r0 : (n_rows - 1u);
    const uint32_t r1_s = (r1 < n_rows) ? r1 : (n_rows - 1u);

    __shared__ float s_red[4][16][8];
    __shared__ float s_best_d[16];
    __shared__ uint32_t s_best_c[16];
    if (tid < 16u) {
        s_best_d[tid] = FLT_MAX;
        s_best_c[tid] = 0u;
    }
    __syncthreads();

    const uint32_t k_chunks = cols >> 6;  // 64 cols per step (4 lanes x 16 cols)
    for (uint32_t c0 = 0u; c0 < n_cent; c0 += 8u) {
        const uint32_t cn = (n_cent - c0 < 8u) ? (n_cent - c0) : 8u;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t ks = warp; ks < k_chunks; ks += 4u) {
            const uint32_t col = ks * 64u + c * 16u;
            const uint4* a0p = reinterpret_cast<const uint4*>(rows_f16 + static_cast<size_t>(r0_s) * cols + col);
            const uint4* a1p = reinterpret_cast<const uint4*>(rows_f16 + static_cast<size_t>(r1_s) * cols + col);
            const uint4 a0v0 = a0p[0], a0v1 = a0p[1];
            const uint4 a1v0 = a1p[0], a1v1 = a1p[1];
            uint4 bv0 = make_uint4(0u, 0u, 0u, 0u), bv1 = make_uint4(0u, 0u, 0u, 0u);
            if (g < cn) {
                const uint4* bp = reinterpret_cast<const uint4*>(cent_f16 + static_cast<size_t>(c0 + g) * cols + col);
                bv0 = bp[0];
                bv1 = bp[1];
            }
            mma_m16n8k16_f16(d, a0v0.x, a1v0.x, a0v0.y, a1v0.y, bv0.x, bv0.y);
            mma_m16n8k16_f16(d, a0v0.z, a1v0.z, a0v0.w, a1v0.w, bv0.z, bv0.w);
            mma_m16n8k16_f16(d, a0v1.x, a1v1.x, a0v1.y, a1v1.y, bv1.x, bv1.y);
            mma_m16n8k16_f16(d, a0v1.z, a1v1.z, a0v1.w, a1v1.w, bv1.z, bv1.w);
        }
        const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
        s_red[warp][g][col0] = d[0];
        s_red[warp][g][col1] = d[1];
        s_red[warp][g + 8u][col0] = d[2];
        s_red[warp][g + 8u][col1] = d[3];
        __syncthreads();

        if (tid < 16u && (row0 + tid) < n_rows) {
            float bd = s_best_d[tid];
            uint32_t bc = s_best_c[tid];
            for (uint32_t j = 0u; j < cn; ++j) {
                const float dot = s_red[0][tid][j] + s_red[1][tid][j] + s_red[2][tid][j] + s_red[3][tid][j];
                const float dist = cent_n2[c0 + j] - 2.0f * dot;
                if (dist < bd) {
                    bd = dist;
                    bc = c0 + j;
                }
            }
            s_best_d[tid] = bd;
            s_best_c[tid] = bc;
        }
        __syncthreads();
    }
    if (tid < 16u && (row0 + tid) < n_rows) {
        out_assign[row0 + tid] = s_best_c[tid];
    }
}

__global__ void __launch_bounds__(256)
q6_cluster_accum_means_kernel(const uint16_t* __restrict__ rows_f16,
                              const uint32_t* __restrict__ assign,
                              uint32_t n_rows,
                              uint32_t cols,
                              float* __restrict__ cent_sum,
                              uint32_t* __restrict__ cent_cnt) {
    const uint32_t r = blockIdx.x;
    if (r >= n_rows) return;
    const uint32_t cid = assign[r];
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) atomicAdd(&cent_cnt[cid], 1u);
    const uint16_t* src = rows_f16 + static_cast<size_t>(r) * cols;
    float* dst = cent_sum + static_cast<size_t>(cid) * cols;
    for (uint32_t j = tid; j < cols; j += 256u) {
        atomicAdd(&dst[j], __half2float(__ushort_as_half(src[j])));
    }
}

__global__ void __launch_bounds__(256)
q6_cluster_finalize_means_kernel(const float* __restrict__ cent_sum,
                                 const uint32_t* __restrict__ cent_cnt,
                                 uint32_t n_cent,
                                 uint32_t cols,
                                 uint16_t* __restrict__ cent_f16,
                                 float* __restrict__ cent_n2) {
    const uint32_t cid = blockIdx.x;
    if (cid >= n_cent) return;
    const uint32_t cnt = cent_cnt[cid];
    if (cnt == 0u) return;  // Preserve previous centroid for empty clusters.
    const float inv = 1.0f / static_cast<float>(cnt);
    const uint32_t tid = threadIdx.x;
    const float* src = cent_sum + static_cast<size_t>(cid) * cols;
    uint16_t* dst = cent_f16 + static_cast<size_t>(cid) * cols;
    float n2 = 0.0f;
    for (uint32_t j = tid; j < cols; j += 256u) {
        const float v = src[j] * inv;
        const __half h = __float2half_rn(fminf(fmaxf(v, -65504.0f), 65504.0f));
        const float hv = __half2float(h);
        dst[j] = *reinterpret_cast<const uint16_t*>(&h);
        n2 = fmaf(hv, hv, n2);
    }
    n2 = warp_sum(n2);
    __shared__ float s_w[8];
    if ((tid & 31u) == 0u) s_w[tid >> 5] = n2;
    __syncthreads();
    if (tid < 32u) {
        const float tot = warp_sum((tid < 8u) ? s_w[tid] : 0.0f);
        if (tid == 0u) cent_n2[cid] = tot;
    }
}

// Compute exact Q8 centroid (int8 + FP32 scale) AND exact FP64-accumulated Cauchy-Schwarz radius r_k per cluster!
template <Q6LayoutKind Layout>
__global__ void __launch_bounds__(256)
q6_cluster_build_q8_and_radii_kernel(Q6ViewDev wv,
                                     const uint32_t* __restrict__ offsets,
                                     const int32_t* __restrict__ perm_to_vocab,
                                     uint32_t num_clusters,
                                     int8_t* __restrict__ centroids_q8,
                                     float* __restrict__ centroid_scales,
                                     float* __restrict__ radii) {
    const uint32_t cid = blockIdx.x;
    if (cid >= num_clusters) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t p_beg = offsets[cid];
    const uint32_t p_end = offsets[cid + 1u];
    const uint32_t cnt = p_end - p_beg;
    const uint32_t cols = wv.cols;
    const uint32_t nblk = cols >> 10;

    extern __shared__ float s_cent[];  // cols floats (8 KiB for H=2048)
    for (uint32_t j = tid; j < cols; j += 256u) s_cent[j] = 0.0f;
    __syncthreads();

    if (cnt == 0u) {
        for (uint32_t j = tid; j < cols; j += 256u) {
            centroids_q8[static_cast<size_t>(cid) * cols + j] = 0;
        }
        if (tid == 0u) {
            centroid_scales[cid] = 0.0f;
            radii[cid] = 0.0f;
        }
        return;
    }

    // Pass 1: exact mean of dequantized Q6 rows in cluster `cid`.
    for (uint32_t p = p_beg; p < p_end; ++p) {
        const uint32_t row = static_cast<uint32_t>(perm_to_vocab[p]);
        const float rsc = wv.r_scales[row];
        for (uint32_t blk = 0u; blk < nblk; ++blk) {
            if (tid < 64u) {
                const uint32_t pr = tid >> 3;
                const uint32_t sub = (tid >> 2) & 1u;
                const uint32_t c = tid & 3u;
                float vals[16];
                q6_unpack_chunk16_f32<Layout>(wv, row, blk, pr, sub, c, rsc, vals);
                const uint32_t col0 = blk * 1024u + pr * 128u + sub * 64u + c * 16u;
#pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) s_cent[col0 + i] += vals[i];
            }
        }
        __syncthreads();
    }

    const float inv_cnt = 1.0f / static_cast<float>(cnt);
    float amax = 0.0f;
    for (uint32_t j = tid; j < cols; j += 256u) {
        const float v = s_cent[j] * inv_cnt;
        s_cent[j] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    amax = warp_reduce_max_abs_f32(amax);
    __shared__ float s_w[8];
    if ((tid & 31u) == 0u) s_w[tid >> 5] = amax;
    __syncthreads();
    if (tid < 32u) {
        const float m = warp_reduce_max_abs_f32((tid < 8u) ? s_w[tid] : 0.0f);
        if (tid == 0u) s_w[0] = m;
    }
    __syncthreads();
    const float gmax = s_w[0];
    const bool nz = (gmax > 1e-30f);
    const float c_scale = nz ? (gmax / 127.0f) : 0.0f;
    const float c_inv = nz ? (127.0f / gmax) : 0.0f;
    if (tid == 0u) centroid_scales[cid] = c_scale;

    int8_t* dst_q8 = centroids_q8 + static_cast<size_t>(cid) * cols;
    for (uint32_t j = tid; j < cols; j += 256u) {
        int q = __float2int_rn(fminf(fmaxf(s_cent[j] * c_inv, -127.0f), 127.0f));
        dst_q8[j] = static_cast<int8_t>(q);
        // Replace s_cent[j] with EXACT dequantized Q8 centroid value used in Stage 1!
        s_cent[j] = static_cast<float>(q) * c_scale;
    }
    __syncthreads();

    // Pass 2: exact FP64 residual L2 norm max_{i in C_k} ||w_eff_i - c_eff_k||_2 (+ IEEE-754 safety margin).
    __shared__ double s_d1[8];
    __shared__ double s_d2[8];
    float max_r = 0.0f;
    for (uint32_t p = p_beg; p < p_end; ++p) {
        const uint32_t row = static_cast<uint32_t>(perm_to_vocab[p]);
        const float rsc = wv.r_scales[row];
        double diff_sq = 0.0;
        double w_sq = 0.0;
        for (uint32_t blk = 0u; blk < nblk; ++blk) {
            if (tid < 64u) {
                const uint32_t pr = tid >> 3;
                const uint32_t sub = (tid >> 2) & 1u;
                const uint32_t c = tid & 3u;
                float vals[16];
                q6_unpack_chunk16_f32<Layout>(wv, row, blk, pr, sub, c, rsc, vals);
                const uint32_t col0 = blk * 1024u + pr * 128u + sub * 64u + c * 16u;
#pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) {
                    const double wv_d = static_cast<double>(vals[i]);
                    const double df = wv_d - static_cast<double>(s_cent[col0 + i]);
                    diff_sq += df * df;
                    w_sq += wv_d * wv_d;
                }
            }
        }
        // Reduce diff_sq and w_sq across active threads (0..63).
        for (int off = 16; off > 0; off >>= 1) {
            diff_sq += __shfl_xor_sync(0xffffffffu, diff_sq, off, 32);
            w_sq += __shfl_xor_sync(0xffffffffu, w_sq, off, 32);
        }
        if ((tid & 31u) == 0u) {
            s_d1[tid >> 5] = diff_sq;
            s_d2[tid >> 5] = w_sq;
        }
        __syncthreads();
        if (tid == 0u) {
            const double tot_d = s_d1[0] + s_d1[1];
            const double tot_w = s_d2[0] + s_d2[1];
            // Provably sound bound: accounts for FP32 Stage-1 & Stage-2 accumulation rounding (<= 2e-5 * ||w|| * ||x||).
            const float ri = static_cast<float>(sqrt(tot_d) * 1.0001 + sqrt(tot_w) * 2.5e-5 + 1e-6);
            if (ri > max_r) max_r = ri;
        }
        __syncthreads();
    }
    if (tid == 0u) radii[cid] = max_r;
}

// -----------------------------------------------------------------------------
// Stage 0: Prepare x_f16 (bit-exact with launch_f32_to_f16_vec) + ||x_f16||_2
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
q6_cluster_prep_x_kernel(const float* __restrict__ x,
                         uint16_t* __restrict__ x_f16,
                         float* __restrict__ x_l2,
                         uint32_t* __restrict__ n_tiles_a,
                         uint32_t* __restrict__ n_tiles_b,
                         uint32_t* __restrict__ n_eval_clusters,
                         uint32_t* __restrict__ fallback_flag,
                         uint32_t cols) {
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float* xr = x + static_cast<size_t>(b) * cols;
    uint16_t* dst = x_f16 + static_cast<size_t>(b) * cols;
    float sq = 0.0f;
    for (uint32_t j = tid; j < cols; j += 256u) {
        const uint16_t h_u = f32_to_f16_clamped(xr[j]);
        dst[j] = h_u;
        const float hv = __half2float(__ushort_as_half(h_u));
        sq = fmaf(hv, hv, sq);
    }
    sq = warp_sum(sq);
    __shared__ float sm[8];
    if ((tid & 31u) == 0u) sm[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32u) {
        const float tot = warp_sum((tid < 8u) ? sm[tid] : 0.0f);
        if (tid == 0u) {
            // Bump ||x||_2 slightly by (1 + 1e-5) for IEEE-754 sqrtf rounding safety.
            x_l2[b] = sqrtf(tot) * 1.00001f;
        }
    }
    if (b == 0u && tid == 0u) {
        *n_tiles_a = 0u;
        *n_tiles_b = 0u;
        *n_eval_clusters = 0u;
        *fallback_flag = 0u;
    }
}

__device__ __forceinline__ uint32_t i8x2_lo_to_f16x2(uint32_t u4) {
    const uint32_t raw = ((u4 & 0x000000FFu) | ((u4 & 0x0000FF00u) << 8)) | 0x64006400u;
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&raw), __floats2half2_rn(1152.0f, 1152.0f));
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t i8x2_hi_to_f16x2(uint32_t u4) {
    const uint32_t raw = (((u4 >> 16) & 0x000000FFu) | ((u4 >> 8) & 0x00FF0000u)) | 0x64006400u;
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&raw), __floats2half2_rn(1152.0f, 1152.0f));
    return *reinterpret_cast<const uint32_t*>(&h);
}

// Stage 1: Score C Q8 centroids against x_f16 [batch, cols] via FP16 TC -> exact upper bounds U_k(b)!
// Grid: ceil(C / 16), Block: 128 (4 warps Split-K). ~0.03 ms for C=4096, H=2048, B=8!
template <bool StreamHints>
__global__ void __launch_bounds__(128, 4)
q6_cluster_stage1_centroids_kernel(const int8_t* __restrict__ centroids_q8,
                                   const float* __restrict__ centroid_scales,
                                   const float* __restrict__ radii,
                                   const uint16_t* __restrict__ x_f16,
                                   const float* __restrict__ x_l2,
                                   float* __restrict__ cluster_ub,
                                   uint32_t batch,
                                   uint32_t num_clusters,
                                   uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    const uint32_t c_base = blockIdx.x * 16u;
    const uint32_t k0 = c_base + g;
    const uint32_t k1 = c_base + g + 8u;
    const bool k0_ok = (k0 < num_clusters);
    const bool k1_ok = (k1 < num_clusters);
    const uint32_t k0_s = k0_ok ? k0 : (num_clusters - 1u);
    const uint32_t k1_s = k1_ok ? k1 : (num_clusters - 1u);
    const uint64_t pol = stream_evict_policy<StreamHints>();

    const int8_t* ptr0 = centroids_q8 + static_cast<size_t>(k0_s) * cols;
    const int8_t* ptr1 = centroids_q8 + static_cast<size_t>(k1_s) * cols;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t k_steps = cols >> 6;
    for (uint32_t ks = warp; ks < k_steps; ks += 4u) {
        const uint32_t col = ks * 64u + c * 16u;
        const uint4 w0 = ld_w_u4<StreamHints>(ptr0 + col, pol);
        const uint4 w1 = ld_w_u4<StreamHints>(ptr1 + col, pol);
        uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
        if (g < batch) {
            const uint4* xp = reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(g) * cols + col);
            xv0 = xp[0];
            xv1 = xp[1];
        }
        const uint32_t u0x = w0.x ^ 0x80808080u, u1x = w1.x ^ 0x80808080u;
        mma_m16n8k16_f16(d, i8x2_lo_to_f16x2(u0x), i8x2_lo_to_f16x2(u1x),
                            i8x2_hi_to_f16x2(u0x), i8x2_hi_to_f16x2(u1x), xv0.x, xv0.y);
        const uint32_t u0y = w0.y ^ 0x80808080u, u1y = w1.y ^ 0x80808080u;
        mma_m16n8k16_f16(d, i8x2_lo_to_f16x2(u0y), i8x2_lo_to_f16x2(u1y),
                            i8x2_hi_to_f16x2(u0y), i8x2_hi_to_f16x2(u1y), xv0.z, xv0.w);
        const uint32_t u0z = w0.z ^ 0x80808080u, u1z = w1.z ^ 0x80808080u;
        mma_m16n8k16_f16(d, i8x2_lo_to_f16x2(u0z), i8x2_lo_to_f16x2(u1z),
                            i8x2_hi_to_f16x2(u0z), i8x2_hi_to_f16x2(u1z), xv1.x, xv1.y);
        const uint32_t u0w = w0.w ^ 0x80808080u, u1w = w1.w ^ 0x80808080u;
        mma_m16n8k16_f16(d, i8x2_lo_to_f16x2(u0w), i8x2_lo_to_f16x2(u1w),
                            i8x2_hi_to_f16x2(u0w), i8x2_hi_to_f16x2(u1w), xv1.z, xv1.w);
    }

    __shared__ float s_red[4][16][8];
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    s_red[warp][g + 8u][col0] = d[2];
    s_red[warp][g + 8u][col1] = d[3];
    __syncthreads();

    if (warp == 0u) {
        if (k0_ok) {
            const float sc0 = centroid_scales[k0];
            const float rad0 = radii[k0];
            if (col0 < batch) {
                const float dot = (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0;
                cluster_ub[static_cast<size_t>(col0) * num_clusters + k0] = fmaf(x_l2[col0], rad0, dot);
            }
            if (col1 < batch) {
                const float dot = (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0;
                cluster_ub[static_cast<size_t>(col1) * num_clusters + k0] = fmaf(x_l2[col1], rad0, dot);
            }
        }
        if (k1_ok) {
            const float sc1 = centroid_scales[k1];
            const float rad1 = radii[k1];
            if (col0 < batch) {
                const float dot = (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1;
                cluster_ub[static_cast<size_t>(col0) * num_clusters + k1] = fmaf(x_l2[col0], rad1, dot);
            }
            if (col1 < batch) {
                const float dot = (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1;
                cluster_ub[static_cast<size_t>(col1) * num_clusters + k1] = fmaf(x_l2[col1], rad1, dot);
            }
        }
    }
}

// Select top-`budget` clusters by batch-normalized max upper bound (1 CTA x 256t, ~3 us!).
// Marks seed_bitmap[] and emits 16-row tile descriptors (p_start, p_end) into seed_tiles[].
__global__ void __launch_bounds__(256)
q6_cluster_select_budget_kernel(const float* __restrict__ cluster_ub,
                                const uint32_t* __restrict__ cluster_offsets,
                                uint32_t batch,
                                uint32_t num_clusters,
                                uint32_t budget,
                                float* __restrict__ norm_scores,
                                uint32_t* __restrict__ seed_bitmap,
                                uint2* __restrict__ out_tiles,
                                uint32_t* __restrict__ out_n_tiles,
                                uint32_t* __restrict__ out_n_clusters) {
    const uint32_t tid = threadIdx.x;
    const uint32_t bmp_words = (num_clusters + 31u) >> 5;
    for (uint32_t w = tid; w < bmp_words; w += 256u) seed_bitmap[w] = 0u;

    __shared__ float s_bmax[8];
    __shared__ float s_w[8];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_n_tiles;
    __shared__ uint32_t s_n_cl;
    if (tid == 0u) {
        s_n_tiles = 0u;
        s_n_cl = 0u;
    }

    // 1. Per-batch max U_k(b) using Blackwell REDUX.MAX.
    for (uint32_t b = 0u; b < batch; ++b) {
        const float* ub_b = cluster_ub + static_cast<size_t>(b) * num_clusters;
        float mx = -FLT_MAX;
        for (uint32_t k = tid; k < num_clusters; k += 256u) mx = fmaxf(mx, ub_b[k]);
        mx = warp_reduce_max_f32(mx);
        if ((tid & 31u) == 0u) s_w[tid >> 5] = mx;
        __syncthreads();
        if (tid < 32u) {
            const float bm = warp_reduce_max_f32((tid < 8u) ? s_w[tid] : -FLT_MAX);
            if (tid == 0u) s_bmax[b] = bm;
        }
        __syncthreads();
    }

    // 2. Batch-normalized max score per cluster: max_b (U_k(b) - max_ub[b]) <= 0.0f.
    float lo = FLT_MAX;
    float hi = -FLT_MAX;
    for (uint32_t k = tid; k < num_clusters; k += 256u) {
        float best = -FLT_MAX;
        for (uint32_t b = 0u; b < batch; ++b) {
            best = fmaxf(best, cluster_ub[static_cast<size_t>(b) * num_clusters + k] - s_bmax[b]);
        }
        norm_scores[k] = best;
        lo = fminf(lo, best);
        hi = fmaxf(hi, best);
    }
    // Find global min/max of norm_scores.
    float hi_w = warp_reduce_max_f32(hi);
    float lo_w = -warp_reduce_max_f32(-lo);
    if ((tid & 31u) == 0u) s_w[tid >> 5] = hi_w;
    __syncthreads();
    if (tid < 32u) {
        const float m = warp_reduce_max_f32((tid < 8u) ? s_w[tid] : -FLT_MAX);
        if (tid == 0u) s_bmax[0] = m;
    }
    __syncthreads();
    if ((tid & 31u) == 0u) s_w[tid >> 5] = -lo_w;
    __syncthreads();
    if (tid < 32u) {
        const float m = warp_reduce_max_f32((tid < 8u) ? s_w[tid] : -FLT_MAX);
        if (tid == 0u) s_bmax[1] = -m;
    }
    __syncthreads();

    const float g_hi = s_bmax[0];
    const float g_lo = s_bmax[1];
    const float span = g_hi - g_lo;
    const uint32_t eff_budget = (budget > num_clusters) ? num_clusters : budget;

    if (eff_budget >= num_clusters || !(span > 1e-12f)) {
        for (uint32_t k = tid; k < eff_budget; k += 256u) {
            atomicOr(&seed_bitmap[k >> 5], 1u << (k & 31u));
            const uint32_t p0 = cluster_offsets[k];
            const uint32_t p1 = cluster_offsets[k + 1u];
            if (p1 > p0) {
                const uint32_t nt = (p1 - p0 + 15u) >> 4;
                const uint32_t base = atomicAdd(&s_n_tiles, nt);
                atomicAdd(&s_n_cl, 1u);
                for (uint32_t t = 0u; t < nt; ++t) {
                    const uint32_t s = p0 + t * 16u;
                    const uint32_t e = (s + 16u < p1) ? (s + 16u) : p1;
                    out_tiles[base + t] = make_uint2(s, e);
                }
            }
        }
        __syncthreads();
        if (tid == 0u) {
            *out_n_tiles = s_n_tiles;
            *out_n_clusters = s_n_cl;
        }
        return;
    }

    // 3. 256-bin histogram to isolate top `eff_budget` clusters in 1 pass.
    s_hist[tid] = 0u;
    __syncthreads();
    const float inv_span = 255.0f / span;
    for (uint32_t k = tid; k < num_clusters; k += 256u) {
        int b_idx = __float2int_rd((norm_scores[k] - g_lo) * inv_span);
        if (b_idx < 0) b_idx = 0;
        if (b_idx > 255) b_idx = 255;
        atomicAdd(&s_hist[b_idx], 1u);
    }
    __syncthreads();

    __shared__ uint32_t s_tbin;
    if (tid == 0u) {
        uint32_t acc = 0u;
        uint32_t tb = 0u;
        for (int b_idx = 255; b_idx >= 0; --b_idx) {
            const uint32_t c = s_hist[b_idx];
            if (acc + c >= eff_budget) {
                tb = static_cast<uint32_t>(b_idx);
                s_rem = eff_budget - acc;
                break;
            }
            acc += c;
        }
        s_tbin = tb;
    }
    __syncthreads();

    const uint32_t tbin = s_tbin;
    for (uint32_t k = tid; k < num_clusters; k += 256u) {
        int b_idx = __float2int_rd((norm_scores[k] - g_lo) * inv_span);
        if (b_idx < 0) b_idx = 0;
        if (b_idx > 255) b_idx = 255;
        bool take = (static_cast<uint32_t>(b_idx) > tbin);
        if (static_cast<uint32_t>(b_idx) == tbin) {
            const uint32_t prev = atomicSub(&s_rem, 1u);
            if (prev > 0u && prev <= eff_budget) take = true;
        }
        if (take) {
            atomicOr(&seed_bitmap[k >> 5], 1u << (k & 31u));
            const uint32_t p0 = cluster_offsets[k];
            const uint32_t p1 = cluster_offsets[k + 1u];
            if (p1 > p0) {
                const uint32_t nt = (p1 - p0 + 15u) >> 4;
                const uint32_t base = atomicAdd(&s_n_tiles, nt);
                atomicAdd(&s_n_cl, 1u);
                for (uint32_t t = 0u; t < nt; ++t) {
                    const uint32_t s = p0 + t * 16u;
                    const uint32_t e = (s + 16u < p1) ? (s + 16u) : p1;
                    out_tiles[base + t] = make_uint2(s, e);
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0u) {
        *out_n_tiles = s_n_tiles;
        *out_n_clusters = s_n_cl;
    }
}

// Stage 2A->2B Exact Cauchy-Schwarz Cluster Pruner (1 CTA x 256t, ~3 us!).
// Copies seed top-K into cta_topk slot `num_ctas`, prunes clusters where forall b U_k(b) < L_K(b),
// and triggers automatic 55% safety fallback when too many clusters survive (zero host sync!).
__global__ void __launch_bounds__(256)
q6_cluster_prune_kernel(const float* __restrict__ cluster_ub,
                        const uint32_t* __restrict__ cluster_offsets,
                        const uint32_t* __restrict__ seed_bitmap,
                        const int32_t* __restrict__ seed_ids,
                        const float* __restrict__ seed_vals,
                        uint32_t batch,
                        uint32_t top_k,
                        uint32_t rows,
                        uint32_t num_clusters,
                        uint32_t num_ctas,
                        uint64_t* __restrict__ cta_topk,
                        uint64_t* __restrict__ seed_kth_keys,
                        uint2* __restrict__ surv_tiles,
                        uint32_t* __restrict__ out_n_surv_tiles,
                        uint32_t* __restrict__ io_n_eval_clusters,
                        uint32_t* __restrict__ out_fallback_flag) {
    const uint32_t tid = threadIdx.x;
    __shared__ float s_lk[8];
    __shared__ uint32_t s_n_surv_cl;
    __shared__ uint32_t s_n_surv_tiles;
    if (tid == 0u) {
        s_n_surv_cl = 0u;
        s_n_surv_tiles = 0u;
    }
    if (tid < batch) {
        const int32_t id_k = seed_ids[static_cast<size_t>(tid) * top_k + (top_k - 1u)];
        const float val_k = seed_vals[static_cast<size_t>(tid) * top_k + (top_k - 1u)];
        if (id_k >= 0 && static_cast<uint32_t>(id_k) < rows && !isnan(val_k)) {
            s_lk[tid] = val_k;
            seed_kth_keys[tid] = q6_lmhead_order_key(val_k, static_cast<uint32_t>(id_k));
        } else {
            s_lk[tid] = -FLT_MAX;
            seed_kth_keys[tid] = 0ull;
        }
    }
    __syncthreads();

    // Exact Cauchy-Schwarz prune check: cluster k is pruned iff forall b, U_k(b) < L_K(b).
    for (uint32_t k = tid; k < num_clusters; k += 256u) {
        if ((seed_bitmap[k >> 5] & (1u << (k & 31u))) != 0u) continue;
        bool survive = false;
        for (uint32_t b = 0u; b < batch; ++b) {
            if (cluster_ub[static_cast<size_t>(b) * num_clusters + k] >= s_lk[b]) {
                survive = true;
                break;
            }
        }
        if (survive) {
            const uint32_t p0 = cluster_offsets[k];
            const uint32_t p1 = cluster_offsets[k + 1u];
            if (p1 > p0) {
                const uint32_t nt = (p1 - p0 + 15u) >> 4;
                const uint32_t base = atomicAdd(&s_n_surv_tiles, nt);
                atomicAdd(&s_n_surv_cl, 1u);
                for (uint32_t t = 0u; t < nt; ++t) {
                    const uint32_t s = p0 + t * 16u;
                    const uint32_t e = (s + 16u < p1) ? (s + 16u) : p1;
                    surv_tiles[base + t] = make_uint2(s, e);
                }
            }
        }
    }
    __syncthreads();

    const uint32_t n_surv = s_n_surv_cl;
    const uint32_t n_seed = *io_n_eval_clusters;
    // Safety fallback if surviving non-seed clusters exceed 55% of total clusters.
    const bool do_fallback = (n_surv * 100u > num_clusters * 55u);
    if (tid == 0u) {
        *out_fallback_flag = do_fallback ? 1u : 0u;
        *out_n_surv_tiles = s_n_surv_tiles;
        *io_n_eval_clusters = do_fallback ? num_clusters : (n_seed + n_surv);
    }

    // Write Stage-2A seed top-K into slot `num_ctas` of cta_topk (or zero if fallback runs all rows).
    const uint32_t out_stride_ctas = num_ctas + 1u;
    for (uint32_t idx = tid; idx < batch * top_k; idx += 256u) {
        const uint32_t b = idx / top_k;
        const uint32_t j = idx % top_k;
        uint64_t key = 0ull;
        if (!do_fallback) {
            const int32_t id = seed_ids[idx];
            const float val = seed_vals[idx];
            if (id >= 0 && static_cast<uint32_t>(id) < rows && !isnan(val)) {
                key = q6_lmhead_order_key(val, static_cast<uint32_t>(id));
            }
        }
        cta_topk[(static_cast<size_t>(b) * out_stride_ctas + num_ctas) * top_k + j] = key;
    }
}

// Shared exact 4-warp Split-K Q6 dot-product helper for 16 rows (bit-identical to gemv_q6_lmhead_topk_persistent_kernel!).
template <Q6LayoutKind Layout, bool StreamHints>
__device__ __forceinline__ void q6_eval_pair_mma_f16(const Q6ViewDev& wv,
                                                     uint32_t r0_s,
                                                     uint32_t r1_s,
                                                     const uint16_t* __restrict__ x_f16,
                                                     uint32_t batch,
                                                     uint32_t warp,
                                                     uint32_t g,
                                                     uint32_t c,
                                                     uint64_t pol,
                                                     float (&d)[4]) {
    const uint32_t nblk = wv.cols >> 10;
    d[0] = 0.0f; d[1] = 0.0f; d[2] = 0.0f; d[3] = 0.0f;
    for (uint32_t blk = 0u; blk < nblk; ++blk) {
        const size_t b0 = static_cast<size_t>(r0_s) * nblk + blk;
        const size_t b1 = static_cast<size_t>(r1_s) * nblk + blk;
        uint2 gs0_lane, gs1_lane;
        if constexpr (Layout == Q6LayoutKind::Raw) {
            const auto* bp0 = reinterpret_cast<const Q6Block1024Pod*>(wv.blocks) + b0;
            const auto* bp1 = reinterpret_cast<const Q6Block1024Pod*>(wv.blocks) + b1;
            gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
            gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];
            for (uint32_t p = warp; p < 8u; p += 4u) {
                const uint32_t src_lane = (g << 2) | (p >> 1);
                const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
                const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
                const uint2 hi0_ab = ld_w_u2<StreamHints>(bp0->hi_pair + p * 4u + c, pol);
                const uint2 hi1_ab = ld_w_u2<StreamHints>(bp1->hi_pair + p * 4u + c, pol);
                const uint2 lo0_a = ld_w_u2<StreamHints>(bp0->lo + p * 8u + c, pol);
                const uint2 lo1_a = ld_w_u2<StreamHints>(bp1->lo + p * 8u + c, pol);
                const uint2 lo0_b = ld_w_u2<StreamHints>(bp0->lo + p * 8u + 4u + c, pol);
                const uint2 lo1_b = ld_w_u2<StreamHints>(bp1->lo + p * 8u + 4u + c, pol);
                {
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) {
                        const uint4* xp = reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(g) * wv.cols + blk * 1024u + p * 128u + c * 16u);
                        xv0 = xp[0]; xv1 = xp[1];
                    }
                    const uint32_t sh = (c >> 1) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_chunk16(d, lo0_a, hi0_ab.x, sc0, lo1_a, hi1_ab.x, sc1, xv0, xv1);
                }
                {
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) {
                        const uint4* xp = reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(g) * wv.cols + blk * 1024u + p * 128u + 64u + c * 16u);
                        xv0 = xp[0]; xv1 = xp[1];
                    }
                    const uint32_t sh = (2u + (c >> 1)) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_chunk16(d, lo0_b, hi0_ab.y, sc0, lo1_b, hi1_ab.y, sc1, xv0, xv1);
                }
            }
        } else if constexpr (Layout == Q6LayoutKind::Hi4Lo2) {
            const auto* bp0 = reinterpret_cast<const Q6ScreenBlock1024Pod*>(wv.p0) + b0;
            const auto* bp1 = reinterpret_cast<const Q6ScreenBlock1024Pod*>(wv.p0) + b1;
            const auto* lp0 = reinterpret_cast<const Q6Lo2Block1024Pod*>(wv.p1) + b0;
            const auto* lp1 = reinterpret_cast<const Q6Lo2Block1024Pod*>(wv.p1) + b1;
            gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
            gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];
            for (uint32_t p = warp; p < 8u; p += 4u) {
                const uint32_t src_lane = (g << 2) | (p >> 1);
                const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
                const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
                const uint2 lo0_ab = ld_w_u2<StreamHints>(lp0->lo2_pair + p * 4u + c, pol);
                const uint2 lo1_ab = ld_w_u2<StreamHints>(lp1->lo2_pair + p * 4u + c, pol);
                const uint2 hi0_a = ld_w_u2<StreamHints>(bp0->hi4 + p * 8u + c, pol);
                const uint2 hi1_a = ld_w_u2<StreamHints>(bp1->hi4 + p * 8u + c, pol);
                const uint2 hi0_b = ld_w_u2<StreamHints>(bp0->hi4 + p * 8u + 4u + c, pol);
                const uint2 hi1_b = ld_w_u2<StreamHints>(bp1->hi4 + p * 8u + 4u + c, pol);
                {
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) {
                        const uint4* xp = reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(g) * wv.cols + blk * 1024u + p * 128u + c * 16u);
                        xv0 = xp[0]; xv1 = xp[1];
                    }
                    const uint32_t sh = (c >> 1) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_bp_chunk16(d, hi0_a, lo0_ab.x, sc0, hi1_a, lo1_ab.x, sc1, xv0, xv1);
                }
                {
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) {
                        const uint4* xp = reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(g) * wv.cols + blk * 1024u + p * 128u + 64u + c * 16u);
                        xv0 = xp[0]; xv1 = xp[1];
                    }
                    const uint32_t sh = (2u + (c >> 1)) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_bp_chunk16(d, hi0_b, lo0_ab.y, sc0, hi1_b, lo1_ab.y, sc1, xv0, xv1);
                }
            }
        } else {
            const auto* bp0 = reinterpret_cast<const Q6Hi3ScreenBlock1024Pod*>(wv.p0) + b0;
            const auto* bp1 = reinterpret_cast<const Q6Hi3ScreenBlock1024Pod*>(wv.p0) + b1;
            const auto* lp0 = reinterpret_cast<const Q6Lo3Block1024Pod*>(wv.p1) + b0;
            const auto* lp1 = reinterpret_cast<const Q6Lo3Block1024Pod*>(wv.p1) + b1;
            gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
            gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];
            for (uint32_t p = warp; p < 8u; p += 4u) {
                const uint32_t src_lane = (g << 2) | (p >> 1);
                const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
                const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
                const uint2 hi2_0 = ld_w_u2<StreamHints>(bp0->hi2_pair + p * 4u + c, pol);
                const uint2 hi2_1 = ld_w_u2<StreamHints>(bp1->hi2_pair + p * 4u + c, pol);
                const uint32_t b3_0 = ld_w_u32<StreamHints>(bp0->b3_pair + p * 4u + c, pol);
                const uint32_t b3_1 = ld_w_u32<StreamHints>(bp1->b3_pair + p * 4u + c, pol);
                const uint2 lo2_0 = ld_w_u2<StreamHints>(lp0->lo2_pair + p * 4u + c, pol);
                const uint2 lo2_1 = ld_w_u2<StreamHints>(lp1->lo2_pair + p * 4u + c, pol);
                const uint32_t b2_0 = ld_w_u32<StreamHints>(lp0->b2_pair + p * 4u + c, pol);
                const uint32_t b2_1 = ld_w_u32<StreamHints>(lp1->b2_pair + p * 4u + c, pol);
                {
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) {
                        const uint4* xp = reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(g) * wv.cols + blk * 1024u + p * 128u + c * 16u);
                        xv0 = xp[0]; xv1 = xp[1];
                    }
                    const uint32_t sh = (c >> 1) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_hi3lo3_chunk16(d, hi2_0.x, b3_0, b2_0, lo2_0.x, sc0,
                                             hi2_1.x, b3_1, b2_1, lo2_1.x, sc1, xv0, xv1);
                }
                {
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) {
                        const uint4* xp = reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(g) * wv.cols + blk * 1024u + p * 128u + 64u + c * 16u);
                        xv0 = xp[0]; xv1 = xp[1];
                    }
                    const uint32_t sh = (2u + (c >> 1)) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_hi3lo3_chunk16(d, hi2_0.y, b3_0 >> 8, b2_0 >> 8, lo2_0.y, sc0,
                                             hi2_1.y, b3_1 >> 8, b2_1 >> 8, lo2_1.y, sc1, xv0, xv1);
                }
            }
        }
    }
}

// Persistent 104-CTA Stage-2 exact Q6 tile evaluator + ballot-filtered top-K (shared by Seeds, Survivors & SpecVocab!).
template <Q6LayoutKind Layout, bool Permuted, bool StreamHints>
__global__ void __launch_bounds__(128, 4)
q6_cluster_eval_tiles_topk_kernel(Q6ViewDev wv,
                                  const int32_t* __restrict__ perm_to_vocab,
                                  const uint16_t* __restrict__ x_f16,
                                  const uint2* __restrict__ tiles,
                                  const uint32_t* __restrict__ n_tiles_dev,
                                  const uint64_t* __restrict__ init_thresh_keys,
                                  const uint32_t* __restrict__ fallback_flag_dev,
                                  uint64_t* __restrict__ cta_topk,
                                  uint32_t out_stride_ctas,
                                  uint32_t batch,
                                  uint32_t top_k) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    const uint64_t pol = stream_evict_policy<StreamHints>();

    __shared__ float s_red[4][16][8];
    __shared__ uint64_t s_cand[8][128];
    __shared__ uint32_t s_cnt[8];
    __shared__ uint64_t s_thresh[8];
    __shared__ uint32_t s_need_compact;

    const bool do_fallback = (fallback_flag_dev != nullptr && *fallback_flag_dev != 0u);
    if (tid < 8u) {
        s_cnt[tid] = 0u;
        s_thresh[tid] = (!do_fallback && init_thresh_keys != nullptr && tid < batch) ? init_thresh_keys[tid] : 0ull;
    }
    if (tid == 0u) s_need_compact = 0u;
    __syncthreads();

    const uint32_t n_tiles = do_fallback ? ((wv.rows + 15u) >> 4) : *n_tiles_dev;
    const uint32_t c_lane_mask = 0x11111111u << c;
    const uint32_t lower_lane_mask = (1u << lane) - 1u;

    for (uint32_t ti = blockIdx.x; ti < n_tiles; ti += gridDim.x) {
        uint32_t p0, p1;
        bool r0_ok, r1_ok;
        if (do_fallback) {
            const uint32_t row0 = ti * 16u;
            p0 = row0 + g;
            p1 = row0 + g + 8u;
            r0_ok = (p0 < wv.rows);
            r1_ok = (p1 < wv.rows);
        } else {
            const uint2 tile = tiles[ti];
            p0 = tile.x + g;
            p1 = tile.x + g + 8u;
            r0_ok = (p0 < tile.y);
            r1_ok = (p1 < tile.y);
        }

        uint32_t q6_r0 = 0u, q6_r1 = 0u;
        uint32_t orig_id0 = 0u, orig_id1 = 0u;
        if (do_fallback) {
            q6_r0 = r0_ok ? p0 : (wv.rows - 1u);
            q6_r1 = r1_ok ? p1 : (wv.rows - 1u);
            orig_id0 = r0_ok ? (Permuted ? static_cast<uint32_t>(perm_to_vocab[p0]) : p0) : 0u;
            orig_id1 = r1_ok ? (Permuted ? static_cast<uint32_t>(perm_to_vocab[p1]) : p1) : 0u;
        } else if constexpr (Permuted) {
            q6_r0 = r0_ok ? p0 : (wv.rows - 1u);
            q6_r1 = r1_ok ? p1 : (wv.rows - 1u);
            orig_id0 = r0_ok ? static_cast<uint32_t>(perm_to_vocab[p0]) : 0u;
            orig_id1 = r1_ok ? static_cast<uint32_t>(perm_to_vocab[p1]) : 0u;
        } else {
            orig_id0 = r0_ok ? static_cast<uint32_t>(perm_to_vocab[p0]) : 0u;
            orig_id1 = r1_ok ? static_cast<uint32_t>(perm_to_vocab[p1]) : 0u;
            q6_r0 = r0_ok ? orig_id0 : (wv.rows - 1u);
            q6_r1 = r1_ok ? orig_id1 : (wv.rows - 1u);
        }

        float d[4];
        q6_eval_pair_mma_f16<Layout, StreamHints>(wv, q6_r0, q6_r1, x_f16, batch, warp, g, c, pol, d);

        s_red[warp][g][col0] = d[0];
        s_red[warp][g][col1] = d[1];
        s_red[warp][g + 8u][col0] = d[2];
        s_red[warp][g + 8u][col1] = d[3];
        __syncthreads();

        if (warp == 0u) {
            const float sc0 = r0_ok ? wv.r_scales[q6_r0] : 0.0f;
            const float sc1 = r1_ok ? wv.r_scales[q6_r1] : 0.0f;
            const uint64_t th0 = (col0 < batch) ? s_thresh[col0] : ~0ull;
            const uint64_t th1 = (col1 < batch) ? s_thresh[col1] : ~0ull;

            uint64_t k00 = 0ull, k01 = 0ull, k10 = 0ull, k11 = 0ull;
            bool p00 = false, p01 = false, p10 = false, p11 = false;
            if (r0_ok) {
                if (col0 < batch) {
                    const float v = (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0;
                    k00 = q6_lmhead_order_key(v, orig_id0);
                    p00 = (k00 > th0);
                }
                if (col1 < batch) {
                    const float v = (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0;
                    k01 = q6_lmhead_order_key(v, orig_id0);
                    p01 = (k01 > th1);
                }
            }
            if (r1_ok) {
                if (col0 < batch) {
                    const float v = (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1;
                    k10 = q6_lmhead_order_key(v, orig_id1);
                    p10 = (k10 > th0);
                }
                if (col1 < batch) {
                    const float v = (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1;
                    k11 = q6_lmhead_order_key(v, orig_id1);
                    p11 = (k11 > th1);
                }
            }

            const uint32_t m00 = __ballot_sync(0xffffffffu, p00) & c_lane_mask;
            const uint32_t m10 = __ballot_sync(0xffffffffu, p10) & c_lane_mask;
            const uint32_t m01 = __ballot_sync(0xffffffffu, p01) & c_lane_mask;
            const uint32_t m11 = __ballot_sync(0xffffffffu, p11) & c_lane_mask;
            if ((m00 | m10) && col0 < batch) {
                const uint32_t base = s_cnt[col0];
                const uint32_t n00 = __popc(m00);
                const uint32_t n10 = __popc(m10);
                if (p00) s_cand[col0][base + __popc(m00 & lower_lane_mask)] = k00;
                if (p10) s_cand[col0][base + n00 + __popc(m10 & lower_lane_mask)] = k10;
                if (g == 0u) {
                    const uint32_t nc = base + n00 + n10;
                    s_cnt[col0] = nc;
                    if (nc >= 112u) s_need_compact = 1u;
                }
            }
            if ((m01 | m11) && col1 < batch) {
                const uint32_t base = s_cnt[col1];
                const uint32_t n01 = __popc(m01);
                const uint32_t n11 = __popc(m11);
                if (p01) s_cand[col1][base + __popc(m01 & lower_lane_mask)] = k01;
                if (p11) s_cand[col1][base + n01 + __popc(m11 & lower_lane_mask)] = k11;
                if (g == 0u) {
                    const uint32_t nc = base + n01 + n11;
                    s_cnt[col1] = nc;
                    if (nc >= 112u) s_need_compact = 1u;
                }
            }
        }
        __syncthreads();

        if (s_need_compact) {
            for (uint32_t b = 0u; b < batch; ++b) {
                const uint32_t cnt = s_cnt[b];
                if (cnt > top_k) {
                    if (tid >= cnt) s_cand[b][tid] = 0ull;
                    __syncthreads();
                    bitonic_sort_128_desc_128t(s_cand[b], tid);
                    if (tid == 0u) {
                        s_cnt[b] = top_k;
                        const uint64_t kth = s_cand[b][top_k - 1u];
                        if (kth > s_thresh[b]) s_thresh[b] = kth;
                    }
                    __syncthreads();
                }
            }
            if (tid == 0u) s_need_compact = 0u;
            __syncthreads();
        }
    }

    for (uint32_t b = 0u; b < batch; ++b) {
        const uint32_t cnt = s_cnt[b];
        if (tid >= cnt) s_cand[b][tid] = 0ull;
        __syncthreads();
        bitonic_sort_128_desc_128t(s_cand[b], tid);
        if (tid < top_k) {
            cta_topk[(static_cast<size_t>(b) * out_stride_ctas + blockIdx.x) * top_k + tid] = s_cand[b][tid];
        }
        __syncthreads();
    }
}

bool launch_q6_cluster_eval_tiles(const Q6ViewDev& wv,
                                  bool permuted,
                                  bool use_sh,
                                  uint32_t num_ctas,
                                  const int32_t* perm_to_vocab_dev,
                                  const uint16_t* x_f16_dev,
                                  const uint2* tiles_dev,
                                  const uint32_t* n_tiles_dev,
                                  const uint64_t* init_thresh_keys_dev,
                                  const uint32_t* fallback_flag_dev,
                                  uint64_t* cta_topk_dev,
                                  uint32_t out_stride_ctas,
                                  uint32_t batch,
                                  uint32_t top_k,
                                  cudaStream_t cs,
                                  std::string& err) {
    auto dispatch = [&](auto layout_tag, auto perm_tag, auto sh_tag) -> bool {
        constexpr Q6LayoutKind L = decltype(layout_tag)::value;
        constexpr bool P = decltype(perm_tag)::value;
        constexpr bool SH = decltype(sh_tag)::value;
        q6_cluster_eval_tiles_topk_kernel<L, P, SH><<<num_ctas, 128u, 0, cs>>>(
            wv, perm_to_vocab_dev, x_f16_dev, tiles_dev, n_tiles_dev,
            init_thresh_keys_dev, fallback_flag_dev, cta_topk_dev, out_stride_ctas, batch, top_k);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("q6_cluster_eval_tiles_topk_kernel: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    };
    auto dispatch_p = [&](auto layout_tag) -> bool {
        if (permuted && use_sh)  return dispatch(layout_tag, std::true_type{}, std::true_type{});
        if (permuted && !use_sh) return dispatch(layout_tag, std::true_type{}, std::false_type{});
        if (!permuted && use_sh) return dispatch(layout_tag, std::false_type{}, std::true_type{});
        return dispatch(layout_tag, std::false_type{}, std::false_type{});
    };
    if (wv.layout == Q6LayoutKind::Raw)    return dispatch_p(std::integral_constant<Q6LayoutKind, Q6LayoutKind::Raw>{});
    if (wv.layout == Q6LayoutKind::Hi4Lo2) return dispatch_p(std::integral_constant<Q6LayoutKind, Q6LayoutKind::Hi4Lo2>{});
    return dispatch_p(std::integral_constant<Q6LayoutKind, Q6LayoutKind::Hi3Lo3>{});
}

uint64_t compute_q6_fingerprint(const Q6Matrix& w, cudaStream_t cs) {
    if (w.rows == 0u || w.cols == 0u || w.row_scales == nullptr) return 0ull;
    const uint32_t sample_n = (w.rows < 256u) ? w.rows : 256u;
    std::vector<float> h_sc(sample_n, 0.0f);
    if (cudaMemcpyAsync(h_sc.data(), w.row_scales, sample_n * sizeof(float), cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
        cudaStreamSynchronize(cs) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0ull;
    }
    uint64_t h = 14695981039346656037ull;
    auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ull; };
    mix(w.rows);
    mix(w.cols);
    for (float f : h_sc) {
        uint32_t u = 0u;
        std::memcpy(&u, &f, sizeof(u));
        mix(u);
    }
    return h;
}

struct Q6ClusterFileHeader {
    char magic[8];
    uint32_t rows;
    uint32_t cols;
    uint32_t num_clusters;
    uint32_t reserved;
    uint64_t weight_fingerprint;
};

}  // namespace

void q6_lmhead_cluster_free(Q6LmHeadClusterIndex& idx) {
    if (idx.centroids_q8_dev)    { (void) cudaFree(idx.centroids_q8_dev);    idx.centroids_q8_dev = nullptr; }
    if (idx.centroid_scales_dev) { (void) cudaFree(idx.centroid_scales_dev); idx.centroid_scales_dev = nullptr; }
    if (idx.radii_dev)           { (void) cudaFree(idx.radii_dev);           idx.radii_dev = nullptr; }
    if (idx.cluster_offsets_dev) { (void) cudaFree(idx.cluster_offsets_dev); idx.cluster_offsets_dev = nullptr; }
    if (idx.perm_to_vocab_dev)   { (void) cudaFree(idx.perm_to_vocab_dev);   idx.perm_to_vocab_dev = nullptr; }
    (void) cudaGetLastError();
    idx.rows = 0u;
    idx.cols = 0u;
    idx.num_clusters = 0u;
    idx.weight_fingerprint = 0ull;
    idx.q6_permuted = false;
}

bool q6_lmhead_cluster_permute_inplace(Q6Matrix& w,
                                       Q6LmHeadClusterIndex& idx,
                                       void* stream,
                                       std::string& err) {
    if (!idx.valid() || w.rows != idx.rows || w.cols != idx.cols || w.blocks == nullptr || w.row_scales == nullptr) {
        err = "q6_lmhead_cluster_permute_inplace: invalid matrix or index";
        return false;
    }
    if (idx.q6_permuted) return true;
    if (q6_is_bitplane(w)) {
        err = "q6_lmhead_cluster_permute_inplace: cannot permute bitplane-repacked Q6Matrix in-place";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const size_t row_b = static_cast<size_t>(w.row_bytes());
    const size_t total_b = static_cast<size_t>(w.data_bytes());
    std::vector<int32_t> h_perm(w.rows);
    std::vector<uint8_t> h_src(total_b);
    std::vector<uint8_t> h_dst(total_b);
    std::vector<float> h_sc_src(w.rows);
    std::vector<float> h_sc_dst(w.rows);

    cudaError_t ce = cudaMemcpyAsync(h_perm.data(), idx.perm_to_vocab_dev, w.rows * sizeof(int32_t), cudaMemcpyDeviceToHost, cs);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(h_src.data(), w.blocks, total_b, cudaMemcpyDeviceToHost, cs);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(h_sc_src.data(), w.row_scales, w.rows * sizeof(float), cudaMemcpyDeviceToHost, cs);
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(cs);
    if (ce != cudaSuccess) {
        err = std::string("q6_lmhead_cluster_permute_inplace D2H: ") + cudaGetErrorString(ce);
        return false;
    }
    for (uint32_t p = 0u; p < w.rows; ++p) {
        const uint32_t orig = static_cast<uint32_t>(h_perm[p]);
        std::memcpy(h_dst.data() + static_cast<size_t>(p) * row_b, h_src.data() + static_cast<size_t>(orig) * row_b, row_b);
        h_sc_dst[p] = h_sc_src[orig];
    }
    ce = cudaMemcpyAsync(w.blocks, h_dst.data(), total_b, cudaMemcpyHostToDevice, cs);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(w.row_scales, h_sc_dst.data(), w.rows * sizeof(float), cudaMemcpyHostToDevice, cs);
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(cs);
    if (ce != cudaSuccess) {
        err = std::string("q6_lmhead_cluster_permute_inplace H2D: ") + cudaGetErrorString(ce);
        return false;
    }
    idx.q6_permuted = true;
    return true;
}

bool q6_lmhead_cluster_build(Q6Matrix& w,
                             uint32_t num_clusters,
                             Q6LmHeadClusterIndex& out,
                             void* stream,
                             std::string& err,
                             bool permute_inplace) {
    q6_lmhead_cluster_free(out);
    if (w.rows == 0u || w.cols == 0u || (w.cols & 1023u) != 0u || w.blocks == nullptr || w.row_scales == nullptr) {
        err = "q6_lmhead_cluster_build: invalid Q6Matrix (requires cols % 1024 == 0)";
        return false;
    }
    if (num_clusters == 0u) num_clusters = 4096u;
    if (num_clusters > w.rows) num_clusters = w.rows;

    auto cs = static_cast<cudaStream_t>(stream);
    const Q6ViewDev wv = make_q6_view(w);
    const uint32_t V = w.rows;
    const uint32_t H = w.cols;
    const uint64_t fp = compute_q6_fingerprint(w, cs);

    auto launch_dequant = [&](const int32_t* d_ids, uint32_t base_r, uint32_t nr, uint16_t* dst_f16, float* dst_n2) -> bool {
        if (nr == 0u) return true;
        if (wv.layout == Q6LayoutKind::Raw) {
            q6_cluster_dequant_f16_kernel<Q6LayoutKind::Raw><<<nr, 128u, 0, cs>>>(wv, d_ids, base_r, nr, dst_f16, dst_n2);
        } else if (wv.layout == Q6LayoutKind::Hi4Lo2) {
            q6_cluster_dequant_f16_kernel<Q6LayoutKind::Hi4Lo2><<<nr, 128u, 0, cs>>>(wv, d_ids, base_r, nr, dst_f16, dst_n2);
        } else {
            q6_cluster_dequant_f16_kernel<Q6LayoutKind::Hi3Lo3><<<nr, 128u, 0, cs>>>(wv, d_ids, base_r, nr, dst_f16, dst_n2);
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("q6_cluster_dequant_f16_kernel: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    };

    // Fast 2-level hierarchical GPU L2 k-means (< 20 MiB temporary VRAM even for V=248K, H=2048!):
    const uint32_t chunk_cap = (V < 4096u) ? V : 4096u;
    const uint32_t c1 = (num_clusters <= 64u) ? num_clusters : 64u;
    const uint32_t max_k_sub = (num_clusters <= 64u) ? c1 : 256u;

    uint16_t* d_chunk_f16 = nullptr;
    uint16_t* d_cent_f16 = nullptr;
    float* d_cent_sum = nullptr;
    float* d_cent_n2 = nullptr;
    uint32_t* d_cent_cnt = nullptr;
    uint32_t* d_assign = nullptr;
    int32_t* d_row_ids = nullptr;

    auto free_tmp = [&]() {
        if (d_chunk_f16) (void) cudaFree(d_chunk_f16);
        if (d_cent_f16)  (void) cudaFree(d_cent_f16);
        if (d_cent_sum)  (void) cudaFree(d_cent_sum);
        if (d_cent_n2)   (void) cudaFree(d_cent_n2);
        if (d_cent_cnt)  (void) cudaFree(d_cent_cnt);
        if (d_assign)    (void) cudaFree(d_assign);
        if (d_row_ids)   (void) cudaFree(d_row_ids);
        (void) cudaGetLastError();
    };

    if (cudaMalloc(&d_chunk_f16, static_cast<size_t>(chunk_cap) * H * sizeof(uint16_t)) != cudaSuccess ||
        cudaMalloc(&d_cent_f16,  static_cast<size_t>(max_k_sub) * H * sizeof(uint16_t)) != cudaSuccess ||
        cudaMalloc(&d_cent_sum,  static_cast<size_t>(max_k_sub) * H * sizeof(float))    != cudaSuccess ||
        cudaMalloc(&d_cent_n2,   static_cast<size_t>(max_k_sub) * sizeof(float))        != cudaSuccess ||
        cudaMalloc(&d_cent_cnt,  static_cast<size_t>(max_k_sub) * sizeof(uint32_t))     != cudaSuccess ||
        cudaMalloc(&d_assign,    static_cast<size_t>(V) * sizeof(uint32_t))             != cudaSuccess ||
        cudaMalloc(&d_row_ids,   static_cast<size_t>(V) * sizeof(int32_t))              != cudaSuccess) {
        free_tmp();
        err = "q6_lmhead_cluster_build: temporary GPU allocation failed";
        return false;
    }

    // Helper: run `n_iters` Lloyd L2 k-means iterations on rows `d_ids[base .. base+n-1]` into `k` clusters.
    auto run_kmeans = [&](const int32_t* d_ids, uint32_t base, uint32_t n, uint32_t k, uint32_t n_iters,
                          std::vector<uint32_t>& h_assign_out) -> bool {
        h_assign_out.assign(n, 0u);
        if (k <= 1u || n <= 1u) return true;
        if (k >= n) {
            for (uint32_t i = 0u; i < n; ++i) h_assign_out[i] = i;
            return true;
        }
        // Deterministic strided seed initialization across [0..n-1].
        std::vector<int32_t> h_seed_idx(k);
        if (d_ids == nullptr) {
            for (uint32_t j = 0u; j < k; ++j) {
                h_seed_idx[j] = static_cast<int32_t>(base + (static_cast<uint64_t>(j) * n) / k);
            }
        } else {
            // Pull the subset IDs once for strided seeding.
            std::vector<int32_t> h_sub(n);
            if (cudaMemcpyAsync(h_sub.data(), d_ids + base, n * sizeof(int32_t), cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
                cudaStreamSynchronize(cs) != cudaSuccess) {
                err = "q6_lmhead_cluster_build: D2H subset ids failed";
                return false;
            }
            for (uint32_t j = 0u; j < k; ++j) {
                h_seed_idx[j] = h_sub[(static_cast<uint64_t>(j) * n) / k];
            }
        }
        int32_t* d_seed_ids = nullptr;
        if (cudaMalloc(&d_seed_ids, k * sizeof(int32_t)) != cudaSuccess) {
            err = "q6_lmhead_cluster_build: seed ids malloc failed";
            return false;
        }
        bool ok = (cudaMemcpyAsync(d_seed_ids, h_seed_idx.data(), k * sizeof(int32_t), cudaMemcpyHostToDevice, cs) == cudaSuccess) &&
                  launch_dequant(d_seed_ids, 0u, k, d_cent_f16, d_cent_n2);
        (void) cudaStreamSynchronize(cs);
        (void) cudaFree(d_seed_ids);
        if (!ok) return false;

        for (uint32_t it = 0u; it < n_iters; ++it) {
            if (it + 1u < n_iters) {
                (void) cudaMemsetAsync(d_cent_sum, 0, static_cast<size_t>(k) * H * sizeof(float), cs);
                (void) cudaMemsetAsync(d_cent_cnt, 0, static_cast<size_t>(k) * sizeof(uint32_t), cs);
            }
            for (uint32_t off = 0u; off < n; off += chunk_cap) {
                const uint32_t cur = (n - off < chunk_cap) ? (n - off) : chunk_cap;
                if (!launch_dequant(d_ids, base + off, cur, d_chunk_f16, nullptr)) return false;
                q6_cluster_assign_l2_f16_tc_kernel<<<(cur + 15u) >> 4, 128u, 0, cs>>>(
                    d_chunk_f16, d_cent_f16, d_cent_n2, cur, k, H, d_assign + off);
                if (it + 1u < n_iters) {
                    q6_cluster_accum_means_kernel<<<cur, 256u, 0, cs>>>(
                        d_chunk_f16, d_assign + off, cur, H, d_cent_sum, d_cent_cnt);
                }
            }
            if (it + 1u < n_iters) {
                q6_cluster_finalize_means_kernel<<<k, 256u, 0, cs>>>(
                    d_cent_sum, d_cent_cnt, k, H, d_cent_f16, d_cent_n2);
            }
        }
        if (cudaMemcpyAsync(h_assign_out.data(), d_assign, n * sizeof(uint32_t), cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
            cudaStreamSynchronize(cs) != cudaSuccess) {
            err = "q6_lmhead_cluster_build: D2H assign failed";
            return false;
        }
        return true;
    };

    // Level 1: cluster all V rows into c1 macro-clusters.
    std::vector<uint32_t> h_l1_assign;
    if (!run_kmeans(nullptr, 0u, V, c1, 6u, h_l1_assign)) {
        free_tmp();
        return false;
    }

    std::vector<uint32_t> h_perm_vocab(V);
    std::vector<uint32_t> h_offsets(num_clusters + 1u, 0u);

    if (num_clusters <= 64u) {
        std::vector<uint32_t> cnts(num_clusters, 0u);
        for (uint32_t r = 0u; r < V; ++r) cnts[h_l1_assign[r]]++;
        for (uint32_t k = 0u; k < num_clusters; ++k) h_offsets[k + 1u] = h_offsets[k] + cnts[k];
        std::vector<uint32_t> cur = h_offsets;
        for (uint32_t r = 0u; r < V; ++r) h_perm_vocab[cur[h_l1_assign[r]]++] = r;
    } else {
        // Group rows by Level-1 macro-cluster.
        std::vector<uint32_t> l1_cnt(c1, 0u);
        for (uint32_t r = 0u; r < V; ++r) l1_cnt[h_l1_assign[r]]++;
        std::vector<uint32_t> l1_off(c1 + 1u, 0u);
        for (uint32_t m = 0u; m < c1; ++m) l1_off[m + 1u] = l1_off[m] + l1_cnt[m];
        std::vector<int32_t> h_l1_rows(V);
        std::vector<uint32_t> l1_cur = l1_off;
        for (uint32_t r = 0u; r < V; ++r) h_l1_rows[l1_cur[h_l1_assign[r]]++] = static_cast<int32_t>(r);

        if (cudaMemcpyAsync(d_row_ids, h_l1_rows.data(), V * sizeof(int32_t), cudaMemcpyHostToDevice, cs) != cudaSuccess) {
            free_tmp();
            err = "q6_lmhead_cluster_build: H2D l1 rows failed";
            return false;
        }

        // Allocate sub-cluster counts k_sub[m] proportionally to l1_cnt[m], capped at max_k_sub and l1_cnt[m].
        std::vector<uint32_t> k_sub(c1, 0u);
        uint32_t assigned_k = 0u;
        for (uint32_t m = 0u; m < c1; ++m) {
            if (l1_cnt[m] == 0u) continue;
            uint32_t km = static_cast<uint32_t>((static_cast<uint64_t>(num_clusters) * l1_cnt[m] + V / 2u) / V);
            if (km < 1u) km = 1u;
            if (km > l1_cnt[m]) km = l1_cnt[m];
            if (km > max_k_sub) km = max_k_sub;
            k_sub[m] = km;
            assigned_k += km;
        }
        // Adjust sum(k_sub) to hit num_clusters exactly where capacity permits.
        while (assigned_k < num_clusters) {
            uint32_t best_m = c1;
            double best_ratio = 0.0;
            for (uint32_t m = 0u; m < c1; ++m) {
                if (k_sub[m] < l1_cnt[m] && k_sub[m] < max_k_sub) {
                    const double ratio = static_cast<double>(l1_cnt[m]) / static_cast<double>(k_sub[m] + 1u);
                    if (ratio > best_ratio) { best_ratio = ratio; best_m = m; }
                }
            }
            if (best_m == c1) break;
            k_sub[best_m]++;
            assigned_k++;
        }
        while (assigned_k > num_clusters) {
            uint32_t best_m = c1;
            double best_ratio = 1e30;
            for (uint32_t m = 0u; m < c1; ++m) {
                if (k_sub[m] > 1u) {
                    const double ratio = static_cast<double>(l1_cnt[m]) / static_cast<double>(k_sub[m]);
                    if (ratio < best_ratio) { best_ratio = ratio; best_m = m; }
                }
            }
            if (best_m == c1) break;
            k_sub[best_m]--;
            assigned_k--;
        }
        num_clusters = assigned_k;
        h_offsets.assign(num_clusters + 1u, 0u);

        // Level 2: cluster each macro-cluster into k_sub[m] sub-clusters.
        uint32_t global_cid = 0u;
        uint32_t write_pos = 0u;
        for (uint32_t m = 0u; m < c1; ++m) {
            const uint32_t nm = l1_cnt[m];
            const uint32_t km = k_sub[m];
            if (nm == 0u || km == 0u) continue;
            std::vector<uint32_t> sub_assign;
            if (!run_kmeans(d_row_ids, l1_off[m], nm, km, 6u, sub_assign)) {
                free_tmp();
                return false;
            }
            std::vector<uint32_t> scnt(km, 0u);
            for (uint32_t i = 0u; i < nm; ++i) scnt[sub_assign[i]]++;
            std::vector<uint32_t> soff(km + 1u, write_pos);
            for (uint32_t j = 0u; j < km; ++j) {
                soff[j + 1u] = soff[j] + scnt[j];
                h_offsets[global_cid + j + 1u] = soff[j + 1u];
            }
            std::vector<uint32_t> scur = soff;
            for (uint32_t i = 0u; i < nm; ++i) {
                h_perm_vocab[scur[sub_assign[i]]++] = static_cast<uint32_t>(h_l1_rows[l1_off[m] + i]);
            }
            write_pos += nm;
            global_cid += km;
        }
    }
    free_tmp();

    // Allocate persistent index arrays in VRAM (~8-9 MiB for C=4096, H=2048, V=248K).
    out.rows = V;
    out.cols = H;
    out.num_clusters = num_clusters;
    out.weight_fingerprint = fp;
    out.q6_permuted = false;

    if (cudaMalloc(&out.centroids_q8_dev,    static_cast<size_t>(num_clusters) * H)                != cudaSuccess ||
        cudaMalloc(&out.centroid_scales_dev, static_cast<size_t>(num_clusters) * sizeof(float))    != cudaSuccess ||
        cudaMalloc(&out.radii_dev,           static_cast<size_t>(num_clusters) * sizeof(float))    != cudaSuccess ||
        cudaMalloc(&out.cluster_offsets_dev, static_cast<size_t>(num_clusters + 1u) * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&out.perm_to_vocab_dev,   static_cast<size_t>(V) * sizeof(int32_t))             != cudaSuccess) {
        q6_lmhead_cluster_free(out);
        err = "q6_lmhead_cluster_build: persistent index VRAM allocation failed";
        return false;
    }

    cudaError_t ce = cudaMemcpyAsync(out.cluster_offsets_dev, h_offsets.data(),
                                     (num_clusters + 1u) * sizeof(uint32_t), cudaMemcpyHostToDevice, cs);
    if (ce == cudaSuccess) {
        ce = cudaMemcpyAsync(out.perm_to_vocab_dev, h_perm_vocab.data(),
                             V * sizeof(int32_t), cudaMemcpyHostToDevice, cs);
    }
    if (ce != cudaSuccess) {
        q6_lmhead_cluster_free(out);
        err = std::string("q6_lmhead_cluster_build H2D: ") + cudaGetErrorString(ce);
        return false;
    }

    const size_t smem_bytes = static_cast<size_t>(H) * sizeof(float);
    if (wv.layout == Q6LayoutKind::Raw) {
        q6_cluster_build_q8_and_radii_kernel<Q6LayoutKind::Raw><<<num_clusters, 256u, smem_bytes, cs>>>(
            wv, out.cluster_offsets_dev, out.perm_to_vocab_dev, num_clusters,
            out.centroids_q8_dev, out.centroid_scales_dev, out.radii_dev);
    } else if (wv.layout == Q6LayoutKind::Hi4Lo2) {
        q6_cluster_build_q8_and_radii_kernel<Q6LayoutKind::Hi4Lo2><<<num_clusters, 256u, smem_bytes, cs>>>(
            wv, out.cluster_offsets_dev, out.perm_to_vocab_dev, num_clusters,
            out.centroids_q8_dev, out.centroid_scales_dev, out.radii_dev);
    } else {
        q6_cluster_build_q8_and_radii_kernel<Q6LayoutKind::Hi3Lo3><<<num_clusters, 256u, smem_bytes, cs>>>(
            wv, out.cluster_offsets_dev, out.perm_to_vocab_dev, num_clusters,
            out.centroids_q8_dev, out.centroid_scales_dev, out.radii_dev);
    }
    ce = cudaGetLastError();
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(cs);
    if (ce != cudaSuccess) {
        q6_lmhead_cluster_free(out);
        err = std::string("q6_cluster_build_q8_and_radii_kernel: ") + cudaGetErrorString(ce);
        return false;
    }

    if (permute_inplace) {
        if (!q6_lmhead_cluster_permute_inplace(w, out, stream, err)) {
            q6_lmhead_cluster_free(out);
            return false;
        }
    }
    return true;
}

bool q6_lmhead_cluster_save(const Q6LmHeadClusterIndex& idx, const std::string& path, std::string& err) {
    if (!idx.valid()) {
        err = "q6_lmhead_cluster_save: invalid index";
        return false;
    }
    const size_t q8_bytes = static_cast<size_t>(idx.num_clusters) * idx.cols;
    const size_t f32_bytes = static_cast<size_t>(idx.num_clusters) * sizeof(float);
    const size_t off_bytes = static_cast<size_t>(idx.num_clusters + 1u) * sizeof(uint32_t);
    const size_t perm_bytes = static_cast<size_t>(idx.rows) * sizeof(int32_t);

    std::vector<int8_t> h_q8(q8_bytes);
    std::vector<float> h_sc(idx.num_clusters), h_rad(idx.num_clusters);
    std::vector<uint32_t> h_off(idx.num_clusters + 1u);
    std::vector<int32_t> h_perm(idx.rows);

    if (cudaMemcpy(h_q8.data(), idx.centroids_q8_dev, q8_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h_sc.data(), idx.centroid_scales_dev, f32_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h_rad.data(), idx.radii_dev, f32_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h_off.data(), idx.cluster_offsets_dev, off_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h_perm.data(), idx.perm_to_vocab_dev, perm_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "q6_lmhead_cluster_save: D2H copy failed";
        return false;
    }

    Q6ClusterFileHeader hdr{};
    std::memcpy(hdr.magic, "EXTCS01", 8);
    hdr.rows = idx.rows;
    hdr.cols = idx.cols;
    hdr.num_clusters = idx.num_clusters;
    hdr.weight_fingerprint = idx.weight_fingerprint;

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        err = "q6_lmhead_cluster_save: cannot open file: " + path;
        return false;
    }
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(h_q8.data()), static_cast<std::streamsize>(q8_bytes));
    ofs.write(reinterpret_cast<const char*>(h_sc.data()), static_cast<std::streamsize>(f32_bytes));
    ofs.write(reinterpret_cast<const char*>(h_rad.data()), static_cast<std::streamsize>(f32_bytes));
    ofs.write(reinterpret_cast<const char*>(h_off.data()), static_cast<std::streamsize>(off_bytes));
    ofs.write(reinterpret_cast<const char*>(h_perm.data()), static_cast<std::streamsize>(perm_bytes));
    if (!ofs.good()) {
        err = "q6_lmhead_cluster_save: write error: " + path;
        return false;
    }
    return true;
}

bool q6_lmhead_cluster_load(const std::string& path, Q6LmHeadClusterIndex& out, std::string& err) {
    q6_lmhead_cluster_free(out);
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        err = "q6_lmhead_cluster_load: cannot open file: " + path;
        return false;
    }
    Q6ClusterFileHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs.good() || std::memcmp(hdr.magic, "EXTCS01", 8) != 0 ||
        hdr.rows == 0u || hdr.cols == 0u || (hdr.cols & 1023u) != 0u || hdr.num_clusters == 0u) {
        err = "q6_lmhead_cluster_load: invalid header: " + path;
        return false;
    }
    const size_t q8_bytes = static_cast<size_t>(hdr.num_clusters) * hdr.cols;
    const size_t f32_bytes = static_cast<size_t>(hdr.num_clusters) * sizeof(float);
    const size_t off_bytes = static_cast<size_t>(hdr.num_clusters + 1u) * sizeof(uint32_t);
    const size_t perm_bytes = static_cast<size_t>(hdr.rows) * sizeof(int32_t);

    std::vector<int8_t> h_q8(q8_bytes);
    std::vector<float> h_sc(hdr.num_clusters), h_rad(hdr.num_clusters);
    std::vector<uint32_t> h_off(hdr.num_clusters + 1u);
    std::vector<int32_t> h_perm(hdr.rows);
    ifs.read(reinterpret_cast<char*>(h_q8.data()), static_cast<std::streamsize>(q8_bytes));
    ifs.read(reinterpret_cast<char*>(h_sc.data()), static_cast<std::streamsize>(f32_bytes));
    ifs.read(reinterpret_cast<char*>(h_rad.data()), static_cast<std::streamsize>(f32_bytes));
    ifs.read(reinterpret_cast<char*>(h_off.data()), static_cast<std::streamsize>(off_bytes));
    ifs.read(reinterpret_cast<char*>(h_perm.data()), static_cast<std::streamsize>(perm_bytes));
    if (!ifs.good()) {
        err = "q6_lmhead_cluster_load: truncated file: " + path;
        return false;
    }

    out.rows = hdr.rows;
    out.cols = hdr.cols;
    out.num_clusters = hdr.num_clusters;
    out.weight_fingerprint = hdr.weight_fingerprint;
    out.q6_permuted = false;

    if (cudaMalloc(&out.centroids_q8_dev, q8_bytes) != cudaSuccess ||
        cudaMalloc(&out.centroid_scales_dev, f32_bytes) != cudaSuccess ||
        cudaMalloc(&out.radii_dev, f32_bytes) != cudaSuccess ||
        cudaMalloc(&out.cluster_offsets_dev, off_bytes) != cudaSuccess ||
        cudaMalloc(&out.perm_to_vocab_dev, perm_bytes) != cudaSuccess) {
        q6_lmhead_cluster_free(out);
        err = "q6_lmhead_cluster_load: VRAM allocation failed";
        return false;
    }
    if (cudaMemcpy(out.centroids_q8_dev, h_q8.data(), q8_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(out.centroid_scales_dev, h_sc.data(), f32_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(out.radii_dev, h_rad.data(), f32_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(out.cluster_offsets_dev, h_off.data(), off_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(out.perm_to_vocab_dev, h_perm.data(), perm_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        q6_lmhead_cluster_free(out);
        err = "q6_lmhead_cluster_load: H2D copy failed";
        return false;
    }
    return true;
}

uint64_t gemv_q6_lmhead_cluster_scratch_bytes(uint32_t rows,
                                              uint32_t cols,
                                              uint32_t num_clusters,
                                              uint32_t max_batch,
                                              uint32_t max_top_k) {
    const uint32_t b = (max_batch > 8u) ? 8u : ((max_batch == 0u) ? 1u : max_batch);
    const uint32_t k = (max_top_k > 64u) ? 64u : ((max_top_k == 0u) ? 1u : max_top_k);
    const uint32_t max_tiles = num_clusters + ((rows + 15u) >> 4) + 16u;
    auto a256 = [](uint64_t n) { return (n + 255ull) & ~255ull; };

    uint64_t total = 0ull;
    total += a256(static_cast<uint64_t>(b) * cols * sizeof(uint16_t));               // x_f16
    total += a256(8ull * sizeof(float));                                             // x_l2
    total += a256(static_cast<uint64_t>(b) * num_clusters * sizeof(float));          // cluster_ub
    total += a256(static_cast<uint64_t>(num_clusters) * sizeof(float));              // norm_scores
    total += a256(static_cast<uint64_t>((num_clusters + 31u) >> 5) * sizeof(uint32_t)); // seed_bitmap
    total += a256(static_cast<uint64_t>(max_tiles) * sizeof(uint2));                 // seed_tiles
    total += a256(static_cast<uint64_t>(max_tiles) * sizeof(uint2));                 // surv_tiles
    total += a256(4ull * sizeof(uint32_t));                                          // counters (n_tiles_a, n_tiles_b, n_eval, fallback)
    total += a256(8ull * sizeof(uint64_t));                                          // seed_kth_keys
    total += a256(static_cast<uint64_t>(b) * k * sizeof(int32_t));                   // seed_ids
    total += a256(static_cast<uint64_t>(b) * k * sizeof(float));                     // seed_vals
    total += a256(105ull * b * k * sizeof(uint64_t));                                // cta_topk (104 CTAs + 1 seed slot)
    return total;
}

bool gemv_q6_lmhead_clustered_topk_batch(const Q6Matrix& w,
                                         const Q6LmHeadClusterIndex& idx,
                                         const float* x_dev,
                                         uint32_t batch,
                                         uint32_t top_k,
                                         void* scratch_dev,
                                         int32_t* out_ids_dev,
                                         float* out_vals_dev,
                                         void* stream,
                                         std::string& err,
                                         uint32_t* out_eval_clusters_dev) {
    if (batch == 0u || w.rows == 0u) return true;
    if (top_k == 0u || top_k > 64u || (w.cols & 1023u) != 0u || !scratch_dev || !out_ids_dev || !out_vals_dev) {
        err = "gemv_q6_lmhead_clustered_topk_batch: invalid args";
        return false;
    }
    if (!lmhead_cluster_enabled() || !idx.valid() || idx.rows != w.rows || idx.cols != w.cols ||
        detail::sm61_device() || w.bf16_ref != nullptr) {
        if (idx.q6_permuted) {
            err = "gemv_q6_lmhead_clustered_topk_batch: cannot fallback to unpermuted path on permuted Q6Matrix";
            return false;
        }
        for (uint32_t off = 0u; off < batch; off += 8u) {
            const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
            if (!gemv_q6_lmhead_topk_batch(w, x_dev + static_cast<size_t>(off) * w.cols, b, top_k,
                                           scratch_dev,
                                           out_ids_dev + static_cast<size_t>(off) * top_k,
                                           out_vals_dev + static_cast<size_t>(off) * top_k,
                                           stream, err)) {
                return false;
            }
        }
        return true;
    }

    auto cs = static_cast<cudaStream_t>(stream);
    const Q6ViewDev wv = make_q6_view(w);
    const uint32_t C = idx.num_clusters;
    const uint32_t max_tiles = C + ((w.rows + 15u) >> 4) + 16u;
    const uint32_t num_ctas = (((w.rows + 15u) >> 4) < 104u) ? ((w.rows + 15u) >> 4) : 104u;
    const uint32_t seed_budget = (C < 128u) ? C : 128u;
    const bool use_sh = stream_hints_enabled();
    auto a256 = [](uint64_t n) { return (n + 255ull) & ~255ull; };

    for (uint32_t off = 0u; off < batch; off += 8u) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * w.cols;
        int32_t* ids_b = out_ids_dev + static_cast<size_t>(off) * top_k;
        float* vals_b = out_vals_dev + static_cast<size_t>(off) * top_k;

        auto* base = static_cast<uint8_t*>(scratch_dev);
        uint64_t pos = 0ull;
        auto* x_f16 = reinterpret_cast<uint16_t*>(base + pos);
        pos += a256(static_cast<uint64_t>(b) * w.cols * sizeof(uint16_t));
        auto* x_l2 = reinterpret_cast<float*>(base + pos);
        pos += a256(8ull * sizeof(float));
        auto* cluster_ub = reinterpret_cast<float*>(base + pos);
        pos += a256(static_cast<uint64_t>(b) * C * sizeof(float));
        auto* norm_scores = reinterpret_cast<float*>(base + pos);
        pos += a256(static_cast<uint64_t>(C) * sizeof(float));
        auto* seed_bitmap = reinterpret_cast<uint32_t*>(base + pos);
        pos += a256(static_cast<uint64_t>((C + 31u) >> 5) * sizeof(uint32_t));
        auto* seed_tiles = reinterpret_cast<uint2*>(base + pos);
        pos += a256(static_cast<uint64_t>(max_tiles) * sizeof(uint2));
        auto* surv_tiles = reinterpret_cast<uint2*>(base + pos);
        pos += a256(static_cast<uint64_t>(max_tiles) * sizeof(uint2));
        auto* counters = reinterpret_cast<uint32_t*>(base + pos);
        pos += a256(4ull * sizeof(uint32_t));
        uint32_t* n_tiles_a = counters + 0u;
        uint32_t* n_tiles_b = counters + 1u;
        uint32_t* n_eval_cl = counters + 2u;
        uint32_t* fallback_flag = counters + 3u;
        auto* seed_kth_keys = reinterpret_cast<uint64_t*>(base + pos);
        pos += a256(8ull * sizeof(uint64_t));
        auto* seed_ids = reinterpret_cast<int32_t*>(base + pos);
        pos += a256(static_cast<uint64_t>(b) * top_k * sizeof(int32_t));
        auto* seed_vals = reinterpret_cast<float*>(base + pos);
        pos += a256(static_cast<uint64_t>(b) * top_k * sizeof(float));
        auto* cta_topk = reinterpret_cast<uint64_t*>(base + pos);

        // Stage 0: Convert x -> x_f16 (bit-exact) + ||x_f16||_2.
        q6_cluster_prep_x_kernel<<<b, 256u, 0, cs>>>(
            xb, x_f16, x_l2, n_tiles_a, n_tiles_b, n_eval_cl, fallback_flag, w.cols);

        // Stage 1: Score all C Q8 centroids -> exact upper bounds U_k(b).
        const uint32_t c_grid = (C + 15u) >> 4;
        if (use_sh) {
            q6_cluster_stage1_centroids_kernel<true><<<c_grid, 128u, 0, cs>>>(
                idx.centroids_q8_dev, idx.centroid_scales_dev, idx.radii_dev,
                x_f16, x_l2, cluster_ub, b, C, w.cols);
        } else {
            q6_cluster_stage1_centroids_kernel<false><<<c_grid, 128u, 0, cs>>>(
                idx.centroids_q8_dev, idx.centroid_scales_dev, idx.radii_dev,
                x_f16, x_l2, cluster_ub, b, C, w.cols);
        }

        // Select top-S seed clusters (S <= 128) -> seed_tiles[].
        q6_cluster_select_budget_kernel<<<1u, 256u, 0, cs>>>(
            cluster_ub, idx.cluster_offsets_dev, b, C, seed_budget,
            norm_scores, seed_bitmap, seed_tiles, n_tiles_a, n_eval_cl);

        // Stage 2A: Exact Q6 GEMV on seed clusters -> exact L_K(b) lower bounds!
        if (!launch_q6_cluster_eval_tiles(wv, idx.q6_permuted, use_sh, num_ctas,
                                          idx.perm_to_vocab_dev, x_f16, seed_tiles, n_tiles_a,
                                          nullptr, nullptr, cta_topk, num_ctas, b, top_k, cs, err)) {
            return false;
        }
        gemv_q6_lmhead_topk_finalize_kernel<<<b, 256u, 0, cs>>>(cta_topk, num_ctas, top_k, seed_ids, seed_vals);

        // Exact Cauchy-Schwarz pruning + 55% safety fallback check.
        q6_cluster_prune_kernel<<<1u, 256u, 0, cs>>>(
            cluster_ub, idx.cluster_offsets_dev, seed_bitmap, seed_ids, seed_vals,
            b, top_k, w.rows, C, num_ctas, cta_topk, seed_kth_keys,
            surv_tiles, n_tiles_b, n_eval_cl, fallback_flag);

        // Stage 2B: Exact Q6 GEMV on surviving clusters (or automatic full fallback if > 55%) + merge with seed slot!
        if (!launch_q6_cluster_eval_tiles(wv, idx.q6_permuted, use_sh, num_ctas,
                                          idx.perm_to_vocab_dev, x_f16, surv_tiles, n_tiles_b,
                                          seed_kth_keys, fallback_flag, cta_topk, num_ctas + 1u, b, top_k, cs, err)) {
            return false;
        }
        gemv_q6_lmhead_topk_finalize_kernel<<<b, 256u, 0, cs>>>(cta_topk, num_ctas + 1u, top_k, ids_b, vals_b);

        if (out_eval_clusters_dev != nullptr && off == 0u) {
            const cudaError_t mc = cudaMemcpyAsync(out_eval_clusters_dev, n_eval_cl, sizeof(uint32_t),
                                                   cudaMemcpyDeviceToDevice, cs);
            if (mc != cudaSuccess) {
                err = std::string("gemv_q6_lmhead_clustered_topk_batch telemetry copy: ") + cudaGetErrorString(mc);
                return false;
            }
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("gemv_q6_lmhead_clustered_topk_batch: ") + cudaGetErrorString(e);
            return false;
        }
    }
    return true;
}

bool gemv_q6_draft_specvocab_topk_batch(const Q6Matrix& w,
                                        const Q6LmHeadClusterIndex& idx,
                                        const float* x_dev,
                                        uint32_t batch,
                                        uint32_t top_k,
                                        void* scratch_dev,
                                        int32_t* out_ids_dev,
                                        float* out_vals_dev,
                                        void* stream,
                                        std::string& err,
                                        float keep_ratio,
                                        uint32_t* out_eval_clusters_dev) {
    if (batch == 0u || w.rows == 0u) return true;
    if (top_k == 0u || top_k > 64u || (w.cols & 1023u) != 0u || !scratch_dev || !out_ids_dev || !out_vals_dev) {
        err = "gemv_q6_draft_specvocab_topk_batch: invalid args";
        return false;
    }
    if (!lmhead_cluster_enabled() || !idx.valid() || idx.rows != w.rows || idx.cols != w.cols ||
        detail::sm61_device() || w.bf16_ref != nullptr) {
        if (idx.q6_permuted) {
            err = "gemv_q6_draft_specvocab_topk_batch: cannot fallback to unpermuted path on permuted Q6Matrix";
            return false;
        }
        for (uint32_t off = 0u; off < batch; off += 8u) {
            const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
            if (!gemv_q6_lmhead_topk_batch(w, x_dev + static_cast<size_t>(off) * w.cols, b, top_k,
                                           scratch_dev,
                                           out_ids_dev + static_cast<size_t>(off) * top_k,
                                           out_vals_dev + static_cast<size_t>(off) * top_k,
                                           stream, err)) {
                return false;
            }
        }
        return true;
    }

    auto cs = static_cast<cudaStream_t>(stream);
    const Q6ViewDev wv = make_q6_view(w);
    const uint32_t C = idx.num_clusters;
    const uint32_t max_tiles = C + ((w.rows + 15u) >> 4) + 16u;
    const uint32_t num_ctas = (((w.rows + 15u) >> 4) < 104u) ? ((w.rows + 15u) >> 4) : 104u;
    if (keep_ratio < 0.01f) keep_ratio = 0.01f;
    if (keep_ratio > 1.0f) keep_ratio = 1.0f;
    uint32_t budget = static_cast<uint32_t>(std::ceil(static_cast<double>(C) * static_cast<double>(keep_ratio)));
    if (budget < 1u) budget = 1u;
    if (budget > C) budget = C;
    const bool use_sh = stream_hints_enabled();
    auto a256 = [](uint64_t n) { return (n + 255ull) & ~255ull; };

    for (uint32_t off = 0u; off < batch; off += 8u) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * w.cols;
        int32_t* ids_b = out_ids_dev + static_cast<size_t>(off) * top_k;
        float* vals_b = out_vals_dev + static_cast<size_t>(off) * top_k;

        auto* base = static_cast<uint8_t*>(scratch_dev);
        uint64_t pos = 0ull;
        auto* x_f16 = reinterpret_cast<uint16_t*>(base + pos);
        pos += a256(static_cast<uint64_t>(b) * w.cols * sizeof(uint16_t));
        auto* x_l2 = reinterpret_cast<float*>(base + pos);
        pos += a256(8ull * sizeof(float));
        auto* cluster_ub = reinterpret_cast<float*>(base + pos);
        pos += a256(static_cast<uint64_t>(b) * C * sizeof(float));
        auto* norm_scores = reinterpret_cast<float*>(base + pos);
        pos += a256(static_cast<uint64_t>(C) * sizeof(float));
        auto* seed_bitmap = reinterpret_cast<uint32_t*>(base + pos);
        pos += a256(static_cast<uint64_t>((C + 31u) >> 5) * sizeof(uint32_t));
        auto* sel_tiles = reinterpret_cast<uint2*>(base + pos);
        pos += a256(static_cast<uint64_t>(max_tiles) * sizeof(uint2));
        pos += a256(static_cast<uint64_t>(max_tiles) * sizeof(uint2));  // skip surv_tiles
        auto* counters = reinterpret_cast<uint32_t*>(base + pos);
        pos += a256(4ull * sizeof(uint32_t));
        uint32_t* n_tiles_a = counters + 0u;
        uint32_t* n_tiles_b = counters + 1u;
        uint32_t* n_eval_cl = counters + 2u;
        uint32_t* fallback_flag = counters + 3u;
        pos += a256(8ull * sizeof(uint64_t));
        pos += a256(static_cast<uint64_t>(b) * top_k * sizeof(int32_t));
        pos += a256(static_cast<uint64_t>(b) * top_k * sizeof(float));
        auto* cta_topk = reinterpret_cast<uint64_t*>(base + pos);

        q6_cluster_prep_x_kernel<<<b, 256u, 0, cs>>>(
            xb, x_f16, x_l2, n_tiles_a, n_tiles_b, n_eval_cl, fallback_flag, w.cols);

        const uint32_t c_grid = (C + 15u) >> 4;
        if (use_sh) {
            q6_cluster_stage1_centroids_kernel<true><<<c_grid, 128u, 0, cs>>>(
                idx.centroids_q8_dev, idx.centroid_scales_dev, idx.radii_dev,
                x_f16, x_l2, cluster_ub, b, C, w.cols);
        } else {
            q6_cluster_stage1_centroids_kernel<false><<<c_grid, 128u, 0, cs>>>(
                idx.centroids_q8_dev, idx.centroid_scales_dev, idx.radii_dev,
                x_f16, x_l2, cluster_ub, b, C, w.cols);
        }

        // Select top `keep_ratio` (~15% -> ~614) clusters and score ONLY those exact Q6 rows!
        q6_cluster_select_budget_kernel<<<1u, 256u, 0, cs>>>(
            cluster_ub, idx.cluster_offsets_dev, b, C, budget,
            norm_scores, seed_bitmap, sel_tiles, n_tiles_a, n_eval_cl);

        if (!launch_q6_cluster_eval_tiles(wv, idx.q6_permuted, use_sh, num_ctas,
                                          idx.perm_to_vocab_dev, x_f16, sel_tiles, n_tiles_a,
                                          nullptr, nullptr, cta_topk, num_ctas, b, top_k, cs, err)) {
            return false;
        }
        gemv_q6_lmhead_topk_finalize_kernel<<<b, 256u, 0, cs>>>(cta_topk, num_ctas, top_k, ids_b, vals_b);

        if (out_eval_clusters_dev != nullptr && off == 0u) {
            const cudaError_t mc = cudaMemcpyAsync(out_eval_clusters_dev, n_eval_cl, sizeof(uint32_t),
                                                   cudaMemcpyDeviceToDevice, cs);
            if (mc != cudaSuccess) {
                err = std::string("gemv_q6_draft_specvocab_topk_batch telemetry copy: ") + cudaGetErrorString(mc);
                return false;
            }
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("gemv_q6_draft_specvocab_topk_batch: ") + cudaGetErrorString(e);
            return false;
        }
    }
    return true;
}

}  // namespace extensa::ops
