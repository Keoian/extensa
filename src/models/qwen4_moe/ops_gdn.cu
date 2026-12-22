#include "ops_common.cuh"
#include "extensa/core/env_once.hpp"
#include "../../ops/gemv_common.cuh"
#include "extensa/models/qwen4_moe/ops_gdn.hpp"
#include "extensa/models/qwen4_moe/gdn_prefill_v4.cuh"
#include "extensa/ops/q8_per32.cuh"

#include <atomic>
#include <cstdlib>

namespace extensa::models::qwen4_moe::kernels {
using namespace detail;

namespace {


__global__ void gdn_conv_silu_kernel(float* __restrict__ hist,
                                     const float* __restrict__ qkv_in,
                                     const float* __restrict__ conv_w,
                                     float* __restrict__ qkv_out,
                                     uint32_t channels) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float* h = hist + static_cast<size_t>(c) * 3u;
    const float v0 = h[0], v1 = h[1], v2 = h[2], v3 = qkv_in[c];
    const float* w = conv_w + static_cast<size_t>(c) * 4u;
    const float sum = v0 * w[0] + v1 * w[1] + v2 * w[2] + v3 * w[3];
    qkv_out[c] = sum * sigmoidf(sum);
    h[0] = v1;
    h[1] = v2;
    h[2] = v3;
}

__global__ void gdn_conv_silu_window_kernel(float* __restrict__ hist,
                                            const float* __restrict__ qkv_in,
                                            const float* __restrict__ conv_w,
                                            float* __restrict__ qkv_out,
                                            uint32_t batch,
                                            uint32_t channels,
                                            uint8_t* __restrict__ snap_base,
                                            uint64_t snap_stride_bytes,
                                            uint64_t conv_small_off_bytes,
                                            bool write_hist,
                                            uint32_t branch_split,
                                            uint8_t save0_mask,
                                            uint8_t save1_mask,
                                            uint8_t load0_mask,
                                            uint8_t load1_mask) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const float* w = conv_w + static_cast<size_t>(c) * 4u;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    pdl_wait();
    float* h = hist + static_cast<size_t>(c) * 3u;
    float h0 = h[0], h1 = h[1], h2 = h[2];
    float f0[3] = {0.0f, 0.0f, 0.0f};
    float f1[3] = {0.0f, 0.0f, 0.0f};
    for (uint32_t t = 0; t < batch; ++t) {
        const uint32_t bit = (t < 8u) ? (1u << t) : 0u;
        if ((load0_mask & bit) != 0u || (load0_mask == 0u && branch_split > 0u && t == branch_split)) {
            h0 = f0[0]; h1 = f0[1]; h2 = f0[2];
        } else if ((load1_mask & bit) != 0u) {
            h0 = f1[0]; h1 = f1[1]; h2 = f1[2];
        }
        const size_t idx = static_cast<size_t>(t) * channels + c;
        const float v = qkv_in[idx];
        const float sum = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, v * w3)));
        qkv_out[idx] = sum * sigmoidf(sum);
        h0 = h1;
        h1 = h2;
        h2 = v;
        if ((save0_mask & bit) != 0u || (save0_mask == 0u && branch_split > 0u && t == 0u)) {
            f0[0] = h0; f0[1] = h1; f0[2] = h2;
        }
        if ((save1_mask & bit) != 0u) {
            f1[0] = h0; f1[1] = h1; f1[2] = h2;
        }
        if (snap_base != nullptr && (t + 1u) < batch) {
            float* sh = reinterpret_cast<float*>(
                snap_base + static_cast<size_t>(t) * snap_stride_bytes + conv_small_off_bytes)
                + static_cast<size_t>(c) * 3u;
            sh[0] = h0;
            sh[1] = h1;
            sh[2] = h2;
        }
    }
    if (write_hist) {
        h[0] = h0;
        h[1] = h1;
        h[2] = h2;
    }
    pdl_trigger();
}

constexpr uint32_t kGdnConvParChunkT = 32u;

// 2D-parallel 4-tap causal conv1d + SiLU for prefill (out-of-place qkv_in != qkv_out).
// Grid: dim3((channels + 255) / 256, n_chunks), Block: 256.
// Bit-exact with gdn_conv_silu_window_kernel! When n_chunks == 1 && update_hist_inline, updates hist inline;
// otherwise gdn_conv_update_hist_tail_kernel commits the final 3 raw rows race-free in a tiny 2nd launch.
template <bool kBf16In>
__device__ __forceinline__ float gdn_load_qkv_elem(const void* qkv_in, size_t idx) {
    if constexpr (kBf16In) {
        return bf16_to_f32(static_cast<const uint16_t*>(qkv_in)[idx]);
    } else {
        return static_cast<const float*>(qkv_in)[idx];
    }
}

template <bool kBf16In, bool kF16Out = false>
__global__ void gdn_conv_silu_prefill_par_kernel(float* __restrict__ hist,
                                                 const void* __restrict__ qkv_in,
                                                 const float* __restrict__ conv_w,
                                                 void* __restrict__ qkv_out,
                                                 uint32_t batch,
                                                 uint32_t channels,
                                                 bool update_hist_inline) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const uint32_t ch = blockIdx.y;
    const uint32_t b0 = ch * kGdnConvParChunkT;
    if (b0 >= batch) return;
    const uint32_t b1 = (b0 + kGdnConvParChunkT < batch) ? (b0 + kGdnConvParChunkT) : batch;

    const float* w = conv_w + static_cast<size_t>(c) * 4u;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];

    float h0, h1, h2;
    if (ch == 0u) {
        const float* h = hist + static_cast<size_t>(c) * 3u;
        h0 = h[0];
        h1 = h[1];
        h2 = h[2];
    } else {
        // ch >= 1 => b0 >= 32 >= 3, so reading the 3 preceding raw rows is always in bounds & coalesced!
        h0 = gdn_load_qkv_elem<kBf16In>(qkv_in, static_cast<size_t>(b0 - 3u) * channels + c);
        h1 = gdn_load_qkv_elem<kBf16In>(qkv_in, static_cast<size_t>(b0 - 2u) * channels + c);
        h2 = gdn_load_qkv_elem<kBf16In>(qkv_in, static_cast<size_t>(b0 - 1u) * channels + c);
    }

    for (uint32_t t = b0; t < b1; ++t) {
        const size_t idx = static_cast<size_t>(t) * channels + c;
        const float v = gdn_load_qkv_elem<kBf16In>(qkv_in, idx);
        const float sum = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, v * w3)));
        const float outv = sum * sigmoidf(sum);
        if constexpr (kF16Out) {
            static_cast<uint16_t*>(qkv_out)[idx] = f32_to_f16(outv);
        } else {
            static_cast<float*>(qkv_out)[idx] = outv;
        }
        h0 = h1;
        h1 = h2;
        h2 = v;
    }

    if (update_hist_inline) {
        float* h = hist + static_cast<size_t>(c) * 3u;
        h[0] = h0;
        h[1] = h1;
        h[2] = h2;
    }
}

template <bool kBf16In>
__global__ void gdn_conv_update_hist_tail_kernel(float* __restrict__ hist,
                                                 const void* __restrict__ qkv_in,
                                                 uint32_t batch,
                                                 uint32_t channels) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float* h = hist + static_cast<size_t>(c) * 3u;
    h[0] = gdn_load_qkv_elem<kBf16In>(qkv_in, static_cast<size_t>(batch - 3u) * channels + c);
    h[1] = gdn_load_qkv_elem<kBf16In>(qkv_in, static_cast<size_t>(batch - 2u) * channels + c);
    h[2] = gdn_load_qkv_elem<kBf16In>(qkv_in, static_cast<size_t>(batch - 1u) * channels + c);
}

__global__ void gdn_commit_conv_hist_all_layers_kernel(float* __restrict__ hist_base,
                                                       uint64_t hist_layer_stride_floats,
                                                       const float* __restrict__ verify_conv_in,
                                                       uint32_t max_window,
                                                       uint32_t accepted,
                                                       uint32_t channels,
                                                       uint32_t branch_b_start,
                                                       uint64_t path_packed) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t g = blockIdx.y;
    if (c >= channels) return;
    float* h = hist_base + static_cast<size_t>(g) * hist_layer_stride_floats + static_cast<size_t>(c) * 3u;
    const float* in_layer = verify_conv_in + static_cast<size_t>(g) * max_window * channels;
    float h0 = h[0], h1 = h[1], h2 = h[2];
    for (uint32_t t = 0u; t < accepted; ++t) {
        const uint32_t row = (path_packed != 0ull && t < 8u)
                                 ? static_cast<uint32_t>((path_packed >> (8u * t)) & 0xFFu)
                                 : ((t == 0u || branch_b_start == 0u) ? t : (branch_b_start + t - 1u));
        const float v = in_layer[static_cast<size_t>(row) * channels + c];
        h0 = h1;
        h1 = h2;
        h2 = v;
    }
    h[0] = h0;
    h[1] = h1;
    h[2] = h2;
}

// Blocks 0..h_k-1 normalize Q heads; blocks h_k..2*h_k-1 normalize K heads; block 2*h_k computes gate & beta.
__global__ void gdn_preprocess_kernel(float* __restrict__ q,
                                      float* __restrict__ k,
                                      const float* __restrict__ alpha,
                                      const float* __restrict__ beta_in,
                                      const float* __restrict__ dt_bias,
                                      const float* __restrict__ a_negexp,
                                      float* __restrict__ gate_out,
                                      float* __restrict__ beta_out,
                                      uint32_t h_k,
                                      uint32_t h_v,
                                      uint32_t head_dim,
                                      float eps) {
    const uint32_t bid = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (bid < 2u * h_k) {
        float* row = (bid < h_k) ? (q + static_cast<size_t>(bid) * head_dim)
                                 : (k + static_cast<size_t>(bid - h_k) * head_dim);
        const float x = (tid < head_dim) ? row[tid] : 0.0f;
        float sum_sq = x * x;
        __shared__ float smem[4];
        sum_sq = warp_sum(sum_sq);
        if ((tid & 31u) == 0) smem[tid >> 5] = sum_sq;
        __syncthreads();
        float total = (tid < 4u) ? smem[tid] : 0.0f;
        total = warp_sum(total);
        __shared__ float inv_norm;
        if (tid == 0) inv_norm = rsqrtf(total + eps);
        __syncthreads();
        if (tid < head_dim) row[tid] = x * inv_norm;
    } else if (tid < h_v) {
        beta_out[tid] = sigmoidf(beta_in[tid]);
        const float v = alpha[tid] + dt_bias[tid];
        const float sp = (v > 20.0f) ? v : log1pf(expf(v));
        gate_out[tid] = sp * a_negexp[tid];
    }
}

__global__ void gdn_preprocess_window_kernel(float* __restrict__ qkv,
                                             const float* __restrict__ alpha,
                                             const float* __restrict__ beta_in,
                                             const float* __restrict__ dt_bias,
                                             const float* __restrict__ a_negexp,
                                             float* __restrict__ gate_out,
                                             float* __restrict__ beta_out,
                                             uint32_t qkv_stride,
                                             uint32_t key_dim,
                                             uint32_t h_k,
                                             uint32_t h_v,
                                             uint32_t head_dim,
                                             float eps) {
    const uint32_t bid = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    pdl_wait();
    if (bid < 2u * h_k) {
        float* qt = qkv + static_cast<size_t>(t) * qkv_stride;
        float* row = (bid < h_k) ? (qt + static_cast<size_t>(bid) * head_dim)
                                 : (qt + key_dim + static_cast<size_t>(bid - h_k) * head_dim);
        const float x = (tid < head_dim) ? row[tid] : 0.0f;
        float sum_sq = x * x;
        __shared__ float smem[4];
        sum_sq = warp_sum(sum_sq);
        if ((tid & 31u) == 0) smem[tid >> 5] = sum_sq;
        __syncthreads();
        const float total = smem[0] + smem[1] + smem[2] + smem[3];
        const float inv_norm = rsqrtf(total + eps);
        if (tid < head_dim) row[tid] = x * inv_norm;
    } else if (tid < h_v) {
        const size_t off = static_cast<size_t>(t) * h_v + tid;
        const float a = alpha[off];
        const float b = beta_in[off];
        beta_out[off] = sigmoidf(b);
        const float v = a + dt_bias[tid];
        const float sp = (v > 20.0f) ? v : log1pf(expf(v));
        gate_out[off] = sp * a_negexp[tid];
    }
    pdl_trigger();
}

// Coalesced 1-block-per-head GDN recurrent step (dim3(128, 4) = 512 threads):
// State layout: [h_v, 128(row), 128(col)]. Adjacent threads (col=0..127) access contiguous floats
// -> 100% coalesced 128-byte GDDR7 cache lines (8x less memory traffic than strided col-per-warp!).
__global__ __launch_bounds__(512, 2) void gdn_recurrent_step_kernel(float* __restrict__ state,
                                                                    const float* __restrict__ q,
                                                                    const float* __restrict__ k,
                                                                    const float* __restrict__ v,
                                                                    const float* __restrict__ gate,
                                                                    const float* __restrict__ beta,
                                                                    float* __restrict__ attn_out,
                                                                    uint32_t ratio_v_per_k) {
    constexpr uint32_t S = 128u;
    const uint32_t head = blockIdx.x;
    const uint32_t col = threadIdx.x;
    const uint32_t rg = threadIdx.y;
    const uint32_t row_base = rg * 32u;
    const uint32_t qh = head / ratio_v_per_k;

    __shared__ float smem_q[S];
    __shared__ float smem_k[S];
    __shared__ float smem_v[S];
    __shared__ float smem_kv[4][S];
    __shared__ float smem_attn[4][S];

    if (rg == 0) smem_q[col] = q[static_cast<size_t>(qh) * S + col];
    else if (rg == 1) smem_k[col] = k[static_cast<size_t>(qh) * S + col];
    else if (rg == 2) smem_v[col] = v[static_cast<size_t>(head) * S + col];
    __syncthreads();

    float* head_state = state + static_cast<size_t>(head) * S * S;
    float s_reg[32];
    float kv_part = 0.0f;
#pragma unroll
    for (uint32_t r = 0; r < 32u; ++r) {
        const float sv = head_state[static_cast<size_t>(row_base + r) * S + col];
        s_reg[r] = sv;
        kv_part = fmaf(sv, smem_k[row_base + r], kv_part);
    }
    smem_kv[rg][col] = kv_part;
    __syncthreads();

    const float g_val = expf(gate[head]);
    const float b_val = beta[head];
    const float kv_col = smem_kv[0][col] + smem_kv[1][col] + smem_kv[2][col] + smem_kv[3][col];
    const float delta_col = (smem_v[col] - g_val * kv_col) * b_val;

    float attn_part = 0.0f;
#pragma unroll
    for (uint32_t r = 0; r < 32u; ++r) {
        const float nv = fmaf(smem_k[row_base + r], delta_col, g_val * s_reg[r]);
        head_state[static_cast<size_t>(row_base + r) * S + col] = nv;
        attn_part = fmaf(nv, smem_q[row_base + r], attn_part);
    }
    smem_attn[rg][col] = attn_part;
    __syncthreads();

    if (rg == 0) {
        const float attn_col = smem_attn[0][col] + smem_attn[1][col] + smem_attn[2][col] + smem_attn[3][col];
        attn_out[static_cast<size_t>(head) * S + col] = attn_col * 0.08838834764831844f;
    }
}

// Coalesced + Fused-RMSNorm-Gate Batched GDN Recurrent Window:
// Grid: (h_v), Block: (128, 4) = 512 threads/block.
// 1. Loads state[head][0..127][col] ONCE with 100% coalesced 128B GDDR7 cache lines into 32 registers/thread.
// 2. Runs all `batch` recurrent steps in registers (with smem Q/K/V reuse).
// 3. When z != nullptr && gamma != nullptr, fuses RMSNorm(o)*gamma*sigmoid(z) directly into `out` (zero intermediate traffic!).
// 4. Stores state back ONCE with 100% coalesced 128B writes.
__global__ __launch_bounds__(512, 2) void gdn_recurrent_window_kernel(float* __restrict__ state,
                                                                      const float* __restrict__ qkv,
                                                                      const float* __restrict__ gate,
                                                                      const float* __restrict__ beta,
                                                                      float* __restrict__ out,
                                                                      const float* __restrict__ z,
                                                                      const float* __restrict__ gamma,
                                                                      float eps,
                                                                      uint32_t batch,
                                                                      uint32_t qkv_stride,
                                                                      uint32_t key_dim,
                                                                      uint32_t h_v,
                                                                      uint32_t ratio_v_per_k,
                                                                      bool write_state) {
    constexpr uint32_t S = 128u;
    const uint32_t head = blockIdx.x;
    const uint32_t col = threadIdx.x;
    const uint32_t rg = threadIdx.y;
    const uint32_t row_base = rg * 32u;
    const uint32_t qh = head / ratio_v_per_k;

    __shared__ float smem_q[S];
    __shared__ float smem_k[S];
    __shared__ float smem_v[S];
    __shared__ float smem_kv[4][S];
    __shared__ float smem_attn[4][S];
    __shared__ float smem_norm[4];

    float* head_state = state + static_cast<size_t>(head) * S * S;
    pdl_wait();
    float s_reg[32];
#pragma unroll
    for (uint32_t r = 0; r < 32u; ++r) {
        s_reg[r] = head_state[static_cast<size_t>(row_base + r) * S + col];
    }

    const bool fuse_norm_gate = (out != nullptr && z != nullptr && gamma != nullptr);
    const float gamma_col = fuse_norm_gate ? gamma[col] : 0.0f;

    for (uint32_t t = 0; t < batch; ++t) {
        const float* qt = qkv + static_cast<size_t>(t) * qkv_stride;
        if (rg == 0) smem_q[col] = qt[static_cast<size_t>(qh) * S + col];
        else if (rg == 1) smem_k[col] = qt[key_dim + static_cast<size_t>(qh) * S + col];
        else if (rg == 2) smem_v[col] = qt[2u * key_dim + static_cast<size_t>(head) * S + col];
        __syncthreads();

        float kv_part = 0.0f;
#pragma unroll
        for (uint32_t r = 0; r < 32u; ++r) {
            kv_part = fmaf(s_reg[r], smem_k[row_base + r], kv_part);
        }
        smem_kv[rg][col] = kv_part;
        __syncthreads();

        const float g_val = expf(gate[static_cast<size_t>(t) * h_v + head]);
        const float b_val = beta[static_cast<size_t>(t) * h_v + head];
        const float kv_col = smem_kv[0][col] + smem_kv[1][col] + smem_kv[2][col] + smem_kv[3][col];
        const float delta_col = (smem_v[col] - g_val * kv_col) * b_val;

        float attn_part = 0.0f;
#pragma unroll
        for (uint32_t r = 0; r < 32u; ++r) {
            const float nv = fmaf(smem_k[row_base + r], delta_col, g_val * s_reg[r]);
            s_reg[r] = nv;
            if (out != nullptr) attn_part = fmaf(nv, smem_q[row_base + r], attn_part);
        }

        if (out != nullptr) {
            smem_attn[rg][col] = attn_part;
            __syncthreads();
            float o_col = 0.0f;
            if (rg == 0) {
                o_col = (smem_attn[0][col] + smem_attn[1][col] + smem_attn[2][col] + smem_attn[3][col])
                        * 0.08838834764831844f;
                if (fuse_norm_gate) {
                    const float sq = warp_sum(o_col * o_col);
                    if ((col & 31u) == 0) smem_norm[col >> 5] = sq;
                } else {
                    out[(static_cast<size_t>(t) * h_v + head) * S + col] = o_col;
                }
            }
            if (fuse_norm_gate) {
                __syncthreads();
                if (rg == 0) {
                    const float total = smem_norm[0] + smem_norm[1] + smem_norm[2] + smem_norm[3];
                    const float inv_rms = rsqrtf(total * (1.0f / 128.0f) + eps);
                    const size_t base = (static_cast<size_t>(t) * h_v + head) * S + col;
                    out[base] = (o_col * inv_rms * gamma_col) * sigmoidf(z[base]);
                }
            }
            __syncthreads();
        } else {
            __syncthreads();
        }
    }

    if (write_state) {
#pragma unroll
        for (uint32_t r = 0; r < 32u; ++r) {
            head_state[static_cast<size_t>(row_base + r) * S + col] = s_reg[r];
        }
    }
    pdl_trigger();
}

// Stage 3B + Top-3 Branching Tree: 4-CTA/head Batched GDN Recurrent Window.
// Templated on HasBranch so linear verify (HasBranch=false) keeps exact 2 KB smem & zero overhead,
// while 2-branch tree verify (HasBranch=true) forks at t==0 using 16 KB smem_fork (still 4 blocks/SM!).
template <bool HasBranch, bool HasSlot1 = false>
__global__ __launch_bounds__(128, HasSlot1 ? 2 : 4) void gdn_recurrent_window_4cta_kernel(float* __restrict__ state,
                                                                           const float* __restrict__ qkv,
                                                                           const float* __restrict__ gate,
                                                                           const float* __restrict__ beta,
                                                                           float* __restrict__ raw_out,
                                                                           uint32_t batch,
                                                                           uint32_t qkv_stride,
                                                                           uint32_t key_dim,
                                                                           uint32_t h_v,
                                                                           uint32_t ratio_v_per_k,
                                                                           bool write_state,
                                                                           uint32_t branch_split,
                                                                           uint8_t save0_mask,
                                                                           uint8_t save1_mask,
                                                                           uint8_t load0_mask,
                                                                           uint8_t load1_mask) {
    constexpr uint32_t S = 128u;
    const uint32_t head = blockIdx.x >> 2;
    const uint32_t ctile = blockIdx.x & 3u;
    const uint32_t c_local = threadIdx.x;  // 0..31
    const uint32_t col = ctile * 32u + c_local;
    const uint32_t rg = threadIdx.y;       // 0..3
    const uint32_t row_base = rg * 32u;
    const uint32_t qh = head / ratio_v_per_k;

    __shared__ float smem_q[S];
    __shared__ float smem_k[S];
    __shared__ float smem_v[32];
    __shared__ float smem_kv[4][32];
    __shared__ float smem_attn[4][32];
    __shared__ float smem_fork[HasBranch ? (HasSlot1 ? 2 : 1) : 1][HasBranch ? 32 : 1][HasBranch ? 4 : 1][HasBranch ? 32 : 1];

    float* head_state = state + static_cast<size_t>(head) * S * S;
    pdl_wait();
    float s_reg[32];
#pragma unroll
    for (uint32_t r = 0; r < 32u; ++r) {
        s_reg[r] = head_state[static_cast<size_t>(row_base + r) * S + col];
    }

    for (uint32_t t = 0; t < batch; ++t) {
        if constexpr (HasBranch) {
            const uint32_t bit = (t < 8u) ? (1u << t) : 0u;
            if ((load0_mask & bit) != 0u || (load0_mask == 0u && branch_split > 0u && t == branch_split)) {
#pragma unroll
                for (uint32_t r = 0; r < 32u; ++r) {
                    s_reg[r] = smem_fork[0][r][rg][c_local];
                }
            } else if constexpr (HasSlot1) {
                if ((load1_mask & bit) != 0u) {
#pragma unroll
                    for (uint32_t r = 0; r < 32u; ++r) {
                        s_reg[r] = smem_fork[1][r][rg][c_local];
                    }
                }
            }
        }
        const float* qt = qkv + static_cast<size_t>(t) * qkv_stride;
        if (raw_out != nullptr) {
            smem_q[row_base + c_local] = qt[static_cast<size_t>(qh) * S + row_base + c_local];
        }
        smem_k[row_base + c_local] = qt[key_dim + static_cast<size_t>(qh) * S + row_base + c_local];
        if (rg == 0) smem_v[c_local] = qt[2u * key_dim + static_cast<size_t>(head) * S + col];
        __syncthreads();

        float kv_part = 0.0f;
#pragma unroll
        for (uint32_t r = 0; r < 32u; ++r) {
            kv_part = fmaf(s_reg[r], smem_k[row_base + r], kv_part);
        }
        smem_kv[rg][c_local] = kv_part;
        __syncthreads();

        const float g_val = expf(gate[static_cast<size_t>(t) * h_v + head]);
        const float b_val = beta[static_cast<size_t>(t) * h_v + head];
        const float kv_col = smem_kv[0][c_local] + smem_kv[1][c_local] + smem_kv[2][c_local] + smem_kv[3][c_local];
        const float delta_col = (smem_v[c_local] - g_val * kv_col) * b_val;

        float attn_part = 0.0f;
#pragma unroll
        for (uint32_t r = 0; r < 32u; ++r) {
            const float nv = fmaf(smem_k[row_base + r], delta_col, g_val * s_reg[r]);
            s_reg[r] = nv;
            if (raw_out != nullptr) attn_part = fmaf(nv, smem_q[row_base + r], attn_part);
        }
        if constexpr (HasBranch) {
            const uint32_t bit = (t < 8u) ? (1u << t) : 0u;
            if ((save0_mask & bit) != 0u || (save0_mask == 0u && branch_split > 0u && t == 0u)) {
#pragma unroll
                for (uint32_t r = 0; r < 32u; ++r) {
                    smem_fork[0][r][rg][c_local] = s_reg[r];
                }
            }
            if constexpr (HasSlot1) {
                if ((save1_mask & bit) != 0u) {
#pragma unroll
                    for (uint32_t r = 0; r < 32u; ++r) {
                        smem_fork[1][r][rg][c_local] = s_reg[r];
                    }
                }
            }
        }

        if (raw_out != nullptr) {
            smem_attn[rg][c_local] = attn_part;
            __syncthreads();
            if (rg == 0) {
                const float o_col = (smem_attn[0][c_local] + smem_attn[1][c_local] +
                                     smem_attn[2][c_local] + smem_attn[3][c_local]) * 0.08838834764831844f;
                raw_out[(static_cast<size_t>(t) * h_v + head) * S + col] = o_col;
            }
        }
        if (t + 1u < batch) __syncthreads();
    }

    if (write_state) {
#pragma unroll
        for (uint32_t r = 0; r < 32u; ++r) {
            head_state[static_cast<size_t>(row_base + r) * S + col] = s_reg[r];
        }
    }
    pdl_trigger();
}

// Single-launch 4-CTA/head ReplaySSM deferred commit across all 30 GDN layers!
// Grid: (4 * h_v, num_gdn_layers), Block: (32, 4) = 128 threads (4 blocks/SM, 100% coalesced 128B warp R/W!).
__global__ __launch_bounds__(128, 4) void gdn_commit_all_layers_kernel(float* __restrict__ state_base,
                                                                       uint64_t state_layer_stride_floats,
                                                                       const float* __restrict__ verify_qkv,
                                                                       const float* __restrict__ verify_gate,
                                                                       const float* __restrict__ verify_beta,
                                                                       uint32_t max_window,
                                                                       uint32_t accepted,
                                                                       uint32_t qkv_stride,
                                                                       uint32_t key_dim,
                                                                       uint32_t h_v,
                                                                       uint32_t ratio_v_per_k,
                                                                       uint32_t branch_b_start,
                                                                       uint64_t path_packed) {
    constexpr uint32_t S = 128u;
    const uint32_t g = blockIdx.y;
    const uint32_t head = blockIdx.x >> 2;
    const uint32_t ctile = blockIdx.x & 3u;
    const uint32_t c_local = threadIdx.x;  // 0..31
    const uint32_t col = ctile * 32u + c_local;
    const uint32_t rg = threadIdx.y;       // 0..3
    const uint32_t row_base = rg * 32u;
    const uint32_t qh = head / ratio_v_per_k;

    __shared__ float smem_k[S];
    __shared__ float smem_v[32];
    __shared__ float smem_kv[4][32];

    float* head_state = state_base + static_cast<size_t>(g) * state_layer_stride_floats
                      + static_cast<size_t>(head) * S * S;
    float s_reg[32];
#pragma unroll
    for (uint32_t r = 0; r < 32u; ++r) {
        s_reg[r] = head_state[static_cast<size_t>(row_base + r) * S + col];
    }

    const float* qkv_layer = verify_qkv + static_cast<size_t>(g) * max_window * qkv_stride;
    const float* gate_layer = verify_gate + static_cast<size_t>(g) * max_window * h_v;
    const float* beta_layer = verify_beta + static_cast<size_t>(g) * max_window * h_v;

    for (uint32_t t = 0; t < accepted; ++t) {
        const uint32_t row = (path_packed != 0ull && t < 8u)
                                 ? static_cast<uint32_t>((path_packed >> (8u * t)) & 0xFFu)
                                 : ((t == 0u || branch_b_start == 0u) ? t : (branch_b_start + t - 1u));
        const float* qt = qkv_layer + static_cast<size_t>(row) * qkv_stride;
        // All 128 threads cooperatively load the 128-element K vector (4 warps x 32!)
        smem_k[row_base + c_local] = qt[key_dim + static_cast<size_t>(qh) * S + row_base + c_local];
        if (rg == 0) smem_v[c_local] = qt[2u * key_dim + static_cast<size_t>(head) * S + col];
        __syncthreads();

        float kv_part = 0.0f;
#pragma unroll
        for (uint32_t r = 0; r < 32u; ++r) {
            kv_part = fmaf(s_reg[r], smem_k[row_base + r], kv_part);
        }
        smem_kv[rg][c_local] = kv_part;
        __syncthreads();

        const float g_val = expf(gate_layer[static_cast<size_t>(row) * h_v + head]);
        const float b_val = beta_layer[static_cast<size_t>(row) * h_v + head];
        const float kv_col = smem_kv[0][c_local] + smem_kv[1][c_local] + smem_kv[2][c_local] + smem_kv[3][c_local];
        const float delta_col = (smem_v[c_local] - g_val * kv_col) * b_val;

#pragma unroll
        for (uint32_t r = 0; r < 32u; ++r) {
            s_reg[r] = fmaf(smem_k[row_base + r], delta_col, g_val * s_reg[r]);
        }
        if (t + 1u < accepted) __syncthreads();
    }

#pragma unroll
    for (uint32_t r = 0; r < 32u; ++r) {
        head_state[static_cast<size_t>(row_base + r) * S + col] = s_reg[r];
    }
}

// B6 inline-conv FP32 GDN commit: recomputes depthwise 1D conv_silu + K L2-norm directly from
// verify_conv_in + conv_hist + conv_w_ptrs[g] (bit-exact with gdn_commit_all_layers_kernel, -15 MiB VRAM!).
__global__ __launch_bounds__(128, 4) void gdn_commit_all_layers_inline_kernel(
    float* __restrict__ state_base,
    uint64_t state_layer_stride_floats,
    const float* __restrict__ verify_conv_in,
    const float* __restrict__ conv_hist_base,
    uint64_t conv_hist_layer_stride_floats,
    const float* const* __restrict__ conv_w_ptrs,
    const float* __restrict__ verify_gate,
    const float* __restrict__ verify_beta,
    uint32_t max_window,
    uint32_t accepted,
    uint32_t qkv_stride,
    uint32_t key_dim,
    uint32_t h_v,
    uint32_t ratio_v_per_k,
    float eps,
    uint32_t branch_b_start,
    uint64_t path_packed) {
    constexpr uint32_t S = 128u;
    const uint32_t g = blockIdx.y;
    const uint32_t head = blockIdx.x >> 2;
    const uint32_t ctile = blockIdx.x & 3u;
    const uint32_t c_local = threadIdx.x;  // 0..31
    const uint32_t col = ctile * 32u + c_local;
    const uint32_t rg = threadIdx.y;       // 0..3
    const uint32_t row_base = rg * 32u;
    const uint32_t tid = row_base + c_local;  // 0..127
    const uint32_t qh = head / ratio_v_per_k;

    __shared__ float smem_k[S];
    __shared__ float smem_v[32];
    __shared__ float smem_kv[4][32];
    __shared__ float smem_ksq[4];

    float* head_state = state_base + static_cast<size_t>(g) * state_layer_stride_floats
                      + static_cast<size_t>(head) * S * S;
    float s_reg[32];
#pragma unroll
    for (uint32_t r = 0; r < 32u; ++r) {
        s_reg[r] = head_state[static_cast<size_t>(row_base + r) * S + col];
    }

    const float* conv_in_layer = verify_conv_in + static_cast<size_t>(g) * max_window * qkv_stride;
    const float* hist_layer = conv_hist_base + static_cast<size_t>(g) * conv_hist_layer_stride_floats;
    const float* conv_w = conv_w_ptrs[g];
    const float* gate_layer = verify_gate + static_cast<size_t>(g) * max_window * h_v;
    const float* beta_layer = verify_beta + static_cast<size_t>(g) * max_window * h_v;

    // Each thread tid (0..127) tracks K channel c_k; threads rg==0 (0..31) also track V channel c_v!
    const uint32_t c_k = key_dim + qh * S + tid;
    const float* wk = conv_w + static_cast<size_t>(c_k) * 4u;
    const float wk0 = wk[0], wk1 = wk[1], wk2 = wk[2], wk3 = wk[3];
    const float* hk_p = hist_layer + static_cast<size_t>(c_k) * 3u;
    float hk0 = hk_p[0], hk1 = hk_p[1], hk2 = hk_p[2];

    const uint32_t c_v = 2u * key_dim + head * S + col;
    float wv0 = 0.0f, wv1 = 0.0f, wv2 = 0.0f, wv3 = 0.0f;
    float hv0 = 0.0f, hv1 = 0.0f, hv2 = 0.0f;
    if (rg == 0u) {
        const float* wv = conv_w + static_cast<size_t>(c_v) * 4u;
        wv0 = wv[0]; wv1 = wv[1]; wv2 = wv[2]; wv3 = wv[3];
        const float* hv_p = hist_layer + static_cast<size_t>(c_v) * 3u;
        hv0 = hv_p[0]; hv1 = hv_p[1]; hv2 = hv_p[2];
    }

    for (uint32_t t = 0u; t < accepted; ++t) {
        const uint32_t row = (path_packed != 0ull)
            ? static_cast<uint32_t>((path_packed >> (t * 4u)) & 0xFu)
            : ((t == 0u || branch_b_start == 0u) ? t : (branch_b_start + t - 1u));
        const float* in_row = conv_in_layer + static_cast<size_t>(row) * qkv_stride;

        const float vk = in_row[c_k];
        const float k_sum = fmaf(hk0, wk0, fmaf(hk1, wk1, fmaf(hk2, wk2, vk * wk3)));
        const float ky = k_sum * sigmoidf(k_sum);
        hk0 = hk1; hk1 = hk2; hk2 = vk;
        const float ksq = warp_sum(ky * ky);
        if (c_local == 0u) smem_ksq[rg] = ksq;

        if (rg == 0u) {
            const float vv = in_row[c_v];
            const float v_sum = fmaf(hv0, wv0, fmaf(hv1, wv1, fmaf(hv2, wv2, vv * wv3)));
            smem_v[c_local] = v_sum * sigmoidf(v_sum);
            hv0 = hv1; hv1 = hv2; hv2 = vv;
        }
        __syncthreads();

        const float k_inv = rsqrtf(smem_ksq[0] + smem_ksq[1] + smem_ksq[2] + smem_ksq[3] + eps);
        smem_k[tid] = ky * k_inv;
        __syncthreads();

        float kv_part = 0.0f;
#pragma unroll
        for (uint32_t r = 0; r < 32u; ++r) {
            kv_part = fmaf(s_reg[r], smem_k[row_base + r], kv_part);
        }
        smem_kv[rg][c_local] = kv_part;
        __syncthreads();

        const float g_val = expf(gate_layer[static_cast<size_t>(row) * h_v + head]);
        const float b_val = beta_layer[static_cast<size_t>(row) * h_v + head];
        const float kv_col = smem_kv[0][c_local] + smem_kv[1][c_local] + smem_kv[2][c_local] + smem_kv[3][c_local];
        const float delta_col = (smem_v[c_local] - g_val * kv_col) * b_val;

#pragma unroll
        for (uint32_t r = 0; r < 32u; ++r) {
            s_reg[r] = fmaf(smem_k[row_base + r], delta_col, g_val * s_reg[r]);
        }
        if (t + 1u < accepted) __syncthreads();
    }

#pragma unroll
    for (uint32_t r = 0; r < 32u; ++r) {
        head_state[static_cast<size_t>(row_base + r) * S + col] = s_reg[r];
    }
}

// ============================================================================
// Phase 9B: 4-CTA/head Zero-Loop-Barrier Transposed FP16 GDN Recurrent State Kernels
// State layout: S[h_v][dv=128][dk=128] stored as FP16 (__half, 10 mantissa bits).
// Grid: (4 * h_v) = 128 CTAs, Block: 128 (4 warps = 8 half-warps).
// Each half-warp (16 lanes x 8 dk = 128 dk) owns 4 contiguous dv rows (32 FP32 state regs/lane):
//   - 128-bit coalesced uint4 LDG.128 / STG.128 state loads & stores (256 B/row = 2 sectors, 0 waste)
//   - 5-SHFL butterfly reduce-scatter per 4 rows -> 14 SHFLs/token total (5.7x fewer than 32-lane warp_sum!)
//   - Hoists expf(gate) & beta into 128 B SMEM once before token loop -> ZERO barriers in loop!
// ============================================================================
__device__ __forceinline__ float4 unpack_f16x4_u2_f32x4(uint2 u) {
    const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ uint2 pack_f32x4_f16x4_u2(float4 v) {
    return make_uint2(pack_f32x2_f16x2_u32(v.x, v.y), pack_f32x2_f16x2_u32(v.z, v.w));
}

// 5-SHFL half-warp reduce-scatter: reduces 4 independent row partials (p0..p3) across 16 lanes (l16=lane&15)
// so lanes 4*r..4*r+3 each hold the full 16-lane sum of p[r] (works independently in both half-warps).
__device__ __forceinline__ float reduce4_halfwarp(float p0, float p1, float p2, float p3, uint32_t l16) {
    const bool hi8 = (l16 & 8u) != 0u;
    const float k0 = (hi8 ? p2 : p0) + __shfl_xor_sync(0xffffffffu, hi8 ? p0 : p2, 8);
    const float k1 = (hi8 ? p3 : p1) + __shfl_xor_sync(0xffffffffu, hi8 ? p1 : p3, 8);
    const bool hi4 = (l16 & 4u) != 0u;
    float acc = (hi4 ? k1 : k0) + __shfl_xor_sync(0xffffffffu, hi4 ? k0 : k1, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    return acc;
}

__device__ uint32_t g_gdn_tail_arrive[64];

__device__ __forceinline__ uint32_t gdn_atom_add_acq_rel(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
#else
    __threadfence();
    return atomicAdd(p, v);
#endif
}

__device__ __forceinline__ float4 gdn_ld_cg_f4(const float4* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p));
    return v;
#else
    return *p;
#endif
}

template <bool HasBranch, bool FuseTailNorm = false>
__global__ __launch_bounds__(128, 4) void gdn_recurrent_window_f16_kernel(
    uint16_t* __restrict__ state_f16,
    const float* __restrict__ qkv,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    float* __restrict__ raw_out,
    uint32_t batch,
    uint32_t qkv_stride,
    uint32_t key_dim,
    uint32_t h_v,
    uint32_t ratio_v_per_k,
    bool write_state,
    uint32_t branch_split,
    uint8_t save0_mask,
    uint8_t save1_mask,
    uint8_t load0_mask,
    uint8_t load1_mask,
    float* __restrict__ final_out = nullptr,
    const float* __restrict__ z_in = nullptr,
    const float* __restrict__ gamma_in = nullptr,
    float eps = 1e-6f
) {
    constexpr uint32_t S = 128u;
    constexpr float kQScale = 0.08838834764831844f;
    const uint32_t head = blockIdx.x >> 2;
    const uint32_t vtile = blockIdx.x & 3u;
    const uint32_t tid = threadIdx.x;
    const uint32_t hwid = tid >> 4;        // 0..7 half-warps per CTA
    const uint32_t lane = tid & 31u;
    const uint32_t hw_base = lane & 16u;   // 0 or 16
    const uint32_t l16 = lane & 15u;       // 0..15 (owns 8 dk elements: l16*8 .. l16*8+7)
    const uint32_t dv0 = vtile * 32u + hwid * 4u;
    const uint32_t dk0 = l16 * 8u;
    const uint32_t qh = head / ratio_v_per_k;

    __shared__ float s_g[16];
    __shared__ float s_b[16];
    // Track C1: 2-slot FP16 s_fork[2][32][16] = 2 * 8 KB = 16 KB (IDENTICAL SMEM to prior 1-slot FP32 s_fork!)
    __shared__ alignas(16) uint4 s_fork[HasBranch ? 2 : 1][HasBranch ? 32 : 1][HasBranch ? 16 : 1];

    uint16_t* row_base = state_f16 + (static_cast<size_t>(head) * S + dv0) * S;
    pdl_wait();
    if (tid < 16u && tid < batch) {
        s_g[tid] = expf(gate[static_cast<size_t>(tid) * h_v + head]);
        s_b[tid] = beta[static_cast<size_t>(tid) * h_v + head];
    }

    float4 s0[4], s1[4];
#pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint4 raw = reinterpret_cast<const uint4*>(row_base + static_cast<size_t>(r) * S)[l16];
        s0[r] = unpack_f16x4_u2_f32x4(make_uint2(raw.x, raw.y));
        s1[r] = unpack_f16x4_u2_f32x4(make_uint2(raw.z, raw.w));
    }
    __syncthreads();  // Single hoist barrier; ZERO barriers inside the token loop!

    for (uint32_t t = 0u; t < batch; ++t) {
        if constexpr (HasBranch) {
            const uint32_t bit = (t < 8u) ? (1u << t) : 0u;
            if ((load0_mask & bit) != 0u || (load0_mask == 0u && branch_split > 0u && t == branch_split)) {
#pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    const uint4 raw = s_fork[0][hwid * 4u + r][l16];
                    s0[r] = unpack_f16x4_u2_f32x4(make_uint2(raw.x, raw.y));
                    s1[r] = unpack_f16x4_u2_f32x4(make_uint2(raw.z, raw.w));
                }
            } else if ((load1_mask & bit) != 0u) {
#pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    const uint4 raw = s_fork[1][hwid * 4u + r][l16];
                    s0[r] = unpack_f16x4_u2_f32x4(make_uint2(raw.x, raw.y));
                    s1[r] = unpack_f16x4_u2_f32x4(make_uint2(raw.z, raw.w));
                }
            }
        }
        const float* qt = qkv + static_cast<size_t>(t) * qkv_stride;
        const float* kp = qt + key_dim + static_cast<size_t>(qh) * S + dk0;
        const float4 k0 = *reinterpret_cast<const float4*>(kp);
        const float4 k1 = *reinterpret_cast<const float4*>(kp + 4u);
        const float v_mine = qt[2u * key_dim + static_cast<size_t>(head) * S + dv0 + (l16 >> 2)];
        float4 q0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 q1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (raw_out != nullptr) {
            const float* qp = qt + static_cast<size_t>(qh) * S + dk0;
            q0 = *reinterpret_cast<const float4*>(qp);
            q1 = *reinterpret_cast<const float4*>(qp + 4u);
        }

        const float g_val = (t < 16u) ? s_g[t] : expf(gate[static_cast<size_t>(t) * h_v + head]);
        const float b_val = (t < 16u) ? s_b[t] : beta[static_cast<size_t>(t) * h_v + head];

        float kv_p[4];
#pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            kv_p[r] = fmaf(s0[r].x, k0.x, fmaf(s0[r].y, k0.y, fmaf(s0[r].z, k0.z, fmaf(s0[r].w, k0.w,
                      fmaf(s1[r].x, k1.x, fmaf(s1[r].y, k1.y, fmaf(s1[r].z, k1.z, s1[r].w * k1.w)))))));
        }
        const float kv_mine = reduce4_halfwarp(kv_p[0], kv_p[1], kv_p[2], kv_p[3], l16);
        const float d_mine = (v_mine - g_val * kv_mine) * b_val;
        float d_arr[4];
        d_arr[0] = __shfl_sync(0xffffffffu, d_mine, static_cast<int>(hw_base + 0u));
        d_arr[1] = __shfl_sync(0xffffffffu, d_mine, static_cast<int>(hw_base + 4u));
        d_arr[2] = __shfl_sync(0xffffffffu, d_mine, static_cast<int>(hw_base + 8u));
        d_arr[3] = __shfl_sync(0xffffffffu, d_mine, static_cast<int>(hw_base + 12u));

        float o_p[4];
#pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const float dr = d_arr[r];
            s0[r].x = fmaf(k0.x, dr, s0[r].x * g_val);
            s0[r].y = fmaf(k0.y, dr, s0[r].y * g_val);
            s0[r].z = fmaf(k0.z, dr, s0[r].z * g_val);
            s0[r].w = fmaf(k0.w, dr, s0[r].w * g_val);
            s1[r].x = fmaf(k1.x, dr, s1[r].x * g_val);
            s1[r].y = fmaf(k1.y, dr, s1[r].y * g_val);
            s1[r].z = fmaf(k1.z, dr, s1[r].z * g_val);
            s1[r].w = fmaf(k1.w, dr, s1[r].w * g_val);
            if (raw_out != nullptr) {
                o_p[r] = fmaf(s0[r].x, q0.x, fmaf(s0[r].y, q0.y, fmaf(s0[r].z, q0.z, fmaf(s0[r].w, q0.w,
                         fmaf(s1[r].x, q1.x, fmaf(s1[r].y, q1.y, fmaf(s1[r].z, q1.z, s1[r].w * q1.w)))))));
            }
        }
        if constexpr (HasBranch) {
            const uint32_t bit = (t < 8u) ? (1u << t) : 0u;
            if ((save0_mask & bit) != 0u || (save0_mask == 0u && branch_split > 0u && t == 0u)) {
#pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    const uint2 lo = pack_f32x4_f16x4_u2(s0[r]);
                    const uint2 hi = pack_f32x4_f16x4_u2(s1[r]);
                    s_fork[0][hwid * 4u + r][l16] = make_uint4(lo.x, lo.y, hi.x, hi.y);
                }
            }
            if ((save1_mask & bit) != 0u) {
#pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    const uint2 lo = pack_f32x4_f16x4_u2(s0[r]);
                    const uint2 hi = pack_f32x4_f16x4_u2(s1[r]);
                    s_fork[1][hwid * 4u + r][l16] = make_uint4(lo.x, lo.y, hi.x, hi.y);
                }
            }
        }
        if (raw_out != nullptr) {
            const float o_mine = reduce4_halfwarp(o_p[0], o_p[1], o_p[2], o_p[3], l16);
            if ((l16 & 3u) == 0u) {
                raw_out[(static_cast<size_t>(t) * h_v + head) * S + dv0 + (l16 >> 2)] = o_mine * kQScale;
            }
        }
    }

    if (write_state) {
#pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint2 lo = pack_f32x4_f16x4_u2(s0[r]);
            const uint2 hi = pack_f32x4_f16x4_u2(s1[r]);
            reinterpret_cast<uint4*>(row_base + static_cast<size_t>(r) * S)[l16] = make_uint4(lo.x, lo.y, hi.x, hi.y);
        }
    }

    if constexpr (FuseTailNorm) {
        __syncthreads();
        __shared__ uint32_t s_is_last;
        if (tid == 0u) {
            s_is_last = (gdn_atom_add_acq_rel(&g_gdn_tail_arrive[head], 1u) == 3u) ? 1u : 0u;
        }
        __syncthreads();
        if (s_is_last) {
            if (tid == 0u) g_gdn_tail_arrive[head] = 0u;
            const uint32_t wid = tid >> 5;
            const float4 g = reinterpret_cast<const float4*>(gamma_in)[lane];
            for (uint32_t t = wid; t < batch; t += 4u) {
                const size_t b4 = (static_cast<size_t>(t) * h_v + head) * 32u + lane;
                const float4 a = gdn_ld_cg_f4(reinterpret_cast<const float4*>(raw_out) + b4);
                const float4 zv = reinterpret_cast<const float4*>(z_in)[b4];
                float sum_sq = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, a.w * a.w)));
                sum_sq = warp_sum(sum_sq);
                const float inv_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + eps);
                float4 outv;
                outv.x = (a.x * inv_rms * g.x) * sigmoidf(zv.x);
                outv.y = (a.y * inv_rms * g.y) * sigmoidf(zv.y);
                outv.z = (a.z * inv_rms * g.z) * sigmoidf(zv.z);
                outv.w = (a.w * inv_rms * g.w) * sigmoidf(zv.w);
                reinterpret_cast<float4*>(final_out)[b4] = outv;
            }
        }
    }
    pdl_trigger();
}

__global__ __launch_bounds__(128, 4) void gdn_commit_all_layers_f16_kernel(
    uint16_t* __restrict__ state_base_f16,
    uint64_t state_layer_stride_halves,
    const float* __restrict__ verify_qkv,
    const float* __restrict__ verify_gate,
    const float* __restrict__ verify_beta,
    uint32_t max_window,
    uint32_t accepted,
    uint32_t qkv_stride,
    uint32_t key_dim,
    uint32_t h_v,
    uint32_t ratio_v_per_k,
    uint32_t branch_b_start,
    uint64_t path_packed
) {
    constexpr uint32_t S = 128u;
    const uint32_t g = blockIdx.y;
    const uint32_t head = blockIdx.x >> 2;
    const uint32_t vtile = blockIdx.x & 3u;
    const uint32_t tid = threadIdx.x;
    const uint32_t hwid = tid >> 4;
    const uint32_t lane = tid & 31u;
    const uint32_t hw_base = lane & 16u;
    const uint32_t l16 = lane & 15u;
    const uint32_t dv0 = vtile * 32u + hwid * 4u;
    const uint32_t dk0 = l16 * 8u;
    const uint32_t qh = head / ratio_v_per_k;

    const float* qkv_layer = verify_qkv + static_cast<size_t>(g) * max_window * qkv_stride;
    const float* gate_layer = verify_gate + static_cast<size_t>(g) * max_window * h_v;
    const float* beta_layer = verify_beta + static_cast<size_t>(g) * max_window * h_v;

    __shared__ float s_g[16];
    __shared__ float s_b[16];
    if (tid < 16u && tid < accepted) {
        const uint32_t row = (path_packed != 0ull && tid < 8u)
                                 ? static_cast<uint32_t>((path_packed >> (8u * tid)) & 0xFFu)
                                 : ((tid == 0u || branch_b_start == 0u) ? tid : (branch_b_start + tid - 1u));
        s_g[tid] = expf(gate_layer[static_cast<size_t>(row) * h_v + head]);
        s_b[tid] = beta_layer[static_cast<size_t>(row) * h_v + head];
    }

    uint16_t* row_base = state_base_f16 + static_cast<size_t>(g) * state_layer_stride_halves
                       + (static_cast<size_t>(head) * S + dv0) * S;
    float4 s0[4], s1[4];
#pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint4 raw = reinterpret_cast<const uint4*>(row_base + static_cast<size_t>(r) * S)[l16];
        s0[r] = unpack_f16x4_u2_f32x4(make_uint2(raw.x, raw.y));
        s1[r] = unpack_f16x4_u2_f32x4(make_uint2(raw.z, raw.w));
    }
    __syncthreads();

    for (uint32_t t = 0u; t < accepted; ++t) {
        const uint32_t row = (path_packed != 0ull && t < 8u)
                                 ? static_cast<uint32_t>((path_packed >> (8u * t)) & 0xFFu)
                                 : ((t == 0u || branch_b_start == 0u) ? t : (branch_b_start + t - 1u));
        const float* qt = qkv_layer + static_cast<size_t>(row) * qkv_stride;
        const float* kp = qt + key_dim + static_cast<size_t>(qh) * S + dk0;
        const float4 k0 = *reinterpret_cast<const float4*>(kp);
        const float4 k1 = *reinterpret_cast<const float4*>(kp + 4u);
        const float v_mine = qt[2u * key_dim + static_cast<size_t>(head) * S + dv0 + (l16 >> 2)];
        const float g_val = (t < 16u) ? s_g[t] : expf(gate_layer[static_cast<size_t>(row) * h_v + head]);
        const float b_val = (t < 16u) ? s_b[t] : beta_layer[static_cast<size_t>(row) * h_v + head];

        float kv_p[4];
#pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            kv_p[r] = fmaf(s0[r].x, k0.x, fmaf(s0[r].y, k0.y, fmaf(s0[r].z, k0.z, fmaf(s0[r].w, k0.w,
                      fmaf(s1[r].x, k1.x, fmaf(s1[r].y, k1.y, fmaf(s1[r].z, k1.z, s1[r].w * k1.w)))))));
        }
        const float kv_mine = reduce4_halfwarp(kv_p[0], kv_p[1], kv_p[2], kv_p[3], l16);
        const float d_mine = (v_mine - g_val * kv_mine) * b_val;
        float d_arr[4];
        d_arr[0] = __shfl_sync(0xffffffffu, d_mine, static_cast<int>(hw_base + 0u));
        d_arr[1] = __shfl_sync(0xffffffffu, d_mine, static_cast<int>(hw_base + 4u));
        d_arr[2] = __shfl_sync(0xffffffffu, d_mine, static_cast<int>(hw_base + 8u));
        d_arr[3] = __shfl_sync(0xffffffffu, d_mine, static_cast<int>(hw_base + 12u));

#pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const float dr = d_arr[r];
            s0[r].x = fmaf(k0.x, dr, s0[r].x * g_val);
            s0[r].y = fmaf(k0.y, dr, s0[r].y * g_val);
            s0[r].z = fmaf(k0.z, dr, s0[r].z * g_val);
            s0[r].w = fmaf(k0.w, dr, s0[r].w * g_val);
            s1[r].x = fmaf(k1.x, dr, s1[r].x * g_val);
            s1[r].y = fmaf(k1.y, dr, s1[r].y * g_val);
            s1[r].z = fmaf(k1.z, dr, s1[r].z * g_val);
            s1[r].w = fmaf(k1.w, dr, s1[r].w * g_val);
        }
    }

#pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint2 lo = pack_f32x4_f16x4_u2(s0[r]);
        const uint2 hi = pack_f32x4_f16x4_u2(s1[r]);
        reinterpret_cast<uint4*>(row_base + static_cast<size_t>(r) * S)[l16] = make_uint4(lo.x, lo.y, hi.x, hi.y);
    }
}

// B6 inline-conv FP16 GDN commit: recomputes depthwise 1D conv_silu + K L2-norm directly from
// verify_conv_in + conv_hist + conv_w_ptrs[g] on commit_stream_ (bit-exact with verify_qkv, -15 MiB VRAM!).
__global__ __launch_bounds__(128, 4) void gdn_commit_all_layers_f16_inline_kernel(
    uint16_t* __restrict__ state_base_f16,
    uint64_t state_layer_stride_halves,
    const float* __restrict__ verify_conv_in,
    const float* __restrict__ conv_hist_base,
    uint64_t conv_hist_layer_stride_floats,
    const float* const* __restrict__ conv_w_ptrs,
    const float* __restrict__ verify_gate,
    const float* __restrict__ verify_beta,
    uint32_t max_window,
    uint32_t accepted,
    uint32_t qkv_stride,
    uint32_t key_dim,
    uint32_t h_v,
    uint32_t ratio_v_per_k,
    float eps,
    uint32_t branch_b_start,
    uint64_t path_packed) {
    constexpr uint32_t S = 128u;
    const uint32_t g = blockIdx.y;
    const uint32_t head = blockIdx.x >> 2;
    const uint32_t vtile = blockIdx.x & 3u;
    const uint32_t tid = threadIdx.x;
    const uint32_t hwid = tid >> 4;
    const uint32_t lane = tid & 31u;
    const uint32_t hw_base = lane & 16u;
    const uint32_t l16 = lane & 15u;
    const uint32_t dv0 = vtile * 32u + hwid * 4u;
    const uint32_t dk0 = l16 * 8u;
    const uint32_t qh = head / ratio_v_per_k;

    const float* conv_in_layer = verify_conv_in + static_cast<size_t>(g) * max_window * qkv_stride;
    const float* hist_layer = conv_hist_base + static_cast<size_t>(g) * conv_hist_layer_stride_floats;
    const float* conv_w = conv_w_ptrs[g];
    const float* gate_layer = verify_gate + static_cast<size_t>(g) * max_window * h_v;
    const float* beta_layer = verify_beta + static_cast<size_t>(g) * max_window * h_v;

    __shared__ float s_g[16];
    __shared__ float s_b[16];
    __shared__ alignas(16) float s_k[S];
    __shared__ float s_v[32];
    __shared__ float s_ksq[4];

    if (tid < 16u && tid < accepted) {
        const uint32_t row = (path_packed != 0ull)
            ? static_cast<uint32_t>((path_packed >> (tid * 4u)) & 0xFu)
            : ((tid == 0u || branch_b_start == 0u) ? tid : (branch_b_start + tid - 1u));
        s_g[tid] = expf(gate_layer[static_cast<size_t>(row) * h_v + head]);
        s_b[tid] = beta_layer[static_cast<size_t>(row) * h_v + head];
    }

    // Load 4-tap conv weights and pre-round conv history for K[tid] (0..127) and V[vtile*32 + tid] (0..31)
    const uint32_t c_k = key_dim + qh * S + tid;
    const float* wk = conv_w + static_cast<size_t>(c_k) * 4u;
    const float wk0 = wk[0], wk1 = wk[1], wk2 = wk[2], wk3 = wk[3];
    const float* hk_p = hist_layer + static_cast<size_t>(c_k) * 3u;
    float hk0 = hk_p[0], hk1 = hk_p[1], hk2 = hk_p[2];

    const uint32_t c_v = 2u * key_dim + head * S + vtile * 32u + tid;
    float wv0 = 0.0f, wv1 = 0.0f, wv2 = 0.0f, wv3 = 0.0f;
    float hv0 = 0.0f, hv1 = 0.0f, hv2 = 0.0f;
    if (tid < 32u) {
        const float* wv = conv_w + static_cast<size_t>(c_v) * 4u;
        wv0 = wv[0]; wv1 = wv[1]; wv2 = wv[2]; wv3 = wv[3];
        const float* hv_p = hist_layer + static_cast<size_t>(c_v) * 3u;
        hv0 = hv_p[0]; hv1 = hv_p[1]; hv2 = hv_p[2];
    }

    uint16_t* row_base = state_base_f16 + static_cast<size_t>(g) * state_layer_stride_halves
                       + (static_cast<size_t>(head) * S + dv0) * S;
    float4 s0[4], s1[4];
#pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint4 raw = reinterpret_cast<const uint4*>(row_base + static_cast<size_t>(r) * S)[l16];
        s0[r] = unpack_f16x4_u2_f32x4(make_uint2(raw.x, raw.y));
        s1[r] = unpack_f16x4_u2_f32x4(make_uint2(raw.z, raw.w));
    }
    __syncthreads();

    for (uint32_t t = 0u; t < accepted; ++t) {
        const uint32_t row = (path_packed != 0ull)
            ? static_cast<uint32_t>((path_packed >> (t * 4u)) & 0xFu)
            : ((t == 0u || branch_b_start == 0u) ? t : (branch_b_start + t - 1u));
        const float* in_row = conv_in_layer + static_cast<size_t>(row) * qkv_stride;

        const float vk = in_row[c_k];
        const float k_sum = fmaf(hk0, wk0, fmaf(hk1, wk1, fmaf(hk2, wk2, vk * wk3)));
        const float ky = k_sum * sigmoidf(k_sum);
        hk0 = hk1; hk1 = hk2; hk2 = vk;
        const float ksq = warp_sum(ky * ky);
        if (lane == 0u) s_ksq[tid >> 5] = ksq;

        if (tid < 32u) {
            const float vv = in_row[c_v];
            const float v_sum = fmaf(hv0, wv0, fmaf(hv1, wv1, fmaf(hv2, wv2, vv * wv3)));
            s_v[tid] = v_sum * sigmoidf(v_sum);
            hv0 = hv1; hv1 = hv2; hv2 = vv;
        }
        __syncthreads();

        const float k_inv = rsqrtf(s_ksq[0] + s_ksq[1] + s_ksq[2] + s_ksq[3] + eps);
        s_k[tid] = ky * k_inv;
        __syncthreads();

        const float4 k0 = *reinterpret_cast<const float4*>(s_k + dk0);
        const float4 k1 = *reinterpret_cast<const float4*>(s_k + dk0 + 4u);
        const float v_mine = s_v[hwid * 4u + (l16 >> 2)];
        const float g_val = (t < 16u) ? s_g[t] : expf(gate_layer[static_cast<size_t>(row) * h_v + head]);
        const float b_val = (t < 16u) ? s_b[t] : beta_layer[static_cast<size_t>(row) * h_v + head];

        float kv_p[4];
#pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            kv_p[r] = fmaf(s0[r].x, k0.x, fmaf(s0[r].y, k0.y, fmaf(s0[r].z, k0.z, fmaf(s0[r].w, k0.w,
                      fmaf(s1[r].x, k1.x, fmaf(s1[r].y, k1.y, fmaf(s1[r].z, k1.z, s1[r].w * k1.w)))))));
        }
        const float kv_mine = reduce4_halfwarp(kv_p[0], kv_p[1], kv_p[2], kv_p[3], l16);
        const float d_mine = (v_mine - g_val * kv_mine) * b_val;
        float d_arr[4];
        d_arr[0] = __shfl_sync(0xffffffffu, d_mine, static_cast<int>(hw_base + 0u));
        d_arr[1] = __shfl_sync(0xffffffffu, d_mine, static_cast<int>(hw_base + 4u));
        d_arr[2] = __shfl_sync(0xffffffffu, d_mine, static_cast<int>(hw_base + 8u));
        d_arr[3] = __shfl_sync(0xffffffffu, d_mine, static_cast<int>(hw_base + 12u));

#pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const float dr = d_arr[r];
            s0[r].x = fmaf(k0.x, dr, s0[r].x * g_val);
            s0[r].y = fmaf(k0.y, dr, s0[r].y * g_val);
            s0[r].z = fmaf(k0.z, dr, s0[r].z * g_val);
            s0[r].w = fmaf(k0.w, dr, s0[r].w * g_val);
            s1[r].x = fmaf(k1.x, dr, s1[r].x * g_val);
            s1[r].y = fmaf(k1.y, dr, s1[r].y * g_val);
            s1[r].z = fmaf(k1.z, dr, s1[r].z * g_val);
            s1[r].w = fmaf(k1.w, dr, s1[r].w * g_val);
        }
        if (t + 1u < accepted) __syncthreads();
    }

#pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint2 lo = pack_f32x4_f16x4_u2(s0[r]);
        const uint2 hi = pack_f32x4_f16x4_u2(s1[r]);
        reinterpret_cast<uint4*>(row_base + static_cast<size_t>(r) * S)[l16] = make_uint4(lo.x, lo.y, hi.x, hi.y);
    }
}

// ============================================================================
// qwengine 2.0 (b6cdace): Deferred GDN Fold with cp.async SMEM Staging
// Overlaps 16B cp.async staging of prior round's accepted verify columns (K, V)
// with the coalesced 128-bit FP16 state tile load ahead of pdl_wait(), folds
// pending columns in-register, stores the committed state once (unless write_state
// writes final post-window state), and proceeds directly into the current verify
// window — eliminating a separate gdn_commit_all_layers HBM read pass!
// ============================================================================
__device__ __forceinline__ void gdn_cp_async_16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_src));
#else
    *reinterpret_cast<float4*>(smem_dst) = *reinterpret_cast<const float4*>(gmem_src);
#endif
}

__device__ __forceinline__ void gdn_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

__device__ __forceinline__ void gdn_cp_async_wait_all() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_all;\n" ::);
#endif
}

__device__ __forceinline__ uint32_t gdn_deferred_row_idx(uint32_t t, uint32_t branch_b_start, uint64_t path_packed) {
    if (path_packed != 0ull && t < 8u) {
        return static_cast<uint32_t>((path_packed >> (8u * t)) & 0xFFu);
    }
    return (t == 0u || branch_b_start == 0u) ? t : (branch_b_start + t - 1u);
}

template <bool InlineConv, bool FuseTailNorm = false>
__global__ __launch_bounds__(128, 4) void gdn_recurrent_window_f16_deferred_kernel(
    uint16_t* __restrict__ state_f16,
    const float* __restrict__ qkv,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    float* __restrict__ raw_out,
    uint32_t batch,
    uint32_t qkv_stride,
    uint32_t key_dim,
    uint32_t h_v,
    uint32_t ratio_v_per_k,
    bool write_state,
    const float* __restrict__ pend_qkv,
    const float* __restrict__ pend_conv_in,
    const float* __restrict__ pend_conv_hist,
    const float* __restrict__ pend_conv_w,
    const float* __restrict__ pend_gate,
    const float* __restrict__ pend_beta,
    const uint32_t* __restrict__ pend_accepted_dev,
    uint32_t pend_accepted,
    uint32_t pend_branch_b_start,
    uint64_t pend_path_packed,
    float pend_conv_eps,
    float* __restrict__ final_out = nullptr,
    const float* __restrict__ z_in = nullptr,
    const float* __restrict__ gamma_in = nullptr,
    float eps = 1e-6f
) {
    constexpr uint32_t S = 128u;
    constexpr uint32_t kMaxPend = 8u;
    constexpr float kQScale = 0.08838834764831844f;

    const uint32_t head = blockIdx.x >> 2;
    const uint32_t vtile = blockIdx.x & 3u;
    const uint32_t tid = threadIdx.x;
    const uint32_t hwid = tid >> 4;
    const uint32_t lane = tid & 31u;
    const uint32_t hw_base = lane & 16u;
    const uint32_t l16 = lane & 15u;
    const uint32_t dv0 = vtile * 32u + hwid * 4u;
    const uint32_t dk0 = l16 * 8u;
    const uint32_t qh = head / ratio_v_per_k;

    __shared__ alignas(16) float s_pk[kMaxPend][S];   // 4,096 B: staged pending K (or raw conv_in K)
    __shared__ alignas(16) float s_pv[kMaxPend][32];  // 1,024 B: staged pending V (or raw conv_in V)
    __shared__ float s_pg[kMaxPend];
    __shared__ float s_pb[kMaxPend];
    __shared__ float s_g[16];
    __shared__ float s_b[16];
    __shared__ alignas(16) float s_k_cur[InlineConv ? S : 1];
    __shared__ float s_v_cur[InlineConv ? 32 : 1];
    __shared__ float s_ksq[InlineConv ? 4 : 1];

    uint16_t* row_base = state_f16 + (static_cast<size_t>(head) * S + dv0) * S;

    // -------------------------------------------------------------------------
    // Phase 1 (AHEAD of pdl_wait): Stage pending verify columns via 16B cp.async
    // overlapped with the coalesced 128-bit FP16 state tile load, then fold!
    // -------------------------------------------------------------------------
    uint32_t pend_n = (pend_accepted_dev != nullptr) ? *pend_accepted_dev : pend_accepted;
    if (pend_n > kMaxPend) pend_n = kMaxPend;

    float4 s0[4], s1[4];
    if (pend_n > 0u) {
        const float* const src_qkv = InlineConv ? pend_conv_in : pend_qkv;
        // 32 float4s (128 floats) per token for K -> at most 2 cp.async/thread for pend_n <= 8.
        for (uint32_t task = tid; task < pend_n * 32u; task += 128u) {
            const uint32_t t = task >> 5;
            const uint32_t p4 = task & 31u;
            const uint32_t row = gdn_deferred_row_idx(t, pend_branch_b_start, pend_path_packed);
            const float* g_k = src_qkv + static_cast<size_t>(row) * qkv_stride + key_dim +
                               static_cast<size_t>(qh) * S + p4 * 4u;
            gdn_cp_async_16(&s_pk[t][p4 * 4u], g_k);
        }
        // 8 float4s (32 floats) per token for this CTA's V tile -> at most 1 cp.async/thread.
        for (uint32_t task = tid; task < pend_n * 8u; task += 128u) {
            const uint32_t t = task >> 3;
            const uint32_t p4 = task & 7u;
            const uint32_t row = gdn_deferred_row_idx(t, pend_branch_b_start, pend_path_packed);
            const float* g_v = src_qkv + static_cast<size_t>(row) * qkv_stride + 2u * key_dim +
                               static_cast<size_t>(head) * S + vtile * 32u + p4 * 4u;
            gdn_cp_async_16(&s_pv[t][p4 * 4u], g_v);
        }
        gdn_cp_async_commit();

        if (tid < pend_n) {
            const uint32_t row = gdn_deferred_row_idx(tid, pend_branch_b_start, pend_path_packed);
            s_pg[tid] = expf(pend_gate[static_cast<size_t>(row) * h_v + head]);
            s_pb[tid] = pend_beta[static_cast<size_t>(row) * h_v + head];
        }

        // Overlap coalesced 128-bit FP16 state load with the in-flight cp.async group!
#pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint4 raw = reinterpret_cast<const uint4*>(row_base + static_cast<size_t>(r) * S)[l16];
            s0[r] = unpack_f16x4_u2_f32x4(make_uint2(raw.x, raw.y));
            s1[r] = unpack_f16x4_u2_f32x4(make_uint2(raw.z, raw.w));
        }

        // For InlineConv mode, also prefetch conv weights & pre-round conv history during cp.async!
        float wk0 = 0.0f, wk1 = 0.0f, wk2 = 0.0f, wk3 = 0.0f;
        float hk0 = 0.0f, hk1 = 0.0f, hk2 = 0.0f;
        float wv0 = 0.0f, wv1 = 0.0f, wv2 = 0.0f, wv3 = 0.0f;
        float hv0 = 0.0f, hv1 = 0.0f, hv2 = 0.0f;
        if constexpr (InlineConv) {
            const uint32_t c_k = key_dim + qh * S + tid;
            const float* wk = pend_conv_w + static_cast<size_t>(c_k) * 4u;
            wk0 = wk[0]; wk1 = wk[1]; wk2 = wk[2]; wk3 = wk[3];
            const float* hkp = pend_conv_hist + static_cast<size_t>(c_k) * 3u;
            hk0 = hkp[0]; hk1 = hkp[1]; hk2 = hkp[2];
            if (tid < 32u) {
                const uint32_t c_v = 2u * key_dim + head * S + vtile * 32u + tid;
                const float* wv = pend_conv_w + static_cast<size_t>(c_v) * 4u;
                wv0 = wv[0]; wv1 = wv[1]; wv2 = wv[2]; wv3 = wv[3];
                const float* hvp = pend_conv_hist + static_cast<size_t>(c_v) * 3u;
                hv0 = hvp[0]; hv1 = hvp[1]; hv2 = hvp[2];
            }
        }

        gdn_cp_async_wait_all();
        __syncthreads();

#pragma unroll 1
        for (uint32_t t = 0u; t < pend_n; ++t) {
            float4 k0, k1;
            float v_mine;
            if constexpr (InlineConv) {
                const float vk = s_pk[t][tid];
                const float k_sum = fmaf(hk0, wk0, fmaf(hk1, wk1, fmaf(hk2, wk2, vk * wk3)));
                const float ky = k_sum * sigmoidf(k_sum);
                hk0 = hk1; hk1 = hk2; hk2 = vk;
                const float ksq = warp_sum(ky * ky);
                if (lane == 0u) s_ksq[tid >> 5] = ksq;
                if (tid < 32u) {
                    const float vv = s_pv[t][tid];
                    const float v_sum = fmaf(hv0, wv0, fmaf(hv1, wv1, fmaf(hv2, wv2, vv * wv3)));
                    s_v_cur[tid] = v_sum * sigmoidf(v_sum);
                    hv0 = hv1; hv1 = hv2; hv2 = vv;
                }
                __syncthreads();
                const float k_inv = rsqrtf(s_ksq[0] + s_ksq[1] + s_ksq[2] + s_ksq[3] + pend_conv_eps);
                s_k_cur[tid] = ky * k_inv;
                __syncthreads();
                k0 = *reinterpret_cast<const float4*>(s_k_cur + dk0);
                k1 = *reinterpret_cast<const float4*>(s_k_cur + dk0 + 4u);
                v_mine = s_v_cur[hwid * 4u + (l16 >> 2)];
            } else {
                k0 = *reinterpret_cast<const float4*>(s_pk[t] + dk0);
                k1 = *reinterpret_cast<const float4*>(s_pk[t] + dk0 + 4u);
                v_mine = s_pv[t][hwid * 4u + (l16 >> 2)];
            }
            const float g_val = s_pg[t];
            const float b_val = s_pb[t];

            float kv_p[4];
#pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                kv_p[r] = fmaf(s0[r].x, k0.x, fmaf(s0[r].y, k0.y, fmaf(s0[r].z, k0.z, fmaf(s0[r].w, k0.w,
                          fmaf(s1[r].x, k1.x, fmaf(s1[r].y, k1.y, fmaf(s1[r].z, k1.z, s1[r].w * k1.w)))))));
            }
            const float kv_mine = reduce4_halfwarp(kv_p[0], kv_p[1], kv_p[2], kv_p[3], l16);
            const float d_mine = (v_mine - g_val * kv_mine) * b_val;
            float d_arr[4];
            d_arr[0] = __shfl_sync(0xffffffffu, d_mine, static_cast<int>(hw_base + 0u));
            d_arr[1] = __shfl_sync(0xffffffffu, d_mine, static_cast<int>(hw_base + 4u));
            d_arr[2] = __shfl_sync(0xffffffffu, d_mine, static_cast<int>(hw_base + 8u));
            d_arr[3] = __shfl_sync(0xffffffffu, d_mine, static_cast<int>(hw_base + 12u));
#pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                const float dr = d_arr[r];
                s0[r].x = fmaf(k0.x, dr, s0[r].x * g_val);
                s0[r].y = fmaf(k0.y, dr, s0[r].y * g_val);
                s0[r].z = fmaf(k0.z, dr, s0[r].z * g_val);
                s0[r].w = fmaf(k0.w, dr, s0[r].w * g_val);
                s1[r].x = fmaf(k1.x, dr, s1[r].x * g_val);
                s1[r].y = fmaf(k1.y, dr, s1[r].y * g_val);
                s1[r].z = fmaf(k1.z, dr, s1[r].z * g_val);
                s1[r].w = fmaf(k1.w, dr, s1[r].w * g_val);
            }
            if constexpr (InlineConv) {
                if (t + 1u < pend_n) __syncthreads();
            }
        }

        // In verify mode (write_state == false), commit the post-fold base state back to GDDR7 once!
        // In decode mode (write_state == true), keep s0/s1 in registers and write final post-window state once!
        if (!write_state) {
#pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                const uint2 lo = pack_f32x4_f16x4_u2(s0[r]);
                const uint2 hi = pack_f32x4_f16x4_u2(s1[r]);
                reinterpret_cast<uint4*>(row_base + static_cast<size_t>(r) * S)[l16] = make_uint4(lo.x, lo.y, hi.x, hi.y);
            }
        }
    } else {
        // No pending columns: prefetch FP16 state tile ahead of pdl_wait()!
#pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint4 raw = reinterpret_cast<const uint4*>(row_base + static_cast<size_t>(r) * S)[l16];
            s0[r] = unpack_f16x4_u2_f32x4(make_uint2(raw.x, raw.y));
            s1[r] = unpack_f16x4_u2_f32x4(make_uint2(raw.z, raw.w));
        }
    }

    // -------------------------------------------------------------------------
    // Phase 2 (AFTER pdl_wait): Run current window's `batch` tokens in-register!
    // -------------------------------------------------------------------------
    pdl_wait();
    if (tid < 16u && tid < batch) {
        s_g[tid] = expf(gate[static_cast<size_t>(tid) * h_v + head]);
        s_b[tid] = beta[static_cast<size_t>(tid) * h_v + head];
    }
    __syncthreads();

    for (uint32_t t = 0u; t < batch; ++t) {
        const float* qt = qkv + static_cast<size_t>(t) * qkv_stride;
        const float* kp = qt + key_dim + static_cast<size_t>(qh) * S + dk0;
        const float4 k0 = *reinterpret_cast<const float4*>(kp);
        const float4 k1 = *reinterpret_cast<const float4*>(kp + 4u);
        const float v_mine = qt[2u * key_dim + static_cast<size_t>(head) * S + dv0 + (l16 >> 2)];
        float4 q0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 q1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (raw_out != nullptr) {
            const float* qp = qt + static_cast<size_t>(qh) * S + dk0;
            q0 = *reinterpret_cast<const float4*>(qp);
            q1 = *reinterpret_cast<const float4*>(qp + 4u);
        }

        const float g_val = (t < 16u) ? s_g[t] : expf(gate[static_cast<size_t>(t) * h_v + head]);
        const float b_val = (t < 16u) ? s_b[t] : beta[static_cast<size_t>(t) * h_v + head];

        float kv_p[4];
#pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            kv_p[r] = fmaf(s0[r].x, k0.x, fmaf(s0[r].y, k0.y, fmaf(s0[r].z, k0.z, fmaf(s0[r].w, k0.w,
                      fmaf(s1[r].x, k1.x, fmaf(s1[r].y, k1.y, fmaf(s1[r].z, k1.z, s1[r].w * k1.w)))))));
        }
        const float kv_mine = reduce4_halfwarp(kv_p[0], kv_p[1], kv_p[2], kv_p[3], l16);
        const float d_mine = (v_mine - g_val * kv_mine) * b_val;
        float d_arr[4];
        d_arr[0] = __shfl_sync(0xffffffffu, d_mine, static_cast<int>(hw_base + 0u));
        d_arr[1] = __shfl_sync(0xffffffffu, d_mine, static_cast<int>(hw_base + 4u));
        d_arr[2] = __shfl_sync(0xffffffffu, d_mine, static_cast<int>(hw_base + 8u));
        d_arr[3] = __shfl_sync(0xffffffffu, d_mine, static_cast<int>(hw_base + 12u));

        float o_p[4];
#pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const float dr = d_arr[r];
            s0[r].x = fmaf(k0.x, dr, s0[r].x * g_val);
            s0[r].y = fmaf(k0.y, dr, s0[r].y * g_val);
            s0[r].z = fmaf(k0.z, dr, s0[r].z * g_val);
            s0[r].w = fmaf(k0.w, dr, s0[r].w * g_val);
            s1[r].x = fmaf(k1.x, dr, s1[r].x * g_val);
            s1[r].y = fmaf(k1.y, dr, s1[r].y * g_val);
            s1[r].z = fmaf(k1.z, dr, s1[r].z * g_val);
            s1[r].w = fmaf(k1.w, dr, s1[r].w * g_val);
            if (raw_out != nullptr) {
                o_p[r] = fmaf(s0[r].x, q0.x, fmaf(s0[r].y, q0.y, fmaf(s0[r].z, q0.z, fmaf(s0[r].w, q0.w,
                         fmaf(s1[r].x, q1.x, fmaf(s1[r].y, q1.y, fmaf(s1[r].z, q1.z, s1[r].w * q1.w)))))));
            }
        }
        if (raw_out != nullptr) {
            const float o_mine = reduce4_halfwarp(o_p[0], o_p[1], o_p[2], o_p[3], l16);
            if ((l16 & 3u) == 0u) {
                raw_out[(static_cast<size_t>(t) * h_v + head) * S + dv0 + (l16 >> 2)] = o_mine * kQScale;
            }
        }
    }

    if (write_state) {
#pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint2 lo = pack_f32x4_f16x4_u2(s0[r]);
            const uint2 hi = pack_f32x4_f16x4_u2(s1[r]);
            reinterpret_cast<uint4*>(row_base + static_cast<size_t>(r) * S)[l16] = make_uint4(lo.x, lo.y, hi.x, hi.y);
        }
    }

    if constexpr (FuseTailNorm) {
        __syncthreads();
        __shared__ uint32_t s_is_last;
        if (tid == 0u) {
            s_is_last = (gdn_atom_add_acq_rel(&g_gdn_tail_arrive[head], 1u) == 3u) ? 1u : 0u;
        }
        __syncthreads();
        if (s_is_last) {
            if (tid == 0u) g_gdn_tail_arrive[head] = 0u;
            const uint32_t wid = tid >> 5;
            const float4 g = reinterpret_cast<const float4*>(gamma_in)[lane];
            for (uint32_t t = wid; t < batch; t += 4u) {
                const size_t b4 = (static_cast<size_t>(t) * h_v + head) * 32u + lane;
                const float4 a = gdn_ld_cg_f4(reinterpret_cast<const float4*>(raw_out) + b4);
                const float4 zv = reinterpret_cast<const float4*>(z_in)[b4];
                float sum_sq = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, a.w * a.w)));
                sum_sq = warp_sum(sum_sq);
                const float inv_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + eps);
                float4 outv;
                outv.x = (a.x * inv_rms * g.x) * sigmoidf(zv.x);
                outv.y = (a.y * inv_rms * g.y) * sigmoidf(zv.y);
                outv.z = (a.z * inv_rms * g.z) * sigmoidf(zv.z);
                outv.w = (a.w * inv_rms * g.w) * sigmoidf(zv.w);
                reinterpret_cast<float4*>(final_out)[b4] = outv;
            }
        }
    }
    pdl_trigger();
}

// 1 block of 128 threads per (value head h = blockIdx.x, token b = blockIdx.y).
__global__ void gdn_out_norm_gate_kernel(const float* __restrict__ attn,
                                         const float* __restrict__ z,
                                         const float* __restrict__ gamma,
                                         float* __restrict__ out,
                                         uint32_t h_v,
                                         uint32_t head_dim,
                                         float eps) {
    const uint32_t h = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const size_t base = (static_cast<size_t>(b) * h_v + h) * head_dim;
    const float g_w = (tid < head_dim) ? gamma[tid] : 0.0f;
    pdl_wait();
    const float x = (tid < head_dim) ? attn[base + tid] : 0.0f;
    float sum_sq = x * x;
    __shared__ float smem[4];
    sum_sq = warp_sum(sum_sq);
    if ((tid & 31u) == 0) smem[tid >> 5] = sum_sq;
    __syncthreads();
    float total = (tid < 4u) ? smem[tid] : 0.0f;
    total = warp_sum(total);
    __shared__ float inv_rms;
    if (tid == 0) inv_rms = rsqrtf(total / static_cast<float>(head_dim) + eps);
    __syncthreads();
    if (tid < head_dim) {
        const float norm_x = x * inv_rms * g_w;
        out[base + tid] = norm_x * sigmoidf(z[base + tid]);
    }
    pdl_trigger();
}

// Vectorized zero-barrier 1-warp/head float4 GDN output RMSNorm * sigmoid(z) (head_dim == 128).
// Eliminates both __syncthreads(), SMEM traffic, and scalar 32-bit loads/stores (4x wider 128-bit LDG/STG).
// Packs 4 warps/CTA (128 threads = 4 heads/CTA) at B>=4 (64 CTAs on 26 SMs -> 4x lower CTA launch overhead)
// and 1 warp/CTA at B<4 (32..96 CTAs -> full 26-SM coverage!).
__global__ void __launch_bounds__(128)
gdn_out_norm_gate_v2_kernel(const float* __restrict__ attn,
                            const float* __restrict__ z,
                            const float* __restrict__ gamma,
                            float* __restrict__ out,
                            uint32_t total_heads,
                            float eps,
                            uint8_t* __restrict__ q8_out = nullptr,
                            int32_t* __restrict__ q8_sum16 = nullptr,
                            float* __restrict__ q8_sc = nullptr,
                            uint32_t h_v = 0u) {
    const uint32_t head_idx = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31u;  // 0..31 (4 floats/lane = 128 floats/head)
    // Preload read-only gamma weights before pdl_wait() to hide launch/tail latency.
    const float4 g = reinterpret_cast<const float4*>(gamma)[lane];
    pdl_wait();
    if (head_idx < total_heads) {
        const size_t base4 = static_cast<size_t>(head_idx) * 32u + lane;
        const float4 a = reinterpret_cast<const float4*>(attn)[base4];
        const float4 zv = reinterpret_cast<const float4*>(z)[base4];
        float sum_sq = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, a.w * a.w)));
        sum_sq = warp_sum(sum_sq);
        const float inv_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + eps);
        float4 outv;
        outv.x = (a.x * inv_rms * g.x) * sigmoidf(zv.x);
        outv.y = (a.y * inv_rms * g.y) * sigmoidf(zv.y);
        outv.z = (a.z * inv_rms * g.z) * sigmoidf(zv.z);
        outv.w = (a.w * inv_rms * g.w) * sigmoidf(zv.w);
        reinterpret_cast<float4*>(out)[base4] = outv;
        if (q8_out != nullptr) {
            // EXTENSA_GDN_Q8_FUSE: also the Q6-GEMV int8 form of out (row b = token, columns head * 128 + 4 * lane),
            // the bytes quantize_x_q8_sm61 would compute before the gdn_out GEMV (whole warp active: head_idx is
            // uniform per warp).
            const uint32_t b = head_idx / h_v;
            const uint32_t hd = head_idx - b * h_v;
            ::extensa::ops::q8q6_x4_warp_store(outv, q8_out, q8_sum16, q8_sc, b, hd * 128u + lane * 4u, h_v * 128u);
        }
    }
    pdl_trigger();
}

static bool use_gdn_norm_v2() {
    if (const char* env = EXTENSA_ENV("EXTENSA_GDN_NORM_V2"); env && env[0] != '\0') {
        return std::atoi(env) != 0;
    }
    return true;
}

static bool launch_gdn_out_norm_gate(const char* name,
                                     const float* attn_dev,
                                     const float* z_dev,
                                     const float* gamma_dev,
                                     float* out_dev,
                                     uint32_t h_v,
                                     uint32_t head_dim,
                                     float eps,
                                     uint32_t batch,
                                     cudaStream_t cs,
                                     std::string& err,
                                     uint8_t* q8_out = nullptr,
                                     int32_t* q8_sum16 = nullptr,
                                     float* q8_sc = nullptr,
                                     bool* q8_written = nullptr) {
    if (q8_written != nullptr) *q8_written = false;
    if (batch == 0u || h_v == 0u) return true;
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(attn_dev) | reinterpret_cast<uintptr_t>(z_dev) |
          reinterpret_cast<uintptr_t>(gamma_dev) | reinterpret_cast<uintptr_t>(out_dev)) & 15u) == 0u;
    if (head_dim == 128u && aligned16 && use_gdn_norm_v2()) {
        const uint32_t total_heads = h_v * batch;
        const uint32_t warps_per_cta = (total_heads >= 128u) ? 4u : 1u;
        const uint32_t grid_x = (total_heads + warps_per_cta - 1u) / warps_per_cta;
        const bool q8 = (q8_out != nullptr && q8_sum16 != nullptr && q8_sc != nullptr);
        if (!pdl_launch(name, err, gdn_out_norm_gate_v2_kernel,
                        dim3(grid_x), dim3(warps_per_cta * 32u), 0, cs,
                        attn_dev, z_dev, gamma_dev, out_dev, total_heads, eps,
                        q8 ? q8_out : nullptr, q8 ? q8_sum16 : nullptr, q8 ? q8_sc : nullptr, h_v)) {
            return false;
        }
        if (q8_written != nullptr) *q8_written = q8;
        return true;
    }
    return pdl_launch(name, err, gdn_out_norm_gate_kernel,
                      dim3(h_v, batch), dim3(128u), 0, cs,
                      attn_dev, z_dev, gamma_dev, out_dev, h_v, head_dim, eps);
}

// Phase 7C: Fused GDN output RMSNorm * sigmoid(z) -> per-token FP8-E4M3 + scale.
// 1 CTA of 256 threads (8 warps) per token b = blockIdx.x; handles head_dim == 128, h_v <= 32.
// Keeps gamma[128] and all gated outputs in registers (0 SMEM spills, 100% coalesced loads + uint32 stores).
template <bool kBf16Z, bool kF16Attn = false>
__global__ void __launch_bounds__(256, 4)
gdn_out_norm_gate_to_fp8_kernel(const void* __restrict__ attn,
                                const void* __restrict__ z,
                                const float* __restrict__ gamma,
                                uint8_t* __restrict__ dst_fp8,
                                float* __restrict__ dst_scales,
                                uint32_t h_v,
                                float eps) {
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const float4 g = reinterpret_cast<const float4*>(gamma)[lane];
    const size_t tok_base = static_cast<size_t>(b) * h_v * 128u;

    pdl_wait();
    float4 v_reg[4];
    float tmax = 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t h = warp + k * 8u;
        if (h < h_v) {
            const size_t h_base = tok_base + static_cast<size_t>(h) * 128u;
            float4 a;
            if constexpr (kF16Attn) {
                const uint2 ar = reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(attn) + h_base)[lane];
                a = unpack_f16x4_u2_f32x4(ar);
            } else {
                a = reinterpret_cast<const float4*>(static_cast<const float*>(attn) + h_base)[lane];
            }
            float4 zv;
            if constexpr (kBf16Z) {
                const uint2 zr = reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(z) + h_base)[lane];
                const float2 z01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zr.x));
                const float2 z23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zr.y));
                zv = make_float4(z01.x, z01.y, z23.x, z23.y);
            } else {
                zv = reinterpret_cast<const float4*>(static_cast<const float*>(z) + h_base)[lane];
            }
            float sum_sq = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
            sum_sq = warp_sum(sum_sq);
            const float inv_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + eps);
            float4 outv;
            outv.x = a.x * inv_rms * g.x * sigmoidf(zv.x);
            outv.y = a.y * inv_rms * g.y * sigmoidf(zv.y);
            outv.z = a.z * inv_rms * g.z * sigmoidf(zv.z);
            outv.w = a.w * inv_rms * g.w * sigmoidf(zv.w);
            v_reg[k] = outv;
            tmax = fmaxf(tmax, fmaxf(fmaxf(fabsf(outv.x), fabsf(outv.y)),
                                     fmaxf(fabsf(outv.z), fabsf(outv.w))));
        }
    }

    tmax = ::extensa::ops::detail::warp_reduce_max_abs_f32(tmax);
    __shared__ float s_wmax[8];
    __shared__ float s_inv_scale;
    if (lane == 0u) s_wmax[warp] = tmax;
    __syncthreads();
    if (warp == 0u) {
        float bm = (lane < 8u) ? s_wmax[lane] : 0.0f;
        bm = ::extensa::ops::detail::warp_reduce_max_abs_f32(bm);
        if (lane == 0u) {
            const float scale = fmaxf(bm * (1.0f / 448.0f), 1e-30f);
            dst_scales[b] = scale;
            s_inv_scale = 1.0f / scale;
        }
    }
    __syncthreads();
    const float inv_s = s_inv_scale;

#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t h = warp + k * 8u;
        if (h < h_v) {
            const size_t h_base = tok_base + static_cast<size_t>(h) * 128u;
            const float4 outv = v_reg[k];
            const uint16_t lo = f32x2_to_fp8x2_u16(outv.x * inv_s, outv.y * inv_s);
            const uint16_t hi = f32x2_to_fp8x2_u16(outv.z * inv_s, outv.w * inv_s);
            reinterpret_cast<uint32_t*>(dst_fp8 + h_base)[lane] =
                static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16u);
        }
    }
    pdl_trigger();
}

// ============================================================================
// Chunk-64 32x32 Schur-Complement WY GDN Prefill (Blackwell / Ampere / Ada)
//   - gdn_wy_prep_kernel:          Grid (h_v, n_chunks), Block 128, 33.5 KiB SMEM, 0 spills
//   - gdn_wy_state_and_out_kernel: Grid (h_v, 4),        Block 256, 28.9 KiB SMEM, 0 spills
// Preserves Extensa's global FP32 state layout [h_v, K=128, V=128] via coalesced SMEM
// transpose once on load and once on store per prefill tile.
// ============================================================================
struct GdnWyScratchLayout {
    uint32_t n_chunks{0};
    uint32_t c_pad{0};
    uint64_t off_W{0};
    uint64_t off_U{0};
    uint64_t off_Q{0};
    uint64_t off_K{0};
    uint64_t off_M{0};
    uint64_t off_G{0};
    uint64_t total_bytes{0};

    static GdnWyScratchLayout compute(uint32_t batch, uint32_t h_v) {
        GdnWyScratchLayout L{};
        if (batch == 0u || h_v == 0u) return L;
        L.n_chunks = (batch + 63u) / 64u;
        L.c_pad = L.n_chunks * 64u;
        auto align256 = [](uint64_t v) { return (v + 255ull) & ~255ull; };
        const uint64_t mat_bytes = static_cast<uint64_t>(h_v) * L.c_pad * 128ull * sizeof(__nv_bfloat16);
        const uint64_t mqk_bytes = static_cast<uint64_t>(h_v) * L.n_chunks * 64ull * 64ull * sizeof(__nv_bfloat16);
        const uint64_t gl_bytes = static_cast<uint64_t>(h_v) * L.n_chunks * sizeof(float);
        uint64_t off = 0;
        L.off_W = off; off = align256(off + mat_bytes);
        L.off_U = off; off = align256(off + mat_bytes);
        L.off_Q = off; off = align256(off + mat_bytes);
        L.off_K = off; off = align256(off + mat_bytes);
        L.off_M = off; off = align256(off + mqk_bytes);
        L.off_G = off; off = align256(off + gl_bytes);
        L.total_bytes = off;
        return L;
    }
};

union GdnWyPrepSmem {
    struct QkView {
        alignas(16) __nv_bfloat16 s_q[64][132];   // 16,896 B (offset 0)
        alignas(16) __nv_bfloat16 s_k[64][132];   // 16,896 B (offset 16,896)
    } qk;
    struct AkView {
        alignas(16) float         s_A[64][66];    // 16,896 B (offset 0)
        alignas(16) __nv_bfloat16 s_k2[64][132];  // 16,896 B (offset 16,896)
    } ak;
    struct InvView {
        alignas(16) float         s_A2[64][66];   // 16,896 B (offset 0)
        alignas(16) float         s_T[64][66];    // 16,896 B (offset 16,896)
    } inv;
    struct SchurView {
        alignas(16) __nv_bfloat16 s_T00t[32][34]; //  2,176 B
        alignas(16) __nv_bfloat16 s_T11[32][34];  //  2,176 B
        alignas(16) __nv_bfloat16 s_A10[32][34];  //  2,176 B
        alignas(16) __nv_bfloat16 s_Bt[32][34];   //  2,176 B (8,704 B total <= 16,896 B)
        alignas(16) uint8_t       pad_to_16896[16896 - 8704];
        alignas(16) float         s_T_keep[64][66]; // EXACT offset 16,896!
    } schur;
    struct MmView {
        alignas(16) __nv_bfloat16 s_x[64][132];   // 16,896 B (offset 0)
        alignas(16) __nv_bfloat16 s_Tbf[64][68];  //  8,704 B (offset 16,896)
    } mm;
};

static_assert(sizeof(GdnWyPrepSmem) == 33792u, "GdnWyPrepSmem must stay 33,792 B");
static_assert(offsetof(GdnWyPrepSmem::QkView, s_k) == 16896u, "QkView::s_k offset");
static_assert(offsetof(GdnWyPrepSmem::AkView, s_k2) == 16896u, "AkView::s_k2 offset");
static_assert(offsetof(GdnWyPrepSmem::InvView, s_T) == 16896u, "InvView::s_T offset");
static_assert(offsetof(GdnWyPrepSmem::SchurView, s_T_keep) == 16896u, "SchurView::s_T_keep offset");
static_assert(offsetof(GdnWyPrepSmem::MmView, s_Tbf) == 16896u, "MmView::s_Tbf offset");

__global__ __launch_bounds__(128, 2) void gdn_wy_prep_kernel(
    const float* __restrict__ qkv,         // [batch, qkv_stride] (post-conv FP32, pre-L2-norm)
    const float* __restrict__ alpha,       // [batch, h_v] (raw a)
    const float* __restrict__ beta_in,     // [batch, h_v] (raw b)
    const float* __restrict__ dt_bias,     // [h_v]
    const float* __restrict__ a_negexp,    // [h_v] (-exp(A_log))
    __nv_bfloat16* __restrict__ W_chunk,   // [h_v, c_pad, 128]
    __nv_bfloat16* __restrict__ U_tilde,   // [h_v, c_pad, 128]
    __nv_bfloat16* __restrict__ Q_scaled,  // [h_v, c_pad, 128]
    __nv_bfloat16* __restrict__ K_scaled,  // [h_v, c_pad, 128]
    __nv_bfloat16* __restrict__ M_qk,      // [h_v, n_chunks, 64, 64]
    float* __restrict__ G_last,            // [h_v, n_chunks]
    uint32_t batch,
    uint32_t c_pad,
    uint32_t n_chunks,
    uint32_t qkv_stride,
    uint32_t key_dim,
    uint32_t h_v,
    uint32_t ratio_v_per_k,
    float eps
) {
    __shared__ GdnWyPrepSmem sm;
    __shared__ float s_beta[64];
    __shared__ float s_G[64];

    const uint32_t vh = blockIdx.x;
    const uint32_t ch = blockIdx.y;
    const uint32_t kh = vh / ratio_v_per_k;
    const uint32_t b0 = ch * 64u;
    if (b0 >= batch) return;
    const int nb = (batch - b0 < 64u) ? static_cast<int>(batch - b0) : 64;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const float nA = a_negexp[vh];
    const float dtb = dt_bias[vh];
    constexpr float kQScale = 0.08838834764831844f;

    // 1. Load FP32 Q, K from post-conv qkv, L2-normalize (+ kQScale on Q), compute beta & g_t.
    for (int t = wid; t < 64; t += 4) {
        if (t < nb) {
            const float* row = qkv + static_cast<size_t>(b0 + t) * qkv_stride;
            const float4 qv = reinterpret_cast<const float4*>(row + static_cast<size_t>(kh) * 128u)[lane];
            const float4 kv = reinterpret_cast<const float4*>(row + key_dim + static_cast<size_t>(kh) * 128u)[lane];
            float qsq = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w)));
            float ksq = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w)));
            qsq = warp_sum(qsq);
            ksq = warp_sum(ksq);
            const float qi = rsqrtf(qsq + eps) * kQScale;
            const float ki = rsqrtf(ksq + eps);
            const __nv_bfloat162 qout0 = __floats2bfloat162_rn(qv.x * qi, qv.y * qi);
            const __nv_bfloat162 qout1 = __floats2bfloat162_rn(qv.z * qi, qv.w * qi);
            const __nv_bfloat162 kout0 = __floats2bfloat162_rn(kv.x * ki, kv.y * ki);
            const __nv_bfloat162 kout1 = __floats2bfloat162_rn(kv.z * ki, kv.w * ki);
            reinterpret_cast<uint2*>(&sm.qk.s_q[t][0])[lane] = make_uint2(
                *reinterpret_cast<const uint32_t*>(&qout0), *reinterpret_cast<const uint32_t*>(&qout1));
            reinterpret_cast<uint2*>(&sm.qk.s_k[t][0])[lane] = make_uint2(
                *reinterpret_cast<const uint32_t*>(&kout0), *reinterpret_cast<const uint32_t*>(&kout1));
            if (lane == 0) {
                const size_t off = static_cast<size_t>(b0 + t) * h_v + vh;
                const float b_raw = beta_in[off];
                const float a_raw = alpha[off];
                s_beta[t] = sigmoidf(b_raw);
                const float sp_in = a_raw + dtb;
                const float sp = (sp_in > 20.0f) ? sp_in : log1pf(expf(sp_in));
                s_G[t] = nA * sp;
            }
        } else {
            reinterpret_cast<uint2*>(&sm.qk.s_q[t][0])[lane] = make_uint2(0u, 0u);
            reinterpret_cast<uint2*>(&sm.qk.s_k[t][0])[lane] = make_uint2(0u, 0u);
            if (lane == 0) {
                s_beta[t] = 0.0f;
                s_G[t] = 0.0f;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        float acc = 0.0f;
        for (int t = 0; t < nb; ++t) {
            acc += s_G[t];
            s_G[t] = acc;
        }
        const float gl = acc;
        for (int t = nb; t < 64; ++t) s_G[t] = gl;
        G_last[static_cast<size_t>(vh) * n_chunks + ch] = expf(gl);
    }
    __syncthreads();

    const float G_end = s_G[nb - 1];
    const size_t head_tok_off = static_cast<size_t>(vh) * c_pad + b0;

    // 2. Write Q_scaled, K_scaled, and K_be (staged into W_chunk).
    for (int t = wid; t < 64; t += 4) {
        const float eg = (t < nb) ? expf(s_G[t]) : 0.0f;
        const float egl = (t < nb) ? expf(G_end - s_G[t]) : 0.0f;
        const float be = (t < nb) ? (s_beta[t] * eg) : 0.0f;
        const uint2 q2 = reinterpret_cast<const uint2*>(&sm.qk.s_q[t][0])[lane];
        const uint2 k2 = reinterpret_cast<const uint2*>(&sm.qk.s_k[t][0])[lane];
        const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&q2);
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&k2);
        const float2 qf0 = __bfloat1622float2(qp[0]);
        const float2 qf1 = __bfloat1622float2(qp[1]);
        const float2 kf0 = __bfloat1622float2(kp[0]);
        const float2 kf1 = __bfloat1622float2(kp[1]);
        const __nv_bfloat162 qs0 = __floats2bfloat162_rn(qf0.x * eg, qf0.y * eg);
        const __nv_bfloat162 qs1 = __floats2bfloat162_rn(qf1.x * eg, qf1.y * eg);
        const __nv_bfloat162 ks0 = __floats2bfloat162_rn(kf0.x * egl, kf0.y * egl);
        const __nv_bfloat162 ks1 = __floats2bfloat162_rn(kf1.x * egl, kf1.y * egl);
        const __nv_bfloat162 kb0 = __floats2bfloat162_rn(kf0.x * be, kf0.y * be);
        const __nv_bfloat162 kb1 = __floats2bfloat162_rn(kf1.x * be, kf1.y * be);
        reinterpret_cast<uint2*>(Q_scaled + (head_tok_off + t) * 128u)[lane] = make_uint2(
            *reinterpret_cast<const uint32_t*>(&qs0), *reinterpret_cast<const uint32_t*>(&qs1));
        reinterpret_cast<uint2*>(K_scaled + (head_tok_off + t) * 128u)[lane] = make_uint2(
            *reinterpret_cast<const uint32_t*>(&ks0), *reinterpret_cast<const uint32_t*>(&ks1));
        reinterpret_cast<uint2*>(W_chunk + (head_tok_off + t) * 128u)[lane] = make_uint2(
            *reinterpret_cast<const uint32_t*>(&kb0), *reinterpret_cast<const uint32_t*>(&kb1));
    }

    // 3. Causal intra-chunk attention matrix M_qk[64, 64] = (Q @ K^T) * exp(G[r] - G[c]) for c <= r.
    {
        const int r0 = wid * 16;
        const int r_lo = r0 + grp;
        const int r_hi = r0 + grp + 8;
        const float G_lo = s_G[r_lo];
        const float G_hi = s_G[r_hi];
        __nv_bfloat16* mqk_base = M_qk + (static_cast<size_t>(vh) * n_chunks + ch) * 64u * 64u;
#pragma unroll
        for (int nc = 0; nc < 8; ++nc) {
            const int c0 = nc * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            if (c0 <= r0 + 15) {
#pragma unroll
                for (int ki = 0; ki < 8; ++ki) {
                    const int ko = ki * 16;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.qk.s_q[r_lo][ko + t4 * 2]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.qk.s_q[r_hi][ko + t4 * 2]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.qk.s_q[r_lo][ko + 8 + t4 * 2]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.qk.s_q[r_hi][ko + 8 + t4 * 2]);
                    const uint32_t b0m = *reinterpret_cast<const uint32_t*>(&sm.qk.s_k[c0 + grp][ko + t4 * 2]);
                    const uint32_t b1m = *reinterpret_cast<const uint32_t*>(&sm.qk.s_k[c0 + grp][ko + 8 + t4 * 2]);
                    mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0m, b1m);
                }
            }
            const int col0 = c0 + t4 * 2;
            const int col1 = col0 + 1;
            const float v0 = (r_lo < nb && col0 <= r_lo) ? (d0 * expf(G_lo - s_G[col0])) : 0.0f;
            const float v1 = (r_lo < nb && col1 <= r_lo) ? (d1 * expf(G_lo - s_G[col1])) : 0.0f;
            const float v2 = (r_hi < nb && col0 <= r_hi) ? (d2 * expf(G_hi - s_G[col0])) : 0.0f;
            const float v3 = (r_hi < nb && col1 <= r_hi) ? (d3 * expf(G_hi - s_G[col1])) : 0.0f;
            *reinterpret_cast<__nv_bfloat162*>(mqk_base + r_lo * 64 + col0) = __floats2bfloat162_rn(v0, v1);
            *reinterpret_cast<__nv_bfloat162*>(mqk_base + r_hi * 64 + col0) = __floats2bfloat162_rn(v2, v3);
        }
    }
    __syncthreads();

    // 4. Strictly lower-triangular A[64, 64] into sm.ak.s_A (reuses s_q slot while s_k2 aliases s_k).
    {
        const int r0 = wid * 16;
        const int r_lo = r0 + grp;
        const int r_hi = r0 + grp + 8;
        const float G_lo = s_G[r_lo];
        const float G_hi = s_G[r_hi];
        const float B_lo = s_beta[r_lo];
        const float B_hi = s_beta[r_hi];
#pragma unroll
        for (int nc = 0; nc < 8; ++nc) {
            const int c0 = nc * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            if (c0 < r0 + 15) {
#pragma unroll
                for (int ki = 0; ki < 8; ++ki) {
                    const int ko = ki * 16;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.ak.s_k2[r_lo][ko + t4 * 2]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.ak.s_k2[r_hi][ko + t4 * 2]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.ak.s_k2[r_lo][ko + 8 + t4 * 2]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.ak.s_k2[r_hi][ko + 8 + t4 * 2]);
                    const uint32_t b0m = *reinterpret_cast<const uint32_t*>(&sm.ak.s_k2[c0 + grp][ko + t4 * 2]);
                    const uint32_t b1m = *reinterpret_cast<const uint32_t*>(&sm.ak.s_k2[c0 + grp][ko + 8 + t4 * 2]);
                    mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0m, b1m);
                }
            }
            const int col0 = c0 + t4 * 2;
            const int col1 = col0 + 1;
            sm.ak.s_A[r_lo][col0] = (r_lo < nb && col0 < r_lo) ? (B_lo * expf(G_lo - s_G[col0]) * d0) : 0.0f;
            sm.ak.s_A[r_lo][col1] = (r_lo < nb && col1 < r_lo) ? (B_lo * expf(G_lo - s_G[col1]) * d1) : 0.0f;
            sm.ak.s_A[r_hi][col0] = (r_hi < nb && col0 < r_hi) ? (B_hi * expf(G_hi - s_G[col0]) * d2) : 0.0f;
            sm.ak.s_A[r_hi][col1] = (r_hi < nb && col1 < r_hi) ? (B_hi * expf(G_hi - s_G[col1]) * d3) : 0.0f;
        }
    }
    __syncthreads();

    // 5. Parallel 32x32 Schur-Complement inversion T = (I + A)^-1.
    //    Step 5a: Invert T_00 (threads 0..31) & T_11 (threads 32..63) in parallel; zero T_01 (threads 64..127).
    if (tid < 32) {
        const int s = tid;
        const int nb0 = (nb < 32) ? nb : 32;
        for (int t = 0; t < s; ++t) sm.inv.s_T[t][s] = 0.0f;
        sm.inv.s_T[s][s] = (s < nb0) ? 1.0f : 0.0f;
        for (int t = s + 1; t < nb0; ++t) {
            float acc = 0.0f;
            for (int j = s; j < t; ++j) acc = fmaf(sm.inv.s_A2[t][j], sm.inv.s_T[j][s], acc);
            sm.inv.s_T[t][s] = -acc;
        }
        for (int t = (s + 1 > nb0 ? s + 1 : nb0); t < 32; ++t) sm.inv.s_T[t][s] = 0.0f;
    } else if (tid < 64) {
        const int s = tid;
        for (int t = 32; t < s; ++t) sm.inv.s_T[t][s] = 0.0f;
        sm.inv.s_T[s][s] = (s < nb) ? 1.0f : 0.0f;
        for (int t = s + 1; t < nb; ++t) {
            float acc = 0.0f;
            for (int j = s; j < t; ++j) acc = fmaf(sm.inv.s_A2[t][j], sm.inv.s_T[j][s], acc);
            sm.inv.s_T[t][s] = -acc;
        }
        for (int t = (s + 1 > nb ? s + 1 : nb); t < 64; ++t) sm.inv.s_T[t][s] = 0.0f;
    } else {
        const int idx0 = tid - 64;
        for (int i = idx0; i < 32 * 32; i += 64) {
            sm.inv.s_T[i >> 5][32 + (i & 31)] = 0.0f;
        }
    }
    __syncthreads();

    // Step 5b: Stage A_10[32, 32] in registers before reusing s_A2 as sm.schur (s_T_keep untouched!).
    float a10_reg[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int idx = tid + k * 128;
        a10_reg[k] = sm.inv.s_A2[32 + (idx >> 5)][idx & 31];
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int idx = tid + k * 128;
        const int r = idx >> 5;
        const int c = idx & 31;
        sm.schur.s_A10[r][c] = __float2bfloat16(a10_reg[k]);
        sm.schur.s_T00t[c][r] = __float2bfloat16(sm.schur.s_T_keep[r][c]);
        sm.schur.s_T11[r][c] = __float2bfloat16(sm.schur.s_T_keep[32 + r][32 + c]);
    }
    __syncthreads();

    // Step 5c: B = A_10 @ T_00 via Tensor Cores -> store B^T into sm.schur.s_Bt.
    {
        const int r0 = (wid >> 1) * 16;
        const int c_base = (wid & 1) * 16;
        const int r_lo = r0 + grp;
        const int r_hi = r0 + grp + 8;
#pragma unroll
        for (int nc = 0; nc < 2; ++nc) {
            const int c0 = c_base + nc * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
            for (int ki = 0; ki < 2; ++ki) {
                const int ko = ki * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_A10[r_lo][ko + t4 * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_A10[r_hi][ko + t4 * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_A10[r_lo][ko + 8 + t4 * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_A10[r_hi][ko + 8 + t4 * 2]);
                const uint32_t b0m = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T00t[c0 + grp][ko + t4 * 2]);
                const uint32_t b1m = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T00t[c0 + grp][ko + 8 + t4 * 2]);
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0m, b1m);
            }
            const int col0 = c0 + t4 * 2;
            const int col1 = col0 + 1;
            sm.schur.s_Bt[col0][r_lo] = __float2bfloat16(d0);
            sm.schur.s_Bt[col1][r_lo] = __float2bfloat16(d1);
            sm.schur.s_Bt[col0][r_hi] = __float2bfloat16(d2);
            sm.schur.s_Bt[col1][r_hi] = __float2bfloat16(d3);
        }
    }
    __syncthreads();

    // Step 5d: T_10 = -T_11 @ B -> write into s_T_keep[32..63][0..31].
    {
        const int r0 = (wid >> 1) * 16;
        const int c_base = (wid & 1) * 16;
        const int r_lo = r0 + grp;
        const int r_hi = r0 + grp + 8;
#pragma unroll
        for (int nc = 0; nc < 2; ++nc) {
            const int c0 = c_base + nc * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
            for (int ki = 0; ki < 2; ++ki) {
                const int ko = ki * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T11[r_lo][ko + t4 * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T11[r_hi][ko + t4 * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T11[r_lo][ko + 8 + t4 * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T11[r_hi][ko + 8 + t4 * 2]);
                const uint32_t b0m = *reinterpret_cast<const uint32_t*>(&sm.schur.s_Bt[c0 + grp][ko + t4 * 2]);
                const uint32_t b1m = *reinterpret_cast<const uint32_t*>(&sm.schur.s_Bt[c0 + grp][ko + 8 + t4 * 2]);
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0m, b1m);
            }
            const int col0 = c0 + t4 * 2;
            const int col1 = col0 + 1;
            sm.schur.s_T_keep[32 + r_lo][col0] = (32 + r_lo < nb) ? -d0 : 0.0f;
            sm.schur.s_T_keep[32 + r_lo][col1] = (32 + r_lo < nb) ? -d1 : 0.0f;
            sm.schur.s_T_keep[32 + r_hi][col0] = (32 + r_hi < nb) ? -d2 : 0.0f;
            sm.schur.s_T_keep[32 + r_hi][col1] = (32 + r_hi < nb) ? -d3 : 0.0f;
        }
    }
    __syncthreads();

    // Compact FP32 s_T -> BF16 sm.mm.s_Tbf (via sm.mm.s_x so offset-16896 copy is race-free).
    for (int i = tid; i < 64 * 32; i += 128) {
        const int r = i >> 5;
        const int c2 = (i & 31) * 2;
        *reinterpret_cast<__nv_bfloat162*>(&sm.mm.s_x[r][c2]) =
            __floats2bfloat162_rn(sm.inv.s_T[r][c2], sm.inv.s_T[r][c2 + 1]);
    }
    __syncthreads();
    for (int i = tid; i < 64 * 32; i += 128) {
        const int r = i >> 5;
        const int c2 = (i & 31) * 2;
        *reinterpret_cast<__nv_bfloat162*>(&sm.mm.s_Tbf[r][c2]) =
            *reinterpret_cast<const __nv_bfloat162*>(&sm.mm.s_x[r][c2]);
    }
    __syncthreads();

    // 6. WY Factors: W_chunk = T @ K_be (pass=0), U_tilde = T @ (beta * V) (pass=1).
    for (int pass = 0; pass < 2; ++pass) {
        for (int dh = 0; dh < 2; ++dh) {
            for (int t = wid; t < 64; t += 4) {
                if (pass == 0) {
                    const __nv_bfloat162 v2 = reinterpret_cast<const __nv_bfloat162*>(
                        W_chunk + (head_tok_off + t) * 128u + dh * 64)[lane];
                    sm.mm.s_x[lane * 2 + 0][t] = v2.x;
                    sm.mm.s_x[lane * 2 + 1][t] = v2.y;
                } else if (t < nb) {
                    const float* vrow = qkv + static_cast<size_t>(b0 + t) * qkv_stride
                                      + 2u * key_dim + static_cast<size_t>(vh) * 128u + dh * 64;
                    const float bt = s_beta[t];
                    const float2 vf = *reinterpret_cast<const float2*>(vrow + lane * 2);
                    sm.mm.s_x[lane * 2 + 0][t] = __float2bfloat16(vf.x * bt);
                    sm.mm.s_x[lane * 2 + 1][t] = __float2bfloat16(vf.y * bt);
                } else {
                    sm.mm.s_x[lane * 2 + 0][t] = __float2bfloat16(0.0f);
                    sm.mm.s_x[lane * 2 + 1][t] = __float2bfloat16(0.0f);
                }
            }
            __syncthreads();

            const int r0 = wid * 16;
            const int r_lo = r0 + grp;
            const int r_hi = r0 + grp + 8;
            __nv_bfloat16* dst_base = (pass == 0) ? W_chunk : U_tilde;
#pragma unroll
            for (int nc = 0; nc < 8; ++nc) {
                const int d0 = nc * 8;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
                for (int ki = 0; ki < 4; ++ki) {
                    const int ko = ki * 16;
                    if (ko > r0 + 15) break;
                    const uint32_t ta0 = *reinterpret_cast<const uint32_t*>(&sm.mm.s_Tbf[r_lo][ko + t4 * 2]);
                    const uint32_t ta1 = *reinterpret_cast<const uint32_t*>(&sm.mm.s_Tbf[r_hi][ko + t4 * 2]);
                    const uint32_t ta2 = *reinterpret_cast<const uint32_t*>(&sm.mm.s_Tbf[r_lo][ko + 8 + t4 * 2]);
                    const uint32_t ta3 = *reinterpret_cast<const uint32_t*>(&sm.mm.s_Tbf[r_hi][ko + 8 + t4 * 2]);
                    const uint32_t xb0 = *reinterpret_cast<const uint32_t*>(&sm.mm.s_x[d0 + grp][ko + t4 * 2]);
                    const uint32_t xb1 = *reinterpret_cast<const uint32_t*>(&sm.mm.s_x[d0 + grp][ko + 8 + t4 * 2]);
                    mma_m16n8k16_bf16(a0, a1, a2, a3, ta0, ta1, ta2, ta3, xb0, xb1);
                }
                const int col = dh * 64 + d0 + t4 * 2;
                *reinterpret_cast<__nv_bfloat162*>(dst_base + (head_tok_off + r_lo) * 128u + col) =
                    __floats2bfloat162_rn(a0, a1);
                *reinterpret_cast<__nv_bfloat162*>(dst_base + (head_tok_off + r_hi) * 128u + col) =
                    __floats2bfloat162_rn(a2, a3);
            }
            __syncthreads();
        }
    }
}

// Stage 2 (Legacy Chunk-64 BF16): V_TILE=32 WY State Carry & Output.
// Grid: dim3(h_v, 4), Block: 256 (8 warps = 2 V-halves of 16 dims x 4 warps).
// SMEM: 8,448 + 4,224 + 16,896 = 29,568 B (28.9 KiB <= 48 KiB; 3 CTAs/SM on RTX 5060).
template <bool kFp16TransposedState>
__global__ __launch_bounds__(256, 3) void gdn_wy_state_and_out_kernel(
    const __nv_bfloat16* __restrict__ W_chunk,
    const __nv_bfloat16* __restrict__ U_tilde,
    const __nv_bfloat16* __restrict__ Q_scaled,
    const __nv_bfloat16* __restrict__ K_scaled,
    const __nv_bfloat16* __restrict__ M_qk,
    const float* __restrict__ G_last,
    void* __restrict__ state_void,      // FP32 [h_v, K=128, V=128] or FP16 [h_v, V=128, K=128]
    float* __restrict__ out,            // [batch, h_v * 128] FP32 (optional; nullptr for state-only)
    uint32_t batch,
    uint32_t c_pad,
    uint32_t n_chunks,
    uint32_t h_v,
    bool write_state
) {
    __shared__ alignas(16) __nv_bfloat16 s_S[2][16][132];   //  8,448 B
    __shared__ alignas(16) __nv_bfloat16 s_Ut[2][16][66];   //  4,224 B
    union {
        alignas(16) __nv_bfloat16 s_Kt[128][66];            // 16,896 B
        alignas(16) float         s_trans[128][33];         // 16,896 B (coalesced [K,V] <-> [V,K] transpose)
    } __shared__ u_kt;

    if (n_chunks == 0u) return;

    const uint32_t vh = blockIdx.x;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int vh_loc = wid >> 2;  // 0..1
    const int wid4 = wid & 3;     // 0..3
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int v_tile_base = static_cast<int>(blockIdx.y) * 32;
    const int v0 = v_tile_base + vh_loc * 16;
    const int v_lo_loc = vh_loc * 16 + grp;
    const int v_hi_loc = v_lo_loc + 8;

    float S[4][4];
    if constexpr (kFp16TransposedState) {
        const __half* head_f16 = static_cast<const __half*>(state_void)
                               + (static_cast<size_t>(vh) * 128u + static_cast<size_t>(v_tile_base)) * 128u;
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int kc = wid4 * 32 + kt * 8 + t4 * 2;
            const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(head_f16 + static_cast<size_t>(v_lo_loc) * 128u + kc));
            const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(head_f16 + static_cast<size_t>(v_hi_loc) * 128u + kc));
            S[kt][0] = f01.x;
            S[kt][1] = f01.y;
            S[kt][2] = f23.x;
            S[kt][3] = f23.y;
        }
    } else {
        // 1. Coalesced load of Extensa state[vh, K=0..127, V=v_tile_base..v_tile_base+31] -> transposed S[4][4]
        float* head_state = static_cast<float*>(state_void) + static_cast<size_t>(vh) * 128u * 128u + v_tile_base;
#pragma unroll
        for (int k = wid; k < 128; k += 8) {
            u_kt.s_trans[k][lane] = head_state[static_cast<size_t>(k) * 128u + lane];
        }
        __syncthreads();

#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int kc = wid4 * 32 + kt * 8 + t4 * 2;
            S[kt][0] = u_kt.s_trans[kc][v_lo_loc];
            S[kt][1] = u_kt.s_trans[kc + 1][v_lo_loc];
            S[kt][2] = u_kt.s_trans[kc][v_hi_loc];
            S[kt][3] = u_kt.s_trans[kc + 1][v_hi_loc];
        }
        __syncthreads();
    }

    const size_t head_tok_base = static_cast<size_t>(vh) * c_pad;
    const int r0 = wid4 * 16;
    const int r_lo = r0 + grp;
    const int r_hi = r0 + grp + 8;

    for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
        const uint32_t b0 = ch * 64u;
        const int nb = (batch - b0 < 64u) ? static_cast<int>(batch - b0) : 64;

        // Stage BF16 copy of S[V_half=16, K=128] into s_S and cooperatively preload K_scaled^T[128, 64].
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int kc = wid4 * 32 + kt * 8 + t4 * 2;
            *reinterpret_cast<__nv_bfloat162*>(&s_S[vh_loc][grp][kc]) = __floats2bfloat162_rn(S[kt][0], S[kt][1]);
            *reinterpret_cast<__nv_bfloat162*>(&s_S[vh_loc][grp + 8][kc]) = __floats2bfloat162_rn(S[kt][2], S[kt][3]);
        }
        for (int t = wid; t < 64; t += 8) {
            const uint2 k2 = reinterpret_cast<const uint2*>(K_scaled + (head_tok_base + b0 + t) * 128u)[lane];
            const __nv_bfloat16* kp = reinterpret_cast<const __nv_bfloat16*>(&k2);
            u_kt.s_Kt[lane * 4 + 0][t] = kp[0];
            u_kt.s_Kt[lane * 4 + 1][t] = kp[1];
            u_kt.s_Kt[lane * 4 + 2][t] = kp[2];
            u_kt.s_Kt[lane * 4 + 3][t] = kp[3];
        }
        __syncthreads();

        // U = U_tilde - W_chunk @ S^T -> store transposed into s_Ut[vh_loc][16][66].
        {
            const __nv_bfloat16* w_lo = W_chunk + (head_tok_base + b0 + r_lo) * 128u;
            const __nv_bfloat16* w_hi = W_chunk + (head_tok_base + b0 + r_hi) * 128u;
            float u0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float u1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                const int ko = ki * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(w_lo + ko + t4 * 2);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(w_hi + ko + t4 * 2);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(w_lo + ko + 8 + t4 * 2);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(w_hi + ko + 8 + t4 * 2);
                const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][grp][ko + t4 * 2]);
                const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][grp][ko + 8 + t4 * 2]);
                const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][8 + grp][ko + t4 * 2]);
                const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][8 + grp][ko + 8 + t4 * 2]);
                mma_m16n8k16_bf16(u0[0], u0[1], u0[2], u0[3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_bf16(u1[0], u1[1], u1[2], u1[3], a0, a1, a2, a3, b10, b11);
            }
            const __nv_bfloat16* ut_lo = U_tilde + (head_tok_base + b0 + r_lo) * 128u + v0;
            const __nv_bfloat16* ut_hi = U_tilde + (head_tok_base + b0 + r_hi) * 128u + v0;
            const float2 tlo0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ut_lo + t4 * 2));
            const float2 thi0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ut_hi + t4 * 2));
            const float2 tlo1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ut_lo + 8 + t4 * 2));
            const float2 thi1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ut_hi + 8 + t4 * 2));
            const float mlo = (r_lo < nb) ? 1.0f : 0.0f;
            const float mhi = (r_hi < nb) ? 1.0f : 0.0f;
            s_Ut[vh_loc][t4 * 2 + 0][r_lo]     = __float2bfloat16((tlo0.x - u0[0]) * mlo);
            s_Ut[vh_loc][t4 * 2 + 1][r_lo]     = __float2bfloat16((tlo0.y - u0[1]) * mlo);
            s_Ut[vh_loc][t4 * 2 + 0][r_hi]     = __float2bfloat16((thi0.x - u0[2]) * mhi);
            s_Ut[vh_loc][t4 * 2 + 1][r_hi]     = __float2bfloat16((thi0.y - u0[3]) * mhi);
            s_Ut[vh_loc][8 + t4 * 2 + 0][r_lo] = __float2bfloat16((tlo1.x - u1[0]) * mlo);
            s_Ut[vh_loc][8 + t4 * 2 + 1][r_lo] = __float2bfloat16((tlo1.y - u1[1]) * mlo);
            s_Ut[vh_loc][8 + t4 * 2 + 0][r_hi] = __float2bfloat16((thi1.x - u1[2]) * mhi);
            s_Ut[vh_loc][8 + t4 * 2 + 1][r_hi] = __float2bfloat16((thi1.y - u1[3]) * mhi);
        }
        __syncthreads();

        // O = Q_scaled @ S^T + M_qk @ U -> write FP32 out[batch, h_v * 128].
        if (out != nullptr) {
            const __nv_bfloat16* q_lo = Q_scaled + (head_tok_base + b0 + r_lo) * 128u;
            const __nv_bfloat16* q_hi = Q_scaled + (head_tok_base + b0 + r_hi) * 128u;
            float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                const int ko = ki * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(q_lo + ko + t4 * 2);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(q_hi + ko + t4 * 2);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(q_lo + ko + 8 + t4 * 2);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(q_hi + ko + 8 + t4 * 2);
                const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][grp][ko + t4 * 2]);
                const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][grp][ko + 8 + t4 * 2]);
                const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][8 + grp][ko + t4 * 2]);
                const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][8 + grp][ko + 8 + t4 * 2]);
                mma_m16n8k16_bf16(o0[0], o0[1], o0[2], o0[3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_bf16(o1[0], o1[1], o1[2], o1[3], a0, a1, a2, a3, b10, b11);
            }
            const __nv_bfloat16* m_base = M_qk + (static_cast<size_t>(vh) * n_chunks + ch) * 64u * 64u;
            const __nv_bfloat16* m_lo = m_base + r_lo * 64;
            const __nv_bfloat16* m_hi = m_base + r_hi * 64;
#pragma unroll
            for (int ti = 0; ti < 4; ++ti) {
                const int to = ti * 16;
                if (to > r0 + 15) break;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(m_lo + to + t4 * 2);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(m_hi + to + t4 * 2);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(m_lo + to + 8 + t4 * 2);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(m_hi + to + 8 + t4 * 2);
                const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][grp][to + t4 * 2]);
                const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][grp][to + 8 + t4 * 2]);
                const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][8 + grp][to + t4 * 2]);
                const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][8 + grp][to + 8 + t4 * 2]);
                mma_m16n8k16_bf16(o0[0], o0[1], o0[2], o0[3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_bf16(o1[0], o1[1], o1[2], o1[3], a0, a1, a2, a3, b10, b11);
            }
            if (r_lo < nb) {
                float* out_lo = out + (static_cast<size_t>(b0 + r_lo) * h_v + vh) * 128u + v0;
                *reinterpret_cast<float2*>(out_lo + t4 * 2) = make_float2(o0[0], o0[1]);
                *reinterpret_cast<float2*>(out_lo + 8 + t4 * 2) = make_float2(o1[0], o1[1]);
            }
            if (r_hi < nb) {
                float* out_hi = out + (static_cast<size_t>(b0 + r_hi) * h_v + vh) * 128u + v0;
                *reinterpret_cast<float2*>(out_hi + t4 * 2) = make_float2(o0[2], o0[3]);
                *reinterpret_cast<float2*>(out_hi + 8 + t4 * 2) = make_float2(o1[2], o1[3]);
            }
        }

        // S = G_last * S + U^T @ K_scaled (FP32 accumulation in registers!).
        const float gl = G_last[static_cast<size_t>(vh) * n_chunks + ch];
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            S[kt][0] *= gl;
            S[kt][1] *= gl;
            S[kt][2] *= gl;
            S[kt][3] *= gl;
        }
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            const int to = ti * 16;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][grp][to + t4 * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][8 + grp][to + t4 * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][grp][to + 8 + t4 * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][8 + grp][to + 8 + t4 * 2]);
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int kr = wid4 * 32 + kt * 8 + grp;
                const uint32_t b0m = *reinterpret_cast<const uint32_t*>(&u_kt.s_Kt[kr][to + t4 * 2]);
                const uint32_t b1m = *reinterpret_cast<const uint32_t*>(&u_kt.s_Kt[kr][to + 8 + t4 * 2]);
                mma_m16n8k16_bf16(S[kt][0], S[kt][1], S[kt][2], S[kt][3], a0, a1, a2, a3, b0m, b1m);
            }
        }
        __syncthreads();
    }

    // 2. Store final FP32 S[4][4] back to global state.
    if (write_state) {
        if constexpr (kFp16TransposedState) {
            __half* head_f16 = static_cast<__half*>(state_void)
                             + (static_cast<size_t>(vh) * 128u + static_cast<size_t>(v_tile_base)) * 128u;
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int kc = wid4 * 32 + kt * 8 + t4 * 2;
                const uint32_t p01 = pack_f32x2_f16x2_u32(S[kt][0], S[kt][1]);
                const uint32_t p23 = pack_f32x2_f16x2_u32(S[kt][2], S[kt][3]);
                *reinterpret_cast<uint32_t*>(head_f16 + static_cast<size_t>(v_lo_loc) * 128u + kc) = p01;
                *reinterpret_cast<uint32_t*>(head_f16 + static_cast<size_t>(v_hi_loc) * 128u + kc) = p23;
            }
        } else {
            float* head_state = static_cast<float*>(state_void) + static_cast<size_t>(vh) * 128u * 128u + v_tile_base;
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int kc = wid4 * 32 + kt * 8 + t4 * 2;
                u_kt.s_trans[kc][v_lo_loc] = S[kt][0];
                u_kt.s_trans[kc + 1][v_lo_loc] = S[kt][1];
                u_kt.s_trans[kc][v_hi_loc] = S[kt][2];
                u_kt.s_trans[kc + 1][v_hi_loc] = S[kt][3];
            }
            __syncthreads();
#pragma unroll
            for (int k = wid; k < 128; k += 8) {
                head_state[static_cast<size_t>(k) * 128u + lane] = u_kt.s_trans[k][lane];
            }
        }
    }
}

// ============================================================================
// Phase 8B: 2-Pass Chunk-32 FP16 Tensor Core WY GDN Prefill (10-bit FP16 operands + FP32 accumulate)
//   - Pass 1 (`gdn_wy_prep_v3_kernel`): Grid (h_k, n_chunks), Block 128 (21.8 KiB SMEM -> 4 CTAs/SM).
//     Computes QK = Q @ K^T and KK = K @ K^T ONCE per key head via FP16 MMA (f32 acc),
//     solves 32x32 T = (I + A)^-1 in pure FP32 per value head, emits compact 4,864 B GdnWyChunkRec
//     (7.5x smaller scratch than legacy Chunk-64: 2.38 MiB @ T=512, 4.75 MiB @ T=1024!).
//   - Pass 2 (`gdn_wy_scan_v3_kernel`): Grid (4, h_v) [same head's 4 V-tiles share L2 in same wave!],
//     Block 128 (exact 24.0 KiB SMEM -> 4 CTAs/SM = 16 warps/SM, 5 barriers/chunk, 0 spills).
//     Keeps S[32][128] register-resident in FP32 MMA accumulators, uses 16B XOR-swizzled SMEM + ldmatrix
//     (including hardware .trans for K^T) + volatile global prefetch + optional FP16 QKV/out I/O!
// ============================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void gdn_mma_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
}
#else
// Keep pre-sm_80 software MMA fallback out-of-line so sm_61/sm_75 compile cleanly & quickly!
__device__ __noinline__ void gdn_mma_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t gdn_smem_u32_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void gdn_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr
) {
    const uint32_t addr = gdn_smem_u32_addr(ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
}

__device__ __forceinline__ void gdn_ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* ptr) {
    const uint32_t addr = gdn_smem_u32_addr(ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr)
    );
}

__device__ __forceinline__ void gdn_ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* ptr) {
    const uint32_t addr = gdn_smem_u32_addr(ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr)
    );
}
#endif

__device__ __forceinline__ int swiz128(int r, int c) {
    return (c & 7) | (((c >> 3) ^ (r & 7)) << 3);
}

__device__ __forceinline__ int swiz32(int r, int c) {
    return (c & 7) | (((c >> 3) ^ ((r >> 1) & 3)) << 3);
}

__device__ __forceinline__ void load_a_128(
    const __half (&tile)[32][128], int r0, int ko, int lane,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int lr = r0 + (lane & 15);
    const int lc = ko + ((lane >> 4) << 3);
    gdn_ldmatrix_x4(a0, a1, a2, a3, &tile[lr][swiz128(lr, lc)]);
#else
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    a0 = *reinterpret_cast<const uint32_t*>(&tile[r0 + grp][swiz128(r0 + grp, ko + t4 * 2)]);
    a1 = *reinterpret_cast<const uint32_t*>(&tile[r0 + grp + 8][swiz128(r0 + grp + 8, ko + t4 * 2)]);
    a2 = *reinterpret_cast<const uint32_t*>(&tile[r0 + grp][swiz128(r0 + grp, ko + 8 + t4 * 2)]);
    a3 = *reinterpret_cast<const uint32_t*>(&tile[r0 + grp + 8][swiz128(r0 + grp + 8, ko + 8 + t4 * 2)]);
#endif
}

__device__ __forceinline__ void load_b_128(
    const __half (&tile)[32][128], int c0, int ko, int lane,
    uint32_t& b0, uint32_t& b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int lr = c0 + (lane & 7);
    const int lc = ko + (((lane >> 3) & 1) << 3);
    gdn_ldmatrix_x2(b0, b1, &tile[lr][swiz128(lr, lc)]);
#else
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    b0 = *reinterpret_cast<const uint32_t*>(&tile[c0 + grp][swiz128(c0 + grp, ko + t4 * 2)]);
    b1 = *reinterpret_cast<const uint32_t*>(&tile[c0 + grp][swiz128(c0 + grp, ko + 8 + t4 * 2)]);
#endif
}

__device__ __forceinline__ void load_b_128_trans(
    const __half (&tile)[32][128], int to, int kc, int lane,
    uint32_t& b0, uint32_t& b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int lr = to + (lane & 15);
    gdn_ldmatrix_x2_trans(b0, b1, &tile[lr][swiz128(lr, kc)]);
#else
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const __half h00 = tile[to + t4 * 2][swiz128(to + t4 * 2, kc + grp)];
    const __half h01 = tile[to + t4 * 2 + 1][swiz128(to + t4 * 2 + 1, kc + grp)];
    const __half h10 = tile[to + 8 + t4 * 2][swiz128(to + 8 + t4 * 2, kc + grp)];
    const __half h11 = tile[to + 8 + t4 * 2 + 1][swiz128(to + 8 + t4 * 2 + 1, kc + grp)];
    const __half2 p0 = __halves2half2(h00, h01);
    const __half2 p1 = __halves2half2(h10, h11);
    b0 = *reinterpret_cast<const uint32_t*>(&p0);
    b1 = *reinterpret_cast<const uint32_t*>(&p1);
#endif
}

__device__ __forceinline__ void load_a_32(
    const __half (&tile)[32][32], int r0, int ko, int lane,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int lr = r0 + (lane & 15);
    const int lc = ko + ((lane >> 4) << 3);
    gdn_ldmatrix_x4(a0, a1, a2, a3, &tile[lr][swiz32(lr, lc)]);
#else
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    a0 = *reinterpret_cast<const uint32_t*>(&tile[r0 + grp][swiz32(r0 + grp, ko + t4 * 2)]);
    a1 = *reinterpret_cast<const uint32_t*>(&tile[r0 + grp + 8][swiz32(r0 + grp + 8, ko + t4 * 2)]);
    a2 = *reinterpret_cast<const uint32_t*>(&tile[r0 + grp][swiz32(r0 + grp, ko + 8 + t4 * 2)]);
    a3 = *reinterpret_cast<const uint32_t*>(&tile[r0 + grp + 8][swiz32(r0 + grp + 8, ko + 8 + t4 * 2)]);
#endif
}

__device__ __forceinline__ void load_b_32(
    const __half (&tile)[32][32], int c0, int ko, int lane,
    uint32_t& b0, uint32_t& b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int lr = c0 + (lane & 7);
    const int lc = ko + (((lane >> 3) & 1) << 3);
    gdn_ldmatrix_x2(b0, b1, &tile[lr][swiz32(lr, lc)]);
#else
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    b0 = *reinterpret_cast<const uint32_t*>(&tile[c0 + grp][swiz32(c0 + grp, ko + t4 * 2)]);
    b1 = *reinterpret_cast<const uint32_t*>(&tile[c0 + grp][swiz32(c0 + grp, ko + 8 + t4 * 2)]);
#endif
}

__device__ __forceinline__ float4 ld_global_nc_f4(const float* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    float4 v;
    asm volatile("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const float4*>(ptr);
#endif
}

__device__ __forceinline__ float2 ld_global_nc_f2(const float* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    float2 v;
    asm volatile("ld.global.nc.v2.f32 {%0, %1}, [%2];\n"
                 : "=f"(v.x), "=f"(v.y)
                 : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const float2*>(ptr);
#endif
}

__device__ __forceinline__ uint4 ld_global_nc_u4(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

__device__ __forceinline__ void gdn_pow2_scale(float max_abs, float& out_scale, float& out_inv_scale) {
    if (max_abs <= 1e-30f) {
        out_scale = 1.0f;
        out_inv_scale = 1.0f;
        return;
    }
    const int bits = __float_as_int(max_abs);
    const int true_exp = ((bits >> 23) & 0xFF) - 127;
    // Scale max_abs into [4.0, 8.0) -> exact power of 2, guarantees f16-acc cross sum <= 8192 << 65504!
    int shift = 2 - true_exp;
    if (shift > 100) shift = 100;
    if (shift < -100) shift = -100;
    out_scale = __int_as_float((shift + 127) << 23);
    out_inv_scale = __int_as_float((-shift + 127) << 23);
}

__device__ __forceinline__ uint2 ld_global_nc_u2(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint2 v;
    asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];\n"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const uint2*>(ptr);
#endif
}

template <bool kF16Qkv>
__device__ __forceinline__ float4 gdn_load_qkv_vec4(const void* qkv_base, size_t elem_off) {
    if constexpr (kF16Qkv) {
        return unpack_f16x4_u2_f32x4(ld_global_nc_u2(static_cast<const uint16_t*>(qkv_base) + elem_off));
    } else {
        return ld_global_nc_f4(static_cast<const float*>(qkv_base) + elem_off);
    }
}

template <bool kF16Qkv>
__device__ __forceinline__ float2 gdn_load_qkv_vec2(const void* qkv_base, size_t elem_off) {
    if constexpr (kF16Qkv) {
        const uint32_t raw = *reinterpret_cast<const uint32_t*>(static_cast<const uint16_t*>(qkv_base) + elem_off);
        return __half22float2(*reinterpret_cast<const __half2*>(&raw));
    } else {
        return ld_global_nc_f2(static_cast<const float*>(qkv_base) + elem_off);
    }
}

struct alignas(16) GdnWyV2Header {
    const void* qkv;
    uint32_t batch;
    uint32_t n_chunks;
    uint32_t qkv_stride;
    uint32_t key_dim;
    uint32_t h_k;
    uint32_t h_v;
    uint32_t ratio_v_per_k;
    uint32_t pad[55];
};
static_assert(sizeof(GdnWyV2Header) == 256u, "GdnWyV2Header must be 256 B");

struct alignas(16) GdnWyChunkRec {
    __half t_f16[32][32];      // 2,048 B (scaled by 2^t_exp)
    __half p_f16[32][32];      // 2,048 B (scaled by 2^p_exp)
    float  beta[32];           //   128 B
    float  exp_G[32];          //   128 B
    float  exp_Glast_m_G[32];  //   128 B
    float  inv_norm_q[32];     //   128 B (1 / ||q||, WITHOUT kQScale)
    float  inv_norm_k[32];     //   128 B (1 / ||k||)
    float  G_last;             //     4 B
    float  t_inv_scale;        //     4 B
    float  p_inv_scale;        //     4 B
    int32_t nb;                //     4 B
    uint32_t pad[28];          //   112 B
};
static_assert(sizeof(GdnWyChunkRec) == 4864u, "GdnWyChunkRec must be 4,864 B (128B aligned)");

struct GdnWyV2ScratchLayout {
    uint32_t n_chunks{0};
    uint64_t off_recs{256ull};
    uint64_t total_bytes{0};

    static GdnWyV2ScratchLayout compute(uint32_t batch, uint32_t h_v) {
        GdnWyV2ScratchLayout L{};
        if (batch == 0u || h_v == 0u) return L;
        L.n_chunks = (batch + 31u) / 32u;
        L.off_recs = sizeof(GdnWyV2Header);
        const uint64_t rec_bytes = static_cast<uint64_t>(h_v) * L.n_chunks * sizeof(GdnWyChunkRec);
        L.total_bytes = (L.off_recs + rec_bytes + 255ull) & ~255ull;
        return L;
    }
};

union GdnWyPrepV3Smem {
    struct QkView {
        alignas(16) __half q[32][128];     //  8,192 B
        alignas(16) __half k[32][128];     //  8,192 B
    } qk;  // 16,384 B
    struct SolveView {
        alignas(16) float s_QK[32][33];    //  4,224 B
        alignas(16) float s_KK[32][33];    //  4,224 B
        alignas(16) float s_A[32][33];     //  4,224 B
        alignas(16) float s_T[32][33];     //  4,224 B
        alignas(16) float s_P[32][33];     //  4,224 B
    } solve;  // 21,120 B
};
static_assert(sizeof(GdnWyPrepV3Smem) == 21120u, "GdnWyPrepV3Smem must be 21,120 B");

template <bool kF16Qkv>
__global__ __launch_bounds__(128, 4) void gdn_wy_prep_v3_kernel(
    const void* __restrict__ qkv,
    const float* __restrict__ alpha,
    const float* __restrict__ beta_in,
    const float* __restrict__ dt_bias,
    const float* __restrict__ a_negexp,
    GdnWyV2Header* __restrict__ hdr,
    GdnWyChunkRec* __restrict__ recs,
    uint32_t batch,
    uint32_t n_chunks,
    uint32_t qkv_stride,
    uint32_t key_dim,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t ratio_v_per_k,
    float eps
) {
    __shared__ GdnWyPrepV3Smem sm;
    __shared__ float s_inv_q[32];
    __shared__ float s_inv_k[32];
    __shared__ float s_beta[32];
    __shared__ float s_G[32];
    __shared__ float s_expG[32];
    __shared__ float s_expGl[32];
    __shared__ float s_wmax[4];
    __shared__ float s_G_end;
    __shared__ float s_G_last;
    __shared__ float s_t_scale;
    __shared__ float s_t_inv_scale;
    __shared__ float s_p_scale;
    __shared__ float s_p_inv_scale;

    const uint32_t kh = blockIdx.x;
    const uint32_t ch = blockIdx.y;
    const int tid = static_cast<int>(threadIdx.x);
    if (kh == 0u && ch == 0u && tid == 0) {
        hdr->qkv = qkv;
        hdr->batch = batch;
        hdr->n_chunks = n_chunks;
        hdr->qkv_stride = qkv_stride;
        hdr->key_dim = key_dim;
        hdr->h_k = h_k;
        hdr->h_v = h_v;
        hdr->ratio_v_per_k = ratio_v_per_k;
    }

    const uint32_t b0 = ch * 32u;
    if (b0 >= batch) return;
    const int nb = (batch - b0 < 32u) ? static_cast<int>(batch - b0) : 32;

    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    constexpr float kQScale = 0.08838834764831844f;

    // 1. Load Q & K ONCE per key head, L2-normalize into FP16 swizzled SMEM.
    for (int t = wid; t < 32; t += 4) {
        const int col = lane * 4;
        const int sw = swiz128(t, col);
        if (t < nb) {
            const size_t row_off = static_cast<size_t>(b0 + t) * qkv_stride;
            const float4 qv = gdn_load_qkv_vec4<kF16Qkv>(qkv, row_off + static_cast<size_t>(kh) * 128u + col);
            const float4 kv = gdn_load_qkv_vec4<kF16Qkv>(qkv, row_off + key_dim + static_cast<size_t>(kh) * 128u + col);
            const float qsq = warp_sum(fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w))));
            const float ksq = warp_sum(fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w))));
            const float qi = rsqrtf(qsq + eps);
            const float ki = rsqrtf(ksq + eps);
            if (lane == 0) {
                s_inv_q[t] = qi;
                s_inv_k[t] = ki;
            }
            *reinterpret_cast<uint2*>(&sm.qk.q[t][sw]) =
                pack_f32x4_f16x4_u2(make_float4(qv.x * qi, qv.y * qi, qv.z * qi, qv.w * qi));
            *reinterpret_cast<uint2*>(&sm.qk.k[t][sw]) =
                pack_f32x4_f16x4_u2(make_float4(kv.x * ki, kv.y * ki, kv.z * ki, kv.w * ki));
        } else {
            if (lane == 0) {
                s_inv_q[t] = 0.0f;
                s_inv_k[t] = 0.0f;
            }
            *reinterpret_cast<uint2*>(&sm.qk.q[t][sw]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&sm.qk.k[t][sw]) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    // 2. Compute lower-triangular QK = Q_norm @ K_norm^T and KK = K_norm @ K_norm^T ONCE per key head!
    const int tm = wid >> 1;
    const int cn = wid & 1;
    const int r0 = tm * 16;
    const int c0 = cn * 16;
    float qk0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float qk1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float kk0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float kk1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (c0 <= r0 + 15) {
#pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            const int ko = ki * 16;
            uint32_t qa0, qa1, qa2, qa3, ka0, ka1, ka2, ka3;
            uint32_t kb00, kb01, kb10, kb11;
            load_a_128(sm.qk.q, r0, ko, lane, qa0, qa1, qa2, qa3);
            load_a_128(sm.qk.k, r0, ko, lane, ka0, ka1, ka2, ka3);
            load_b_128(sm.qk.k, c0, ko, lane, kb00, kb01);
            load_b_128(sm.qk.k, c0 + 8, ko, lane, kb10, kb11);
            gdn_mma_f16_f32(qk0[0], qk0[1], qk0[2], qk0[3], qa0, qa1, qa2, qa3, kb00, kb01);
            gdn_mma_f16_f32(qk1[0], qk1[1], qk1[2], qk1[3], qa0, qa1, qa2, qa3, kb10, kb11);
            gdn_mma_f16_f32(kk0[0], kk0[1], kk0[2], kk0[3], ka0, ka1, ka2, ka3, kb00, kb01);
            gdn_mma_f16_f32(kk1[0], kk1[1], kk1[2], kk1[3], ka0, ka1, ka2, ka3, kb10, kb11);
        }
    }
    __syncthreads();

    {
        const int r_lo = r0 + grp;
        const int r_hi = r_lo + 8;
        const int col0 = c0 + t4 * 2;
        const int col2 = c0 + 8 + t4 * 2;
        sm.solve.s_QK[r_lo][col0] = qk0[0];
        sm.solve.s_QK[r_lo][col0 + 1] = qk0[1];
        sm.solve.s_QK[r_hi][col0] = qk0[2];
        sm.solve.s_QK[r_hi][col0 + 1] = qk0[3];
        sm.solve.s_QK[r_lo][col2] = qk1[0];
        sm.solve.s_QK[r_lo][col2 + 1] = qk1[1];
        sm.solve.s_QK[r_hi][col2] = qk1[2];
        sm.solve.s_QK[r_hi][col2 + 1] = qk1[3];

        sm.solve.s_KK[r_lo][col0] = kk0[0];
        sm.solve.s_KK[r_lo][col0 + 1] = kk0[1];
        sm.solve.s_KK[r_hi][col0] = kk0[2];
        sm.solve.s_KK[r_hi][col0 + 1] = kk0[3];
        sm.solve.s_KK[r_lo][col2] = kk1[0];
        sm.solve.s_KK[r_lo][col2 + 1] = kk1[1];
        sm.solve.s_KK[r_hi][col2] = kk1[2];
        sm.solve.s_KK[r_hi][col2 + 1] = kk1[3];
    }
    __syncthreads();

    // 3. Per value head: pure FP32 32x32 triangular solve T=(I+A)^-1, emit 4,864 B GdnWyChunkRec!
    for (uint32_t vr = 0u; vr < ratio_v_per_k; ++vr) {
        const uint32_t vh = kh * ratio_v_per_k + vr;
        const float nA = a_negexp[vh];
        const float dtb = dt_bias[vh];

        if (tid < 32) {
            if (tid < nb) {
                const size_t off = static_cast<size_t>(b0 + tid) * h_v + vh;
                s_beta[tid] = sigmoidf(beta_in[off]);
                const float sp_in = alpha[off] + dtb;
                const float sp = (sp_in > 20.0f) ? sp_in : log1pf(expf(sp_in));
                s_G[tid] = nA * sp;
            } else {
                s_beta[tid] = 0.0f;
                s_G[tid] = 0.0f;
            }
        }
        __syncthreads();

        if (tid == 0) {
            float acc = 0.0f;
            for (int t = 0; t < nb; ++t) {
                acc += s_G[t];
                s_G[t] = acc;
            }
            const float gl = acc;
            for (int t = nb; t < 32; ++t) s_G[t] = gl;
            s_G_end = gl;
            s_G_last = expf(gl);
        }
        __syncthreads();

        if (tid < 32) {
            s_expG[tid] = (tid < nb) ? expf(s_G[tid]) : 0.0f;
            s_expGl[tid] = (tid < nb) ? expf(s_G_end - s_G[tid]) : 0.0f;
        }

        float p_max_loc = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int idx = tid + k * 128;
            const int r = idx >> 5;
            const int c = idx & 31;
            const bool valid_p = (r < nb && c <= r);
            const float decay = valid_p ? expf(s_G[r] - s_G[c]) : 0.0f;
            const float pval = valid_p ? (kQScale * decay * sm.solve.s_QK[r][c]) : 0.0f;
            const float aval = (r < nb && c < r) ? (s_beta[r] * decay * sm.solve.s_KK[r][c]) : 0.0f;
            sm.solve.s_P[r][c] = pval;
            sm.solve.s_A[r][c] = aval;
            p_max_loc = fmaxf(p_max_loc, fabsf(pval));
        }
        p_max_loc = ::extensa::ops::detail::warp_reduce_max_abs_f32(p_max_loc);
        if (lane == 0) s_wmax[wid] = p_max_loc;
        __syncthreads();

        if (tid < 32) {
            const int s = tid;
            for (int r = 0; r < s; ++r) sm.solve.s_T[r][s] = 0.0f;
            const float diag = (s < nb) ? 1.0f : 0.0f;
            sm.solve.s_T[s][s] = diag;
            float t_max_loc = diag;
            for (int r = s + 1; r < nb; ++r) {
                float acc = 0.0f;
                for (int j = s; j < r; ++j) {
                    acc = fmaf(sm.solve.s_A[r][j], sm.solve.s_T[j][s], acc);
                }
                const float tv = -acc;
                sm.solve.s_T[r][s] = tv;
                t_max_loc = fmaxf(t_max_loc, fabsf(tv));
            }
            for (int r = (s + 1 > nb ? s + 1 : nb); r < 32; ++r) sm.solve.s_T[r][s] = 0.0f;
            const float t_max = ::extensa::ops::detail::warp_reduce_max_abs_f32(t_max_loc);
            if (tid == 0) {
                const float p_max = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
                gdn_pow2_scale(t_max, s_t_scale, s_t_inv_scale);
                gdn_pow2_scale(p_max, s_p_scale, s_p_inv_scale);
            }
        }
        __syncthreads();

        GdnWyChunkRec* rec = recs + static_cast<size_t>(vh) * n_chunks + ch;
        const int wr = tid >> 2;
        const int wc = (tid & 3) * 8;
        const float ts = s_t_scale;
        const float ps = s_p_scale;
        const uint4 tf = make_uint4(
            pack_f32x2_f16x2_u32(sm.solve.s_T[wr][wc + 0] * ts, sm.solve.s_T[wr][wc + 1] * ts),
            pack_f32x2_f16x2_u32(sm.solve.s_T[wr][wc + 2] * ts, sm.solve.s_T[wr][wc + 3] * ts),
            pack_f32x2_f16x2_u32(sm.solve.s_T[wr][wc + 4] * ts, sm.solve.s_T[wr][wc + 5] * ts),
            pack_f32x2_f16x2_u32(sm.solve.s_T[wr][wc + 6] * ts, sm.solve.s_T[wr][wc + 7] * ts));
        const uint4 pf = make_uint4(
            pack_f32x2_f16x2_u32(sm.solve.s_P[wr][wc + 0] * ps, sm.solve.s_P[wr][wc + 1] * ps),
            pack_f32x2_f16x2_u32(sm.solve.s_P[wr][wc + 2] * ps, sm.solve.s_P[wr][wc + 3] * ps),
            pack_f32x2_f16x2_u32(sm.solve.s_P[wr][wc + 4] * ps, sm.solve.s_P[wr][wc + 5] * ps),
            pack_f32x2_f16x2_u32(sm.solve.s_P[wr][wc + 6] * ps, sm.solve.s_P[wr][wc + 7] * ps));
        *reinterpret_cast<uint4*>(&rec->t_f16[wr][wc]) = tf;
        *reinterpret_cast<uint4*>(&rec->p_f16[wr][wc]) = pf;

        if (tid < 32) {
            rec->beta[tid] = s_beta[tid];
            rec->exp_G[tid] = s_expG[tid];
            rec->exp_Glast_m_G[tid] = s_expGl[tid];
            rec->inv_norm_q[tid] = s_inv_q[tid];
            rec->inv_norm_k[tid] = s_inv_k[tid];
        }
        if (tid == 0) {
            rec->G_last = s_G_last;
            rec->t_inv_scale = s_t_inv_scale;
            rec->p_inv_scale = s_p_inv_scale;
            rec->nb = nb;
        }
        if (vr + 1u < ratio_v_per_k) __syncthreads();
    }
}

union GdnWyScanV3Smem {
    struct MainView {
        alignas(16) __half s_k[32][128];   // 8,192 B (offset 0, live whole chunk)
        union {
            alignas(16) __half s_s[32][128];  // 8,192 B (live Phase A+B)
            struct {
                alignas(16) __half d_t[32][32];   // 2,048 B (written in Phase C, read in Phase D)
                alignas(16) __half ds_t[32][32];  // 2,048 B (written in Phase C, read in Phase E)
            } dt;
        } u_s;  // 8,192 B (offset 8,192)
        union {
            alignas(16) __half s_q[32][128];  // 8,192 B (live Phase A)
            struct {
                alignas(16) __half t[32][32];     // 2,048 B
                alignas(16) __half p[32][32];     // 2,048 B
                alignas(16) __half b0[32][32];    // 2,048 B (RHS^T)
            } wk;
        } u_q;  // 8,192 B (offset 16,384)
    } m;  // exact 24,576 B (24.0 KiB -> 4 CTAs/SM = 16 warps/SM!)
    struct TransF32View {
        alignas(16) float s_trans[128][33];   // 16,896 B
    } tr;
};
static_assert(sizeof(GdnWyScanV3Smem) == 24576u, "GdnWyScanV3Smem must be exact 24,576 B (4 CTAs/SM)");

template <bool kFp16TransposedState, bool kF16Qkv, bool kF16Out>
__global__ __launch_bounds__(128, 4) void gdn_wy_scan_v3_kernel(
    const GdnWyV2Header* __restrict__ hdr,
    const GdnWyChunkRec* __restrict__ recs,
    void* __restrict__ state_void,
    void* __restrict__ out_void,
    uint32_t batch,
    uint32_t n_chunks,
    uint32_t h_v,
    bool write_state
) {
    __shared__ GdnWyScanV3Smem sm;

    if (n_chunks == 0u) return;

    const void* qkv = hdr->qkv;
    const uint32_t qkv_stride = hdr->qkv_stride;
    const uint32_t key_dim = hdr->key_dim;
    const uint32_t ratio_v_per_k = hdr->ratio_v_per_k;

    const int v_tile = static_cast<int>(blockIdx.x);  // 0..3 (varies fastest -> same head shares L2!)
    const uint32_t vh = blockIdx.y;
    const uint32_t kh = vh / ratio_v_per_k;
    const int v_base = v_tile * 32;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;

    const int vh_loc = wid >> 1;
    const int kh_loc = wid & 1;
    const int v_lo_loc = vh_loc * 16 + grp;
    const int v_hi_loc = v_lo_loc + 8;

    const int tm_loc = wid >> 1;
    const int vn_loc = wid & 1;
    const int r0 = tm_loc * 16;
    const int r_lo = r0 + grp;
    const int r_hi = r_lo + 8;
    const int c0 = vn_loc * 16;
    const int vcol0 = c0 + t4 * 2;
    const int vcol1 = vcol0 + 1;
    const int vcol2 = c0 + 8 + t4 * 2;
    const int vcol3 = vcol2 + 1;
    constexpr float kQScale = 0.08838834764831844f;

    // 1. Load initial state into FP32 MMA accumulators S[8][4].
    float S[8][4];
    if constexpr (kFp16TransposedState) {
        const uint16_t* st_f16 = static_cast<const uint16_t*>(state_void)
                               + (static_cast<size_t>(vh) * 128u + static_cast<size_t>(v_base)) * 128u;
#pragma unroll
        for (int r = wid; r < 32; r += 4) {
            const uint2 raw = reinterpret_cast<const uint2*>(st_f16 + static_cast<size_t>(r) * 128u)[lane];
            *reinterpret_cast<uint2*>(&sm.m.u_s.s_s[r][swiz128(r, lane * 4)]) = raw;
        }
        __syncthreads();
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int kc = kh_loc * 64 + kt * 8 + t4 * 2;
            const float2 f01 = __half22float2(
                *reinterpret_cast<const __half2*>(&sm.m.u_s.s_s[v_lo_loc][swiz128(v_lo_loc, kc)]));
            const float2 f23 = __half22float2(
                *reinterpret_cast<const __half2*>(&sm.m.u_s.s_s[v_hi_loc][swiz128(v_hi_loc, kc)]));
            S[kt][0] = f01.x;
            S[kt][1] = f01.y;
            S[kt][2] = f23.x;
            S[kt][3] = f23.y;
        }
        __syncthreads();
    } else {
        const float* st_f32 = static_cast<const float*>(state_void)
                            + static_cast<size_t>(vh) * 128u * 128u + v_base;
#pragma unroll
        for (int k = wid; k < 128; k += 4) {
            sm.tr.s_trans[k][lane] = st_f32[static_cast<size_t>(k) * 128u + lane];
        }
        __syncthreads();
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int kc = kh_loc * 64 + kt * 8 + t4 * 2;
            S[kt][0] = sm.tr.s_trans[kc][v_lo_loc];
            S[kt][1] = sm.tr.s_trans[kc + 1][v_lo_loc];
            S[kt][2] = sm.tr.s_trans[kc][v_hi_loc];
            S[kt][3] = sm.tr.s_trans[kc + 1][v_hi_loc];
        }
        __syncthreads();
    }

    const GdnWyChunkRec* head_recs = recs + static_cast<size_t>(vh) * n_chunks;
    const int rec_wr = tid >> 2;
    const int rec_wc = (tid & 3) * 8;
    const int rec_sw = swiz32(rec_wr, rec_wc);

    for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
        const GdnWyChunkRec* rec = head_recs + ch;
        const uint32_t b0 = ch * 32u;
        const int nb = (batch - b0 < 32u) ? static_cast<int>(batch - b0) : 32;

        // Stage FP16 S -> u_s.s_s, load K -> s_k, and load Q -> u_q.s_q ALL before Barrier #1!
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int kc = kh_loc * 64 + kt * 8 + t4 * 2;
            *reinterpret_cast<uint32_t*>(&sm.m.u_s.s_s[v_lo_loc][swiz128(v_lo_loc, kc)]) =
                pack_f32x2_f16x2_u32(S[kt][0], S[kt][1]);
            *reinterpret_cast<uint32_t*>(&sm.m.u_s.s_s[v_hi_loc][swiz128(v_hi_loc, kc)]) =
                pack_f32x2_f16x2_u32(S[kt][2], S[kt][3]);
        }
#pragma unroll
        for (int t = wid; t < 32; t += 4) {
            const int col = lane * 4;
            const int sw = swiz128(t, col);
            if (t < nb) {
                const size_t row_off = static_cast<size_t>(b0 + t) * qkv_stride;
                const float4 kv = gdn_load_qkv_vec4<kF16Qkv>(qkv, row_off + key_dim + static_cast<size_t>(kh) * 128u + col);
                const float ik = rec->inv_norm_k[t];
                *reinterpret_cast<uint2*>(&sm.m.s_k[t][sw]) =
                    pack_f32x4_f16x4_u2(make_float4(kv.x * ik, kv.y * ik, kv.z * ik, kv.w * ik));
                if (out_void != nullptr) {
                    const float4 qv = gdn_load_qkv_vec4<kF16Qkv>(qkv, row_off + static_cast<size_t>(kh) * 128u + col);
                    const float iq = rec->inv_norm_q[t];
                    *reinterpret_cast<uint2*>(&sm.m.u_q.s_q[t][sw]) =
                        pack_f32x4_f16x4_u2(make_float4(qv.x * iq, qv.y * iq, qv.z * iq, qv.w * iq));
                }
            } else {
                *reinterpret_cast<uint2*>(&sm.m.s_k[t][sw]) = make_uint2(0u, 0u);
                if (out_void != nullptr) {
                    *reinterpret_cast<uint2*>(&sm.m.u_q.s_q[t][sw]) = make_uint2(0u, 0u);
                }
            }
        }
        __syncthreads();  // Barrier #1

        // Prefetch V tile + T/P records so L2 latency hides behind QS0 & KS0 MMAs!
        float2 v_lo0 = make_float2(0.0f, 0.0f), v_lo1 = make_float2(0.0f, 0.0f);
        float2 v_hi0 = make_float2(0.0f, 0.0f), v_hi1 = make_float2(0.0f, 0.0f);
        if (r_lo < nb) {
            const size_t vlo = static_cast<size_t>(b0 + r_lo) * qkv_stride + 2u * key_dim
                             + static_cast<size_t>(vh) * 128u + static_cast<size_t>(v_base);
            v_lo0 = gdn_load_qkv_vec2<kF16Qkv>(qkv, vlo + static_cast<size_t>(vcol0));
            v_lo1 = gdn_load_qkv_vec2<kF16Qkv>(qkv, vlo + static_cast<size_t>(vcol2));
        }
        if (r_hi < nb) {
            const size_t vhi = static_cast<size_t>(b0 + r_hi) * qkv_stride + 2u * key_dim
                             + static_cast<size_t>(vh) * 128u + static_cast<size_t>(v_base);
            v_hi0 = gdn_load_qkv_vec2<kF16Qkv>(qkv, vhi + static_cast<size_t>(vcol0));
            v_hi1 = gdn_load_qkv_vec2<kF16Qkv>(qkv, vhi + static_cast<size_t>(vcol2));
        }
        const uint4 t_f16_v = ld_global_nc_u4(&rec->t_f16[rec_wr][rec_wc]);
        const uint4 p_f16_v = (out_void != nullptr)
            ? ld_global_nc_u4(&rec->p_f16[rec_wr][rec_wc])
            : make_uint4(0u, 0u, 0u, 0u);

        // Phase A+B: Compute QS0 = Q @ S0^T and KS0 = K @ S0^T while S stays hot in SMEM!
        float qs0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float qs1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float ks0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float ks1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            const int ko = ki * 16;
            uint32_t b00, b01, b10, b11;
            load_b_128(sm.m.u_s.s_s, c0, ko, lane, b00, b01);
            load_b_128(sm.m.u_s.s_s, c0 + 8, ko, lane, b10, b11);
            uint32_t ka0, ka1, ka2, ka3;
            load_a_128(sm.m.s_k, r0, ko, lane, ka0, ka1, ka2, ka3);
            gdn_mma_f16_f32(ks0[0], ks0[1], ks0[2], ks0[3], ka0, ka1, ka2, ka3, b00, b01);
            gdn_mma_f16_f32(ks1[0], ks1[1], ks1[2], ks1[3], ka0, ka1, ka2, ka3, b10, b11);
            if (out_void != nullptr) {
                uint32_t qa0, qa1, qa2, qa3;
                load_a_128(sm.m.u_q.s_q, r0, ko, lane, qa0, qa1, qa2, qa3);
                gdn_mma_f16_f32(qs0[0], qs0[1], qs0[2], qs0[3], qa0, qa1, qa2, qa3, b00, b01);
                gdn_mma_f16_f32(qs1[0], qs1[1], qs1[2], qs1[3], qa0, qa1, qa2, qa3, b10, b11);
            }
        }
        const float eg_lo = rec->exp_G[r_lo];
        const float eg_hi = rec->exp_G[r_hi];
        if (out_void != nullptr) {
            const float qf_lo = kQScale * eg_lo;
            const float qf_hi = kQScale * eg_hi;
            qs0[0] *= qf_lo; qs0[1] *= qf_lo; qs0[2] *= qf_hi; qs0[3] *= qf_hi;
            qs1[0] *= qf_lo; qs1[1] *= qf_lo; qs1[2] *= qf_hi; qs1[3] *= qf_hi;
        }
        const float b_lo = rec->beta[r_lo];
        const float b_hi = rec->beta[r_hi];
        const float rhs0_0 = (r_lo < nb) ? (b_lo * (v_lo0.x - eg_lo * ks0[0])) : 0.0f;
        const float rhs0_1 = (r_lo < nb) ? (b_lo * (v_lo0.y - eg_lo * ks0[1])) : 0.0f;
        const float rhs0_2 = (r_hi < nb) ? (b_hi * (v_hi0.x - eg_hi * ks0[2])) : 0.0f;
        const float rhs0_3 = (r_hi < nb) ? (b_hi * (v_hi0.y - eg_hi * ks0[3])) : 0.0f;
        const float rhs1_0 = (r_lo < nb) ? (b_lo * (v_lo1.x - eg_lo * ks1[0])) : 0.0f;
        const float rhs1_1 = (r_lo < nb) ? (b_lo * (v_lo1.y - eg_lo * ks1[1])) : 0.0f;
        const float rhs1_2 = (r_hi < nb) ? (b_hi * (v_hi1.x - eg_hi * ks1[2])) : 0.0f;
        const float rhs1_3 = (r_hi < nb) ? (b_hi * (v_hi1.y - eg_hi * ks1[3])) : 0.0f;
        __syncthreads();  // Barrier #2: u_s.s_s and u_q.s_q are now dead!

        // Stage T, P, and RHS^T into u_q.wk (zero WAR hazard with u_s!).
        *reinterpret_cast<uint4*>(&sm.m.u_q.wk.t[rec_wr][rec_sw]) = t_f16_v;
        if (out_void != nullptr) {
            *reinterpret_cast<uint4*>(&sm.m.u_q.wk.p[rec_wr][rec_sw]) = p_f16_v;
        }
        sm.m.u_q.wk.b0[vcol0][swiz32(vcol0, r_lo)] = __float2half(rhs0_0);
        sm.m.u_q.wk.b0[vcol1][swiz32(vcol1, r_lo)] = __float2half(rhs0_1);
        sm.m.u_q.wk.b0[vcol0][swiz32(vcol0, r_hi)] = __float2half(rhs0_2);
        sm.m.u_q.wk.b0[vcol1][swiz32(vcol1, r_hi)] = __float2half(rhs0_3);
        sm.m.u_q.wk.b0[vcol2][swiz32(vcol2, r_lo)] = __float2half(rhs1_0);
        sm.m.u_q.wk.b0[vcol3][swiz32(vcol3, r_lo)] = __float2half(rhs1_1);
        sm.m.u_q.wk.b0[vcol2][swiz32(vcol2, r_hi)] = __float2half(rhs1_2);
        sm.m.u_q.wk.b0[vcol3][swiz32(vcol3, r_hi)] = __float2half(rhs1_3);
        __syncthreads();  // Barrier #3

        // Phase C: D = T @ RHS -> stage D^T & Ds^T into u_s.dt (disjoint from u_q.wk.b0!).
        float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
            const int to = ti * 16;
            if (to > r0 + 15) break;
            uint32_t a0, a1, a2, a3, b00, b01, b10, b11;
            load_a_32(sm.m.u_q.wk.t, r0, to, lane, a0, a1, a2, a3);
            load_b_32(sm.m.u_q.wk.b0, c0, to, lane, b00, b01);
            load_b_32(sm.m.u_q.wk.b0, c0 + 8, to, lane, b10, b11);
            gdn_mma_f16_f32(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b00, b01);
            gdn_mma_f16_f32(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, b10, b11);
        }
        const float t_inv_lo = (r_lo < nb) ? rec->t_inv_scale : 0.0f;
        const float t_inv_hi = (r_hi < nb) ? rec->t_inv_scale : 0.0f;
        d0[0] *= t_inv_lo; d0[1] *= t_inv_lo; d0[2] *= t_inv_hi; d0[3] *= t_inv_hi;
        d1[0] *= t_inv_lo; d1[1] *= t_inv_lo; d1[2] *= t_inv_hi; d1[3] *= t_inv_hi;
        const float egl_lo = rec->exp_Glast_m_G[r_lo];
        const float egl_hi = rec->exp_Glast_m_G[r_hi];
        if (out_void != nullptr) {
            sm.m.u_s.dt.d_t[vcol0][swiz32(vcol0, r_lo)] = __float2half(d0[0]);
            sm.m.u_s.dt.d_t[vcol1][swiz32(vcol1, r_lo)] = __float2half(d0[1]);
            sm.m.u_s.dt.d_t[vcol0][swiz32(vcol0, r_hi)] = __float2half(d0[2]);
            sm.m.u_s.dt.d_t[vcol1][swiz32(vcol1, r_hi)] = __float2half(d0[3]);
            sm.m.u_s.dt.d_t[vcol2][swiz32(vcol2, r_lo)] = __float2half(d1[0]);
            sm.m.u_s.dt.d_t[vcol3][swiz32(vcol3, r_lo)] = __float2half(d1[1]);
            sm.m.u_s.dt.d_t[vcol2][swiz32(vcol2, r_hi)] = __float2half(d1[2]);
            sm.m.u_s.dt.d_t[vcol3][swiz32(vcol3, r_hi)] = __float2half(d1[3]);
        }
        sm.m.u_s.dt.ds_t[vcol0][swiz32(vcol0, r_lo)] = __float2half(d0[0] * egl_lo);
        sm.m.u_s.dt.ds_t[vcol1][swiz32(vcol1, r_lo)] = __float2half(d0[1] * egl_lo);
        sm.m.u_s.dt.ds_t[vcol0][swiz32(vcol0, r_hi)] = __float2half(d0[2] * egl_hi);
        sm.m.u_s.dt.ds_t[vcol1][swiz32(vcol1, r_hi)] = __float2half(d0[3] * egl_hi);
        sm.m.u_s.dt.ds_t[vcol2][swiz32(vcol2, r_lo)] = __float2half(d1[0] * egl_lo);
        sm.m.u_s.dt.ds_t[vcol3][swiz32(vcol3, r_lo)] = __float2half(d1[1] * egl_lo);
        sm.m.u_s.dt.ds_t[vcol2][swiz32(vcol2, r_hi)] = __float2half(d1[2] * egl_hi);
        sm.m.u_s.dt.ds_t[vcol3][swiz32(vcol3, r_hi)] = __float2half(d1[3] * egl_hi);
        __syncthreads();  // Barrier #4

        // Phase D: Output O = qs0 + P @ D -> store FP32 or FP16 out!
        if (out_void != nullptr) {
            float pd0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float pd1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ti = 0; ti < 2; ++ti) {
                const int to = ti * 16;
                if (to > r0 + 15) break;
                uint32_t a0, a1, a2, a3, b00, b01, b10, b11;
                load_a_32(sm.m.u_q.wk.p, r0, to, lane, a0, a1, a2, a3);
                load_b_32(sm.m.u_s.dt.d_t, c0, to, lane, b00, b01);
                load_b_32(sm.m.u_s.dt.d_t, c0 + 8, to, lane, b10, b11);
                gdn_mma_f16_f32(pd0[0], pd0[1], pd0[2], pd0[3], a0, a1, a2, a3, b00, b01);
                gdn_mma_f16_f32(pd1[0], pd1[1], pd1[2], pd1[3], a0, a1, a2, a3, b10, b11);
            }
            const float p_inv = rec->p_inv_scale;
            if (r_lo < nb) {
                const size_t o_lo = (static_cast<size_t>(b0 + r_lo) * h_v + vh) * 128u + static_cast<size_t>(v_base);
                const float y0 = fmaf(pd0[0], p_inv, qs0[0]);
                const float y1 = fmaf(pd0[1], p_inv, qs0[1]);
                const float y2 = fmaf(pd1[0], p_inv, qs1[0]);
                const float y3 = fmaf(pd1[1], p_inv, qs1[1]);
                if constexpr (kF16Out) {
                    auto* dst = static_cast<uint16_t*>(out_void) + o_lo;
                    *reinterpret_cast<uint32_t*>(dst + vcol0) = pack_f32x2_f16x2_u32(y0, y1);
                    *reinterpret_cast<uint32_t*>(dst + vcol2) = pack_f32x2_f16x2_u32(y2, y3);
                } else {
                    auto* dst = static_cast<float*>(out_void) + o_lo;
                    *reinterpret_cast<float2*>(dst + vcol0) = make_float2(y0, y1);
                    *reinterpret_cast<float2*>(dst + vcol2) = make_float2(y2, y3);
                }
            }
            if (r_hi < nb) {
                const size_t o_hi = (static_cast<size_t>(b0 + r_hi) * h_v + vh) * 128u + static_cast<size_t>(v_base);
                const float y0 = fmaf(pd0[2], p_inv, qs0[2]);
                const float y1 = fmaf(pd0[3], p_inv, qs0[3]);
                const float y2 = fmaf(pd1[2], p_inv, qs1[2]);
                const float y3 = fmaf(pd1[3], p_inv, qs1[3]);
                if constexpr (kF16Out) {
                    auto* dst = static_cast<uint16_t*>(out_void) + o_hi;
                    *reinterpret_cast<uint32_t*>(dst + vcol0) = pack_f32x2_f16x2_u32(y0, y1);
                    *reinterpret_cast<uint32_t*>(dst + vcol2) = pack_f32x2_f16x2_u32(y2, y3);
                } else {
                    auto* dst = static_cast<float*>(out_void) + o_hi;
                    *reinterpret_cast<float2*>(dst + vcol0) = make_float2(y0, y1);
                    *reinterpret_cast<float2*>(dst + vcol2) = make_float2(y2, y3);
                }
            }
        }

        // Phase E: State Update S = G_last * S + Ds^T @ K (direct accumulation into S[8][4]!).
        const float gl = rec->G_last;
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            S[kt][0] *= gl;
            S[kt][1] *= gl;
            S[kt][2] *= gl;
            S[kt][3] *= gl;
        }
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
            const int to = ti * 16;
            uint32_t a0, a1, a2, a3;
            load_a_32(sm.m.u_s.dt.ds_t, vh_loc * 16, to, lane, a0, a1, a2, a3);
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const int kc = kh_loc * 64 + kt * 8;
                uint32_t b0m, b1m;
                load_b_128_trans(sm.m.s_k, to, kc, lane, b0m, b1m);
                gdn_mma_f16_f32(S[kt][0], S[kt][1], S[kt][2], S[kt][3], a0, a1, a2, a3, b0m, b1m);
            }
        }
        __syncthreads();  // Barrier #5
    }

    // 2. Store final FP32 S[8][4] back to global state (FP16 transposed or legacy FP32).
    if (write_state) {
        if constexpr (kFp16TransposedState) {
            uint16_t* st_f16 = static_cast<uint16_t*>(state_void)
                             + (static_cast<size_t>(vh) * 128u + static_cast<size_t>(v_base)) * 128u;
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const int kc = kh_loc * 64 + kt * 8 + t4 * 2;
                *reinterpret_cast<uint32_t*>(&sm.m.u_s.s_s[v_lo_loc][swiz128(v_lo_loc, kc)]) =
                    pack_f32x2_f16x2_u32(S[kt][0], S[kt][1]);
                *reinterpret_cast<uint32_t*>(&sm.m.u_s.s_s[v_hi_loc][swiz128(v_hi_loc, kc)]) =
                    pack_f32x2_f16x2_u32(S[kt][2], S[kt][3]);
            }
            __syncthreads();
#pragma unroll
            for (int r = wid; r < 32; r += 4) {
                reinterpret_cast<uint2*>(st_f16 + static_cast<size_t>(r) * 128u)[lane] =
                    *reinterpret_cast<const uint2*>(&sm.m.u_s.s_s[r][swiz128(r, lane * 4)]);
            }
        } else {
            float* st_f32 = static_cast<float*>(state_void)
                          + static_cast<size_t>(vh) * 128u * 128u + v_base;
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const int kc = kh_loc * 64 + kt * 8 + t4 * 2;
                sm.tr.s_trans[kc][v_lo_loc] = S[kt][0];
                sm.tr.s_trans[kc + 1][v_lo_loc] = S[kt][1];
                sm.tr.s_trans[kc][v_hi_loc] = S[kt][2];
                sm.tr.s_trans[kc + 1][v_hi_loc] = S[kt][3];
            }
            __syncthreads();
#pragma unroll
            for (int k = wid; k < 128; k += 4) {
                st_f32[static_cast<size_t>(k) * 128u + lane] = sm.tr.s_trans[k][lane];
            }
        }
    }
}

}  // namespace

bool gdn_conv_silu(float* hist_dev, const float* qkv_in_dev, const float* conv_w_dev,
                   float* qkv_out_dev, uint32_t channels, void* stream, std::string& err) {
    gdn_conv_silu_kernel<<<(channels + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        hist_dev, qkv_in_dev, conv_w_dev, qkv_out_dev, channels);
    return check_launch("gdn_conv_silu", err);
}

bool gdn_conv_silu_window(float* hist_dev,
                          const float* qkv_in_dev,
                          const float* conv_w_dev,
                          float* qkv_out_dev,
                          uint32_t batch,
                          uint32_t channels,
                          uint8_t* snap_base_dev,
                          uint64_t snap_stride_bytes,
                          uint64_t conv_small_off_bytes,
                          void* stream,
                          std::string& err,
                          bool write_hist,
                          uint32_t branch_split,
                          TreeSpecDesc tree) {
    if (batch == 0) return true;
    return pdl_launch("gdn_conv_silu_window", err, gdn_conv_silu_window_kernel,
                      dim3((channels + 255u) / 256u), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                      hist_dev, qkv_in_dev, conv_w_dev, qkv_out_dev, batch, channels,
                      snap_base_dev, snap_stride_bytes, conv_small_off_bytes, write_hist, branch_split,
                      tree.save_slot0_mask, tree.save_slot1_mask, tree.load_slot0_mask, tree.load_slot1_mask);
}

bool gdn_conv_silu_prefill_par(float* hist_dev,
                               const float* qkv_in_dev,
                               const float* conv_w_dev,
                               float* qkv_out_dev,
                               uint32_t batch,
                               uint32_t channels,
                               void* stream,
                               std::string& err,
                               bool write_hist) {
    if (batch == 0u || channels == 0u) return true;
    if (qkv_in_dev == qkv_out_dev) {
        return gdn_conv_silu_window(hist_dev, qkv_in_dev, conv_w_dev, qkv_out_dev,
                                    batch, channels, nullptr, 0, 0, stream, err, write_hist, 0u);
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t n_chunks = (batch + kGdnConvParChunkT - 1u) / kGdnConvParChunkT;
    const uint32_t grid_x = (channels + 255u) / 256u;
    const bool update_hist_inline = (n_chunks == 1u && write_hist);
    gdn_conv_silu_prefill_par_kernel<false><<<dim3(grid_x, n_chunks), 256u, 0, cs>>>(
        hist_dev, qkv_in_dev, conv_w_dev, qkv_out_dev, batch, channels, update_hist_inline);
    if (!check_launch("gdn_conv_silu_prefill_par", err)) return false;
    if (n_chunks > 1u && write_hist) {
        gdn_conv_update_hist_tail_kernel<false><<<grid_x, 256u, 0, cs>>>(hist_dev, qkv_in_dev, batch, channels);
        if (!check_launch("gdn_conv_update_hist_tail", err)) return false;
    }
    return true;
}

bool gdn_conv_silu_prefill_par_bf16in(float* hist_dev,
                                      const uint16_t* qkv_in_bf16_dev,
                                      const float* conv_w_dev,
                                      float* qkv_out_dev,
                                      uint32_t batch,
                                      uint32_t channels,
                                      void* stream,
                                      std::string& err,
                                      bool write_hist) {
    if (batch == 0u || channels == 0u) return true;
    EXTENSA_ASSERT(static_cast<const void*>(qkv_in_bf16_dev) != static_cast<const void*>(qkv_out_dev));
    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t n_chunks = (batch + kGdnConvParChunkT - 1u) / kGdnConvParChunkT;
    const uint32_t grid_x = (channels + 255u) / 256u;
    const bool update_hist_inline = (n_chunks == 1u && write_hist);
    gdn_conv_silu_prefill_par_kernel<true, false><<<dim3(grid_x, n_chunks), 256u, 0, cs>>>(
        hist_dev, qkv_in_bf16_dev, conv_w_dev, qkv_out_dev, batch, channels, update_hist_inline);
    if (!check_launch("gdn_conv_silu_prefill_par_bf16in", err)) return false;
    if (n_chunks > 1u && write_hist) {
        gdn_conv_update_hist_tail_kernel<true><<<grid_x, 256u, 0, cs>>>(hist_dev, qkv_in_bf16_dev, batch, channels);
        if (!check_launch("gdn_conv_update_hist_tail_bf16in", err)) return false;
    }
    return true;
}

bool gdn_conv_silu_prefill_par_bf16in_f16out(float* hist_dev,
                                             const uint16_t* qkv_in_bf16_dev,
                                             const float* conv_w_dev,
                                             uint16_t* qkv_out_f16_dev,
                                             uint32_t batch,
                                             uint32_t channels,
                                             void* stream,
                                             std::string& err,
                                             bool write_hist) {
    if (batch == 0u || channels == 0u) return true;
    EXTENSA_ASSERT(static_cast<const void*>(qkv_in_bf16_dev) != static_cast<const void*>(qkv_out_f16_dev));
    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t n_chunks = (batch + kGdnConvParChunkT - 1u) / kGdnConvParChunkT;
    const uint32_t grid_x = (channels + 255u) / 256u;
    const bool update_hist_inline = (n_chunks == 1u && write_hist);
    gdn_conv_silu_prefill_par_kernel<true, true><<<dim3(grid_x, n_chunks), 256u, 0, cs>>>(
        hist_dev, qkv_in_bf16_dev, conv_w_dev, qkv_out_f16_dev, batch, channels, update_hist_inline);
    if (!check_launch("gdn_conv_silu_prefill_par_bf16in_f16out", err)) return false;
    if (n_chunks > 1u && write_hist) {
        gdn_conv_update_hist_tail_kernel<true><<<grid_x, 256u, 0, cs>>>(hist_dev, qkv_in_bf16_dev, batch, channels);
        if (!check_launch("gdn_conv_update_hist_tail_bf16in_f16out", err)) return false;
    }
    return true;
}

bool gdn_commit_conv_hist_all_layers(float* hist_base_dev,
                                     uint64_t hist_layer_stride_floats,
                                     const float* verify_conv_in_dev,
                                     uint32_t num_gdn_layers,
                                     uint32_t max_window,
                                     uint32_t accepted,
                                     uint32_t channels,
                                     void* stream,
                                     std::string& err,
                                     uint32_t branch_b_start,
                                     uint64_t path_packed) {
    if (accepted == 0u || num_gdn_layers == 0u) return true;
    const dim3 grid((channels + 255u) / 256u, num_gdn_layers);
    gdn_commit_conv_hist_all_layers_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        hist_base_dev, hist_layer_stride_floats, verify_conv_in_dev, max_window, accepted, channels,
        branch_b_start, path_packed);
    return check_launch("gdn_commit_conv_hist_all_layers", err);
}

bool gdn_preprocess(float* q_dev, float* k_dev, const float* alpha_dev, const float* beta_in_dev,
                    const float* dt_bias_dev, const float* a_negexp_dev, float* gate_out_dev,
                    float* beta_out_dev, uint32_t h_k, uint32_t h_v, uint32_t head_dim,
                    float eps, void* stream, std::string& err) {
    gdn_preprocess_kernel<<<2u * h_k + 1u, 128u, 0, static_cast<cudaStream_t>(stream)>>>(
        q_dev, k_dev, alpha_dev, beta_in_dev, dt_bias_dev, a_negexp_dev,
        gate_out_dev, beta_out_dev, h_k, h_v, head_dim, eps);
    return check_launch("gdn_preprocess", err);
}

bool gdn_preprocess_window(float* qkv_dev,
                           const float* alpha_dev,
                           const float* beta_in_dev,
                           const float* dt_bias_dev,
                           const float* a_negexp_dev,
                           float* gate_out_dev,
                           float* beta_out_dev,
                           uint32_t batch,
                           uint32_t qkv_stride,
                           uint32_t key_dim,
                           uint32_t h_k,
                           uint32_t h_v,
                           uint32_t head_dim,
                           float eps,
                           void* stream,
                           std::string& err) {
    if (batch == 0) return true;
    return pdl_launch("gdn_preprocess_window", err, gdn_preprocess_window_kernel,
                      dim3(2u * h_k + 1u, batch), dim3(128u), 0, static_cast<cudaStream_t>(stream),
                      qkv_dev, alpha_dev, beta_in_dev, dt_bias_dev, a_negexp_dev, gate_out_dev, beta_out_dev,
                      qkv_stride, key_dim, h_k, h_v, head_dim, eps);
}

bool gdn_recurrent_step(float* state_dev, const float* q_dev, const float* k_dev, const float* v_dev,
                        const float* gate_dev, const float* beta_dev, float* attn_out_dev,
                        uint32_t h_k, uint32_t h_v, void* stream, std::string& err) {
    const dim3 grid(h_v);
    const dim3 block(128u, 4u);
    gdn_recurrent_step_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        state_dev, q_dev, k_dev, v_dev, gate_dev, beta_dev, attn_out_dev, h_v / h_k);
    return check_launch("gdn_recurrent_step", err);
}

bool gdn_recurrent_window(float* state_dev,
                          const float* qkv_dev,
                          const float* gate_dev,
                          const float* beta_dev,
                          float* out_dev,
                          uint32_t batch,
                          uint32_t qkv_stride,
                          uint32_t key_dim,
                          uint32_t h_k,
                          uint32_t h_v,
                          void* stream,
                          std::string& err,
                          const float* z_dev,
                          const float* gamma_dev,
                          float eps,
                          bool write_state,
                          float* raw_out_scratch_dev,
                          uint32_t branch_split,
                          TreeSpecDesc tree) {
    if (batch == 0) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    if (raw_out_scratch_dev != nullptr && out_dev != nullptr) {
        const bool fuse_norm_gate = (z_dev != nullptr && gamma_dev != nullptr);
        float* raw_dst = fuse_norm_gate ? raw_out_scratch_dev : out_dev;
        const bool has_branch = tree.has_branch() || (branch_split > 0u);
        if (has_branch && tree.has_slot1()) {
            if (!pdl_launch("gdn_recurrent_window_4cta_s2", err, gdn_recurrent_window_4cta_kernel<true, true>,
                            dim3(4u * h_v), dim3(32u, 4u), 0, cs,
                            state_dev, qkv_dev, gate_dev, beta_dev, raw_dst,
                            batch, qkv_stride, key_dim, h_v, h_v / h_k, write_state, branch_split,
                            tree.save_slot0_mask, tree.save_slot1_mask, tree.load_slot0_mask, tree.load_slot1_mask)) {
                return false;
            }
        } else if (has_branch) {
            if (!pdl_launch("gdn_recurrent_window_4cta", err, gdn_recurrent_window_4cta_kernel<true, false>,
                            dim3(4u * h_v), dim3(32u, 4u), 0, cs,
                            state_dev, qkv_dev, gate_dev, beta_dev, raw_dst,
                            batch, qkv_stride, key_dim, h_v, h_v / h_k, write_state, branch_split,
                            tree.save_slot0_mask, tree.save_slot1_mask, tree.load_slot0_mask, tree.load_slot1_mask)) {
                return false;
            }
        } else {
            if (!pdl_launch("gdn_recurrent_window_4cta", err, gdn_recurrent_window_4cta_kernel<false, false>,
                            dim3(4u * h_v), dim3(32u, 4u), 0, cs,
                            state_dev, qkv_dev, gate_dev, beta_dev, raw_dst,
                            batch, qkv_stride, key_dim, h_v, h_v / h_k, write_state, 0u,
                            static_cast<uint8_t>(0u), static_cast<uint8_t>(0u), static_cast<uint8_t>(0u), static_cast<uint8_t>(0u))) {
                return false;
            }
        }
        if (fuse_norm_gate) {
            return launch_gdn_out_norm_gate("gdn_out_norm_gate_4cta", raw_dst, z_dev, gamma_dev, out_dev,
                                            h_v, 128u, eps, batch, cs, err);
        }
        return true;
    }
    const dim3 grid(h_v);
    const dim3 block(128u, 4u);
    return pdl_launch("gdn_recurrent_window", err, gdn_recurrent_window_kernel,
                      grid, block, 0, cs,
                      state_dev, qkv_dev, gate_dev, beta_dev, out_dev, z_dev, gamma_dev, eps,
                      batch, qkv_stride, key_dim, h_v, h_v / h_k, write_state);
}

namespace {
std::atomic<int> g_gdn_fuse_tail_norm_override{-1};
}  // namespace

bool gdn_fuse_tail_norm_enabled() {
    const int ov = g_gdn_fuse_tail_norm_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    const char* env = EXTENSA_ENV("EXTENSA_GDN_FUSE_TAIL_NORM");
    if (env != nullptr && env[0] != '\0') {
        return std::atoi(env) != 0;
    }
    return false;
}

void gdn_fuse_tail_norm_set_override(int mode) {
    g_gdn_fuse_tail_norm_override.store(mode, std::memory_order_relaxed);
}

bool gdn_recurrent_window_f16(uint16_t* state_f16_dev,
                              const float* qkv_dev,
                              const float* gate_dev,
                              const float* beta_dev,
                              float* out_dev,
                              uint32_t batch,
                              uint32_t qkv_stride,
                              uint32_t key_dim,
                              uint32_t h_k,
                              uint32_t h_v,
                              void* stream,
                              std::string& err,
                              const float* z_dev,
                              const float* gamma_dev,
                              float eps,
                              bool write_state,
                              float* raw_out_scratch_dev,
                              uint32_t branch_split,
                              TreeSpecDesc tree,
                              uint8_t* q8_out,
                              int32_t* q8_sum16,
                              float* q8_sc,
                              bool* q8_written) {
    if (q8_written != nullptr) *q8_written = false;
    if (batch == 0u || h_v == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    const bool apply_norm_gate = (out_dev != nullptr && z_dev != nullptr && gamma_dev != nullptr);
    if (apply_norm_gate && out_dev == z_dev && raw_out_scratch_dev == nullptr) {
        err = "gdn_recurrent_window_f16: raw_out_scratch_dev required when out_dev == z_dev";
        return false;
    }
    float* raw_dst = apply_norm_gate ? ((raw_out_scratch_dev != nullptr) ? raw_out_scratch_dev : out_dev) : out_dev;
    const bool has_branch = tree.has_branch() || (branch_split > 0u);
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(raw_dst) | reinterpret_cast<uintptr_t>(z_dev) |
          reinterpret_cast<uintptr_t>(gamma_dev) | reinterpret_cast<uintptr_t>(out_dev)) & 15u) == 0u;
    const bool use_fused_tail = apply_norm_gate && batch <= 8u && h_v <= 64u && aligned16 && gdn_fuse_tail_norm_enabled();
    if (use_fused_tail) {
        if (has_branch) {
            return pdl_launch("gdn_recurrent_window_f16_branch_fused_norm", err,
                              gdn_recurrent_window_f16_kernel<true, true>,
                              dim3(4u * h_v), dim3(128u), 0, cs,
                              state_f16_dev, qkv_dev, gate_dev, beta_dev, raw_dst,
                              batch, qkv_stride, key_dim, h_v, h_v / h_k, write_state, branch_split,
                              tree.save_slot0_mask, tree.save_slot1_mask, tree.load_slot0_mask, tree.load_slot1_mask,
                              out_dev, z_dev, gamma_dev, eps);
        }
        return pdl_launch("gdn_recurrent_window_f16_fused_norm", err,
                          gdn_recurrent_window_f16_kernel<false, true>,
                          dim3(4u * h_v), dim3(128u), 0, cs,
                          state_f16_dev, qkv_dev, gate_dev, beta_dev, raw_dst,
                          batch, qkv_stride, key_dim, h_v, h_v / h_k, write_state, 0u,
                          static_cast<uint8_t>(0u), static_cast<uint8_t>(0u), static_cast<uint8_t>(0u), static_cast<uint8_t>(0u),
                          out_dev, z_dev, gamma_dev, eps);
    }
    if (has_branch) {
        if (!pdl_launch("gdn_recurrent_window_f16_branch", err, gdn_recurrent_window_f16_kernel<true, false>,
                        dim3(4u * h_v), dim3(128u), 0, cs,
                        state_f16_dev, qkv_dev, gate_dev, beta_dev, raw_dst,
                        batch, qkv_stride, key_dim, h_v, h_v / h_k, write_state, branch_split,
                        tree.save_slot0_mask, tree.save_slot1_mask, tree.load_slot0_mask, tree.load_slot1_mask,
                        static_cast<float*>(nullptr), static_cast<const float*>(nullptr), static_cast<const float*>(nullptr), eps)) {
            return false;
        }
    } else {
        if (!pdl_launch("gdn_recurrent_window_f16", err, gdn_recurrent_window_f16_kernel<false, false>,
                        dim3(4u * h_v), dim3(128u), 0, cs,
                        state_f16_dev, qkv_dev, gate_dev, beta_dev, raw_dst,
                        batch, qkv_stride, key_dim, h_v, h_v / h_k, write_state, 0u,
                        static_cast<uint8_t>(0u), static_cast<uint8_t>(0u), static_cast<uint8_t>(0u), static_cast<uint8_t>(0u),
                        static_cast<float*>(nullptr), static_cast<const float*>(nullptr), static_cast<const float*>(nullptr), eps)) {
            return false;
        }
    }
    if (apply_norm_gate) {
        return launch_gdn_out_norm_gate("gdn_out_norm_gate_f16", raw_dst, z_dev, gamma_dev, out_dev,
                                        h_v, 128u, eps, batch, cs, err, q8_out, q8_sum16, q8_sc, q8_written);
    }
    return true;
}

namespace {
std::atomic<int> g_gdn_deferred_fold_override{-1};
}  // namespace

bool gdn_deferred_fold_enabled() {
    const int ov = g_gdn_deferred_fold_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    const char* env = EXTENSA_ENV("EXTENSA_GDN_DEFERRED_FOLD");
    if (env != nullptr && env[0] != '\0') {
        return std::atoi(env) != 0;
    }
    return true;
}

void gdn_deferred_fold_set_override(int mode) {
    g_gdn_deferred_fold_override.store(mode, std::memory_order_relaxed);
}

bool gdn_recurrent_window_f16_deferred(uint16_t* state_f16_dev,
                                       const float* qkv_dev,
                                       const float* gate_dev,
                                       const float* beta_dev,
                                       float* out_dev,
                                       uint32_t batch,
                                       uint32_t qkv_stride,
                                       uint32_t key_dim,
                                       uint32_t h_k,
                                       uint32_t h_v,
                                       void* stream,
                                       std::string& err,
                                       const GdnDeferredFoldDesc* pending,
                                       const float* z_dev,
                                       const float* gamma_dev,
                                       float eps,
                                       bool write_state,
                                       float* raw_out_scratch_dev,
                                       uint32_t branch_split,
                                       TreeSpecDesc tree) {
    if (batch == 0u || h_v == 0u) return true;
    const bool has_branch = tree.has_branch() || (branch_split > 0u);
    const bool has_pending = (pending != nullptr) &&
                             (pending->accepted_dev != nullptr || pending->accepted > 0u) &&
                             (pending->gate_dev != nullptr && pending->beta_dev != nullptr) &&
                             (pending->qkv_dev != nullptr ||
                              (pending->conv_in_dev != nullptr && pending->conv_hist_dev != nullptr &&
                               pending->conv_w_dev != nullptr));
    // Exact fallback when deferred fold is disabled, tree/branching is active, or no pending columns exist.
    if (!gdn_deferred_fold_enabled() || has_branch || !has_pending) {
        return gdn_recurrent_window_f16(state_f16_dev, qkv_dev, gate_dev, beta_dev, out_dev,
                                        batch, qkv_stride, key_dim, h_k, h_v, stream, err,
                                        z_dev, gamma_dev, eps, write_state, raw_out_scratch_dev,
                                        branch_split, tree);
    }

    auto cs = static_cast<cudaStream_t>(stream);
    const bool apply_norm_gate = (out_dev != nullptr && z_dev != nullptr && gamma_dev != nullptr);
    if (apply_norm_gate && out_dev == z_dev && raw_out_scratch_dev == nullptr) {
        err = "gdn_recurrent_window_f16_deferred: raw_out_scratch_dev required when out_dev == z_dev";
        return false;
    }
    float* raw_dst = apply_norm_gate ? ((raw_out_scratch_dev != nullptr) ? raw_out_scratch_dev : out_dev) : out_dev;
    const bool inline_conv = (pending->qkv_dev == nullptr);
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(raw_dst) | reinterpret_cast<uintptr_t>(z_dev) |
          reinterpret_cast<uintptr_t>(gamma_dev) | reinterpret_cast<uintptr_t>(out_dev)) & 15u) == 0u;
    const bool use_fused_tail = apply_norm_gate && batch <= 8u && h_v <= 64u && aligned16 && gdn_fuse_tail_norm_enabled();
    if (use_fused_tail) {
        if (inline_conv) {
            return pdl_launch("gdn_recurrent_window_f16_deferred_inline_fused_norm", err,
                              gdn_recurrent_window_f16_deferred_kernel<true, true>,
                              dim3(4u * h_v), dim3(128u), 0, cs,
                              state_f16_dev, qkv_dev, gate_dev, beta_dev, raw_dst,
                              batch, qkv_stride, key_dim, h_v, h_v / h_k, write_state,
                              pending->qkv_dev, pending->conv_in_dev, pending->conv_hist_dev, pending->conv_w_dev,
                              pending->gate_dev, pending->beta_dev, pending->accepted_dev,
                              pending->accepted, pending->branch_b_start, pending->path_packed, pending->conv_eps,
                              out_dev, z_dev, gamma_dev, eps);
        }
        return pdl_launch("gdn_recurrent_window_f16_deferred_fused_norm", err,
                          gdn_recurrent_window_f16_deferred_kernel<false, true>,
                          dim3(4u * h_v), dim3(128u), 0, cs,
                          state_f16_dev, qkv_dev, gate_dev, beta_dev, raw_dst,
                          batch, qkv_stride, key_dim, h_v, h_v / h_k, write_state,
                          pending->qkv_dev, pending->conv_in_dev, pending->conv_hist_dev, pending->conv_w_dev,
                          pending->gate_dev, pending->beta_dev, pending->accepted_dev,
                          pending->accepted, pending->branch_b_start, pending->path_packed, pending->conv_eps,
                          out_dev, z_dev, gamma_dev, eps);
    }
    if (inline_conv) {
        if (!pdl_launch("gdn_recurrent_window_f16_deferred_inline", err,
                        gdn_recurrent_window_f16_deferred_kernel<true, false>,
                        dim3(4u * h_v), dim3(128u), 0, cs,
                        state_f16_dev, qkv_dev, gate_dev, beta_dev, raw_dst,
                        batch, qkv_stride, key_dim, h_v, h_v / h_k, write_state,
                        pending->qkv_dev, pending->conv_in_dev, pending->conv_hist_dev, pending->conv_w_dev,
                        pending->gate_dev, pending->beta_dev, pending->accepted_dev,
                        pending->accepted, pending->branch_b_start, pending->path_packed, pending->conv_eps,
                        static_cast<float*>(nullptr), static_cast<const float*>(nullptr), static_cast<const float*>(nullptr), eps)) {
            return false;
        }
    } else {
        if (!pdl_launch("gdn_recurrent_window_f16_deferred", err,
                        gdn_recurrent_window_f16_deferred_kernel<false, false>,
                        dim3(4u * h_v), dim3(128u), 0, cs,
                        state_f16_dev, qkv_dev, gate_dev, beta_dev, raw_dst,
                        batch, qkv_stride, key_dim, h_v, h_v / h_k, write_state,
                        pending->qkv_dev, pending->conv_in_dev, pending->conv_hist_dev, pending->conv_w_dev,
                        pending->gate_dev, pending->beta_dev, pending->accepted_dev,
                        pending->accepted, pending->branch_b_start, pending->path_packed, pending->conv_eps,
                        static_cast<float*>(nullptr), static_cast<const float*>(nullptr), static_cast<const float*>(nullptr), eps)) {
            return false;
        }
    }
    if (apply_norm_gate) {
        return launch_gdn_out_norm_gate("gdn_out_norm_gate_f16_deferred", raw_dst, z_dev, gamma_dev, out_dev,
                                        h_v, 128u, eps, batch, cs, err);
    }
    return true;
}

bool gdn_commit_all_layers(float* state_base_dev,
                           uint64_t state_layer_stride_floats,
                           const float* verify_qkv_dev,
                           const float* verify_gate_dev,
                           const float* verify_beta_dev,
                           uint32_t num_gdn_layers,
                           uint32_t max_window,
                           uint32_t accepted,
                           uint32_t qkv_stride,
                           uint32_t key_dim,
                           uint32_t h_k,
                           uint32_t h_v,
                           void* stream,
                           std::string& err,
                           uint32_t branch_b_start,
                           uint64_t path_packed) {
    if (accepted == 0 || num_gdn_layers == 0) return true;
    const dim3 grid(4u * h_v, num_gdn_layers);
    const dim3 block(32u, 4u);
    gdn_commit_all_layers_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        state_base_dev, state_layer_stride_floats, verify_qkv_dev, verify_gate_dev, verify_beta_dev,
        max_window, accepted, qkv_stride, key_dim, h_v, h_v / h_k, branch_b_start, path_packed);
    return check_launch("gdn_commit_all_layers", err);
}

bool gdn_commit_all_layers_f16(uint16_t* state_base_f16_dev,
                               uint64_t state_layer_stride_halves,
                               const float* verify_qkv_dev,
                               const float* verify_gate_dev,
                               const float* verify_beta_dev,
                               uint32_t num_gdn_layers,
                               uint32_t max_window,
                               uint32_t accepted,
                               uint32_t qkv_stride,
                               uint32_t key_dim,
                               uint32_t h_k,
                               uint32_t h_v,
                               void* stream,
                               std::string& err,
                               uint32_t branch_b_start,
                               uint64_t path_packed) {
    if (accepted == 0u || num_gdn_layers == 0u) return true;
    const dim3 grid(4u * h_v, num_gdn_layers);
    const dim3 block(128u);
    gdn_commit_all_layers_f16_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        state_base_f16_dev, state_layer_stride_halves, verify_qkv_dev, verify_gate_dev, verify_beta_dev,
        max_window, accepted, qkv_stride, key_dim, h_v, h_v / h_k, branch_b_start, path_packed);
    return check_launch("gdn_commit_all_layers_f16", err);
}

bool gdn_commit_all_layers_inline(float* state_base_dev,
                                  uint64_t state_layer_stride_floats,
                                  const float* verify_conv_in_dev,
                                  const float* conv_hist_base_dev,
                                  uint64_t conv_hist_layer_stride_floats,
                                  const float* const* conv_w_ptrs_dev,
                                  const float* verify_gate_dev,
                                  const float* verify_beta_dev,
                                  uint32_t num_gdn_layers,
                                  uint32_t max_window,
                                  uint32_t accepted,
                                  uint32_t qkv_stride,
                                  uint32_t key_dim,
                                  uint32_t h_k,
                                  uint32_t h_v,
                                  float eps,
                                  void* stream,
                                  std::string& err,
                                  uint32_t branch_b_start,
                                  uint64_t path_packed) {
    if (accepted == 0u || num_gdn_layers == 0u) return true;
    const dim3 grid(4u * h_v, num_gdn_layers);
    const dim3 block(32u, 4u);
    gdn_commit_all_layers_inline_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        state_base_dev, state_layer_stride_floats, verify_conv_in_dev, conv_hist_base_dev,
        conv_hist_layer_stride_floats, conv_w_ptrs_dev, verify_gate_dev, verify_beta_dev,
        max_window, accepted, qkv_stride, key_dim, h_v, h_v / h_k, eps, branch_b_start, path_packed);
    return check_launch("gdn_commit_all_layers_inline", err);
}

bool gdn_commit_all_layers_f16_inline(uint16_t* state_base_f16_dev,
                                      uint64_t state_layer_stride_halves,
                                      const float* verify_conv_in_dev,
                                      const float* conv_hist_base_dev,
                                      uint64_t conv_hist_layer_stride_floats,
                                      const float* const* conv_w_ptrs_dev,
                                      const float* verify_gate_dev,
                                      const float* verify_beta_dev,
                                      uint32_t num_gdn_layers,
                                      uint32_t max_window,
                                      uint32_t accepted,
                                      uint32_t qkv_stride,
                                      uint32_t key_dim,
                                      uint32_t h_k,
                                      uint32_t h_v,
                                      float eps,
                                      void* stream,
                                      std::string& err,
                                      uint32_t branch_b_start,
                                      uint64_t path_packed) {
    if (accepted == 0u || num_gdn_layers == 0u) return true;
    const dim3 grid(4u * h_v, num_gdn_layers);
    const dim3 block(128u);
    gdn_commit_all_layers_f16_inline_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        state_base_f16_dev, state_layer_stride_halves, verify_conv_in_dev, conv_hist_base_dev,
        conv_hist_layer_stride_floats, conv_w_ptrs_dev, verify_gate_dev, verify_beta_dev,
        max_window, accepted, qkv_stride, key_dim, h_v, h_v / h_k, eps, branch_b_start, path_packed);
    return check_launch("gdn_commit_all_layers_f16_inline", err);
}

bool gdn_out_norm_gate(const float* attn_dev, const float* z_dev, const float* gamma_dev,
                       float* out_dev, uint32_t h_v, uint32_t head_dim, float eps,
                       void* stream, std::string& err, uint32_t batch) {
    return launch_gdn_out_norm_gate("gdn_out_norm_gate", attn_dev, z_dev, gamma_dev, out_dev,
                                    h_v, head_dim, eps, batch, static_cast<cudaStream_t>(stream), err);
}

bool gdn_out_norm_gate_to_fp8(const float* attn_dev,
                              const float* z_dev,
                              const float* gamma_dev,
                              uint8_t* dst_fp8_dev,
                              float* dst_scales_dev,
                              uint32_t h_v,
                              uint32_t head_dim,
                              float eps,
                              void* stream,
                              std::string& err,
                              uint32_t batch) {
    if (batch == 0u || h_v == 0u) return true;
    EXTENSA_ASSERT(head_dim == 128u);
    EXTENSA_ASSERT(h_v <= 32u);
    EXTENSA_ASSERT(attn_dev != nullptr && z_dev != nullptr && gamma_dev != nullptr);
    EXTENSA_ASSERT(dst_fp8_dev != nullptr && dst_scales_dev != nullptr);
    return pdl_launch("gdn_out_norm_gate_to_fp8", err, gdn_out_norm_gate_to_fp8_kernel<false, false>,
                      dim3(batch), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                      static_cast<const void*>(attn_dev), static_cast<const void*>(z_dev), gamma_dev, dst_fp8_dev, dst_scales_dev, h_v, eps);
}

bool gdn_out_norm_gate_bf16z_to_fp8(const float* attn_dev,
                                    const uint16_t* z_bf16_dev,
                                    const float* gamma_dev,
                                    uint8_t* dst_fp8_dev,
                                    float* dst_scales_dev,
                                    uint32_t h_v,
                                    uint32_t head_dim,
                                    float eps,
                                    void* stream,
                                    std::string& err,
                                    uint32_t batch) {
    if (batch == 0u || h_v == 0u) return true;
    EXTENSA_ASSERT(head_dim == 128u);
    EXTENSA_ASSERT(h_v <= 32u);
    EXTENSA_ASSERT(attn_dev != nullptr && z_bf16_dev != nullptr && gamma_dev != nullptr);
    EXTENSA_ASSERT(dst_fp8_dev != nullptr && dst_scales_dev != nullptr);
    return pdl_launch("gdn_out_norm_gate_bf16z_to_fp8", err, gdn_out_norm_gate_to_fp8_kernel<true, false>,
                      dim3(batch), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                      static_cast<const void*>(attn_dev), static_cast<const void*>(z_bf16_dev), gamma_dev, dst_fp8_dev, dst_scales_dev, h_v, eps);
}

bool gdn_out_norm_gate_f16in_bf16z_to_fp8(const uint16_t* attn_f16_dev,
                                          const uint16_t* z_bf16_dev,
                                          const float* gamma_dev,
                                          uint8_t* dst_fp8_dev,
                                          float* dst_scales_dev,
                                          uint32_t h_v,
                                          uint32_t head_dim,
                                          float eps,
                                          void* stream,
                                          std::string& err,
                                          uint32_t batch) {
    if (batch == 0u || h_v == 0u) return true;
    EXTENSA_ASSERT(head_dim == 128u);
    EXTENSA_ASSERT(h_v <= 32u);
    EXTENSA_ASSERT(attn_f16_dev != nullptr && z_bf16_dev != nullptr && gamma_dev != nullptr);
    EXTENSA_ASSERT(dst_fp8_dev != nullptr && dst_scales_dev != nullptr);
    return pdl_launch("gdn_out_norm_gate_f16in_bf16z_to_fp8", err, gdn_out_norm_gate_to_fp8_kernel<true, true>,
                      dim3(batch), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                      static_cast<const void*>(attn_f16_dev), static_cast<const void*>(z_bf16_dev), gamma_dev, dst_fp8_dev, dst_scales_dev, h_v, eps);
}

bool gdn_wy_use_legacy() {
    const char* env = EXTENSA_ENV("EXTENSA_GDN_WY_LEGACY");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
}

static inline bool resolve_wy_legacy(int force_legacy) {
    if (force_legacy >= 0) return force_legacy != 0;
    return gdn_wy_use_legacy();
}

uint64_t gdn_wy_prefill_scratch_bytes(uint32_t batch, uint32_t h_v, int force_legacy) {
    if (resolve_wy_legacy(force_legacy)) {
        return GdnWyScratchLayout::compute(batch, h_v).total_bytes;
    }
    if (gdn_v4::gdn_wy_use_v4()) {
        return gdn_v4::gdn_wy_v4_scratch_bytes(batch, h_v);
    }
    return GdnWyV2ScratchLayout::compute(batch, h_v).total_bytes;
}

bool gdn_wy_prep(const float* qkv_dev,
                 const float* alpha_dev,
                 const float* beta_in_dev,
                 const float* dt_bias_dev,
                 const float* a_negexp_dev,
                 void* scratch_dev,
                 uint32_t batch,
                 uint32_t qkv_stride,
                 uint32_t key_dim,
                 uint32_t h_k,
                 uint32_t h_v,
                 float eps,
                 void* stream,
                 std::string& err,
                 int force_legacy) {
    if (batch == 0u || h_v == 0u) return true;
    if (h_k == 0u || (h_v % h_k) != 0u) {
        err = "gdn_wy_prep: invalid h_k/h_v ratio";
        return false;
    }
    if ((qkv_stride & 3u) != 0u || (key_dim & 3u) != 0u) {
        err = "gdn_wy_prep: qkv_stride and key_dim must be multiples of 4";
        return false;
    }
    if (scratch_dev == nullptr) {
        err = "gdn_wy_prep: null scratch_dev";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (resolve_wy_legacy(force_legacy)) {
        const auto L = GdnWyScratchLayout::compute(batch, h_v);
        auto* base = static_cast<uint8_t*>(scratch_dev);
        auto* W_chunk = reinterpret_cast<__nv_bfloat16*>(base + L.off_W);
        auto* U_tilde = reinterpret_cast<__nv_bfloat16*>(base + L.off_U);
        auto* Q_scaled = reinterpret_cast<__nv_bfloat16*>(base + L.off_Q);
        auto* K_scaled = reinterpret_cast<__nv_bfloat16*>(base + L.off_K);
        auto* M_qk = reinterpret_cast<__nv_bfloat16*>(base + L.off_M);
        auto* G_last = reinterpret_cast<float*>(base + L.off_G);
        static bool prep_carveout_set = false;
        if (!prep_carveout_set) {
            (void) cudaFuncSetAttribute(gdn_wy_prep_kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared);
            prep_carveout_set = true;
        }
        gdn_wy_prep_kernel<<<dim3(h_v, L.n_chunks), 128u, 0, cs>>>(
            qkv_dev, alpha_dev, beta_in_dev, dt_bias_dev, a_negexp_dev,
            W_chunk, U_tilde, Q_scaled, K_scaled, M_qk, G_last,
            batch, L.c_pad, L.n_chunks, qkv_stride, key_dim, h_v, h_v / h_k, eps);
        return check_launch("gdn_wy_prep", err);
    }

    const auto L = GdnWyV2ScratchLayout::compute(batch, h_v);
    auto* base = static_cast<uint8_t*>(scratch_dev);
    auto* hdr = reinterpret_cast<GdnWyV2Header*>(base);
    auto* recs = reinterpret_cast<GdnWyChunkRec*>(base + L.off_recs);
    static bool prep_v3_carveout_set = false;
    if (!prep_v3_carveout_set) {
        (void) cudaFuncSetAttribute(gdn_wy_prep_v3_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
        prep_v3_carveout_set = true;
    }
    gdn_wy_prep_v3_kernel<false><<<dim3(h_k, L.n_chunks), 128u, 0, cs>>>(
        static_cast<const void*>(qkv_dev), alpha_dev, beta_in_dev, dt_bias_dev, a_negexp_dev,
        hdr, recs, batch, L.n_chunks, qkv_stride, key_dim, h_k, h_v, h_v / h_k, eps);
    return check_launch("gdn_wy_prep_v3", err);
}

bool gdn_wy_prep_f16in(const uint16_t* qkv_f16_dev,
                       const float* alpha_dev,
                       const float* beta_in_dev,
                       const float* dt_bias_dev,
                       const float* a_negexp_dev,
                       void* scratch_dev,
                       uint32_t batch,
                       uint32_t qkv_stride,
                       uint32_t key_dim,
                       uint32_t h_k,
                       uint32_t h_v,
                       float eps,
                       void* stream,
                       std::string& err) {
    if (batch == 0u || h_v == 0u) return true;
    if (h_k == 0u || (h_v % h_k) != 0u || (qkv_stride & 3u) != 0u || (key_dim & 3u) != 0u || scratch_dev == nullptr) {
        err = "gdn_wy_prep_f16in: invalid arguments";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const auto L = GdnWyV2ScratchLayout::compute(batch, h_v);
    auto* base = static_cast<uint8_t*>(scratch_dev);
    auto* hdr = reinterpret_cast<GdnWyV2Header*>(base);
    auto* recs = reinterpret_cast<GdnWyChunkRec*>(base + L.off_recs);
    static bool prep_v3_f16_carveout_set = false;
    if (!prep_v3_f16_carveout_set) {
        (void) cudaFuncSetAttribute(gdn_wy_prep_v3_kernel<true>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
        prep_v3_f16_carveout_set = true;
    }
    gdn_wy_prep_v3_kernel<true><<<dim3(h_k, L.n_chunks), 128u, 0, cs>>>(
        static_cast<const void*>(qkv_f16_dev), alpha_dev, beta_in_dev, dt_bias_dev, a_negexp_dev,
        hdr, recs, batch, L.n_chunks, qkv_stride, key_dim, h_k, h_v, h_v / h_k, eps);
    return check_launch("gdn_wy_prep_v3_f16in", err);
}

template <bool kFp16TransposedState>
static bool gdn_wy_state_and_out_impl(void* state_void,
                                      const void* scratch_dev,
                                      float* out_dev,
                                      uint32_t batch,
                                      uint32_t h_v,
                                      void* stream,
                                      std::string& err,
                                      bool write_state,
                                      int force_legacy) {
    if (batch == 0u || h_v == 0u) return true;
    if (scratch_dev == nullptr) {
        err = "gdn_wy_state_and_out: null scratch_dev";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (resolve_wy_legacy(force_legacy)) {
        const auto L = GdnWyScratchLayout::compute(batch, h_v);
        const auto* base = static_cast<const uint8_t*>(scratch_dev);
        const auto* W_chunk = reinterpret_cast<const __nv_bfloat16*>(base + L.off_W);
        const auto* U_tilde = reinterpret_cast<const __nv_bfloat16*>(base + L.off_U);
        const auto* Q_scaled = reinterpret_cast<const __nv_bfloat16*>(base + L.off_Q);
        const auto* K_scaled = reinterpret_cast<const __nv_bfloat16*>(base + L.off_K);
        const auto* M_qk = reinterpret_cast<const __nv_bfloat16*>(base + L.off_M);
        const auto* G_last = reinterpret_cast<const float*>(base + L.off_G);
        static bool so_carveout_set = false;
        if (!so_carveout_set) {
            (void) cudaFuncSetAttribute(gdn_wy_state_and_out_kernel<kFp16TransposedState>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared);
            so_carveout_set = true;
        }
        gdn_wy_state_and_out_kernel<kFp16TransposedState><<<dim3(h_v, 4u), 256u, 0, cs>>>(
            W_chunk, U_tilde, Q_scaled, K_scaled, M_qk, G_last,
            state_void, out_dev, batch, L.c_pad, L.n_chunks, h_v, write_state);
        return check_launch("gdn_wy_state_and_out", err);
    }

    const auto L = GdnWyV2ScratchLayout::compute(batch, h_v);
    const auto* base = static_cast<const uint8_t*>(scratch_dev);
    const auto* hdr = reinterpret_cast<const GdnWyV2Header*>(base);
    const auto* recs = reinterpret_cast<const GdnWyChunkRec*>(base + L.off_recs);
    static bool scan_v3_carveout_set = false;
    if (!scan_v3_carveout_set) {
        (void) cudaFuncSetAttribute(gdn_wy_scan_v3_kernel<kFp16TransposedState, false, false>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
        scan_v3_carveout_set = true;
    }
    gdn_wy_scan_v3_kernel<kFp16TransposedState, false, false><<<dim3(4u, h_v), 128u, 0, cs>>>(
        hdr, recs, state_void, static_cast<void*>(out_dev), batch, L.n_chunks, h_v, write_state);
    return check_launch("gdn_wy_scan_v3", err);
}

bool gdn_wy_state_and_out_f16io(void* state_dev,
                                bool state_is_fp16,
                                const void* scratch_dev,
                                uint16_t* out_f16_dev,
                                uint32_t batch,
                                uint32_t h_v,
                                void* stream,
                                std::string& err,
                                bool write_state) {
    if (batch == 0u || h_v == 0u) return true;
    if (scratch_dev == nullptr) {
        err = "gdn_wy_state_and_out_f16io: null scratch_dev";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const auto L = GdnWyV2ScratchLayout::compute(batch, h_v);
    const auto* base = static_cast<const uint8_t*>(scratch_dev);
    const auto* hdr = reinterpret_cast<const GdnWyV2Header*>(base);
    const auto* recs = reinterpret_cast<const GdnWyChunkRec*>(base + L.off_recs);
    if (state_is_fp16) {
        static bool c1 = false;
        if (!c1) {
            (void) cudaFuncSetAttribute(gdn_wy_scan_v3_kernel<true, true, true>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared);
            c1 = true;
        }
        gdn_wy_scan_v3_kernel<true, true, true><<<dim3(4u, h_v), 128u, 0, cs>>>(
            hdr, recs, state_dev, static_cast<void*>(out_f16_dev), batch, L.n_chunks, h_v, write_state);
    } else {
        static bool c0 = false;
        if (!c0) {
            (void) cudaFuncSetAttribute(gdn_wy_scan_v3_kernel<false, true, true>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared);
            c0 = true;
        }
        gdn_wy_scan_v3_kernel<false, true, true><<<dim3(4u, h_v), 128u, 0, cs>>>(
            hdr, recs, state_dev, static_cast<void*>(out_f16_dev), batch, L.n_chunks, h_v, write_state);
    }
    return check_launch("gdn_wy_scan_v3_f16io", err);
}

bool gdn_wy_state_and_out(float* state_dev,
                          const void* scratch_dev,
                          float* out_dev,
                          uint32_t batch,
                          uint32_t h_v,
                          void* stream,
                          std::string& err,
                          bool write_state,
                          int force_legacy) {
    return gdn_wy_state_and_out_impl<false>(
        state_dev, scratch_dev, out_dev, batch, h_v, stream, err, write_state, force_legacy);
}

bool gdn_wy_state_and_out_f16(uint16_t* state_f16_dev,
                              const void* scratch_dev,
                              float* out_dev,
                              uint32_t batch,
                              uint32_t h_v,
                              void* stream,
                              std::string& err,
                              bool write_state,
                              int force_legacy) {
    return gdn_wy_state_and_out_impl<true>(
        state_f16_dev, scratch_dev, out_dev, batch, h_v, stream, err, write_state, force_legacy);
}

bool gdn_wy_prefill(float* state_dev,
                    const float* qkv_dev,
                    const float* alpha_dev,
                    const float* beta_in_dev,
                    const float* dt_bias_dev,
                    const float* a_negexp_dev,
                    float* out_dev,
                    void* scratch_dev,
                    uint32_t batch,
                    uint32_t qkv_stride,
                    uint32_t key_dim,
                    uint32_t h_k,
                    uint32_t h_v,
                    void* stream,
                    std::string& err,
                    const float* z_dev,
                    const float* gamma_dev,
                    float eps,
                    bool write_state,
                    float* raw_out_scratch_dev,
                    int force_legacy) {
    if (batch == 0u || h_v == 0u) return true;
    const bool apply_norm_gate = (out_dev != nullptr && z_dev != nullptr && gamma_dev != nullptr);
    if (apply_norm_gate && out_dev == z_dev && raw_out_scratch_dev == nullptr) {
        err = "gdn_wy_prefill: raw_out_scratch_dev required when out_dev == z_dev";
        return false;
    }
    float* raw_dst = apply_norm_gate ? ((raw_out_scratch_dev != nullptr) ? raw_out_scratch_dev : out_dev) : out_dev;
    if (!resolve_wy_legacy(force_legacy) && raw_dst != nullptr && raw_dst == qkv_dev) {
        err = "gdn_wy_prefill: out_dev/raw_out_scratch_dev must not alias qkv_dev";
        return false;
    }
    if (!gdn_wy_prep(qkv_dev, alpha_dev, beta_in_dev, dt_bias_dev, a_negexp_dev,
                     scratch_dev, batch, qkv_stride, key_dim, h_k, h_v, eps, stream, err, force_legacy)) {
        return false;
    }
    if (!gdn_wy_state_and_out(state_dev, scratch_dev, raw_dst, batch, h_v, stream, err, write_state, force_legacy)) {
        return false;
    }
    if (apply_norm_gate) {
        return gdn_out_norm_gate(raw_dst, z_dev, gamma_dev, out_dev, h_v, 128u, eps, stream, err, batch);
    }
    return true;
}

bool gdn_wy_prefill_f16(uint16_t* state_f16_dev,
                        const float* qkv_dev,
                        const float* alpha_dev,
                        const float* beta_in_dev,
                        const float* dt_bias_dev,
                        const float* a_negexp_dev,
                        float* out_dev,
                        void* scratch_dev,
                        uint32_t batch,
                        uint32_t qkv_stride,
                        uint32_t key_dim,
                        uint32_t h_k,
                        uint32_t h_v,
                        void* stream,
                        std::string& err,
                        const float* z_dev,
                        const float* gamma_dev,
                        float eps,
                        bool write_state,
                        float* raw_out_scratch_dev,
                        int force_legacy) {
    if (batch == 0u || h_v == 0u) return true;
    const bool apply_norm_gate = (out_dev != nullptr && z_dev != nullptr && gamma_dev != nullptr);
    if (apply_norm_gate && out_dev == z_dev && raw_out_scratch_dev == nullptr) {
        err = "gdn_wy_prefill_f16: raw_out_scratch_dev required when out_dev == z_dev";
        return false;
    }
    float* raw_dst = apply_norm_gate ? ((raw_out_scratch_dev != nullptr) ? raw_out_scratch_dev : out_dev) : out_dev;
    if (!resolve_wy_legacy(force_legacy) && raw_dst != nullptr && raw_dst == qkv_dev) {
        err = "gdn_wy_prefill_f16: out_dev/raw_out_scratch_dev must not alias qkv_dev";
        return false;
    }
    if (!gdn_wy_prep(qkv_dev, alpha_dev, beta_in_dev, dt_bias_dev, a_negexp_dev,
                     scratch_dev, batch, qkv_stride, key_dim, h_k, h_v, eps, stream, err, force_legacy)) {
        return false;
    }
    if (!gdn_wy_state_and_out_f16(state_f16_dev, scratch_dev, raw_dst, batch, h_v, stream, err, write_state, force_legacy)) {
        return false;
    }
    if (apply_norm_gate) {
        return gdn_out_norm_gate(raw_dst, z_dev, gamma_dev, out_dev, h_v, 128u, eps, stream, err, batch);
    }
    return true;
}



bool gdn_wy_prefill_f16io(void* state_dev,
                          bool state_is_fp16,
                          const uint16_t* qkv_f16_dev,
                          const float* alpha_dev,
                          const float* beta_in_dev,
                          const float* dt_bias_dev,
                          const float* a_negexp_dev,
                          void* scratch_dev,
                          uint16_t* out_f16_dev,
                          uint32_t batch,
                          uint32_t qkv_stride,
                          uint32_t key_dim,
                          uint32_t h_k,
                          uint32_t h_v,
                          float eps,
                          void* stream,
                          std::string& err,
                          bool write_state) {
    if (gdn_v4::gdn_wy_use_v4() && h_k > 0u && (h_v / h_k) <= 2u) {
        return gdn_v4::gdn_wy_v4_prefill_f16io(
            state_dev, state_is_fp16, qkv_f16_dev, alpha_dev, beta_in_dev,
            dt_bias_dev, a_negexp_dev, scratch_dev, out_f16_dev,
            batch, qkv_stride, key_dim, h_k, h_v, eps, stream, err, write_state);
    }
    return gdn_wy_prep_f16in(qkv_f16_dev, alpha_dev, beta_in_dev, dt_bias_dev, a_negexp_dev,
                             scratch_dev, batch, qkv_stride, key_dim, h_k, h_v, eps, stream, err) &&
           gdn_wy_state_and_out_f16io(state_dev, state_is_fp16, scratch_dev, out_f16_dev,
                                      batch, h_v, stream, err, write_state);
}

}  // namespace extensa::models::qwen4_moe::kernels
