#pragma once

// Standalone GPU accuracy + micro-timing verification suite for v0.8 Part B Prefill upgrades:
//   1. 16-lane parallel QSA sparse block union merge (EXTENSA_QSA_MERGE16=1 vs 0)
//   2. Fused 12-bit + 10-bit + 10-bit radix indexer (EXTENSA_QSA_PREFILL_V2=1 vs 0)
//   3. Track D2: 4Q/CTA BN=64 sparse QSA prefill + native FP8 QK^T (EXTENSA_QSA_PREFILL_V2=1 vs 0)
//   4. Track D3: Chunk-64 GDN WY V4 prefill (gdn_prefill_v4.cuh vs existing Chunk-32 V3)
//
// Header-only (zero edits to configure.py or tests/test_*.cpp). Include from a CUDA (.cu)
// translation unit and call extensa::tests::run_prefill_qsa_gdn_v4_suite().

#include "extensa/core/assert.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/models/qwen4_moe/gdn_prefill_v4.cuh"
#include "extensa/models/qwen4_moe/ops.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace extensa::tests {

namespace prefill_qsa_detail {

struct Rng {
    uint64_t s{0x9e3779b97f4a7c15ull};
    explicit Rng(uint64_t seed) : s(seed) {}
    uint32_t next_u32() {
        uint64_t x = s;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s = x;
        return static_cast<uint32_t>((x * 2685821657736338717ull) >> 32);
    }
    float uniform(float lo, float hi) {
        const float u = static_cast<float>(next_u32() >> 8) * (1.0f / 16777216.0f);
        return lo + (hi - lo) * u;
    }
};

inline uint16_t f32_to_bf16_host(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32_host(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_f16_host(float v) {
    const __half_raw hr = static_cast<__half_raw>(__float2half(v));
    return hr.x;
}

inline float f16_to_f32_host(uint16_t b) {
    __half_raw hr{};
    hr.x = b;
    return __half2float(__half(hr));
}

struct ErrStats {
    double max_abs{0.0};
    double rel_l2{0.0};
    double cosine{1.0};
};

inline ErrStats compare_f32(const std::vector<float>& ref, const std::vector<float>& got) {
    EXTENSA_ASSERT(ref.size() == got.size());
    double max_abs = 0.0;
    double num = 0.0;
    double den_r = 0.0;
    double den_g = 0.0;
    double dot = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = ref[i];
        const double g = got[i];
        const double d = std::fabs(r - g);
        if (d > max_abs) max_abs = d;
        num += d * d;
        den_r += r * r;
        den_g += g * g;
        dot += r * g;
    }
    ErrStats st{};
    st.max_abs = max_abs;
    st.rel_l2 = (den_r > 0.0) ? std::sqrt(num / den_r) : 0.0;
    st.cosine = (den_r > 0.0 && den_g > 0.0) ? (dot / std::sqrt(den_r * den_g)) : 1.0;
    return st;
}

inline void set_env_val(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

template <typename Fn>
inline float time_cuda_ms(cudaStream_t stream, int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    EXTENSA_ASSERT(cudaEventCreate(&ev0) == cudaSuccess);
    EXTENSA_ASSERT(cudaEventCreate(&ev1) == cudaSuccess);
    EXTENSA_ASSERT(cudaEventRecord(ev0, stream) == cudaSuccess);
    for (int i = 0; i < iters; ++i) fn();
    EXTENSA_ASSERT(cudaEventRecord(ev1, stream) == cudaSuccess);
    EXTENSA_ASSERT(cudaEventSynchronize(ev1) == cudaSuccess);
    float ms = 0.0f;
    EXTENSA_ASSERT(cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess);
    (void) cudaEventDestroy(ev0);
    (void) cudaEventDestroy(ev1);
    return ms / static_cast<float>(iters);
}

// -----------------------------------------------------------------------------------------------
// 1. Test Fused 12-Bit Radix Indexer: exact parity (ties, all-eq, unaligned stride, L=8400) + bench
// -----------------------------------------------------------------------------------------------
inline void test_fused_radix12_indexer(cudaStream_t stream) {
    namespace K = extensa::models::qwen4_moe::kernels;
    std::string err;

    // 1a. Edge-case + L=8400 exact index parity test (compact_blocks=true and false)
    const int32_t kBudget = 2048;
    const int32_t kBasePos = 7888;       // L = 7888 + 512 = 8400 -> n_blocks = 1972..2100
    const uint32_t kBatch = 512u;
    const uint32_t kStride = 2115u;      // intentionally NOT a multiple of 4 to stress alignment!

    std::vector<float> h_scores(static_cast<size_t>(kBatch) * kStride, 0.0f);
    Rng rng(0x123456789abcdef0ull);
    for (uint32_t t = 0; t < kBatch; ++t) {
        const uint32_t seq_len = static_cast<uint32_t>(kBasePos + static_cast<int32_t>(t) + 1);
        const uint32_t nb = seq_len >> 2;
        float* row = h_scores.data() + static_cast<size_t>(t) * kStride;
        if (t == 0u) {
            // All-equal scores (stress exact tie-breaking!)
            for (uint32_t b = 0; b < nb; ++b) row[b] = -3.25f;
        } else if (t == 1u) {
            // Heavy partial ties across positive & negative floats
            for (uint32_t b = 0; b < nb; ++b) row[b] = static_cast<float>((static_cast<int>(b % 17u) - 8)) * 0.5f;
        } else if (t == 2u) {
            // Strictly descending with near-equal mantissa bits (stress 10-bit refinement passes!)
            for (uint32_t b = 0; b < nb; ++b) row[b] = 1.0f + static_cast<float>(b) * 1e-6f;
        } else {
            // Realistic peaked scores with occasional negatives
            for (uint32_t b = 0; b < nb; ++b) row[b] = rng.uniform(-5.0f, 15.0f);
        }
    }

    float* d_scores = nullptr;
    int32_t* d_out_v1 = nullptr;
    int32_t* d_out_v2 = nullptr;
    const size_t sc_bytes = h_scores.size() * sizeof(float);
    const size_t full_bytes = static_cast<size_t>(kBatch) * kBudget * sizeof(int32_t);
    EXTENSA_ASSERT(cudaMalloc(&d_scores, sc_bytes) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_out_v1, full_bytes) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_out_v2, full_bytes) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_scores, h_scores.data(), sc_bytes, cudaMemcpyHostToDevice) == cudaSuccess);

    for (int compact = 0; compact < 2; ++compact) {
        const bool is_compact = (compact == 1);
        const uint32_t out_stride = is_compact ? (static_cast<uint32_t>(kBudget) >> 2)
                                               : static_cast<uint32_t>(kBudget);
        const size_t out_elems = static_cast<size_t>(kBatch) * out_stride;
        EXTENSA_ASSERT(cudaMemset(d_out_v1, 0xCC, out_elems * sizeof(int32_t)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemset(d_out_v2, 0xDD, out_elems * sizeof(int32_t)) == cudaSuccess);

        set_env_val("EXTENSA_QSA_PREFILL_V2", "0");
        EXTENSA_ASSERT_MSG(K::qsa_indexer_topk_prefill(d_scores, kStride, d_out_v1, kBasePos, kBatch,
                                                       kBudget, is_compact, stream, err),
                           err.c_str());
        set_env_val("EXTENSA_QSA_PREFILL_V2", "1");
        EXTENSA_ASSERT_MSG(K::qsa_indexer_topk_prefill(d_scores, kStride, d_out_v2, kBasePos, kBatch,
                                                       kBudget, is_compact, stream, err),
                           err.c_str());
        EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);

        std::vector<int32_t> h1(out_elems), h2(out_elems);
        EXTENSA_ASSERT(cudaMemcpy(h1.data(), d_out_v1, out_elems * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(h2.data(), d_out_v2, out_elems * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);

        size_t mismatches = 0;
        for (uint32_t t = 0; t < kBatch; ++t) {
            const uint32_t sl = static_cast<uint32_t>(kBasePos + static_cast<int32_t>(t) + 1);
            const uint32_t tail = sl & 3u;
            const uint32_t need = (static_cast<uint32_t>(kBudget) - tail) >> 2;
            const uint32_t check_n = is_compact ? need : ((need << 2) + tail);
            for (uint32_t i = 0; i < check_n; ++i) {
                const int32_t a = h1[static_cast<size_t>(t) * out_stride + i];
                const int32_t b = h2[static_cast<size_t>(t) * out_stride + i];
                if (a != b) {
                    if (mismatches < 5) {
                        std::printf("  [FAIL radix12 compact=%d] t=%u i=%u ref=%d got=%d\n",
                                    compact, t, i, a, b);
                    }
                    ++mismatches;
                }
            }
        }
        EXTENSA_ASSERT(mismatches == 0);
    }

    // 1b. Micro-timing across L=8400 (13 sparse super-tiles of 512 x 10 QSA layers, aligned stride=2112)
    const uint32_t kAlignedStride = 2112u;
    set_env_val("EXTENSA_QSA_PREFILL_V2", "0");
    const float t_old_ms = time_cuda_ms(stream, 5, 20, [&]() {
        for (int s = 0; s < 13; ++s) {
            const int32_t bp = 2048 + s * 512;
            const uint32_t b = (bp + 512 <= 8400) ? 512u : static_cast<uint32_t>(8400 - bp);
            EXTENSA_ASSERT_MSG(K::qsa_indexer_topk_prefill(d_scores, kAlignedStride, d_out_v1, bp, b,
                                                           kBudget, true, stream, err),
                               err.c_str());
        }
    }) * 10.0f;  // 10 QSA layers

    set_env_val("EXTENSA_QSA_PREFILL_V2", "1");
    const float t_new_ms = time_cuda_ms(stream, 5, 20, [&]() {
        for (int s = 0; s < 13; ++s) {
            const int32_t bp = 2048 + s * 512;
            const uint32_t b = (bp + 512 <= 8400) ? 512u : static_cast<uint32_t>(8400 - bp);
            EXTENSA_ASSERT_MSG(K::qsa_indexer_topk_prefill(d_scores, kAlignedStride, d_out_v2, bp, b,
                                                           kBudget, true, stream, err),
                               err.c_str());
        }
    }) * 10.0f;

    std::printf("[PASS] radix12_fused_indexer (L=8400, B=512, compact=0/1, ties/all-eq/unaligned: 100%% BIT-EXACT; "
                "10L 8.4K: %.2f ms -> %.2f ms [%.2fx])\n",
                t_old_ms, t_new_ms, t_old_ms / std::max(1e-4f, t_new_ms));

    (void) cudaFree(d_scores);
    (void) cudaFree(d_out_v1);
    (void) cudaFree(d_out_v2);
}

// -----------------------------------------------------------------------------------------------
// 2 & 3. Test 16-Lane Merge (bit-exact) + Track D2 4Q/CTA BN=64 Sparse QSA Prefill @ L=8400
// -----------------------------------------------------------------------------------------------
inline void test_qsa_merge16_and_4q_bn64(cudaStream_t stream) {
    namespace K = extensa::models::qwen4_moe::kernels;
    std::string err;
    // The INT4 FP8-TC QSA prefill kernels tested here assert compute capability 7.0+, and the engine calls them only
    // when the FP8 tensor-core prefill is on (BlasContext::fp8_tc_supported(): 8.9+). test_prefill_phase7c skips its
    // own checks of these kernels on sm_61 the same way.
    {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess && prop.major < 7) {
            std::printf("[SKIP] qsa_merge16_bitexact + qsa_4q_bn64_prefill on sm_%d%d (INT4 FP8-TC QSA prefill kernels "
                        "need compute capability 7.0+; the engine uses them only with FP8 tensor cores, 8.9+)\n",
                        prop.major, prop.minor);
            return;
        }
    }

    constexpr uint32_t kHq = 16u;
    constexpr uint32_t kHkv = 2u;
    constexpr uint32_t kDim = 256u;
    constexpr uint32_t kRot = 64u;
    constexpr int32_t kBudget = 2048;
    constexpr uint32_t kSeq = 8400u;
    constexpr uint32_t kBatch = 512u;
    constexpr int32_t kBasePos = static_cast<int32_t>(kSeq - kBatch);  // 7888
    constexpr uint32_t kBlkStride = static_cast<uint32_t>(kBudget) >> 2;  // 512

    // Allocate paged INT4 KV cache for 1 layer, 9 pages (9 * 1024 = 9216 >= 8400 tokens).
    constexpr uint32_t kPages = 9u;
    K::QsaKvView kv{};
    kv.q4_kv = true;
    kv.idx_fp8 = true;
    kv.layer_idx = 0u;
    const size_t page_bytes = kv.layer_stride();

    std::vector<uint8_t*> h_pages(kPages, nullptr);
    for (uint32_t p = 0; p < kPages; ++p) {
        EXTENSA_ASSERT(cudaMalloc(&h_pages[p], page_bytes) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemset(h_pages[p], 0, page_bytes) == cudaSuccess);
    }
    uint8_t** d_pages = nullptr;
    EXTENSA_ASSERT(cudaMalloc(&d_pages, kPages * sizeof(uint8_t*)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_pages, h_pages.data(), kPages * sizeof(uint8_t*), cudaMemcpyHostToDevice) == cudaSuccess);
    kv.pages = d_pages;

    // Populate KV cache (all 8400 tokens) + Q/gate for last 512 tokens via qsa_prep_qkv_rope_bf16q_fp8_window.
    Rng rng(0x55aa33cc11ee7799ull);
    std::vector<float> h_qn(kDim, 1.0f), h_kn(kDim, 1.0f);
    for (uint32_t d = 0; d < kDim; ++d) {
        h_qn[d] = rng.uniform(0.7f, 1.3f);
        h_kn[d] = rng.uniform(0.7f, 1.3f);
    }
    float* d_qn = nullptr;
    float* d_kn = nullptr;
    EXTENSA_ASSERT(cudaMalloc(&d_qn, kDim * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_kn, kDim * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_qn, h_qn.data(), kDim * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_kn, h_kn.data(), kDim * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

    constexpr uint32_t kFillChunk = 512u;
    std::vector<uint16_t> h_qf_bf16(static_cast<size_t>(kFillChunk) * kHq * 2u * kDim);
    std::vector<float> h_k_in(static_cast<size_t>(kFillChunk) * kHkv * kDim);
    std::vector<float> h_v_in(static_cast<size_t>(kFillChunk) * kHkv * kDim);
    uint16_t* d_qf_bf16 = nullptr;
    float* d_k_in = nullptr;
    float* d_v_in = nullptr;
    uint8_t* d_q_fp8 = nullptr;
    float* d_q_sc = nullptr;
    EXTENSA_ASSERT(cudaMalloc(&d_qf_bf16, h_qf_bf16.size() * sizeof(uint16_t)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_k_in, h_k_in.size() * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_v_in, h_v_in.size() * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_q_fp8, static_cast<size_t>(kBatch) * kHq * kDim) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_q_sc, static_cast<size_t>(kBatch) * kHq * sizeof(float)) == cudaSuccess);

    for (uint32_t pos = 0; pos < kSeq; pos += kFillChunk) {
        const uint32_t c = std::min<uint32_t>(kFillChunk, kSeq - pos);
        for (size_t i = 0; i < static_cast<size_t>(c) * kHq * 2u * kDim; ++i) {
            h_qf_bf16[i] = f32_to_bf16_host(rng.uniform(-1.5f, 1.5f));
        }
        for (uint32_t t = 0; t < c; ++t) {
            const uint32_t gpos = pos + t;
            const bool salient = ((gpos % 127u) == 0u);  // ~16 salient keys in 2048 budget (realistic QSA!)
            for (uint32_t kh = 0; kh < kHkv; ++kh) {
                for (uint32_t d = 0; d < kDim; ++d) {
                    const size_t idx = (static_cast<size_t>(t) * kHkv + kh) * kDim + d;
                    const float base_k = rng.uniform(-1.0f, 1.0f);
                    h_k_in[idx] = salient ? (base_k + ((d & 1u) ? 2.2f : -2.2f)) : base_k;
                    h_v_in[idx] = rng.uniform(-1.0f, 1.0f);
                }
            }
        }
        EXTENSA_ASSERT(cudaMemcpy(d_qf_bf16, h_qf_bf16.data(),
                                  static_cast<size_t>(c) * kHq * 2u * kDim * sizeof(uint16_t),
                                  cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_k_in, h_k_in.data(),
                                  static_cast<size_t>(c) * kHkv * kDim * sizeof(float),
                                  cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_v_in, h_v_in.data(),
                                  static_cast<size_t>(c) * kHkv * kDim * sizeof(float),
                                  cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT_MSG(K::qsa_prep_qkv_rope_bf16q_fp8_window(
                               d_qf_bf16, d_k_in, d_v_in, d_qn, d_kn, d_q_fp8, d_q_sc,
                               nullptr, nullptr, nullptr, nullptr, static_cast<int32_t>(pos), c,
                               kHq, kHkv, kDim, kRot, 1e-6f, 1e7, stream, err, kv),
                           err.c_str());
    }
    // Re-prepare exact last kBatch=512 tokens at kBasePos=7888 into d_q_fp8/d_q_sc/d_qf_bf16.
    for (uint32_t t = 0; t < kBatch; ++t) {
        for (uint32_t h = 0; h < kHq; ++h) {
            for (uint32_t d = 0; d < kDim; ++d) {
                const size_t q_idx = (static_cast<size_t>(t) * kHq + h) * 2u * kDim + d;
                const size_t g_idx = q_idx + kDim;
                const float qv = rng.uniform(-1.0f, 1.0f) + ((d & 1u) ? 1.5f : -1.5f);
                h_qf_bf16[q_idx] = f32_to_bf16_host(qv);
                h_qf_bf16[g_idx] = f32_to_bf16_host(rng.uniform(-1.0f, 1.0f));
            }
        }
    }
    EXTENSA_ASSERT(cudaMemcpy(d_qf_bf16, h_qf_bf16.data(), h_qf_bf16.size() * sizeof(uint16_t),
                              cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT_MSG(K::qsa_prep_qkv_rope_bf16q_fp8_window(
                           d_qf_bf16, d_k_in, d_v_in, d_qn, d_kn, d_q_fp8, d_q_sc,
                           nullptr, nullptr, nullptr, nullptr, kBasePos, kBatch,
                           kHq, kHkv, kDim, kRot, 1e-6f, 1e7, stream, err, kv),
                       err.c_str());

    // Build realistic sparse block selections for [kBasePos..kSeq-1]:
    // ~88% consecutive-query block overlap (matching real Qwen4 QSA locality at L=8.4K!).
    std::vector<int32_t> h_blks(static_cast<size_t>(kBatch) * kBlkStride, 0);
    std::vector<int32_t> cur_set;
    {
        std::vector<int32_t> pool(1970);
        for (int i = 0; i < 1970; ++i) pool[i] = i;
        for (int i = 1969; i > 0; --i) {
            int j = static_cast<int>(rng.next_u32() % static_cast<uint32_t>(i + 1));
            std::swap(pool[i], pool[j]);
        }
        cur_set.assign(pool.begin(), pool.begin() + 512);
        std::sort(cur_set.begin(), cur_set.end());
    }
    for (uint32_t t = 0; t < kBatch; ++t) {
        const uint32_t sl = static_cast<uint32_t>(kBasePos + static_cast<int32_t>(t) + 1);
        const uint32_t nb = sl >> 2;
        const uint32_t need = (static_cast<uint32_t>(kBudget) - (sl & 3u)) >> 2;
        // Mutate ~12 blocks (~2.3%) per token -> ~88-93% overlap across 4 consecutive queries.
        for (int m = 0; m < 12; ++m) {
            const uint32_t pos_rep = rng.next_u32() % static_cast<uint32_t>(cur_set.size());
            int32_t cand = static_cast<int32_t>(rng.next_u32() % nb);
            if (!std::binary_search(cur_set.begin(), cur_set.end(), cand)) {
                cur_set[pos_rep] = cand;
                std::sort(cur_set.begin(), cur_set.end());
            }
        }
        int32_t* dst = h_blks.data() + static_cast<size_t>(t) * kBlkStride;
        for (uint32_t i = 0; i < need; ++i) {
            dst[i] = cur_set[i] << 2;
        }
    }

    int32_t* d_blks = nullptr;
    uint16_t* d_out_m0 = nullptr;
    uint16_t* d_out_m1 = nullptr;
    uint16_t* d_out_v2 = nullptr;
    const size_t out_elems = static_cast<size_t>(kBatch) * kHq * kDim;
    EXTENSA_ASSERT(cudaMalloc(&d_blks, h_blks.size() * sizeof(int32_t)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_out_m0, out_elems * sizeof(uint16_t)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_out_m1, out_elems * sizeof(uint16_t)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_out_v2, out_elems * sizeof(uint16_t)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_blks, h_blks.data(), h_blks.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess);

    // 2a. Verify 16-lane merge bit-exact parity (EXTENSA_QSA_PREFILL_V2=0, MERGE16=0 vs 1)!
    set_env_val("EXTENSA_QSA_PREFILL_V2", "0");
    set_env_val("EXTENSA_QSA_MERGE16", "0");
    EXTENSA_ASSERT_MSG(K::qsa_prefill_i4_tc_fp8q_bf16_window(
                           d_q_fp8, d_q_sc, nullptr, nullptr, nullptr, nullptr, d_qf_bf16, d_out_m0,
                           kBasePos, kBatch, kHq, kHkv, kDim, stream, err, d_blks, kBudget, kv, true),
                       err.c_str());
    set_env_val("EXTENSA_QSA_MERGE16", "1");
    EXTENSA_ASSERT_MSG(K::qsa_prefill_i4_tc_fp8q_bf16_window(
                           d_q_fp8, d_q_sc, nullptr, nullptr, nullptr, nullptr, d_qf_bf16, d_out_m1,
                           kBasePos, kBatch, kHq, kHkv, kDim, stream, err, d_blks, kBudget, kv, true),
                       err.c_str());

    // 3a. Verify Track D2 4Q/CTA BN=64 accuracy vs 2Q v2 reference!
    set_env_val("EXTENSA_QSA_PREFILL_V2", "1");
    EXTENSA_ASSERT_MSG(K::qsa_prefill_i4_tc_fp8q_bf16_window(
                           d_q_fp8, d_q_sc, nullptr, nullptr, nullptr, nullptr, d_qf_bf16, d_out_v2,
                           kBasePos, kBatch, kHq, kHkv, kDim, stream, err, d_blks, kBudget, kv, true),
                       err.c_str());
    EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);

    std::vector<uint16_t> hm0(out_elems), hm1(out_elems), hv2(out_elems);
    EXTENSA_ASSERT(cudaMemcpy(hm0.data(), d_out_m0, out_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(hm1.data(), d_out_m1, out_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(hv2.data(), d_out_v2, out_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);

    // Check BIT-EXACT parity for 16-lane merge!
    size_t merge16_diff = 0;
    for (size_t i = 0; i < out_elems; ++i) {
        if (hm0[i] != hm1[i]) ++merge16_diff;
    }
    EXTENSA_ASSERT(merge16_diff == 0);

    // Check accuracy of 4Q/CTA BN=64 vs 2Q v2!
    std::vector<float> fm1(out_elems), fv2(out_elems);
    for (size_t i = 0; i < out_elems; ++i) {
        fm1[i] = bf16_to_f32_host(hm1[i]);
        fv2[i] = bf16_to_f32_host(hv2[i]);
    }
    const ErrStats st_v2 = compare_f32(fm1, fv2);

    // Also test odd tail batch=509 (non-multiple-of-4) using properly offset d_blks + kBlkStride!
    set_env_val("EXTENSA_QSA_PREFILL_V2", "0");
    EXTENSA_ASSERT_MSG(K::qsa_prefill_i4_tc_fp8q_bf16_window(
                           d_q_fp8 + kHq * kDim, d_q_sc + kHq, nullptr, nullptr, nullptr, nullptr,
                           d_qf_bf16 + kHq * 2u * kDim, d_out_m1,
                           kBasePos + 1, 509u, kHq, kHkv, kDim, stream, err, d_blks + kBlkStride, kBudget, kv, true),
                       err.c_str());
    set_env_val("EXTENSA_QSA_PREFILL_V2", "1");
    EXTENSA_ASSERT_MSG(K::qsa_prefill_i4_tc_fp8q_bf16_window(
                           d_q_fp8 + kHq * kDim, d_q_sc + kHq, nullptr, nullptr, nullptr, nullptr,
                           d_qf_bf16 + kHq * 2u * kDim, d_out_v2,
                           kBasePos + 1, 509u, kHq, kHkv, kDim, stream, err, d_blks + kBlkStride, kBudget, kv, true),
                       err.c_str());
    EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
    const size_t odd_elems = static_cast<size_t>(509u) * kHq * kDim;
    EXTENSA_ASSERT(cudaMemcpy(hm1.data(), d_out_m1, odd_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(hv2.data(), d_out_v2, odd_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    std::vector<float> fm1_odd(odd_elems), fv2_odd(odd_elems);
    for (size_t i = 0; i < odd_elems; ++i) {
        fm1_odd[i] = bf16_to_f32_host(hm1[i]);
        fv2_odd[i] = bf16_to_f32_host(hv2[i]);
    }
    const ErrStats st_odd = compare_f32(fm1_odd, fv2_odd);

    // Micro-timing at L=8400 (extrapolated to 10 QSA layers x 12.4 sparse 512-tok tiles = 6,352 sparse toks!).
    constexpr float kLayersTiles = 10.0f * (6352.0f / 512.0f);
    set_env_val("EXTENSA_QSA_PREFILL_V2", "0");
    set_env_val("EXTENSA_QSA_MERGE16", "0");
    const float ms_2q_serial = time_cuda_ms(stream, 4, 15, [&]() {
        EXTENSA_ASSERT_MSG(K::qsa_prefill_i4_tc_fp8q_bf16_window(
                               d_q_fp8, d_q_sc, nullptr, nullptr, nullptr, nullptr, d_qf_bf16, d_out_m0,
                               kBasePos, kBatch, kHq, kHkv, kDim, stream, err, d_blks, kBudget, kv, true),
                           err.c_str());
    });
    set_env_val("EXTENSA_QSA_MERGE16", "1");
    const float ms_2q_m16 = time_cuda_ms(stream, 4, 15, [&]() {
        EXTENSA_ASSERT_MSG(K::qsa_prefill_i4_tc_fp8q_bf16_window(
                               d_q_fp8, d_q_sc, nullptr, nullptr, nullptr, nullptr, d_qf_bf16, d_out_m1,
                               kBasePos, kBatch, kHq, kHkv, kDim, stream, err, d_blks, kBudget, kv, true),
                           err.c_str());
    });
    set_env_val("EXTENSA_QSA_PREFILL_V2", "1");
    const float ms_4q_bn64 = time_cuda_ms(stream, 4, 15, [&]() {
        EXTENSA_ASSERT_MSG(K::qsa_prefill_i4_tc_fp8q_bf16_window(
                               d_q_fp8, d_q_sc, nullptr, nullptr, nullptr, nullptr, d_qf_bf16, d_out_v2,
                               kBasePos, kBatch, kHq, kHkv, kDim, stream, err, d_blks, kBudget, kv, true),
                           err.c_str());
    });

    std::printf("[PASS] qsa_merge16_bitexact (L=8400, B=512: 0/%zu diffs = BIT-EXACT; "
                "tile: %.3f ms -> %.3f ms [%.2fx]; 10L 8.4K est: %.1f ms -> %.1f ms)\n",
                out_elems, ms_2q_serial, ms_2q_m16, ms_2q_serial / std::max(1e-4f, ms_2q_m16),
                ms_2q_serial * kLayersTiles, ms_2q_m16 * kLayersTiles);
    std::printf("[PASS] qsa_4q_bn64_prefill (L=8400, B=512: max_abs=%.4e rel_l2=%.4e cos=%.6f; "
                "odd509: max_abs=%.4e cos=%.6f; tile: %.3f ms -> %.3f ms [%.2fx]; 10L 8.4K est: %.1f ms -> %.1f ms)\n",
                st_v2.max_abs, st_v2.rel_l2, st_v2.cosine, st_odd.max_abs, st_odd.cosine,
                ms_2q_serial, ms_4q_bn64, ms_2q_serial / std::max(1e-4f, ms_4q_bn64),
                ms_2q_serial * kLayersTiles, ms_4q_bn64 * kLayersTiles);
    EXTENSA_ASSERT(st_v2.cosine >= 0.9999);
    EXTENSA_ASSERT(st_odd.cosine >= 0.9999);
    EXTENSA_ASSERT(st_v2.max_abs < 2e-3 || st_v2.rel_l2 < 1.5e-2);

    (void) cudaFree(d_blks);
    (void) cudaFree(d_out_m0);
    (void) cudaFree(d_out_m1);
    (void) cudaFree(d_out_v2);
    (void) cudaFree(d_qf_bf16);
    (void) cudaFree(d_k_in);
    (void) cudaFree(d_v_in);
    (void) cudaFree(d_q_fp8);
    (void) cudaFree(d_q_sc);
    (void) cudaFree(d_qn);
    (void) cudaFree(d_kn);
    (void) cudaFree(d_pages);
    for (auto* p : h_pages) (void) cudaFree(p);
}

// -----------------------------------------------------------------------------------------------
// 4. Test Track D3: Chunk-64 GDN WY V4 Prefill (accuracy vs V3 + 30L L=8400 micro-timing)
// -----------------------------------------------------------------------------------------------
inline void test_gdn_wy_v4_prefill(cudaStream_t stream) {
    namespace K = extensa::models::qwen4_moe::kernels;
    namespace V4 = extensa::models::qwen4_moe::kernels::gdn_v4;
    std::string err;

    constexpr uint32_t kHk = 16u;
    constexpr uint32_t kHv = 32u;
    constexpr uint32_t kDim = 128u;
    constexpr uint32_t kKeyDim = kHk * kDim;    // 2048
    constexpr uint32_t kQkvDim = 2u * kKeyDim + kHv * kDim;  // 8192
    constexpr uint32_t kBatch = 1024u;          // exact engine_prefill kGdnSuper!
    constexpr float kEps = 1e-6f;

    // Verify scratch size fits engine_prefill's existing 5.00 MiB d_wy_scratch_super budget!
    const uint64_t v4_scratch_bytes = V4::gdn_wy_v4_scratch_bytes(kBatch, kHv, kHk);
    const uint64_t v3_scratch_bytes = K::gdn_wy_prefill_scratch_bytes(kBatch, kHv, 0);
    EXTENSA_ASSERT(v4_scratch_bytes <= (5ull << 20));

    Rng rng(0xabcdef0123456789ull);
    std::vector<uint16_t> h_qkv_f16(static_cast<size_t>(kBatch) * kQkvDim);
    std::vector<float> h_qkv_f32(static_cast<size_t>(kBatch) * kQkvDim);
    std::vector<float> h_alpha(static_cast<size_t>(kBatch) * kHv);
    std::vector<float> h_beta(static_cast<size_t>(kBatch) * kHv);
    std::vector<float> h_dt_bias(kHv);
    std::vector<float> h_a_negexp(kHv);
    for (size_t i = 0; i < h_qkv_f32.size(); ++i) {
        const float v = rng.uniform(-1.0f, 1.0f);
        h_qkv_f16[i] = f32_to_f16_host(v);
        h_qkv_f32[i] = f16_to_f32_host(h_qkv_f16[i]);
    }
    for (uint32_t h = 0; h < kHv; ++h) {
        h_dt_bias[h] = rng.uniform(-2.0f, 0.5f);
        h_a_negexp[h] = -rng.uniform(0.05f, 0.4f);
    }
    for (size_t i = 0; i < h_alpha.size(); ++i) {
        h_alpha[i] = rng.uniform(-1.5f, 1.5f);
        h_beta[i] = rng.uniform(-2.0f, 2.0f);
    }

    // Initial state (non-zero!) in FP16 transposed [h_v, 128, 128]
    const size_t state_elems = static_cast<size_t>(kHv) * kDim * kDim;
    std::vector<uint16_t> h_state0_f16(state_elems);
    for (size_t i = 0; i < state_elems; ++i) h_state0_f16[i] = f32_to_f16_host(rng.uniform(-0.15f, 0.15f));

    uint16_t* d_qkv_f16 = nullptr;
    float* d_alpha = nullptr;
    float* d_beta = nullptr;
    float* d_dtb = nullptr;
    float* d_aneg = nullptr;
    uint16_t* d_state_v3 = nullptr;
    uint16_t* d_state_v4 = nullptr;
    uint16_t* d_out_v3 = nullptr;
    uint16_t* d_out_v4 = nullptr;
    void* d_scratch_v3 = nullptr;
    void* d_scratch_v4 = nullptr;
    const size_t out_elems = static_cast<size_t>(kBatch) * kHv * kDim;

    EXTENSA_ASSERT(cudaMalloc(&d_qkv_f16, h_qkv_f16.size() * sizeof(uint16_t)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_alpha, h_alpha.size() * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_beta, h_beta.size() * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_dtb, kHv * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_aneg, kHv * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_state_v3, state_elems * sizeof(uint16_t)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_state_v4, state_elems * sizeof(uint16_t)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_out_v3, out_elems * sizeof(uint16_t)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_out_v4, out_elems * sizeof(uint16_t)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_scratch_v3, v3_scratch_bytes) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_scratch_v4, v4_scratch_bytes) == cudaSuccess);

    EXTENSA_ASSERT(cudaMemcpy(d_qkv_f16, h_qkv_f16.data(), h_qkv_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_alpha, h_alpha.data(), h_alpha.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_dtb, h_dt_bias.data(), kHv * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_aneg, h_a_negexp.data(), kHv * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

    // 4a. Full 1024-token + partial 208-token tail accuracy parity vs existing V3!
    for (uint32_t test_b : {1024u, 208u}) {
        EXTENSA_ASSERT(cudaMemcpy(d_state_v3, h_state0_f16.data(), state_elems * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_state_v4, h_state0_f16.data(), state_elems * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemset(d_out_v3, 0, out_elems * sizeof(uint16_t)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemset(d_out_v4, 0, out_elems * sizeof(uint16_t)) == cudaSuccess);

        EXTENSA_ASSERT_MSG(K::gdn_wy_prep_f16in(d_qkv_f16, d_alpha, d_beta, d_dtb, d_aneg, d_scratch_v3,
                                                test_b, kQkvDim, kKeyDim, kHk, kHv, kEps, stream, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(K::gdn_wy_state_and_out_f16io(d_state_v3, true, d_scratch_v3, d_out_v3,
                                                         test_b, kHv, stream, err, true),
                           err.c_str());

        EXTENSA_ASSERT_MSG(V4::gdn_wy_v4_prefill_f16io(d_state_v4, true, d_qkv_f16, d_alpha, d_beta, d_dtb, d_aneg,
                                                       d_scratch_v4, d_out_v4, test_b, kQkvDim, kKeyDim, kHk, kHv,
                                                       kEps, stream, err, true),
                           err.c_str());
        EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);

        const size_t n_o = static_cast<size_t>(test_b) * kHv * kDim;
        std::vector<uint16_t> ho3(n_o), ho4(n_o), hs3(state_elems), hs4(state_elems);
        EXTENSA_ASSERT(cudaMemcpy(ho3.data(), d_out_v3, n_o * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(ho4.data(), d_out_v4, n_o * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(hs3.data(), d_state_v3, state_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(hs4.data(), d_state_v4, state_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);

        std::vector<float> fo3(n_o), fo4(n_o), fs3(state_elems), fs4(state_elems);
        for (size_t i = 0; i < n_o; ++i) { fo3[i] = f16_to_f32_host(ho3[i]); fo4[i] = f16_to_f32_host(ho4[i]); }
        for (size_t i = 0; i < state_elems; ++i) { fs3[i] = f16_to_f32_host(hs3[i]); fs4[i] = f16_to_f32_host(hs4[i]); }
        const ErrStats so = compare_f32(fo3, fo4);
        const ErrStats ss = compare_f32(fs3, fs4);
        std::printf("[PASS] gdn_wy_v4_parity (B=%u: out max_abs=%.4e cos=%.6f; state max_abs=%.4e cos=%.6f; "
                    "scratch=%.2f MiB <= 5.00 MiB)\n",
                    test_b, so.max_abs, so.cosine, ss.max_abs, ss.cosine,
                    static_cast<double>(v4_scratch_bytes) / (1024.0 * 1024.0));
        EXTENSA_ASSERT(so.max_abs < 1e-3);
        EXTENSA_ASSERT(ss.max_abs < 1e-3);
        EXTENSA_ASSERT(so.cosine >= 0.9999);
        EXTENSA_ASSERT(ss.cosine >= 0.9999);
    }

    // 4b. Micro-timing at L=8400 (30 GDN layers x [8 x 1024 + 208] tokens)
    auto run_v3_8400_1L = [&]() {
        for (int s = 0; s < 8; ++s) {
            EXTENSA_ASSERT_MSG(K::gdn_wy_prep_f16in(d_qkv_f16, d_alpha, d_beta, d_dtb, d_aneg, d_scratch_v3,
                                                    1024u, kQkvDim, kKeyDim, kHk, kHv, kEps, stream, err),
                               err.c_str());
            EXTENSA_ASSERT_MSG(K::gdn_wy_state_and_out_f16io(d_state_v3, true, d_scratch_v3, d_out_v3,
                                                             1024u, kHv, stream, err, true),
                               err.c_str());
        }
        EXTENSA_ASSERT_MSG(K::gdn_wy_prep_f16in(d_qkv_f16, d_alpha, d_beta, d_dtb, d_aneg, d_scratch_v3,
                                                208u, kQkvDim, kKeyDim, kHk, kHv, kEps, stream, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(K::gdn_wy_state_and_out_f16io(d_state_v3, true, d_scratch_v3, d_out_v3,
                                                         208u, kHv, stream, err, true),
                           err.c_str());
    };
    auto run_v4_8400_1L = [&]() {
        for (int s = 0; s < 8; ++s) {
            EXTENSA_ASSERT_MSG(V4::gdn_wy_v4_prefill_f16io(d_state_v4, true, d_qkv_f16, d_alpha, d_beta, d_dtb, d_aneg,
                                                           d_scratch_v4, d_out_v4, 1024u, kQkvDim, kKeyDim, kHk, kHv,
                                                           kEps, stream, err, true),
                               err.c_str());
        }
        EXTENSA_ASSERT_MSG(V4::gdn_wy_v4_prefill_f16io(d_state_v4, true, d_qkv_f16, d_alpha, d_beta, d_dtb, d_aneg,
                                                       d_scratch_v4, d_out_v4, 208u, kQkvDim, kKeyDim, kHk, kHv,
                                                       kEps, stream, err, true),
                           err.c_str());
    };
    const float ms_v3_30L = time_cuda_ms(stream, 3, 10, run_v3_8400_1L) * 30.0f;
    const float ms_v4_30L = time_cuda_ms(stream, 3, 10, run_v4_8400_1L) * 30.0f;

    const float v3_1024 = time_cuda_ms(stream, 4, 20, [&]() {
        EXTENSA_ASSERT_MSG(K::gdn_wy_prep_f16in(d_qkv_f16, d_alpha, d_beta, d_dtb, d_aneg, d_scratch_v3,
                                                1024u, kQkvDim, kKeyDim, kHk, kHv, kEps, stream, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(K::gdn_wy_state_and_out_f16io(d_state_v3, true, d_scratch_v3, d_out_v3,
                                                         1024u, kHv, stream, err, true),
                           err.c_str());
    });
    const float v4_1024 = time_cuda_ms(stream, 4, 20, [&]() {
        EXTENSA_ASSERT_MSG(V4::gdn_wy_v4_prefill_f16io(d_state_v4, true, d_qkv_f16, d_alpha, d_beta, d_dtb, d_aneg,
                                                       d_scratch_v4, d_out_v4, 1024u, kQkvDim, kKeyDim, kHk, kHv,
                                                       kEps, stream, err, true),
                           err.c_str());
    });

    std::printf("[PASS] gdn_wy_v4_bench_8400 (30L 8.4K: V3=%.2f ms -> V4=%.2f ms [%.2fx]; "
                "T=1024 1L: V3=%.3f ms vs V4=%.3f ms [%.2fx])\n",
                ms_v3_30L, ms_v4_30L, ms_v3_30L / std::max(1e-4f, ms_v4_30L),
                v3_1024, v4_1024, v3_1024 / std::max(1e-4f, v4_1024));

    (void) cudaFree(d_qkv_f16);
    (void) cudaFree(d_alpha);
    (void) cudaFree(d_beta);
    (void) cudaFree(d_dtb);
    (void) cudaFree(d_aneg);
    (void) cudaFree(d_state_v3);
    (void) cudaFree(d_state_v4);
    (void) cudaFree(d_out_v3);
    (void) cudaFree(d_out_v4);
    (void) cudaFree(d_scratch_v3);
    (void) cudaFree(d_scratch_v4);
}

}  // namespace prefill_qsa_detail

inline void run_prefill_qsa_gdn_v4_suite() {
    cudaStream_t stream = nullptr;
    EXTENSA_ASSERT(cudaStreamCreate(&stream) == cudaSuccess);
    prefill_qsa_detail::test_fused_radix12_indexer(stream);
    prefill_qsa_detail::test_qsa_merge16_and_4q_bn64(stream);
    prefill_qsa_detail::test_gdn_wy_v4_prefill(stream);
    (void) cudaStreamDestroy(stream);
    std::printf("ALL PREFILL QSA + GDN V4 VERIFICATION TESTS PASSED!\n");
}

}  // namespace extensa::tests
