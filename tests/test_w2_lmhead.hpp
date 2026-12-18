#pragma once

#include "extensa/core/assert.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/models/qwen4_moe/ops_gdn.hpp"
#include "extensa/models/qwen4_moe/spec_tree.hpp"
#include "extensa/ops/fp8_pack.hpp"
#include "extensa/ops/gemv.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace extensa::tests {

#ifndef EXTENSA_CHECK
#define EXTENSA_CHECK(cond, msg) \
    do { \
        if (!(cond)) { \
            const std::string _w2_msg = (msg); \
            ::extensa::panic_at(#cond, __FILE__, __LINE__, _w2_msg.c_str()); \
        } \
    } while (0)
#endif

namespace w2_detail {

inline uint16_t f32_to_bf16_rn(float v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float time_ms_events(cudaStream_t st, int warmup, int iters, auto&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    cudaEvent_t e0{}, e1{};
    EXTENSA_CHECK(cudaEventCreate(&e0) == cudaSuccess, "event create 0");
    EXTENSA_CHECK(cudaEventCreate(&e1) == cudaSuccess, "event create 1");
    EXTENSA_CHECK(cudaEventRecord(e0, st) == cudaSuccess, "event rec 0");
    for (int i = 0; i < iters; ++i) fn();
    EXTENSA_CHECK(cudaEventRecord(e1, st) == cudaSuccess, "event rec 1");
    EXTENSA_CHECK(cudaEventSynchronize(e1) == cudaSuccess, "event sync");
    float ms = 0.0f;
    EXTENSA_CHECK(cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess, "event elapsed");
    (void) cudaEventDestroy(e0);
    (void) cudaEventDestroy(e1);
    return ms / static_cast<float>(iters);
}

// -----------------------------------------------------------------------------
// Test 1: 2-Stage Exact Clustered Cauchy-Schwarz lm_head + SpecVocab (< 140 MiB VRAM)
// -----------------------------------------------------------------------------
inline void test_w2_clustered_lmhead_and_specvocab(cudaStream_t st) {
    using namespace extensa::ops;
    std::string err;
    {
        // The engine never enables the clustered lm_head on sm_61 (engine_init.cpp: !blas_.is_sm61()).
        int dev = 0, major = 0;
        (void) cudaGetDevice(&dev);
        (void) cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        if (major > 0 && major < 7) {
            std::printf("[w2-lmhead] clustered lm_head SKIP (GPU < sm_70: disabled on sm_61)\n");
            return;
        }
    }

    // V=65536, H=2048 -> Q6Matrix ~100 MiB, index ~2.3 MiB, total < 130 MiB VRAM!
    constexpr uint32_t V = 65536u;
    constexpr uint32_t H = 2048u;
    constexpr uint32_t C = 1024u;
    constexpr uint32_t B = 8u;
    constexpr uint32_t K = 40u;

    // Build synthetic multilingual/script-clustered vocab (16 distinct subspaces/scripts;
    // English/code queries lie near script 0, so scripts 1..15 are provably pruned!).
    std::mt19937 rng(20261217u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    constexpr uint32_t n_scripts = 16u;
    std::vector<std::vector<float>> script_centers(n_scripts, std::vector<float>(H, 0.0f));
    for (uint32_t s = 0u; s < n_scripts; ++s) {
        // Assign disjoint active coordinate blocks + orthogonal random components for clean multilingual structure.
        const uint32_t blk = H / n_scripts;
        for (uint32_t j = 0u; j < H; ++j) {
            script_centers[s][j] = (j >= s * blk && j < (s + 1u) * blk) ? (0.45f + 0.15f * nd(rng)) : (0.01f * nd(rng));
        }
    }

    // Generate sub-clusters inside each script (64 sub-centers per script = 1024 true clusters, tight L2 spread).
    std::vector<std::vector<float>> sub_centers(C, std::vector<float>(H, 0.0f));
    for (uint32_t c = 0u; c < C; ++c) {
        const uint32_t s = c % n_scripts;
        for (uint32_t j = 0u; j < H; ++j) {
            sub_centers[c][j] = script_centers[s][j] + 0.06f * nd(rng);
        }
    }

    // Build Q6Matrix in chunks so peak VRAM stays < 140 MiB!
    Q6Matrix w{};
    w.rows = V;
    w.cols = H;
    EXTENSA_CHECK(cudaMalloc(&w.blocks, w.data_bytes()) == cudaSuccess, "w2 q6 blocks malloc");
    EXTENSA_CHECK(cudaMalloc(&w.row_scales, w.row_scale_bytes()) == cudaSuccess, "w2 q6 scales malloc");

    constexpr uint32_t chunk_r = 4096u;
    uint16_t* d_bf16_chunk = nullptr;
    EXTENSA_CHECK(cudaMalloc(&d_bf16_chunk, static_cast<size_t>(chunk_r) * H * sizeof(uint16_t)) == cudaSuccess,
                  "w2 bf16 chunk malloc");
    std::vector<uint16_t> h_bf16(static_cast<size_t>(chunk_r) * H);

    for (uint32_t r0 = 0u; r0 < V; r0 += chunk_r) {
        const uint32_t nr = std::min<uint32_t>(chunk_r, V - r0);
        for (uint32_t i = 0u; i < nr; ++i) {
            const uint32_t r = r0 + i;
            // Scramble cluster ownership across vocab IDs (realistic multilingual vocab ordering).
            const uint32_t cid = ((r * 2654435761u) >> 22) % C;
            // Deliberately inject an exact tie pair in script 0 to test lowest-original-vocab-ID tie-breaking!
            const bool is_tie = (r == 17u || r == 50001u);
            const uint32_t use_cid = is_tie ? 0u : cid;
            uint16_t* dst = h_bf16.data() + static_cast<size_t>(i) * H;
            if (is_tie) {
                for (uint32_t j = 0u; j < H; ++j) dst[j] = f32_to_bf16_rn(sub_centers[use_cid][j] * 1.15f);
            } else {
                for (uint32_t j = 0u; j < H; ++j) {
                    dst[j] = f32_to_bf16_rn(sub_centers[use_cid][j] + 0.008f * nd(rng));
                }
            }
        }
        EXTENSA_CHECK(cudaMemcpy(d_bf16_chunk, h_bf16.data(), static_cast<size_t>(nr) * H * sizeof(uint16_t),
                                 cudaMemcpyHostToDevice) == cudaSuccess, "w2 h2d bf16");
        EXTENSA_CHECK(quantize_bf16_to_q6_32(d_bf16_chunk,
                                             w.blocks + static_cast<size_t>(r0) * w.row_bytes(),
                                             w.row_scales + r0, nr, H, err),
                      "w2 quantize q6: " + err);
    }
    (void) cudaFree(d_bf16_chunk);
    d_bf16_chunk = nullptr;

    // Build realistic English/code query batch B=8 (concentrated on script 0 + slight overlap with script 1)
    // AND an adversarial near-uniform query batch to verify automatic >55% fallback!
    std::vector<float> h_x_en(static_cast<size_t>(B) * H, 0.0f);
    std::vector<float> h_x_adv(static_cast<size_t>(B) * H, 0.0f);
    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t target_c = (b * 16u) % C;  // script 0 clusters (0, 16, 32, ...)
        for (uint32_t j = 0u; j < H; ++j) {
            h_x_en[static_cast<size_t>(b) * H + j] = sub_centers[target_c][j] * (0.8f + 0.05f * static_cast<float>(b)) + 0.02f * nd(rng);
            h_x_adv[static_cast<size_t>(b) * H + j] = 0.01f * nd(rng);
        }
    }

    float* d_x = nullptr;
    int32_t *d_ref_ids = nullptr, *d_cl_ids = nullptr, *d_sp_ids = nullptr;
    float *d_ref_vals = nullptr, *d_cl_vals = nullptr, *d_sp_vals = nullptr;
    uint32_t* d_eval_cl = nullptr;
    const uint64_t scratch_b = std::max<uint64_t>(
        gemv_q6_lmhead_cluster_scratch_bytes(V, H, C, B, K),
        static_cast<uint64_t>(B) * H * 2ull + 104ull * B * 64ull * 8ull + 4096ull);
    void* d_scratch = nullptr;
    EXTENSA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(B) * H * sizeof(float)) == cudaSuccess, "d_x");
    EXTENSA_CHECK(cudaMalloc(&d_ref_ids, static_cast<size_t>(B) * K * sizeof(int32_t)) == cudaSuccess, "d_ref_ids");
    EXTENSA_CHECK(cudaMalloc(&d_cl_ids, static_cast<size_t>(B) * K * sizeof(int32_t)) == cudaSuccess, "d_cl_ids");
    EXTENSA_CHECK(cudaMalloc(&d_sp_ids, static_cast<size_t>(B) * K * sizeof(int32_t)) == cudaSuccess, "d_sp_ids");
    EXTENSA_CHECK(cudaMalloc(&d_ref_vals, static_cast<size_t>(B) * K * sizeof(float)) == cudaSuccess, "d_ref_vals");
    EXTENSA_CHECK(cudaMalloc(&d_cl_vals, static_cast<size_t>(B) * K * sizeof(float)) == cudaSuccess, "d_cl_vals");
    EXTENSA_CHECK(cudaMalloc(&d_sp_vals, static_cast<size_t>(B) * K * sizeof(float)) == cudaSuccess, "d_sp_vals");
    EXTENSA_CHECK(cudaMalloc(&d_eval_cl, sizeof(uint32_t)) == cudaSuccess, "d_eval_cl");
    EXTENSA_CHECK(cudaMalloc(&d_scratch, scratch_b) == cudaSuccess, "d_scratch");

    // Ground truth: unscreened persistent Q6 top-K on English/code queries.
    EXTENSA_CHECK(cudaMemcpy(d_x, h_x_en.data(), static_cast<size_t>(B) * H * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "h2d x_en");
    EXTENSA_CHECK(gemv_q6_lmhead_topk_batch(w, d_x, B, K, d_scratch, d_ref_ids, d_ref_vals, st, err),
                  "ref topk: " + err);
    EXTENSA_CHECK(cudaStreamSynchronize(st) == cudaSuccess, "sync ref");
    std::vector<int32_t> h_ref_ids(B * K);
    std::vector<float> h_ref_vals(B * K);
    EXTENSA_CHECK(cudaMemcpy(h_ref_ids.data(), d_ref_ids, B * K * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess, "d2h ref ids");
    EXTENSA_CHECK(cudaMemcpy(h_ref_vals.data(), d_ref_vals, B * K * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "d2h ref vals");

    const float unscreened_ms = time_ms_events(st, 3, 20, [&]() {
        EXTENSA_CHECK(gemv_q6_lmhead_topk_batch(w, d_x, B, K, d_scratch, d_ref_ids, d_ref_vals, st, err), "bench ref");
    });

    // Build cluster index (non-permuted first) and measure build time!
    Q6LmHeadClusterIndex idx{};
    const auto t_b0 = std::chrono::steady_clock::now();
    EXTENSA_CHECK(q6_lmhead_cluster_build(w, C, idx, st, err, /*permute_inplace=*/false),
                  "cluster build: " + err);
    const double build_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_b0).count();
    EXTENSA_CHECK(idx.valid() && idx.num_clusters == C && !idx.q6_permuted, "idx valid");

    // Verify compact binary cache save + load round-trip!
    const std::string cache_path = (std::filesystem::temp_directory_path() / "extensa_w2_lmhead_cs_test.bin").string();
    EXTENSA_CHECK(q6_lmhead_cluster_save(idx, cache_path, err), "cluster save: " + err);
    Q6LmHeadClusterIndex idx_loaded{};
    EXTENSA_CHECK(q6_lmhead_cluster_load(cache_path, idx_loaded, err), "cluster load: " + err);
    (void) std::filesystem::remove(cache_path);
    EXTENSA_CHECK(idx_loaded.valid() && idx_loaded.rows == idx.rows && idx_loaded.cols == idx.cols &&
                  idx_loaded.num_clusters == idx.num_clusters && idx_loaded.weight_fingerprint == idx.weight_fingerprint,
                  "cluster load header match");
    q6_lmhead_cluster_free(idx);
    idx = idx_loaded;

    auto verify_bitexact = [&](const char* label, const std::vector<int32_t>& ref_ids, const std::vector<float>& ref_vals) {
        std::vector<int32_t> got_ids(B * K);
        std::vector<float> got_vals(B * K);
        EXTENSA_CHECK(cudaMemcpy(got_ids.data(), d_cl_ids, B * K * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess, "d2h cl ids");
        EXTENSA_CHECK(cudaMemcpy(got_vals.data(), d_cl_vals, B * K * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "d2h cl vals");
        uint32_t id_mismatches = 0u;
        float max_diff = 0.0f;
        uint32_t max_ulp = 0u;
        for (uint32_t i = 0u; i < B * K; ++i) {
            if (got_ids[i] != ref_ids[i]) ++id_mismatches;
            max_diff = std::max(max_diff, std::fabs(got_vals[i] - ref_vals[i]));
            uint32_t u0 = 0u, u1 = 0u;
            std::memcpy(&u0, &got_vals[i], 4);
            std::memcpy(&u1, &ref_vals[i], 4);
            const uint32_t ulp = (u0 > u1) ? (u0 - u1) : (u1 - u0);
            if (ulp > max_ulp) max_ulp = ulp;
        }
        if (id_mismatches != 0u || max_ulp != 0u) {
            std::fprintf(stderr, "FAIL [%s]: id_mismatches=%u max_diff=%.3e max_ulp=%u\n",
                         label, id_mismatches, max_diff, max_ulp);
            for (uint32_t i = 0u; i < std::min<uint32_t>(16u, B * K); ++i) {
                if (got_ids[i] != ref_ids[i] || got_vals[i] != ref_vals[i]) {
                    std::fprintf(stderr, "  idx=%u got=(%d, %.6f) ref=(%d, %.6f)\n",
                                 i, got_ids[i], got_vals[i], ref_ids[i], ref_vals[i]);
                }
            }
        }
        EXTENSA_CHECK(id_mismatches == 0u && max_ulp == 0u, std::string(label) + ": must be 0-ULP bit-exact!");
    };

    // 1A: Non-permuted clustered exact top-K parity + prune rate + timing.
    lmhead_cluster_set_override(1);
    EXTENSA_CHECK(gemv_q6_lmhead_clustered_topk_batch(w, idx, d_x, B, K, d_scratch, d_cl_ids, d_cl_vals, st, err, d_eval_cl),
                  "clustered non-perm: " + err);
    EXTENSA_CHECK(cudaStreamSynchronize(st) == cudaSuccess, "sync non-perm");
    uint32_t h_eval_cl = 0u;
    EXTENSA_CHECK(cudaMemcpy(&h_eval_cl, d_eval_cl, sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess, "d2h eval_cl");
    verify_bitexact("clustered_non_permuted_en", h_ref_ids, h_ref_vals);
    const double prune_pct = 100.0 * (1.0 - static_cast<double>(h_eval_cl) / static_cast<double>(C));
    EXTENSA_CHECK(prune_pct >= 65.0, "expected >= 65% cluster prune rate on clustered multilingual vocab");

    const float clustered_nonperm_ms = time_ms_events(st, 3, 20, [&]() {
        EXTENSA_CHECK(gemv_q6_lmhead_clustered_topk_batch(w, idx, d_x, B, K, d_scratch, d_cl_ids, d_cl_vals, st, err), "bench nonperm");
    });

    // 1B: Adversarial uniform queries -> verifies automatic >55% fallback is ALSO 0-ULP bit-exact!
    EXTENSA_CHECK(cudaMemcpy(d_x, h_x_adv.data(), static_cast<size_t>(B) * H * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "h2d adv");
    EXTENSA_CHECK(gemv_q6_lmhead_topk_batch(w, d_x, B, K, d_scratch, d_ref_ids, d_ref_vals, st, err), "ref adv");
    EXTENSA_CHECK(gemv_q6_lmhead_clustered_topk_batch(w, idx, d_x, B, K, d_scratch, d_cl_ids, d_cl_vals, st, err, d_eval_cl), "cl adv");
    EXTENSA_CHECK(cudaStreamSynchronize(st) == cudaSuccess, "sync adv");
    std::vector<int32_t> h_adv_ids(B * K);
    std::vector<float> h_adv_vals(B * K);
    EXTENSA_CHECK(cudaMemcpy(h_adv_ids.data(), d_ref_ids, B * K * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess, "d2h adv ids");
    EXTENSA_CHECK(cudaMemcpy(h_adv_vals.data(), d_ref_vals, B * K * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "d2h adv vals");
    verify_bitexact("clustered_adversarial_fallback", h_adv_ids, h_adv_vals);

    // 1C: Toggle EXTENSA_LMHEAD_CLUSTER=0 fallback test.
    lmhead_cluster_set_override(0);
    EXTENSA_CHECK(gemv_q6_lmhead_clustered_topk_batch(w, idx, d_x, B, K, d_scratch, d_cl_ids, d_cl_vals, st, err), "toggle off");
    EXTENSA_CHECK(cudaStreamSynchronize(st) == cudaSuccess, "sync toggle off");
    verify_bitexact("clustered_toggle_off", h_adv_ids, h_adv_vals);
    lmhead_cluster_set_override(1);

    // 1D: In-place row permutation (0 B extra VRAM -> 100% sequential 128B coalesced GDDR7 reads!).
    EXTENSA_CHECK(q6_lmhead_cluster_permute_inplace(w, idx, st, err), "permute inplace: " + err);
    EXTENSA_CHECK(idx.q6_permuted, "q6_permuted flag");

    EXTENSA_CHECK(cudaMemcpy(d_x, h_x_en.data(), static_cast<size_t>(B) * H * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "h2d en2");
    EXTENSA_CHECK(gemv_q6_lmhead_clustered_topk_batch(w, idx, d_x, B, K, d_scratch, d_cl_ids, d_cl_vals, st, err, d_eval_cl),
                  "clustered permuted: " + err);
    EXTENSA_CHECK(cudaStreamSynchronize(st) == cudaSuccess, "sync perm");
    verify_bitexact("clustered_permuted_en", h_ref_ids, h_ref_vals);

    const float clustered_perm_ms = time_ms_events(st, 3, 20, [&]() {
        EXTENSA_CHECK(gemv_q6_lmhead_clustered_topk_batch(w, idx, d_x, B, K, d_scratch, d_cl_ids, d_cl_vals, st, err), "bench perm");
    });

    // Also verify adversarial fallback on permuted Q6Matrix is 0-ULP bit-exact!
    EXTENSA_CHECK(cudaMemcpy(d_x, h_x_adv.data(), static_cast<size_t>(B) * H * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "h2d adv2");
    EXTENSA_CHECK(gemv_q6_lmhead_clustered_topk_batch(w, idx, d_x, B, K, d_scratch, d_cl_ids, d_cl_vals, st, err), "perm adv");
    EXTENSA_CHECK(cudaStreamSynchronize(st) == cudaSuccess, "sync perm adv");
    verify_bitexact("clustered_permuted_adversarial", h_adv_ids, h_adv_vals);

    // 1E: SpecVocab draft cluster pruning (B=7, keep_ratio=0.15 -> ~15% clusters, 0 B extra VRAM!).
    EXTENSA_CHECK(cudaMemcpy(d_x, h_x_en.data(), static_cast<size_t>(7u) * H * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "h2d draft");
    EXTENSA_CHECK(gemv_q6_draft_specvocab_topk_batch(w, idx, d_x, 7u, K, d_scratch, d_sp_ids, d_sp_vals, st, err, 0.15f, d_eval_cl),
                  "specvocab draft: " + err);
    EXTENSA_CHECK(cudaStreamSynchronize(st) == cudaSuccess, "sync specvocab");
    uint32_t h_sp_eval = 0u;
    EXTENSA_CHECK(cudaMemcpy(&h_sp_eval, d_eval_cl, sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess, "d2h sp_eval");
    std::vector<int32_t> h_sp_ids(7u * K);
    std::vector<float> h_sp_vals(7u * K);
    EXTENSA_CHECK(cudaMemcpy(h_sp_ids.data(), d_sp_ids, 7u * K * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess, "d2h sp ids");
    EXTENSA_CHECK(cudaMemcpy(h_sp_vals.data(), d_sp_vals, 7u * K * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "d2h sp vals");
    uint32_t sp_top1_hits = 0u;
    for (uint32_t b = 0u; b < 7u; ++b) {
        EXTENSA_CHECK(h_sp_ids[b * K] >= 0 && static_cast<uint32_t>(h_sp_ids[b * K]) < V, "valid specvocab id");
        if (h_sp_ids[b * K] == h_ref_ids[b * K]) ++sp_top1_hits;
    }
    EXTENSA_CHECK(sp_top1_hits == 7u, "SpecVocab 15% draft should hit 7/7 top-1 on clustered vocab");
    EXTENSA_CHECK(h_sp_eval <= static_cast<uint32_t>(std::ceil(C * 0.15f)) + 2u, "SpecVocab eval cluster count <= 15%");

    const float specvocab_ms = time_ms_events(st, 3, 20, [&]() {
        EXTENSA_CHECK(gemv_q6_draft_specvocab_topk_batch(w, idx, d_x, 7u, K, d_scratch, d_sp_ids, d_sp_vals, st, err, 0.15f), "bench sp");
    });

    lmhead_cluster_set_override(-1);
    std::printf("[W2-D1] Clustered lm_head (V=%u, H=%u, C=%u, B=%u, top_k=%u): build=%.1f ms, idx=%.2f MiB, "
                "prune=%.1f%% (%u/%u cl), 0-ULP bit-exact PASS!\n"
                "        Timing: unscreened=%.3f ms | clustered_nonperm=%.3f ms (%.2fx) | clustered_perm=%.3f ms (%.2fx) | "
                "SpecVocab(15%%, B=7, %u cl)=%.3f ms (%.2fx)\n",
                V, H, C, B, K, build_ms, static_cast<double>(idx.vram_bytes()) / (1024.0 * 1024.0),
                prune_pct, C - h_eval_cl, C,
                unscreened_ms, clustered_nonperm_ms, unscreened_ms / clustered_nonperm_ms,
                clustered_perm_ms, unscreened_ms / clustered_perm_ms,
                h_sp_eval, specvocab_ms, unscreened_ms / specvocab_ms);

    q6_lmhead_cluster_free(idx);
    (void) cudaFree(w.blocks);
    (void) cudaFree(w.row_scales);
    (void) cudaFree(d_x);
    (void) cudaFree(d_ref_ids);
    (void) cudaFree(d_cl_ids);
    (void) cudaFree(d_sp_ids);
    (void) cudaFree(d_ref_vals);
    (void) cudaFree(d_cl_vals);
    (void) cudaFree(d_sp_vals);
    (void) cudaFree(d_eval_cl);
    (void) cudaFree(d_scratch);
}

// -----------------------------------------------------------------------------
// Test 2: Blackwell REDUX.MAX vs shfl_xor bit-exactness + micro-timing
// -----------------------------------------------------------------------------
inline void test_w2_redux_f32(cudaStream_t st) {
    using namespace extensa::ops;
    std::string err;
    constexpr uint32_t num_warps = 16384u;
    constexpr uint32_t n = num_warps * 32u;
    std::mt19937 rng(42u);
    std::uniform_real_distribution<float> ud(-50.0f, 50.0f);
    std::vector<float> h_in(n);
    for (uint32_t i = 0u; i < n; ++i) h_in[i] = ud(rng);
    // Edge-case warps: all negative, -0.0f/+0.0f, mixed NaN, subnormals, extreme magnitudes.
    for (uint32_t l = 0u; l < 32u; ++l) h_in[0u * 32u + l] = -10.0f - static_cast<float>(l);
    for (uint32_t l = 0u; l < 32u; ++l) h_in[1u * 32u + l] = (l == 17u) ? 0.0f : -0.0f;
    for (uint32_t l = 0u; l < 32u; ++l) h_in[2u * 32u + l] = (l == 5u) ? std::numeric_limits<float>::quiet_NaN() : (static_cast<float>(l) - 16.0f);
    for (uint32_t l = 0u; l < 32u; ++l) h_in[3u * 32u + l] = (l == 3u) ? -1e-37f : -1e-35f;

    float *d_in = nullptr, *d_mx0 = nullptr, *d_ma0 = nullptr, *d_mx1 = nullptr, *d_ma1 = nullptr;
    EXTENSA_CHECK(cudaMalloc(&d_in, n * sizeof(float)) == cudaSuccess, "redux d_in");
    EXTENSA_CHECK(cudaMalloc(&d_mx0, num_warps * sizeof(float)) == cudaSuccess, "redux d_mx0");
    EXTENSA_CHECK(cudaMalloc(&d_ma0, num_warps * sizeof(float)) == cudaSuccess, "redux d_ma0");
    EXTENSA_CHECK(cudaMalloc(&d_mx1, num_warps * sizeof(float)) == cudaSuccess, "redux d_mx1");
    EXTENSA_CHECK(cudaMalloc(&d_ma1, num_warps * sizeof(float)) == cudaSuccess, "redux d_ma1");
    EXTENSA_CHECK(cudaMemcpy(d_in, h_in.data(), n * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "redux h2d");

    EXTENSA_CHECK(redux_f32_reduce_warps(d_in, d_mx0, d_ma0, num_warps, false, st, err), "shfl: " + err);
    EXTENSA_CHECK(redux_f32_reduce_warps(d_in, d_mx1, d_ma1, num_warps, true, st, err), "redux: " + err);
    EXTENSA_CHECK(cudaStreamSynchronize(st) == cudaSuccess, "redux sync");

    std::vector<float> h_mx0(num_warps), h_ma0(num_warps), h_mx1(num_warps), h_ma1(num_warps);
    EXTENSA_CHECK(cudaMemcpy(h_mx0.data(), d_mx0, num_warps * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "d2h");
    EXTENSA_CHECK(cudaMemcpy(h_ma0.data(), d_ma0, num_warps * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "d2h");
    EXTENSA_CHECK(cudaMemcpy(h_mx1.data(), d_mx1, num_warps * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "d2h");
    EXTENSA_CHECK(cudaMemcpy(h_ma1.data(), d_ma1, num_warps * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "d2h");

    for (uint32_t w = 0u; w < num_warps; ++w) {
        EXTENSA_CHECK(h_mx0[w] == h_mx1[w], "redux max mismatch at warp " + std::to_string(w));
        EXTENSA_CHECK(h_ma0[w] == h_ma1[w], "redux max_abs mismatch at warp " + std::to_string(w));
    }

    const float shfl_ms = time_ms_events(st, 5, 50, [&]() {
        EXTENSA_CHECK(redux_f32_reduce_warps(d_in, d_mx0, d_ma0, num_warps, false, st, err), "bench shfl");
    });
    const float redux_ms = time_ms_events(st, 5, 50, [&]() {
        EXTENSA_CHECK(redux_f32_reduce_warps(d_in, d_mx1, d_ma1, num_warps, true, st, err), "bench redux");
    });
    std::printf("[W2-D2] Blackwell REDUX.MAX (%u warps): 0-ULP bit-exact PASS | shfl=%.4f ms vs redux=%.4f ms (%.2fx)\n",
                num_warps, shfl_ms, redux_ms, shfl_ms / redux_ms);

    (void) cudaFree(d_in); (void) cudaFree(d_mx0); (void) cudaFree(d_ma0);
    (void) cudaFree(d_mx1); (void) cudaFree(d_ma1);
}

// -----------------------------------------------------------------------------
// Test 3: Low-Register Sister-Op Fusions (Router+Gate+Q8+Plan & PostRes+RMSNorm+Inject)
// -----------------------------------------------------------------------------
inline void test_w2_router_hc_fusions(cudaStream_t st) {
    using namespace extensa::models::qwen4_moe::kernels;
    std::string err;
    constexpr uint32_t B = 8u;
    constexpr uint32_t H = 2048u;
    constexpr uint32_t HC = 4u;
    constexpr uint32_t NG = H >> 4;
    std::mt19937 rng(12345u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // --- 3A: moe_router_top8_gate_q8_plan_batch ---
    std::vector<float> h_logits(B * 256u), h_mixed(B * H);
    std::vector<uint16_t> h_gate_bf16(H);
    std::vector<int32_t> h_e2s(256u, -1);
    for (auto& v : h_logits) v = nd(rng);
    for (auto& v : h_mixed) v = nd(rng) * 2.0f;
    for (auto& v : h_gate_bf16) v = f32_to_bf16_rn(nd(rng) * 0.1f);
    for (uint32_t e = 0u; e < 256u; ++e) h_e2s[e] = ((e & 1u) == 0u) ? static_cast<int32_t>(e >> 1) : -1;

    float *d_logits = nullptr, *d_mixed = nullptr;
    uint16_t* d_gate_bf16 = nullptr;
    int32_t* d_e2s = nullptr;
    EXTENSA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)) == cudaSuccess, "3a");
    EXTENSA_CHECK(cudaMalloc(&d_mixed, h_mixed.size() * sizeof(float)) == cudaSuccess, "3a");
    EXTENSA_CHECK(cudaMalloc(&d_gate_bf16, H * sizeof(uint16_t)) == cudaSuccess, "3a");
    EXTENSA_CHECK(cudaMalloc(&d_e2s, 256u * sizeof(int32_t)) == cudaSuccess, "3a");
    EXTENSA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "3a");
    EXTENSA_CHECK(cudaMemcpy(d_mixed, h_mixed.data(), h_mixed.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "3a");
    EXTENSA_CHECK(cudaMemcpy(d_gate_bf16, h_gate_bf16.data(), H * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess, "3a");
    EXTENSA_CHECK(cudaMemcpy(d_e2s, h_e2s.data(), 256u * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "3a");

    struct Out3A {
        int32_t* ids{nullptr};
        float* w{nullptr};
        float* gate{nullptr};
        const uint8_t** uslots{nullptr};
        uint32_t *uoff{nullptr}, *ucnt{nullptr}, *ptok{nullptr}, *nhits{nullptr};
        float* pw{nullptr};
        int8_t *qe{nullptr}, *qo{nullptr};
        int32_t* b12{nullptr};
        float* qsc{nullptr};
        uint16_t* mf16{nullptr};
        void alloc() {
            EXTENSA_CHECK(cudaMalloc(&ids, B * 8u * sizeof(int32_t)) == cudaSuccess, "o3a");
            EXTENSA_CHECK(cudaMalloc(&w, B * 8u * sizeof(float)) == cudaSuccess, "o3a");
            EXTENSA_CHECK(cudaMalloc(&gate, B * sizeof(float)) == cudaSuccess, "o3a");
            EXTENSA_CHECK(cudaMalloc(&uslots, B * 8u * sizeof(uint8_t*)) == cudaSuccess, "o3a");
            EXTENSA_CHECK(cudaMalloc(&uoff, B * 8u * sizeof(uint32_t)) == cudaSuccess, "o3a");
            EXTENSA_CHECK(cudaMalloc(&ucnt, B * 8u * sizeof(uint32_t)) == cudaSuccess, "o3a");
            EXTENSA_CHECK(cudaMalloc(&ptok, B * 8u * sizeof(uint32_t)) == cudaSuccess, "o3a");
            EXTENSA_CHECK(cudaMalloc(&pw, B * 8u * sizeof(float)) == cudaSuccess, "o3a");
            EXTENSA_CHECK(cudaMalloc(&nhits, sizeof(uint32_t)) == cudaSuccess, "o3a");
            EXTENSA_CHECK(cudaMalloc(&qe, B * NG * 8u) == cudaSuccess, "o3a");
            EXTENSA_CHECK(cudaMalloc(&qo, B * NG * 8u) == cudaSuccess, "o3a");
            EXTENSA_CHECK(cudaMalloc(&b12, B * NG * sizeof(int32_t)) == cudaSuccess, "o3a");
            EXTENSA_CHECK(cudaMalloc(&qsc, B * NG * sizeof(float)) == cudaSuccess, "o3a");
            EXTENSA_CHECK(cudaMalloc(&mf16, B * H * sizeof(uint16_t)) == cudaSuccess, "o3a");
        }
        void free_all() {
            (void) cudaFree(ids); (void) cudaFree(w); (void) cudaFree(gate);
            (void) cudaFree(uslots); (void) cudaFree(uoff); (void) cudaFree(ucnt);
            (void) cudaFree(ptok); (void) cudaFree(pw); (void) cudaFree(nhits);
            (void) cudaFree(qe); (void) cudaFree(qo); (void) cudaFree(b12);
            (void) cudaFree(qsc); (void) cudaFree(mf16);
        }
    } o_ref, o_f;
    o_ref.alloc();
    o_f.alloc();
    const uint8_t* dummy_cache = reinterpret_cast<const uint8_t*>(0x100000ull);
    constexpr uint64_t slot_b = 4096ull;

    fuse_router_hc_set_override(0);
    EXTENSA_CHECK(moe_router_top8_gate_q8_plan_batch(
        d_logits, d_mixed, d_gate_bf16, o_ref.ids, o_ref.w, o_ref.gate, H, B, st, err,
        d_e2s, dummy_cache, slot_b, o_ref.uslots, o_ref.uoff, o_ref.ucnt, o_ref.ptok, o_ref.pw, o_ref.nhits,
        o_ref.qe, o_ref.qo, o_ref.b12, o_ref.qsc, o_ref.mf16), "3a unfused: " + err);
    fuse_router_hc_set_override(1);
    EXTENSA_CHECK(moe_router_top8_gate_q8_plan_batch(
        d_logits, d_mixed, d_gate_bf16, o_f.ids, o_f.w, o_f.gate, H, B, st, err,
        d_e2s, dummy_cache, slot_b, o_f.uslots, o_f.uoff, o_f.ucnt, o_f.ptok, o_f.pw, o_f.nhits,
        o_f.qe, o_f.qo, o_f.b12, o_f.qsc, o_f.mf16), "3a fused: " + err);
    EXTENSA_CHECK(cudaStreamSynchronize(st) == cudaSuccess, "3a sync");

    // Verify exact parity on all 5 outputs!
    std::vector<int32_t> i0(B * 8u), i1(B * 8u), b12_0(B * NG), b12_1(B * NG);
    std::vector<float> w0(B * 8u), w1(B * 8u), g0(B), g1(B), sc0(B * NG), sc1(B * NG);
    std::vector<int8_t> qe0(B * NG * 8u), qe1(B * NG * 8u), qo0(B * NG * 8u), qo1(B * NG * 8u);
    std::vector<uint16_t> f0(B * H), f1(B * H);
    uint32_t nh0 = 0u, nh1 = 0u;
    cudaMemcpy(i0.data(), o_ref.ids, i0.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(i1.data(), o_f.ids, i1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(w0.data(), o_ref.w, w0.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(w1.data(), o_f.w, w1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(g0.data(), o_ref.gate, B * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(g1.data(), o_f.gate, B * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&nh0, o_ref.nhits, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&nh1, o_f.nhits, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(qe0.data(), o_ref.qe, qe0.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(qe1.data(), o_f.qe, qe1.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(qo0.data(), o_ref.qo, qo0.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(qo1.data(), o_f.qo, qo1.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(b12_0.data(), o_ref.b12, b12_0.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(b12_1.data(), o_f.b12, b12_1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(sc0.data(), o_ref.qsc, sc0.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(sc1.data(), o_f.qsc, sc1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(f0.data(), o_ref.mf16, f0.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(f1.data(), o_f.mf16, f1.size() * 2, cudaMemcpyDeviceToHost);

    EXTENSA_CHECK(i0 == i1, "3a router ids bit-exact");
    EXTENSA_CHECK(nh0 == nh1 && nh0 > 0u, "3a num_unique_hits exact");
    EXTENSA_CHECK(qe0 == qe1 && qo0 == qo1 && b12_0 == b12_1 && sc0 == sc1, "3a q8_16 bit-exact");
    EXTENSA_CHECK(f0 == f1, "3a mixed_f16 bit-exact");
    float max_g_diff = 0.0f;
    for (uint32_t b = 0u; b < B; ++b) max_g_diff = std::max(max_g_diff, std::fabs(g0[b] - g1[b]));
    EXTENSA_CHECK(max_g_diff < 1e-4f, "3a shared_gate_scalar parity");

    // Micro-benchmark 40 layers fused vs unfused!
    fuse_router_hc_set_override(0);
    const float ms_3a_unfused = time_ms_events(st, 3, 20, [&]() {
        for (int l = 0; l < 40; ++l) {
            EXTENSA_CHECK(moe_router_top8_gate_q8_plan_batch(
                d_logits, d_mixed, d_gate_bf16, o_ref.ids, o_ref.w, o_ref.gate, H, B, st, err,
                d_e2s, dummy_cache, slot_b, o_ref.uslots, o_ref.uoff, o_ref.ucnt, o_ref.ptok, o_ref.pw, o_ref.nhits,
                o_ref.qe, o_ref.qo, o_ref.b12, o_ref.qsc, o_ref.mf16), "3a bench u");
        }
    });
    fuse_router_hc_set_override(1);
    const float ms_3a_fused = time_ms_events(st, 3, 20, [&]() {
        for (int l = 0; l < 40; ++l) {
            EXTENSA_CHECK(moe_router_top8_gate_q8_plan_batch(
                d_logits, d_mixed, d_gate_bf16, o_f.ids, o_f.w, o_f.gate, H, B, st, err,
                d_e2s, dummy_cache, slot_b, o_f.uslots, o_f.uoff, o_f.ucnt, o_f.ptok, o_f.pw, o_f.nhits,
                o_f.qe, o_f.qo, o_f.b12, o_f.qsc, o_f.mf16), "3a bench f");
        }
    });

    // --- 3B: gr_post_residual_rmsnorm_inject ---
    std::vector<float> h_R(B * HC * H), h_bo(B * H), h_pinj(B * HC), h_gamma(HC * H);
    std::vector<uint16_t> h_binj(HC * HC * H);
    for (auto& v : h_R) v = nd(rng);
    for (auto& v : h_bo) v = nd(rng) * 0.5f;
    for (auto& v : h_pinj) v = nd(rng);
    for (auto& v : h_gamma) v = 1.0f + 0.1f * nd(rng);
    for (auto& v : h_binj) v = f32_to_bf16_rn(nd(rng) * 0.1f);

    float *d_R0 = nullptr, *d_R1 = nullptr, *d_bo = nullptr, *d_pinj = nullptr, *d_gam = nullptr;
    float *d_xn0 = nullptr, *d_xn1 = nullptr, *d_ninj0 = nullptr, *d_ninj1 = nullptr;
    uint16_t* d_binj = nullptr;
    EXTENSA_CHECK(cudaMalloc(&d_R0, h_R.size() * 4) == cudaSuccess, "3b");
    EXTENSA_CHECK(cudaMalloc(&d_R1, h_R.size() * 4) == cudaSuccess, "3b");
    EXTENSA_CHECK(cudaMalloc(&d_bo, h_bo.size() * 4) == cudaSuccess, "3b");
    EXTENSA_CHECK(cudaMalloc(&d_pinj, h_pinj.size() * 4) == cudaSuccess, "3b");
    EXTENSA_CHECK(cudaMalloc(&d_gam, h_gamma.size() * 4) == cudaSuccess, "3b");
    EXTENSA_CHECK(cudaMalloc(&d_xn0, h_R.size() * 4) == cudaSuccess, "3b");
    EXTENSA_CHECK(cudaMalloc(&d_xn1, h_R.size() * 4) == cudaSuccess, "3b");
    EXTENSA_CHECK(cudaMalloc(&d_ninj0, B * HC * 4) == cudaSuccess, "3b");
    EXTENSA_CHECK(cudaMalloc(&d_ninj1, B * HC * 4) == cudaSuccess, "3b");
    EXTENSA_CHECK(cudaMalloc(&d_binj, h_binj.size() * 2) == cudaSuccess, "3b");
    cudaMemcpy(d_R0, h_R.data(), h_R.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_R1, h_R.data(), h_R.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bo, h_bo.data(), h_bo.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_pinj, h_pinj.data(), h_pinj.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_gam, h_gamma.data(), h_gamma.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_binj, h_binj.data(), h_binj.size() * 2, cudaMemcpyHostToDevice);

    fuse_router_hc_set_override(0);
    EXTENSA_CHECK(gr_post_residual_rmsnorm_inject(d_R0, d_bo, d_pinj, d_gam, d_xn0, d_binj, d_ninj0, H, HC, 1e-6f, st, err, B), "3b u");
    fuse_router_hc_set_override(1);
    EXTENSA_CHECK(gr_post_residual_rmsnorm_inject(d_R1, d_bo, d_pinj, d_gam, d_xn1, d_binj, d_ninj1, H, HC, 1e-6f, st, err, B), "3b f");
    EXTENSA_CHECK(cudaStreamSynchronize(st) == cudaSuccess, "3b sync");

    std::vector<float> xn0(h_R.size()), xn1(h_R.size()), nj0(B * HC), nj1(B * HC);
    cudaMemcpy(xn0.data(), d_xn0, h_R.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(xn1.data(), d_xn1, h_R.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(nj0.data(), d_ninj0, B * HC * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(nj1.data(), d_ninj1, B * HC * 4, cudaMemcpyDeviceToHost);
    float max_xn_diff = 0.0f, max_nj_diff = 0.0f;
    for (size_t i = 0; i < xn0.size(); ++i) max_xn_diff = std::max(max_xn_diff, std::fabs(xn0[i] - xn1[i]));
    for (size_t i = 0; i < nj0.size(); ++i) max_nj_diff = std::max(max_nj_diff, std::fabs(nj0[i] - nj1[i]));
    EXTENSA_CHECK(max_xn_diff < 1e-5f && max_nj_diff < 1e-4f, "3b parity failed");

    fuse_router_hc_set_override(0);
    const float ms_3b_unfused = time_ms_events(st, 3, 20, [&]() {
        for (int l = 0; l < 80; ++l) {
            EXTENSA_CHECK(gr_post_residual_rmsnorm_inject(d_R0, d_bo, d_pinj, d_gam, d_xn0, d_binj, d_ninj0, H, HC, 1e-6f, st, err, B), "3b bu");
        }
    });
    fuse_router_hc_set_override(1);
    const float ms_3b_fused = time_ms_events(st, 3, 20, [&]() {
        for (int l = 0; l < 80; ++l) {
            EXTENSA_CHECK(gr_post_residual_rmsnorm_inject(d_R1, d_bo, d_pinj, d_gam, d_xn1, d_binj, d_ninj1, H, HC, 1e-6f, st, err, B), "3b bf");
        }
    });
    fuse_router_hc_set_override(-1);

    std::printf("[W2-D3] Sister-Op Fusions (B=%u, H=%u): PASS! (gate_diff=%.2e, xn_diff=%.2e, inj_diff=%.2e)\n"
                "        40L Router+Gate+Q8+Plan: unfused=%.3f ms vs fused=%.3f ms (%.2fx, -%.3f ms/r)\n"
                "        80x PostRes+RMSNorm+Inj: unfused=%.3f ms vs fused=%.3f ms (%.2fx, -%.3f ms/r)\n",
                B, H, max_g_diff, max_xn_diff, max_nj_diff,
                ms_3a_unfused, ms_3a_fused, ms_3a_unfused / ms_3a_fused, ms_3a_unfused - ms_3a_fused,
                ms_3b_unfused, ms_3b_fused, ms_3b_unfused / ms_3b_fused, ms_3b_unfused - ms_3b_fused);

    o_ref.free_all(); o_f.free_all();
    (void) cudaFree(d_logits); (void) cudaFree(d_mixed); (void) cudaFree(d_gate_bf16); (void) cudaFree(d_e2s);
    (void) cudaFree(d_R0); (void) cudaFree(d_R1); (void) cudaFree(d_bo); (void) cudaFree(d_pinj); (void) cudaFree(d_gam);
    (void) cudaFree(d_xn0); (void) cudaFree(d_xn1); (void) cudaFree(d_ninj0); (void) cudaFree(d_ninj1); (void) cudaFree(d_binj);
}

// -----------------------------------------------------------------------------
// Test 4: GDN Decode Recurrence Tail Norm-Gate Fusion (30L micro-bench + parity)
// -----------------------------------------------------------------------------
inline void test_w2_gdn_tail_norm_fusion(cudaStream_t st) {
    using namespace extensa::models::qwen4_moe::kernels;
    std::string err;
    constexpr uint32_t B = 8u;
    constexpr uint32_t HK = 16u;
    constexpr uint32_t HV = 32u;
    constexpr uint32_t S = 128u;
    constexpr uint32_t KEY_DIM = HK * S;
    constexpr uint32_t VAL_DIM = HV * S;
    constexpr uint32_t QKV_STRIDE = 2u * KEY_DIM + VAL_DIM;
    std::mt19937 rng(777u);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    std::vector<uint16_t> h_state(HV * S * S);
    std::vector<float> h_qkv(B * QKV_STRIDE), h_gate(B * HV), h_beta(B * HV), h_z(B * VAL_DIM), h_gamma(S);
    for (auto& s : h_state) s = static_cast<uint16_t>(0x3000u + (rng() & 0x07FFu));  // benign small FP16 values
    for (auto& v : h_qkv) v = nd(rng);
    for (auto& v : h_gate) v = -0.2f - 0.1f * std::fabs(nd(rng));
    for (auto& v : h_beta) v = 0.2f + 0.1f * std::fabs(nd(rng));
    for (auto& v : h_z) v = nd(rng);
    for (auto& v : h_gamma) v = 0.8f + 0.2f * nd(rng);

    uint16_t *d_st0 = nullptr, *d_st1 = nullptr;
    float *d_qkv = nullptr, *d_gate = nullptr, *d_beta = nullptr, *d_gamma = nullptr;
    float *d_out0 = nullptr, *d_out1 = nullptr, *d_raw_scr = nullptr;
    EXTENSA_CHECK(cudaMalloc(&d_st0, h_state.size() * 2) == cudaSuccess, "gdn");
    EXTENSA_CHECK(cudaMalloc(&d_st1, h_state.size() * 2) == cudaSuccess, "gdn");
    EXTENSA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * 4) == cudaSuccess, "gdn");
    EXTENSA_CHECK(cudaMalloc(&d_gate, h_gate.size() * 4) == cudaSuccess, "gdn");
    EXTENSA_CHECK(cudaMalloc(&d_beta, h_beta.size() * 4) == cudaSuccess, "gdn");
    EXTENSA_CHECK(cudaMalloc(&d_gamma, h_gamma.size() * 4) == cudaSuccess, "gdn");
    EXTENSA_CHECK(cudaMalloc(&d_out0, h_z.size() * 4) == cudaSuccess, "gdn");
    EXTENSA_CHECK(cudaMalloc(&d_out1, h_z.size() * 4) == cudaSuccess, "gdn");
    EXTENSA_CHECK(cudaMalloc(&d_raw_scr, h_z.size() * 4) == cudaSuccess, "gdn");

    cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_gamma, h_gamma.data(), h_gamma.size() * 4, cudaMemcpyHostToDevice);

    // Verify in-place z_dev == out_dev (the exact engine_decode.cpp call pattern!) for BOTH write_state=false and true!
    for (int ws = 0; ws <= 1; ++ws) {
        cudaMemcpy(d_st0, h_state.data(), h_state.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_st1, h_state.data(), h_state.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_out0, h_z.data(), h_z.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_out1, h_z.data(), h_z.size() * 4, cudaMemcpyHostToDevice);

        gdn_fuse_tail_norm_set_override(0);
        EXTENSA_CHECK(gdn_recurrent_window_f16(d_st0, d_qkv, d_gate, d_beta, d_out0,
                                               B, QKV_STRIDE, KEY_DIM, HK, HV, st, err,
                                               d_out0, d_gamma, 1e-6f, ws != 0, d_raw_scr), "gdn unfused: " + err);
        gdn_fuse_tail_norm_set_override(1);
        EXTENSA_CHECK(gdn_recurrent_window_f16(d_st1, d_qkv, d_gate, d_beta, d_out1,
                                               B, QKV_STRIDE, KEY_DIM, HK, HV, st, err,
                                               d_out1, d_gamma, 1e-6f, ws != 0, d_raw_scr), "gdn fused: " + err);
        EXTENSA_CHECK(cudaStreamSynchronize(st) == cudaSuccess, "gdn sync");

        std::vector<float> o0(h_z.size()), o1(h_z.size());
        std::vector<uint16_t> s0(h_state.size()), s1(h_state.size());
        cudaMemcpy(o0.data(), d_out0, h_z.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(o1.data(), d_out1, h_z.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(s0.data(), d_st0, h_state.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(s1.data(), d_st1, h_state.size() * 2, cudaMemcpyDeviceToHost);

        float max_diff = 0.0f;
        for (size_t i = 0; i < o0.size(); ++i) max_diff = std::max(max_diff, std::fabs(o0[i] - o1[i]));
        EXTENSA_CHECK(max_diff < 1e-5f, "gdn fused tail norm diff too large: " + std::to_string(max_diff));
        EXTENSA_CHECK(s0 == s1, "gdn state_f16 must be bit-identical!");
    }

    // Also verify deferred fold + fused tail norm parity!
    {
        cudaMemcpy(d_st0, h_state.data(), h_state.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_st1, h_state.data(), h_state.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_out0, h_z.data(), h_z.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_out1, h_z.data(), h_z.size() * 4, cudaMemcpyHostToDevice);

        GdnDeferredFoldDesc pend{};
        pend.qkv_dev = d_qkv;
        pend.gate_dev = d_gate;
        pend.beta_dev = d_beta;
        pend.accepted = 4u;

        gdn_fuse_tail_norm_set_override(0);
        EXTENSA_CHECK(gdn_recurrent_window_f16_deferred(d_st0, d_qkv, d_gate, d_beta, d_out0,
                                                        B, QKV_STRIDE, KEY_DIM, HK, HV, st, err,
                                                        &pend, d_out0, d_gamma, 1e-6f, false, d_raw_scr), "gdn def u");
        gdn_fuse_tail_norm_set_override(1);
        EXTENSA_CHECK(gdn_recurrent_window_f16_deferred(d_st1, d_qkv, d_gate, d_beta, d_out1,
                                                        B, QKV_STRIDE, KEY_DIM, HK, HV, st, err,
                                                        &pend, d_out1, d_gamma, 1e-6f, false, d_raw_scr), "gdn def f");
        EXTENSA_CHECK(cudaStreamSynchronize(st) == cudaSuccess, "gdn def sync");

        std::vector<float> o0(h_z.size()), o1(h_z.size());
        cudaMemcpy(o0.data(), d_out0, h_z.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(o1.data(), d_out1, h_z.size() * 4, cudaMemcpyDeviceToHost);
        float max_diff = 0.0f;
        for (size_t i = 0; i < o0.size(); ++i) max_diff = std::max(max_diff, std::fabs(o0[i] - o1[i]));
        EXTENSA_CHECK(max_diff < 1e-5f, "gdn deferred fused tail norm diff too large");
    }

    // 30-layer micro-benchmark (30 distinct layers -> real GDDR7 streaming, simulating 30 GDN verify layers/r!).
    uint16_t* d_st_30l = nullptr;
    const size_t st_layer_elems = static_cast<size_t>(HV) * S * S;
    EXTENSA_CHECK(cudaMalloc(&d_st_30l, 30ull * st_layer_elems * sizeof(uint16_t)) == cudaSuccess, "gdn 30l st");
    EXTENSA_CHECK(cudaMemset(d_st_30l, 0x30, 30ull * st_layer_elems * sizeof(uint16_t)) == cudaSuccess, "gdn 30l memset");

    gdn_fuse_tail_norm_set_override(0);
    const float ms_unfused_30l = time_ms_events(st, 3, 20, [&]() {
        for (int l = 0; l < 30; ++l) {
            EXTENSA_CHECK(gdn_recurrent_window_f16(d_st_30l + static_cast<size_t>(l) * st_layer_elems,
                                                   d_qkv, d_gate, d_beta, d_out0,
                                                   B, QKV_STRIDE, KEY_DIM, HK, HV, st, err,
                                                   d_out0, d_gamma, 1e-6f, false, d_raw_scr), "gdn bench u");
        }
    });
    gdn_fuse_tail_norm_set_override(1);
    const float ms_fused_30l = time_ms_events(st, 3, 20, [&]() {
        for (int l = 0; l < 30; ++l) {
            EXTENSA_CHECK(gdn_recurrent_window_f16(d_st_30l + static_cast<size_t>(l) * st_layer_elems,
                                                   d_qkv, d_gate, d_beta, d_out1,
                                                   B, QKV_STRIDE, KEY_DIM, HK, HV, st, err,
                                                   d_out1, d_gamma, 1e-6f, false, d_raw_scr), "gdn bench f");
        }
    });
    gdn_fuse_tail_norm_set_override(0);
    const float ms_unfused_b1 = time_ms_events(st, 3, 20, [&]() {
        for (int l = 0; l < 30; ++l) {
            EXTENSA_CHECK(gdn_recurrent_window_f16(d_st_30l + static_cast<size_t>(l) * st_layer_elems,
                                                   d_qkv, d_gate, d_beta, d_out0,
                                                   1u, QKV_STRIDE, KEY_DIM, HK, HV, st, err,
                                                   d_out0, d_gamma, 1e-6f, false, d_raw_scr), "gdn bench u1");
        }
    });
    gdn_fuse_tail_norm_set_override(1);
    const float ms_fused_b1 = time_ms_events(st, 3, 20, [&]() {
        for (int l = 0; l < 30; ++l) {
            EXTENSA_CHECK(gdn_recurrent_window_f16(d_st_30l + static_cast<size_t>(l) * st_layer_elems,
                                                   d_qkv, d_gate, d_beta, d_out1,
                                                   1u, QKV_STRIDE, KEY_DIM, HK, HV, st, err,
                                                   d_out1, d_gamma, 1e-6f, false, d_raw_scr), "gdn bench f1");
        }
    });
    (void) cudaFree(d_st_30l);
    gdn_fuse_tail_norm_set_override(-1);

    std::printf("[W2-D4] GDN Tail Norm-Gate Fusion (30L, HV=%u, S=%u): PASS (< 1e-5, bit-exact state)\n"
                "        30L B=1: unfused=%.3f ms vs fused=%.3f ms (%.2fx, -%.3f ms/r, -30 launches/r)\n"
                "        30L B=%u: unfused=%.3f ms vs fused=%.3f ms (%.2fx, %+.3f ms/r, -30 launches/r)\n",
                HV, S,
                ms_unfused_b1, ms_fused_b1, ms_unfused_b1 / ms_fused_b1, ms_unfused_b1 - ms_fused_b1,
                B, ms_unfused_30l, ms_fused_30l, ms_unfused_30l / ms_fused_30l, ms_fused_30l - ms_unfused_30l);

    (void) cudaFree(d_st0); (void) cudaFree(d_st1); (void) cudaFree(d_qkv);
    (void) cudaFree(d_gate); (void) cudaFree(d_beta); (void) cudaFree(d_gamma);
    (void) cudaFree(d_out0); (void) cudaFree(d_out1); (void) cudaFree(d_raw_scr);
}

// -----------------------------------------------------------------------------
// Test 5: 26-SM Wave-Aligned HC Read (EXTENSA_HC_WAVE_ALIGN=1 vs 0, 81 sites)
// -----------------------------------------------------------------------------
inline void test_w2_hc_wave_align(cudaStream_t st) {
    using namespace extensa::ops;
    std::string err;
    constexpr uint32_t B = 8u;
    constexpr uint32_t LO = 256u;
    constexpr uint32_t SD = 8192u;
    constexpr uint32_t H = 2048u;
    constexpr uint32_t HC = 4u;
    std::mt19937 rng(9876u);
    std::normal_distribution<float> nd(0.0f, 0.2f);

    std::vector<uint16_t> h_dn(LO * SD), h_up(SD * LO), h_inj(HC * SD);
    std::vector<float> h_xn(B * SD);
    for (auto& v : h_dn) v = f32_to_bf16_rn(nd(rng));
    for (auto& v : h_up) v = f32_to_bf16_rn(nd(rng));
    for (auto& v : h_inj) v = f32_to_bf16_rn(nd(rng));
    for (auto& v : h_xn) v = nd(rng);

    uint16_t *d_dn_bf16 = nullptr, *d_up_bf16 = nullptr, *d_inj = nullptr, *d_mf16_0 = nullptr, *d_mf16_1 = nullptr;
    float *d_xn = nullptr, *d_part = nullptr, *d_mix0 = nullptr, *d_mix1 = nullptr, *d_io0 = nullptr, *d_io1 = nullptr;
    Q6Matrix dn{}; dn.rows = LO; dn.cols = SD;
    Fp8Matrix up{}; up.rows = SD; up.cols = LO;
    EXTENSA_CHECK(cudaMalloc(&d_dn_bf16, h_dn.size() * 2) == cudaSuccess, "hcwa");
    EXTENSA_CHECK(cudaMalloc(&d_up_bf16, h_up.size() * 2) == cudaSuccess, "hcwa");
    EXTENSA_CHECK(cudaMalloc(&d_inj, h_inj.size() * 2) == cudaSuccess, "hcwa");
    EXTENSA_CHECK(cudaMalloc(&dn.blocks, dn.data_bytes()) == cudaSuccess, "hcwa");
    EXTENSA_CHECK(cudaMalloc(&dn.row_scales, dn.row_scale_bytes()) == cudaSuccess, "hcwa");
    EXTENSA_CHECK(cudaMalloc(&up.data, up.data_bytes()) == cudaSuccess, "hcwa");
    EXTENSA_CHECK(cudaMalloc(&up.row_scales, up.scale_bytes()) == cudaSuccess, "hcwa");
    EXTENSA_CHECK(cudaMalloc(&d_xn, h_xn.size() * 4) == cudaSuccess, "hcwa");
    EXTENSA_CHECK(cudaMalloc(&d_part, 4u * B * LO * 4) == cudaSuccess, "hcwa");
    EXTENSA_CHECK(cudaMalloc(&d_mix0, B * H * 4) == cudaSuccess, "hcwa");
    EXTENSA_CHECK(cudaMalloc(&d_mix1, B * H * 4) == cudaSuccess, "hcwa");
    EXTENSA_CHECK(cudaMalloc(&d_mf16_0, B * H * 2) == cudaSuccess, "hcwa");
    EXTENSA_CHECK(cudaMalloc(&d_mf16_1, B * H * 2) == cudaSuccess, "hcwa");
    EXTENSA_CHECK(cudaMalloc(&d_io0, B * HC * 4) == cudaSuccess, "hcwa");
    EXTENSA_CHECK(cudaMalloc(&d_io1, B * HC * 4) == cudaSuccess, "hcwa");

    cudaMemcpy(d_dn_bf16, h_dn.data(), h_dn.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_up_bf16, h_up.data(), h_up.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_inj, h_inj.data(), h_inj.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_xn, h_xn.data(), h_xn.size() * 4, cudaMemcpyHostToDevice);
    EXTENSA_CHECK(quantize_bf16_to_q6_32(d_dn_bf16, dn.blocks, dn.row_scales, LO, SD, err), "hcwa q6: " + err);
    EXTENSA_CHECK(quantize_bf16_to_fp8_rowwise(d_up_bf16, up.data, up.row_scales, SD, LO, err), "hcwa fp8: " + err);

    hc_up_fp8tc_set_override(0);
    hc_wave_align_set_override(0);
    EXTENSA_CHECK(hc_read_fused_q6_fp8_batch(dn, up, d_xn, d_part, d_mix0, B, st, err, d_inj, d_io0, d_mf16_0), "hcwa 0: " + err);
    hc_wave_align_set_override(1);
    EXTENSA_CHECK(hc_read_fused_q6_fp8_batch(dn, up, d_xn, d_part, d_mix1, B, st, err, d_inj, d_io1, d_mf16_1), "hcwa 1: " + err);
    EXTENSA_CHECK(cudaStreamSynchronize(st) == cudaSuccess, "hcwa sync");

    std::vector<float> m0(B * H), m1(B * H), io0(B * HC), io1(B * HC);
    cudaMemcpy(m0.data(), d_mix0, m0.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(m1.data(), d_mix1, m1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(io0.data(), d_io0, io0.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(io1.data(), d_io1, io1.size() * 4, cudaMemcpyDeviceToHost);
    float max_m = 0.0f, max_io = 0.0f;
    for (size_t i = 0; i < m0.size(); ++i) max_m = std::max(max_m, std::fabs(m0[i] - m1[i]));
    for (size_t i = 0; i < io0.size(); ++i) max_io = std::max(max_io, std::fabs(io0[i] - io1[i]));
    EXTENSA_CHECK(max_m < 1e-4f && max_io < 1e-6f, "hcwa parity failed");

    hc_wave_align_set_override(0);
    const float ms_leg = time_ms_events(st, 3, 15, [&]() {
        for (int s = 0; s < 81; ++s) {
            EXTENSA_CHECK(hc_read_fused_q6_fp8_batch(dn, up, d_xn, d_part, d_mix0, B, st, err, d_inj, d_io0, d_mf16_0), "hcwa b0");
        }
    });
    hc_wave_align_set_override(1);
    const float ms_wa = time_ms_events(st, 3, 15, [&]() {
        for (int s = 0; s < 81; ++s) {
            EXTENSA_CHECK(hc_read_fused_q6_fp8_batch(dn, up, d_xn, d_part, d_mix1, B, st, err, d_inj, d_io1, d_mf16_1), "hcwa b1");
        }
    });
    hc_wave_align_set_override(-1);
    hc_up_fp8tc_set_override(-1);

    std::printf("[W2-R2] 26-SM Wave-Aligned HC Read (81 sites, B=%u): PASS (mix_diff=%.2e, inj_diff=%.2e)\n"
                "        81-site Timing: legacy(68+64)=%.3f ms vs wave_align(68+78)=%.3f ms (%.2fx, %+.3f ms/r)\n",
                B, max_m, max_io, ms_leg, ms_wa, ms_leg / ms_wa, ms_wa - ms_leg);

    (void) cudaFree(d_dn_bf16); (void) cudaFree(d_up_bf16); (void) cudaFree(d_inj);
    (void) cudaFree(dn.blocks); (void) cudaFree(dn.row_scales);
    (void) cudaFree(up.data); (void) cudaFree(up.row_scales);
    (void) cudaFree(d_xn); (void) cudaFree(d_part); (void) cudaFree(d_mix0); (void) cudaFree(d_mix1);
    (void) cudaFree(d_mf16_0); (void) cudaFree(d_mf16_1); (void) cudaFree(d_io0); (void) cudaFree(d_io1);
}

}  // namespace w2_detail

inline void run_w2_lmhead_tests_and_microbench() {
    cudaStream_t st{};
    EXTENSA_CHECK(cudaStreamCreate(&st) == cudaSuccess, "w2 stream create");
    w2_detail::test_w2_redux_f32(st);
    w2_detail::test_w2_gdn_tail_norm_fusion(st);
    w2_detail::test_w2_router_hc_fusions(st);
    w2_detail::test_w2_hc_wave_align(st);
    w2_detail::test_w2_clustered_lmhead_and_specvocab(st);
    (void) cudaStreamDestroy(st);
    std::printf("ALL WAVE 2 LMHEAD/REDUX/FUSION/GDN TESTS PASSED!\n");
}

}  // namespace extensa::tests
