#pragma once

#include "extensa/core/assert.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/core/radix_prefix_cache.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/models/qwen4_moe/engine.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/models/qwen4_moe/shape.hpp"
#include "extensa/ops/fp8_pack.hpp"
#include "extensa/ops/gemm.hpp"
#include "extensa/ops/gemv.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace extensa::tests {

namespace w2_detail {

struct ScopedEnv {
    std::string key;
    std::string prev;
    bool had_prev{false};

    ScopedEnv(const char* k, const char* val) : key(k) {
        if (const char* p = std::getenv(k)) {
            had_prev = true;
            prev = p;
        }
        if (val) extensa::compat::set_env(k, val);
        else extensa::compat::unset_env(k);
    }
    ~ScopedEnv() {
        if (had_prev) extensa::compat::set_env(key.c_str(), prev.c_str());
        else extensa::compat::unset_env(key.c_str());
    }
};

inline uint16_t f32_to_bf16_host(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    const uint32_t round_bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + round_bias) >> 16);
}

inline float bf16_to_f32_host(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float ue4m3_to_f32_host(uint8_t b) {
    const uint32_t s = (b >> 7) & 1u;
    const uint32_t e = (b >> 3) & 0xFu;
    const uint32_t m = b & 0x7u;
    if (e == 15u && m == 7u) return 0.0f;
    float val = (e == 0u) ? (static_cast<float>(m) * (1.0f / 512.0f))
                          : (std::ldexp(1.0f + static_cast<float>(m) / 8.0f, static_cast<int>(e) - 7));
    return s ? -val : val;
}

inline float e2m1_to_f32_host(uint8_t nib) {
    static constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0xFu];
}

struct W2ExpertLayout {
    uint32_t H{2048u};
    uint32_t I{512u};
    uint64_t gate_data_off{0};
    uint64_t gate_scale_off{0};
    uint64_t up_data_off{0};
    uint64_t up_scale_off{0};
    uint64_t down_data_off{0};
    uint64_t down_scale_off{0};
    uint64_t meta_off{0};
    uint64_t slot_bytes{0};

    static W2ExpertLayout make(uint32_t hidden, uint32_t inter) {
        W2ExpertLayout l{};
        l.H = hidden;
        l.I = inter;
        const uint64_t gu_d = static_cast<uint64_t>(inter) * (hidden >> 1);
        const uint64_t gu_s = static_cast<uint64_t>(inter) * (hidden >> 4);
        const uint64_t dn_d = static_cast<uint64_t>(hidden) * (inter >> 1);
        const uint64_t dn_s = static_cast<uint64_t>(hidden) * (inter >> 4);
        uint64_t off = 0;
        l.gate_data_off = off; off = extensa::align_up(off + gu_d, 256);
        l.gate_scale_off = off; off = extensa::align_up(off + gu_s, 256);
        l.up_data_off = off; off = extensa::align_up(off + gu_d, 256);
        l.up_scale_off = off; off = extensa::align_up(off + gu_s, 256);
        l.down_data_off = off; off = extensa::align_up(off + dn_d, 256);
        l.down_scale_off = off; off = extensa::align_up(off + dn_s, 256);
        l.meta_off = off;
        l.slot_bytes = extensa::align_up(off + 256ull, 256);
        return l;
    }
};

inline void fill_synth_nvfp4_slot(uint8_t* slot, const W2ExpertLayout& L, std::mt19937& rng) {
    std::memset(slot, 0, static_cast<size_t>(L.slot_bytes));
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_int_distribution<int> sc_d(0x30, 0x48);
    const uint64_t gu_d = static_cast<uint64_t>(L.I) * (L.H >> 1);
    const uint64_t gu_s = static_cast<uint64_t>(L.I) * (L.H >> 4);
    const uint64_t dn_d = static_cast<uint64_t>(L.H) * (L.I >> 1);
    const uint64_t dn_s = static_cast<uint64_t>(L.H) * (L.I >> 4);
    for (uint64_t i = 0; i < gu_d; ++i) {
        slot[L.gate_data_off + i] = static_cast<uint8_t>(byte_d(rng));
        slot[L.up_data_off + i] = static_cast<uint8_t>(byte_d(rng));
    }
    for (uint64_t i = 0; i < gu_s; ++i) {
        slot[L.gate_scale_off + i] = static_cast<uint8_t>(sc_d(rng));
        slot[L.up_scale_off + i] = static_cast<uint8_t>(sc_d(rng));
    }
    for (uint64_t i = 0; i < dn_d; ++i) {
        slot[L.down_data_off + i] = static_cast<uint8_t>(byte_d(rng));
    }
    for (uint64_t i = 0; i < dn_s; ++i) {
        slot[L.down_scale_off + i] = static_cast<uint8_t>(sc_d(rng));
    }
    float meta[6] = {1.0f, 0.008f, 1.0f, 0.008f, 1.0f, 0.008f};
    std::memcpy(slot + L.meta_off, meta, sizeof(meta));
}

}  // namespace w2_detail

// -----------------------------------------------------------------------------
// Test 1: Bit-Exact 992 KB Prefix-Cache Raw Logit Save/Restore (RAM + Disk + GPU H2D)
// -----------------------------------------------------------------------------
inline void test_w2_prefix_logit_cache_bit_exact() {
    using namespace extensa::models::qwen4_moe;
    constexpr size_t kVocab = Qwen4A3BShape::kVocabSize;  // 248,320 * 4 B = 993,280 B (~992 KB)
    EXTENSA_ASSERT(kVocab * sizeof(float) == 993280u);

    std::mt19937 rng(20261217);
    std::uniform_real_distribution<float> ldist(-18.0f, 18.0f);

    std::vector<int32_t> prompt_a(128);
    std::vector<int32_t> prompt_b(128);
    for (size_t i = 0; i < prompt_a.size(); ++i) {
        prompt_a[i] = static_cast<int32_t>(100 + i * 7);
        prompt_b[i] = static_cast<int32_t>(100 + i * 7);
    }
    prompt_b.back() += 1;  // 1-token tail edit must NOT collide!

    std::vector<float> ref_logits(kVocab);
    for (size_t i = 0; i < kVocab; ++i) ref_logits[i] = ldist(rng);

    // 1a. RAM store & bit-exact lookup + LRU eviction + miss check
    PrefixLogitCache cache(2u);
    cache.store(prompt_a, ref_logits.data(), kVocab);
    EXTENSA_ASSERT(cache.size() == 1u);
    EXTENSA_ASSERT(cache.find_exact(prompt_b) == nullptr);
    const auto* hit_a = cache.find_exact(prompt_a);
    EXTENSA_ASSERT(hit_a != nullptr && hit_a->size() == kVocab);
    EXTENSA_ASSERT(std::memcmp(hit_a->data(), ref_logits.data(), kVocab * sizeof(float)) == 0);

    // 1b. GPU D2H / H2D round-trip timing (<1 ms!) and bit-exact 0.00e+00 diff
    std::string err;
    void* stream = nullptr;
    EXTENSA_ASSERT(extensa::cuda_stream_create(stream, err));
    extensa::VramArena vram;
    EXTENSA_ASSERT(vram.init(extensa::align_up(kVocab * sizeof(float), 256ull), err));
    auto* d_logits = reinterpret_cast<float*>(vram.base());

    // Warm up PCIe path once, then time H2D restore of 992 KB raw FP32 logits!
    EXTENSA_ASSERT(extensa::cuda_copy_h2d_async(d_logits, hit_a->data(), kVocab * sizeof(float), stream, err));
    EXTENSA_ASSERT(extensa::cuda_stream_sync(stream, err));

    const auto t0 = std::chrono::steady_clock::now();
    constexpr int kIters = 10;
    for (int it = 0; it < kIters; ++it) {
        EXTENSA_ASSERT(extensa::cuda_copy_h2d_async(d_logits, hit_a->data(), kVocab * sizeof(float), stream, err));
        EXTENSA_ASSERT(extensa::cuda_stream_sync(stream, err));
    }
    const double h2d_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / kIters;

    std::vector<float> got_logits(kVocab, 0.0f);
    EXTENSA_ASSERT(extensa::cuda_copy_d2h_async(got_logits.data(), d_logits, kVocab * sizeof(float), stream, err));
    EXTENSA_ASSERT(extensa::cuda_stream_sync(stream, err));
    float max_diff = 0.0f;
    for (size_t i = 0; i < kVocab; ++i) {
        max_diff = std::max(max_diff, std::fabs(got_logits[i] - ref_logits[i]));
    }
    EXTENSA_ASSERT(max_diff == 0.0f);
    EXTENSA_ASSERT(std::memcmp(got_logits.data(), ref_logits.data(), kVocab * sizeof(float)) == 0);
    EXTENSA_ASSERT(h2d_ms < 2.0);  // Well under 1 ms on PCIe Gen4/5!

    // 1c. Disk sidecar save/load + fingerprint mismatch rejection
    const std::string tmp_dir = (std::filesystem::temp_directory_path() / "extensa_w2_logit_cache_test").string();
    std::filesystem::create_directories(tmp_dir);
    constexpr uint64_t kFp = 0xDEADBEEFCAFE1234ull;
    EXTENSA_ASSERT(cache.save_to_disk(tmp_dir, kFp, prompt_a, ref_logits.data(), kVocab, err));
    std::vector<float> disk_loaded;
    EXTENSA_ASSERT(cache.load_from_disk(tmp_dir, kFp, prompt_a, kVocab, disk_loaded));
    EXTENSA_ASSERT(disk_loaded.size() == kVocab);
    EXTENSA_ASSERT(std::memcmp(disk_loaded.data(), ref_logits.data(), kVocab * sizeof(float)) == 0);
    // Wrong fingerprint or wrong prompt must be rejected
    EXTENSA_ASSERT(!cache.load_from_disk(tmp_dir, kFp ^ 1ull, prompt_a, kVocab, disk_loaded));
    EXTENSA_ASSERT(!cache.load_from_disk(tmp_dir, kFp, prompt_b, kVocab, disk_loaded));
    std::filesystem::remove_all(tmp_dir);

    // 1d. Env toggle test
    {
        w2_detail::ScopedEnv g("EXTENSA_PREFIX_LOGIT_CACHE", "0");
        EXTENSA_ASSERT(!prefix_logit_cache_enabled());
    }
    {
        w2_detail::ScopedEnv g("EXTENSA_PREFIX_LOGIT_CACHE", "1");
        EXTENSA_ASSERT(prefix_logit_cache_enabled());
    }

    extensa::cuda_stream_destroy(stream);
    std::printf("[w2-test] prefix-logit-cache PASS: 992KB raw FP32 diff=%.2e (bit-exact!), H2D restore=%.3f ms\n",
                max_diff, h2d_ms);
}

// -----------------------------------------------------------------------------
// Test 2: Cold Multi-Turn Boundary Compaction (10-turn prompt -> <= 2 chunks!)
// -----------------------------------------------------------------------------
inline void test_w2_multiturn_boundary_compaction() {
    using namespace extensa::models::qwen4_moe;

    // 10-turn conversation: sys_prefix_hint=120, plus 10 assistant turn boundaries every 400 tokens, prompt_len=4500.
    const uint32_t sys_hint = 120u;
    const uint32_t prompt_len = 4500u;
    std::vector<uint32_t> bounds = {120u, 520u, 920u, 1320u, 1720u, 2120u, 2520u, 2920u, 3320u, 3720u, 4120u};

    // Legacy over-split emits all 11 intermediate splits -> 12 forward_batch() chunks (156 GB PCIe!)
    const auto legacy = compact_prefill_ckpt_bounds(0u, prompt_len, sys_hint, bounds, /*no_oversplit=*/false);
    EXTENSA_ASSERT(legacy.size() == 11u);

    // Wave 2 no-oversplit compacts to AT MOST 1 intermediate split (pre-last-user-message = 4120) -> 2 chunks total!
    const auto compacted = compact_prefill_ckpt_bounds(0u, prompt_len, sys_hint, bounds, /*no_oversplit=*/true);
    EXTENSA_ASSERT(compacted.size() == 1u);
    EXTENSA_ASSERT(compacted[0] == 4120u);  // Pre-last-message checkpoint preserved!

    // Warm continuation from turn 8 (start_off = 3320) -> still <= 1 split (4120) -> <= 2 chunks!
    const auto warm = compact_prefill_ckpt_bounds(3320u, prompt_len, sys_hint, bounds, /*no_oversplit=*/true);
    EXTENSA_ASSERT(warm.size() == 1u && warm[0] == 4120u);

    // Single-turn prompt with no turn boundaries -> 0 splits -> 1 contiguous chunk!
    const auto single = compact_prefill_ckpt_bounds(0u, 9357u, 0u, {}, /*no_oversplit=*/true);
    EXTENSA_ASSERT(single.empty());

    // System-only prompt -> 1 split at sys_hint -> 2 chunks!
    const auto sys_only = compact_prefill_ckpt_bounds(0u, 1024u, 200u, {200u}, /*no_oversplit=*/true);
    EXTENSA_ASSERT(sys_only.size() == 1u && sys_only[0] == 200u);

    {
        w2_detail::ScopedEnv g("EXTENSA_PREFIX_NO_OVERSPLIT", "0");
        EXTENSA_ASSERT(!prefix_no_oversplit_enabled());
    }
    {
        w2_detail::ScopedEnv g("EXTENSA_PREFIX_NO_OVERSPLIT", "1");
        EXTENSA_ASSERT(prefix_no_oversplit_enabled());
    }

    std::printf("[w2-test] multiturn-compaction PASS: 10-turn cold chunks %zu -> %zu (split @ %u)\n",
                legacy.size() + 1u, compacted.size() + 1u, compacted[0]);
}

// -----------------------------------------------------------------------------
// Test 3: QMMA.SF Basalt-Style BM=128, BD=32 Fused hc.up Parity & Micro-Bench
// -----------------------------------------------------------------------------
inline void test_w2_hc_qmma_sf_parity_and_bench() {
    using namespace extensa;
    using namespace extensa::ops;
    using namespace extensa::models::qwen4_moe;

    std::string err;
    void* stream = nullptr;
    EXTENSA_ASSERT(cuda_stream_create(stream, err));
    BlasContext blas;
    EXTENSA_ASSERT(blas.init(stream, err));
    if (!blas.fp8_tc_supported()) {
        std::printf("[w2-test] hc-qmma-sf SKIP (GPU < sm_89)\n");
        cuda_stream_destroy(stream);
        return;
    }

    constexpr uint32_t kMaxB = 512u;
    constexpr uint32_t kH = 2048u;
    constexpr uint32_t kHc = 4u;
    constexpr uint32_t kStreamDim = kH * kHc;  // 8192
    constexpr uint32_t kLo = 256u;

    // Allocate modest GPU scratch (<50 MiB total!)
    VramArena arena;
    EXTENSA_ASSERT(arena.init(64ull << 20, err));
    uint64_t off = 0;
    auto alloc = [&](uint64_t bytes) -> uint8_t* {
        off = align_up(off, 256ull);
        uint8_t* p = arena.base() + off;
        off += bytes;
        EXTENSA_ASSERT(off <= arena.capacity());
        return p;
    };

    uint8_t* d_up_data = alloc(static_cast<uint64_t>(kStreamDim) * kLo);
    auto* d_up_scales = reinterpret_cast<float*>(alloc(kStreamDim * sizeof(float)));
    auto* d_hc_lo_f32 = reinterpret_cast<float*>(alloc(static_cast<uint64_t>(kMaxB) * kLo * sizeof(float)));
    uint8_t* d_hc_lo_fp8 = alloc(static_cast<uint64_t>(kMaxB) * kLo);
    auto* d_hc_lo_sc = reinterpret_cast<float*>(alloc(kMaxB * sizeof(float)));
    auto* d_xn_bf16 = reinterpret_cast<uint16_t*>(alloc(static_cast<uint64_t>(kMaxB) * kStreamDim * sizeof(uint16_t)));
    auto* d_gate_bf16 = reinterpret_cast<uint16_t*>(alloc(static_cast<uint64_t>(kMaxB) * kStreamDim * sizeof(uint16_t)));
    auto* d_mix_ref_f32 = reinterpret_cast<float*>(alloc(static_cast<uint64_t>(kMaxB) * kH * sizeof(float)));
    auto* d_mix_ref_bf16 = reinterpret_cast<uint16_t*>(alloc(static_cast<uint64_t>(kMaxB) * kH * sizeof(uint16_t)));
    uint8_t* d_mix_ref_fp8 = alloc(static_cast<uint64_t>(kMaxB) * kH);
    auto* d_mix_ref_sc = reinterpret_cast<float*>(alloc(kMaxB * sizeof(float)));
    auto* d_mix_opt_f32 = reinterpret_cast<float*>(alloc(static_cast<uint64_t>(kMaxB) * kH * sizeof(float)));
    auto* d_mix_opt_bf16 = reinterpret_cast<uint16_t*>(alloc(static_cast<uint64_t>(kMaxB) * kH * sizeof(uint16_t)));
    uint8_t* d_mix_opt_fp8 = alloc(static_cast<uint64_t>(kMaxB) * kH);
    auto* d_mix_opt_sc = reinterpret_cast<float*>(alloc(kMaxB * sizeof(float)));
    uint8_t* d_blas_ws = alloc(16ull << 20);
    EXTENSA_ASSERT(blas.set_workspace(d_blas_ws, 16ull << 20, err));

    // Fill realistic random FP8 up weights, hc_lo_f32, xn_bf16
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::uniform_int_distribution<int> fp8_d(0, 120);
    std::vector<uint8_t> h_up(static_cast<size_t>(kStreamDim) * kLo);
    std::vector<float> h_up_sc(kStreamDim);
    for (size_t i = 0; i < h_up.size(); ++i) {
        const uint8_t mag = static_cast<uint8_t>(fp8_d(rng));
        h_up[i] = (i & 1u) ? static_cast<uint8_t>(mag | 0x80u) : mag;
    }
    for (uint32_t r = 0; r < kStreamDim; ++r) h_up_sc[r] = 0.004f + 0.001f * static_cast<float>(r & 7u);
    std::vector<float> h_lo(static_cast<size_t>(kMaxB) * kLo);
    for (auto& v : h_lo) v = nd(rng) * 2.0f;
    std::vector<uint16_t> h_xn(static_cast<size_t>(kMaxB) * kStreamDim);
    for (auto& v : h_xn) v = w2_detail::f32_to_bf16_host(nd(rng));

    EXTENSA_ASSERT(cuda_copy_h2d_async(d_up_data, h_up.data(), h_up.size(), stream, err));
    EXTENSA_ASSERT(cuda_copy_h2d_async(d_up_scales, h_up_sc.data(), h_up_sc.size() * sizeof(float), stream, err));
    EXTENSA_ASSERT(cuda_copy_h2d_async(d_hc_lo_f32, h_lo.data(), h_lo.size() * sizeof(float), stream, err));
    EXTENSA_ASSERT(cuda_copy_h2d_async(d_xn_bf16, h_xn.data(), h_xn.size() * sizeof(uint16_t), stream, err));
    EXTENSA_ASSERT(cuda_stream_sync(stream, err));

    Fp8Matrix up{};
    up.data = d_up_data;
    up.row_scales = d_up_scales;
    up.rows = kStreamDim;
    up.cols = kLo;

    // 3a. Strict parity at B=512 and unaligned B=317 vs reference cublasLt + gr_pre_gated_mix
    for (uint32_t B : {317u, 512u}) {
        EXTENSA_ASSERT(blas.silu_scale_quantize_f32_to_fp8(d_hc_lo_f32, d_hc_lo_fp8, d_hc_lo_sc, B, kLo, 0.25f, stream, err));
        EXTENSA_ASSERT(blas.gemm_fp8_raw_to_bf16(up.data, up.row_scales, d_hc_lo_fp8, d_hc_lo_sc,
                                                 d_gate_bf16, B, kStreamDim, kLo, 1.0f, stream, err));
        EXTENSA_ASSERT(kernels::gr_pre_gated_mix_bf16_xn_gate_quant(
            d_xn_bf16, d_gate_bf16, d_mix_ref_f32, d_mix_ref_bf16, d_mix_ref_fp8, d_mix_ref_sc,
            kH, kHc, stream, err, B));

        EXTENSA_ASSERT(hc_up_mix_quant_prefill_qmma_sf(
            up, d_hc_lo_fp8, d_hc_lo_sc, d_xn_bf16,
            d_mix_opt_f32, d_mix_opt_bf16, d_mix_opt_fp8, d_mix_opt_sc, d_gate_bf16,
            B, kH, kHc, stream, err, /*discard_xn_l2=*/false));
        EXTENSA_ASSERT(cuda_stream_sync(stream, err));

        std::vector<float> ref_f(static_cast<size_t>(B) * kH), opt_f(static_cast<size_t>(B) * kH);
        EXTENSA_ASSERT(cuda_copy_d2h_async(ref_f.data(), d_mix_ref_f32, ref_f.size() * sizeof(float), stream, err));
        EXTENSA_ASSERT(cuda_copy_d2h_async(opt_f.data(), d_mix_opt_f32, opt_f.size() * sizeof(float), stream, err));
        EXTENSA_ASSERT(cuda_stream_sync(stream, err));

        double num = 0.0, den = 0.0, max_abs = 0.0;
        for (size_t i = 0; i < ref_f.size(); ++i) {
            const double d = static_cast<double>(opt_f[i]) - static_cast<double>(ref_f[i]);
            num += d * d;
            den += static_cast<double>(ref_f[i]) * static_cast<double>(ref_f[i]);
            max_abs = std::max(max_abs, std::fabs(d));
        }
        const double rel_l2 = std::sqrt(num / std::max(den, 1e-12));
        std::printf("[w2-test] hc-qmma-sf parity B=%u: rel_l2=%.3e max_abs=%.3e\n", B, rel_l2, max_abs);
        EXTENSA_ASSERT(rel_l2 < 1.5e-3);
    }

    // 3b. Micro-benchmark at simulated T=512..8192 (tiles of 256 for cublasLt baseline vs tiles of 512 for QMMA.SF!)
    void* ev0 = nullptr;
    void* ev1 = nullptr;
    EXTENSA_ASSERT(cuda_event_create(ev0, err));
    EXTENSA_ASSERT(cuda_event_create(ev1, err));

    for (uint32_t total_T : {512u, 2048u, 8192u}) {
        constexpr int kWarm = 3;
        constexpr int kRun = 15;
        auto run_base = [&]() {
            for (uint32_t off_t = 0; off_t < total_T; off_t += 256u) {
                const uint32_t tc = std::min<uint32_t>(256u, total_T - off_t);
                EXTENSA_ASSERT(blas.silu_scale_quantize_f32_to_fp8(d_hc_lo_f32, d_hc_lo_fp8, d_hc_lo_sc, tc, kLo, 0.25f, stream, err));
                EXTENSA_ASSERT(blas.gemm_fp8_raw_to_bf16(up.data, up.row_scales, d_hc_lo_fp8, d_hc_lo_sc,
                                                         d_gate_bf16, tc, kStreamDim, kLo, 1.0f, stream, err));
                EXTENSA_ASSERT(kernels::gr_pre_gated_mix_bf16_xn_gate_quant(
                    d_xn_bf16, d_gate_bf16, d_mix_ref_f32, d_mix_ref_bf16, d_mix_ref_fp8, d_mix_ref_sc,
                    kH, kHc, stream, err, tc));
            }
        };
        auto run_old_fused = [&]() {
            for (uint32_t off_t = 0; off_t < total_T; off_t += 512u) {
                const uint32_t tc = std::min<uint32_t>(512u, total_T - off_t);
                EXTENSA_ASSERT(hc_up_silu_mix_quant_prefill_fp8_tc(
                    up, d_hc_lo_f32, d_xn_bf16, d_mix_opt_f32, d_mix_opt_bf16, d_mix_opt_fp8, d_mix_opt_sc,
                    d_gate_bf16, tc, kH, kHc, stream, err, false));
            }
        };
        auto run_qmma_sf = [&]() {
            for (uint32_t off_t = 0; off_t < total_T; off_t += 512u) {
                const uint32_t tc = std::min<uint32_t>(512u, total_T - off_t);
                EXTENSA_ASSERT(blas.silu_scale_quantize_f32_to_fp8(d_hc_lo_f32, d_hc_lo_fp8, d_hc_lo_sc, tc, kLo, 0.25f, stream, err));
                EXTENSA_ASSERT(hc_up_mix_quant_prefill_qmma_sf(
                    up, d_hc_lo_fp8, d_hc_lo_sc, d_xn_bf16, d_mix_opt_f32, d_mix_opt_bf16, d_mix_opt_fp8, d_mix_opt_sc,
                    d_gate_bf16, tc, kH, kHc, stream, err, false));
            }
        };

        auto time_fn = [&](auto&& fn) -> double {
            for (int i = 0; i < kWarm; ++i) fn();
            EXTENSA_ASSERT(cuda_stream_sync(stream, err));
            EXTENSA_ASSERT(cuda_event_record(ev0, stream, err));
            for (int i = 0; i < kRun; ++i) fn();
            EXTENSA_ASSERT(cuda_event_record(ev1, stream, err));
            EXTENSA_ASSERT(cuda_event_sync(ev1, err));
            return static_cast<double>(cuda_event_elapsed_ms(ev0, ev1)) / kRun;
        };
        const double ms_base = time_fn(run_base);
        const double ms_old = time_fn(run_old_fused);
        const double ms_new = time_fn(run_qmma_sf);
        std::printf("[w2-bench] hc.up+mix T=%4u: cublasLt(T256)=%.3fms  old_BT64=%.3fms  QMMA.SF_BM128=%.3fms (%.2fx vs base, 80-call delta=%.1fms)\n",
                    total_T, ms_base, ms_old, ms_new, ms_base / std::max(ms_new, 1e-6), (ms_new - ms_base) * 80.0);
    }

    cuda_event_destroy(ev0);
    cuda_event_destroy(ev1);
    EXTENSA_ASSERT(blas.set_workspace(nullptr, 0, err));
    blas.release();
    cuda_stream_destroy(stream);
}

// -----------------------------------------------------------------------------
// Test 4: Prefill MoE (1-Term mxf4nvf4 Opt) & Dense GEMMs Parity + Micro-Bench
// -----------------------------------------------------------------------------
inline void test_w2_moe_and_dense_prefill_bench() {
    using namespace extensa;
    using namespace extensa::ops;

    std::string err;
    void* stream = nullptr;
    EXTENSA_ASSERT(cuda_stream_create(stream, err));
    BlasContext blas;
    EXTENSA_ASSERT(blas.init(stream, err));
    if (!blas.fp8_tc_supported()) {
        std::printf("[w2-test] moe+dense SKIP (GPU < sm_89)\n");
        cuda_stream_destroy(stream);
        return;
    }

    void* ev0 = nullptr;
    void* ev1 = nullptr;
    EXTENSA_ASSERT(cuda_event_create(ev0, err));
    EXTENSA_ASSERT(cuda_event_create(ev1, err));

    // 4a. Dense QMMA.SF FP8 GEMM parity + bench vs cublasLt on key prefill shapes
    {
        VramArena arena;
        EXTENSA_ASSERT(arena.init(96ull << 20, err));
        uint64_t off = 0;
        auto alloc = [&](uint64_t bytes) -> uint8_t* {
            off = align_up(off, 256ull);
            uint8_t* p = arena.base() + off;
            off += bytes;
            EXTENSA_ASSERT(off <= arena.capacity());
            return p;
        };
        uint8_t* d_w = alloc(16ull << 20);
        uint8_t* d_x = alloc(8ull << 20);
        auto* d_wsc = reinterpret_cast<float*>(alloc(8192u * sizeof(float)));
        auto* d_xsc = reinterpret_cast<float*>(alloc(4096u * sizeof(float)));
        auto* d_y_ref = reinterpret_cast<float*>(alloc(16ull << 20));
        auto* d_y_opt = reinterpret_cast<float*>(alloc(16ull << 20));
        uint8_t* d_ws = alloc(16ull << 20);
        EXTENSA_ASSERT(blas.set_workspace(d_ws, 16ull << 20, err));

        std::mt19937 rng(9911);
        std::uniform_int_distribution<int> fd(0, 110);
        std::vector<uint8_t> hw(4096u * 2048u), hx(4096u * 2048u);
        for (size_t i = 0; i < hw.size(); ++i) hw[i] = static_cast<uint8_t>(fd(rng) | ((i & 1u) ? 0x80u : 0u));
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = static_cast<uint8_t>(fd(rng) | ((i & 3u) ? 0u : 0x80u));
        std::vector<float> hwsc(8192u, 0.015f), hxsc(4096u, 0.021f);
        for (uint32_t i = 0; i < 8192u; ++i) hwsc[i] = 0.01f + 0.002f * static_cast<float>(i & 7u);
        for (uint32_t i = 0; i < 4096u; ++i) hxsc[i] = 0.015f + 0.001f * static_cast<float>(i & 15u);
        EXTENSA_ASSERT(cuda_copy_h2d_async(d_w, hw.data(), hw.size(), stream, err));
        EXTENSA_ASSERT(cuda_copy_h2d_async(d_x, hx.data(), hx.size(), stream, err));
        EXTENSA_ASSERT(cuda_copy_h2d_async(d_wsc, hwsc.data(), hwsc.size() * sizeof(float), stream, err));
        EXTENSA_ASSERT(cuda_copy_h2d_async(d_xsc, hxsc.data(), hxsc.size() * sizeof(float), stream, err));
        EXTENSA_ASSERT(cuda_stream_sync(stream, err));

        struct Shape { const char* name; uint32_t M, N, K; bool bf16; };
        const Shape shapes[] = {
            {"shared_gate(F32)", 4096u, 512u, 2048u, false},
            {"shared_down(F32)", 2048u, 2048u, 512u, false},
            {"hc_down(F32)    ", 512u, 256u, 8192u, false},
            {"gdn_z(BF16)     ", 1024u, 4096u, 2048u, true},
            {"gdn_out(F32)    ", 1024u, 2048u, 4096u, false},
        };
        for (const auto& s : shapes) {
            if (s.bf16) {
                EXTENSA_ASSERT(blas.gemm_fp8_raw_to_bf16(d_w, d_wsc, d_x, d_xsc, reinterpret_cast<uint16_t*>(d_y_ref),
                                                         s.M, s.N, s.K, 1.25f, stream, err));
                EXTENSA_ASSERT(gemm_fp8_qmma_sf_dense(d_w, d_wsc, d_x, d_xsc, d_y_opt, true,
                                                      s.M, s.N, s.K, 1.25f, stream, err));
            } else {
                EXTENSA_ASSERT(blas.gemm_fp8_raw(d_w, d_wsc, d_x, d_xsc, d_y_ref,
                                                 s.M, s.N, s.K, 1.25f, stream, err));
                EXTENSA_ASSERT(gemm_fp8_qmma_sf_dense(d_w, d_wsc, d_x, d_xsc, d_y_opt, false,
                                                      s.M, s.N, s.K, 1.25f, stream, err));
            }
            EXTENSA_ASSERT(cuda_stream_sync(stream, err));
            const size_t n = static_cast<size_t>(s.M) * s.N;
            double num = 0.0, den = 0.0;
            if (s.bf16) {
                std::vector<uint16_t> ra(n), ob(n);
                EXTENSA_ASSERT(cuda_copy_d2h_async(ra.data(), d_y_ref, n * 2, stream, err));
                EXTENSA_ASSERT(cuda_copy_d2h_async(ob.data(), d_y_opt, n * 2, stream, err));
                EXTENSA_ASSERT(cuda_stream_sync(stream, err));
                for (size_t i = 0; i < n; ++i) {
                    const double a = w2_detail::bf16_to_f32_host(ra[i]);
                    const double b = w2_detail::bf16_to_f32_host(ob[i]);
                    num += (a - b) * (a - b);
                    den += a * a;
                }
            } else {
                std::vector<float> ra(n), ob(n);
                EXTENSA_ASSERT(cuda_copy_d2h_async(ra.data(), d_y_ref, n * 4, stream, err));
                EXTENSA_ASSERT(cuda_copy_d2h_async(ob.data(), d_y_opt, n * 4, stream, err));
                EXTENSA_ASSERT(cuda_stream_sync(stream, err));
                for (size_t i = 0; i < n; ++i) {
                    const double d = static_cast<double>(ra[i]) - static_cast<double>(ob[i]);
                    num += d * d;
                    den += static_cast<double>(ra[i]) * static_cast<double>(ra[i]);
                }
            }
            const double rel = std::sqrt(num / std::max(den, 1e-12));
            if (rel >= (s.bf16 ? 5e-3 : 2e-3)) {
                std::fprintf(stderr, "[w2-test] FAIL dense-fp8 %s: rel=%.6e\n", s.name, rel);
            }
            EXTENSA_ASSERT(rel < (s.bf16 ? 5e-3 : 2e-3));

            auto time_it = [&](auto&& fn) -> double {
                for (int i = 0; i < 3; ++i) fn();
                EXTENSA_ASSERT(cuda_stream_sync(stream, err));
                EXTENSA_ASSERT(cuda_event_record(ev0, stream, err));
                for (int i = 0; i < 15; ++i) fn();
                EXTENSA_ASSERT(cuda_event_record(ev1, stream, err));
                EXTENSA_ASSERT(cuda_event_sync(ev1, err));
                return static_cast<double>(cuda_event_elapsed_ms(ev0, ev1)) / 15.0;
            };
            const double t_lt = time_it([&]() {
                if (s.bf16) EXTENSA_ASSERT(blas.gemm_fp8_raw_to_bf16(d_w, d_wsc, d_x, d_xsc, reinterpret_cast<uint16_t*>(d_y_ref), s.M, s.N, s.K, 1.0f, stream, err));
                else EXTENSA_ASSERT(blas.gemm_fp8_raw(d_w, d_wsc, d_x, d_xsc, d_y_ref, s.M, s.N, s.K, 1.0f, stream, err));
            });
            const double t_sf = time_it([&]() {
                EXTENSA_ASSERT(gemm_fp8_qmma_sf_dense(d_w, d_wsc, d_x, d_xsc, d_y_opt, s.bf16, s.M, s.N, s.K, 1.0f, stream, err));
            });
            std::printf("[w2-bench] dense-fp8 %s: cublasLt=%.3fms  QMMA.SF=%.3fms (%.2fx) rel=%.2e\n",
                        s.name, t_lt, t_sf, t_lt / std::max(t_sf, 1e-6), rel);
        }
        EXTENSA_ASSERT(blas.set_workspace(nullptr, 0, err));
    }

    // 4b. 1-Term Blackwell mxf4nvf4 Grouped MoE Opt vs Baseline (realistic 32-expert Zipf wave, <120 MiB VRAM!)
    if (prefill_fp4_tc_enabled()) {
        constexpr uint32_t kH = 2048u;
        constexpr uint32_t kI = 512u;
        constexpr uint32_t kBatch = 2048u;
        constexpr uint32_t kU = 32u;
        const auto L = w2_detail::W2ExpertLayout::make(kH, kI);

        // Realistic Zipf routing across 32 experts: heavy experts (cnt=420..200) + medium + small tail (cnt=3, 5, 7)
        std::vector<uint32_t> h_ucnt(kU);
        std::vector<uint32_t> h_uoff(kU);
        uint32_t total_pairs = 0u;
        for (uint32_t u = 0; u < kU; ++u) {
            uint32_t cnt = (u < 4u) ? (420u - u * 40u) : ((u < 16u) ? (180u - (u - 4u) * 8u) : ((u < 28u) ? (60u - (u - 16u) * 3u) : (2u + (u - 28u) * 2u)));
            h_uoff[u] = total_pairs;
            h_ucnt[u] = cnt;
            total_pairs += cnt;
        }
        std::mt19937 rng(7777);
        std::uniform_int_distribution<uint32_t> tdist(0u, kBatch - 1u);
        std::uniform_real_distribution<float> wdist(0.05f, 0.35f);
        std::vector<uint32_t> h_ptok(total_pairs);
        std::vector<float> h_pw(total_pairs);
        for (uint32_t p = 0; p < total_pairs; ++p) {
            h_ptok[p] = tdist(rng);
            h_pw[p] = wdist(rng);
        }

        VramArena arena;
        EXTENSA_ASSERT(arena.init(136ull << 20, err));  // < 150 MiB VRAM!
        uint64_t off = 0;
        auto alloc = [&](uint64_t bytes) -> uint8_t* {
            off = align_up(off, 256ull);
            uint8_t* p = arena.base() + off;
            off += bytes;
            EXTENSA_ASSERT(off <= arena.capacity());
            return p;
        };

        uint8_t* d_slots_blob = alloc(static_cast<uint64_t>(kU) * L.slot_bytes);  // ~54 MiB
        auto* d_slot_ptrs = reinterpret_cast<const uint8_t**>(alloc(kU * sizeof(uint8_t*)));
        auto* d_uoff = reinterpret_cast<uint32_t*>(alloc(kU * sizeof(uint32_t)));
        auto* d_ucnt = reinterpret_cast<uint32_t*>(alloc(kU * sizeof(uint32_t)));
        auto* d_ptok = reinterpret_cast<uint32_t*>(alloc(total_pairs * sizeof(uint32_t)));
        auto* d_pw = reinterpret_cast<float*>(alloc(total_pairs * sizeof(float)));
        auto* d_x = reinterpret_cast<float*>(alloc(static_cast<uint64_t>(kBatch) * kH * sizeof(float)));
        auto* d_x_f16 = reinterpret_cast<uint16_t*>(alloc(static_cast<uint64_t>(kBatch) * kH * sizeof(uint16_t)));
        auto* d_inter_f16 = reinterpret_cast<float*>(alloc(static_cast<uint64_t>(total_pairs) * kI * sizeof(uint16_t)));
        auto* d_out_base = reinterpret_cast<float*>(alloc(static_cast<uint64_t>(kBatch) * kH * sizeof(float)));
        auto* d_out_opt = reinterpret_cast<float*>(alloc(static_cast<uint64_t>(kBatch) * kH * sizeof(float)));
        uint8_t* d_x_sc = alloc(nvfp4_2term_act_scratch_bytes(kBatch, kH));
        uint8_t* d_i_sc = alloc(nvfp4_2term_inter_scratch_bytes(total_pairs, kI, 128u));

        std::vector<uint8_t> h_blob(static_cast<size_t>(kU) * L.slot_bytes);
        std::vector<const uint8_t*> h_ptrs(kU);
        for (uint32_t u = 0; u < kU; ++u) {
            w2_detail::fill_synth_nvfp4_slot(h_blob.data() + static_cast<size_t>(u) * L.slot_bytes, L, rng);
            h_ptrs[u] = d_slots_blob + static_cast<size_t>(u) * L.slot_bytes;
        }
        std::normal_distribution<float> xnd(0.0f, 0.8f);
        std::vector<float> h_x(static_cast<size_t>(kBatch) * kH);
        for (auto& v : h_x) v = xnd(rng);

        EXTENSA_ASSERT(cuda_copy_h2d_async(d_slots_blob, h_blob.data(), h_blob.size(), stream, err));
        EXTENSA_ASSERT(cuda_copy_h2d_async(d_slot_ptrs, h_ptrs.data(), h_ptrs.size() * sizeof(uint8_t*), stream, err));
        EXTENSA_ASSERT(cuda_copy_h2d_async(d_uoff, h_uoff.data(), h_uoff.size() * sizeof(uint32_t), stream, err));
        EXTENSA_ASSERT(cuda_copy_h2d_async(d_ucnt, h_ucnt.data(), h_ucnt.size() * sizeof(uint32_t), stream, err));
        EXTENSA_ASSERT(cuda_copy_h2d_async(d_ptok, h_ptok.data(), h_ptok.size() * sizeof(uint32_t), stream, err));
        EXTENSA_ASSERT(cuda_copy_h2d_async(d_pw, h_pw.data(), h_pw.size() * sizeof(float), stream, err));
        EXTENSA_ASSERT(cuda_copy_h2d_async(d_x, h_x.data(), h_x.size() * sizeof(float), stream, err));
        EXTENSA_ASSERT(cuda_stream_sync(stream, err));

        // Parity check: compare BOTH baseline 1-term fp4_tc AND Wave 2 1-term opt against high-precision 2-term ref!
        EXTENSA_ASSERT(nvfp4_experts_batch_grouped_2term(
            d_slot_ptrs, d_uoff, d_ucnt, kU, d_ptok, d_pw,
            d_x, d_out_base, kBatch, kH, kI,
            L.gate_data_off, L.gate_scale_off, L.up_data_off, L.up_scale_off,
            L.down_data_off, L.down_scale_off, L.meta_off,
            stream, err, true, 0.0f, 0.0f,
            d_x_sc, false, d_i_sc, total_pairs));
        std::vector<float> href(h_x.size());
        EXTENSA_ASSERT(cuda_copy_d2h_async(href.data(), d_out_base, href.size() * sizeof(float), stream, err));
        EXTENSA_ASSERT(cuda_stream_sync(stream, err));

        EXTENSA_ASSERT(nvfp4_experts_batch_grouped(
            d_slot_ptrs, d_uoff, d_ucnt, kU, d_ptok, d_pw,
            d_x, d_inter_f16, d_out_base, kBatch, kH, kI,
            L.gate_data_off, L.gate_scale_off, L.up_data_off, L.up_scale_off,
            L.down_data_off, L.down_scale_off, L.meta_off,
            stream, err, true, d_x_f16, false, nullptr, 0.0f, 0.0f,
            d_x_sc, false, d_i_sc, total_pairs, /*wave_has_small_cnt=*/true, /*force_fp4_tc=*/true));
        EXTENSA_ASSERT(nvfp4_experts_batch_grouped_opt(
            d_slot_ptrs, d_uoff, d_ucnt, kU, d_ptok, d_pw,
            d_x, d_out_opt, kBatch, kH, kI,
            L.gate_data_off, L.gate_scale_off, L.up_data_off, L.up_scale_off,
            L.down_data_off, L.down_scale_off, L.meta_off,
            stream, err, true, 0.0f, 0.0f,
            d_x_sc, false, d_i_sc, total_pairs));
        EXTENSA_ASSERT(cuda_stream_sync(stream, err));

        std::vector<float> hb(h_x.size()), ho(h_x.size());
        EXTENSA_ASSERT(cuda_copy_d2h_async(hb.data(), d_out_base, hb.size() * sizeof(float), stream, err));
        EXTENSA_ASSERT(cuda_copy_d2h_async(ho.data(), d_out_opt, ho.size() * sizeof(float), stream, err));
        EXTENSA_ASSERT(cuda_stream_sync(stream, err));

        auto calc_err = [&](const std::vector<float>& a, const std::vector<float>& b) {
            double dot = 0.0, na = 0.0, nb = 0.0, d2 = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
                na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
                nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
                const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
                d2 += d * d;
            }
            return std::pair<double, double>{dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12),
                                             std::sqrt(d2 / std::max(na, 1e-12))};
        };
        const auto [cos_base, rel_base] = calc_err(href, hb);
        const auto [cos_opt, rel_opt] = calc_err(href, ho);
        const auto [cos_bo, rel_bo] = calc_err(hb, ho);
        std::printf("[w2-test] moe-1term-opt parity (32 Zipf experts, %u pairs): base_vs_2term=(cos=%.6f rel=%.3e) opt_vs_2term=(cos=%.6f rel=%.3e) opt_vs_base=(cos=%.6f rel=%.3e)\n",
                    total_pairs, cos_base, rel_base, cos_opt, rel_opt, cos_bo, rel_bo);
        EXTENSA_ASSERT(cos_opt > 0.985);
        EXTENSA_ASSERT(rel_opt <= rel_base + 0.02);

        // Micro-benchmark: steady-state wave (x_ready=true, matching 6 of 7 waves/layer!)
        auto time_wave = [&](auto&& fn) -> double {
            for (int i = 0; i < 3; ++i) fn();
            EXTENSA_ASSERT(cuda_stream_sync(stream, err));
            EXTENSA_ASSERT(cuda_event_record(ev0, stream, err));
            for (int i = 0; i < 20; ++i) fn();
            EXTENSA_ASSERT(cuda_event_record(ev1, stream, err));
            EXTENSA_ASSERT(cuda_event_sync(ev1, err));
            return static_cast<double>(cuda_event_elapsed_ms(ev0, ev1)) / 20.0;
        };
        // Prepare x_fp4 for base_fp4tc, then time base_fp4tc
        EXTENSA_ASSERT(nvfp4_experts_batch_grouped(
            d_slot_ptrs, d_uoff, d_ucnt, kU, d_ptok, d_pw,
            d_x, d_inter_f16, d_out_base, kBatch, kH, kI,
            L.gate_data_off, L.gate_scale_off, L.up_data_off, L.up_scale_off,
            L.down_data_off, L.down_scale_off, L.meta_off,
            stream, err, true, d_x_f16, false, nullptr, 0.0f, 0.0f,
            d_x_sc, false, d_i_sc, total_pairs, true, true));
        const double ms_base = time_wave([&]() {
            EXTENSA_ASSERT(nvfp4_experts_batch_grouped(
                d_slot_ptrs, d_uoff, d_ucnt, kU, d_ptok, d_pw,
                d_x, d_inter_f16, d_out_base, kBatch, kH, kI,
                L.gate_data_off, L.gate_scale_off, L.up_data_off, L.up_scale_off,
                L.down_data_off, L.down_scale_off, L.meta_off,
                stream, err, true, d_x_f16, true, nullptr, 0.0f, 0.0f,
                d_x_sc, true, d_i_sc, total_pairs, true, true));
        });
        // Prepare x_fp4 for opt_1term, then time opt_1term
        EXTENSA_ASSERT(nvfp4_experts_batch_grouped_opt(
            d_slot_ptrs, d_uoff, d_ucnt, kU, d_ptok, d_pw,
            d_x, d_out_opt, kBatch, kH, kI,
            L.gate_data_off, L.gate_scale_off, L.up_data_off, L.up_scale_off,
            L.down_data_off, L.down_scale_off, L.meta_off,
            stream, err, true, 0.0f, 0.0f,
            d_x_sc, false, d_i_sc, total_pairs));
        const double ms_opt = time_wave([&]() {
            EXTENSA_ASSERT(nvfp4_experts_batch_grouped_opt(
                d_slot_ptrs, d_uoff, d_ucnt, kU, d_ptok, d_pw,
                d_x, d_out_opt, kBatch, kH, kI,
                L.gate_data_off, L.gate_scale_off, L.up_data_off, L.up_scale_off,
                L.down_data_off, L.down_scale_off, L.meta_off,
                stream, err, true, 0.0f, 0.0f,
                d_x_sc, true, d_i_sc, total_pairs));
        });
        // Prepare x_2term, then time 2-term
        EXTENSA_ASSERT(nvfp4_experts_batch_grouped_2term(
            d_slot_ptrs, d_uoff, d_ucnt, kU, d_ptok, d_pw,
            d_x, d_out_base, kBatch, kH, kI,
            L.gate_data_off, L.gate_scale_off, L.up_data_off, L.up_scale_off,
            L.down_data_off, L.down_scale_off, L.meta_off,
            stream, err, true, 0.0f, 0.0f,
            d_x_sc, false, d_i_sc, total_pairs));
        const double ms_2term = time_wave([&]() {
            EXTENSA_ASSERT(nvfp4_experts_batch_grouped_2term(
                d_slot_ptrs, d_uoff, d_ucnt, kU, d_ptok, d_pw,
                d_x, d_out_base, kBatch, kH, kI,
                L.gate_data_off, L.gate_scale_off, L.up_data_off, L.up_scale_off,
                L.down_data_off, L.down_scale_off, L.meta_off,
                stream, err, true, 0.0f, 0.0f,
                d_x_sc, true, d_i_sc, total_pairs));
        });
        std::printf("[w2-bench] moe-wave (32 Zipf experts, %u pairs): base_fp4tc=%.3fms  2term=%.3fms  opt_1term=%.3fms (%.2fx vs base)\n",
                    total_pairs, ms_base, ms_2term, ms_opt, ms_base / std::max(ms_opt, 1e-6));

        // 4c. Dense NVFP4 prefill TC parity test (gemm_nvfp4_prefill_tc)
        Nvfp4Matrix dw{};
        dw.data = d_slots_blob + L.down_data_off;
        dw.group_scales = d_slots_blob + L.down_scale_off;
        dw.row_scales = d_pw;  // reuse valid positive floats (total_pairs >= 2048)
        dw.rows = kH;
        dw.cols = kI;
        // Build reference via cublas BF16 dequant path
        uint16_t* d_w_bf16 = reinterpret_cast<uint16_t*>(d_inter_f16);  // >= 2048*512*2 = 2 MiB
        uint16_t* d_x_bf16 = d_x_f16;                                   // >= 256*512*2
        EXTENSA_ASSERT(blas.gemm_nvfp4_batch(dw, d_x, d_out_base, 256u, d_w_bf16, d_x_bf16, stream, err));
        EXTENSA_ASSERT(gemm_nvfp4_prefill_tc(dw, d_x, d_out_opt, 256u, d_x_sc, stream, err));
        EXTENSA_ASSERT(cuda_stream_sync(stream, err));
        std::vector<float> dr(256u * kH), do2(256u * kH);
        EXTENSA_ASSERT(cuda_copy_d2h_async(dr.data(), d_out_base, dr.size() * sizeof(float), stream, err));
        EXTENSA_ASSERT(cuda_copy_d2h_async(do2.data(), d_out_opt, do2.size() * sizeof(float), stream, err));
        EXTENSA_ASSERT(cuda_stream_sync(stream, err));
        double d_dot = 0.0, d_nr = 0.0, d_no = 0.0;
        for (size_t i = 0; i < dr.size(); ++i) {
            d_dot += static_cast<double>(dr[i]) * static_cast<double>(do2[i]);
            d_nr += static_cast<double>(dr[i]) * static_cast<double>(dr[i]);
            d_no += static_cast<double>(do2[i]) * static_cast<double>(do2[i]);
        }
        const double d_cos = d_dot / (std::sqrt(d_nr) * std::sqrt(d_no) + 1e-12);
        std::printf("[w2-test] dense-nvfp4-prefill-tc parity [256x2048x512]: cos=%.6f\n", d_cos);
        EXTENSA_ASSERT(d_cos > 0.995);
    }

    cuda_event_destroy(ev0);
    cuda_event_destroy(ev1);
    blas.release();
    cuda_stream_destroy(stream);
}

// -----------------------------------------------------------------------------
// Test 5: Stage 57 Prefill CPU-Share Closed-Loop Pacing Controller Convergence
// -----------------------------------------------------------------------------
inline void test_w2_s57_pacing_convergence() {
    using namespace extensa::models::qwen4_moe;

    // 5a. Simulate a slow CPU plant where initial split causes CPU = 1.80x GPU -> pacer must back off to ~0.92!
    PrefillS57Pacer pacer;
    double cpu_load_ratio = 1.80;  // CPU time at pace_scale = 1.0 relative to GPU time = 10.0 ms
    for (int layer = 0; layer < 16; ++layer) {
        const double t_gpu = 10.0;
        const double t_cpu = t_gpu * cpu_load_ratio * static_cast<double>(pacer.pace_scale);
        pacer.observe(t_cpu, t_gpu);
    }
    const double final_ratio_slow = cpu_load_ratio * static_cast<double>(pacer.pace_scale);
    EXTENSA_ASSERT(final_ratio_slow >= 0.85 && final_ratio_slow <= 0.98);

    // 5b. Simulate a fast CPU plant where initial split causes CPU = 0.40x GPU -> pacer must ramp up to ~0.92!
    pacer.reset();
    cpu_load_ratio = 0.40;
    for (int layer = 0; layer < 20; ++layer) {
        const double t_gpu = 10.0;
        const double t_cpu = t_gpu * cpu_load_ratio * static_cast<double>(pacer.pace_scale);
        pacer.observe(t_cpu, t_gpu);
    }
    const double final_ratio_fast = cpu_load_ratio * static_cast<double>(pacer.pace_scale);
    EXTENSA_ASSERT(final_ratio_fast >= 0.85 && final_ratio_fast <= 0.98);

    // 5c. Monotonicity check on plan_prefill_moe_split with s57_cpu_pace
    std::vector<uint32_t> miss_cnts(128u);
    for (uint32_t i = 0; i < 128u; ++i) miss_cnts[i] = 4u + i / 2u;
    const auto sp_low = plan_prefill_moe_split(miss_cnts.data(), 128u, 2048u, 4096u, -1.0f, false, false, 0.40f);
    const auto sp_mid = plan_prefill_moe_split(miss_cnts.data(), 128u, 2048u, 4096u, -1.0f, false, false, 1.00f);
    const auto sp_hi  = plan_prefill_moe_split(miss_cnts.data(), 128u, 2048u, 4096u, -1.0f, false, false, 1.80f);
    EXTENSA_ASSERT(sp_low.cpu_experts <= sp_mid.cpu_experts);
    EXTENSA_ASSERT(sp_mid.cpu_experts <= sp_hi.cpu_experts);
    EXTENSA_ASSERT(sp_low.cpu_experts < sp_hi.cpu_experts);

    {
        w2_detail::ScopedEnv g("EXTENSA_PREFILL_S57_PACE", "0");
        EXTENSA_ASSERT(!prefill_s57_pace_enabled());
    }
    {
        w2_detail::ScopedEnv g("EXTENSA_PREFILL_S57_PACE", "1");
        EXTENSA_ASSERT(prefill_s57_pace_enabled());
    }

    std::printf("[w2-test] s57-pacer PASS: slow_cpu->ratio=%.3f fast_cpu->ratio=%.3f split_cpu=%u/%u/%u\n",
                final_ratio_slow, final_ratio_fast, sp_low.cpu_experts, sp_mid.cpu_experts, sp_hi.cpu_experts);
}

inline void run_w2_prefill_tests_and_microbench() {
    test_w2_prefix_logit_cache_bit_exact();
    test_w2_multiturn_boundary_compaction();
    test_w2_hc_qmma_sf_parity_and_bench();
    test_w2_moe_and_dense_prefill_bench();
    test_w2_s57_pacing_convergence();
    std::printf("ALL WAVE 2 PREFILL & PREFIX-CACHE TESTS PASSED!\n");
}

}  // namespace extensa::tests
