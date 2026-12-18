#pragma once

#include "extensa/core/memory.hpp"
#include "extensa/models/qwen4_moe/config.hpp"
#include "extensa/models/qwen4_moe/shape.hpp"
#include "extensa/models/qwen4_moe/weights.hpp"
#include "extensa/ops/cpu_nvfp4.hpp"
#include "extensa/ops/gemv.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace extensa::ops {
void set_moe_stream8_override(int mode);
}

namespace extensa::test_w2_sc6 {

inline void set_env_local(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v == nullptr) unsetenv(k);
    else setenv(k, v, 1);
#endif
}

struct EnvRestore {
    std::string key;
    bool had_old{false};
    std::string old_val;
    explicit EnvRestore(const char* k) : key(k) {
        if (const char* p = std::getenv(k)) {
            had_old = true;
            old_val = p;
        }
    }
    ~EnvRestore() {
        set_env_local(key.c_str(), had_old ? old_val.c_str() : nullptr);
    }
};

struct SynthSlotLayout {
    uint32_t H{0};
    uint32_t I{0};
    uint64_t g_data_off{0}, g_scale_off{0}, g_scale_u8_bytes{0};
    uint64_t u_data_off{0}, u_scale_off{0}, u_scale_u8_bytes{0};
    uint64_t d_data_off{0}, d_scale_off{0}, d_scale_u8_bytes{0};
    uint64_t meta_off{0};
    uint64_t slot_bytes{0};
    bool sc6{false};
};

inline SynthSlotLayout make_synth_layout(uint32_t H, uint32_t I, bool sc6) {
    SynthSlotLayout l{};
    l.H = H;
    l.I = I;
    l.sc6 = sc6;
    const uint64_t gu_data = static_cast<uint64_t>(I) * (H >> 1);
    const uint64_t dn_data = static_cast<uint64_t>(H) * (I >> 1);
    l.g_scale_u8_bytes = static_cast<uint64_t>(I) * (H >> 4);
    l.u_scale_u8_bytes = l.g_scale_u8_bytes;
    l.d_scale_u8_bytes = static_cast<uint64_t>(H) * (I >> 4);
    const uint64_t gu_sc = sc6 ? ((l.g_scale_u8_bytes * 3ull) >> 2) : l.g_scale_u8_bytes;
    const uint64_t dn_sc = sc6 ? ((l.d_scale_u8_bytes * 3ull) >> 2) : l.d_scale_u8_bytes;
    uint64_t off = 0;
    l.g_data_off = off; off = align_up(off + gu_data, 256);
    l.g_scale_off = off; off = align_up(off + gu_sc, 256);
    l.u_data_off = off; off = align_up(off + gu_data, 256);
    l.u_scale_off = off; off = align_up(off + gu_sc, 256);
    l.d_data_off = off; off = align_up(off + dn_data, 256);
    l.d_scale_off = off; off = align_up(off + dn_sc, 256);
    l.meta_off = off; off = align_up(off + 256ull, 256);
    l.slot_bytes = off;
    return l;
}

// Fill a legacy 8-bit slot with deterministic pseudo-random weights and scales in [min_sc, max_sc].
inline void fill_synth_legacy_slot(uint8_t* slot,
                                   const SynthSlotLayout& u8l,
                                   uint32_t seed,
                                   uint8_t min_sc = 0x20u,
                                   uint8_t max_sc = 0x5Fu,
                                   bool inject_outlier = false) {
    std::mt19937 rng(seed);
    std::memset(slot, 0, static_cast<size_t>(u8l.slot_bytes));
    auto fill_bytes = [&](uint64_t off, uint64_t n) {
        for (uint64_t i = 0; i < n; ++i) slot[off + i] = static_cast<uint8_t>(rng() & 0xFFu);
    };
    auto fill_scales = [&](uint64_t off, uint64_t n) {
        const uint32_t span = static_cast<uint32_t>(max_sc - min_sc) + 1u;
        for (uint64_t i = 0; i < n; ++i) {
            slot[off + i] = static_cast<uint8_t>(min_sc + (rng() % span));
        }
    };
    const uint64_t gu_data = static_cast<uint64_t>(u8l.I) * (u8l.H >> 1);
    const uint64_t dn_data = static_cast<uint64_t>(u8l.H) * (u8l.I >> 1);
    fill_bytes(u8l.g_data_off, gu_data);
    fill_bytes(u8l.u_data_off, gu_data);
    fill_bytes(u8l.d_data_off, dn_data);
    fill_scales(u8l.g_scale_off, u8l.g_scale_u8_bytes);
    fill_scales(u8l.u_scale_off, u8l.u_scale_u8_bytes);
    fill_scales(u8l.d_scale_off, u8l.d_scale_u8_bytes);
    if (inject_outlier) {
        slot[u8l.g_scale_off] = 0x05u;          // subnormal + huge span (> 63)
        slot[u8l.g_scale_off + 7u] = 0x6Cu;     // span = 0x67 = 103 > 63
        slot[u8l.d_scale_off + 3u] = 0x02u;
        slot[u8l.d_scale_off + 19u] = 0x60u;
    }
    auto* meta = reinterpret_cast<models::qwen4_moe::ExpertMeta*>(slot + u8l.meta_off);
    meta->gate_input_scale = 1.0f;
    meta->gate_weight_scale2 = 0.015f;
    meta->up_input_scale = 1.0f;
    meta->up_weight_scale2 = 0.013f;
    meta->down_input_scale = 1.0f;
    meta->down_weight_scale2 = 0.017f;
    ops::stamp_expert_scale_flags(slot,
                                  u8l.g_scale_off, u8l.g_scale_u8_bytes,
                                  u8l.u_scale_off, u8l.u_scale_u8_bytes,
                                  u8l.d_scale_off, u8l.d_scale_u8_bytes,
                                  u8l.meta_off);
}

// Convert a legacy 8-bit slot into an SC6 slot (or cpu-only outlier with side table).
inline bool convert_legacy_to_sc6_slot(const uint8_t* src_u8,
                                       const SynthSlotLayout& u8l,
                                       uint8_t* dst_sc6,
                                       const SynthSlotLayout& sc6l,
                                       std::unique_ptr<uint8_t[]>& out_outlier_buf) {
    std::memset(dst_sc6, 0, static_cast<size_t>(sc6l.slot_bytes));
    const uint64_t gu_data = static_cast<uint64_t>(u8l.I) * (u8l.H >> 1);
    const uint64_t dn_data = static_cast<uint64_t>(u8l.H) * (u8l.I >> 1);
    std::memcpy(dst_sc6 + sc6l.g_data_off, src_u8 + u8l.g_data_off, static_cast<size_t>(gu_data));
    std::memcpy(dst_sc6 + sc6l.u_data_off, src_u8 + u8l.u_data_off, static_cast<size_t>(gu_data));
    std::memcpy(dst_sc6 + sc6l.d_data_off, src_u8 + u8l.d_data_off, static_cast<size_t>(dn_data));
    std::memcpy(dst_sc6 + sc6l.meta_off, src_u8 + u8l.meta_off, 24u);

    const bool packed = ops::pack_expert_slot_sc6(
        dst_sc6,
        src_u8 + u8l.g_scale_off, u8l.g_scale_u8_bytes, sc6l.g_scale_off,
        src_u8 + u8l.u_scale_off, u8l.u_scale_u8_bytes, sc6l.u_scale_off,
        src_u8 + u8l.d_scale_off, u8l.d_scale_u8_bytes, sc6l.d_scale_off,
        sc6l.meta_off);
    if (!packed) {
        const uint64_t tot = u8l.g_scale_u8_bytes + u8l.u_scale_u8_bytes + u8l.d_scale_u8_bytes;
        out_outlier_buf = std::make_unique<uint8_t[]>(static_cast<size_t>(tot));
        std::memcpy(out_outlier_buf.get(), src_u8 + u8l.g_scale_off, static_cast<size_t>(u8l.g_scale_u8_bytes));
        std::memcpy(out_outlier_buf.get() + u8l.g_scale_u8_bytes, src_u8 + u8l.u_scale_off, static_cast<size_t>(u8l.u_scale_u8_bytes));
        std::memcpy(out_outlier_buf.get() + u8l.g_scale_u8_bytes + u8l.u_scale_u8_bytes, src_u8 + u8l.d_scale_off, static_cast<size_t>(u8l.d_scale_u8_bytes));
        ops::stamp_expert_sc6_outlier(dst_sc6, sc6l.meta_off, out_outlier_buf.get(),
                                      u8l.g_scale_u8_bytes, u8l.u_scale_u8_bytes, u8l.d_scale_u8_bytes);
    }
    return packed;
}

inline bool test_sc6_pack_unpack_and_slot_gain() {
    std::printf("[w2_sc6] 1. SC6 pack/unpack bit-exactness + outlier + RTX 5060 slot gain...\n");
    // Exhaustive sliding 64-value windows across ALL 128 UE4M3 values [0x00..0x7F].
    for (uint32_t base = 0; base <= 64u; ++base) {
        uint8_t src[64], packed[48], unpacked[64];
        for (uint32_t i = 0; i < 64u; ++i) src[i] = static_cast<uint8_t>(base + i);
        const auto sr = ops::sc6_scan_scales(src, 64u);
        if (!sr.fits_sc6 || sr.min_val != base || sr.max_val != base + 63u) {
            std::fprintf(stderr, "FAIL: sc6_scan_scales window base=%u\n", base);
            return false;
        }
        const bool expect_normal = (base >= 0x08u && (base + 63u) <= 0x7Eu);
        if (sr.all_normal != expect_normal) {
            std::fprintf(stderr, "FAIL: sc6_scan_scales all_normal mismatch base=%u\n", base);
            return false;
        }
        ops::sc6_pack_scales(src, 64u, sr.min_val, packed);
        ops::sc6_unpack_scales(packed, 64u, sr.min_val, unpacked);
        if (std::memcmp(src, unpacked, 64u) != 0) {
            std::fprintf(stderr, "FAIL: sc6 unpack mismatch at base=%u\n", base);
            return false;
        }
    }

    // Outlier span == 64 must be rejected by sc6_scan_scales.
    {
        uint8_t out_arr[64];
        std::memset(out_arr, 0x20, sizeof(out_arr));
        out_arr[0] = 0x10u;
        out_arr[33] = 0x50u;  // span = 64 > 63
        const auto sr = ops::sc6_scan_scales(out_arr, sizeof(out_arr));
        if (sr.fits_sc6) {
            std::fprintf(stderr, "FAIL: expected fits_sc6=false for span=64\n");
            return false;
        }
    }

    // Exact RTX 5060 8 GB slot gain check via compute_memory_plan().
    {
        using S = models::qwen4_moe::Qwen4A3BShape;
        models::qwen4_moe::Qwen4Config cfg{};
        DeviceInfo dev{};
        dev.name = "RTX 5060 Laptop (sim)";
        dev.cc_major = 12;
        dev.cc_minor = 0;
        dev.sm_count = 26;
        dev.vram_total_bytes = 8151ull << 20;
        dev.vram_free_bytes = 7550ull << 20;

        EnvRestore er("EXTENSA_SC6_SCALES");
        set_env_local("EXTENSA_SC6_SCALES", "0");
        const auto plan_u8 = models::qwen4_moe::compute_memory_plan(cfg, dev, 16384u, true, false);
        set_env_local("EXTENSA_SC6_SCALES", "1");
        const auto plan_sc6 = models::qwen4_moe::compute_memory_plan(cfg, dev, 16384u, true, false);

        const int64_t slot_gain = static_cast<int64_t>(plan_sc6.expert_cache_slots) -
                                  static_cast<int64_t>(plan_u8.expert_cache_slots);
        const int64_t ram_saved_mib = static_cast<int64_t>(plan_u8.pinned_experts_ram_bytes -
                                                           plan_sc6.pinned_experts_ram_bytes) >> 20;
        std::printf("  8 GB RTX 5060 plan: legacy=%u slots (%llu B/slot) -> SC6=%u slots (%llu B/slot), gain=+%lld slots, host RAM -%lld MiB\n",
                    plan_u8.expert_cache_slots,
                    static_cast<unsigned long long>(plan_u8.expert_slot_bytes),
                    plan_sc6.expert_cache_slots,
                    static_cast<unsigned long long>(plan_sc6.expert_slot_bytes),
                    static_cast<long long>(slot_gain),
                    static_cast<long long>(ram_saved_mib));
        if (plan_u8.expert_slot_bytes != S::kExpertSlotBytes ||
            plan_sc6.expert_slot_bytes != S::kSc6ExpertSlotBytes ||
            slot_gain < 85 || ram_saved_mib != 480) {
            std::fprintf(stderr, "FAIL: unexpected slot gain=%lld or ram_saved=%lld MiB\n",
                         static_cast<long long>(slot_gain), static_cast<long long>(ram_saved_mib));
            return false;
        }
    }
    return true;
}

inline bool test_sc6_cpu_avx2_parity() {
    std::printf("[w2_sc6] 2. CPU AVX2 SC6 + outlier + K=4+3 bit-exact parity...\n");
    const uint32_t H = 2048u;
    const uint32_t I = 512u;
    const auto u8l = make_synth_layout(H, I, false);
    const auto sc6l = make_synth_layout(H, I, true);

    // 4 experts: [0]=normal SC6, [1]=subnormal-containing SC6, [2]=normal SC6 high base, [3]=outlier cpu_only!
    constexpr uint32_t kNumExp = 4u;
    std::vector<std::vector<uint8_t>> u8_slots(kNumExp, std::vector<uint8_t>(static_cast<size_t>(u8l.slot_bytes)));
    std::vector<std::vector<uint8_t>> sc6_slots(kNumExp, std::vector<uint8_t>(static_cast<size_t>(sc6l.slot_bytes)));
    std::vector<std::unique_ptr<uint8_t[]>> outlier_bufs(kNumExp);

    fill_synth_legacy_slot(u8_slots[0].data(), u8l, 1001u, 0x20u, 0x5Au, false);
    fill_synth_legacy_slot(u8_slots[1].data(), u8l, 1002u, 0x02u, 0x3Eu, false);  // includes subnormals, fits SC6!
    fill_synth_legacy_slot(u8_slots[2].data(), u8l, 1003u, 0x38u, 0x76u, false);
    fill_synth_legacy_slot(u8_slots[3].data(), u8l, 1004u, 0x20u, 0x50u, true);   // span > 63 outlier!

    const bool p0 = convert_legacy_to_sc6_slot(u8_slots[0].data(), u8l, sc6_slots[0].data(), sc6l, outlier_bufs[0]);
    const bool p1 = convert_legacy_to_sc6_slot(u8_slots[1].data(), u8l, sc6_slots[1].data(), sc6l, outlier_bufs[1]);
    const bool p2 = convert_legacy_to_sc6_slot(u8_slots[2].data(), u8l, sc6_slots[2].data(), sc6l, outlier_bufs[2]);
    const bool p3 = convert_legacy_to_sc6_slot(u8_slots[3].data(), u8l, sc6_slots[3].data(), sc6l, outlier_bufs[3]);
    if (!p0 || !p1 || !p2 || p3) {
        std::fprintf(stderr, "FAIL: unexpected pack flags (%d,%d,%d,%d)\n", p0, p1, p2, p3);
        return false;
    }

    const uint8_t* u8_ptrs[kNumExp] = {u8_slots[0].data(), u8_slots[1].data(), u8_slots[2].data(), u8_slots[3].data()};
    const uint8_t* sc6_ptrs[kNumExp] = {sc6_slots[0].data(), sc6_slots[1].data(), sc6_slots[2].data(), sc6_slots[3].data()};

    constexpr uint32_t B = 8u;
    std::vector<float> x_batch(static_cast<size_t>(B) * H);
    std::mt19937 rng(777u);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    for (float& v : x_batch) v = dist(rng);

    auto max_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
        float md = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) md = std::max(md, std::fabs(a[i] - b[i]));
        return md;
    };

    // Test Stage 58 (V2 decode grouped) across cnt = {1, 2, 3, 4, 5, 6, 7, 8} + Stage 57 (prefill) + Stage 56 (V1) + Stage 1/2!
    auto pool_storage = std::make_unique<ops::CpuNvfp4Pool>();
    auto& pool = *pool_storage;
    pool.init(8u);

    // Stage 1 & 2 (run_experts)
    {
        const float ws[kNumExp] = {0.31f, 0.24f, 0.27f, 0.18f};
        std::vector<float> out_u8(H, 0.0f), out_sc6(H, 0.0f);
        pool.run_experts(u8_ptrs, ws, kNumExp, x_batch.data(), out_u8.data(), H, I,
                         u8l.g_data_off, u8l.g_scale_off, u8l.u_data_off, u8l.u_scale_off,
                         u8l.d_data_off, u8l.d_scale_off, u8l.meta_off);
        pool.run_experts(sc6_ptrs, ws, kNumExp, x_batch.data(), out_sc6.data(), H, I,
                         sc6l.g_data_off, sc6l.g_scale_off, sc6l.u_data_off, sc6l.u_scale_off,
                         sc6l.d_data_off, sc6l.d_scale_off, sc6l.meta_off);
        const float md = max_diff(out_u8, out_sc6);
        if (md != 0.0f) {
            std::fprintf(stderr, "FAIL: CPU Stage 1/2 SC6 diff=%.3e\n", md);
            return false;
        }
    }

    // Stage 58 grouped decode across cnt = 1..8 (covers cnt=1,2,3 specialized, cnt=4, and K=4+3 for cnt=5,6,7,8!)
    for (uint32_t cnt = 1u; cnt <= 8u; ++cnt) {
        std::vector<uint32_t> u_off(kNumExp), u_cnt(kNumExp, cnt);
        std::vector<uint32_t> pair_tok;
        std::vector<float> pair_w;
        for (uint32_t u = 0; u < kNumExp; ++u) {
            u_off[u] = static_cast<uint32_t>(pair_tok.size());
            for (uint32_t k = 0; k < cnt; ++k) {
                pair_tok.push_back((u + k) % B);
                pair_w.push_back(0.15f + 0.03f * static_cast<float>((u + k) & 3u));
            }
        }
        std::vector<float> out_u8(static_cast<size_t>(B) * H, 0.0f);
        std::vector<float> out_sc6(static_cast<size_t>(B) * H, 0.0f);
        pool.run_grouped_misses(u8_ptrs, u_off.data(), u_cnt.data(), kNumExp,
                                pair_tok.data(), pair_w.data(), x_batch.data(), out_u8.data(), B, H, I,
                                u8l.g_data_off, u8l.g_scale_off, u8l.u_data_off, u8l.u_scale_off,
                                u8l.d_data_off, u8l.d_scale_off, u8l.meta_off);
        pool.run_grouped_misses(sc6_ptrs, u_off.data(), u_cnt.data(), kNumExp,
                                pair_tok.data(), pair_w.data(), x_batch.data(), out_sc6.data(), B, H, I,
                                sc6l.g_data_off, sc6l.g_scale_off, sc6l.u_data_off, sc6l.u_scale_off,
                                sc6l.d_data_off, sc6l.d_scale_off, sc6l.meta_off);
        const float md = max_diff(out_u8, out_sc6);
        if (md != 0.0f) {
            std::fprintf(stderr, "FAIL: CPU Stage 58 SC6 parity cnt=%u diff=%.3e\n", cnt, md);
            return false;
        }

        // Also test Stage 57 (prefill) at cnt = 1, 3, 7
        if (cnt == 1u || cnt == 3u || cnt == 7u) {
            std::vector<float> pf_u8(static_cast<size_t>(B) * H, 0.0f);
            std::vector<float> pf_sc6(static_cast<size_t>(B) * H, 0.0f);
            const uint32_t total_pairs = static_cast<uint32_t>(pair_tok.size());
            pool.run_prefill_misses(u8_ptrs, u_off.data(), u_cnt.data(), kNumExp,
                                    pair_tok.data(), pair_w.data(), total_pairs,
                                    x_batch.data(), pf_u8.data(), B, H, I,
                                    u8l.g_data_off, u8l.g_scale_off, u8l.u_data_off, u8l.u_scale_off,
                                    u8l.d_data_off, u8l.d_scale_off, u8l.meta_off);
            pool.run_prefill_misses(sc6_ptrs, u_off.data(), u_cnt.data(), kNumExp,
                                    pair_tok.data(), pair_w.data(), total_pairs,
                                    x_batch.data(), pf_sc6.data(), B, H, I,
                                    sc6l.g_data_off, sc6l.g_scale_off, sc6l.u_data_off, sc6l.u_scale_off,
                                    sc6l.d_data_off, sc6l.d_scale_off, sc6l.meta_off);
            const float pmd = max_diff(pf_u8, pf_sc6);
            if (pmd != 0.0f) {
                std::fprintf(stderr, "FAIL: CPU Stage 57 SC6 parity cnt=%u diff=%.3e\n", cnt, pmd);
                return false;
            }
        }
    }

    // Verify K=4+3 (K43=1) vs Wave 1 (K43=0, MICRO_V3=1) vs 2-pass (K43=0, MICRO_V3=0) are 0.00e+00 bit-exact!
    {
        EnvRestore e1("EXTENSA_CPU_K43_MICRO"), e2("EXTENSA_CPU_MICRO_V3");
        for (uint32_t cnt : {5u, 6u, 7u, 8u}) {
            std::vector<uint32_t> u_off(kNumExp), u_cnt(kNumExp, cnt);
            std::vector<uint32_t> pair_tok;
            std::vector<float> pair_w;
            for (uint32_t u = 0; u < kNumExp; ++u) {
                u_off[u] = static_cast<uint32_t>(pair_tok.size());
                for (uint32_t k = 0; k < cnt; ++k) {
                    pair_tok.push_back((u + k) % B);
                    pair_w.push_back(0.25f);
                }
            }
            auto run_mode = [&](const char* k43_v, const char* m3_v) {
                set_env_local("EXTENSA_CPU_K43_MICRO", k43_v);
                set_env_local("EXTENSA_CPU_MICRO_V3", m3_v);
                auto p_storage = std::make_unique<ops::CpuNvfp4Pool>();
                auto& p = *p_storage;
                p.init(8u);
                std::vector<float> out(static_cast<size_t>(B) * H, 0.0f);
                p.run_grouped_misses(sc6_ptrs, u_off.data(), u_cnt.data(), kNumExp,
                                     pair_tok.data(), pair_w.data(), x_batch.data(), out.data(), B, H, I,
                                     sc6l.g_data_off, sc6l.g_scale_off, sc6l.u_data_off, sc6l.u_scale_off,
                                     sc6l.d_data_off, sc6l.d_scale_off, sc6l.meta_off);
                return out;
            };
            const auto out_2pass = run_mode("0", "0");
            const auto out_w1    = run_mode("0", "1");
            const auto out_k43   = run_mode("1", "1");
            const float d1 = max_diff(out_2pass, out_k43);
            const float d2 = max_diff(out_w1, out_k43);
            if (d1 != 0.0f || d2 != 0.0f) {
                std::fprintf(stderr, "FAIL: K=4+3 parity cnt=%u vs 2-pass=%.3e vs W1=%.3e\n", cnt, d1, d2);
                return false;
            }
        }
    }
    std::printf("  PASS: CPU AVX2 SC6 + outlier + K=4+3 (cnt=1..8, Stages 1/2/57/58) max_abs = 0.00e+00!\n");
    return true;
}

inline bool test_sc6_gpu_parity_and_bench() {
    std::printf("[w2_sc6] 3. GPU SC6 parity (topk, stream8, f16_tc, f16_tc_n32, fp4_tc, f32_tc) + stream8 microbench...\n");
    std::string err;
    DeviceInfo dev{};
    if (!query_device_info(0, dev, err)) {
        std::fprintf(stderr, "FAIL: query_device_info: %s\n", err.c_str());
        return false;
    }
    // SC6 is never enabled below cc 7 (config.cpp), and sm_61 dispatches grouped MoE to the sm61 kernel, which reads
    // only the legacy layout; the forced-SC6 arms below are not meaningful there.
    if (dev.cc_major > 0 && dev.cc_major < 7) {
        std::printf("[w2_sc6] 3. SKIP (GPU < sm_70: SC6 GPU path disabled)\n");
        return true;
    }

    const uint32_t H = 2048u;
    const uint32_t I = 512u;
    const auto u8l = make_synth_layout(H, I, false);
    const auto sc6l = make_synth_layout(H, I, true);
    constexpr uint32_t kU = 16u;  // ~28 MiB legacy + ~27 MiB SC6 = ~55 MiB total VRAM (<150 MiB!)

    VramArena v_u8, v_sc6, v_work;
    if (!v_u8.init(kU * u8l.slot_bytes, err) ||
        !v_sc6.init(kU * sc6l.slot_bytes, err) ||
        !v_work.init(32ull << 20, err)) {
        std::fprintf(stderr, "FAIL: VramArena init: %s\n", err.c_str());
        return false;
    }

    std::vector<uint8_t> h_u8(static_cast<size_t>(u8l.slot_bytes));
    std::vector<uint8_t> h_sc6(static_cast<size_t>(sc6l.slot_bytes));
    std::vector<const uint8_t*> d_u8_ptrs(kU), d_sc6_ptrs(kU);
    for (uint32_t u = 0; u < kU; ++u) {
        // Mix normal-only and subnormal-containing experts (all span <= 63).
        const uint8_t lo = (u % 4u == 1u) ? 0x02u : 0x22u;
        const uint8_t hi = static_cast<uint8_t>(lo + 58u);
        fill_synth_legacy_slot(h_u8.data(), u8l, 2000u + u, lo, hi, false);
        std::unique_ptr<uint8_t[]> dummy;
        if (!convert_legacy_to_sc6_slot(h_u8.data(), u8l, h_sc6.data(), sc6l, dummy)) {
            std::fprintf(stderr, "FAIL: GPU test expert %u did not pack SC6\n", u);
            return false;
        }
        uint8_t* du = static_cast<uint8_t*>(v_u8.alloc(u8l.slot_bytes, 256));
        uint8_t* ds = static_cast<uint8_t*>(v_sc6.alloc(sc6l.slot_bytes, 256));
        if (!cuda_copy_h2d(du, h_u8.data(), u8l.slot_bytes, err) ||
            !cuda_copy_h2d(ds, h_sc6.data(), sc6l.slot_bytes, err)) {
            std::fprintf(stderr, "FAIL: H2D expert upload: %s\n", err.c_str());
            return false;
        }
        d_u8_ptrs[u] = du;
        d_sc6_ptrs[u] = ds;
    }

    void* stream = nullptr;
    if (!cuda_stream_create(stream, err)) {
        std::fprintf(stderr, "FAIL: stream create: %s\n", err.c_str());
        return false;
    }

    constexpr uint32_t kMaxB = 128u;
    constexpr uint32_t kMaxPairs = 128u * 8u;
    auto* d_ptrs_u8  = static_cast<const uint8_t**>(v_work.alloc(kU * sizeof(const uint8_t*), 256));
    auto* d_ptrs_sc6 = static_cast<const uint8_t**>(v_work.alloc(kU * sizeof(const uint8_t*), 256));
    auto* d_uoff     = static_cast<uint32_t*>(v_work.alloc(kU * sizeof(uint32_t), 256));
    auto* d_ucnt     = static_cast<uint32_t*>(v_work.alloc(kU * sizeof(uint32_t), 256));
    auto* d_ptok     = static_cast<uint32_t*>(v_work.alloc(kMaxPairs * sizeof(uint32_t), 256));
    auto* d_pw       = static_cast<float*>(v_work.alloc(kMaxPairs * sizeof(float), 256));
    auto* d_x        = static_cast<float*>(v_work.alloc(static_cast<uint64_t>(kMaxB) * H * sizeof(float), 256));
    auto* d_xf16     = static_cast<uint16_t*>(v_work.alloc(static_cast<uint64_t>(kMaxB) * H * sizeof(uint16_t), 256));
    auto* d_inter    = static_cast<float*>(v_work.alloc(static_cast<uint64_t>(kMaxPairs) * I * sizeof(float), 256));
    auto* d_out_u8   = static_cast<float*>(v_work.alloc(static_cast<uint64_t>(kMaxB) * H * sizeof(float), 256));
    auto* d_out_sc6  = static_cast<float*>(v_work.alloc(static_cast<uint64_t>(kMaxB) * H * sizeof(float), 256));
    auto* d_xfp4     = static_cast<uint8_t*>(v_work.alloc(4ull << 20, 256));
    auto* d_ifp4     = static_cast<uint8_t*>(v_work.alloc(4ull << 20, 256));

    if (!cuda_copy_h2d(d_ptrs_u8, d_u8_ptrs.data(), kU * sizeof(const uint8_t*), err) ||
        !cuda_copy_h2d(d_ptrs_sc6, d_sc6_ptrs.data(), kU * sizeof(const uint8_t*), err)) {
        cuda_stream_destroy(stream);
        return false;
    }

    std::vector<float> h_x(static_cast<size_t>(kMaxB) * H);
    std::mt19937 rng(999u);
    std::uniform_real_distribution<float> dist(-1.2f, 1.2f);
    for (float& v : h_x) v = dist(rng);
    if (!cuda_copy_h2d(d_x, h_x.data(), h_x.size() * sizeof(float), err)) {
        cuda_stream_destroy(stream);
        return false;
    }

    auto check_gpu_diff = [&](uint32_t B, const char* label, float tol) -> bool {
        std::vector<float> hu(static_cast<size_t>(B) * H), hs(static_cast<size_t>(B) * H);
        if (!cuda_stream_sync(stream, err) ||
            !cuda_copy_d2h(hu.data(), d_out_u8, hu.size() * sizeof(float), err) ||
            !cuda_copy_d2h(hs.data(), d_out_sc6, hs.size() * sizeof(float), err)) {
            std::fprintf(stderr, "FAIL: D2H %s: %s\n", label, err.c_str());
            return false;
        }
        float md = 0.0f, mrel = 0.0f;
        for (size_t i = 0; i < hu.size(); ++i) {
            const float d = std::fabs(hu[i] - hs[i]);
            md = std::max(md, d);
            mrel = std::max(mrel, d / std::max(1.0f, std::fabs(hu[i])));
        }
        std::printf("  GPU %-28s max_abs = %.3e  max_rel = %.3e (tol=%.1e)\n", label, md, mrel, tol);
        const bool ok = (tol == 0.0f) ? (md == 0.0f) : (md <= std::max(tol, 5e-4f) || mrel <= 1e-4f);
        if (!ok) {
            std::fprintf(stderr, "FAIL: GPU %s diff=%.3e rel=%.3e > %.1e\n", label, md, mrel, tol);
            return false;
        }
        return true;
    };

    // 3a. nvfp4_experts_topk
    {
        const float h_w[8] = {0.20f, 0.15f, 0.14f, 0.12f, 0.11f, 0.10f, 0.09f, 0.09f};
        if (!cuda_copy_h2d(d_pw, h_w, sizeof(h_w), err)) { cuda_stream_destroy(stream); return false; }
        if (!ops::nvfp4_experts_topk(d_ptrs_u8, d_pw, d_x, d_inter, d_out_u8, 8u, H, I,
                                     u8l.g_data_off, u8l.g_scale_off, u8l.u_data_off, u8l.u_scale_off,
                                     u8l.d_data_off, u8l.d_scale_off, u8l.meta_off, stream, err) ||
            !ops::nvfp4_experts_topk(d_ptrs_sc6, d_pw, d_x, d_inter, d_out_sc6, 8u, H, I,
                                     sc6l.g_data_off, sc6l.g_scale_off, sc6l.u_data_off, sc6l.u_scale_off,
                                     sc6l.d_data_off, sc6l.d_scale_off, sc6l.meta_off, stream, err) ||
            !check_gpu_diff(1u, "topk(B=1,K=8)", 0.0f)) {
            cuda_stream_destroy(stream);
            return false;
        }
    }

    auto upload_routing = [&](uint32_t B, uint32_t U, uint32_t cnt_per_u) -> uint32_t {
        std::vector<uint32_t> off(U), cnt(U, cnt_per_u), ptok;
        std::vector<float> pw;
        for (uint32_t u = 0; u < U; ++u) {
            off[u] = static_cast<uint32_t>(ptok.size());
            for (uint32_t k = 0; k < cnt_per_u; ++k) {
                ptok.push_back((u + k) % B);
                pw.push_back(0.125f);
            }
        }
        (void) cuda_copy_h2d(d_uoff, off.data(), U * sizeof(uint32_t), err);
        (void) cuda_copy_h2d(d_ucnt, cnt.data(), U * sizeof(uint32_t), err);
        (void) cuda_copy_h2d(d_ptok, ptok.data(), ptok.size() * sizeof(uint32_t), err);
        (void) cuda_copy_h2d(d_pw, pw.data(), pw.size() * sizeof(float), err);
        return static_cast<uint32_t>(ptok.size());
    };

    // 3b. stream8 (WAVE_ALIGN = 1, 2, 0) + cross-DownPar parity
    {
        EnvRestore er_wa("EXTENSA_MOE_S8_WAVE_ALIGN");
        ops::set_moe_stream8_override(1);
        for (const char* wa : {"1", "2", "0"}) {
            set_env_local("EXTENSA_MOE_S8_WAVE_ALIGN", wa);
            const uint32_t B = 8u;
            const uint32_t pairs = upload_routing(B, 14u, 4u);
            if (!ops::nvfp4_experts_batch_grouped(d_ptrs_u8, d_uoff, d_ucnt, 14u, d_ptok, d_pw,
                                                  d_x, d_inter, d_out_u8, B, H, I,
                                                  u8l.g_data_off, u8l.g_scale_off, u8l.u_data_off, u8l.u_scale_off,
                                                  u8l.d_data_off, u8l.d_scale_off, u8l.meta_off, stream, err,
                                                  true, d_xf16, false, nullptr, 0.0f, 0.0f, nullptr, false, nullptr, pairs) ||
                !ops::nvfp4_experts_batch_grouped(d_ptrs_sc6, d_uoff, d_ucnt, 14u, d_ptok, d_pw,
                                                  d_x, d_inter, d_out_sc6, B, H, I,
                                                  sc6l.g_data_off, sc6l.g_scale_off, sc6l.u_data_off, sc6l.u_scale_off,
                                                  sc6l.d_data_off, sc6l.d_scale_off, sc6l.meta_off, stream, err,
                                                  true, d_xf16, true, nullptr, 0.0f, 0.0f, nullptr, false, nullptr, pairs)) {
                std::fprintf(stderr, "FAIL: stream8 launch wa=%s: %s\n", wa, err.c_str());
                ops::set_moe_stream8_override(-1);
                cuda_stream_destroy(stream);
                return false;
            }
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "stream8(wa=%s,B=8,U=14)", wa);
            if (!check_gpu_diff(B, lbl, 0.0f)) {
                ops::set_moe_stream8_override(-1);
                cuda_stream_destroy(stream);
                return false;
            }
        }
        // Check DownPar=1 vs DownPar=4 accuracy (same SC6 weights)
        {
            const uint32_t B = 8u;
            const uint32_t pairs = upload_routing(B, 14u, 4u);
            set_env_local("EXTENSA_MOE_S8_WAVE_ALIGN", "0");
            (void) ops::nvfp4_experts_batch_grouped(d_ptrs_sc6, d_uoff, d_ucnt, 14u, d_ptok, d_pw,
                                                    d_x, d_inter, d_out_u8, B, H, I,
                                                    sc6l.g_data_off, sc6l.g_scale_off, sc6l.u_data_off, sc6l.u_scale_off,
                                                    sc6l.d_data_off, sc6l.d_scale_off, sc6l.meta_off, stream, err,
                                                    true, d_xf16, true, nullptr, 0.0f, 0.0f, nullptr, false, nullptr, pairs);
            set_env_local("EXTENSA_MOE_S8_WAVE_ALIGN", "1");
            (void) ops::nvfp4_experts_batch_grouped(d_ptrs_sc6, d_uoff, d_ucnt, 14u, d_ptok, d_pw,
                                                    d_x, d_inter, d_out_sc6, B, H, I,
                                                    sc6l.g_data_off, sc6l.g_scale_off, sc6l.u_data_off, sc6l.u_scale_off,
                                                    sc6l.d_data_off, sc6l.d_scale_off, sc6l.meta_off, stream, err,
                                                    true, d_xf16, true, nullptr, 0.0f, 0.0f, nullptr, false, nullptr, pairs);
            if (!check_gpu_diff(B, "stream8(DownPar1 vs 4)", 1e-4f)) {
                ops::set_moe_stream8_override(-1);
                cuda_stream_destroy(stream);
                return false;
            }
        }
        ops::set_moe_stream8_override(-1);
    }

    // 3c. f16_tc (stream8=0, B=4) + f16_tc_n32 (B=64) + f32_tc (x_f16=null, B=4)
    {
        ops::set_moe_stream8_override(0);
        const uint32_t pairs4 = upload_routing(4u, 8u, 4u);
        (void) ops::nvfp4_experts_batch_grouped(d_ptrs_u8, d_uoff, d_ucnt, 8u, d_ptok, d_pw,
                                                d_x, d_inter, d_out_u8, 4u, H, I,
                                                u8l.g_data_off, u8l.g_scale_off, u8l.u_data_off, u8l.u_scale_off,
                                                u8l.d_data_off, u8l.d_scale_off, u8l.meta_off, stream, err,
                                                true, d_xf16, false, nullptr, 0.0f, 0.0f, nullptr, false, nullptr, pairs4);
        (void) ops::nvfp4_experts_batch_grouped(d_ptrs_sc6, d_uoff, d_ucnt, 8u, d_ptok, d_pw,
                                                d_x, d_inter, d_out_sc6, 4u, H, I,
                                                sc6l.g_data_off, sc6l.g_scale_off, sc6l.u_data_off, sc6l.u_scale_off,
                                                sc6l.d_data_off, sc6l.d_scale_off, sc6l.meta_off, stream, err,
                                                true, d_xf16, true, nullptr, 0.0f, 0.0f, nullptr, false, nullptr, pairs4);
        if (!check_gpu_diff(4u, "f16_tc(B=4,U=8)", 1e-4f)) { ops::set_moe_stream8_override(-1); cuda_stream_destroy(stream); return false; }

        // f32_tc (x_f16 = nullptr)
        (void) ops::nvfp4_experts_batch_grouped(d_ptrs_u8, d_uoff, d_ucnt, 8u, d_ptok, d_pw,
                                                d_x, d_inter, d_out_u8, 4u, H, I,
                                                u8l.g_data_off, u8l.g_scale_off, u8l.u_data_off, u8l.u_scale_off,
                                                u8l.d_data_off, u8l.d_scale_off, u8l.meta_off, stream, err, true, nullptr);
        (void) ops::nvfp4_experts_batch_grouped(d_ptrs_sc6, d_uoff, d_ucnt, 8u, d_ptok, d_pw,
                                                d_x, d_inter, d_out_sc6, 4u, H, I,
                                                sc6l.g_data_off, sc6l.g_scale_off, sc6l.u_data_off, sc6l.u_scale_off,
                                                sc6l.d_data_off, sc6l.d_scale_off, sc6l.meta_off, stream, err, true, nullptr);
        if (!check_gpu_diff(4u, "f32_tc(B=4,U=8)", 1e-4f)) { ops::set_moe_stream8_override(-1); cuda_stream_destroy(stream); return false; }

        // f16_tc_n32 (B=64)
        const uint32_t pairs64 = upload_routing(64u, 8u, 32u);
        (void) ops::nvfp4_experts_batch_grouped(d_ptrs_u8, d_uoff, d_ucnt, 8u, d_ptok, d_pw,
                                                d_x, d_inter, d_out_u8, 64u, H, I,
                                                u8l.g_data_off, u8l.g_scale_off, u8l.u_data_off, u8l.u_scale_off,
                                                u8l.d_data_off, u8l.d_scale_off, u8l.meta_off, stream, err,
                                                true, d_xf16, false, nullptr, 0.0f, 0.0f, nullptr, false, nullptr, pairs64);
        (void) ops::nvfp4_experts_batch_grouped(d_ptrs_sc6, d_uoff, d_ucnt, 8u, d_ptok, d_pw,
                                                d_x, d_inter, d_out_sc6, 64u, H, I,
                                                sc6l.g_data_off, sc6l.g_scale_off, sc6l.u_data_off, sc6l.u_scale_off,
                                                sc6l.d_data_off, sc6l.d_scale_off, sc6l.meta_off, stream, err,
                                                true, d_xf16, true, nullptr, 0.0f, 0.0f, nullptr, false, nullptr, pairs64);
        if (!check_gpu_diff(64u, "f16_tc_n32(B=64,U=8)", 1e-4f)) { ops::set_moe_stream8_override(-1); cuda_stream_destroy(stream); return false; }

        // fp4_tc n64 & n128 on Blackwell
        if (ops::prefill_fp4_tc_enabled()) {
            const uint32_t pairs_n64 = upload_routing(64u, 8u, 64u);
            (void) ops::nvfp4_experts_batch_grouped(d_ptrs_u8, d_uoff, d_ucnt, 8u, d_ptok, d_pw,
                                                    d_x, d_inter, d_out_u8, 64u, H, I,
                                                    u8l.g_data_off, u8l.g_scale_off, u8l.u_data_off, u8l.u_scale_off,
                                                    u8l.d_data_off, u8l.d_scale_off, u8l.meta_off, stream, err,
                                                    true, d_xf16, true, nullptr, 0.0f, 0.0f, d_xfp4, false, d_ifp4,
                                                    pairs_n64, false, true);
            (void) ops::nvfp4_experts_batch_grouped(d_ptrs_sc6, d_uoff, d_ucnt, 8u, d_ptok, d_pw,
                                                    d_x, d_inter, d_out_sc6, 64u, H, I,
                                                    sc6l.g_data_off, sc6l.g_scale_off, sc6l.u_data_off, sc6l.u_scale_off,
                                                    sc6l.d_data_off, sc6l.d_scale_off, sc6l.meta_off, stream, err,
                                                    true, d_xf16, true, nullptr, 0.0f, 0.0f, d_xfp4, true, d_ifp4,
                                                    pairs_n64, false, true);
            if (!check_gpu_diff(64u, "fp4_tc_n64(B=64,U=8)", 1e-4f)) { ops::set_moe_stream8_override(-1); cuda_stream_destroy(stream); return false; }

            const uint32_t pairs_n128 = upload_routing(128u, 4u, 128u);
            (void) ops::nvfp4_experts_batch_grouped(d_ptrs_u8, d_uoff, d_ucnt, 4u, d_ptok, d_pw,
                                                    d_x, d_inter, d_out_u8, 128u, H, I,
                                                    u8l.g_data_off, u8l.g_scale_off, u8l.u_data_off, u8l.u_scale_off,
                                                    u8l.d_data_off, u8l.d_scale_off, u8l.meta_off, stream, err,
                                                    true, d_xf16, false, nullptr, 0.0f, 0.0f, d_xfp4, false, d_ifp4,
                                                    pairs_n128, false, true);
            (void) ops::nvfp4_experts_batch_grouped(d_ptrs_sc6, d_uoff, d_ucnt, 4u, d_ptok, d_pw,
                                                    d_x, d_inter, d_out_sc6, 128u, H, I,
                                                    sc6l.g_data_off, sc6l.g_scale_off, sc6l.u_data_off, sc6l.u_scale_off,
                                                    sc6l.d_data_off, sc6l.d_scale_off, sc6l.meta_off, stream, err,
                                                    true, d_xf16, true, nullptr, 0.0f, 0.0f, d_xfp4, true, d_ifp4,
                                                    pairs_n128, false, true);
            if (!check_gpu_diff(128u, "fp4_tc_n128(B=128,U=4)", 1e-4f)) { ops::set_moe_stream8_override(-1); cuda_stream_destroy(stream); return false; }
        }
        ops::set_moe_stream8_override(-1);
    }

    // 3d. Live RTX 5060 microbench of stream8 (U=8, 16; B=1, 8) comparing DownPar={4, 2, 1} & Legacy vs SC6!
    {
        EnvRestore er_wa("EXTENSA_MOE_S8_WAVE_ALIGN");
        ops::set_moe_stream8_override(1);
        void *ev0 = nullptr, *ev1 = nullptr;
        (void) cuda_event_create(ev0, err);
        (void) cuda_event_create(ev1, err);
        for (uint32_t U : {8u, 16u}) {
            const uint32_t B = (U == 8u) ? 1u : 8u;
            const uint32_t cnt_u = (U == 8u) ? 1u : 4u;
            const uint32_t pairs = upload_routing(B, U, cnt_u);
            auto bench = [&](const char* label, const char* wa, bool sc6) {
                set_env_local("EXTENSA_MOE_S8_WAVE_ALIGN", wa);
                const auto& l = sc6 ? sc6l : u8l;
                const uint8_t* const* dp = sc6 ? d_ptrs_sc6 : d_ptrs_u8;
                for (int w = 0; w < 20; ++w) {
                    (void) ops::nvfp4_experts_batch_grouped(dp, d_uoff, d_ucnt, U, d_ptok, d_pw,
                                                            d_x, d_inter, d_out_sc6, B, H, I,
                                                            l.g_data_off, l.g_scale_off, l.u_data_off, l.u_scale_off,
                                                            l.d_data_off, l.d_scale_off, l.meta_off, stream, err,
                                                            true, d_xf16, true, nullptr, 0.0f, 0.0f, nullptr, false, nullptr, pairs);
                }
                constexpr int kIters = 200;
                (void) cuda_event_record(ev0, stream, err);
                for (int it = 0; it < kIters; ++it) {
                    (void) ops::nvfp4_experts_batch_grouped(dp, d_uoff, d_ucnt, U, d_ptok, d_pw,
                                                            d_x, d_inter, d_out_sc6, B, H, I,
                                                            l.g_data_off, l.g_scale_off, l.u_data_off, l.u_scale_off,
                                                            l.d_data_off, l.d_scale_off, l.meta_off, stream, err,
                                                            true, d_xf16, true, nullptr, 0.0f, 0.0f, nullptr, false, nullptr, pairs);
                }
                (void) cuda_event_record(ev1, stream, err);
                (void) cuda_event_sync(ev1, err);
                const float ms = cuda_event_elapsed_ms(ev0, ev1) / static_cast<float>(kIters);
                const double bw_gbs = (static_cast<double>(U) * static_cast<double>(l.slot_bytes)) / (ms * 1e6);
                std::printf("  [gpu-bench U=%2u B=%u] %-24s: %.4f ms/call (%.1f GB/s)\n", U, B, label, ms, bw_gbs);
            };
            bench("u8  DownPar=4 (wa=0)", "0", false);
            bench("u8  DownPar=2 (wa=2)", "2", false);
            bench("u8  DownPar=1 (wa=1)", "1", false);
            bench("sc6 DownPar=4 (wa=0)", "0", true);
            bench("sc6 DownPar=1 (wa=1)", "1", true);
        }
        cuda_event_destroy(ev0);
        cuda_event_destroy(ev1);
        ops::set_moe_stream8_override(-1);
    }

    cuda_stream_destroy(stream);
    return true;
}

inline bool test_cpu_k43_cold_ddr5_bench() {
    std::printf("[w2_sc6] 4. Cold DDR5 micro-timing: K=4+3 vs Wave 1 K=7 vs 2-pass...\n");
    const uint32_t H = 2048u;
    const uint32_t I = 512u;
    const auto u8l = make_synth_layout(H, I, false);
    const auto sc6l = make_synth_layout(H, I, true);

    // 64 distinct experts (~108 MiB > 24 MiB L3!) stepped 8 at a time so every call streams cold from DDR5!
    constexpr uint32_t kTotalExp = 64u;
    constexpr uint32_t kBatchU = 8u;
    constexpr uint32_t kK = 7u;
    constexpr uint32_t kB = 8u;

    PinnedArena arena_u8, arena_sc6;
    std::string err;
    if (!arena_u8.reserve_thp_host(kTotalExp * u8l.slot_bytes, err) ||
        !arena_sc6.reserve_thp_host(kTotalExp * sc6l.slot_bytes, err)) {
        std::fprintf(stderr, "FAIL: reserve_thp_host: %s\n", err.c_str());
        return false;
    }

    std::vector<const uint8_t*> u8_all(kTotalExp), sc6_all(kTotalExp);
    for (uint32_t e = 0; e < kTotalExp; ++e) {
        uint8_t* pu = arena_u8.host_base() + static_cast<size_t>(e) * u8l.slot_bytes;
        uint8_t* ps = arena_sc6.host_base() + static_cast<size_t>(e) * sc6l.slot_bytes;
        fill_synth_legacy_slot(pu, u8l, 5000u + e, 0x20u, 0x5Au, false);
        std::unique_ptr<uint8_t[]> dummy;
        (void) convert_legacy_to_sc6_slot(pu, u8l, ps, sc6l, dummy);
        u8_all[e] = pu;
        sc6_all[e] = ps;
    }

    std::vector<float> x_batch(static_cast<size_t>(kB) * H);
    std::mt19937 rng(42u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (float& v : x_batch) v = dist(rng);

    std::vector<uint32_t> u_off(kBatchU), u_cnt(kBatchU, kK), pair_tok;
    std::vector<float> pair_w;
    for (uint32_t u = 0; u < kBatchU; ++u) {
        u_off[u] = static_cast<uint32_t>(pair_tok.size());
        for (uint32_t k = 0; k < kK; ++k) {
            pair_tok.push_back((u + k) % kB);
            pair_w.push_back(0.14f);
        }
    }

    EnvRestore e1("EXTENSA_CPU_K43_MICRO"), e2("EXTENSA_CPU_MICRO_V3");
    auto run_bench = [&](const char* label, const char* k43_v, const char* m3_v, bool sc6) -> double {
        set_env_local("EXTENSA_CPU_K43_MICRO", k43_v);
        set_env_local("EXTENSA_CPU_MICRO_V3", m3_v);
        auto pool_storage = std::make_unique<ops::CpuNvfp4Pool>();
        auto& pool = *pool_storage;
        pool.init(0u);  // default physical-core active pool (e.g. 6P+4E=10T)
        const auto& l = sc6 ? sc6l : u8l;
        const auto& ptrs = sc6 ? sc6_all : u8_all;
        std::vector<float> out(static_cast<size_t>(kB) * H, 0.0f);
        // Warmup 1 full pass through all 64 experts
        for (uint32_t base = 0; base < kTotalExp; base += kBatchU) {
            pool.run_grouped_misses(ptrs.data() + base, u_off.data(), u_cnt.data(), kBatchU,
                                    pair_tok.data(), pair_w.data(), x_batch.data(), out.data(), kB, H, I,
                                    l.g_data_off, l.g_scale_off, l.u_data_off, l.u_scale_off,
                                    l.d_data_off, l.d_scale_off, l.meta_off);
        }
        // Measure 5 sweeps (40 cold 8-expert calls = 320 experts ~540 MB streamed from DDR5!)
        constexpr int kSweeps = 5;
        std::vector<double> sweep_ms;
        sweep_ms.reserve(kSweeps);
        for (int sw = 0; sw < kSweeps; ++sw) {
            const auto t0 = std::chrono::steady_clock::now();
            for (uint32_t base = 0; base < kTotalExp; base += kBatchU) {
                pool.run_grouped_misses(ptrs.data() + base, u_off.data(), u_cnt.data(), kBatchU,
                                        pair_tok.data(), pair_w.data(), x_batch.data(), out.data(), kB, H, I,
                                        l.g_data_off, l.g_scale_off, l.u_data_off, l.u_scale_off,
                                        l.d_data_off, l.d_scale_off, l.meta_off);
            }
            const double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            sweep_ms.push_back(dt / static_cast<double>(kTotalExp / kBatchU));
        }
        std::sort(sweep_ms.begin(), sweep_ms.end());
        const double med_ms = sweep_ms[kSweeps / 2];
        const double gbs = (static_cast<double>(kBatchU) * static_cast<double>(l.slot_bytes)) / (med_ms * 1e6);
        std::printf("  [ddr5 K=7 U=8] %-28s: %.3f ms/call (%.1f GB/s)\n", label, med_ms, gbs);
        return med_ms;
    };

    const double ms_2pass = run_bench("u8  2-pass (K43=0, V3=0)", "0", "0", false);
    const double ms_w1    = run_bench("u8  Wave1  (K43=0, V3=1)", "0", "1", false);
    const double ms_k43   = run_bench("u8  K=4+3  (K43=1, V3=1)", "1", "1", false);
    const double ms_sc6   = run_bench("sc6 K=4+3  (K43=1, V3=1)", "1", "1", true);
    std::printf("  K=4+3 speedup vs 2-pass: %.2f%%, vs Wave1: %.2f%%; SC6+K=4+3 vs u8-2pass: %.2f%%\n",
                (ms_2pass - ms_k43) / ms_2pass * 100.0,
                (ms_w1 - ms_k43) / ms_w1 * 100.0,
                (ms_2pass - ms_sc6) / ms_2pass * 100.0);
    return true;
}

inline bool test_thp_and_l2_pin() {
    std::printf("[w2_sc6] 5. THP (MADV_HUGEPAGE) + Blackwell L2 persistence window checks...\n");
    std::string err;

    // 5a. THP check
    {
        cpu_thp_set_override(1);
        PinnedArena thp_arena;
        if (!thp_arena.reserve_thp_host(8ull << 20, err)) {
            std::fprintf(stderr, "FAIL: reserve_thp_host: %s\n", err.c_str());
            cpu_thp_set_override(-1);
            return false;
        }
        const uintptr_t addr = reinterpret_cast<uintptr_t>(thp_arena.host_base());
        const bool aligned_2m = (addr & ((2ull << 20) - 1ull)) == 0u;
        const bool madv_ok = thp_arena.apply_cpu_thp(true);
        const bool madv_off = thp_arena.apply_cpu_thp(false);
        std::printf("  THP arena: base=0x%llx 2MiB_aligned=%d madv_huge=%d madv_nohuge=%d\n",
                    static_cast<unsigned long long>(addr), aligned_2m ? 1 : 0, madv_ok ? 1 : 0, madv_off ? 1 : 0);
        cpu_thp_set_override(-1);
        if (!aligned_2m) {
            std::fprintf(stderr, "FAIL: THP arena not 2 MiB aligned\n");
            return false;
        }
    }

    // 5b. L2 persistence pinning live CUDA check
    {
        DeviceInfo dev{};
        if (!query_device_info(0, dev, err)) {
            std::fprintf(stderr, "FAIL: query_device_info: %s\n", err.c_str());
            return false;
        }
        std::printf("  GPU L2: l2=%llu MiB, persistingL2CacheMaxSize=%llu MiB, l2_pin_supported=%d, l2_pin_enabled=%d\n",
                    static_cast<unsigned long long>(dev.l2_cache_bytes >> 20),
                    static_cast<unsigned long long>(dev.max_persisting_l2_bytes >> 20),
                    l2_pin_supported() ? 1 : 0, l2_pin_enabled() ? 1 : 0);
        if (dev.max_persisting_l2_bytes > 0ull) {
            uint64_t actual = 0ull;
            if (!cuda_set_persisting_l2_size(8ull << 20, &actual, err) || actual == 0ull) {
                std::fprintf(stderr, "FAIL: cuda_set_persisting_l2_size: %s\n", err.c_str());
                return false;
            }
            VramArena buf;
            void* st = nullptr;
            if (!buf.init(4ull << 20, err) || !cuda_stream_create(st, err)) {
                std::fprintf(stderr, "FAIL: L2 test alloc/stream: %s\n", err.c_str());
                return false;
            }
            if (!set_stream_l2_persist_window(st, buf.base(), 4ull << 20, 1.0f, err)) {
                std::fprintf(stderr, "FAIL: set_stream_l2_persist_window: %s\n", err.c_str());
                cuda_stream_destroy(st);
                return false;
            }
            if (!cuda_memset_zero_async(buf.base(), 4ull << 20, st, err) || !cuda_stream_sync(st, err)) {
                std::fprintf(stderr, "FAIL: L2 pinned stream op: %s\n", err.c_str());
                cuda_stream_destroy(st);
                return false;
            }
            if (!reset_stream_l2_persist_window(st, err) || !cuda_reset_persisting_l2_cache(err)) {
                std::fprintf(stderr, "FAIL: reset L2 persist window: %s\n", err.c_str());
                cuda_stream_destroy(st);
                return false;
            }
            cuda_stream_destroy(st);
            std::printf("  PASS: L2 persistence pinned %llu MiB + AccessPolicyWindow cudaSuccess!\n",
                        static_cast<unsigned long long>(actual >> 20));
        }
    }
    return true;
}

inline bool run_all_w2_sc6_tests() {
    if (!test_sc6_pack_unpack_and_slot_gain()) return false;
    if (!test_sc6_cpu_avx2_parity()) return false;
    if (!test_sc6_gpu_parity_and_bench()) return false;
    if (!test_cpu_k43_cold_ddr5_bench()) return false;
    if (!test_thp_and_l2_pin()) return false;
    std::printf("[w2_sc6] ALL TESTS PASSED!\n");
    return true;
}

}  // namespace extensa::test_w2_sc6
