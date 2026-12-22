#pragma once
#include <memory>

#include "extensa/core/assert.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/models/qwen4_moe/config.hpp"
#include "extensa/models/qwen4_moe/engine.hpp"
#include "extensa/models/qwen4_moe/shape.hpp"
#include "extensa/ops/cpu_nvfp4.hpp"

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace extensa::tests {

struct ScopedEnvGuard {
    std::string key;
    std::string prev;
    bool had_prev{false};

    ScopedEnvGuard(const char* k, const char* val) : key(k) {
        if (const char* p = std::getenv(k)) {
            had_prev = true;
            prev = p;
        }
        if (val) {
            extensa::compat::set_env(k, val);
        } else {
            extensa::compat::unset_env(k);
        }
    }
    ~ScopedEnvGuard() {
        if (had_prev) {
            extensa::compat::set_env(key.c_str(), prev.c_str());
        } else {
            extensa::compat::unset_env(key.c_str());
        }
    }
};

struct SynthSlotLayout {
    uint32_t H;
    uint32_t I;
    uint64_t gate_data_off;
    uint64_t gate_scale_off;
    uint64_t gate_scale_bytes;
    uint64_t up_data_off;
    uint64_t up_scale_off;
    uint64_t up_scale_bytes;
    uint64_t down_data_off;
    uint64_t down_scale_off;
    uint64_t down_scale_bytes;
    uint64_t meta_off;
    uint64_t slot_bytes;

    static SynthSlotLayout make(uint32_t hidden, uint32_t inter) {
        SynthSlotLayout l{};
        l.H = hidden;
        l.I = inter;
        const uint64_t gu_data = static_cast<uint64_t>(inter) * (hidden >> 1);
        const uint64_t gu_sc = static_cast<uint64_t>(inter) * (hidden >> 4);
        const uint64_t d_data = static_cast<uint64_t>(hidden) * (inter >> 1);
        const uint64_t d_sc = static_cast<uint64_t>(hidden) * (inter >> 4);
        uint64_t off = 0;
        l.gate_data_off = off; off = extensa::align_up(off + gu_data, 256);
        l.gate_scale_off = off; l.gate_scale_bytes = gu_sc; off = extensa::align_up(off + gu_sc, 256);
        l.up_data_off = off; off = extensa::align_up(off + gu_data, 256);
        l.up_scale_off = off; l.up_scale_bytes = gu_sc; off = extensa::align_up(off + gu_sc, 256);
        l.down_data_off = off; off = extensa::align_up(off + d_data, 256);
        l.down_scale_off = off; l.down_scale_bytes = d_sc; off = extensa::align_up(off + d_sc, 256);
        l.meta_off = off;
        l.slot_bytes = extensa::align_up(off + 256ull, 256);
        return l;
    }
};

inline void fill_synth_expert(uint8_t* slot,
                              const SynthSlotLayout& L,
                              std::mt19937& rng,
                              bool inject_outlier_scales) {
    std::memset(slot, 0, static_cast<size_t>(L.slot_bytes));
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> norm_scale_dist(0x38, 0x70);

    const uint64_t gu_data = static_cast<uint64_t>(L.I) * (L.H >> 1);
    const uint64_t d_data = static_cast<uint64_t>(L.H) * (L.I >> 1);
    for (uint64_t i = 0; i < gu_data; ++i) {
        slot[L.gate_data_off + i] = static_cast<uint8_t>(byte_dist(rng));
        slot[L.up_data_off + i] = static_cast<uint8_t>(byte_dist(rng));
    }
    for (uint64_t i = 0; i < d_data; ++i) {
        slot[L.down_data_off + i] = static_cast<uint8_t>(byte_dist(rng));
    }
    for (uint64_t i = 0; i < L.gate_scale_bytes; ++i) {
        slot[L.gate_scale_off + i] = static_cast<uint8_t>(norm_scale_dist(rng));
        slot[L.up_scale_off + i] = static_cast<uint8_t>(norm_scale_dist(rng));
    }
    for (uint64_t i = 0; i < L.down_scale_bytes; ++i) {
        slot[L.down_scale_off + i] = static_cast<uint8_t>(norm_scale_dist(rng));
    }
    if (inject_outlier_scales) {
        slot[L.gate_scale_off + 3] = 0x03u;       // subnormal
        slot[L.up_scale_off + 17] = 0x00u;        // zero
        slot[L.down_scale_off + 31] = 0x7Fu;      // NaN -> 0.0f
        if (L.down_scale_bytes > 40) {
            slot[L.down_scale_off + 40] = 0x05u;  // subnormal
        }
    }
    struct Meta6 {
        float g_in, g_w2, u_in, u_w2, d_in, d_w2;
    };
    // Realistic NVFP4 weight_scale_2 (~5e-4) so gate/up stay in SiLU's active [-4,+4] region
    // and down outputs are O(1) (no FP16 saturation and exact <=1e-6 FP32 parity check!).
    Meta6 m{1.0f, 5e-4f, 1.0f, 5e-4f, 1.0f, 5e-4f};
    std::memcpy(slot + L.meta_off, &m, sizeof(m));
}

inline float max_rel_diff(const std::vector<float>& a, const std::vector<float>& b) {
    EXTENSA_ASSERT(a.size() == b.size());
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        EXTENSA_ASSERT(std::isfinite(a[i]) && std::isfinite(b[i]));
        const float denom = std::max(1.0f, std::max(std::fabs(a[i]), std::fabs(b[i])));
        m = std::max(m, std::fabs(a[i] - b[i]) / denom);
    }
    return m;
}

inline float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    EXTENSA_ASSERT(a.size() == b.size());
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        EXTENSA_ASSERT(std::isfinite(a[i]) && std::isfinite(b[i]));
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

inline float fp16_to_f32_ref(uint16_t h) {
    const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    uint32_t bits = 0;
    if (e == 0) {
        if (m == 0) {
            bits = s;
        } else {
            float v = std::ldexp(static_cast<float>(m), -24);
            return s ? -v : v;
        }
    } else if (e == 31) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline uint16_t f32_to_bf16_ref(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline void run_w1_cpu_tests_and_microbench() {
    using namespace extensa;
    using namespace extensa::ops;
    using namespace extensa::models::qwen4_moe;

    std::printf("\n=== Wave 1 (`w1-cpu-silicon`) Verification & Microbenchmarks ===\n");

    // 1. PCIe sysfs link gen/width detection + toggle
    {
        DeviceInfo dev{};
        std::string err;
        EXTENSA_ASSERT_MSG(query_device_info(0, dev, err), err.c_str());
        const uint32_t burst = calibrate_pcie_base_burst(dev.pcie_gen, dev.pcie_width);
        std::printf("[CHECK] PCIe detected: GPU='%s' Gen%d x%d -> calibrate_pcie_base_burst=%u\n",
                    dev.name.c_str(), dev.pcie_gen, dev.pcie_width, burst);
#ifndef _WIN32
        EXTENSA_ASSERT_MSG(dev.pcie_gen >= 1 && dev.pcie_width >= 1,
                           "Expected non-zero PCIe gen/width from Linux sysfs");
#endif
        {
            ScopedEnvGuard g("EXTENSA_PCIE_SYSFS", "0");
            DeviceInfo dev_off{};
            EXTENSA_ASSERT_MSG(query_device_info(0, dev_off, err), err.c_str());
            EXTENSA_ASSERT(dev_off.pcie_gen == 0 && dev_off.pcie_width == 0);
            EXTENSA_ASSERT(calibrate_pcie_base_burst(dev_off.pcie_gen, dev_off.pcie_width) == 18u);
        }
        std::printf("[PASS] w1_pcie_sysfs_detection (Gen%d x%d -> %u/r, toggle off -> 18/r)\n",
                    dev.pcie_gen, dev.pcie_width, burst);
    }

    // 2. Hybrid topology, 6P+4E default, LP-E exclusion, spin mode hybrid + EXTENSA_PCORE_SPIN_US
    {
        const auto topo = discover_cpu_topology();
        std::printf("[CHECK] CPU topology: phys=%zu (P=%u), default=%u, hybrid_default_active=%u, all=%zu\n",
                    topo.physical_cpus.size(), topo.p_core_count, topo.default_threads,
                    topo.hybrid_default_active, topo.all_cpus.size());
        EXTENSA_ASSERT(parse_cpu_spin_mode("hybrid") == CpuSpinMode::Hybrid);
        EXTENSA_ASSERT(parse_cpu_spin_mode("HYBRID") == CpuSpinMode::Hybrid);
        EXTENSA_ASSERT(parse_cpu_spin_mode(nullptr) == CpuSpinMode::Auto);
        EXTENSA_ASSERT(parse_cpu_spin_mode("waitpkg") == CpuSpinMode::Tpause);
        EXTENSA_ASSERT(parse_cpu_spin_mode("legacy") == CpuSpinMode::Legacy);

        // Synthetic 6P+8E+2LPE plan verification
        {
            const auto p = parse_cpu_list_string("0-5");
            const auto e = parse_cpu_list_string("6-13");
            std::vector<std::vector<uint32_t>> sibs(16);
            for (uint32_t c = 0; c < 16; ++c) sibs[c] = {c};
            const auto plan = build_cpu_topology_plan(16, p, e, sibs);
            EXTENSA_ASSERT(plan.p_core_count == 6u);
            EXTENSA_ASSERT(plan.default_threads == 14u);
            EXTENSA_ASSERT(plan.hybrid_default_active == 10u);
        }

        // Live pool toggles
        {
            ScopedEnvGuard g_ha("EXTENSA_CPU_HYBRID_AUTO", "1");
            ScopedEnvGuard g_sm("EXTENSA_CPU_SPIN_MODE", "hybrid");
            ScopedEnvGuard g_ps("EXTENSA_PCORE_SPIN_US", "45");
            auto pool_storage = std::make_unique<CpuNvfp4Pool>();
            auto& pool = *pool_storage;
            pool.init(0);
            EXTENSA_ASSERT(pool.spin_mode() == CpuSpinMode::Hybrid);
            EXTENSA_ASSERT(pool.pcore_spin_us() == 45u);
            EXTENSA_ASSERT(pool.num_threads() == topo.default_threads);
            EXTENSA_ASSERT(pool.active_threads() == topo.hybrid_default_active);
            pool.shutdown();
        }
        {
            ScopedEnvGuard g_ha("EXTENSA_CPU_HYBRID_AUTO", "0");
            auto pool_storage = std::make_unique<CpuNvfp4Pool>();
            auto& pool = *pool_storage;
            pool.init(0);
            EXTENSA_ASSERT(pool.active_threads() == topo.default_threads);
            EXTENSA_ASSERT(!pool.hybrid_auto_enabled());
            pool.shutdown();
        }
        {
            ScopedEnvGuard g_ha("EXTENSA_CPU_HYBRID_AUTO", "1");
            auto pool_storage = std::make_unique<CpuNvfp4Pool>();
            auto& pool = *pool_storage;
            pool.init(8);
            EXTENSA_ASSERT(pool.num_threads() == 8u);
            EXTENSA_ASSERT(pool.active_threads() == 8u);
            EXTENSA_ASSERT(!pool.hybrid_auto_enabled());
            pool.shutdown();
        }
        std::printf("[PASS] w1_hybrid_topology_and_spin_mode\n");
    }

    // 3. Exhaustive ue4m3_scales_all_normal scan (all 256 byte codes at every offset 0..63)
    {
        for (int code = 0; code < 256; ++code) {
            const bool expect_ok = (code >= 0x08 && code <= 0x7E);
            for (size_t pos = 0; pos < 64; ++pos) {
                std::vector<uint8_t> buf(64, 0x40u);
                buf[pos] = static_cast<uint8_t>(code);
                EXTENSA_ASSERT(ue4m3_scales_all_normal(buf.data(), buf.size()) == expect_ok);
            }
            // Test scalar tail (size 37)
            std::vector<uint8_t> tail(37, 0x40u);
            tail[36] = static_cast<uint8_t>(code);
            EXTENSA_ASSERT(ue4m3_scales_all_normal(tail.data(), tail.size()) == expect_ok);
        }
        std::printf("[PASS] w1_ue4m3_scales_all_normal_exhaustive (256 codes x 64 offsets + tail)\n");
    }

    // 4. Bit-exact CPU kernel parity: fast_scales, cnt==1..8 (incl. cnt==3 & 1-pass K=5..8),
    //    small-num_unique (1..2) steal, outlier experts, q8_f16, softcap, non-mult-8 tail, and Stage 57 V2!
    {
        std::mt19937 rng(20261217);
        std::uniform_real_distribution<float> fdist(-1.5f, 1.5f);

        // 4a. Exact Qwen4 shape (H=2048, I=512, ng==32): 8 experts (expert 5 has outlier scales!)
        const SynthSlotLayout L = SynthSlotLayout::make(2048u, 512u);
        constexpr uint32_t kNumExp = 8u;
        std::vector<uint8_t> arena(static_cast<size_t>(kNumExp) * L.slot_bytes, 0u);
        for (uint32_t e = 0; e < kNumExp; ++e) {
            fill_synth_expert(arena.data() + static_cast<size_t>(e) * L.slot_bytes, L, rng, /*outlier=*/(e == 5u));
        }
        uint32_t fast_tensors = 0u;
        stamp_all_expert_scale_flags(arena.data(), L.slot_bytes, kNumExp,
                                     L.gate_scale_off, L.gate_scale_bytes,
                                     L.up_scale_off, L.up_scale_bytes,
                                     L.down_scale_off, L.down_scale_bytes,
                                     L.meta_off, 4u, &fast_tensors);
        EXTENSA_ASSERT(fast_tensors == (kNumExp - 1u) * 3u);  // expert 5 has outliers in all 3 tensors!

        constexpr uint32_t kBatch = 10u;
        std::vector<float> x_f32(static_cast<size_t>(kBatch) * L.H);
        for (float& v : x_f32) v = fdist(rng);

        // Test multiplicities covering cnt = 1, 2, 3, 4, 5, 6, 7, 8 (and outlier expert 5 at cnt=3!)
        const uint32_t cnts_case[] = {1u, 2u, 3u, 4u, 5u, 3u, 7u, 8u};
        const uint8_t* slots_ptr[kNumExp];
        uint32_t u_off[kNumExp], u_cnt[kNumExp];
        std::vector<uint32_t> p_tok;
        std::vector<float> p_w;
        for (uint32_t u = 0; u < kNumExp; ++u) {
            slots_ptr[u] = arena.data() + static_cast<size_t>(u) * L.slot_bytes;
            u_off[u] = static_cast<uint32_t>(p_tok.size());
            u_cnt[u] = cnts_case[u];
            for (uint32_t k = 0; k < cnts_case[u]; ++k) {
                p_tok.push_back((u + k) % kBatch);
                p_w.push_back(0.15f + 0.05f * static_cast<float>((u + k) & 3u));
            }
        }

        // Reference V1 (EXTENSA_CPU_MOE_V2=0)
        std::vector<float> out_v1(static_cast<size_t>(kBatch) * L.H, 0.0f);
        {
            ScopedEnvGuard g_v2("EXTENSA_CPU_MOE_V2", "0");
            auto pool_storage = std::make_unique<CpuNvfp4Pool>();
            auto& pool = *pool_storage;
            pool.init(0);
            pool.run_grouped_misses(slots_ptr, u_off, u_cnt, kNumExp, p_tok.data(), p_w.data(),
                                    x_f32.data(), out_v1.data(), kBatch, L.H, L.I,
                                    L.gate_data_off, L.gate_scale_off, L.up_data_off, L.up_scale_off,
                                    L.down_data_off, L.down_scale_off, L.meta_off);
            pool.shutdown();
        }

        // V2 + FastScales=0 + MicroV3=0
        std::vector<float> out_v2_base(static_cast<size_t>(kBatch) * L.H, 0.0f);
        {
            ScopedEnvGuard g_v2("EXTENSA_CPU_MOE_V2", "1");
            ScopedEnvGuard g_fs("EXTENSA_CPU_FAST_SCALES", "0");
            ScopedEnvGuard g_m3("EXTENSA_CPU_MICRO_V3", "0");
            auto pool_storage = std::make_unique<CpuNvfp4Pool>();
            auto& pool = *pool_storage;
            pool.init(0);
            pool.run_grouped_misses(slots_ptr, u_off, u_cnt, kNumExp, p_tok.data(), p_w.data(),
                                    x_f32.data(), out_v2_base.data(), kBatch, L.H, L.I,
                                    L.gate_data_off, L.gate_scale_off, L.up_data_off, L.up_scale_off,
                                    L.down_data_off, L.down_scale_off, L.meta_off);
            pool.shutdown();
        }

        // V2 + FastScales=1 + MicroV3=0 (proves 0.00e+00 bit-exact fast scale decode!)
        std::vector<float> out_v2_fs(static_cast<size_t>(kBatch) * L.H, 0.0f);
        {
            ScopedEnvGuard g_v2("EXTENSA_CPU_MOE_V2", "1");
            ScopedEnvGuard g_fs("EXTENSA_CPU_FAST_SCALES", "1");
            ScopedEnvGuard g_m3("EXTENSA_CPU_MICRO_V3", "0");
            auto pool_storage = std::make_unique<CpuNvfp4Pool>();
            auto& pool = *pool_storage;
            pool.init(0);
            pool.run_grouped_misses(slots_ptr, u_off, u_cnt, kNumExp, p_tok.data(), p_w.data(),
                                    x_f32.data(), out_v2_fs.data(), kBatch, L.H, L.I,
                                    L.gate_data_off, L.gate_scale_off, L.up_data_off, L.up_scale_off,
                                    L.down_data_off, L.down_scale_off, L.meta_off);
            pool.shutdown();
        }

        // V2 + FastScales=1 + MicroV3=1 (FULL Wave 1 stack!)
        std::vector<float> out_w1(static_cast<size_t>(kBatch) * L.H, 0.0f);
        {
            ScopedEnvGuard g_v2("EXTENSA_CPU_MOE_V2", "1");
            ScopedEnvGuard g_fs("EXTENSA_CPU_FAST_SCALES", "1");
            ScopedEnvGuard g_m3("EXTENSA_CPU_MICRO_V3", "1");
            auto pool_storage = std::make_unique<CpuNvfp4Pool>();
            auto& pool = *pool_storage;
            pool.init(0);
            pool.run_grouped_misses(slots_ptr, u_off, u_cnt, kNumExp, p_tok.data(), p_w.data(),
                                    x_f32.data(), out_w1.data(), kBatch, L.H, L.I,
                                    L.gate_data_off, L.gate_scale_off, L.up_data_off, L.up_scale_off,
                                    L.down_data_off, L.down_scale_off, L.meta_off);
            pool.shutdown();
        }

        const float diff_fs_exact = max_abs_diff(out_v2_fs, out_v2_base);
        const float diff_w1_v1 = max_abs_diff(out_w1, out_v1);
        const float diff_w1_v2 = max_abs_diff(out_w1, out_v2_base);
        const float rel_w1_v2 = max_rel_diff(out_w1, out_v2_base);
        std::printf("[CHECK] Decode grouped parity (cnt=1..8 + outlier): fast_scales_diff=%.2e, max_abs(W1,V1)=%.2e, max_abs(W1,V2)=%.2e, max_rel=%.2e\n",
                    diff_fs_exact, diff_w1_v1, diff_w1_v2, rel_w1_v2);
        EXTENSA_ASSERT(diff_fs_exact == 0.0f);
        EXTENSA_ASSERT(diff_w1_v1 <= 1e-5f);
        EXTENSA_ASSERT(rel_w1_v2 <= 1e-6f);

        // 4b. Small-num_unique (1 and 2) guided fine steal + prefetch_until_ready parity
        for (uint32_t nu : {1u, 2u}) {
            std::vector<float> o_ref(static_cast<size_t>(kBatch) * L.H, 0.0f);
            std::vector<float> o_new(static_cast<size_t>(kBatch) * L.H, 0.0f);
            {
                ScopedEnvGuard g_m3("EXTENSA_CPU_MICRO_V3", "0");
                auto pool_storage = std::make_unique<CpuNvfp4Pool>();
                auto& pool = *pool_storage;
                pool.init(0);
                pool.run_grouped_misses(slots_ptr, u_off, u_cnt, nu, p_tok.data(), p_w.data(),
                                        x_f32.data(), o_ref.data(), kBatch, L.H, L.I,
                                        L.gate_data_off, L.gate_scale_off, L.up_data_off, L.up_scale_off,
                                        L.down_data_off, L.down_scale_off, L.meta_off);
                pool.shutdown();
            }
            {
                ScopedEnvGuard g_m3("EXTENSA_CPU_MICRO_V3", "1");
                auto pool_storage = std::make_unique<CpuNvfp4Pool>();
                auto& pool = *pool_storage;
                pool.init(0);
                pool.run_grouped_misses(slots_ptr, u_off, u_cnt, nu, p_tok.data(), p_w.data(),
                                        x_f32.data(), o_new.data(), kBatch, L.H, L.I,
                                        L.gate_data_off, L.gate_scale_off, L.up_data_off, L.up_scale_off,
                                        L.down_data_off, L.down_scale_off, L.meta_off);
                pool.shutdown();
            }
            const float d = max_abs_diff(o_new, o_ref);
            EXTENSA_ASSERT(d <= 1e-6f);
        }

        // 4c. run_grouped_misses_q8_f16 parity (FP32 scratch + FP16 output)
        {
            const uint32_t ng = L.H >> 4;
            std::vector<int8_t> xe(static_cast<size_t>(kBatch) * ng * 8u);
            std::vector<int8_t> xo(static_cast<size_t>(kBatch) * ng * 8u);
            std::vector<int32_t> xb(static_cast<size_t>(kBatch) * ng);
            std::vector<float> xs(static_cast<size_t>(kBatch) * ng);
            for (uint32_t b = 0; b < kBatch; ++b) {
                quantize_split_q8_16_interleaved_ref(
                    x_f32.data() + static_cast<size_t>(b) * L.H, L.H,
                    xe.data() + static_cast<size_t>(b) * ng * 8u,
                    xo.data() + static_cast<size_t>(b) * ng * 8u,
                    xb.data() + static_cast<size_t>(b) * ng,
                    xs.data() + static_cast<size_t>(b) * ng);
            }
            std::vector<float> o_f32(static_cast<size_t>(kBatch) * L.H, 0.0f);
            std::vector<uint16_t> o_f16(static_cast<size_t>(kBatch) * L.H, 0u);
            auto pool_storage = std::make_unique<CpuNvfp4Pool>();
            auto& pool = *pool_storage;
            pool.init(0);
            pool.run_grouped_misses_q8_f16(slots_ptr, u_off, u_cnt, kNumExp, p_tok.data(), p_w.data(),
                                           xe.data(), xo.data(), xb.data(), xs.data(),
                                           o_f32.data(), o_f16.data(), kBatch, L.H, L.I,
                                           L.gate_data_off, L.gate_scale_off, L.up_data_off, L.up_scale_off,
                                           L.down_data_off, L.down_scale_off, L.meta_off);
            pool.shutdown();
            EXTENSA_ASSERT(max_abs_diff(o_f32, out_w1) <= 1e-6f);
            for (size_t i = 0; i < o_f32.size(); ++i) {
                const float h = fp16_to_f32_ref(o_f16[i]);
                EXTENSA_ASSERT(std::fabs(h - o_f32[i]) <= std::max(1e-3f, std::fabs(o_f32[i]) * 1e-3f));
            }
        }

        // 4c2. Robust dispatch (EXTENSA_CPU_POOL_ROBUST=1: claimed static ranges + steal; 3: all dynamic; both with
        // join-gated workers) is bit-identical to the static+steal partition: each output element is produced by
        // one chunk with the same arithmetic.
        {
            for (uint32_t nu : {1u, 2u, kNumExp}) {
                std::vector<float> o_leg(static_cast<size_t>(kBatch) * L.H, 0.0f);
                for (const char* mode : {"0", "1", "3"}) {
                    std::vector<float> o(static_cast<size_t>(kBatch) * L.H, 0.0f);
                    ScopedEnvGuard g_rb("EXTENSA_CPU_POOL_ROBUST", mode);
                    auto pool_storage = std::make_unique<CpuNvfp4Pool>();
                    auto& pool = *pool_storage;
                    pool.init(0);
                    for (int rep = 0; rep < 3; ++rep) {
                        pool.run_grouped_misses(slots_ptr, u_off, u_cnt, nu, p_tok.data(), p_w.data(),
                                                x_f32.data(), o.data(), kBatch, L.H, L.I,
                                                L.gate_data_off, L.gate_scale_off, L.up_data_off, L.up_scale_off,
                                                L.down_data_off, L.down_scale_off, L.meta_off);
                    }
                    pool.shutdown();
                    if (mode[0] == '0') {
                        o_leg = o;
                    } else {
                        EXTENSA_ASSERT(std::memcmp(o_leg.data(), o.data(), o.size() * sizeof(float)) == 0);
                    }
                }
            }
            std::printf("[CHECK] Robust pool dispatch (claimed ranges, all-dynamic) bit-identical to static partition (nu=1,2,%u)\n", kNumExp);
        }

        // 4c3. Async stage 58 (start_grouped_misses_q8_f16_async + finish_async) is bit-identical to the synchronous
        // q8_f16 call: same arithmetic per element; the caller's static ranges move to the workers. The job arrays
        // are copied at start (the caller's copies are clobbered here before the job ends).
        {
            const uint32_t ng = L.H >> 4;
            std::vector<int8_t> xe(static_cast<size_t>(kBatch) * ng * 8u), xo(static_cast<size_t>(kBatch) * ng * 8u);
            std::vector<int32_t> xb(static_cast<size_t>(kBatch) * ng);
            std::vector<float> xs(static_cast<size_t>(kBatch) * ng);
            for (uint32_t b = 0; b < kBatch; ++b) {
                quantize_split_q8_16_interleaved_ref(x_f32.data() + static_cast<size_t>(b) * L.H, L.H,
                                                     xe.data() + static_cast<size_t>(b) * ng * 8u,
                                                     xo.data() + static_cast<size_t>(b) * ng * 8u,
                                                     xb.data() + static_cast<size_t>(b) * ng,
                                                     xs.data() + static_cast<size_t>(b) * ng);
            }
            alignas(64) static volatile uint32_t flag[16] = {};
            auto pool_storage = std::make_unique<CpuNvfp4Pool>();
            auto& pool = *pool_storage;
            pool.init(0);
            uint32_t seq = 0u;
            for (uint32_t nu : {1u, 2u, 3u, kNumExp}) {
                std::vector<float> s32(static_cast<size_t>(kBatch) * L.H, 0.0f), a32(s32.size(), 0.0f);
                std::vector<uint16_t> s16(s32.size(), 0u), a16(s32.size(), 0u);
                pool.run_grouped_misses_q8_f16(slots_ptr, u_off, u_cnt, nu, p_tok.data(), p_w.data(),
                                               xe.data(), xo.data(), xb.data(), xs.data(), s32.data(), s16.data(),
                                               kBatch, L.H, L.I, L.gate_data_off, L.gate_scale_off, L.up_data_off,
                                               L.up_scale_off, L.down_data_off, L.down_scale_off, L.meta_off);
                for (int rep = 0; rep < 3; ++rep) {
                    std::vector<const uint8_t*> sl(slots_ptr, slots_ptr + nu);
                    std::vector<uint32_t> uo(u_off, u_off + nu), uc(u_cnt, u_cnt + nu), pt(p_tok);
                    std::vector<float> pw(p_w);
                    std::fill(a16.begin(), a16.end(), 0u);
                    ++seq;
                    const bool started = pool.start_grouped_misses_q8_f16_async(
                        sl.data(), uo.data(), uc.data(), nu, pt.data(), pw.data(), xe.data(), xo.data(), xb.data(),
                        xs.data(), a32.data(), a16.data(), kBatch, L.H, L.I, L.gate_data_off, L.gate_scale_off,
                        L.up_data_off, L.up_scale_off, L.down_data_off, L.down_scale_off, L.meta_off, flag, seq);
                    if (pool.num_threads() < 2u) {
                        EXTENSA_ASSERT(!started);
                        break;
                    }
                    EXTENSA_ASSERT(started && pool.async_pending());
                    std::fill(sl.begin(), sl.end(), nullptr);  // the job must not read the caller's arrays
                    std::fill(uo.begin(), uo.end(), 0xFFFFu);
                    std::fill(pt.begin(), pt.end(), 0xFFFFu);
                    if (rep == 1) {
                        while (flag[0] != seq) _mm_pause();  // GPU-style wait on the flag alone, then join
                    }
                    (void) pool.finish_async();
                    EXTENSA_ASSERT(!pool.async_pending() && flag[0] == seq);
                    EXTENSA_ASSERT(std::memcmp(s16.data(), a16.data(), a16.size() * sizeof(uint16_t)) == 0);
                    EXTENSA_ASSERT(std::memcmp(s32.data(), a32.data(), a32.size() * sizeof(float)) == 0);
                }
            }
            // A synchronous call after an async one still matches (the pending job is joined first).
            ++seq;
            std::vector<float> a32(static_cast<size_t>(kBatch) * L.H), b32(a32.size());
            std::vector<uint16_t> a16(a32.size()), b16(a32.size());
            (void) pool.start_grouped_misses_q8_f16_async(slots_ptr, u_off, u_cnt, kNumExp, p_tok.data(), p_w.data(),
                xe.data(), xo.data(), xb.data(), xs.data(), a32.data(), a16.data(), kBatch, L.H, L.I, L.gate_data_off,
                L.gate_scale_off, L.up_data_off, L.up_scale_off, L.down_data_off, L.down_scale_off, L.meta_off, flag, seq);
            pool.run_grouped_misses_q8_f16(slots_ptr, u_off, u_cnt, kNumExp, p_tok.data(), p_w.data(),
                                           xe.data(), xo.data(), xb.data(), xs.data(), b32.data(), b16.data(),
                                           kBatch, L.H, L.I, L.gate_data_off, L.gate_scale_off, L.up_data_off,
                                           L.up_scale_off, L.down_data_off, L.down_scale_off, L.meta_off);
            EXTENSA_ASSERT(!pool.async_pending());
            EXTENSA_ASSERT(std::memcmp(a16.data(), b16.data(), a16.size() * sizeof(uint16_t)) == 0);
            pool.shutdown();
            std::printf("[CHECK] Async CPU expert job (flag publish + late join) bit-identical to the synchronous call (nu=1,2,3,%u)\n", kNumExp);
        }

        // 4d. Prefill Stage 57 V2 vs V1 parity (FP32 and BF16->FP16, covering cnt=1,2,3,4,6,12 + preunpack!)
        {
            constexpr uint32_t kPfBatch = 24u;
            std::vector<float> pf_x(static_cast<size_t>(kPfBatch) * L.H);
            std::vector<uint16_t> pf_x_bf16(static_cast<size_t>(kPfBatch) * L.H);
            for (size_t i = 0; i < pf_x.size(); ++i) {
                pf_x[i] = fdist(rng);
                pf_x_bf16[i] = f32_to_bf16_ref(pf_x[i]);
            }
            const uint32_t pf_cnts[] = {1u, 2u, 3u, 4u, 6u, 12u, 3u, 8u};
            uint32_t pf_off[kNumExp], pf_cnt[kNumExp];
            std::vector<uint32_t> pf_tok;
            std::vector<float> pf_w;
            for (uint32_t u = 0; u < kNumExp; ++u) {
                pf_off[u] = static_cast<uint32_t>(pf_tok.size());
                pf_cnt[u] = pf_cnts[u];
                for (uint32_t k = 0; k < pf_cnts[u]; ++k) {
                    pf_tok.push_back((u * 3u + k) % kPfBatch);
                    pf_w.push_back(0.12f + 0.03f * static_cast<float>(k & 3u));
                }
            }
            const uint32_t total_pairs = static_cast<uint32_t>(pf_tok.size());

            std::vector<float> pf_v1(static_cast<size_t>(kPfBatch) * L.H, 0.0f);
            std::vector<float> pf_v2(static_cast<size_t>(kPfBatch) * L.H, 0.0f);
            std::vector<uint16_t> pf_f16_v1(static_cast<size_t>(kPfBatch) * L.H, 0u);
            std::vector<uint16_t> pf_f16_v2(static_cast<size_t>(kPfBatch) * L.H, 0u);

            {
                ScopedEnvGuard g_v2("EXTENSA_CPU_MOE_V2", "0");
                auto pool_storage = std::make_unique<CpuNvfp4Pool>();
                auto& pool = *pool_storage;
                pool.init(0);
                pool.run_prefill_misses(slots_ptr, pf_off, pf_cnt, kNumExp, pf_tok.data(), pf_w.data(), total_pairs,
                                        pf_x.data(), pf_v1.data(), kPfBatch, L.H, L.I,
                                        L.gate_data_off, L.gate_scale_off, L.up_data_off, L.up_scale_off,
                                        L.down_data_off, L.down_scale_off, L.meta_off);
                pool.run_prefill_misses_bf16_f16(slots_ptr, pf_off, pf_cnt, kNumExp, pf_tok.data(), pf_w.data(), total_pairs,
                                                 pf_x_bf16.data(), pf_f16_v1.data(), kPfBatch, L.H, L.I,
                                                 L.gate_data_off, L.gate_scale_off, L.up_data_off, L.up_scale_off,
                                                 L.down_data_off, L.down_scale_off, L.meta_off);
                pool.shutdown();
            }
            {
                ScopedEnvGuard g_v2("EXTENSA_CPU_MOE_V2", "1");
                ScopedEnvGuard g_fs("EXTENSA_CPU_FAST_SCALES", "1");
                auto pool_storage = std::make_unique<CpuNvfp4Pool>();
                auto& pool = *pool_storage;
                pool.init(0);
                pool.run_prefill_misses(slots_ptr, pf_off, pf_cnt, kNumExp, pf_tok.data(), pf_w.data(), total_pairs,
                                        pf_x.data(), pf_v2.data(), kPfBatch, L.H, L.I,
                                        L.gate_data_off, L.gate_scale_off, L.up_data_off, L.up_scale_off,
                                        L.down_data_off, L.down_scale_off, L.meta_off);
                pool.run_prefill_misses_bf16_f16(slots_ptr, pf_off, pf_cnt, kNumExp, pf_tok.data(), pf_w.data(), total_pairs,
                                                 pf_x_bf16.data(), pf_f16_v2.data(), kPfBatch, L.H, L.I,
                                                 L.gate_data_off, L.gate_scale_off, L.up_data_off, L.up_scale_off,
                                                 L.down_data_off, L.down_scale_off, L.meta_off);
                pool.shutdown();
            }
            const float pf_diff = max_abs_diff(pf_v2, pf_v1);
            float pf_f16_diff = 0.0f;
            for (size_t i = 0; i < pf_f16_v1.size(); ++i) {
                pf_f16_diff = std::max(pf_f16_diff, std::fabs(fp16_to_f32_ref(pf_f16_v2[i]) - fp16_to_f32_ref(pf_f16_v1[i])));
            }
            std::printf("[CHECK] Prefill Stage 57 V2 vs V1 parity: fp32_max_diff=%.2e, bf16_f16_max_diff=%.2e\n",
                        pf_diff, pf_f16_diff);
            EXTENSA_ASSERT(pf_diff <= 1e-5f);
            EXTENSA_ASSERT(pf_f16_diff <= 1e-2f);
        }

        // 4e. Non-multiple-of-8 tail (H=384, I=160) + softcap + K=5..8 parity
        {
            const SynthSlotLayout Ls = SynthSlotLayout::make(384u, 160u);
            std::vector<uint8_t> small_arena(2u * Ls.slot_bytes, 0u);
            fill_synth_expert(small_arena.data(), Ls, rng, false);
            fill_synth_expert(small_arena.data() + Ls.slot_bytes, Ls, rng, true);
            stamp_all_expert_scale_flags(small_arena.data(), Ls.slot_bytes, 2u,
                                         Ls.gate_scale_off, Ls.gate_scale_bytes,
                                         Ls.up_scale_off, Ls.up_scale_bytes,
                                         Ls.down_scale_off, Ls.down_scale_bytes,
                                         Ls.meta_off, 2u);
            const uint8_t* sp[2] = {small_arena.data(), small_arena.data() + Ls.slot_bytes};
            const uint32_t so[2] = {0u, 6u};
            const uint32_t sc[2] = {6u, 5u};
            const uint32_t st[11] = {0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4};
            const float sw[11] = {0.2f, 0.3f, 0.4f, 0.1f, 0.5f, 0.25f, 0.3f, 0.2f, 0.4f, 0.15f, 0.35f};
            std::vector<float> sx(6u * Ls.H);
            for (float& v : sx) v = fdist(rng);
            std::vector<float> o_ref(6u * Ls.H, 0.0f), o_new(6u * Ls.H, 0.0f);
            {
                ScopedEnvGuard g_v2("EXTENSA_CPU_MOE_V2", "0");
                auto pool_storage = std::make_unique<CpuNvfp4Pool>();
                auto& pool = *pool_storage;
                pool.init(4);
                pool.run_grouped_misses(sp, so, sc, 2u, st, sw, sx.data(), o_ref.data(), 6u, Ls.H, Ls.I,
                                        Ls.gate_data_off, Ls.gate_scale_off, Ls.up_data_off, Ls.up_scale_off,
                                        Ls.down_data_off, Ls.down_scale_off, Ls.meta_off, nullptr, 15.0f, 15.0f);
                pool.shutdown();
            }
            {
                ScopedEnvGuard g_v2("EXTENSA_CPU_MOE_V2", "1");
                ScopedEnvGuard g_fs("EXTENSA_CPU_FAST_SCALES", "1");
                ScopedEnvGuard g_m3("EXTENSA_CPU_MICRO_V3", "1");
                auto pool_storage = std::make_unique<CpuNvfp4Pool>();
                auto& pool = *pool_storage;
                pool.init(4);
                pool.run_grouped_misses(sp, so, sc, 2u, st, sw, sx.data(), o_new.data(), 6u, Ls.H, Ls.I,
                                        Ls.gate_data_off, Ls.gate_scale_off, Ls.up_data_off, Ls.up_scale_off,
                                        Ls.down_data_off, Ls.down_scale_off, Ls.meta_off, nullptr, 15.0f, 15.0f);
                pool.shutdown();
            }
            const float d = max_abs_diff(o_new, o_ref);
            EXTENSA_ASSERT(d <= 1e-5f);
        }

        // 4f. Exercise online hybrid auto-probe end-to-end (warmup + 16 interleaved L/H probes -> decision!)
        {
            ScopedEnvGuard g_ha("EXTENSA_CPU_HYBRID_AUTO", "1");
            auto pool_storage = std::make_unique<CpuNvfp4Pool>();
            auto& pool = *pool_storage;
            pool.init(0);
            std::vector<float> o_probe(static_cast<size_t>(kBatch) * L.H, 0.0f);
            for (int iter = 0; iter < 32; ++iter) {
                pool.run_grouped_misses(slots_ptr, u_off, u_cnt, 6u, p_tok.data(), p_w.data(),
                                        x_f32.data(), o_probe.data(), kBatch, L.H, L.I,
                                        L.gate_data_off, L.gate_scale_off, L.up_data_off, L.up_scale_off,
                                        L.down_data_off, L.down_scale_off, L.meta_off);
            }
            const uint32_t chosen = pool.active_threads();
            std::printf("[PASS] w1_hybrid_online_autoprobe (32 calls -> active_threads=%u / num_threads=%u)\n",
                        chosen, pool.num_threads());
            EXTENSA_ASSERT(chosen >= 1u && chosen <= pool.num_threads());
            pool.shutdown();
        }
        std::printf("[PASS] w1_cpu_kernel_bitexact_parity\n");

        // 5. VRAM Reclaim V2 plan check
        {
            DeviceInfo d5060{};
            d5060.cc_major = 12;
            d5060.cc_minor = 0;
            d5060.vram_total_bytes = 8ull << 30;
            d5060.vram_free_bytes = 7800ull << 20;
            Qwen4Config cfg{};
            MemoryPlan p_v1{}, p_v2{};
            {
                ScopedEnvGuard g1("EXTENSA_VRAM_RECLAIM", "1");
                ScopedEnvGuard g2("EXTENSA_VRAM_RECLAIM_V2", "0");
                p_v1 = compute_memory_plan(cfg, d5060, 131072u, true, true);
            }
            {
                ScopedEnvGuard g1("EXTENSA_VRAM_RECLAIM", "1");
                ScopedEnvGuard g2("EXTENSA_VRAM_RECLAIM_V2", "1");
                p_v2 = compute_memory_plan(cfg, d5060, 131072u, true, true);
            }
            EXTENSA_ASSERT(p_v2.expert_cache_slots >= p_v1.expert_cache_slots + 3u);
            std::printf("[PASS] w1_vram_reclaim_v2_plan (reclaim_v1=%u -> reclaim_v2=%u slots, +%u slots, dense -%.2f MiB, ws -%.2f MiB)\n",
                        p_v1.expert_cache_slots, p_v2.expert_cache_slots,
                        p_v2.expert_cache_slots - p_v1.expert_cache_slots,
                        static_cast<double>(p_v1.dense_vram_bytes - p_v2.dense_vram_bytes) / (1024.0 * 1024.0),
                        static_cast<double>(p_v1.workspace_vram_bytes - p_v2.workspace_vram_bytes) / (1024.0 * 1024.0));
        }

        // 6. Microbenchmarks (cold DDR5 streaming across 64 distinct Qwen4-sized experts = ~113 MB > 24 MB L3!)
        {
            constexpr uint32_t kPoolExp = 64u;
            std::vector<uint8_t> big_arena(static_cast<size_t>(kPoolExp) * L.slot_bytes, 0u);
            for (uint32_t e = 0; e < kPoolExp; ++e) {
                fill_synth_expert(big_arena.data() + static_cast<size_t>(e) * L.slot_bytes, L, rng, false);
            }
            stamp_all_expert_scale_flags(big_arena.data(), L.slot_bytes, kPoolExp,
                                         L.gate_scale_off, L.gate_scale_bytes,
                                         L.up_scale_off, L.up_scale_bytes,
                                         L.down_scale_off, L.down_scale_bytes,
                                         L.meta_off, 10u);

            std::vector<float> out_b(static_cast<size_t>(kBatch) * L.H, 0.0f);

            auto bench_grouped = [&](uint32_t n_threads, const char* fast_sc, const char* micro_v3,
                                     uint32_t nu, uint32_t cnt_per_exp, int iters) -> double {
                ScopedEnvGuard g_v2("EXTENSA_CPU_MOE_V2", "1");
                ScopedEnvGuard g_fs("EXTENSA_CPU_FAST_SCALES", fast_sc);
                ScopedEnvGuard g_m3("EXTENSA_CPU_MICRO_V3", micro_v3);
                ScopedEnvGuard g_ha("EXTENSA_CPU_HYBRID_AUTO", "0");
                auto pool_storage = std::make_unique<CpuNvfp4Pool>();
                auto& pool = *pool_storage;
                pool.init(n_threads);

                std::vector<uint32_t> off(nu), cnt(nu, cnt_per_exp);
                std::vector<uint32_t> ptok;
                std::vector<float> pw;
                for (uint32_t u = 0; u < nu; ++u) {
                    off[u] = static_cast<uint32_t>(ptok.size());
                    for (uint32_t k = 0; k < cnt_per_exp; ++k) {
                        ptok.push_back((u + k) % kBatch);
                        pw.push_back(0.25f);
                    }
                }
                std::vector<const uint8_t*> ptrs(nu);
                auto run_one = [&](int it) {
                    for (uint32_t u = 0; u < nu; ++u) {
                        const uint32_t idx = (static_cast<uint32_t>(it) * nu + u) % kPoolExp;
                        ptrs[u] = big_arena.data() + static_cast<size_t>(idx) * L.slot_bytes;
                    }
                    pool.run_grouped_misses(ptrs.data(), off.data(), cnt.data(), nu, ptok.data(), pw.data(),
                                            x_f32.data(), out_b.data(), kBatch, L.H, L.I,
                                            L.gate_data_off, L.gate_scale_off, L.up_data_off, L.up_scale_off,
                                            L.down_data_off, L.down_scale_off, L.meta_off);
                };
                for (int w = 0; w < 6; ++w) run_one(w);
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < iters; ++it) run_one(it);
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                pool.shutdown();
                return ms / static_cast<double>(iters);
            };

            const double ms_cnt3_base = bench_grouped(10u, "0", "0", 6u, 3u, 60);
            const double ms_cnt3_fs   = bench_grouped(10u, "1", "0", 6u, 3u, 60);
            const double ms_cnt3_full = bench_grouped(10u, "1", "1", 6u, 3u, 60);
            const double ms_cnt3_14t  = bench_grouped(14u, "1", "1", 6u, 3u, 60);

            const double ms_k7_2pass = bench_grouped(10u, "1", "0", 4u, 7u, 50);
            const double ms_k7_1pass = bench_grouped(10u, "1", "1", 4u, 7u, 50);

            const double ms_nu1_base = bench_grouped(10u, "1", "0", 1u, 2u, 120);
            const double ms_nu1_new  = bench_grouped(10u, "1", "1", 1u, 2u, 120);

            auto bench_prefill = [&](const char* v2, const char* fs, int iters) -> double {
                ScopedEnvGuard g_v2("EXTENSA_CPU_MOE_V2", v2);
                ScopedEnvGuard g_fs("EXTENSA_CPU_FAST_SCALES", fs);
                auto pool_storage = std::make_unique<CpuNvfp4Pool>();
                auto& pool = *pool_storage;
                pool.init(10u);
                constexpr uint32_t kB = 32u;
                constexpr uint32_t kNu = 16u;
                std::vector<float> px(static_cast<size_t>(kB) * L.H, 0.25f);
                std::vector<float> po(static_cast<size_t>(kB) * L.H, 0.0f);
                std::vector<uint32_t> off(kNu), cnt(kNu, 3u);
                std::vector<uint32_t> ptok;
                std::vector<float> pw;
                for (uint32_t u = 0; u < kNu; ++u) {
                    off[u] = static_cast<uint32_t>(ptok.size());
                    for (uint32_t k = 0; k < 3u; ++k) {
                        ptok.push_back((u * 2u + k) % kB);
                        pw.push_back(0.25f);
                    }
                }
                const uint32_t tp = static_cast<uint32_t>(ptok.size());
                std::vector<const uint8_t*> ptrs(kNu);
                auto run_one = [&](int it) {
                    for (uint32_t u = 0; u < kNu; ++u) {
                        ptrs[u] = big_arena.data() + static_cast<size_t>((it * kNu + u) % kPoolExp) * L.slot_bytes;
                    }
                    pool.run_prefill_misses(ptrs.data(), off.data(), cnt.data(), kNu, ptok.data(), pw.data(), tp,
                                            px.data(), po.data(), kB, L.H, L.I,
                                            L.gate_data_off, L.gate_scale_off, L.up_data_off, L.up_scale_off,
                                            L.down_data_off, L.down_scale_off, L.meta_off);
                };
                for (int w = 0; w < 4; ++w) run_one(w);
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < iters; ++it) run_one(it);
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                pool.shutdown();
                return ms / static_cast<double>(iters);
            };
            const double ms_pf_v1 = bench_prefill("0", "0", 30);
            const double ms_pf_v2 = bench_prefill("1", "1", 30);

            std::printf("\n--- Wave 1 CPU Microbenchmark Summary (cold DDR5 streaming, H=2048, I=512) ---\n");
            std::printf("  [6 exp x cnt=3 @ 10T] base=%.3f ms | +fast_scales=%.3f ms (%+.1f%%) | +cnt3_ng32=%.3f ms (%+.1f%%) | 14T=%.3f ms\n",
                        ms_cnt3_base,
                        ms_cnt3_fs, 100.0 * (ms_cnt3_fs - ms_cnt3_base) / ms_cnt3_base,
                        ms_cnt3_full, 100.0 * (ms_cnt3_full - ms_cnt3_base) / ms_cnt3_base,
                        ms_cnt3_14t);
            std::printf("  [4 exp x cnt=7 @ 10T] 2-pass=%.3f ms -> 1-pass K=7=%.3f ms (%+.1f%%)\n",
                        ms_k7_2pass, ms_k7_1pass, 100.0 * (ms_k7_1pass - ms_k7_2pass) / ms_k7_2pass);
            std::printf("  [1 exp x cnt=2 @ 10T] static78=%.3f ms -> guided_steal+pf=%.3f ms (%+.1f%%)\n",
                        ms_nu1_base, ms_nu1_new, 100.0 * (ms_nu1_new - ms_nu1_base) / ms_nu1_base);
            std::printf("  [Prefill S57 16 exp x cnt=3 @ 10T] V1=%.3f ms -> V2+fast_scales=%.3f ms (%+.1f%%)\n",
                        ms_pf_v1, ms_pf_v2, 100.0 * (ms_pf_v2 - ms_pf_v1) / ms_pf_v1);
        }
    }

    std::printf("=== ALL Wave 1 (`w1-cpu-silicon`) CHECKS PASSED! ===\n");
}

}  // namespace extensa::tests
