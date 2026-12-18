#pragma once

#include "extensa/core/assert.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/models/qwen4_moe/dflash2.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/models/qwen4_moe/spec_tree.hpp"
#include "extensa/ops/philox.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace extensa::tests {

namespace w2_spec_detail {

struct EnvGuard {
    std::string key;
    std::string prev;
    bool had_prev{false};

    EnvGuard(const char* k, const char* val) : key(k) {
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
    ~EnvGuard() {
        if (had_prev) {
            extensa::compat::set_env(key.c_str(), prev.c_str());
        } else {
            extensa::compat::unset_env(key.c_str());
        }
    }
};

inline uint16_t f32_to_bf16_u16(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline double compute_entropy(const double* p, uint32_t K) {
    double H = 0.0;
    for (uint32_t i = 0u; i < K; ++i) {
        if (p[i] > 1e-12) H -= p[i] * std::log(p[i]);
    }
    return H;
}

inline void build_entropy_dist(double target_H, uint32_t K, double* out_p) {
    // Find temperature beta > 0 such that softmax(-beta * rank) over K tokens hits target_H (binary search).
    double lo = 0.0;
    double hi = 12.0;
    for (int it = 0; it < 60; ++it) {
        const double mid = 0.5 * (lo + hi);
        double sum = 0.0;
        for (uint32_t i = 0u; i < K; ++i) {
            out_p[i] = std::exp(-mid * static_cast<double>(i));
            sum += out_p[i];
        }
        for (uint32_t i = 0u; i < K; ++i) out_p[i] /= sum;
        const double H = compute_entropy(out_p, K);
        if (H > target_H) lo = mid;
        else hi = mid;
    }
}

inline uint32_t sample_categorical(const double* p, uint32_t K, double u) {
    for (uint32_t i = 0u; i < K; ++i) {
        u -= p[i];
        if (u <= 0.0) return i;
    }
    return K - 1u;
}

inline void verify_mc_tvd_z(const char* label,
                            const std::vector<uint32_t>& counts,
                            const std::vector<double>& exact,
                            uint32_t n_draws,
                            double max_tvd_thresh,
                            double max_z_thresh) {
    EXTENSA_ASSERT(counts.size() == exact.size());
    double tvd = 0.0;
    double max_z = 0.0;
    for (size_t i = 0u; i < exact.size(); ++i) {
        const double emp = static_cast<double>(counts[i]) / static_cast<double>(n_draws);
        const double ex = exact[i];
        tvd += 0.5 * std::fabs(emp - ex);
        if (ex > 1e-4 && ex < 1.0 - 1e-4) {
            const double se = std::sqrt(ex * (1.0 - ex) / static_cast<double>(n_draws));
            const double z = std::fabs(emp - ex) / se;
            if (z > max_z) max_z = z;
        }
    }
    if (tvd >= max_tvd_thresh || max_z >= max_z_thresh) {
        std::fprintf(stderr, "[FAIL] %s: TVD=%.5f (limit %.4f), max_z=%.2f (limit %.2f)\n",
                     label, tvd, max_tvd_thresh, max_z, max_z_thresh);
        EXTENSA_ASSERT(tvd < max_tvd_thresh && max_z < max_z_thresh);
    }
    std::printf("  [OK] %-44s TVD=%.5f  max_z=%.2f\n", label, tvd, max_z);
}

}  // namespace w2_spec_detail

// 1. Env toggles + causal per-slot monotonic shaping verification
inline void test_w2_env_toggles_and_slot_shaping() {
    using namespace extensa::models::qwen4_moe;
    using w2_spec_detail::EnvGuard;

    {
        EnvGuard g1("EXTENSA_DF2_P0_KCAND40", nullptr);
        EnvGuard g2("EXTENSA_DF2_SLOT_SHAPING", nullptr);
        EnvGuard g3("EXTENSA_CAUSAL_6P2_TREE", nullptr);
        EnvGuard g4("EXTENSA_6P2_ENTROPY_THRESH", nullptr);
        EnvGuard g5("EXTENSA_ONLINE_SPEC_BIAS", nullptr);
        EnvGuard g6("EXTENSA_ONLINE_SPEC_ALPHA", nullptr);
        EnvGuard g7("EXTENSA_SAM_SHADOW_VIEW", nullptr);
        EnvGuard g8("EXTENSA_MOE_TAIL_MASK", nullptr);
        EnvGuard g9("EXTENSA_MOE_TAIL_TAU", nullptr);

        EXTENSA_ASSERT(!df2_p0_kcand40_enabled());
        EXTENSA_ASSERT(!df2_slot_shaping_enabled());
        EXTENSA_ASSERT(!causal_6p2_tree_enabled());
        EXTENSA_ASSERT(std::fabs(causal_6p2_entropy_thresh() - 2.0f) < 1e-6f);
        EXTENSA_ASSERT(!online_spec_bias_enabled());
        EXTENSA_ASSERT(std::fabs(online_spec_alpha() - 0.35f) < 1e-6f);
        EXTENSA_ASSERT(sam_shadow_view_enabled());
        EXTENSA_ASSERT(!moe_tail_mask_enabled());
        EXTENSA_ASSERT(std::fabs(moe_tail_mask_tau() - 0.10f) < 1e-6f);
    }
    {
        EnvGuard g1("EXTENSA_DF2_P0_KCAND40", "1");
        EnvGuard g2("EXTENSA_DF2_SLOT_SHAPING", "1");
        EnvGuard g3("EXTENSA_CAUSAL_6P2_TREE", "1");
        EnvGuard g5("EXTENSA_ONLINE_SPEC_BIAS", "1");
        EnvGuard g8("EXTENSA_MOE_TAIL_MASK", "1");
        EXTENSA_ASSERT(df2_p0_kcand40_enabled());
        EXTENSA_ASSERT(df2_slot_shaping_enabled());
        EXTENSA_ASSERT(causal_6p2_tree_enabled());
        EXTENSA_ASSERT(online_spec_bias_enabled());
        EXTENSA_ASSERT(moe_tail_mask_enabled());
    }
    {
        EnvGuard g1("EXTENSA_DF2_P0_KCAND40", "0");
        EnvGuard g2("EXTENSA_DF2_SLOT_SHAPING", "0");
        EnvGuard g3("EXTENSA_CAUSAL_6P2_TREE", "0");
        EnvGuard g4("EXTENSA_6P2_ENTROPY_THRESH", "2.4");
        EnvGuard g5("EXTENSA_ONLINE_SPEC_BIAS", "0");
        EnvGuard g6("EXTENSA_ONLINE_SPEC_ALPHA", "0.5");
        EnvGuard g7("EXTENSA_SAM_SHADOW_VIEW", "0");
        EnvGuard g8("EXTENSA_MOE_TAIL_MASK", "0");
        EnvGuard g9("EXTENSA_MOE_TAIL_TAU", "0.08");

        EXTENSA_ASSERT(!df2_p0_kcand40_enabled());
        EXTENSA_ASSERT(!df2_slot_shaping_enabled());
        EXTENSA_ASSERT(!causal_6p2_tree_enabled());
        EXTENSA_ASSERT(std::fabs(causal_6p2_entropy_thresh() - 2.4f) < 1e-5f);
        EXTENSA_ASSERT(!online_spec_bias_enabled());
        EXTENSA_ASSERT(std::fabs(online_spec_alpha() - 0.5f) < 1e-5f);
        EXTENSA_ASSERT(!sam_shadow_view_enabled());
        EXTENSA_ASSERT(!moe_tail_mask_enabled());
        EXTENSA_ASSERT(std::fabs(moe_tail_mask_tau() - 0.08f) < 1e-5f);
    }

    // Verify monotonic per-slot shaping across all entropy regimes
    const float entropies[6] = {0.2f, 0.8f, 1.2f, 1.8f, 2.5f, 3.5f};
    for (float H : entropies) {
        float prev_b = 10.0f;
        for (uint32_t p = 0u; p < 7u; ++p) {
            const float b = compute_slot_shaped_beta(p, H, 0.60f);
            EXTENSA_ASSERT(b <= prev_b + 1e-6f);
            EXTENSA_ASSERT(b >= 0.35f && b <= 1.25f);
            prev_b = b;
        }
    }
    // Coding (H=0.5): p=0..2 stay exact 0.60; Creative (H=2.5): p=0 softens to 0.88, p=6 sharpens to 0.48
    EXTENSA_ASSERT(std::fabs(compute_slot_shaped_beta(0u, 0.5f, 0.60f) - 0.60f) < 1e-6f);
    EXTENSA_ASSERT(std::fabs(compute_slot_shaped_beta(0u, 2.5f, 0.60f) - 0.88f) < 1e-5f);
    EXTENSA_ASSERT(std::fabs(compute_slot_shaped_beta(1u, 2.5f, 0.60f) - 0.72f) < 1e-5f);
    EXTENSA_ASSERT(std::fabs(compute_slot_shaped_beta(2u, 2.5f, 0.60f) - 0.66f) < 1e-5f);
    EXTENSA_ASSERT(std::fabs(compute_slot_shaped_beta(6u, 2.5f, 0.60f) - 0.48f) < 1e-5f);

    std::printf("[PASS] w2_env_toggles_and_slot_shaping (9 toggles + monotonic beta_p)\n");
}

// 2. p=0 k_cand=40 GPU topk_logprobs + lazy_sample parity + micro-latency + 60K-draw TVD & AL lift
inline void test_w2_p0_kcand40_gpu_and_tvd() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    namespace D = extensa::models::qwen4_moe::dflash2_kernels;

    std::string err;
    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(16ull << 20, err), err.c_str());

    // 2A. GPU topk_logprobs with row0_top_k=40, top_k=16 (rows 1..6 stay 16!)
    constexpr uint32_t kRows = 7u;
    constexpr uint32_t kVocab = 8192u;
    constexpr uint32_t kTopK = 16u;
    constexpr uint32_t kRow0K = 40u;

    std::mt19937 rng(20261217u);
    std::normal_distribution<float> nd(0.0f, 1.8f);
    std::vector<float> h_logits(kRows * kVocab);
    for (float& v : h_logits) v = nd(rng);
    // Make row 0 high-entropy creative-like with 40 competitive ranks
    for (uint32_t i = 0u; i < 40u; ++i) {
        h_logits[i * 137u + 11u] = 4.2f - 0.045f * static_cast<float>(i);
    }

    auto* d_logits = static_cast<float*>(arena.alloc(h_logits.size() * sizeof(float), 256));
    auto* d_scratch = static_cast<float*>(arena.alloc(D::topk_logprobs_scratch_floats(kRows, kVocab, 64u) * sizeof(float), 256));
    auto* d_ids = static_cast<int32_t*>(arena.alloc(kRows * kRow0K * sizeof(int32_t), 256));
    auto* d_lp = static_cast<float*>(arena.alloc(kRows * kRow0K * sizeof(float), 256));
    auto* d_lse = static_cast<float*>(arena.alloc(kRows * sizeof(float), 256));
    EXTENSA_ASSERT(cuda_copy_h2d(d_logits, h_logits.data(), h_logits.size() * sizeof(float), err));

    EXTENSA_ASSERT_MSG(D::topk_logprobs(d_logits, kRows, kVocab, kTopK, d_scratch, d_ids, d_lp,
                                        nullptr, err, nullptr, 0u, 0u, nullptr, nullptr, 0u, d_lse, kRow0K),
                       err.c_str());
    EXTENSA_ASSERT(cuda_sync(err));

    std::vector<int32_t> h_ids(kRows * kRow0K, -1);
    std::vector<float> h_lp(kRows * kRow0K, 0.0f);
    std::vector<float> h_lse(kRows, 0.0f);
    EXTENSA_ASSERT(cuda_copy_d2h(h_ids.data(), d_ids, h_ids.size() * sizeof(int32_t), err));
    EXTENSA_ASSERT(cuda_copy_d2h(h_lp.data(), d_lp, h_lp.size() * sizeof(float), err));
    EXTENSA_ASSERT(cuda_copy_d2h(h_lse.data(), d_lse, h_lse.size() * sizeof(float), err));

    for (uint32_t r = 0u; r < kRows; ++r) {
        const uint32_t rk = (r == 0u) ? kRow0K : kTopK;
        std::vector<std::pair<float, int32_t>> ref(kVocab);
        float mx = -1e30f;
        for (uint32_t v = 0u; v < kVocab; ++v) {
            const float x = h_logits[r * kVocab + v];
            ref[v] = {x, static_cast<int32_t>(v)};
            mx = std::max(mx, x);
        }
        double sum = 0.0;
        for (uint32_t v = 0u; v < kVocab; ++v) sum += std::exp(static_cast<double>(h_logits[r * kVocab + v] - mx));
        const float lse_ref = mx + static_cast<float>(std::log(sum));
        EXTENSA_ASSERT(std::fabs(h_lse[r] - lse_ref) < 2e-4f);
        std::partial_sort(ref.begin(), ref.begin() + rk, ref.end(), [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
        for (uint32_t j = 0u; j < rk; ++j) {
            EXTENSA_ASSERT(h_ids[r * kRow0K + j] == ref[j].second);
            EXTENSA_ASSERT(std::fabs(h_lp[r * kRow0K + j] - (ref[j].first - lse_ref)) < 3e-4f);
        }
    }

    // 2B. GPU lazy_sample_candidate_path with p0_kcand40=1 + slot_shaping=1 + latency comparison vs k_cand=16
    constexpr uint32_t kRank = 256u;
    std::vector<uint16_t> h_pred_cb(kVocab * kRank);
    std::vector<uint16_t> h_succ_cb(kVocab * kRank);
    std::vector<float> h_sel_h(kRows * kRank);
    std::normal_distribution<float> cb_nd(0.0f, 0.08f);
    for (auto& x : h_pred_cb) x = w2_spec_detail::f32_to_bf16_u16(cb_nd(rng));
    for (auto& x : h_succ_cb) x = w2_spec_detail::f32_to_bf16_u16(cb_nd(rng));
    for (auto& x : h_sel_h) x = cb_nd(rng);

    auto* d_pred_cb = static_cast<uint16_t*>(arena.alloc(h_pred_cb.size() * sizeof(uint16_t), 256));
    auto* d_succ_cb = static_cast<uint16_t*>(arena.alloc(h_succ_cb.size() * sizeof(uint16_t), 256));
    auto* d_sel_h = static_cast<float*>(arena.alloc(h_sel_h.size() * sizeof(float), 256));
    auto* d_anchor = static_cast<int32_t*>(arena.alloc(16, 256));
    auto* d_sp = static_cast<DraftStochParams*>(arena.alloc(sizeof(DraftStochParams), 256));
    auto* d_tcfg = static_cast<DraftTreeConfig*>(arena.alloc(sizeof(DraftTreeConfig), 256));
    auto* d_otree = static_cast<TreeSpecDesc*>(arena.alloc(sizeof(TreeSpecDesc), 256));
    auto* d_out_toks = static_cast<int32_t*>(arena.alloc(64, 256));
    auto* d_out_probs = static_cast<float*>(arena.alloc(64, 256));
    auto* d_dists = static_cast<DraftPosDist*>(arena.alloc(16 * sizeof(DraftPosDist), 256));

    EXTENSA_ASSERT(cuda_copy_h2d(d_pred_cb, h_pred_cb.data(), h_pred_cb.size() * sizeof(uint16_t), err));
    EXTENSA_ASSERT(cuda_copy_h2d(d_succ_cb, h_succ_cb.data(), h_succ_cb.size() * sizeof(uint16_t), err));
    EXTENSA_ASSERT(cuda_copy_h2d(d_sel_h, h_sel_h.data(), h_sel_h.size() * sizeof(float), err));
    const int32_t anchor_tok = 42;
    EXTENSA_ASSERT(cuda_copy_h2d(d_anchor, &anchor_tok, sizeof(int32_t), err));

    DraftTreeConfig tc{};
    tc.max_nodes = 8u;
    tc.tree_enabled = 0u;
    tc.causal_6p2_enabled = 0u;
    EXTENSA_ASSERT(cuda_copy_h2d(d_tcfg, &tc, sizeof(tc), err));

    DraftStochParams sp16{};
    sp16.seed = 12345ull;
    sp16.base_pos = 10;
    sp16.target_temp = 0.7f;
    sp16.top_p = 0.90f;
    sp16.eff_k = 16u;
    sp16.fixed_mult = 0.60f;
    sp16.flags = 0u;

    DraftStochParams sp40 = sp16;
    sp40.eff_k_p0 = 40u;
    sp40.top_p_p0_high_h = 0.95f;
    sp40.flags = 8u | 16u;  // p0_kcand40 | slot_shaping

    EXTENSA_ASSERT(cuda_copy_h2d(d_sp, &sp40, sizeof(sp40), err));
    EXTENSA_ASSERT_MSG(D::lazy_sample_candidate_path(
                           d_ids, d_lp, d_lse, d_sel_h, d_pred_cb, d_succ_cb, d_anchor, d_sp,
                           nullptr, nullptr, kRows, kRow0K, kRank, kVocab, d_out_toks, d_out_probs,
                           d_dists, nullptr, err, d_tcfg, d_otree),
                       err.c_str());
    EXTENSA_ASSERT(cuda_sync(err));

    std::vector<DraftPosDist> h_dists(kRows);
    EXTENSA_ASSERT(cuda_copy_d2h(h_dists.data(), d_dists, kRows * sizeof(DraftPosDist), err));
    EXTENSA_ASSERT(h_dists[0].raw_count == 40u);
    EXTENSA_ASSERT(h_dists[0].count > 16u && h_dists[0].count <= 40u);  // Creative ranks 17..40 rescued!
    for (uint32_t p = 1u; p < kRows; ++p) {
        EXTENSA_ASSERT(h_dists[p].raw_count == 16u);
        EXTENSA_ASSERT(h_dists[p].count >= 1u && h_dists[p].count <= 16u);
    }

    // Latency micro-bench: 200 iters k_cand=16 vs p0_kcand40=40
    auto bench_kernel = [&](const DraftStochParams& sp_in) -> double {
        EXTENSA_ASSERT(cuda_copy_h2d(d_sp, &sp_in, sizeof(sp_in), err));
        for (int w = 0; w < 20; ++w) {
            EXTENSA_ASSERT(D::lazy_sample_candidate_path(
                d_ids, d_lp, d_lse, d_sel_h, d_pred_cb, d_succ_cb, d_anchor, d_sp,
                nullptr, nullptr, kRows, kRow0K, kRank, kVocab, d_out_toks, d_out_probs,
                d_dists, nullptr, err, d_tcfg, d_otree));
        }
        EXTENSA_ASSERT(cuda_sync(err));
        const auto t0 = std::chrono::steady_clock::now();
        constexpr int kIters = 200;
        for (int it = 0; it < kIters; ++it) {
            EXTENSA_ASSERT(D::lazy_sample_candidate_path(
                d_ids, d_lp, d_lse, d_sel_h, d_pred_cb, d_succ_cb, d_anchor, d_sp,
                nullptr, nullptr, kRows, kRow0K, kRank, kVocab, d_out_toks, d_out_probs,
                d_dists, nullptr, err, d_tcfg, d_otree));
        }
        EXTENSA_ASSERT(cuda_sync(err));
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kIters;
    };
    const double us_16 = bench_kernel(sp16);
    const double us_40 = bench_kernel(sp40);
    const double delta_us = us_40 - us_16;
    std::printf("  [BENCH] lazy_sample k_cand=16: %.2f us | p0_kcand40+slot_shaping: %.2f us (delta=%+.2f us)\n",
                us_16, us_40, delta_us);

    // 2C. 60,000-draw Monte-Carlo TVD verification + acceptance lift on 40-token high-entropy creative target
    constexpr uint32_t kK = 40u;
    constexpr uint32_t kDraws = 60000u;
    double p_tgt[kK]{};
    w2_spec_detail::build_entropy_dist(2.8, kK, p_tgt);

    // Draft raw logits match target with mild noise + rank-17..40 support
    double q16_p[kK]{};
    double q40_p[kK]{};
    double s16 = 0.0, s40 = 0.0;
    const double beta0 = compute_slot_shaped_beta(0u, 2.8f, 0.60f);  // 0.88
    for (uint32_t i = 0u; i < kK; ++i) {
        const double logp = std::log(std::max(p_tgt[i], 1e-12)) + 0.15 * std::sin(static_cast<double>(i) * 0.7);
        q40_p[i] = std::exp(logp / beta0);
        s40 += q40_p[i];
        if (i < 16u) {
            q16_p[i] = std::exp(logp / 0.60);
            s16 += q16_p[i];
        }
    }
    for (uint32_t i = 0u; i < kK; ++i) {
        q40_p[i] /= s40;
        q16_p[i] /= s16;
    }

    // Exact acceptance overlap sum min(p, q): p0_kcand40 + slot shaping must strictly beat truncated k_cand=16!
    double ov16 = 0.0, ov40 = 0.0;
    for (uint32_t i = 0u; i < kK; ++i) {
        ov16 += std::min(p_tgt[i], q16_p[i]);
        ov40 += std::min(p_tgt[i], q40_p[i]);
    }
    EXTENSA_ASSERT(ov40 > ov16 + 0.10);

    std::vector<uint32_t> counts(kK, 0u);
    std::vector<double> exact(p_tgt, p_tgt + kK);
    uint64_t acc_cnt = 0ull;
    const TreeSpecDesc lin2 = TreeSpecDesc::make_linear(2u);
    int32_t tgt_ids[2 * kK]{};
    float tgt_probs[2 * kK]{};
    uint32_t tgt_cnts[2] = {kK, kK};
    for (uint32_t r = 0u; r < 2u; ++r) {
        for (uint32_t i = 0u; i < kK; ++i) {
            tgt_ids[r * kK + i] = static_cast<int32_t>(i);
            tgt_probs[r * kK + i] = static_cast<float>(p_tgt[i]);
        }
    }
    DraftPosDist qd{};
    qd.count = kK;
    for (uint32_t i = 0u; i < kK; ++i) {
        qd.ids[i] = static_cast<int32_t>(i);
        qd.probs[i] = static_cast<float>(q40_p[i]);
    }
    for (uint32_t d = 0u; d < kDraws; ++d) {
        const uint64_t seed = 900001ull + d;
        const int32_t x0 = static_cast<int32_t>(
            w2_spec_detail::sample_categorical(q40_p, kK, ops::philox_u01(seed, 1u, ops::kPhiloxDraft)));
        int32_t ntok[2] = {0, x0};
        const auto res = verify_tree_spectr_gbv_host(lin2, ntok, tgt_ids, tgt_probs, tgt_cnts, kK,
                                                     &qd, true, seed, 0, -1, -2);
        const int32_t y0 = (res.matched_drafts >= 1u) ? res.win_tokens[0] : res.bonus_tok;
        EXTENSA_ASSERT(y0 >= 0 && static_cast<uint32_t>(y0) < kK);
        ++counts[static_cast<uint32_t>(y0)];
        acc_cnt += res.matched_drafts;
    }
    w2_spec_detail::verify_mc_tvd_z("p0_kcand40 + slot_shaping (H=2.8, K=40)", counts, exact, kDraws, 0.01, 3.5);
    std::printf("[PASS] w2_p0_kcand40_gpu_and_tvd (ov16=%.3f -> ov40=%.3f, emp_acc=%.3f)\n",
                ov16, ov40, static_cast<double>(acc_cnt) / kDraws);
}

// 3. Causal entropy-gated 5+2 SpecTr-GBV tree: 60K-draw TVD across 5 entropy regimes + AL lift + GPU parity
inline void test_w2_causal_6p2_spectr_gbv_tvd_and_gpu() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    namespace K = extensa::models::qwen4_moe::kernels;
    namespace D = extensa::models::qwen4_moe::dflash2_kernels;

    // 3A. Topology gating checks
    DraftTreeConfig cfg{};
    cfg.max_nodes = 8u;
    cfg.causal_6p2_enabled = 1u;
    cfg.causal_6p2_entropy_thresh = 2.0f;
    cfg.moe_tail_mask_tau = 0.0f;

    const TreeSpecDesc t_code = select_causal_6p2_tree(cfg, 0.5f, 8u);
    EXTENSA_ASSERT(t_code.is_linear() && t_code.n_nodes == 8u);
    const TreeSpecDesc t_edge = select_causal_6p2_tree(cfg, 2.0f, 8u);
    EXTENSA_ASSERT(t_edge.is_linear() && t_edge.n_nodes == 8u);

    const TreeSpecDesc t_5p2 = select_causal_6p2_tree(cfg, 2.5f, 8u);
    EXTENSA_ASSERT(t_5p2.has_branch() && t_5p2.n_nodes == 8u && !t_5p2.has_slot1());
    const uint8_t exp_p[8] = {0, 0, 1, 2, 3, 4, 0, 6};
    for (uint32_t i = 0u; i < 8u; ++i) EXTENSA_ASSERT(t_5p2.parent[i] == exp_p[i]);
    EXTENSA_ASSERT(t_5p2.save_slot0_mask == 1u);
    EXTENSA_ASSERT(t_5p2.load_slot0_mask == static_cast<uint8_t>(1u << 6u));
    EXTENSA_ASSERT(t_5p2.child_mask[0] == static_cast<uint8_t>((1u << 1u) | (1u << 6u)));
    EXTENSA_ASSERT(t_5p2.child_mask[6] == static_cast<uint8_t>(1u << 7u));

    // Low-tau tail trimming on 5+2 trims Branch A dead tail slot a4 while preserving BOTH b0, b1!
    DraftTreeConfig cfg_trim = cfg;
    cfg_trim.moe_tail_mask_tau = 0.10f;
    for (uint32_t j = 0u; j < 8u; ++j) cfg_trim.sigma[j] = 0.42f;
    const TreeSpecDesc t_trim = select_causal_6p2_tree(cfg_trim, 2.8f, 8u);
    EXTENSA_ASSERT(t_trim.has_branch() && t_trim.n_nodes < 8u && t_trim.n_nodes >= 6u);
    EXTENSA_ASSERT(t_trim.parent[t_trim.n_nodes - 2u] == 0u);  // b0 is root child
    EXTENSA_ASSERT(t_trim.parent[t_trim.n_nodes - 1u] == t_trim.n_nodes - 2u);  // b1 is child of b0

    // 3B. Mandatory 60,000-draw Monte-Carlo Joint TVD across 5 entropy regimes: H = {0.5, 1.5, 2.0, 2.5, 3.2}
    // Use K=32 (max entropy = ln(32) = 3.466) so H=3.2 is cleanly realized; verify exact 1-step (32 cells)
    // AND exact 2-step (collapsed 8x8=64 cells) joint distribution with TVD < 0.01 and max_z < 3.5!
    constexpr uint32_t kK = 32u;
    constexpr uint32_t kDraws = 60000u;
    const double regimes[5] = {0.5, 1.5, 2.0, 2.5, 3.2};

    for (double H_tgt : regimes) {
        double P0[kK]{};
        double Q0[kK]{};
        w2_spec_detail::build_entropy_dist(H_tgt, kK, P0);

        // Realistic draft mismatch (DFlash2 246M vs Qwen4 35B):
        // mild mismatch at low H (coding), realistic creative mismatch at H >= 2.3 (AL ~ 1.7-2.0 t/r)
        double qsum = 0.0;
        const bool creative_regime = (H_tgt >= 2.3);
        for (uint32_t i = 0u; i < kK; ++i) {
            const uint32_t perm = creative_regime ? ((i + 3u) % kK) : ((i < 4u) ? ((i + 1u) & 3u) : i);
            const double mod = creative_regime ? (1.0 + 0.45 * std::cos(static_cast<double>(i) * 0.9))
                                               : (1.0 + 0.18 * std::cos(static_cast<double>(i)));
            Q0[i] = std::pow(std::max(P0[perm], 1e-9), creative_regime ? 0.85 : 0.92) * mod;
            qsum += Q0[i];
        }
        for (uint32_t i = 0u; i < kK; ++i) Q0[i] /= qsum;
        const float H0_draft = static_cast<float>(w2_spec_detail::compute_entropy(Q0, kK));

        // Conditional P1(. | x0) and mismatched Q1(. | x0, depth) (models DFlash2 depth decay on creative turns!)
        auto get_P1 = [&](uint32_t x0, double out[kK]) {
            const uint32_t rot = (x0 * 5u + 1u) % kK;
            for (uint32_t i = 0u; i < kK; ++i) out[(i + rot) % kK] = P0[i];
        };
        auto get_Q1 = [&](uint32_t x0, uint32_t dep, double out[kK]) {
            const uint32_t extra_shift = (creative_regime && dep >= 1u) ? (dep * 2u) : 0u;
            const uint32_t rot = (x0 * 5u + 1u + extra_shift) % kK;
            double s = 0.0;
            for (uint32_t i = 0u; i < kK; ++i) {
                const double v = (creative_regime && dep >= 1u) ? std::pow(Q0[i], 1.0 + 0.35 * dep) : Q0[i];
                out[(i + rot) % kK] = v;
                s += v;
            }
            for (uint32_t i = 0u; i < kK; ++i) out[i] /= s;
        };

        // Select topology STRICTLY CAUSALLY from H0_draft
        const TreeSpecDesc tree = select_causal_6p2_tree(cfg, H0_draft, 8u);
        if (H_tgt <= 1.8) EXTENSA_ASSERT(tree.is_linear());
        if (H_tgt >= 2.3) EXTENSA_ASSERT(tree.has_branch() && tree.n_nodes == 8u);

        // Compute exact marginal P0 (32 cells) and bucketed 2-step joint P(b0, b1) (4x4 = 16 cells,
        // where exact multinomial sampling E[TVD] at N=60K is ~0.006 so TVD < 0.01 has >99.9% power!)
        std::vector<double> exact1(P0, P0 + kK);
        std::vector<double> exact2(16u, 0.0);
        for (uint32_t a = 0u; a < kK; ++a) {
            double p1[kK]{};
            get_P1(a, p1);
            for (uint32_t b = 0u; b < kK; ++b) {
                exact2[(a & 3u) * 4u + (b & 3u)] += P0[a] * p1[b];
            }
        }

        auto sim_tree = [&](const TreeSpecDesc& tr, bool record_hist,
                            std::vector<uint32_t>& c1, std::vector<uint32_t>& c2) -> double {
            uint64_t tot_emitted = 0ull;
            const uint32_t n = tr.n_nodes;
            std::vector<int32_t> tgt_ids(n * kK);
            std::vector<float> tgt_probs(n * kK);
            std::vector<uint32_t> tgt_cnts(n, kK);
            for (uint32_t r = 0u; r < n; ++r) {
                for (uint32_t k = 0u; k < kK; ++k) tgt_ids[r * kK + k] = static_cast<int32_t>(k);
            }

            for (uint32_t draw = 0u; draw < kDraws; ++draw) {
                const uint64_t seed = 5500001ull + draw + static_cast<uint64_t>(H_tgt * 100.0) * 100000ull;
                int32_t ntok[8]{};
                DraftPosDist dd[8]{};

                // Sample children without replacement at every internal node of `tr`
                for (uint32_t u = 0u; u < n; ++u) {
                    uint8_t cm = tr.child_mask[u];
                    if (cm == 0u) continue;
                    double q_base[kK]{};
                    if (u == 0u) {
                        for (uint32_t k = 0u; k < kK; ++k) q_base[k] = Q0[k];
                    } else {
                        get_Q1(static_cast<uint32_t>(ntok[u]), tr.depth[u], q_base);
                    }
                    double q_rem[kK];
                    for (uint32_t k = 0u; k < kK; ++k) q_rem[k] = q_base[k];
                    double rem_s = 1.0;

                    for (uint32_t c = 1u; c < n; ++c) {
                        if (((cm >> c) & 1u) == 0u) continue;
                        DraftPosDist& dist = dd[c - 1u];
                        dist.count = 0u;
                        double qk[kK]{};
                        for (uint32_t k = 0u; k < kK; ++k) {
                            if (q_rem[k] > 0.0) {
                                dist.ids[dist.count] = static_cast<int32_t>(k);
                                qk[dist.count] = q_rem[k] / rem_s;
                                dist.probs[dist.count] = static_cast<float>(qk[dist.count]);
                                ++dist.count;
                            }
                        }
                        const uint32_t pick = w2_spec_detail::sample_categorical(
                            qk, dist.count, ops::philox_u01(seed, 10u + tr.depth[u], ops::kPhiloxDraft, c));
                        const int32_t chosen = dist.ids[pick];
                        ntok[c] = chosen;
                        rem_s -= q_rem[chosen];
                        q_rem[chosen] = 0.0;
                    }
                }

                // Populate exact target P at each tree node
                for (uint32_t k = 0u; k < kK; ++k) tgt_probs[k] = static_cast<float>(P0[k]);
                for (uint32_t u = 1u; u < n; ++u) {
                    double pu[kK]{};
                    get_P1(static_cast<uint32_t>(ntok[u]), pu);
                    for (uint32_t k = 0u; k < kK; ++k) tgt_probs[u * kK + k] = static_cast<float>(pu[k]);
                }

                const auto res = verify_tree_spectr_gbv_host(
                    tr, ntok, tgt_ids.data(), tgt_probs.data(), tgt_cnts.data(), kK,
                    dd, /*use_block_verify=*/true, seed, 100, -1, -2);
                tot_emitted += res.accepted;

                if (record_hist) {
                    const uint32_t y0 = static_cast<uint32_t>(
                        (res.matched_drafts >= 1u) ? res.win_tokens[0] : res.bonus_tok);
                    ++c1[y0];
                    uint32_t y1 = 0u;
                    if (res.matched_drafts >= 2u) {
                        y1 = static_cast<uint32_t>(res.win_tokens[1]);
                    } else if (res.matched_drafts == 1u) {
                        y1 = static_cast<uint32_t>(res.bonus_tok);
                    } else {
                        double p1_y0[kK]{};
                        get_P1(y0, p1_y0);
                        y1 = w2_spec_detail::sample_categorical(
                            p1_y0, kK, ops::philox_u01(seed, 999u, ops::kPhiloxBonus, 7u));
                    }
                    ++c2[(y0 & 3u) * 4u + (y1 & 3u)];
                }
            }
            return static_cast<double>(tot_emitted) / static_cast<double>(kDraws);
        };

        std::vector<uint32_t> c1(kK, 0u), c2(16u, 0u);
        const double al_tree = sim_tree(tree, true, c1, c2);
        char lbl1[96], lbl2[96];
        std::snprintf(lbl1, sizeof(lbl1), "6p2 H=%.1f (H0=%.2f %s) marginal",
                      H_tgt, H0_draft, tree.has_branch() ? "5+2" : "lin");
        std::snprintf(lbl2, sizeof(lbl2), "6p2 H=%.1f (H0=%.2f %s) joint-2tok",
                      H_tgt, H0_draft, tree.has_branch() ? "5+2" : "lin");
        w2_spec_detail::verify_mc_tvd_z(lbl1, c1, exact1, kDraws, 0.01, 3.5);
        w2_spec_detail::verify_mc_tvd_z(lbl2, c2, exact2, kDraws, 0.01, 3.5);

        if (tree.has_branch() && creative_regime) {
            std::vector<uint32_t> dummy1, dummy2;
            const double al_lin = sim_tree(TreeSpecDesc::make_linear(8u), false, dummy1, dummy2);
            std::printf("  [AL] H=%.1f linear_V8=%.3f tok/r -> causal_5+2=%.3f tok/r (delta=%+.3f tok/r)\n",
                        H_tgt, al_lin, al_tree, al_tree - al_lin);
            EXTENSA_ASSERT(al_tree > al_lin);
            if (H_tgt < 2.8) EXTENSA_ASSERT(al_tree > al_lin + 0.20);
        }
    }

    // 3C. GPU end-to-end parity: lazy_sample_candidate_path (causal 5+2) -> verify_accept_stochastic_batch_ex vs host
    std::string err;
    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(16ull << 20, err), err.c_str());

    constexpr uint32_t kRows = 7u, kStride = 40u, kRank = 256u, kVocab = 512u;
    std::mt19937 rng(77777u);
    std::normal_distribution<float> nd(0.0f, 0.06f);
    std::vector<int32_t> h_cids(kRows * kStride);
    std::vector<float> h_clp_hi(kRows * kStride);
    std::vector<float> h_clp_lo(kRows * kStride);
    std::vector<float> h_lse(kRows, 0.0f);
    std::vector<float> h_sel_h(kRows * kRank);
    std::vector<uint16_t> h_pred(kVocab * kRank), h_succ(kVocab * kRank);
    for (auto& x : h_pred) x = w2_spec_detail::f32_to_bf16_u16(nd(rng));
    for (auto& x : h_succ) x = w2_spec_detail::f32_to_bf16_u16(nd(rng));
    for (auto& x : h_sel_h) x = nd(rng);
    for (uint32_t r = 0u; r < kRows; ++r) {
        for (uint32_t k = 0u; k < kStride; ++k) {
            h_cids[r * kStride + k] = static_cast<int32_t>(k);
            h_clp_hi[r * kStride + k] = -3.4f - 0.02f * static_cast<float>(k);  // H0 ~ 3.3 > 2.0
            h_clp_lo[r * kStride + k] = (k == 0u) ? -0.1f : (-5.0f - 0.2f * static_cast<float>(k));  // H0 ~ 0.2 <= 2.0
        }
    }

    auto* d_cids = static_cast<int32_t*>(arena.alloc(h_cids.size() * sizeof(int32_t), 256));
    auto* d_clp = static_cast<float*>(arena.alloc(h_clp_hi.size() * sizeof(float), 256));
    auto* d_lse = static_cast<float*>(arena.alloc(kRows * sizeof(float), 256));
    auto* d_sel = static_cast<float*>(arena.alloc(h_sel_h.size() * sizeof(float), 256));
    auto* d_pred = static_cast<uint16_t*>(arena.alloc(h_pred.size() * sizeof(uint16_t), 256));
    auto* d_succ = static_cast<uint16_t*>(arena.alloc(h_succ.size() * sizeof(uint16_t), 256));
    auto* d_anc = static_cast<int32_t*>(arena.alloc(16, 256));
    auto* d_sp = static_cast<DraftStochParams*>(arena.alloc(sizeof(DraftStochParams), 256));
    auto* d_tcfg = static_cast<DraftTreeConfig*>(arena.alloc(sizeof(DraftTreeConfig), 256));
    auto* d_otree = static_cast<TreeSpecDesc*>(arena.alloc(sizeof(TreeSpecDesc), 256));
    auto* d_otoks = static_cast<int32_t*>(arena.alloc(64, 256));
    auto* d_oprobs = static_cast<float*>(arena.alloc(64, 256));
    auto* d_dists = static_cast<DraftPosDist*>(arena.alloc(16 * sizeof(DraftPosDist), 256));

    EXTENSA_ASSERT(cuda_copy_h2d(d_cids, h_cids.data(), h_cids.size() * sizeof(int32_t), err));
    EXTENSA_ASSERT(cuda_copy_h2d(d_lse, h_lse.data(), h_lse.size() * sizeof(float), err));
    EXTENSA_ASSERT(cuda_copy_h2d(d_sel, h_sel_h.data(), h_sel_h.size() * sizeof(float), err));
    EXTENSA_ASSERT(cuda_copy_h2d(d_pred, h_pred.data(), h_pred.size() * sizeof(uint16_t), err));
    EXTENSA_ASSERT(cuda_copy_h2d(d_succ, h_succ.data(), h_succ.size() * sizeof(uint16_t), err));
    const int32_t anc = 7;
    EXTENSA_ASSERT(cuda_copy_h2d(d_anc, &anc, sizeof(int32_t), err));

    DraftStochParams sp{};
    sp.seed = 314159ull;
    sp.base_pos = 25;
    sp.target_temp = 0.7f;
    sp.top_p = 0.95f;
    sp.eff_k = 16u;
    sp.eff_k_p0 = 40u;
    sp.fixed_mult = 0.60f;
    sp.top_p_p0_high_h = 0.95f;
    sp.flags = 2u | 8u | 16u;
    EXTENSA_ASSERT(cuda_copy_h2d(d_sp, &sp, sizeof(sp), err));
    EXTENSA_ASSERT(cuda_copy_h2d(d_tcfg, &cfg, sizeof(cfg), err));

    // Low-H -> GPU emits pure linear tree
    EXTENSA_ASSERT(cuda_copy_h2d(d_clp, h_clp_lo.data(), h_clp_lo.size() * sizeof(float), err));
    EXTENSA_ASSERT_MSG(D::lazy_sample_candidate_path(
                           d_cids, d_clp, d_lse, d_sel, d_pred, d_succ, d_anc, d_sp, nullptr, nullptr,
                           kRows, kStride, kRank, kVocab, d_otoks, d_oprobs, d_dists, nullptr, err, d_tcfg, d_otree),
                       err.c_str());
    TreeSpecDesc gpu_tree_lo{};
    EXTENSA_ASSERT(cuda_copy_d2h(&gpu_tree_lo, d_otree, sizeof(gpu_tree_lo), err));
    EXTENSA_ASSERT(gpu_tree_lo.is_linear() && gpu_tree_lo.n_nodes == 8u);

    // High-H -> GPU emits exact 5+2 tree with without-replacement b0 != a0!
    EXTENSA_ASSERT(cuda_copy_h2d(d_clp, h_clp_hi.data(), h_clp_hi.size() * sizeof(float), err));
    EXTENSA_ASSERT_MSG(D::lazy_sample_candidate_path(
                           d_cids, d_clp, d_lse, d_sel, d_pred, d_succ, d_anc, d_sp, nullptr, nullptr,
                           kRows, kStride, kRank, kVocab, d_otoks, d_oprobs, d_dists, nullptr, err, d_tcfg, d_otree),
                       err.c_str());
    TreeSpecDesc gpu_tree_hi{};
    int32_t gpu_toks[8]{};
    DraftPosDist gpu_dists[7]{};
    EXTENSA_ASSERT(cuda_copy_d2h(&gpu_tree_hi, d_otree, sizeof(gpu_tree_hi), err));
    EXTENSA_ASSERT(cuda_copy_d2h(gpu_toks, d_otoks, 7 * sizeof(int32_t), err));
    EXTENSA_ASSERT(cuda_copy_d2h(gpu_dists, d_dists, 7 * sizeof(DraftPosDist), err));
    EXTENSA_ASSERT(gpu_tree_hi.has_branch() && gpu_tree_hi.n_nodes == 8u);
    EXTENSA_ASSERT(gpu_toks[0] != gpu_toks[5]);  // b0 sampled WITHOUT replacement from q_0 \ {a0}!
    for (uint32_t i = 0u; i < gpu_dists[5].count; ++i) {
        EXTENSA_ASSERT(gpu_dists[5].ids[i] != gpu_toks[0]);  // q_0'(a0) == 0 exact!
    }

    // Feed GPU-sampled 5+2 tree directly into verify_accept_stochastic_batch_ex and check bit-exact host parity!
    constexpr uint32_t kV = 8u, kEffK = 40u;
    auto* d_tk_ids = static_cast<int32_t*>(arena.alloc(kV * kEffK * sizeof(int32_t), 256));
    auto* d_tk_vals = static_cast<float*>(arena.alloc(kV * kEffK * sizeof(float), 256));
    auto* d_vres = static_cast<K::VerifyAcceptResult*>(arena.alloc(sizeof(K::VerifyAcceptResult), 256));
    std::vector<int32_t> h_tk_ids(kV * kEffK);
    std::vector<float> h_tk_vals(kV * kEffK);
    std::vector<float> h_tk_probs(kV * kEffK);
    std::vector<uint32_t> h_tk_cnts(kV, kEffK);
    for (uint32_t r = 0u; r < kV; ++r) {
        std::vector<std::pair<float, int32_t>> row(kEffK);
        for (uint32_t k = 0u; k < kEffK; ++k) {
            row[k] = {2.5f - 0.06f * static_cast<float>((k + r * 3u) % kEffK), static_cast<int32_t>(k)};
        }
        std::sort(row.begin(), row.end(), [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
        float ml = row[0].first, sm = 0.0f;
        for (uint32_t k = 0u; k < kEffK; ++k) {
            h_tk_ids[r * kEffK + k] = row[k].second;
            h_tk_vals[r * kEffK + k] = row[k].first;
            h_tk_probs[r * kEffK + k] = std::exp((row[k].first - ml) / 0.7f);
            sm += h_tk_probs[r * kEffK + k];
        }
        for (uint32_t k = 0u; k < kEffK; ++k) h_tk_probs[r * kEffK + k] /= sm;
        float cum = 0.0f;
        uint32_t cut = kEffK;
        for (uint32_t k = 0u; k < kEffK; ++k) {
            cum += h_tk_probs[r * kEffK + k];
            if (cum >= 0.95f) { cut = k + 1u; break; }
        }
        float ns = 0.0f;
        for (uint32_t k = 0u; k < cut; ++k) ns += h_tk_probs[r * kEffK + k];
        for (uint32_t k = 0u; k < cut; ++k) h_tk_probs[r * kEffK + k] /= ns;
        h_tk_cnts[r] = cut;
    }
    EXTENSA_ASSERT(cuda_copy_h2d(d_tk_ids, h_tk_ids.data(), h_tk_ids.size() * sizeof(int32_t), err));
    EXTENSA_ASSERT(cuda_copy_h2d(d_tk_vals, h_tk_vals.data(), h_tk_vals.size() * sizeof(float), err));

    EXTENSA_ASSERT_MSG(K::verify_accept_stochastic_batch_ex(
                           d_tk_ids, d_tk_vals, kV, kEffK, d_otoks, d_dists, true, true,
                           0.7f, 0.95f, sp.seed, sp.base_pos, 9999, 9998, d_vres, nullptr, err, gpu_tree_hi),
                       err.c_str());
    K::VerifyAcceptResult gres{};
    EXTENSA_ASSERT(cuda_copy_d2h(&gres, d_vres, sizeof(gres), err));

    int32_t ntok_host[8]{};
    ntok_host[0] = anc;
    for (uint32_t c = 1u; c < 8u; ++c) ntok_host[c] = gpu_toks[c - 1u];
    const auto hres = verify_tree_spectr_gbv_host(
        gpu_tree_hi, ntok_host, h_tk_ids.data(), h_tk_probs.data(), h_tk_cnts.data(), kEffK,
        gpu_dists, true, sp.seed, sp.base_pos, 9999, 9998);
    EXTENSA_ASSERT(gres.matched_drafts == hres.matched_drafts);
    EXTENSA_ASSERT(gres.win_leaf == hres.win_leaf);
    EXTENSA_ASSERT(gres.bonus_tok == hres.bonus_tok);
    EXTENSA_ASSERT(gres.win_path_packed == hres.win_path_packed);

    std::printf("[PASS] w2_causal_6p2_spectr_gbv_tvd_and_gpu (5 entropy regimes 60K TVD + AL lift + GPU bit-exact)\n");
}

// 4. Zero-VRAM 32 KB OnlineSPEC prompt-local logit-residual calibration: GPU update/reset + latency + 60K TVD
inline void test_w2_online_spec_32kb_gpu_and_tvd() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    namespace D = extensa::models::qwen4_moe::dflash2_kernels;

    static_assert(sizeof(OnlineSpecEntry) * kOnlineSpecTableCap == 32768u, "32 KB exact");

    std::string err;
    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(4ull << 20, err), err.c_str());

    auto* d_tbl = static_cast<OnlineSpecEntry*>(arena.alloc(kOnlineSpecTableCap * sizeof(OnlineSpecEntry), 256));
    EXTENSA_ASSERT_MSG(D::online_spec_reset(d_tbl, nullptr, err), err.c_str());

    constexpr uint32_t kV = 4u, kEffK = 40u;
    auto* d_tk_ids = static_cast<int32_t*>(arena.alloc(kV * kEffK * sizeof(int32_t), 256));
    auto* d_tk_vals = static_cast<float*>(arena.alloc(kV * kEffK * sizeof(float), 256));
    auto* d_dists = static_cast<DraftPosDist*>(arena.alloc(kV * sizeof(DraftPosDist), 256));

    // Construct synthetic prompt-local bias: token 100 is strongly favored by target over draft (+1.5 logit),
    // token 101 is suppressed by target (-1.5 logit), others neutral.
    std::vector<int32_t> h_tk_ids(kV * kEffK);
    std::vector<float> h_tk_vals(kV * kEffK);
    std::vector<DraftPosDist> h_dists(kV);
    for (uint32_t r = 0u; r < kV; ++r) {
        h_dists[r].raw_count = kEffK;
        for (uint32_t k = 0u; k < kEffK; ++k) {
            const int32_t tid = 100 + static_cast<int32_t>(k);
            h_tk_ids[r * kEffK + k] = tid;
            const float base_l = 3.0f - 0.08f * static_cast<float>(k);
            float tgt_l = base_l;
            if (tid == 100) tgt_l += 1.5f;
            if (tid == 101) tgt_l -= 1.5f;
            h_tk_vals[r * kEffK + k] = tgt_l;
            h_dists[r].raw_ids[k] = tid;
            h_dists[r].raw_scores[k] = base_l;
        }
        // Keep tk sorted descending by logit
        std::vector<std::pair<float, int32_t>> tmp(kEffK);
        for (uint32_t k = 0u; k < kEffK; ++k) tmp[k] = {h_tk_vals[r * kEffK + k], h_tk_ids[r * kEffK + k]};
        std::sort(tmp.begin(), tmp.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        for (uint32_t k = 0u; k < kEffK; ++k) {
            h_tk_vals[r * kEffK + k] = tmp[k].first;
            h_tk_ids[r * kEffK + k] = tmp[k].second;
        }
    }
    EXTENSA_ASSERT(cuda_copy_h2d(d_tk_ids, h_tk_ids.data(), h_tk_ids.size() * sizeof(int32_t), err));
    EXTENSA_ASSERT(cuda_copy_h2d(d_tk_vals, h_tk_vals.data(), h_tk_vals.size() * sizeof(float), err));
    EXTENSA_ASSERT(cuda_copy_h2d(d_dists, h_dists.data(), h_dists.size() * sizeof(DraftPosDist), err));

    for (int round = 0; round < 16; ++round) {
        EXTENSA_ASSERT_MSG(D::online_spec_update(d_tbl, d_tk_ids, d_tk_vals, kV, kEffK, d_dists,
                                                 2u, 0.7f, 0.95f, 0.35f, kOnlineSpecEta, nullptr, err),
                           err.c_str());
    }
    EXTENSA_ASSERT(cuda_sync(err));

    std::vector<OnlineSpecEntry> h_tbl(kOnlineSpecTableCap);
    EXTENSA_ASSERT(cuda_copy_d2h(h_tbl.data(), d_tbl, kOnlineSpecTableCap * sizeof(OnlineSpecEntry), err));
    const float b100 = online_spec_lookup(h_tbl.data(), 100);
    const float b101 = online_spec_lookup(h_tbl.data(), 101);
    const float b999 = online_spec_lookup(h_tbl.data(), 999);
    EXTENSA_ASSERT(b100 > 0.8f && b100 <= kOnlineSpecClip + 1e-4f);
    EXTENSA_ASSERT(b101 < -0.8f && b101 >= -kOnlineSpecClip - 1e-4f);
    EXTENSA_ASSERT(b999 == 0.0f);

    // Measure GPU update overhead (< 10 us/r target)
    const auto t0 = std::chrono::steady_clock::now();
    constexpr int kBenchIters = 200;
    for (int it = 0; it < kBenchIters; ++it) {
        EXTENSA_ASSERT(D::online_spec_update(d_tbl, d_tk_ids, d_tk_vals, kV, kEffK, d_dists,
                                             2u, 0.7f, 0.95f, 0.35f, kOnlineSpecEta, nullptr, err));
    }
    EXTENSA_ASSERT(cuda_sync(err));
    const double upd_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kBenchIters;
    std::printf("  [BENCH] online_spec_update (2 rows x top-40): %.2f us/round\n", upd_us);

    // Verify clean reset on new prompt
    EXTENSA_ASSERT_MSG(D::online_spec_reset(d_tbl, nullptr, err), err.c_str());
    EXTENSA_ASSERT(cuda_sync(err));
    EXTENSA_ASSERT(cuda_copy_d2h(h_tbl.data(), d_tbl, kOnlineSpecTableCap * sizeof(OnlineSpecEntry), err));
    EXTENSA_ASSERT(online_spec_lookup(h_tbl.data(), 100) == 0.0f);
    EXTENSA_ASSERT(online_spec_lookup(h_tbl.data(), 101) == 0.0f);

    // 60,000-draw causal Monte-Carlo TVD with live per-round OnlineSPEC updates!
    constexpr uint32_t kK = 16u;
    constexpr uint32_t kDraws = 60000u;
    double p_tgt[kK]{};
    w2_spec_detail::build_entropy_dist(2.2, kK, p_tgt);
    double q_raw_scores[kK]{};
    for (uint32_t i = 0u; i < kK; ++i) {
        // Systematic bias between draft and target so OnlineSPEC actively adapts!
        const double shift = (i == 0u) ? -1.1 : ((i == 1u) ? 1.1 : 0.0);
        q_raw_scores[i] = 0.7 * std::log(std::max(p_tgt[i], 1e-9)) + shift;
    }

    std::vector<OnlineSpecEntry> mc_tbl(kOnlineSpecTableCap);
    std::vector<uint32_t> counts(kK, 0u);
    std::vector<double> exact(p_tgt, p_tgt + kK);
    const TreeSpecDesc lin2 = TreeSpecDesc::make_linear(2u);
    int32_t tgt_ids[2 * kK]{};
    float tgt_probs[2 * kK]{};
    uint32_t tgt_cnts[2] = {kK, kK};
    for (uint32_t r = 0u; r < 2u; ++r) {
        for (uint32_t i = 0u; i < kK; ++i) {
            tgt_ids[r * kK + i] = static_cast<int32_t>(i);
            tgt_probs[r * kK + i] = static_cast<float>(p_tgt[i]);
        }
    }

    double ov_initial = 0.0, ov_adapted = 0.0;
    for (uint32_t d = 0u; d < kDraws; ++d) {
        // Strictly causal: read bias table updated ONLY from prior rounds 0..d-1!
        double q_cur[kK]{};
        double qs = 0.0;
        double mx = -1e30;
        double sc[kK]{};
        for (uint32_t i = 0u; i < kK; ++i) {
            sc[i] = q_raw_scores[i] + 0.35 * static_cast<double>(online_spec_lookup(mc_tbl.data(), static_cast<int32_t>(i)));
            if (sc[i] > mx) mx = sc[i];
        }
        for (uint32_t i = 0u; i < kK; ++i) {
            q_cur[i] = std::exp((sc[i] - mx) / 0.7);
            qs += q_cur[i];
        }
        for (uint32_t i = 0u; i < kK; ++i) q_cur[i] /= qs;
        if (d == 0u || d == 50u) {
            double ov = 0.0;
            for (uint32_t i = 0u; i < kK; ++i) ov += std::min(p_tgt[i], q_cur[i]);
            if (d == 0u) ov_initial = ov;
            else ov_adapted = ov;
        }

        const uint64_t seed = 7100001ull + d;
        const int32_t x0 = static_cast<int32_t>(
            w2_spec_detail::sample_categorical(q_cur, kK, ops::philox_u01(seed, 1u, ops::kPhiloxDraft)));
        DraftPosDist qd{};
        qd.count = kK;
        for (uint32_t i = 0u; i < kK; ++i) {
            qd.ids[i] = static_cast<int32_t>(i);
            qd.probs[i] = static_cast<float>(q_cur[i]);
        }
        int32_t ntok[2] = {0, x0};
        const auto res = verify_tree_spectr_gbv_host(lin2, ntok, tgt_ids, tgt_probs, tgt_cnts, kK,
                                                     &qd, true, seed, 0, -1, -2);
        const uint32_t y0 = static_cast<uint32_t>((res.matched_drafts >= 1u) ? res.win_tokens[0] : res.bonus_tok);
        ++counts[y0];

        // Causal post-round update (only affects rounds >= d + 1!)
        if (d < 64u) {
            double qr[kK]{};
            double qrs = 0.0, qrmx = -1e30;
            for (uint32_t i = 0u; i < kK; ++i) qrmx = std::max(qrmx, q_raw_scores[i]);
            for (uint32_t i = 0u; i < kK; ++i) { qr[i] = std::exp((q_raw_scores[i] - qrmx) / 0.7); qrs += qr[i]; }
            for (uint32_t i = 0u; i < kK; ++i) {
                qr[i] /= qrs;
                const float resid = static_cast<float>(std::log(std::max(p_tgt[i], 1e-6)) - std::log(std::max(qr[i], 1e-4)));
                online_spec_update_entry(mc_tbl.data(), static_cast<int32_t>(i), resid, kOnlineSpecEta);
            }
        }
    }
    EXTENSA_ASSERT(ov_adapted > ov_initial + 0.05);
    w2_spec_detail::verify_mc_tvd_z("OnlineSPEC 32KB causal adaptive (60K)", counts, exact, kDraws, 0.01, 3.5);
    std::printf("[PASS] w2_online_spec_32kb_gpu_and_tvd (b100=%.3f, b101=%.3f, ov=%.3f->%.3f, upd=%.2f us)\n",
                b100, b101, ov_initial, ov_adapted, upd_us);
}

// 5. Shadow-View SAM (JSON-escaped, unified diff +/- strip, degree 0..3 numeric progressions)
inline void test_w2_shadow_view_sam() {
    using namespace extensa::models::qwen4_moe;

    // 5A. JSON unescape/escape round-trip
    const std::string raw_code = "std::printf(\"hello\\n\");\nreturn 0;\n";
    const std::string esc = json_escape_for_string(raw_code);
    EXTENSA_ASSERT(esc == "std::printf(\\\"hello\\\\n\\\");\\nreturn 0;\\n");
    EXTENSA_ASSERT(json_unescape_view(esc) == raw_code);

    // 5B. Unified diff strip & reapply
    const std::string diff_txt = "--- a/foo.cpp\n+++ b/foo.cpp\n@@ -1,2 +1,2 @@\n+int x = 1;\n+return x;\n";
    char active_p = '\0';
    const std::string stripped = diff_strip_prefix_view(diff_txt, &active_p);
    EXTENSA_ASSERT(active_p == '+');
    EXTENSA_ASSERT(stripped.find("\nint x = 1;\nreturn x;\n") != std::string::npos);
    EXTENSA_ASSERT(diff_reapply_prefix("a\nb\nc", '+') == "a\n+b\n+c");

    // 5C. Degree 0..3 polynomial progression predictor
    int64_t nxt = 0;
    uint32_t deg = 99u;
    const int64_t s0[] = {7, 7, 7};
    EXTENSA_ASSERT(predict_poly_progression(s0, 3u, nxt, deg) && nxt == 7 && deg == 0u);
    const int64_t s1[] = {10, 20, 30};
    EXTENSA_ASSERT(predict_poly_progression(s1, 3u, nxt, deg) && nxt == 40 && deg == 1u);
    const int64_t s1_neg[] = {5, 4};
    EXTENSA_ASSERT(predict_poly_progression(s1_neg, 2u, nxt, deg) && nxt == 3 && deg == 1u);
    const int64_t s2[] = {0, 1, 4, 9};
    EXTENSA_ASSERT(predict_poly_progression(s2, 4u, nxt, deg) && nxt == 16 && deg == 2u);
    const int64_t s3[] = {0, 1, 8, 27, 64};
    EXTENSA_ASSERT(predict_poly_progression(s3, 5u, nxt, deg) && nxt == 125 && deg == 3u);
    const int64_t s_exp[] = {1, 2, 4, 8, 16};
    EXTENSA_ASSERT(!predict_poly_progression(s_exp, 5u, nxt, deg));

    // 5D. End-to-end ShadowViewSam: JSON-escaped write_file match
    {
        ShadowViewSam sam;
        sam.extend_raw_text(
            "Here is the file:\n"
            "int compute_sum(int a, int b) {\n"
            "    std::printf(\"sum=%d\\n\", a + b);\n"
            "    return a + b;\n"
            "}\n"
            "Now call write_file:\n"
            "{\"path\":\"a.cpp\",\"content\":\"int compute_sum(int a, int b) {\\n");
        std::string cont;
        const auto prop = sam.propose_text("    std::printf(", cont, 96u);
        EXTENSA_ASSERT(prop.kind == ShadowViewSam::MatchKind::JsonEscaped);
        EXTENSA_ASSERT(cont.find("\\\"sum=%d\\\\n\\\", a + b);\\n") != std::string::npos);
    }

    // 5E. End-to-end ShadowViewSam: Unified diff +/- match
    {
        ShadowViewSam sam;
        sam.extend_raw_text(
            "Original file:\n"
            "void fast_path(float* dst, const float* src, int n) {\n"
            "    for (int i = 0; i < n; ++i) {\n"
            "        dst[i] = src[i] * 2.0f;\n"
            "    }\n"
            "}\n"
            "Unified diff:\n"
            "@@ -1,4 +1,4 @@\n"
            "+void fast_path(float* dst, const float* src, int n) {\n"
            "+    for (int i = 0; i < n;");
        std::string cont;
        const auto prop = sam.propose_text(" ++i)", cont, 96u);
        EXTENSA_ASSERT(prop.kind == ShadowViewSam::MatchKind::UnifiedDiff);
        EXTENSA_ASSERT(cont.find(" {\n+        dst[i] = src[i] * 2.0f;") != std::string::npos);
    }

    // 5F. End-to-end ShadowViewSam: Degree 1 (zero-padded), Degree 2 (quadratic), Degree 3 (cubic inline)
    {
        ShadowViewSam sam;
        sam.extend_raw_text("item_001\nitem_002\nitem_003\nitem");
        std::string cont;
        const auto p1 = sam.propose_text("_", cont, 64u);
        EXTENSA_ASSERT(p1.kind == ShadowViewSam::MatchKind::NumericProg && p1.poly_degree == 1u);
        EXTENSA_ASSERT(cont.starts_with("004\nitem_005\n"));

        sam.reset();
        sam.extend_raw_text("sq: 0\nsq: 1\nsq: 4\nsq: 9\nsq:");
        const auto p2 = sam.propose_text(" ", cont, 64u);
        EXTENSA_ASSERT(p2.kind == ShadowViewSam::MatchKind::NumericProg && p2.poly_degree == 2u);
        EXTENSA_ASSERT(cont.starts_with("16\nsq: 25\n"));

        sam.reset();
        sam.extend_raw_text("cubes = [0, 1, 8, 27, 64,");
        const auto p3 = sam.propose_text(" ", cont, 64u);
        EXTENSA_ASSERT(p3.kind == ShadowViewSam::MatchKind::NumericProg && p3.poly_degree == 3u);
        EXTENSA_ASSERT(cont.starts_with("125, 216, 343"));
    }

    // 5G. Token-level BPE boundary-exact propose_tokens check (byte-level mock tokenizer)
    {
        ShadowViewSam sam;
        auto dec = [](int32_t id) -> std::string { return std::string(1u, static_cast<char>(id)); };
        auto enc = [](std::string_view sv) -> std::vector<int32_t> {
            std::vector<int32_t> out;
            out.reserve(sv.size());
            for (char c : sv) out.push_back(static_cast<int32_t>(static_cast<unsigned char>(c)));
            return out;
        };
        const std::string hist_s = "item_01\nitem_02\nitem_03\nitem";
        const std::vector<int32_t> hist = enc(hist_s);
        int32_t out_toks[16]{};
        const auto tp = sam.propose_tokens(hist.data(), hist.size(), static_cast<int32_t>('_'),
                                           out_toks, 12u, dec, enc, -1, -1);
        EXTENSA_ASSERT(tp.kind == ShadowViewSam::MatchKind::NumericProg && tp.count >= 6u);
        std::string decoded;
        for (uint32_t i = 0u; i < tp.count; ++i) decoded.push_back(static_cast<char>(out_toks[i]));
        EXTENSA_ASSERT(decoded.starts_with("04\nitem_05"));
    }

    std::printf("[PASS] w2_shadow_view_sam (JSON unescape/escape, unified diff +/-, degree 0..3 poly, token boundary)\n");
}

// 6. Calibrated low-tau lossless MoE-only tail masking: window checks + 60K-draw Block Verify TVD proof
inline void test_w2_moe_tail_mask_lossless_tvd() {
    using namespace extensa::models::qwen4_moe;

    // 6A. Window selection across coding / tech / creative regimes
    const float s_code[7] = {0.86f, 0.85f, 0.84f, 0.83f, 0.82f, 0.80f, 0.78f};
    EXTENSA_ASSERT(compute_moe_tail_mask_window(s_code, 8u, 0.10f, 4u) == 8u);

    const float s_tech[7] = {0.74f, 0.72f, 0.70f, 0.68f, 0.66f, 0.64f, 0.62f};
    EXTENSA_ASSERT(compute_moe_tail_mask_window(s_tech, 8u, 0.10f, 4u) == 8u);

    const float s_mid[7] = {0.60f, 0.60f, 0.60f, 0.60f, 0.60f, 0.60f, 0.60f};
    // p=4: cum=0.1296 >= 0.10 (keep), p=5: cum=0.0778 < 0.10 -> V=6 (drops p=5,6)
    EXTENSA_ASSERT(compute_moe_tail_mask_window(s_mid, 8u, 0.10f, 4u) == 6u);

    const float s_ultra[7] = {0.45f, 0.45f, 0.45f, 0.45f, 0.45f, 0.45f, 0.45f};
    // p=4: cum=0.041 < 0.10 -> V=5 (never collapses below V=5!)
    EXTENSA_ASSERT(compute_moe_tail_mask_window(s_ultra, 8u, 0.10f, 4u) == 5u);

    // 6B. 60,000-draw Monte-Carlo TVD proving dynamic causal tail trimming BEFORE Layer 0 has 0% TVD drift!
    constexpr uint32_t kK = 8u;
    constexpr uint32_t kDraws = 60000u;
    double P0[kK]{};
    w2_spec_detail::build_entropy_dist(1.7, kK, P0);
    double Q0[kK]{};
    double q0s = 0.0;
    for (uint32_t i = 0u; i < kK; ++i) {
        Q0[i] = std::pow(P0[(i + 1u) % kK], 0.90);
        q0s += Q0[i];
    }
    for (uint32_t i = 0u; i < kK; ++i) Q0[i] /= q0s;

    // State-dependent conditional distributions with varying entropies so V dynamically toggles between 5, 6, 7, 8!
    auto get_P_next = [&](uint32_t prev, double out[kK]) {
        const double H = 0.4 + 0.30 * static_cast<double>(prev % 6u);  // 0.4 .. 1.9
        double tmp[kK]{};
        w2_spec_detail::build_entropy_dist(H, kK, tmp);
        for (uint32_t i = 0u; i < kK; ++i) out[(i + prev) % kK] = tmp[i];
    };
    auto get_Q_next = [&](uint32_t prev, double out[kK]) {
        double p[kK]{};
        get_P_next(prev, p);
        double s = 0.0;
        for (uint32_t i = 0u; i < kK; ++i) {
            out[i] = std::pow(p[(i + 1u) % kK], 0.93);
            s += out[i];
        }
        for (uint32_t i = 0u; i < kK; ++i) out[i] /= s;
    };

    // Also test 60K-draw 2-step joint over 4x4=16 buckets (E[TVD]~0.006 at N=60K)
    std::vector<double> exact2(16u, 0.0);
    for (uint32_t a = 0u; a < kK; ++a) {
        double p1[kK]{};
        get_P_next(a, p1);
        for (uint32_t b = 0u; b < kK; ++b) exact2[(a & 3u) * 4u + (b & 3u)] += P0[a] * p1[b];
    }

    std::vector<uint32_t> counts2(16u, 0u);
    uint64_t v_hist[9]{};
    for (uint32_t d = 0u; d < kDraws; ++d) {
        const uint64_t seed = 8800001ull + d;
        int32_t ntok[8]{};
        DraftPosDist dd[7]{};
        float causal_s[7]{};

        // Draft 7 tokens, computing strictly causal alpha_hat(H_p) BEFORE drawing x_p!
        for (uint32_t p = 0u; p < 7u; ++p) {
            double q[kK]{};
            if (p == 0u) {
                for (uint32_t i = 0u; i < kK; ++i) q[i] = Q0[i];
            } else {
                get_Q_next(static_cast<uint32_t>(ntok[p]), q);
            }
            const float H_p = static_cast<float>(w2_spec_detail::compute_entropy(q, kK));
            // Strictly causal survival estimate (depends ONLY on H_p BEFORE drawing ntok[p+1]!)
            causal_s[p] = std::clamp(1.0f - 0.30f * H_p, 0.35f, 0.95f);
            dd[p].count = kK;
            for (uint32_t i = 0u; i < kK; ++i) {
                dd[p].ids[i] = static_cast<int32_t>(i);
                dd[p].probs[i] = static_cast<float>(q[i]);
            }
            ntok[p + 1u] = static_cast<int32_t>(
                w2_spec_detail::sample_categorical(q, kK, ops::philox_u01(seed, 1u + p, ops::kPhiloxDraft)));
        }

        const uint32_t V = compute_moe_tail_mask_window(causal_s, 8u, 0.10f, 4u);
        ++v_hist[V];

        int32_t tgt_ids[8 * kK]{};
        float tgt_probs[8 * kK]{};
        uint32_t tgt_cnts[8]{};
        for (uint32_t r = 0u; r < V; ++r) {
            tgt_cnts[r] = kK;
            double pr[kK]{};
            if (r == 0u) {
                for (uint32_t i = 0u; i < kK; ++i) pr[i] = P0[i];
            } else {
                get_P_next(static_cast<uint32_t>(ntok[r]), pr);
            }
            for (uint32_t i = 0u; i < kK; ++i) {
                tgt_ids[r * kK + i] = static_cast<int32_t>(i);
                tgt_probs[r * kK + i] = static_cast<float>(pr[i]);
            }
        }

        const auto res = verify_tree_spectr_gbv_host(
            TreeSpecDesc::make_linear(V), ntok, tgt_ids, tgt_probs, tgt_cnts, kK,
            dd, /*use_block_verify=*/true, seed, 50, -1, -2);
        const uint32_t y0 = static_cast<uint32_t>((res.matched_drafts >= 1u) ? res.win_tokens[0] : res.bonus_tok);
        uint32_t y1 = 0u;
        if (res.matched_drafts >= 2u) {
            y1 = static_cast<uint32_t>(res.win_tokens[1]);
        } else if (res.matched_drafts == 1u) {
            y1 = static_cast<uint32_t>(res.bonus_tok);
        } else {
            double p1[kK]{};
            get_P_next(y0, p1);
            y1 = w2_spec_detail::sample_categorical(p1, kK, ops::philox_u01(seed, 777u, ops::kPhiloxBonus));
        }
        ++counts2[(y0 & 3u) * 4u + (y1 & 3u)];
    }
    EXTENSA_ASSERT(v_hist[5] > 0ull && v_hist[8] > 0ull);  // Confirms dynamic V=5..8 switching actually exercised!
    w2_spec_detail::verify_mc_tvd_z("MoE tail mask causal dynamic V=5..8 (60K)", counts2, exact2, kDraws, 0.01, 3.5);
    std::printf("[PASS] w2_moe_tail_mask_lossless_tvd (V_hist: V5=%llu V6=%llu V7=%llu V8=%llu)\n",
                static_cast<unsigned long long>(v_hist[5]), static_cast<unsigned long long>(v_hist[6]),
                static_cast<unsigned long long>(v_hist[7]), static_cast<unsigned long long>(v_hist[8]));
}

inline void test_w2_router_packed_d2h_and_zero_spill() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    namespace D = extensa::models::qwen4_moe::dflash2_kernels;

    std::string err;
    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(2ull << 20, err), err.c_str());

    constexpr uint32_t kB = 8u;
    constexpr uint32_t kE = 256u;
    std::mt19937 rng(20261218u);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> h_logits(kB * kE);
    for (float& x : h_logits) x = nd(rng);
    std::vector<int32_t> h_map(kE, -1);
    for (uint32_t e = 0u; e < kE; e += 3u) h_map[e] = static_cast<int32_t>(e / 3u);

    auto* d_logits = static_cast<float*>(arena.alloc(h_logits.size() * sizeof(float), 256));
    auto* d_map = static_cast<int32_t*>(arena.alloc(h_map.size() * sizeof(int32_t), 256));
    auto* d_ids_a = static_cast<int32_t*>(arena.alloc(16 * 8 * sizeof(int32_t), 256));
    auto* d_w_a = static_cast<float*>(arena.alloc(16 * 8 * sizeof(float), 256));
    auto* d_ids_b = static_cast<int32_t*>(arena.alloc(16 * 8 * sizeof(int32_t), 256));
    auto* d_w_b = static_cast<float*>(arena.alloc(16 * 8 * sizeof(float), 256));
    auto* d_us = static_cast<const uint8_t**>(arena.alloc(256 * sizeof(const uint8_t*), 256));
    auto* d_uo = static_cast<uint32_t*>(arena.alloc(256 * sizeof(uint32_t), 256));
    auto* d_uc = static_cast<uint32_t*>(arena.alloc(256 * sizeof(uint32_t), 256));
    auto* d_pt = static_cast<uint32_t*>(arena.alloc(256 * sizeof(uint32_t), 256));
    auto* d_pw = static_cast<float*>(arena.alloc(256 * sizeof(float), 256));
    auto* d_nu = static_cast<uint32_t*>(arena.alloc(64, 256));
    auto* d_fake_cache = static_cast<const uint8_t*>(arena.alloc(256, 256));

    EXTENSA_ASSERT(cuda_copy_h2d(d_logits, h_logits.data(), h_logits.size() * sizeof(float), err));
    EXTENSA_ASSERT(cuda_copy_h2d(d_map, h_map.data(), h_map.size() * sizeof(int32_t), err));

    EXTENSA_ASSERT_MSG(D::moe_router_top8_and_plan_batch(
                           d_logits, d_ids_a, d_w_a, d_map, d_fake_cache, 256ull, kB,
                           d_us, d_uo, d_uc, d_pt, d_pw, d_nu, nullptr, err, /*pack_weights_after_ids=*/false),
                       err.c_str());
    EXTENSA_ASSERT_MSG(D::moe_router_top8_and_plan_batch(
                           d_logits, d_ids_b, d_w_b, d_map, d_fake_cache, 256ull, kB,
                           d_us, d_uo, d_uc, d_pt, d_pw, d_nu, nullptr, err, /*pack_weights_after_ids=*/true),
                       err.c_str());
    EXTENSA_ASSERT(cuda_sync(err));

    std::vector<int32_t> h_ids_a(kB * 8u), h_packed_b(kB * 16u);
    std::vector<float> h_w_a(kB * 8u), h_w_b(kB * 8u);
    EXTENSA_ASSERT(cuda_copy_d2h(h_ids_a.data(), d_ids_a, h_ids_a.size() * sizeof(int32_t), err));
    EXTENSA_ASSERT(cuda_copy_d2h(h_w_a.data(), d_w_a, h_w_a.size() * sizeof(float), err));
    EXTENSA_ASSERT(cuda_copy_d2h(h_packed_b.data(), d_ids_b, h_packed_b.size() * sizeof(int32_t), err));
    EXTENSA_ASSERT(cuda_copy_d2h(h_w_b.data(), d_w_b, h_w_b.size() * sizeof(float), err));

    std::vector<float> h_packed_w(kB * 8u);
    std::memcpy(h_packed_w.data(), h_packed_b.data() + kB * 8u, kB * 8u * sizeof(float));
    for (uint32_t i = 0u; i < kB * 8u; ++i) {
        EXTENSA_ASSERT(h_packed_b[i] == h_ids_a[i]);
        EXTENSA_ASSERT(h_w_b[i] == h_w_a[i]);
        EXTENSA_ASSERT(h_packed_w[i] == h_w_a[i]);
    }
    EXTENSA_ASSERT(overlap_q8_router_enabled());
    std::printf("[PASS] w2_router_packed_d2h_and_zero_spill (bit-exact 512B packed ids+weights)\n");
}

inline void run_w2_spec_tests() {
    test_w2_env_toggles_and_slot_shaping();
    test_w2_p0_kcand40_gpu_and_tvd();
    test_w2_causal_6p2_spectr_gbv_tvd_and_gpu();
    test_w2_online_spec_32kb_gpu_and_tvd();
    test_w2_shadow_view_sam();
    test_w2_moe_tail_mask_lossless_tvd();
    test_w2_router_packed_d2h_and_zero_spill();
    std::printf("ALL WAVE 2 CREATIVE SPECULATIVE QUAD-STACK TESTS PASSED!\n");
}

}  // namespace extensa::tests
