#pragma once

// EXTENSA_SPEC_ISO: table lookup, mode gate, causal-decision property and a Monte-Carlo exactness check of the
// isotonic verify-window rule under block verification (CPU only).

#include "extensa/core/assert.hpp"
#include "extensa/models/qwen4_moe/dflash2.hpp"
#include "extensa/models/qwen4_moe/spec_iso.hpp"
#include "extensa/models/qwen4_moe/spec_tree.hpp"
#include "extensa/ops/philox.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace extensa::tests {

inline void test_spec_iso_tables_and_rule() {
    using namespace extensa::models::qwen4_moe;
    std::printf("[TEST] spec_iso tables / causal window rule\n");

    // 1. Lookup: exact at grid points, linear in between, clamped outside, every shipped table monotone in [0, 1].
    float ramp[kSpecIsoPoints];
    for (uint32_t i = 0u; i < kSpecIsoPoints; ++i) ramp[i] = 2.0f * kSpecIsoX[i] + 1.0f;
    for (uint32_t i = 0u; i < kSpecIsoPoints; ++i) {
        EXTENSA_ASSERT(std::fabs(spec_iso_lookup(ramp, kSpecIsoX[i]) - ramp[i]) < 1e-6f);
    }
    for (uint32_t i = 1u; i < kSpecIsoPoints; ++i) {
        const float xm = 0.5f * (kSpecIsoX[i - 1u] + kSpecIsoX[i]);
        EXTENSA_ASSERT(std::fabs(spec_iso_lookup(ramp, xm) - (2.0f * xm + 1.0f)) < 1e-5f);
    }
    EXTENSA_ASSERT(spec_iso_lookup(ramp, -0.5f) == ramp[0]);
    EXTENSA_ASSERT(spec_iso_lookup(ramp, 1.5f) == ramp[kSpecIsoPoints - 1u]);
    EXTENSA_ASSERT(spec_iso_lookup(ramp, std::nanf("")) == ramp[0]);
    for (uint32_t i = 1u; i < kSpecIsoPoints; ++i) EXTENSA_ASSERT(kSpecIsoX[i] > kSpecIsoX[i - 1u]);
    for (uint32_t m = 0u; m < kSpecIsoModes; ++m) {
        for (uint32_t b = 0u; b < kSpecIsoPosBuckets; ++b) {
            for (const float* t : {kSpecIsoTables[m].pre[b], kSpecIsoTables[m].post[b]}) {
                for (uint32_t i = 0u; i < kSpecIsoPoints; ++i) {
                    EXTENSA_ASSERT(t[i] >= 0.0f && t[i] <= 1.0f);
                    if (i > 0u) EXTENSA_ASSERT(t[i] >= t[i - 1u]);
                }
            }
        }
    }
    EXTENSA_ASSERT(spec_iso_bucket(0u) == 0u && spec_iso_bucket(2u) == 2u && spec_iso_bucket(6u) == 3u);

    // 2. Mode gate.
    EXTENSA_ASSERT(spec_iso_mode_mask_from_env(nullptr) == 1u);  // default: greedy only
    EXTENSA_ASSERT(spec_iso_mode_mask_from_env("") == 1u);
    EXTENSA_ASSERT(spec_iso_mode_mask_from_env("0") == 0u);
    EXTENSA_ASSERT(spec_iso_mode_mask_from_env("1") == 7u);
    EXTENSA_ASSERT(spec_iso_mode_mask_from_env("greedy,high") == 5u);
    EXTENSA_ASSERT(spec_iso_mode_mask_from_env("mid") == 2u);
    SpecIsoMode md{};
    EXTENSA_ASSERT(spec_iso_mode_for(false, 0.0f, 7u, md) && md == SpecIsoMode::kGreedy);
    EXTENSA_ASSERT(spec_iso_mode_for(true, 0.7f, 7u, md) && md == SpecIsoMode::kSampledMid);
    EXTENSA_ASSERT(spec_iso_mode_for(true, 1.0f, 7u, md) && md == SpecIsoMode::kSampledHigh);
    EXTENSA_ASSERT(!spec_iso_mode_for(true, 0.7f, 5u, md));
    EXTENSA_ASSERT(!spec_iso_mode_for(false, 0.7f, 7u, md));  // greedy draft at T > 0 keeps the old rule

    // 3. Causal property (sampled modes): whether slot k is verified depends only on post[< k], pre[<= k].
    //    Re-randomising post[>= k] and pre[> k] must never change it.
    SpecCostModel cm;
    std::mt19937 rng(12345u);
    std::uniform_real_distribution<float> U(0.0f, 1.0f);
    // step time a + b * W as the rule sees it (SpecCostModel::step_ms_linear after many observed rounds)
    auto set_linear_cost = [](SpecCostModel& c, float a, float b) {
        c.lin_s1 = c.lin_sw = c.lin_sww = c.lin_st = c.lin_swt = 0.0f;
        for (uint32_t i = 0u; i < 300u; ++i) {
            const uint32_t W = 2u + (i % 7u);
            c.lin_observe(W, a + b * static_cast<float>(W));
        }
    };
    set_linear_cost(cm, 30.0f, 6.0f);
    EXTENSA_ASSERT(std::fabs(cm.step_ms_linear(2u) - 42.0f) < 1.5f && std::fabs(cm.step_ms_linear(8u) - 78.0f) < 1.5f);
    SpecCostModel cm_prior;
    EXTENSA_ASSERT(std::fabs(cm_prior.step_ms_linear(4u) - (SpecCostModel::kLinPriorA + 4.0f * SpecCostModel::kLinPriorB)) < 0.01f);
    uint32_t hist[9]{};
    for (uint32_t trial = 0u; trial < 4000u; ++trial) {
        if (trial % 50u == 0u) set_linear_cost(cm, 20.0f + 40.0f * U(rng), 12.0f * U(rng));
        for (uint32_t j = 0u; j < 8u; ++j) cm.sigma[j] = 0.2f + 0.7f * U(rng);
        float pre[7], post[7];
        for (uint32_t j = 0u; j < 7u; ++j) {
            pre[j] = U(rng);
            post[j] = U(rng);
        }
        const SpecIsoMode mode = (trial & 1u) ? SpecIsoMode::kSampledMid : SpecIsoMode::kSampledHigh;
        const uint32_t W = spec_iso_choose_window(cm, mode, pre, post, 8u, 2u);
        EXTENSA_ASSERT(W >= 2u && W <= 8u);
        ++hist[W];
        for (uint32_t k = 0u; k < 7u; ++k) {
            float pre2[7], post2[7];
            for (uint32_t j = 0u; j < 7u; ++j) {
                pre2[j] = (j > k) ? U(rng) : pre[j];
                post2[j] = (j >= k) ? U(rng) : post[j];
            }
            const uint32_t W2 = spec_iso_choose_window(cm, mode, pre2, post2, 8u, 2u);
            EXTENSA_ASSERT((W >= k + 2u) == (W2 >= k + 2u));
        }
    }
    uint32_t mid = 0u;
    for (uint32_t w = 3u; w <= 7u; ++w) mid += hist[w];
    std::printf("  [causal] W hist: 2=%u 3..7=%u 8=%u\n", hist[2], mid, hist[8]);
    std::fflush(stdout);
    EXTENSA_ASSERT(hist[2] > 0u && mid + hist[8] > 0u);  // the rule both stops early and goes past slot 0

    // 4. Monte-Carlo exactness: order-1 Markov target P and draft Q over 6 tokens, the draft samples causally,
    //    the window comes from spec_iso_choose_window (sampled, features conf_exp / conf), block verification.
    //    The joint law of the first two output tokens must match P exactly.
    constexpr uint32_t K = 6u;
    const double P0[K] = {0.40, 0.25, 0.15, 0.10, 0.06, 0.04};
    const double Q0[K] = {0.30, 0.30, 0.10, 0.15, 0.10, 0.05};
    double P[K][K], Q[K][K];
    for (uint32_t a = 0u; a < K; ++a) {
        double sp = 0.0, sq = 0.0;
        for (uint32_t b = 0u; b < K; ++b) {
            P[a][b] = std::exp(-0.9 * std::fabs(static_cast<double>(b) - static_cast<double>((a * 2u + 1u) % K)));
            Q[a][b] = std::exp(-0.6 * std::fabs(static_cast<double>(b) - static_cast<double>((a * 2u + 1u) % K)) +
                               0.25 * static_cast<double>((a + b) % 3u));
            if (a % 2u == 0u) Q[a][b] = std::pow(Q[a][b], 3.0);  // some confident, some flat draft rows
            sp += P[a][b];
            sq += Q[a][b];
        }
        for (uint32_t b = 0u; b < K; ++b) {
            P[a][b] /= sp;
            Q[a][b] /= sq;
        }
    }
    auto sample_cat = [](const double* p, uint32_t n, double u) {
        for (uint32_t i = 0u; i < n; ++i) {
            u -= p[i];
            if (u <= 0.0) return i;
        }
        return n - 1u;
    };
    SpecCostModel cms[4];
    static constexpr float kSlope[4] = {0.0f, 1.0f, 4.0f, 12.0f};
    for (uint32_t i = 0u; i < 4u; ++i) set_linear_cost(cms[i], 30.0f, kSlope[i]);
    constexpr uint32_t kN = 200000u;
    // noncausal = true is a control: slot k's window decision reads slot k's own drawn-token probability (the
    // shape of the default sampled rule, whose draft_probs[k] is the drawn token's probability). It must show bias,
    // which proves the test can see one.
    auto run_mc = [&](bool noncausal, double& tvd, double& max_z, uint32_t* v_hist) {
        std::vector<uint32_t> counts(K * K, 0u);
        for (uint32_t d = 0u; d < kN; ++d) {
            int32_t draft_tok[7]{};
            DraftPosDist dd[8]{};
            float conf[7]{}, cexp[7]{};
            for (uint32_t j = 0u; j < 7u; ++j) {
                const double* qv = (j == 0u) ? Q0 : Q[draft_tok[j - 1u]];
                double c2 = 0.0;
                dd[j].count = K;
                for (uint32_t k = 0u; k < K; ++k) {
                    dd[j].ids[k] = static_cast<int32_t>(k);
                    dd[j].probs[k] = static_cast<float>(qv[k]);
                    c2 += qv[k] * qv[k];
                }
                const uint32_t pick = sample_cat(
                    qv, K, static_cast<double>(ops::philox_u01(424242ull + d, 300u + j, ops::kPhiloxDraft, 0u)));
                draft_tok[j] = static_cast<int32_t>(pick);
                conf[j] = static_cast<float>(qv[pick]);
                cexp[j] = static_cast<float>(c2);
            }
            const SpecIsoMode mode = (d & 1u) ? SpecIsoMode::kSampledMid : SpecIsoMode::kSampledHigh;
            // the step-time model varies by draw (independent of the draft), so the rule spans windows 2..8
            SpecCostModel& cmd = cms[(d >> 1) & 3u];
            for (uint32_t j = 0u; j < 8u; ++j) cmd.sigma[j] = ((d >> 3) & 1u) ? 0.9f : 0.5f;
            uint32_t V = 0u;
            if (noncausal) {
                V = 2u;  // keep slot k while its own drawn token is likely enough
                while (V < 8u && conf[V - 1u] >= 0.45f) ++V;
            } else {
                V = spec_iso_choose_window(cmd, mode, cexp, conf, 8u, 2u);
            }
            EXTENSA_ASSERT(V >= 2u && V <= 8u);
            ++v_hist[V];
            const TreeSpecDesc tr = TreeSpecDesc::make_linear(V);
            int32_t node_tok[8]{};
            for (uint32_t j = 1u; j < V; ++j) node_tok[j] = draft_tok[j - 1u];
            int32_t tids[8 * K]{};
            float tprobs[8 * K]{};
            uint32_t tcnts[8]{};
            for (uint32_t v = 0u; v < V; ++v) {
                const double* pv = (v == 0u) ? P0 : P[node_tok[v]];
                tcnts[v] = K;
                for (uint32_t k = 0u; k < K; ++k) {
                    tids[v * K + k] = static_cast<int32_t>(k);
                    tprobs[v * K + k] = static_cast<float>(pv[k]);
                }
            }
            const auto res = verify_tree_spectr_gbv_host(tr, node_tok, tids, tprobs, tcnts, K, dd, true,
                                                         515151ull + d, 10, 99, 98);
            uint32_t x1 = 0u, x2 = 0u;
            if (res.matched_drafts == 0u) {
                x1 = static_cast<uint32_t>(res.bonus_tok);
                x2 = sample_cat(P[x1], K, static_cast<double>(ops::philox_u01(626262ull + d, 1u, 11u, 0u)));
            } else if (res.matched_drafts == 1u) {
                x1 = static_cast<uint32_t>(res.win_tokens[0]);
                x2 = static_cast<uint32_t>(res.bonus_tok);
            } else {
                x1 = static_cast<uint32_t>(res.win_tokens[0]);
                x2 = static_cast<uint32_t>(res.win_tokens[1]);
            }
            EXTENSA_ASSERT(x1 < K && x2 < K);
            ++counts[x1 * K + x2];
        }
        tvd = 0.0;
        max_z = 0.0;
        for (uint32_t a = 0u; a < K; ++a) {
            for (uint32_t b = 0u; b < K; ++b) {
                const double ref = P0[a] * P[a][b];
                const double emp = static_cast<double>(counts[a * K + b]) / static_cast<double>(kN);
                tvd += 0.5 * std::fabs(emp - ref);
                const double se = std::sqrt(std::max(ref * (1.0 - ref), 1e-9) / static_cast<double>(kN));
                max_z = std::max(max_z, std::fabs(emp - ref) / se);
            }
        }
    };
    double tvd = 0.0, max_z = 0.0, tvd_nc = 0.0, max_z_nc = 0.0;
    uint32_t v_hist[9]{}, v_hist_nc[9]{};
    run_mc(false, tvd, max_z, v_hist);
    run_mc(true, tvd_nc, max_z_nc, v_hist_nc);
    uint32_t v_mid = 0u;
    for (uint32_t w = 3u; w <= 7u; ++w) v_mid += v_hist[w];
    std::printf("  [TVD SpecIso dyn V] N=%u joint36_TVD=%.5f max_z=%.2f (V2=%u V3..7=%u V8=%u)\n", kN, tvd, max_z,
                v_hist[2], v_mid, v_hist[8]);
    std::printf("  [TVD non-causal control] joint36_TVD=%.5f max_z=%.2f\n", tvd_nc, max_z_nc);
    std::fflush(stdout);
    EXTENSA_ASSERT(v_hist[2] > kN / 20u && v_mid + v_hist[8] > kN / 20u);  // the window really varies
    EXTENSA_ASSERT(tvd < 0.008 && max_z < 4.5);
    EXTENSA_ASSERT(max_z_nc > 8.0);  // the test detects a rule that reads slot k's drawn token
    std::printf("[PASS] spec_iso tables / causal window rule\n");
}

// EXTENSA_SPEC_COST_LINEAR (CPU only): online linear step-time fit and the default verify-window rule priced with it.
inline void test_spec_cost_linear() {
    using namespace extensa::models::qwen4_moe;
    // observe_round feeds the online linear step-time fit, and choose_verify_window maximises
    // E[tokens(W)] / (a + b * W) with it (checked against a brute-force argmax).
    {
        SpecCostModel lin;
        lin.linear_cost = true;
        for (uint32_t i = 0u; i < 400u; ++i) {
            const uint32_t W = 2u + (i % 7u);
            // draft 4 ms + verify 20 ms + 6.5 ms per row (CPU part arbitrary: the linear fit uses the round total)
            lin.observe_round(W, W - 1u, 0u, nullptr, 4.0f, 20.0f + 6.5f * static_cast<float>(W), 5.0f, false);
        }
        EXTENSA_ASSERT(std::fabs(lin.step_ms_linear(2u) - 37.0f) < 1.0f);
        EXTENSA_ASSERT(std::fabs(lin.step_ms_linear(8u) - 76.0f) < 1.0f);
        EXTENSA_ASSERT(std::fabs(lin.step_ms(5u) - lin.step_ms_linear(5u)) < 1e-6f);

        const float probs[4][7] = {{0.95f, 0.92f, 0.90f, 0.88f, 0.85f, 0.82f, 0.80f},
                                   {0.72f, 0.65f, 0.58f, 0.52f, 0.48f, 0.45f, 0.42f},
                                   {0.50f, 0.25f, 0.15f, 0.10f, 0.08f, 0.05f, 0.05f},
                                   {0.90f, 0.85f, 0.30f, 0.90f, 0.90f, 0.90f, 0.90f}};
        uint32_t w_lin[4]{}, w_old[4]{};
        for (uint32_t c = 0u; c < 4u; ++c) {
            for (uint32_t min_v = 2u; min_v <= 4u; ++min_v) {
                float cum = 1.0f, e = 1.0f, best = -1.0f;
                uint32_t best_w = 0u;
                for (uint32_t W = 2u; W <= 8u; ++W) {
                    cum *= lin.calibrated_slot_prob(W - 2u, probs[c][W - 2u]);
                    e += cum;
                    if (W >= min_v && e / lin.step_ms_linear(W) > best) {
                        best = e / lin.step_ms_linear(W);
                        best_w = W;
                    }
                }
                EXTENSA_ASSERT(lin.choose_verify_window(probs[c], 8u, min_v, false) == best_w);
            }
            w_lin[c] = lin.choose_verify_window(probs[c], 8u, 2u, false);
            SpecCostModel old = lin;
            old.linear_cost = false;
            w_old[c] = old.choose_verify_window(probs[c], 8u, 2u, false);
            EXTENSA_ASSERT(w_lin[c] <= w_old[c]);  // linear rows are dearer than the concave model's: never wider
        }
        EXTENSA_ASSERT(w_lin[0] >= 6u);  // a strong chain still earns a wide window
        EXTENSA_ASSERT(w_lin[2] <= 3u);
        EXTENSA_ASSERT(w_lin[1] < w_old[1]);
        std::printf("[PASS] spec_cost_linear (t2=%.1f t8=%.1f W lin/old: %u/%u %u/%u %u/%u %u/%u)\n",
                    lin.step_ms_linear(2u), lin.step_ms_linear(8u), w_lin[0], w_old[0], w_lin[1], w_old[1],
                    w_lin[2], w_old[2], w_lin[3], w_old[3]);
    }
}

}  // namespace extensa::tests
