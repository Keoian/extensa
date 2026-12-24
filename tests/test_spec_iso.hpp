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
    {
        // only W = 2 observed, on a build 30% faster than the prior line: the slope must follow the observed level
        // (EXTENSA_SPEC_LIN_PRIOR_SCALE), not the absolute prior (which made W = 3 look +9 ms and pinned W = 2)
        SpecCostModel w2;
        w2.lin_prior_scaled = true;
        const float t2 = 0.7f * (SpecCostModel::kLinPriorA + 2.0f * SpecCostModel::kLinPriorB);
        for (uint32_t i = 0u; i < 300u; ++i) w2.lin_observe(2u, t2);
        const float slope = w2.step_ms_linear(3u) - w2.step_ms_linear(2u);
        EXTENSA_ASSERT(std::fabs(w2.step_ms_linear(2u) - t2) < 0.5f);
        EXTENSA_ASSERT(std::fabs(slope - 0.7f * SpecCostModel::kLinPriorB) < 0.6f);
        w2.lin_prior_scaled = false;
        EXTENSA_ASSERT(w2.step_ms_linear(3u) - w2.step_ms_linear(2u) > slope + 2.0f);
    }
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
    // rule kNonCausal is a control: slot k's window decision reads slot k's own drawn-token probability (the
    // shape of the default sampled rule, whose draft_probs[k] is the drawn token's probability). It must show bias,
    // which proves the test can see one. kDefx is EXTENSA_SPEC_DEFX (choose_verify_window_defx) with draft_probs =
    // the drawn token's probability (as the live sampled path passes it) and a calibration state that varies by draw.
    enum McRule { kIso, kNonCausal, kDefx };
    SpecCostModel cmx[8];
    for (uint32_t i = 0u; i < 8u; ++i) {
        set_linear_cost(cmx[i], 30.0f, kSlope[i & 3u]);
        for (uint32_t j = 0u; j < SpecCostModel::kMaxSlots; ++j) {
            // half the states uncalibrated (slot_obs 0: raw conf_exp), half with acceptance / EMA mismatch
            cmx[i].slot_obs[j] = (i < 4u) ? 0u : 5u + 3u * j;
            cmx[i].sigma[j] = (i & 1u) ? 0.85f : 0.45f;
            cmx[i].draft_p_ema[j] = 0.6f;
            cmx[i].ce_ema[j] = (i & 2u) ? 0.5f : 0.8f;
        }
    }
    auto run_mc = [&](McRule rule, double& tvd, double& max_z, uint32_t* v_hist) {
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
            if (rule == kNonCausal) {
                V = 2u;  // keep slot k while its own drawn token is likely enough
                while (V < 8u && conf[V - 1u] >= 0.45f) ++V;
            } else if (rule == kDefx) {
                V = cmx[(d >> 1) & 7u].choose_verify_window_defx(conf, cexp, 8u);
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
    double tvd = 0.0, max_z = 0.0, tvd_nc = 0.0, max_z_nc = 0.0, tvd_dx = 0.0, max_z_dx = 0.0;
    uint32_t v_hist[9]{}, v_hist_nc[9]{}, v_hist_dx[9]{};
    run_mc(kIso, tvd, max_z, v_hist);
    run_mc(kNonCausal, tvd_nc, max_z_nc, v_hist_nc);
    run_mc(kDefx, tvd_dx, max_z_dx, v_hist_dx);
    uint32_t v_mid = 0u, v_mid_dx = 0u;
    for (uint32_t w = 3u; w <= 7u; ++w) {
        v_mid += v_hist[w];
        v_mid_dx += v_hist_dx[w];
    }
    std::printf("  [TVD SpecIso dyn V] N=%u joint36_TVD=%.5f max_z=%.2f (V2=%u V3..7=%u V8=%u)\n", kN, tvd, max_z,
                v_hist[2], v_mid, v_hist[8]);
    std::printf("  [TVD SpecDefx dyn V] N=%u joint36_TVD=%.5f max_z=%.2f (V2=%u V3..7=%u V8=%u)\n", kN, tvd_dx,
                max_z_dx, v_hist_dx[2], v_mid_dx, v_hist_dx[8]);
    std::printf("  [TVD non-causal control] joint36_TVD=%.5f max_z=%.2f\n", tvd_nc, max_z_nc);
    std::fflush(stdout);
    EXTENSA_ASSERT(v_hist[2] > kN / 20u && v_mid + v_hist[8] > kN / 20u);  // the window really varies
    EXTENSA_ASSERT(v_hist_dx[2] > kN / 20u && v_mid_dx > kN / 20u);  // DEFX window varies too
    EXTENSA_ASSERT(tvd < 0.008 && max_z < 4.5);
    EXTENSA_ASSERT(tvd_dx < 0.008 && max_z_dx < 4.5);
    EXTENSA_ASSERT(max_z_nc > 8.0);  // the test detects a rule that reads slot k's drawn token
    std::printf("[PASS] spec_iso tables / causal window rule\n");
}

// EXTENSA_SPEC_DEFX (CPU only): env switch, ce_ema bookkeeping, the rule against a reference implementation, and the
// causal property: whether slot k is verified never depends on slot k's drawn-token probability draft_probs[k] (nor on
// anything of later slots).
inline void test_spec_defx() {
    using namespace extensa::models::qwen4_moe;
    EXTENSA_ASSERT(SpecCostModel::defx_enabled_from_env(nullptr) == SpecCostModel::kSpecDefxDefault);
    EXTENSA_ASSERT(SpecCostModel::defx_enabled_from_env("") == SpecCostModel::kSpecDefxDefault);
    EXTENSA_ASSERT(!SpecCostModel::defx_enabled_from_env("0"));
    EXTENSA_ASSERT(SpecCostModel::defx_enabled_from_env("1"));

    // ce_ema: updated on the observed slots like draft_p_ema (clamped to [0.01, 0.99]), untouched without conf_exp,
    // reset with sigma.
    {
        SpecCostModel c;
        const float dp[7] = {0.9f, 0.8f, 0.7f, 0.6f, 0.5f, 0.4f, 0.3f};
        const float ce[7] = {1.0f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f};
        c.observe_round(8u, 7u, 2u, dp, 3.0f, 40.0f, 5.0f, true, ce);  // slots 0, 1 accepted, slot 2 rejected
        EXTENSA_ASSERT(std::fabs(c.ce_ema[0] - (0.5f * 0.65f + 0.5f * 0.99f)) < 1e-6f);
        EXTENSA_ASSERT(std::fabs(c.ce_ema[1] - (0.5f * 0.65f + 0.5f * 0.2f)) < 1e-6f);
        EXTENSA_ASSERT(std::fabs(c.ce_ema[2] - (0.5f * 0.65f + 0.5f * 0.3f)) < 1e-6f);
        EXTENSA_ASSERT(c.ce_ema[3] == 0.65f && c.slot_obs[2] == 1u && c.slot_obs[3] == 0u);
        c.observe_round(8u, 7u, 7u, dp, 3.0f, 40.0f, 5.0f, true, nullptr);
        EXTENSA_ASSERT(c.ce_ema[3] == 0.65f && c.slot_obs[3] == 1u);
        // calibrated_conf_exp is calibrated_slot_prob with ce_ema in place of draft_p_ema
        SpecCostModel e = c;
        for (uint32_t j = 0u; j < SpecCostModel::kMaxSlots; ++j) e.draft_p_ema[j] = c.ce_ema[j];
        for (uint32_t j = 0u; j < 7u; ++j) {
            for (float x : {0.0f, 0.3f, 0.77f, 1.0f}) {
                EXTENSA_ASSERT(c.calibrated_conf_exp(j, x) == e.calibrated_slot_prob(j, x));
            }
        }
        c.reset_acceptance();
        EXTENSA_ASSERT(c.ce_ema[0] == 0.65f && c.ce_ema[2] == 0.65f && c.slot_obs[0] == 0u);
    }

    std::mt19937 rng(777u);
    std::uniform_real_distribution<float> U(0.0f, 1.0f);
    SpecCostModel cm;
    uint32_t hist[9]{};
    for (uint32_t trial = 0u; trial < 20000u; ++trial) {
        if (trial % 100u == 0u) {
            cm.lin_s1 = cm.lin_sw = cm.lin_sww = cm.lin_st = cm.lin_swt = 0.0f;
            const float a = 20.0f + 30.0f * U(rng), b = 10.0f * U(rng);
            for (uint32_t i = 0u; i < 300u; ++i) cm.lin_observe(2u + (i % 7u), a + b * static_cast<float>(2u + (i % 7u)));
        }
        for (uint32_t j = 0u; j < 8u; ++j) {
            cm.slot_obs[j] = (U(rng) < 0.2f) ? 0u : static_cast<uint32_t>(40.0f * U(rng));
            cm.sigma[j] = 0.2f + 0.75f * U(rng);
            cm.draft_p_ema[j] = 0.2f + 0.75f * U(rng);
            cm.ce_ema[j] = 0.2f + 0.75f * U(rng);
        }
        float dp[7], ce[7];
        for (uint32_t j = 0u; j < 7u; ++j) {
            dp[j] = U(rng);
            ce[j] = (U(rng) < 0.15f) ? 1.0f : U(rng);
        }
        const uint32_t max_V = (trial % 10u == 0u) ? 3u + trial % 6u : 8u;
        const uint32_t W = cm.choose_verify_window_defx(dp, ce, max_V);
        EXTENSA_ASSERT(W >= 2u && W <= max_V);
        ++hist[W];
        // reference: the replay's rule_default_exact (min window 2, myopic stop, linear cost)
        {
            float cum = 1.0f, e = 1.0f;
            uint32_t Wr = 1u;
            for (uint32_t k = 0u; k + 1u < max_V; ++k) {
                const float b = cm.calibrated_conf_exp(k, ce[k]);
                if (k + 2u > 2u && (e + cum * b) / cm.step_ms_linear(k + 2u) <= e / cm.step_ms_linear(Wr)) break;
                Wr = k + 2u;
                cum *= cm.calibrated_slot_prob(k, dp[k]);
                e += cum;
            }
            EXTENSA_ASSERT(Wr == W);
        }
        // causal: re-drawing draft_probs[>= k] (slot k's drawn-token probability and later) and conf_exp[> k] never
        // changes whether slot k is verified; with only draft_probs[k] perturbed it also never changes it.
        for (uint32_t k = 0u; k + 1u < max_V; ++k) {
            float dp2[7], ce2[7], dp3[7];
            for (uint32_t j = 0u; j < 7u; ++j) {
                dp2[j] = (j >= k) ? U(rng) : dp[j];
                ce2[j] = (j > k) ? U(rng) : ce[j];
                dp3[j] = (j == k) ? ((dp[j] < 0.5f) ? 0.99f : 0.01f) : dp[j];
            }
            const uint32_t W2 = cm.choose_verify_window_defx(dp2, ce2, max_V);
            const uint32_t W3 = cm.choose_verify_window_defx(dp3, ce, max_V);
            EXTENSA_ASSERT((W >= k + 2u) == (W2 >= k + 2u));
            EXTENSA_ASSERT((W >= k + 2u) == (W3 >= k + 2u));
        }
    }
    uint32_t mid = 0u;
    for (uint32_t w = 3u; w <= 7u; ++w) mid += hist[w];
    EXTENSA_ASSERT(hist[2] > 200u && mid > 200u);
    // the drawn-token probabilities of earlier slots do matter (so the rule is not ignoring them)
    {
        SpecCostModel c;
        for (uint32_t i = 0u; i < 300u; ++i) c.lin_observe(2u + (i % 7u), 30.0f + 6.0f * static_cast<float>(2u + (i % 7u)));
        const float ce[7] = {0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f};
        const float hi[7] = {0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f};
        const float lo[7] = {0.05f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f};
        const uint32_t w_hi = c.choose_verify_window_defx(hi, ce, 8u);
        const uint32_t w_lo = c.choose_verify_window_defx(lo, ce, 8u);
        EXTENSA_ASSERT(w_hi >= 5u && w_lo == 2u);
    }
    std::printf("[PASS] spec_defx (W hist 2=%u 3..7=%u 8=%u)\n", hist[2], mid, hist[8]);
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

inline void test_spec_acc() {
    using namespace extensa::models::qwen4_moe;
    std::printf("[TEST] spec_acc greedy acceptance predictor\n");
    EXTENSA_ASSERT(spec_acc_enabled_from_env(nullptr));  // default on (ACCEPT2)
    EXTENSA_ASSERT(spec_acc_enabled_from_env(""));
    EXTENSA_ASSERT(spec_acc_enabled_from_env("on"));
    EXTENSA_ASSERT(spec_acc_enabled_from_env("1"));
    EXTENSA_ASSERT(!spec_acc_enabled_from_env("0"));
    EXTENSA_ASSERT(!spec_acc_enabled_from_env("off"));
    EXTENSA_ASSERT(!spec_acc_enabled_from_env("false"));

    // Reference values from the offline fit (logs/accept2/scripts/acc2.py featV, same coefficients).
    SpecCostModel cm;
    const float sig[7] = {0.9f, 0.8f, 0.7f, 0.6f, 0.5f, 0.4f, 0.3f};
    const float dpe[7] = {0.85f, 0.7f, 0.6f, 0.55f, 0.5f, 0.5f, 0.5f};
    for (uint32_t j = 0u; j < 7u; ++j) {
        cm.sigma[j] = sig[j];
        cm.draft_p_ema[j] = dpe[j];
        cm.slot_obs[j] = 5u;
    }
    const float dp[7] = {0.98f, 0.9f, 0.6f, 0.97f, 0.3f, 0.05f, 0.8f};
    const float cf[7] = {0.95f, 0.85f, 0.5f, 0.9f, 0.4f, 0.2f, 0.7f};
    const uint32_t ml[7] = {3u, 4u, 0u, 0u, 2u, 3u, 0u};
    const uint32_t ml_anchor = 2u;
    // logs/accept2/scripts/gen_cpp.py ("pos=none data=tr"); no position input since ACCEPT2.
    const float ref[7] = {0.925340f, 0.827756f, 0.387477f, 0.820529f, 0.277658f, 0.133301f, 0.573661f};
    for (uint32_t k = 0u; k < 7u; ++k) {
        const float p = spec_acc_slot_prob(cm, k, dp[k], cf[k], cf[k], k ? ml[k - 1u] : ml_anchor, ml[k]);
        EXTENSA_ASSERT(std::fabs(p - ref[k]) < 2e-4f);
    }

    // Window = argmax E[tokens(W)] / step_ms_linear(W) over the predicted chain, min window honoured.
    for (uint32_t min_v = 2u; min_v <= 8u; ++min_v) {
        float out_p[7]{};
        const uint32_t W = spec_acc_choose_window(cm, dp, cf, cf, ml_anchor, ml, 8u, min_v, out_p);
        float cum = 1.0f, e = 1.0f, best = -1.0f;
        uint32_t bw = min_v;
        for (uint32_t w = 2u; w <= 8u; ++w) {
            EXTENSA_ASSERT(std::fabs(out_p[w - 2u] - ref[w - 2u]) < 2e-4f);
            cum *= out_p[w - 2u];
            e += cum;
            if (w >= min_v && e / cm.step_ms_linear(w) > best) {
                best = e / cm.step_ms_linear(w);
                bw = w;
            }
        }
        EXTENSA_ASSERT(W == bw && W >= min_v && W <= 8u);
    }
    EXTENSA_ASSERT(spec_acc_choose_window(cm, dp, cf, cf, ml_anchor, ml, 2u, 2u) == 2u);
    EXTENSA_ASSERT(spec_acc_choose_window(cm, dp, cf, cf, ml_anchor, nullptr, 8u, 2u) == 8u);
    // Confident chain -> wide window; hopeless first slot -> narrowest window.
    const float hi[7] = {0.999f, 0.999f, 0.999f, 0.999f, 0.999f, 0.999f, 0.999f};
    const float lo[7] = {0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f};
    const uint32_t mlc[7] = {5u, 6u, 7u, 8u, 9u, 10u, 11u};
    for (uint32_t j = 0u; j < 7u; ++j) cm.sigma[j] = 0.95f;
    const uint32_t w_hi = spec_acc_choose_window(cm, hi, hi, hi, 4u, mlc, 8u, 2u);
    const uint32_t w_lo = spec_acc_choose_window(cm, lo, lo, lo, 0u, ml, 8u, 2u);
    EXTENSA_ASSERT(w_hi == 8u && w_lo == 2u);
    std::printf("[PASS] spec_acc greedy acceptance predictor (W hi=%u lo=%u)\n", w_hi, w_lo);
}

}  // namespace extensa::tests
