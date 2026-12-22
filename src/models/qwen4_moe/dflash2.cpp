#include "extensa/models/qwen4_moe/dflash2.hpp"

#include "extensa/core/env_once.hpp"
#include "extensa/core/json.hpp"
#include "extensa/core/safetensors.hpp"
#include "extensa/models/qwen4_moe/config.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/ops/philox.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"

#include <algorithm>
#include <chrono>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <vector>

namespace extensa::models::qwen4_moe {
namespace {

inline float bf16_to_f32_host(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

bool load_dflash2_config(const std::string& dflash_dir, DFlash2Config& out, std::string& err) {
    const auto parsed = json::parse_file(dflash_dir + "/config.json");
    if (!parsed.ok || !parsed.value.is_object()) {
        err = "dflash2: failed to parse config.json: " + parsed.error;
        return false;
    }
    const auto& root = parsed.value;
    auto u32 = [&](const json::Value& obj, std::string_view k, uint32_t def) -> uint32_t {
        const auto* v = obj.get(k);
        return v ? static_cast<uint32_t>(v->as_i64(def)) : def;
    };

    out.num_hidden_layers = u32(root, "num_hidden_layers", 5);
    out.hidden_size = u32(root, "hidden_size", 2048);
    out.intermediate_size = u32(root, "intermediate_size", 6144);
    out.vocab_size = u32(root, "vocab_size", 248320);
    out.num_attention_heads = u32(root, "num_attention_heads", 16);
    out.num_key_value_heads = u32(root, "num_key_value_heads", 2);
    out.head_dim = u32(root, "head_dim", 128);
    out.sliding_window = u32(root, "sliding_window", 2048);
    out.is_causal = root.get("is_causal") ? root.get("is_causal")->as_bool(true) : true;
    if (const auto* v = root.get("rms_norm_eps")) out.rms_norm_eps = static_cast<float>(v->as_f64(1e-6));
    if (const auto* v = root.get("rope_theta")) out.rope_theta = v->as_f64(1e7);

    const auto* dc = root.get("dflash_config");
    if (!dc || !dc->is_object()) {
        err = "dflash2: config.json missing dflash_config";
        return false;
    }
    out.block_size = u32(*dc, "block_size", u32(root, "block_size", 8));
    out.mask_token_id = static_cast<int32_t>(dc->get("mask_token_id") ? dc->get("mask_token_id")->as_i64(248077) : 248077);
    out.conv_kernel_size = u32(*dc, "conv_kernel_size", 2);
    out.conv_group_size = u32(*dc, "conv_group_size", 16);
    out.selector_rank = u32(*dc, "selector_rank", 256);
    out.selector_top_k = u32(*dc, "selector_top_k", 16);

    out.target_layer_ids.clear();
    if (const auto* tl = dc->get("target_layer_ids"); tl && tl->is_array()) {
        for (const auto& item : tl->as_array()) {
            out.target_layer_ids.push_back(static_cast<uint32_t>(item.as_i64(0)));
        }
    }
    if (out.target_layer_ids.empty() || out.block_size < 2 || out.block_size > 16 || out.selector_top_k == 0 ||
        out.head_dim != 128 || out.conv_kernel_size != 2 || out.conv_group_size == 0 ||
        (out.hidden_size % out.conv_group_size) != 0) {
        err = "dflash2: unsupported drafter config parameters";
        return false;
    }
    return true;
}

}  // namespace

void dflash2_select_candidate_path_cpu(const int32_t* cand_ids,
                                       const float* cand_lp,
                                       const float* sel_h,
                                       const uint16_t* pred_cb,
                                       const uint16_t* succ_cb,
                                       int32_t anchor_tok,
                                       uint32_t n_pos,
                                       uint32_t top_k,
                                       uint32_t rank,
                                       int32_t* out_tokens,
                                       float* out_probs,
                                       float* out_conf,
                                       float* out_conf_exp) {
    std::vector<float> ph(rank);
    std::vector<float> scores(top_k);
    int32_t prev = anchor_tok;
    for (uint32_t p = 0; p < n_pos; ++p) {
        const uint16_t* pred_row = pred_cb + static_cast<size_t>(prev) * rank;
        const float* h_row = sel_h + static_cast<size_t>(p) * rank;
        for (uint32_t r = 0; r < rank; ++r) {
            ph[r] = bf16_to_f32_host(pred_row[r]) * h_row[r];
        }

        float best_score = -FLT_MAX;
        float best_lp = -10.0f;
        int32_t best_id = cand_ids[static_cast<size_t>(p) * top_k];
        for (uint32_t c = 0; c < top_k; ++c) {
            const int32_t cid = cand_ids[static_cast<size_t>(p) * top_k + c];
            const uint16_t* succ_row = succ_cb + static_cast<size_t>(cid) * rank;
            float dot = 0.0f;
            for (uint32_t r = 0; r < rank; ++r) {
                dot += ph[r] * bf16_to_f32_host(succ_row[r]);
            }
            const float lp = cand_lp[static_cast<size_t>(p) * top_k + c];
            const float score = lp + dot;
            scores[c] = score;
            if (score > best_score) {
                best_score = score;
                best_lp = lp;
                best_id = cid;
            }
        }
        out_tokens[p] = best_id;
        if (out_probs) out_probs[p] = std::exp(std::min(0.0f, best_lp));
        if (out_conf || out_conf_exp) {
            float z = 0.0f;
            for (uint32_t c = 0; c < top_k; ++c) z += std::exp(scores[c] - best_score);
            const float p_max = (z > 0.0f) ? (1.0f / z) : 1.0f;
            if (out_conf) out_conf[p] = p_max;
            if (out_conf_exp) out_conf_exp[p] = p_max;
        }
        prev = best_id;
    }
}

namespace {

void dflash2_sample_candidate_path_cpu(const int32_t* cand_ids,
                                       const float* cand_lp,
                                       const float* cand_lse,
                                       const float* sel_h,
                                       const uint16_t* pred_cb,
                                       const uint16_t* succ_cb,
                                       int32_t anchor_tok,
                                       int32_t base_pos,
                                       uint32_t n_pos,
                                       uint32_t cand_stride,
                                       uint32_t target_top_k,
                                       uint32_t rank,
                                       float target_temp,
                                       float top_p,
                                       uint64_t seed,
                                       float beta_low_h,
                                       float beta_high_h,
                                       float fixed_mult,
                                       float beta_low_h_p1,
                                       float beta_high_h_p1,
                                       bool kcand32,
                                       int32_t* out_tokens,
                                       float* out_probs,
                                       DraftPosDist* out_dists,
                                       float* out_conf = nullptr,
                                       float* out_conf_exp = nullptr,
                                       float top_p_p0_high_h = 0.0f,
                                       uint32_t eff_k_p0_override = 0u,
                                       bool p0_kcand40 = false,
                                       bool slot_shaping = false,
                                       const OnlineSpecEntry* online_bias = nullptr,
                                       float online_alpha = 0.0f) {
    std::vector<float> ph(rank);
    const uint32_t eff_k_p1 = std::min<uint32_t>(std::max<uint32_t>(target_top_k, 1u),
                                                 std::min<uint32_t>(cand_stride, DraftPosDist::kMaxK));
    const uint32_t eff_k_p0 = (p0_kcand40 && eff_k_p0_override > 0u)
                                  ? std::min<uint32_t>(std::max<uint32_t>(eff_k_p0_override, eff_k_p1),
                                                       std::min<uint32_t>(cand_stride, DraftPosDist::kMaxK))
                                  : eff_k_p1;
    const float t_eff = std::max(target_temp, 1e-4f);
    const float inv_target_t = 1.0f / t_eff;
    int32_t prev = anchor_tok;
    (void) cand_lse;

    for (uint32_t p = 0; p < n_pos; ++p) {
        const uint32_t eff_k = (p == 0u) ? eff_k_p0 : eff_k_p1;
        const uint32_t n_bi = (p == 0u && p0_kcand40)
                                  ? eff_k
                                  : (kcand32 ? std::min<uint32_t>(eff_k, 32u) : std::min<uint32_t>(eff_k, 16u));
        const uint16_t* pred_row = pred_cb + static_cast<size_t>(prev) * rank;
        const float* h_row = sel_h + static_cast<size_t>(p) * rank;
        for (uint32_t r = 0; r < rank; ++r) {
            ph[r] = bf16_to_f32_host(pred_row[r]) * h_row[r];
        }

        std::pair<float, int32_t> scored[DraftPosDist::kMaxK];
        float sum_dot = 0.0f;
        for (uint32_t c = 0; c < n_bi; ++c) {
            const int32_t cid = cand_ids[static_cast<size_t>(p) * cand_stride + c];
            const uint16_t* succ_row = succ_cb + static_cast<size_t>(cid) * rank;
            float dot = 0.0f;
            for (uint32_t r = 0; r < rank; ++r) {
                dot += ph[r] * bf16_to_f32_host(succ_row[r]);
            }
            sum_dot += dot;
            const float lp = cand_lp[static_cast<size_t>(p) * cand_stride + c];
            const float bias_add = (online_bias != nullptr && online_alpha > 0.0f && cid >= 0)
                                       ? (online_alpha * online_spec_lookup(online_bias, cid))
                                       : 0.0f;
            scored[c] = {lp + dot + bias_add, cid};
        }
        const float mean_dot = sum_dot / static_cast<float>(n_bi);
        for (uint32_t c = n_bi; c < eff_k; ++c) {
            const int32_t cid = cand_ids[static_cast<size_t>(p) * cand_stride + c];
            const float lp = cand_lp[static_cast<size_t>(p) * cand_stride + c];
            const float bias_add = (online_bias != nullptr && online_alpha > 0.0f && cid >= 0)
                                       ? (online_alpha * online_spec_lookup(online_bias, cid))
                                       : 0.0f;
            scored[c] = {lp + mean_dot + bias_add, cid};
        }
        for (uint32_t i = 1u; i < eff_k; ++i) {
            const auto key = scored[i];
            uint32_t j = i;
            while (j > 0u && (scored[j - 1u].first < key.first ||
                              (scored[j - 1u].first == key.first && scored[j - 1u].second > key.second))) {
                scored[j] = scored[j - 1u];
                --j;
            }
            scored[j] = key;
        }

        const float max_s = scored[0].first;
        float probs_nom[DraftPosDist::kMaxK];
        float sum_nom = 0.0f;
        for (uint32_t i = 0; i < eff_k; ++i) {
            probs_nom[i] = std::exp((scored[i].first - max_s) * inv_target_t);
            sum_nom += probs_nom[i];
        }
        const float inv_nom = (sum_nom > 0.0f) ? (1.0f / sum_nom) : (1.0f / static_cast<float>(eff_k));
        float H_p = 0.0f;
        for (uint32_t i = 0; i < eff_k; ++i) {
            const float pi = probs_nom[i] * inv_nom;
            if (pi > 1e-7f) H_p -= pi * std::log(pi);
        }

        const float b_lo = (p == 0u) ? beta_low_h : beta_low_h_p1;
        const float b_hi = (p == 0u) ? beta_high_h : beta_high_h_p1;
        const float base_mult = (fixed_mult > 0.0f) ? std::clamp(fixed_mult, 0.1f, 2.0f)
                                                    : std::clamp((H_p < 1.2f) ? b_lo : b_hi, 0.35f, 1.25f);
        const float mult = slot_shaping ? compute_slot_shaped_beta(p, H_p, base_mult) : base_mult;
        const float inv_t = 1.0f / std::max(mult * t_eff, 1e-4f);

        float probs[DraftPosDist::kMaxK];
        float sum = 0.0f;
        for (uint32_t i = 0; i < eff_k; ++i) {
            probs[i] = std::exp((scored[i].first - max_s) * inv_t);
            sum += probs[i];
        }
        const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : (1.0f / static_cast<float>(eff_k));
        for (uint32_t i = 0; i < eff_k; ++i) probs[i] *= inv_sum;

        uint32_t cut = eff_k;
        const float eff_top_p = (p == 0u && H_p >= 1.2f && top_p_p0_high_h > 0.0f) ? top_p_p0_high_h : top_p;
        if (eff_top_p < 1.0f) {
            float cum = 0.0f;
            for (uint32_t i = 0; i < eff_k; ++i) {
                cum += probs[i];
                if (cum >= eff_top_p) {
                    cut = i + 1u;
                    break;
                }
            }
            float nsum = 0.0f;
            for (uint32_t i = 0; i < cut; ++i) nsum += probs[i];
            if (nsum > 0.0f) {
                for (uint32_t i = 0; i < cut; ++i) probs[i] /= nsum;
            }
        }

        auto& dist = out_dists[p];
        dist.count = cut;
        dist.raw_count = eff_k;
        dist.entropy = H_p;
        for (uint32_t i = 0; i < cut; ++i) {
            dist.ids[i] = scored[i].second;
            dist.probs[i] = probs[i];
        }
        for (uint32_t i = 0; i < eff_k; ++i) {
            dist.raw_ids[i] = scored[i].second;
            dist.raw_scores[i] = scored[i].first;
        }

        const uint32_t sample_pos = static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(p));
        float draw = ops::philox_u01(seed, sample_pos, ops::kPhiloxDraft);
        uint32_t pick = cut - 1u;
        for (uint32_t i = 0; i < cut; ++i) {
            draw -= probs[i];
            if (draw <= 0.0f) {
                pick = i;
                break;
            }
        }
        const int32_t chosen_id = dist.ids[pick];
        out_tokens[p] = chosen_id;
        if (out_probs) out_probs[p] = std::clamp(1.0f - 0.14f * H_p, 0.25f, 0.99f);
        if (out_conf) out_conf[p] = probs[pick];
        if (out_conf_exp) {
            float q2 = 0.0f;
            for (uint32_t i = 0; i < cut; ++i) q2 += probs[i] * probs[i];
            out_conf_exp[p] = q2;
        }
        prev = chosen_id;
    }
}

}  // namespace

SpecCostModel::SpecCostModel() { reset_all(); }

void SpecCostModel::reset_acceptance() {
    for (uint32_t j = 0u; j < kMaxSlots; ++j) {
        sigma[j] = 0.65f;
        draft_p_ema[j] = 0.65f;
        ce_ema[j] = 0.65f;
        slot_obs[j] = 0u;
    }
    dflash2_acc_ema = 0.0f;
    dflash2_acc_obs = 0u;
}

void SpecCostModel::reset_all() {
    reset_acceptance();
    draft_overhead_ms = 2.8f;
    verify_fixed_ms = 14.0f;
    verify_var_unit_ms = 2.2f;
    cost_obs = 0u;
    lin_s1 = lin_sw = lin_sww = lin_st = lin_swt = 0.0f;
}

void SpecCostModel::lin_observe(uint32_t W, float step_ms) {
    if (W < 2u || !(step_ms > 0.1f) || step_ms > 1000.0f) return;
    const float k = 1.0f - kLinDecay;
    const float w = static_cast<float>(W);
    lin_s1 = k * lin_s1 + 1.0f;
    lin_sw = k * lin_sw + w;
    lin_sww = k * lin_sww + w * w;
    lin_st = k * lin_st + step_ms;
    lin_swt = k * lin_swt + w * step_ms;
}

bool SpecCostModel::lin_prior_scaled_enabled() {
    static const bool on = [] {
        const char* env = std::getenv("EXTENSA_SPEC_LIN_PRIOR_SCALE");
        return !(env != nullptr && env[0] == '0' && env[1] == '\0');
    }();
    return on;
}

float SpecCostModel::step_ms_linear(uint32_t W) const {
    // prior: kLinPriorW pseudo-rounds on the prior line at W = 3 and at W = 8. With EXTENSA_SPEC_LIN_PRIOR_SCALE (default
    // on) the prior keeps its shape but takes its level from the observed rounds: scaled so that it passes through the
    // observed mean step time at the observed mean W. Otherwise a run that only verifies W = 2 (no W spread: the slope
    // comes from the prior alone) on a build faster than the prior line sees a steep slope, keeps W = 2, and stays there.
    const float pw = kLinPriorW;
    float scale = 1.0f;
    if (lin_prior_scaled && lin_s1 >= 1.0f) {
        const float lvl = kLinPriorA + kLinPriorB * (lin_sw / lin_s1);
        scale = std::clamp((lin_st / lin_s1) / lvl, 0.25f, 4.0f);
    }
    const float p3 = scale * (kLinPriorA + 3.0f * kLinPriorB), p8 = scale * (kLinPriorA + 8.0f * kLinPriorB);
    const float s1 = lin_s1 + 2.0f * pw;
    const float sw = lin_sw + pw * 11.0f;
    const float sww = lin_sww + pw * 73.0f;
    const float st = lin_st + pw * (p3 + p8);
    const float swt = lin_swt + pw * (3.0f * p3 + 8.0f * p8);
    const float mw = sw / s1, mt = st / s1;
    const float var = sww / s1 - mw * mw;
    float b = (var > 1e-3f) ? (swt / s1 - mw * mt) / var : kLinPriorB;
    b = std::max(b, 0.0f);
    const float a = mt - b * mw;
    return std::max(0.1f, a + b * static_cast<float>(W));
}

bool SpecCostModel::linear_cost_enabled() {
    static const bool on = [] {
        const char* env = std::getenv("EXTENSA_SPEC_COST_LINEAR");
        return env != nullptr && env[0] != '\0' && std::atoi(env) != 0;  // opt-in: A/B on the 1070 was neutral
    }();
    return on;
}

bool SpecCostModel::enabled() {
    const char* env = EXTENSA_ENV("EXTENSA_SPEC_COST_MODEL");
    if (env != nullptr && env[0] != '\0') {
        return std::atoi(env) != 0;
    }
    return true;
}

float SpecCostModel::predict_step_ms(uint32_t W) const {
    if (W <= 1u) return std::max(0.1f, verify_fixed_ms);
    const float w_f = static_cast<float>(W);
    const float n_tiles = static_cast<float>((W + kTcTileN - 1u) / kTcTileN);
    const float gpu_fixed = verify_fixed_ms * (1.0f + 0.65f * (n_tiles - 1.0f));
    const float gpu_linear = 0.015f * verify_fixed_ms * static_cast<float>(W - 2u);
    const float cpu_var = verify_var_unit_ms * std::pow(w_f, 0.75f);
    return std::max(0.1f, draft_overhead_ms + gpu_fixed + gpu_linear + cpu_var);
}

float SpecCostModel::calibrated_slot_prob(uint32_t j, float raw_p) const {
    const float rp = std::clamp(raw_p, 0.01f, 0.99f);
    if (j >= kMaxSlots || slot_obs[j] == 0u) return rp;
    const float n = static_cast<float>(slot_obs[j]);
    const float w = n / (n + 6.0f);
    const float ratio = std::clamp(sigma[j] / std::max(draft_p_ema[j], 0.15f), 0.45f, 1.75f);
    const float cal = 1.0f + w * (ratio - 1.0f);
    return std::clamp(rp * cal, 0.02f, 0.99f);
}

float SpecCostModel::calibrated_conf_exp(uint32_t j, float conf_exp) const {
    const float rp = std::clamp(conf_exp, 0.01f, 0.99f);
    if (j >= kMaxSlots || slot_obs[j] == 0u) return rp;
    const float n = static_cast<float>(slot_obs[j]);
    const float w = n / (n + 6.0f);
    const float ratio = std::clamp(sigma[j] / std::max(ce_ema[j], 0.15f), 0.45f, 1.75f);
    const float cal = 1.0f + w * (ratio - 1.0f);
    return std::clamp(rp * cal, 0.02f, 0.99f);
}

uint32_t SpecCostModel::choose_verify_window_defx(const float* draft_probs,
                                                  const float* conf_exp,
                                                  uint32_t max_V) const {
    if (max_V <= 2u || draft_probs == nullptr || conf_exp == nullptr) return max_V;
    const uint32_t n = max_V - 1u;  // draft slots available
    float cum = 1.0f;               // estimated P(slots < k accepted), from the drawn tokens of slots < k
    float exp_cur = 1.0f;           // E[tokens] when verifying slots < k
    uint32_t W = 1u;
    for (uint32_t k = 0u; k < n; ++k) {
        // slot k is priced from its distribution only (conf_exp[k]); draft_probs[k] is read after the decision
        const float b = calibrated_conf_exp(k, conf_exp[k]);
        if (k >= 1u && (exp_cur + cum * b) / step_ms_linear(k + 2u) <= exp_cur / step_ms_linear(W)) break;
        W = k + 2u;
        cum *= calibrated_slot_prob(k, draft_probs[k]);
        exp_cur += cum;
    }
    return W;
}

bool SpecCostModel::defx_enabled_from_env(const char* raw) {
    if (raw == nullptr || raw[0] == '\0') return kSpecDefxDefault;
    return std::atoi(raw) != 0;
}

bool SpecCostModel::defx_enabled() {
    static const bool on = defx_enabled_from_env(std::getenv("EXTENSA_SPEC_DEFX"));
    return on;
}

float SpecCostModel::expected_accepted_drafts(uint32_t max_drafts) const {
    const uint32_t lim = std::min<uint32_t>(max_drafts, kMaxSlots);
    float cum = 1.0f;
    float exp_acc = 0.0f;
    for (uint32_t j = 0u; j < lim; ++j) {
        cum *= std::clamp(sigma[j], 0.0f, 1.0f);
        exp_acc += cum;
    }
    return exp_acc;
}

float SpecCostModel::expected_accepted_ema() const {
    return (dflash2_acc_obs > 0u) ? dflash2_acc_ema : expected_accepted_drafts(7u);
}

uint32_t SpecCostModel::choose_verify_window(const float* draft_probs,
                                             uint32_t max_V,
                                             uint32_t min_V,
                                             bool stochastic) const {
    if (max_V <= 1u) return max_V;
    const uint32_t eff_min = std::min<uint32_t>(std::max<uint32_t>(min_V, 2u), max_V);
    if (max_V <= eff_min) return max_V;

    // Expected emitted tokens E[a(v) + 1] = 1 + sum_{j=0}^{v-1} prod_{i=0}^{j} q_i.
    float cum_p = 1.0f;
    float exp_tok = 1.0f;
    uint32_t best_W = eff_min;
    float best_rate = -1.0f;

    for (uint32_t W = 2u; W <= max_V; ++W) {
        const uint32_t j = W - 2u;
        float q_j = (j < kMaxSlots) ? sigma[j] : 0.35f;
        if (draft_probs != nullptr) {
            q_j = calibrated_slot_prob(j, draft_probs[j]);
        }
        if (stochastic && j == 0u && draft_probs != nullptr) {
            // Preserve high-acceptance stochastic Block Verification prefix floor
            q_j = std::max(q_j, std::clamp(draft_probs[0], 0.02f, 0.99f));
        }
        cum_p *= q_j;
        exp_tok += cum_p;
        if (W >= eff_min) {
            const float rate = exp_tok / step_ms(W);
            if (rate > best_rate) {
                best_rate = rate;
                best_W = W;
            }
        }
    }
    return best_W;
}

void SpecCostModel::observe_round(uint32_t W_verified,
                                  uint32_t n_draft_verify,
                                  uint32_t matched_drafts,
                                  const float* draft_probs,
                                  float draft_plus_commit_ms,
                                  float verify_ms,
                                  float cpu_miss_ms,
                                  bool update_acceptance,
                                  const float* conf_exp) {
    if (verify_ms > 0.1f && verify_ms < 500.0f && W_verified >= 2u) {
        const float alpha_c = (cost_obs < 8u) ? (1.0f / static_cast<float>(cost_obs + 1u)) : 0.12f;
        if (draft_plus_commit_ms > 0.05f && draft_plus_commit_ms < 50.0f) {
            draft_overhead_ms = (cost_obs == 0u)
                ? draft_plus_commit_ms
                : ((1.0f - alpha_c) * draft_overhead_ms + alpha_c * draft_plus_commit_ms);
        }
        const float cpu_clamped = std::clamp(cpu_miss_ms, 0.0f, verify_ms * 0.85f);
        const float n_tiles = static_cast<float>((W_verified + kTcTileN - 1u) / kTcTileN);
        const float tile_mult = 1.0f + 0.65f * (n_tiles - 1.0f) + 0.015f * static_cast<float>(W_verified - 2u);
        const float obs_fixed = std::max(verify_ms - cpu_clamped, 0.25f * verify_ms) / tile_mult;
        const float obs_var = cpu_clamped / std::pow(static_cast<float>(W_verified), 0.75f);
        verify_fixed_ms = (cost_obs == 0u)
            ? obs_fixed
            : ((1.0f - alpha_c) * verify_fixed_ms + alpha_c * obs_fixed);
        verify_var_unit_ms = (cost_obs == 0u)
            ? obs_var
            : ((1.0f - alpha_c) * verify_var_unit_ms + alpha_c * obs_var);
        ++cost_obs;
    }
    if (draft_plus_commit_ms > 0.05f && W_verified >= 2u) lin_observe(W_verified, draft_plus_commit_ms + verify_ms);

    if (update_acceptance && n_draft_verify > 0u) {
        const uint32_t lim = std::min<uint32_t>(n_draft_verify, kMaxSlots);
        const uint32_t obs_end = std::min<uint32_t>(matched_drafts + 1u, lim);
        for (uint32_t j = 0u; j < obs_end; ++j) {
            const float acc = (j < matched_drafts) ? 1.0f : 0.0f;
            const float alpha_a = (slot_obs[j] < 10u) ? (1.0f / static_cast<float>(slot_obs[j] + 2u)) : 0.08f;
            sigma[j] = (1.0f - alpha_a) * sigma[j] + alpha_a * acc;
            if (draft_probs != nullptr) {
                const float rp = std::clamp(draft_probs[j], 0.01f, 0.99f);
                draft_p_ema[j] = (1.0f - alpha_a) * draft_p_ema[j] + alpha_a * rp;
            }
            if (conf_exp != nullptr) {
                ce_ema[j] = (1.0f - alpha_a) * ce_ema[j] + alpha_a * std::clamp(conf_exp[j], 0.01f, 0.99f);
            }
            ++slot_obs[j];
        }
        const float alpha_e = (dflash2_acc_obs < 10u) ? (1.0f / static_cast<float>(dflash2_acc_obs + 1u)) : 0.08f;
        const float obs_acc = static_cast<float>(matched_drafts);
        dflash2_acc_ema =
            (dflash2_acc_obs == 0u) ? obs_acc : ((1.0f - alpha_e) * dflash2_acc_ema + alpha_e * obs_acc);
        ++dflash2_acc_obs;
    }
}

bool ReAnchorState::enabled() {
    const char* env = EXTENSA_ENV("EXTENSA_DFLASH_REANCHOR");
    if (env != nullptr && env[0] != '\0') {
        return std::atoi(env) != 0;
    }
    return false;
}

bool SamSkipController::env_enabled() {
    const char* env = EXTENSA_ENV("EXTENSA_SAM_SKIP_DRAFT");
    if (env != nullptr && env[0] != '\0') {
        return std::atoi(env) != 0;
    }
    return true;
}

uint32_t SamSkipController::env_min_match() {
    const char* env = EXTENSA_ENV("EXTENSA_SAM_SKIP_MIN_MATCH");
    if (env != nullptr && env[0] != '\0') {
        const int v = std::atoi(env);
        return static_cast<uint32_t>(std::clamp(v, 3, 64));
    }
    return 5u;
}

bool SamSkipController::env_min_match_explicit() {
    const char* env = EXTENSA_ENV("EXTENSA_SAM_SKIP_MIN_MATCH");
    return (env != nullptr && env[0] != '\0');
}

bool SamSkipController::should_skip(uint32_t match_len,
                                    uint32_t min_match,
                                    bool stochastic,
                                    size_t context_len,
                                    bool explicit_min,
                                    bool from_prompt) const {
    uint32_t eff_min = min_match;
    if (!explicit_min) {
        if (!from_prompt) {
            // Self-generated repeats (e.g. JSON arrays / numbered lists where keys repeat but values change)
            // stay on Hybrid DFlash2 + SAM Branch B unless the verbatim self-copy is unmistakably deep (>= 14)!
            eff_min = std::max<uint32_t>(eff_min, 14u);
        } else if (momentum_rounds == 0u) {
            // Longer contexts have higher coincidental n-gram collision rates; keep 5..7-token matches on
            // zero-risk Hybrid DFlash2+SAM Branch B unless match_len >= 8 (4K+) or SAM has proved verbatim momentum!
            if (context_len >= 4096u) {
                eff_min = std::max<uint32_t>(eff_min, 8u);
            } else if (context_len >= 512u) {
                eff_min = std::max<uint32_t>(eff_min, 6u);
            }
        }
    }
    if (stochastic) {
        const uint32_t stoch_min = std::max<uint32_t>(eff_min + 3u, 8u);
        if (match_len < stoch_min) return false;
        if (cooldown_rounds > 0u) return false;
        if (obs >= 1u && acc_ema < 0.50f) return false;
        return true;
    }
    if (match_len < eff_min) return false;
    // During backoff cooldown, require an unmistakable deep verbatim match (>= 12 tokens) and no repeat misses;
    // shorter matches stay on Hybrid DFlash2+SAM Branch B (which wakes us immediately if Branch B wins!).
    if (cooldown_rounds > 0u) {
        if (miss_streak >= 2u || match_len < std::max<uint32_t>(eff_min + 7u, 12u)) return false;
        return true;
    }
    if (obs >= 1u && acc_ema < 0.50f) return false;
    return true;
}

bool SamSkipController::allow_wide_window(uint32_t match_len,
                                          uint32_t min_match,
                                          bool stochastic,
                                          bool from_prompt) const {
    if (stochastic) return false;
    if (from_prompt) {
        return (consecutive_full_hits >= 2u && match_len >= std::max<uint32_t>(min_match + 7u, 12u));
    }
    return (consecutive_full_hits >= 3u && match_len >= std::max<uint32_t>(min_match + 15u, 20u));
}

uint32_t SamSkipController::max_skip_verify_window(uint32_t match_len,
                                                   uint32_t min_match,
                                                   bool stochastic,
                                                   uint32_t max_v,
                                                   uint32_t max_wide_v,
                                                   bool from_prompt) const {
    if (allow_wide_window(match_len, min_match, stochastic, from_prompt)) {
        return max_wide_v;
    }
    // Cold marginal matches (5..6 tokens without verified momentum) cap at V<=6 so coincidental
    // prose/template matches never bloat verify cost past a small draft window.
    if (!stochastic && momentum_rounds == 0u && match_len < min_match + 2u) {
        return std::min<uint32_t>(max_v, 6u);
    }
    return max_v;
}

void SamSkipController::observe_skip(uint32_t n_draft_verify, uint32_t matched_drafts) {
    ++skip_rounds;
    ++obs;
    const uint32_t denom = std::max<uint32_t>(1u, n_draft_verify);
    const float r_acc = std::min(1.0f, static_cast<float>(matched_drafts) / static_cast<float>(denom));
    const float alpha = (r_acc < 0.50f) ? 0.50f : 0.35f;
    acc_ema = (1.0f - alpha) * acc_ema + alpha * r_acc;

    if (n_draft_verify >= 7u && matched_drafts == n_draft_verify) {
        ++consecutive_full_hits;
    } else {
        consecutive_full_hits = 0u;
    }

    if (r_acc >= 0.65f && matched_drafts >= 4u) {
        momentum_rounds = 4u;
        miss_streak = 0u;
        cooldown_rounds = 0u;
    } else if (acc_ema < 0.50f || r_acc < 0.50f) {
        momentum_rounds = 0u;
        ++miss_streak;
        const uint32_t shift = std::min<uint32_t>(miss_streak - 1u, 2u);
        cooldown_rounds = 32u << shift;  // 32 -> 64 -> 128 rounds on false-positive prose/template misses
        if (acc_ema >= 0.50f) acc_ema = 0.45f;
        ++backoff_events;
    }
}

void SamSkipController::observe_branch_b_win(uint32_t matched_drafts) {
    if (matched_drafts >= 3u) {
        cooldown_rounds = 0u;
        miss_streak = 0u;
        momentum_rounds = 4u;
        if (acc_ema < 0.70f) acc_ema = 0.70f;
    }
}

void SamSkipController::tick_dflash_round() {
    consecutive_full_hits = 0u;
    if (momentum_rounds > 0u) --momentum_rounds;
    if (cooldown_rounds > 0u) {
        --cooldown_rounds;
        if (cooldown_rounds == 0u && acc_ema < 0.55f) {
            acc_ema = 0.55f;
        }
    }
}

bool df2_fast_enabled() {
    const char* env = EXTENSA_ENV("EXTENSA_DF2_FAST");
    if (env != nullptr && env[0] != '\0') {
        return std::atoi(env) != 0;
    }
    return true;
}

bool df2_nvfp4_all_enabled() {
    if (!df2_fast_enabled()) return false;
    const char* env = EXTENSA_ENV("EXTENSA_DF2_NVFP4_ALL");
    if (env != nullptr && env[0] != '\0') {
        return std::atoi(env) != 0;
    }
    return true;
}

bool df2_hi4_lmhead_enabled() {
    if (!df2_fast_enabled()) return false;
    const char* env = EXTENSA_ENV("EXTENSA_DF2_HI4_LMHEAD");
    if (env != nullptr && env[0] != '\0') {
        return std::atoi(env) != 0;
    }
    return false;
}

bool df2_specvocab_enabled() {
    const char* env = EXTENSA_ENV("EXTENSA_DF2_SPECVOCAB");
    if (env != nullptr && env[0] != '\0') {
        return std::atoi(env) != 0;
    }
    return false;
}

bool decode_fuse_v2_enabled() {
    const char* env = EXTENSA_ENV("EXTENSA_DECODE_FUSE_V2");
    if (env != nullptr && env[0] != '\0') {
        return std::atoi(env) != 0;
    }
    return true;
}

bool causal_alpha_fix_enabled() {
    const char* env = EXTENSA_ENV("EXTENSA_CAUSAL_ALPHA_FIX");
    if (env != nullptr && env[0] != '\0') {
        return std::atoi(env) != 0;
    }
    return false;
}

bool no_det_branch_b_stoch_enabled() {
    const char* env = EXTENSA_ENV("EXTENSA_NO_DET_BRANCH_B_STOCH");
    if (env != nullptr && env[0] != '\0') {
        return std::atoi(env) != 0;
    }
    return true;
}

bool dual_shaping_ema_enabled() {
    const char* env = EXTENSA_ENV("EXTENSA_DUAL_SHAPING_EMA");
    if (env != nullptr && env[0] != '\0') {
        return std::atoi(env) != 0;
    }
    return false;
}

bool suffix_stoch_guard_enabled() {
    const char* env = EXTENSA_ENV("EXTENSA_SUFFIX_STOCH_GUARD");
    if (env != nullptr && env[0] != '\0') {
        return std::atoi(env) != 0;
    }
    return true;
}

bool ple_early_submit_enabled() {
    const char* env = EXTENSA_ENV("EXTENSA_PLE_EARLY_SUBMIT");
    if (env != nullptr && env[0] != '\0') {
        return std::atoi(env) != 0;
    }
#if defined(_WIN32)
    // Windows: a decode-size PLE read costs ~0.5 ms + 11 us/row on the reference NVMe; synchronous it stalls layer 0.
    return true;
#else
    return false;
#endif
}

// EXTENSA_ROUND_TRACE_K=2 (or 3) with EXTENSA_ROUND_TRACE: GPU marks after each drafter kernel group. The marks
// are external event-record nodes captured into each draft graph; the engine prints the last launched graph's
// marks as one "J" line per round (id:us from the round's first event). Diagnostic only, off by default.
namespace {
struct DraftKTrace {
    bool init{false};
    bool on{false};
    std::vector<std::pair<int, void*>>* building{nullptr};
    std::vector<std::pair<const void*, std::vector<std::pair<int, void*>>>> per_exec;
    const std::vector<std::pair<int, void*>>* last{nullptr};
    bool enabled() {
        if (!init) {
            init = true;
            const char* t = std::getenv("EXTENSA_ROUND_TRACE");
            const char* k = std::getenv("EXTENSA_ROUND_TRACE_K");
            on = (t != nullptr && t[0] != '\0' && k != nullptr && (std::atoi(k) & 2) != 0);
        }
        return on;
    }
    void mark(int id, void* stream) {
        if (building == nullptr) return;
        void* ev = nullptr;
        std::string e;
        if (!cuda_event_create(ev, e)) return;
        if (!cuda_event_record_external(ev, stream, e)) return;
        building->emplace_back(id, ev);
    }
};
DraftKTrace g_dk{};
}  // namespace

void round_trace_xmark(int i);  // engine_decode.cpp (EXTENSA_ROUND_TRACE X line)

void dflash2_draft_ktrace_dump(FILE* f, void* base_ev) {
    if (f == nullptr || g_dk.last == nullptr) return;
    std::fputs("\nJ", f);
    for (const auto& m : *g_dk.last) {
        std::fprintf(f, " %d:%.1f", m.first, cuda_event_elapsed_ms(base_ev, m.second) * 1000.0f);
    }
    g_dk.last = nullptr;
}

// EXTENSA_DF2_ZC=0 restores the copy-engine H2D/D2H copies of the draft's per-round inputs and outputs. Default:
// one copy kernel at the start of the draft graph reads them from the mapped pinned block and one at the end writes
// the results back (same bytes; on WDDM each small copy-engine copy costs ~15-17 us of stream time).
bool df2_zc_enabled() {
    static const bool on = [] {
        const char* env = std::getenv("EXTENSA_DF2_ZC");
        return !(env != nullptr && env[0] != '\0' && std::atoi(env) == 0);
    }();
    return on;
}

// EXTENSA_DF2_Q8_FUSE=0 restores the sm_61 NVFP4 GEMVs' own x quantize launches in the draft graph. Default: the
// producer kernels (dyn_conv2, attention merge) also write the per-32 int8 bytes and scales (same arithmetic).
static bool df2_q8_fuse_enabled() {
    static const bool on = [] {
        const char* env = std::getenv("EXTENSA_DF2_Q8_FUSE");
        return !(env != nullptr && env[0] != '\0' && std::atoi(env) == 0);
    }();
    return on;
}

DFlash2Drafter::~DFlash2Drafter() { release(); }

void DFlash2Drafter::release() {
    for (auto& g : draft_graphs_) {
        if (g.exec) cuda_graph_exec_destroy(g.exec);
    }
    draft_graphs_.clear();
    if (ev_graph_done_ != nullptr) {
        cuda_event_destroy(ev_graph_done_);
        ev_graph_done_ = nullptr;
    }
    mask_init_emb_key_ = nullptr;
    d_sp_logits_ = nullptr;
    if (h_pinned_) {
        cuda_free_pinned_small(h_pinned_);
        h_pinned_ = nullptr;
        d_hpin_ = nullptr;
    }
    if (h_pred_cb_mapped_) {
        cuda_free_pinned_small(h_pred_cb_mapped_);
        h_pred_cb_mapped_ = nullptr;
        d_pred_cb_mapped_ = nullptr;
    }
    if (h_succ_cb_mapped_) {
        cuda_free_pinned_small(h_succ_cb_mapped_);
        h_succ_cb_mapped_ = nullptr;
        d_succ_cb_mapped_ = nullptr;
    }
    use_gpu_selector_ = false;
    h_emb_ = nullptr;
    h_cand_ids_ = nullptr;
    h_cand_lp_ = nullptr;
    h_cand_lse_ = nullptr;
    h_sel_h_ = nullptr;
    h_stoch_params_ = nullptr;
    h_tree_cfg_ = nullptr;
    h_out_tree_ = nullptr;
    h_commit_meta_ = nullptr;
    pending_commit_ = {};
    d_cand_lse_ = nullptr;
    d_stoch_params_ = nullptr;
    d_draft_dists_ = nullptr;
    d_tree_cfg_ = nullptr;
    d_out_tree_ = nullptr;
    d_commit_meta_ = nullptr;
    d_online_bias_ = nullptr;
    host_online_bias_.clear();
    shadow_sam_.reset();
    shadow_tok_.reset();
    shadow_tok_dir_.clear();
    shadow_tok_tried_ = false;
    h_anchor_pos_ = nullptr;
    d_anchor_pos_ = nullptr;
    h_supp_ids_ = nullptr;
    h_supp_count_ = nullptr;
    d_supp_ids_ = nullptr;
    d_supp_count_ = nullptr;
    h_out_draft_ = nullptr;
    h_out_probs_ = nullptr;
    h_out_conf_ = nullptr;
    h_out_conf_exp_ = nullptr;
    d_out_draft_ = nullptr;
    d_out_probs_ = nullptr;
    d_out_conf_ = nullptr;
    d_out_conf_exp_ = nullptr;
    supp_bitset_.clear();
    supp_count_ = 0;
    supp_ring_cursor_ = kSpecialCount;
    supp_dirty_ = true;
    runtime_vram_.release();
    weights_vram_.release();
    host_pred_cb_.clear();
    host_succ_cb_.clear();
    layers_.clear();
    d_ring_k_.clear();
    d_ring_v_.clear();
    d_ring_k_sc_.clear();
    d_ring_v_sc_.clear();
    kv_ring_int8_ = false;
    nvfp4_all_active_ = false;
    loaded_ = false;
}

void DFlash2Drafter::reset_supplement() {
    if (!loaded_ || !h_supp_ids_) return;
    std::fill(supp_bitset_.begin(), supp_bitset_.end(), static_cast<uint8_t>(0));
    supp_count_ = 0;
    const uint32_t sp_end = std::min<uint32_t>(cfg_.vocab_size, kSpecialBase + kSpecialCount);
    for (uint32_t id = kSpecialBase; id < sp_end && supp_count_ < kMaxSuppTokens; ++id) {
        if (draft_vocab_limit_ > 0u && id < draft_vocab_limit_) continue;
        h_supp_ids_[supp_count_++] = static_cast<int32_t>(id);
        supp_bitset_[id >> 3] |= static_cast<uint8_t>(1u << (id & 7u));
    }
    supp_ring_cursor_ = supp_count_;
    supp_dirty_ = true;
}

void DFlash2Drafter::set_draft_vocab_limit(uint32_t limit) {
    if (limit == draft_vocab_limit_) return;
    draft_vocab_limit_ = limit;
    if (!loaded_ || !h_supp_ids_ || limit == 0u) return;
    // Remove any supplement token now covered by [0..limit) to guarantee zero duplicate scoring!
    uint32_t write_idx = 0;
    for (uint32_t i = 0; i < supp_count_; ++i) {
        const int32_t id = h_supp_ids_[i];
        if (id >= 0 && static_cast<uint32_t>(id) >= limit) {
            h_supp_ids_[write_idx++] = id;
        } else if (id >= 0 && static_cast<uint32_t>(id) < cfg_.vocab_size) {
            supp_bitset_[static_cast<uint32_t>(id) >> 3] &= static_cast<uint8_t>(~(1u << (static_cast<uint32_t>(id) & 7u)));
        }
    }
    supp_count_ = write_idx;
    if (supp_ring_cursor_ < kSpecialCount || supp_ring_cursor_ >= supp_count_) {
        supp_ring_cursor_ = std::min<uint32_t>(kSpecialCount, supp_count_);
    }
    supp_dirty_ = true;
}

void DFlash2Drafter::add_supplement_tokens(const int32_t* ids, uint32_t count) {
    if (!loaded_ || !h_supp_ids_ || !ids || count == 0u || draft_vocab_limit_ == 0u) return;
    const uint32_t min_id = draft_vocab_limit_;
    const uint32_t vocab = cfg_.vocab_size;
    const uint32_t dyn_base = std::min<uint32_t>(kSpecialCount, supp_count_);
    const uint32_t dyn_span = (kMaxSuppTokens > dyn_base) ? (kMaxSuppTokens - dyn_base) : 0u;
    for (uint32_t i = 0; i < count; ++i) {
        const int32_t tok = ids[i];
        if (tok < 0) continue;
        const uint32_t u = static_cast<uint32_t>(tok);
        if (u < min_id || u >= vocab) continue;
        const uint8_t bit = static_cast<uint8_t>(1u << (u & 7u));
        if ((supp_bitset_[u >> 3] & bit) != 0u) continue;

        if (supp_count_ < kMaxSuppTokens) {
            h_supp_ids_[supp_count_++] = tok;
            supp_bitset_[u >> 3] |= bit;
            supp_dirty_ = true;
        } else if (dyn_span > 0u) {
            if (supp_ring_cursor_ < dyn_base || supp_ring_cursor_ >= kMaxSuppTokens) {
                supp_ring_cursor_ = dyn_base;
            }
            const int32_t old = h_supp_ids_[supp_ring_cursor_];
            if (old >= 0 && static_cast<uint32_t>(old) < vocab) {
                supp_bitset_[static_cast<uint32_t>(old) >> 3] &=
                    static_cast<uint8_t>(~(1u << (static_cast<uint32_t>(old) & 7u)));
            }
            h_supp_ids_[supp_ring_cursor_] = tok;
            supp_bitset_[u >> 3] |= bit;
            ++supp_ring_cursor_;
            if (supp_ring_cursor_ >= kMaxSuppTokens) supp_ring_cursor_ = dyn_base;
            supp_dirty_ = true;
        }
    }
}

bool DFlash2Drafter::in_supplement(int32_t tok) const {
    if (!loaded_ || tok < 0) return false;
    const uint32_t u = static_cast<uint32_t>(tok);
    if (u >= cfg_.vocab_size || (u >> 3) >= supp_bitset_.size()) return false;
    return (supp_bitset_[u >> 3] & static_cast<uint8_t>(1u << (u & 7u))) != 0u;
}

bool DFlash2Drafter::load(const std::string& dflash_dir, std::string& err) {
    using Clock = std::chrono::steady_clock;
    release();
    const auto t0 = Clock::now();

    if (!load_dflash2_config(dflash_dir, cfg_, err)) return false;

    SafeTensorsArchive ar;
    if (!ar.open(dflash_dir, err)) return false;

    const uint32_t H = cfg_.hidden_size;
    const uint32_t NT = static_cast<uint32_t>(cfg_.target_layer_ids.size());
    const uint32_t AQ = cfg_.num_attention_heads * cfg_.head_dim;
    const uint32_t KV = cfg_.num_key_value_heads * cfg_.head_dim;
    const uint32_t FF = cfg_.intermediate_size;
    const uint32_t groups = H / cfg_.conv_group_size;
    const uint32_t conv_out = 4u * groups;

    // 1. Keep rank-256 selector codebooks in HOST RAM (0 MiB VRAM!).
    //    Prefer GPU-mapped pinned RAM so the GPU lazy selector reads ~60.9 KB/round directly inside CUDA Graph!
    const uint64_t cb_elems = static_cast<uint64_t>(cfg_.vocab_size) * cfg_.selector_rank;
    const uint64_t cb_bytes = cb_elems * sizeof(uint16_t);
    auto verify_cb = [&](const std::string& name) -> const TensorInfo* {
        const TensorInfo* t = ar.find(name);
        if (!t || t->dtype != DType::BF16 || static_cast<uint64_t>(t->numel()) != cb_elems) {
            err = "dflash2: missing or malformed codebook " + name;
            return nullptr;
        }
        return t;
    };
    const TensorInfo* t_pred = verify_cb("candidate_selector.predecessor_codebook");
    if (!t_pred) return false;
    const TensorInfo* t_succ = verify_cb("candidate_selector.successor_codebook");
    if (!t_succ) return false;

    bool try_mapped = (cfg_.selector_rank == 256u) &&
                      (query_host_mem_available() > 2ull * cb_bytes + (512ull << 20));
    if (try_mapped) {
        std::string map_err;
        if (cuda_alloc_pinned_mapped(h_pred_cb_mapped_, d_pred_cb_mapped_, cb_bytes, map_err) &&
            cuda_alloc_pinned_mapped(h_succ_cb_mapped_, d_succ_cb_mapped_, cb_bytes, map_err)) {
            if (!ar.read_tensor(*t_pred, h_pred_cb_mapped_, err)) return false;
            if (!ar.read_tensor(*t_succ, h_succ_cb_mapped_, err)) return false;
            use_gpu_selector_ = true;
        } else {
            if (h_pred_cb_mapped_) {
                cuda_free_pinned_small(h_pred_cb_mapped_);
                h_pred_cb_mapped_ = nullptr;
                d_pred_cb_mapped_ = nullptr;
            }
            if (h_succ_cb_mapped_) {
                cuda_free_pinned_small(h_succ_cb_mapped_);
                h_succ_cb_mapped_ = nullptr;
                d_succ_cb_mapped_ = nullptr;
            }
            use_gpu_selector_ = false;
        }
    }
    if (!use_gpu_selector_) {
        host_pred_cb_.resize(static_cast<size_t>(cb_elems));
        host_succ_cb_.resize(static_cast<size_t>(cb_elems));
        if (!ar.read_tensor(*t_pred, host_pred_cb_.data(), err)) return false;
        if (!ar.read_tensor(*t_succ, host_succ_cb_.data(), err)) return false;
    }

    // 2. Allocate compact NVFP4 (4/6) + optional Q6_32 weight VRAM arena (~144 MiB with NVFP4-all, saving ~8.15 MiB!)
    nvfp4_all_active_ = df2_nvfp4_all_enabled() && ((H * NT) % 64u == 0u) && ((H % 64u) == 0u);
    const uint64_t fc_elems = static_cast<uint64_t>(H) * (H * NT);
    const uint64_t sel_elems = static_cast<uint64_t>(cfg_.selector_rank) * H;
    const uint64_t fc_bytes = nvfp4_all_active_ ? ((fc_elems >> 1) + (fc_elems >> 4) + H * 4ull)
                                                : ((fc_elems * 25ull) / 32ull);
    const uint64_t sel_bytes = nvfp4_all_active_ ? ((sel_elems >> 1) + (sel_elems >> 4) + cfg_.selector_rank * 4ull)
                                                 : ((sel_elems * 25ull) / 32ull);
    const uint64_t per_layer_nvfp4_params = static_cast<uint64_t>(AQ) * H + static_cast<uint64_t>(H) * AQ + 3ull * FF * H;
    const uint64_t per_layer_small_params = 2ull * KV * H + 2ull * conv_out * H;
    const uint64_t per_layer_nvfp4_bytes = (per_layer_nvfp4_params >> 1) + (per_layer_nvfp4_params >> 4);
    const uint64_t per_layer_small_bytes = nvfp4_all_active_
        ? ((per_layer_small_params >> 1) + (per_layer_small_params >> 4) + (2ull * KV + 2ull * conv_out) * 4ull)
        : ((per_layer_small_params * 25ull) / 32ull);
    const uint64_t weights_cap = fc_bytes + sel_bytes +
                                 cfg_.num_hidden_layers * (per_layer_nvfp4_bytes + per_layer_small_bytes) + (1536ull << 10);
    if (!weights_vram_.init(weights_cap, err)) return false;

    {
        VramArena staging;
        const uint64_t max_bf16 = std::max<uint64_t>(fc_elems * 2u, static_cast<uint64_t>(FF) * H * 2u) + 4096u;
        if (!staging.init(max_bf16, err)) return false;

        auto load_q6 = [&](const std::string& name, uint32_t rows, uint32_t cols, ops::Q6Matrix& out) -> bool {
            const TensorInfo* t = ar.find(name);
            if (!t || t->dtype != DType::BF16 || t->shape.size() != 2 ||
                static_cast<uint32_t>(t->shape[0]) != rows || static_cast<uint32_t>(t->shape[1]) != cols) {
                err = "dflash2: missing/mismatch Q6 tensor " + name;
                return false;
            }
            const uint8_t* ptr = ar.tensor_ptr(*t, err);
            if (!ptr) return false;
            staging.reset();
            void* tmp = staging.alloc(t->nbytes, 256);
            if (!cuda_copy_h2d(tmp, ptr, t->nbytes, err)) return false;
            out.rows = rows;
            out.cols = cols;
            out.blocks = static_cast<uint8_t*>(weights_vram_.alloc(out.data_bytes(), 256));
            out.row_scales = static_cast<float*>(weights_vram_.alloc(out.row_scale_bytes(), 256));
            return ops::quantize_bf16_to_q6_32(tmp, out.blocks, out.row_scales, rows, cols, err);
        };

        auto load_q6_pair = [&](const std::string& name_a, const std::string& name_b,
                                uint32_t rows_each, uint32_t cols, ops::Q6Matrix& out) -> bool {
            const TensorInfo* ta = ar.find(name_a);
            const TensorInfo* tb = ar.find(name_b);
            if (!ta || ta->dtype != DType::BF16 || ta->shape.size() != 2 ||
                static_cast<uint32_t>(ta->shape[0]) != rows_each || static_cast<uint32_t>(ta->shape[1]) != cols) {
                err = "dflash2: missing/mismatch Q6 tensor " + name_a;
                return false;
            }
            if (!tb || tb->dtype != DType::BF16 || tb->shape.size() != 2 ||
                static_cast<uint32_t>(tb->shape[0]) != rows_each || static_cast<uint32_t>(tb->shape[1]) != cols) {
                err = "dflash2: missing/mismatch Q6 tensor " + name_b;
                return false;
            }
            const uint8_t* ptr_a = ar.tensor_ptr(*ta, err);
            if (!ptr_a) return false;
            const uint8_t* ptr_b = ar.tensor_ptr(*tb, err);
            if (!ptr_b) return false;
            staging.reset();
            auto* tmp = static_cast<uint8_t*>(staging.alloc(ta->nbytes + tb->nbytes, 256));
            if (!cuda_copy_h2d(tmp, ptr_a, ta->nbytes, err)) return false;
            if (!cuda_copy_h2d(tmp + ta->nbytes, ptr_b, tb->nbytes, err)) return false;
            out.rows = 2u * rows_each;
            out.cols = cols;
            out.blocks = static_cast<uint8_t*>(weights_vram_.alloc(out.data_bytes(), 256));
            out.row_scales = static_cast<float*>(weights_vram_.alloc(out.row_scale_bytes(), 256));
            return ops::quantize_bf16_to_q6_32(tmp, out.blocks, out.row_scales, out.rows, cols, err);
        };

        auto load_nvfp4 = [&](const std::string& name, uint32_t rows, uint32_t cols, ops::Nvfp4Matrix& out) -> bool {
            const TensorInfo* t = ar.find(name);
            if (!t || t->dtype != DType::BF16 || t->shape.size() != 2 ||
                static_cast<uint32_t>(t->shape[0]) != rows || static_cast<uint32_t>(t->shape[1]) != cols) {
                err = "dflash2: missing/mismatch NVFP4 tensor " + name;
                return false;
            }
            const uint8_t* ptr = ar.tensor_ptr(*t, err);
            if (!ptr) return false;
            staging.reset();
            void* tmp = staging.alloc(t->nbytes, 256);
            if (!cuda_copy_h2d(tmp, ptr, t->nbytes, err)) return false;
            out.rows = rows;
            out.cols = cols;
            out.data = static_cast<uint8_t*>(weights_vram_.alloc(out.data_bytes(), 256));
            out.group_scales = static_cast<uint8_t*>(weights_vram_.alloc(out.group_scale_bytes(), 256));
            out.row_scales = static_cast<float*>(weights_vram_.alloc(out.row_scale_bytes(), 256));
            return ops::quantize_bf16_to_nvfp4_46(tmp, out.data, out.group_scales, out.row_scales, rows, cols, err);
        };

        auto load_nvfp4_pair = [&](const std::string& name_a, const std::string& name_b,
                                   uint32_t rows_each, uint32_t cols, ops::Nvfp4Matrix& out) -> bool {
            const TensorInfo* ta = ar.find(name_a);
            const TensorInfo* tb = ar.find(name_b);
            if (!ta || ta->dtype != DType::BF16 || ta->shape.size() != 2 ||
                static_cast<uint32_t>(ta->shape[0]) != rows_each || static_cast<uint32_t>(ta->shape[1]) != cols) {
                err = "dflash2: missing/mismatch NVFP4 tensor " + name_a;
                return false;
            }
            if (!tb || tb->dtype != DType::BF16 || tb->shape.size() != 2 ||
                static_cast<uint32_t>(tb->shape[0]) != rows_each || static_cast<uint32_t>(tb->shape[1]) != cols) {
                err = "dflash2: missing/mismatch NVFP4 tensor " + name_b;
                return false;
            }
            const uint8_t* ptr_a = ar.tensor_ptr(*ta, err);
            if (!ptr_a) return false;
            const uint8_t* ptr_b = ar.tensor_ptr(*tb, err);
            if (!ptr_b) return false;
            staging.reset();
            auto* tmp = static_cast<uint8_t*>(staging.alloc(ta->nbytes + tb->nbytes, 256));
            if (!cuda_copy_h2d(tmp, ptr_a, ta->nbytes, err)) return false;
            if (!cuda_copy_h2d(tmp + ta->nbytes, ptr_b, tb->nbytes, err)) return false;
            out.rows = 2u * rows_each;
            out.cols = cols;
            out.data = static_cast<uint8_t*>(weights_vram_.alloc(out.data_bytes(), 256));
            out.group_scales = static_cast<uint8_t*>(weights_vram_.alloc(out.group_scale_bytes(), 256));
            out.row_scales = static_cast<float*>(weights_vram_.alloc(out.row_scale_bytes(), 256));
            return ops::quantize_bf16_to_nvfp4_46(tmp, out.data, out.group_scales, out.row_scales, out.rows, cols, err);
        };

        auto load_f32 = [&](const std::string& name, uint64_t expected_elems, float*& out_dev) -> bool {
            const TensorInfo* t = ar.find(name);
            if (!t || (t->dtype != DType::BF16 && t->dtype != DType::F32) ||
                static_cast<uint64_t>(t->numel()) != expected_elems) {
                err = "dflash2: missing/mismatch F32 tensor " + name;
                return false;
            }
            const uint8_t* ptr = ar.tensor_ptr(*t, err);
            if (!ptr) return false;
            std::vector<float> host(static_cast<size_t>(expected_elems));
            if (t->dtype == DType::BF16) {
                const auto* src = reinterpret_cast<const uint16_t*>(ptr);
                for (size_t i = 0; i < host.size(); ++i) host[i] = bf16_to_f32_host(src[i]);
            } else {
                std::memcpy(host.data(), ptr, expected_elems * sizeof(float));
            }
            out_dev = static_cast<float*>(weights_vram_.alloc(expected_elems * sizeof(float), 256));
            return cuda_copy_h2d(out_dev, host.data(), expected_elems * sizeof(float), err);
        };

        if (nvfp4_all_active_) {
            if (!load_nvfp4("fc.weight", H, H * NT, fc_fp4_)) return false;
            if (!load_nvfp4("candidate_selector.hidden_projection.weight", cfg_.selector_rank, H, sel_h_fp4_)) return false;
        } else {
            if (!load_q6("fc.weight", H, H * NT, fc_)) return false;
            if (!load_q6("candidate_selector.hidden_projection.weight", cfg_.selector_rank, H, sel_h_)) return false;
        }
        if (!load_f32("hidden_norm.weight", H, hidden_norm_)) return false;
        if (!load_f32("norm.weight", H, norm_)) return false;

        layers_.resize(cfg_.num_hidden_layers);
        for (uint32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            auto& L = layers_[l];
            if (!load_nvfp4(p + "self_attn.q_proj.weight", AQ, H, L.q)) return false;
            if (nvfp4_all_active_) {
                if (!load_nvfp4_pair(p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight", KV, H, L.kv_fp4))
                    return false;
            } else {
                if (!load_q6_pair(p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight", KV, H, L.kv))
                    return false;
            }
            if (!load_nvfp4(p + "self_attn.o_proj.weight", H, AQ, L.o)) return false;
            if (!load_nvfp4(p + "mlp.gate_proj.weight", FF, H, L.gate)) return false;
            if (!load_nvfp4(p + "mlp.up_proj.weight", FF, H, L.up)) return false;
            if (!load_nvfp4(p + "mlp.down_proj.weight", H, FF, L.down)) return false;
            if (nvfp4_all_active_) {
                if (!load_nvfp4(p + "attention_conv.kernel_projection.weight", conv_out, H, L.conv_a_fp4)) return false;
                if (!load_nvfp4(p + "mlp_conv.kernel_projection.weight", conv_out, H, L.conv_f_fp4)) return false;
            } else {
                if (!load_q6(p + "attention_conv.kernel_projection.weight", conv_out, H, L.conv_a)) return false;
                if (!load_q6(p + "mlp_conv.kernel_projection.weight", conv_out, H, L.conv_f)) return false;
            }
            if (!load_f32(p + "input_layernorm.weight", H, L.input_ln)) return false;
            if (!load_f32(p + "post_attention_layernorm.weight", H, L.post_ln)) return false;
            if (!load_f32(p + "self_attn.q_norm.weight", cfg_.head_dim, L.q_norm)) return false;
            if (!load_f32(p + "self_attn.k_norm.weight", cfg_.head_dim, L.k_norm)) return false;
            if (!load_f32(p + "attention_conv.base_kernel", 4ull * H, L.base_a)) return false;
            if (!load_f32(p + "mlp_conv.base_kernel", 4ull * H, L.base_f)) return false;
        }
        if (!cuda_sync(err)) return false;
    }  // staging freed!
    ar.close();

    // 3. Allocate runtime VRAM (sliding-window INT8 or BF16 KV ring + taps + block activations)
    //    B6: EXTENSA_DF2_KV_INT8=1 (default ON) shrinks DFlash2 KV ring by ~49% (-5.16 MiB = +3 expert slots)!
    kv_ring_int8_ = df2_kv_int8_enabled();
    ring_cap_ = cfg_.sliding_window + 64u;
    const uint64_t ring_plane = kv_ring_int8_
        ? (static_cast<uint64_t>(ring_cap_) * KV * sizeof(int8_t))
        : (static_cast<uint64_t>(ring_cap_) * KV * sizeof(uint16_t));
    const uint64_t scale_plane = kv_ring_int8_
        ? (static_cast<uint64_t>(ring_cap_) * cfg_.num_key_value_heads * sizeof(uint16_t))
        : 0ull;
    const uint64_t ring_bytes = static_cast<uint64_t>(cfg_.num_hidden_layers) * 2u *
                                (align_up(ring_plane, 256) + (kv_ring_int8_ ? align_up(scale_plane, 256) : 0ull));
    const uint64_t runtime_cap = ring_bytes + (3840ull << 10);
    if (!runtime_vram_.init(runtime_cap, err)) return false;

    d_ring_base_ = runtime_vram_.base();
    d_ring_k_.resize(cfg_.num_hidden_layers);
    d_ring_v_.resize(cfg_.num_hidden_layers);
    d_ring_k_sc_.assign(cfg_.num_hidden_layers, nullptr);
    d_ring_v_sc_.assign(cfg_.num_hidden_layers, nullptr);
    for (uint32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
        d_ring_k_[l] = static_cast<uint16_t*>(runtime_vram_.alloc(ring_plane, 256));
        d_ring_v_[l] = static_cast<uint16_t*>(runtime_vram_.alloc(ring_plane, 256));
        if (kv_ring_int8_) {
            d_ring_k_sc_[l] = static_cast<uint16_t*>(runtime_vram_.alloc(scale_plane, 256));
            d_ring_v_sc_[l] = static_cast<uint16_t*>(runtime_vram_.alloc(scale_plane, 256));
        }
    }
    ring_total_bytes_ = runtime_vram_.used();

    auto alloc_f32 = [&](uint64_t n) -> float* {
        return static_cast<float*>(runtime_vram_.alloc(n * sizeof(float), 256));
    };
    const uint32_t B = cfg_.block_size;
    d_taps_ = alloc_f32(static_cast<uint64_t>(kMaxTapBatch) * NT * H);
    d_ctx_raw_ = alloc_f32(static_cast<uint64_t>(kMaxTapBatch) * H);
    d_ctx_ = alloc_f32(static_cast<uint64_t>(kMaxTapBatch) * H);
    d_kvb_ = alloc_f32(static_cast<uint64_t>(kMaxTapBatch) * 2u * KV);
    d_kvb_commit_ = alloc_f32(static_cast<uint64_t>(cfg_.num_hidden_layers) * 8u * 2u * KV);

    d_emb_bf16_ = static_cast<uint16_t*>(runtime_vram_.alloc(static_cast<uint64_t>(B) * H * sizeof(uint16_t), 256));
    d_x_ = alloc_f32(static_cast<uint64_t>(B) * H);
    d_xn_ = alloc_f32(static_cast<uint64_t>(B) * H);
    d_bh_ = alloc_f32(static_cast<uint64_t>(B) * H);
    d_dyn_ = alloc_f32(static_cast<uint64_t>(B) * conv_out);
    d_q_ = alloc_f32(static_cast<uint64_t>(B) * AQ);
    d_qo_ = alloc_f32(static_cast<uint64_t>(B) * AQ);
    d_ao_ = alloc_f32(static_cast<uint64_t>(B) * AQ);
    d_tmp_ = alloc_f32(static_cast<uint64_t>(B) * H);
    d_gate_ = alloc_f32(static_cast<uint64_t>(B) * FF);
    d_up_ = alloc_f32(static_cast<uint64_t>(B) * FF);
    d_mlp_h_ = alloc_f32(static_cast<uint64_t>(B) * FF);
    d_sel_h_out_ = alloc_f32(static_cast<uint64_t>(B) * cfg_.selector_rank);
    d_cand_ids_ = static_cast<int32_t*>(runtime_vram_.alloc(static_cast<uint64_t>(B) * DraftPosDist::kMaxK * sizeof(int32_t), 256));
    d_cand_lp_ = alloc_f32(static_cast<uint64_t>(B) * DraftPosDist::kMaxK);
    d_cand_lse_ = alloc_f32(B);
    d_stoch_params_ = static_cast<DraftStochParams*>(runtime_vram_.alloc(sizeof(DraftStochParams), 256));
    d_draft_dists_ = static_cast<DraftPosDist*>(runtime_vram_.alloc(16ull * sizeof(DraftPosDist), 256));
    d_tree_cfg_ = static_cast<DraftTreeConfig*>(runtime_vram_.alloc(sizeof(DraftTreeConfig), 256));
    d_out_tree_ = static_cast<TreeSpecDesc*>(runtime_vram_.alloc(sizeof(TreeSpecDesc), 256));
    d_commit_meta_ = static_cast<DFlashCommitMeta*>(runtime_vram_.alloc(sizeof(DFlashCommitMeta), 256));
    d_online_bias_ = static_cast<OnlineSpecEntry*>(
        runtime_vram_.alloc(static_cast<uint64_t>(kOnlineSpecTableCap) * sizeof(OnlineSpecEntry), 256));
    d_topk_scratch_ = alloc_f32(dflash2_kernels::topk_logprobs_scratch_floats(B, cfg_.vocab_size, DraftPosDist::kMaxK));
    d_sp_logits_ = alloc_f32(static_cast<uint64_t>(B) * kMaxSuppTokens);
    d_anchor_pos_ = static_cast<int32_t*>(runtime_vram_.alloc(256, 256));
    d_supp_ids_ = static_cast<int32_t*>(runtime_vram_.alloc(static_cast<uint64_t>(kMaxSuppTokens) * sizeof(int32_t), 256));
    d_supp_count_ = static_cast<uint32_t*>(runtime_vram_.alloc(256, 256));
    d_out_draft_ = static_cast<int32_t*>(runtime_vram_.alloc(256, 256));
    d_out_probs_ = reinterpret_cast<float*>(d_out_draft_ + 16);
    d_out_conf_ = d_out_probs_ + 16;
    d_out_conf_exp_ = d_out_probs_ + 32;

    if (!cuda_alloc_pinned_small(h_pinned_, 128ull << 10, err)) return false;
    auto* hb = static_cast<uint8_t*>(h_pinned_);
    d_hpin_ = nullptr;
    if (df2_zc_enabled()) {
        void* dp = nullptr;
        if (cuda_host_device_pointer(h_pinned_, dp)) d_hpin_ = static_cast<uint8_t*>(dp);
    }
    h_emb_ = reinterpret_cast<uint16_t*>(hb);                  // 32 KB (8 * 2048 * 2)
    h_cand_ids_ = reinterpret_cast<int32_t*>(hb + 65536);      // up to 4 KB (16 * 64 * 4)
    h_cand_lp_ = reinterpret_cast<float*>(hb + 69632);         // up to 4 KB (16 * 64 * 4)
    h_sel_h_ = reinterpret_cast<float*>(hb + 73728);           // 8 KB (8 * 256 * 4)
    h_anchor_pos_ = reinterpret_cast<int32_t*>(hb + 81920);    // 8 bytes ([0]=pos, [1]=anchor_tok)
    h_supp_ids_ = reinterpret_cast<int32_t*>(hb + 82176);      // 4352 B (1088 * 4; 5120 B reserved -> 87296)
    h_supp_count_ = reinterpret_cast<uint32_t*>(hb + 87296);   // 4 bytes
    h_out_draft_ = reinterpret_cast<int32_t*>(hb + 87552);     // 64 bytes
    h_out_probs_ = reinterpret_cast<float*>(h_out_draft_ + 16);// 64 bytes (contiguous with h_out_draft_!)
    h_out_conf_ = h_out_probs_ + 16;                           // 64 bytes (contiguous, 256 B total slab)
    h_out_conf_exp_ = h_out_probs_ + 32;                       // 64 bytes
    h_cand_lse_ = reinterpret_cast<float*>(hb + 87808);        // 64 bytes
    h_stoch_params_ = reinterpret_cast<DraftStochParams*>(hb + 88064); // 64 bytes
    h_tree_cfg_ = reinterpret_cast<DraftTreeConfig*>(hb + 88320);      // <= 256 bytes
    h_out_tree_ = reinterpret_cast<TreeSpecDesc*>(hb + 88576);         // 64 bytes
    h_commit_meta_ = reinterpret_cast<DFlashCommitMeta*>(hb + 88832);  // 64 bytes
    pending_commit_ = {};

    if (!cuda_memset_zero(d_ring_base_, ring_total_bytes_, err)) return false;
    if (!dflash2_kernels::online_spec_reset(d_online_bias_, nullptr, err)) return false;
    if (!cuda_sync(err)) return false;
    host_online_bias_.assign(kOnlineSpecTableCap, OnlineSpecEntry{});
    shadow_sam_.reset();

    supp_bitset_.assign((cfg_.vocab_size + 7u) / 8u, static_cast<uint8_t>(0));
    loaded_ = true;
    reset_supplement();
    load_sec_ = std::chrono::duration<double>(Clock::now() - t0).count();
    return true;
}

void DFlash2Drafter::reset_online_bias_host() {
    if (host_online_bias_.size() != kOnlineSpecTableCap) {
        host_online_bias_.assign(kOnlineSpecTableCap, OnlineSpecEntry{});
    } else {
        for (auto& e : host_online_bias_) {
            e.key = -1;
            e.bias = 0.0f;
        }
    }
}

const tokenizer::TiktokenTokenizer* DFlash2Drafter::ensure_shadow_tokenizer(const std::string& model_dir) {
    if (ext_shadow_tok_ != nullptr) return ext_shadow_tok_;
    if (model_dir.empty()) return nullptr;
    if (shadow_tok_tried_ && shadow_tok_dir_ == model_dir) {
        return shadow_tok_.get();
    }
    shadow_tok_tried_ = true;
    shadow_tok_dir_ = model_dir;
    auto tok = std::make_unique<tokenizer::TiktokenTokenizer>();
    std::string terr;
    if (tok->load(model_dir, terr)) {
        shadow_tok_ = std::move(tok);
        return shadow_tok_.get();
    }
    shadow_tok_.reset();
    return nullptr;
}

bool DFlash2Drafter::reset(void* stream, std::string& err) {
    if (!loaded_) return true;
    reset_supplement();
    cost_model_greedy_.reset_acceptance();
    cost_model_stoch_.reset_acceptance();
    reanchor_state_.clear();
    sam_skip_greedy_.reset();
    sam_skip_stoch_.reset();
    last_alt_cont_len_ = 0u;
    pending_commit_ = {};
    reset_online_bias_host();
    shadow_sam_.reset();
    if (d_online_bias_ != nullptr) {
        if (!dflash2_kernels::online_spec_reset(d_online_bias_, stream, err)) return false;
    }
    return cuda_memset_zero_async(d_ring_base_, ring_total_bytes_, stream, err);
}

int DFlash2Drafter::tap_slot(uint32_t layer_idx) const {
    for (size_t i = 0; i < cfg_.target_layer_ids.size(); ++i) {
        if (cfg_.target_layer_ids[i] == layer_idx) return static_cast<int>(i);
    }
    return -1;
}

bool DFlash2Drafter::record_tap(const float* R_dev, uint32_t batch, uint32_t slot, void* stream, std::string& err) {
    if (!loaded_ || batch == 0) return true;
    return dflash2_kernels::tap_mean_4stream(
        R_dev, d_taps_, batch, static_cast<uint32_t>(cfg_.target_layer_ids.size()), slot, cfg_.hidden_size, stream, err);
}

bool DFlash2Drafter::record_tap_mixed(const float* mixed_dev, uint32_t batch, uint32_t slot, void* stream, std::string& err) {
    return record_tap_mixed_to(mixed_dev, d_taps_, batch, slot, stream, err);
}

bool DFlash2Drafter::record_tap_mixed_to(const float* mixed_dev, float* dst_taps_dev, uint32_t batch, uint32_t slot, void* stream, std::string& err) {
    if (!loaded_ || batch == 0) return true;
    return dflash2_kernels::tap_copy_mixed(
        mixed_dev, dst_taps_dev, batch, static_cast<uint32_t>(cfg_.target_layer_ids.size()), slot, cfg_.hidden_size, stream, err);
}

bool DFlash2Drafter::commit_from_taps(const float* taps_dev, uint32_t count, int32_t pos0, void* stream, std::string& err) {
    if (!loaded_ || count == 0) return true;
    if (count > kMaxTapBatch) {
        err = "dflash2::commit_from_taps count exceeds kMaxTapBatch";
        return false;
    }
    const uint32_t H = cfg_.hidden_size;

    if (nvfp4_all_active_) {
        if (!ops::gemv_nvfp4_batch(fc_fp4_, taps_dev, d_ctx_raw_, count, stream, err)) return false;
    } else {
        if (!ops::gemv_q6_batch(fc_, taps_dev, d_ctx_raw_, count, stream, err)) return false;
    }
    if (!dflash2_kernels::rmsnorm_rows(d_ctx_raw_, hidden_norm_, d_ctx_, count, H, cfg_.rms_norm_eps, stream, err))
        return false;

    const uint32_t KV = cfg_.num_key_value_heads * cfg_.head_dim;
    for (uint32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
        const auto& L = layers_[l];
        if (nvfp4_all_active_) {
            if (!ops::gemv_nvfp4_batch(L.kv_fp4, d_ctx_, d_kvb_, count, stream, err)) return false;
        } else {
            if (!ops::gemv_q6_batch(L.kv, d_ctx_, d_kvb_, count, stream, err)) return false;
        }
        if (!dflash2_kernels::qk_rope_ring_write(nullptr, d_kvb_, d_kvb_ + KV, nullptr, L.k_norm, nullptr,
                                                 d_ring_k_[l], d_ring_v_[l], count, pos0, ring_cap_,
                                                 0, cfg_.num_key_value_heads, cfg_.head_dim,
                                                 cfg_.rms_norm_eps, cfg_.rope_theta, stream, err,
                                                 nullptr, 2u * KV, d_ring_k_sc_[l], d_ring_v_sc_[l])) {
            return false;
        }
    }
    return true;
}

bool DFlash2Drafter::commit(uint32_t count,
                            int32_t pos0,
                            void* stream,
                            std::string& err,
                            uint32_t branch_b_start,
                            uint64_t path_packed) {
    if (!loaded_ || count == 0u) return true;
    if (path_packed != 0ull && count <= 16u) {
        const uint32_t row_floats = static_cast<uint32_t>(cfg_.target_layer_ids.size()) * cfg_.hidden_size;
        DFlashCommitMeta meta{};
        meta.count = count;
        meta.pos0 = pos0;
        meta.path_packed = path_packed;
        meta.branch_b_start = branch_b_start;
        *h_commit_meta_ = meta;
        if (!cuda_copy_h2d_async(d_commit_meta_, h_commit_meta_, sizeof(DFlashCommitMeta), stream, err)) return false;
        float* compacted = d_taps_ + static_cast<size_t>(16u) * row_floats;
        if (!dflash2_kernels::compact_taps_by_meta(d_taps_, compacted, d_commit_meta_, count, row_floats, stream, err)) {
            return false;
        }
        return commit_from_taps(compacted, count, pos0, stream, err);
    }
    if (branch_b_start > 1u && count > 1u) {
        // Compact winning Branch B taps [branch_b_start .. branch_b_start + count - 2] down to rows [1 .. count - 1]!
        const uint64_t row_bytes =
            static_cast<uint64_t>(cfg_.target_layer_ids.size()) * cfg_.hidden_size * sizeof(float);
        if (!cuda_copy_d2d_async(reinterpret_cast<uint8_t*>(d_taps_) + row_bytes,
                                 reinterpret_cast<const uint8_t*>(d_taps_) + static_cast<uint64_t>(branch_b_start) * row_bytes,
                                 static_cast<uint64_t>(count - 1u) * row_bytes, stream, err)) {
            return false;
        }
    }
    return commit_from_taps(d_taps_, count, pos0, stream, err);
}

bool DFlash2Drafter::defer_commit(uint32_t count,
                                  int32_t pos0,
                                  void* stream,
                                  std::string& err,
                                  uint32_t branch_b_start,
                                  uint64_t path_packed) {
    if (!loaded_ || count == 0u) return true;
    if (pending_commit_.count > 0u) {
        if (!flush_pending_commit(stream, err)) return false;
    }
    static const bool fused_commit_on = []() {
        const char* env = std::getenv("EXTENSA_DF2_FUSED_COMMIT");
        if (env != nullptr && env[0] != '\0') return std::atoi(env) != 0;
        return true;
    }();
    if (fused_commit_on && count <= 8u) {
        pending_commit_.count = count;
        pending_commit_.pos0 = pos0;
        pending_commit_.branch_b_start = branch_b_start;
        pending_commit_.path_packed = path_packed;
        return true;
    }
    return commit(count, pos0, stream, err, branch_b_start, path_packed);
}

bool DFlash2Drafter::flush_pending_commit(void* stream, std::string& err) {
    if (!loaded_ || pending_commit_.count == 0u) {
        pending_commit_.count = 0u;
        return true;
    }
    const DFlashCommitMeta m = pending_commit_;
    pending_commit_ = {};
    return commit(m.count, m.pos0, stream, err, m.branch_b_start, m.path_packed);
}

bool DFlash2Drafter::draft(int32_t anchor_tok,
                           int32_t pos,
                           const Qwen4Weights& target_w,
                           float* d_logits_buf,
                           void* stream,
                           int32_t* out_draft,
                           std::string& err,
                           float* out_probs,
                           DraftPosDist* out_dists,
                           float draft_temp,
                           float draft_top_p,
                           uint64_t draft_seed,
                           uint32_t target_top_k,
                           float rep_penalty,
                           const int32_t* pen_ids_dev,
                           const uint32_t* pen_counts_dev,
                           uint32_t n_pen,
                           float beta_low_h,
                           float beta_high_h,
                           float fixed_mult,
                           bool* out_gpu_stoch_used,
                           int32_t* out_pos0_alt_tok,
                           float* out_pos0_alt_prob,
                           float beta_low_h_p1,
                           float beta_high_h_p1,
                           const DraftTreeConfig* tree_cfg,
                           TreeSpecDesc* out_tree,
                           float* out_conf,
                           float* out_conf_exp,
                           float top_p_p0_high_h) {
    if (out_gpu_stoch_used) *out_gpu_stoch_used = false;
    if (out_pos0_alt_tok) *out_pos0_alt_tok = -1;
    if (out_pos0_alt_prob) *out_pos0_alt_prob = 0.0f;
    if (out_tree) *out_tree = TreeSpecDesc::make_linear(cfg_.block_size > 0u ? cfg_.block_size : 1u);
    if (!loaded_) {
        err = "dflash2: drafter not loaded";
        return false;
    }
    const uint32_t B = cfg_.block_size;
    const uint32_t D1 = B - 1u;
    const uint32_t H = cfg_.hidden_size;
    const uint32_t groups = H / cfg_.conv_group_size;
    const uint32_t conv_out = 4u * groups;

    // 1. Initialize persistent MASK rows 1..B-1 ONCE per model load, then upload ONLY anchor_tok (4 KB) + pos (4 B)!
    const uint16_t* emb_table = target_w.host_embed_tokens.data();
    std::memcpy(h_emb_, emb_table + static_cast<size_t>(anchor_tok) * H, H * sizeof(uint16_t));
    // Zero-copy inputs (EXTENSA_DF2_ZC): the graph's first kernel copies them from the mapped pinned block.
    const bool zc = (d_hpin_ != nullptr);
    if (mask_init_emb_key_ != static_cast<const void*>(emb_table)) {
        const uint16_t* mask_row = emb_table + static_cast<size_t>(cfg_.mask_token_id) * H;
        for (uint32_t t = 1; t < B; ++t) {
            std::memcpy(h_emb_ + static_cast<size_t>(t) * H, mask_row, H * sizeof(uint16_t));
        }
        if (!cuda_copy_h2d_async(d_emb_bf16_, h_emb_, static_cast<uint64_t>(B) * H * sizeof(uint16_t), stream, err))
            return false;
        mask_init_emb_key_ = static_cast<const void*>(emb_table);
    } else if (!zc) {
        if (!cuda_copy_h2d_async(d_emb_bf16_, h_emb_, static_cast<uint64_t>(H) * sizeof(uint16_t), stream, err))
            return false;
    }
    h_anchor_pos_[0] = pos;
    h_anchor_pos_[1] = anchor_tok;
    if (!zc && !cuda_copy_h2d_async(d_anchor_pos_, h_anchor_pos_, 2u * sizeof(int32_t), stream, err)) return false;

    const bool use_pruned = (draft_vocab_limit_ > 0u && draft_vocab_limit_ < target_w.lm_head.rows &&
                             target_w.lm_head.rows >= 248108u);
    const uint32_t eff_vocab = use_pruned ? draft_vocab_limit_ : target_w.lm_head.rows;

    if (use_pruned && supp_dirty_) {
        *h_supp_count_ = supp_count_;
        if (supp_count_ > 0u) {
            if (!cuda_copy_h2d_async(d_supp_ids_, h_supp_ids_, static_cast<uint64_t>(supp_count_) * sizeof(int32_t),
                                     stream, err)) {
                return false;
            }
        }
        if (!cuda_copy_h2d_async(d_supp_count_, h_supp_count_, sizeof(uint32_t), stream, err)) return false;
        supp_dirty_ = false;
    }

    const bool stochastic = (draft_temp > 0.0f && (out_dists != nullptr || out_gpu_stoch_used != nullptr));
    bool gpu_sel_active = use_gpu_selector_;
    static ::extensa::EnvOnce kEnv_cpu_selector{"EXTENSA_CPU_SELECTOR"};
    if (const char* env_cpu = kEnv_cpu_selector.get()) {
        if (std::atoi(env_cpu) != 0) gpu_sel_active = false;
    }
    const bool kcand32 = stoch_kcand32_enabled();
    const bool p0_kcand40 = stochastic && df2_p0_kcand40_enabled();
    const uint32_t k_cand = (stochastic && kcand32)
                                ? std::min<uint32_t>(std::max<uint32_t>(cfg_.selector_top_k, 32u), DraftPosDist::kMaxK)
                                : cfg_.selector_top_k;
    const uint32_t row0_k_cand =
        p0_kcand40 ? std::min<uint32_t>(std::max<uint32_t>(k_cand, 40u), DraftPosDist::kMaxK) : 0u;
    const uint32_t cand_stride = (row0_k_cand > k_cand) ? row0_k_cand : k_cand;
    const uint32_t eff_k_clamped = std::min<uint32_t>(
        std::max<uint32_t>(target_top_k > 0u ? target_top_k : k_cand, 1u), k_cand);
    const uint32_t eff_k_p0_clamped =
        p0_kcand40
            ? std::min<uint32_t>(std::max<uint32_t>(target_top_k > 0u ? target_top_k : row0_k_cand, eff_k_clamped),
                                 row0_k_cand)
            : eff_k_clamped;
    static ::extensa::EnvOnce kEnv_draft_t_mult{"EXTENSA_DRAFT_T_MULT"};
    const char* env_dtm = kEnv_draft_t_mult.get();
    static ::extensa::EnvOnce kEnv_draft_scale{"EXTENSA_DRAFT_SCALE"};
    const char* env_dsc = kEnv_draft_scale.get();
    const bool explicit_mult_override =
        (env_dtm != nullptr && env_dtm[0] != '\0') || (env_dsc != nullptr && env_dsc[0] != '\0');
    const bool slot_shaping_active = stochastic && df2_slot_shaping_enabled() && !explicit_mult_override;
    const bool online_bias_active = stochastic && online_spec_bias_enabled() && online_spec_alpha() > 0.0f;
    const float online_alpha = online_bias_active ? online_spec_alpha() : 0.0f;
    const bool tree_mode = (stochastic && gpu_sel_active);
    if (stochastic && gpu_sel_active) {
        DraftStochParams sp{};
        sp.seed = draft_seed;
        sp.base_pos = pos;
        sp.target_temp = draft_temp;
        sp.top_p = draft_top_p;
        sp.eff_k = eff_k_clamped;
        sp.eff_k_p0 = eff_k_p0_clamped;
        sp.rep_penalty = rep_penalty;
        sp.n_pen = (pen_ids_dev && pen_counts_dev) ? n_pen : 0u;
        sp.beta_low_h = beta_low_h;
        sp.beta_high_h = beta_high_h;
        sp.fixed_mult = fixed_mult;
        sp.beta_low_h_p1 = beta_low_h_p1;
        sp.beta_high_h_p1 = beta_high_h_p1;
        const bool any_tree_en = (tree_cfg != nullptr &&
                                  (tree_cfg->tree_enabled != 0u || tree_cfg->causal_6p2_enabled != 0u));
        sp.flags = (kcand32 ? 1u : 0u) |
                   (any_tree_en ? 2u : 0u) |
                   ((!causal_alpha_fix_enabled()) ? 4u : 0u) |
                   (p0_kcand40 ? 8u : 0u) |
                   (slot_shaping_active ? 16u : 0u) |
                   (online_bias_active ? 32u : 0u);
        sp.top_p_p0_high_h = top_p_p0_high_h;
        *h_stoch_params_ = sp;
        if (!zc && !cuda_copy_h2d_async(d_stoch_params_, h_stoch_params_, sizeof(DraftStochParams), stream, err))
            return false;

        DraftTreeConfig tc{};
        if (tree_cfg != nullptr) {
            tc = *tree_cfg;
        } else {
            tc.tree_enabled = 0u;
        }
        tc.online_spec_alpha = online_alpha;
        *h_tree_cfg_ = tc;
        if (!zc && !cuda_copy_h2d_async(d_tree_cfg_, h_tree_cfg_, sizeof(DraftTreeConfig), stream, err)) return false;
    }

    // Track C2: Fuse deferred commit (1..8 rows) directly into the draft() CUDA Graph!
    const bool fused_commit = (pending_commit_.count > 0u && pending_commit_.count <= 8u);
    if (fused_commit) {
        *h_commit_meta_ = pending_commit_;
        pending_commit_ = {};
        if (!zc && !cuda_copy_h2d_async(d_commit_meta_, h_commit_meta_, sizeof(DFlashCommitMeta), stream, err))
            return false;
    } else if (pending_commit_.count > 8u) {
        if (!flush_pending_commit(stream, err)) return false;
    }

    const void* g_pen_ids = (stochastic && gpu_sel_active) ? static_cast<const void*>(pen_ids_dev) : nullptr;
    const void* g_pen_cnt = (stochastic && gpu_sel_active) ? static_cast<const void*>(pen_counts_dev) : nullptr;
    const bool pdl_active = pdl_enabled();
    const bool reanchor_active = (!stochastic && gpu_sel_active && ReAnchorState::enabled());
    const bool df2_fast = df2_fast_enabled();
    const bool df2_hi4 = df2_hi4_lmhead_enabled();
    const bool use_specvocab =
        df2_specvocab_enabled() && ops::lmhead_cluster_enabled() && lmhead_cluster_idx_ != nullptr &&
        lmhead_cluster_idx_->valid() && lmhead_cluster_scratch_dev_ != nullptr &&
        target_w.lm_head.bf16_ref == nullptr && cand_stride <= 63u;
    last_alt_cont_len_ = 0u;

    void* graph_exec = nullptr;
    for (const auto& g : draft_graphs_) {
        if (g.lm_head == static_cast<const void*>(target_w.lm_head.blocks) &&
            g.eff_vocab == eff_vocab &&
            g.logits == static_cast<const void*>(d_logits_buf) &&
            g.stream == stream &&
            g.gpu_sel == gpu_sel_active &&
            g.stochastic == stochastic &&
            g.pdl_active == pdl_active &&
            g.reanchor == reanchor_active &&
            g.df2_fast == df2_fast &&
            g.df2_hi4 == df2_hi4 &&
            g.pen_ids == g_pen_ids &&
            g.pen_counts == g_pen_cnt &&
            g.k_cand == k_cand &&
            g.row0_k_cand == row0_k_cand &&
            g.fused_commit == fused_commit &&
            g.tree_mode == tree_mode &&
            g.specvocab == use_specvocab) {
            graph_exec = g.exec;
            break;
        }
    }

    if (!graph_exec) {
        // Ensure prior H2D finishes cleanly before stream capture
        if (!cuda_stream_sync(stream, err)) return false;
        if (!cuda_stream_begin_capture(stream, err)) return false;
        std::vector<std::pair<int, void*>> dk_marks;
        g_dk.building = g_dk.enabled() ? &dk_marks : nullptr;
        auto dk = [&](int id) { g_dk.mark(id, stream); };

        auto record_body = [&]() -> bool {
            const uint32_t KV = cfg_.num_key_value_heads * cfg_.head_dim;
            // EXTENSA_DF2_Q8_FUSE: the kernel that produces a GEMV input also writes its int8 quantization (same
            // bytes), and the sm_61 NVFP4 GEMV skips its own quantize launch. Only for the many-CTA producers
            // (dyn_conv2, attention merge): in the one-CTA-per-row norm kernels the store costs more than it saves.
            auto q8_target = [&](uint32_t rows, uint32_t cols, uint8_t*& q8, float*& sc) {
                q8 = nullptr;
                sc = nullptr;
                if (!df2_q8_fuse_enabled() || !nvfp4_all_active_) return;
                std::string q8_err;
                if (!ops::sm61_q8_prequant_target(rows, cols, q8, sc, q8_err)) {
                    q8 = nullptr;
                    sc = nullptr;
                }
            };
            auto q8_mark = [&](const uint8_t* q8, const float* x, uint32_t rows, uint32_t cols) {
                if (q8 != nullptr) ops::sm61_q8_prequant_mark(x, rows, cols);
            };
            uint8_t* q8p = nullptr;
            float* q8s = nullptr;
            dk(1);
            if (zc) {
                // Same bytes as the copy-engine path: anchor embedding row, pos/anchor, commit meta, stoch params.
                auto dev_of = [&](const void* h) {
                    return static_cast<const void*>(d_hpin_ + (static_cast<const uint8_t*>(h) -
                                                               static_cast<const uint8_t*>(h_pinned_)));
                };
                auto n16 = [](uint64_t bytes) { return static_cast<uint32_t>((bytes + 15u) >> 4); };
                dflash2_kernels::CopySegs16 in{};
                auto add = [&](void* dst, const void* h, uint64_t bytes) {
                    in.dst[in.n] = dst;
                    in.src[in.n] = dev_of(h);
                    in.n16[in.n] = n16(bytes);
                    ++in.n;
                };
                add(d_emb_bf16_, h_emb_, static_cast<uint64_t>(H) * sizeof(uint16_t));
                add(d_anchor_pos_, h_anchor_pos_, 2u * sizeof(int32_t));
                if (fused_commit) add(d_commit_meta_, h_commit_meta_, sizeof(DFlashCommitMeta));
                if (stochastic && gpu_sel_active) {
                    add(d_stoch_params_, h_stoch_params_, sizeof(DraftStochParams));
                    add(d_tree_cfg_, h_tree_cfg_, sizeof(DraftTreeConfig));
                }
                if (!dflash2_kernels::copy_segs16_kernel(in, stream, err)) return false;
            }
            if (fused_commit) {
                constexpr uint32_t kCommitBatch = 8u;
                const uint32_t row_floats = static_cast<uint32_t>(cfg_.target_layer_ids.size()) * H;
                float* compacted_taps = d_taps_ + static_cast<size_t>(16u) * row_floats;
                if (!dflash2_kernels::compact_taps_by_meta(d_taps_, compacted_taps, d_commit_meta_,
                                                           kCommitBatch, row_floats, stream, err)) {
                    return false;
                }
                dk(2);
                if (nvfp4_all_active_) {
                    if (!ops::gemv_nvfp4_batch(fc_fp4_, compacted_taps, d_ctx_raw_, kCommitBatch, stream, err)) {
                        return false;
                    }
                } else {
                    if (!ops::gemv_q6_batch(fc_, compacted_taps, d_ctx_raw_, kCommitBatch, stream, err)) return false;
                }
                dk(3);
                if (!dflash2_kernels::rmsnorm_rows(d_ctx_raw_, hidden_norm_, d_ctx_, kCommitBatch, H,
                                                   cfg_.rms_norm_eps, stream, err)) {
                    return false;
                }
                dk(4);
                // All layers' K+V projections of the same d_ctx_ rows in one launch (NVFP4, <= 6 layers).
                const bool kv_all = nvfp4_all_active_ && d_kvb_commit_ != nullptr && cfg_.num_hidden_layers <= 6u;
                if (kv_all) {
                    const ops::Nvfp4Matrix* ws[6]{};
                    float* ys[6]{};
                    for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
                        ws[l] = &layers_[l].kv_fp4;
                        ys[l] = d_kvb_commit_ + static_cast<size_t>(l) * kCommitBatch * 2u * KV;
                    }
                    if (!ops::gemv_nvfp4_multi_batch(ws, ys, cfg_.num_hidden_layers, d_ctx_, kCommitBatch, stream, err))
                        return false;
                }
                for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
                    const auto& L = layers_[l];
                    float* kvb = kv_all ? d_kvb_commit_ + static_cast<size_t>(l) * kCommitBatch * 2u * KV : d_kvb_;
                    if (!kv_all && nvfp4_all_active_) {
                        if (!ops::gemv_nvfp4_batch(L.kv_fp4, d_ctx_, d_kvb_, kCommitBatch, stream, err)) return false;
                    } else if (!kv_all) {
                        if (!ops::gemv_q6_batch(L.kv, d_ctx_, d_kvb_, kCommitBatch, stream, err)) return false;
                    }
                    dk(10 + 2 * static_cast<int>(l));
                    if (!dflash2_kernels::qk_rope_ring_write(nullptr, kvb, kvb + KV, nullptr, L.k_norm, nullptr,
                                                             d_ring_k_[l], d_ring_v_[l], kCommitBatch, 0, ring_cap_,
                                                             0u, cfg_.num_key_value_heads, cfg_.head_dim,
                                                             cfg_.rms_norm_eps, cfg_.rope_theta, stream, err,
                                                             &d_commit_meta_->pos0, 2u * KV,
                                                             d_ring_k_sc_[l], d_ring_v_sc_[l], &d_commit_meta_->count)) {
                        return false;
                    }
                    dk(11 + 2 * static_cast<int>(l));
                }
            }
            // Fused BF16->FP32 unpack + Layer 0 input RMSNorm (saves 1 launch + d_x_ round-trip!)
            if (!dflash2_kernels::bf16_to_f32_rmsnorm(d_emb_bf16_, layers_[0].input_ln, d_x_, d_xn_,
                                                      B, H, cfg_.rms_norm_eps, stream, err)) {
                return false;
            }
            dk(20);

            // 2. Run 5 DFlash2 layers (fused L.kv, fused dyn_conv2_add_rmsnorm, multi-split SWA, PDL!)
            const uint32_t swa_scratch_floats = static_cast<uint32_t>(
                std::min<uint64_t>(static_cast<uint64_t>(D1) * target_w.lm_head.rows, 0xFFFFFFFFull));
            for (uint32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
                const auto& L = layers_[l];
                const int lb = 100 + 20 * static_cast<int>(l);

                if (nvfp4_all_active_) {
                    if (!ops::gemv_nvfp4_batch(L.conv_a_fp4, d_xn_, d_dyn_, B, stream, err)) return false;
                } else {
                    if (!ops::gemv_q6_batch(L.conv_a, d_xn_, d_dyn_, B, stream, err)) return false;
                }
                dk(lb + 0);
                q8_target(B, H, q8p, q8s);
                if (!dflash2_kernels::dyn_conv2(d_xn_, d_dyn_, conv_out, L.base_a, d_bh_, B, H, cfg_.conv_group_size, stream, err,
                                                q8p, q8s))
                    return false;
                q8_mark(q8p, d_bh_, B, H);
                dk(lb + 1);

                if (nvfp4_all_active_) {
                    // q and K+V of the same d_bh_ rows: one quantization of d_bh_ and one launch.
                    const ops::Nvfp4Matrix* ws[2] = {&L.q, &L.kv_fp4};
                    float* ys[2] = {d_q_, d_kvb_};
                    if (!ops::gemv_nvfp4_multi_batch(ws, ys, 2u, d_bh_, B, stream, err)) return false;
                    dk(lb + 2);
                } else {
                    if (!ops::gemv_nvfp4_batch(L.q, d_bh_, d_q_, B, stream, err)) return false;
                    dk(lb + 2);
                    if (!ops::gemv_q6_batch(L.kv, d_bh_, d_kvb_, B, stream, err)) return false;
                }
                dk(lb + 3);
                if (!dflash2_kernels::qk_rope_ring_write(d_q_, d_kvb_, d_kvb_ + KV, L.q_norm, L.k_norm, d_qo_,
                                                         d_ring_k_[l], d_ring_v_[l], B, 0, ring_cap_,
                                                         cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.head_dim,
                                                         cfg_.rms_norm_eps, cfg_.rope_theta, stream, err,
                                                         d_anchor_pos_, 2u * KV, d_ring_k_sc_[l], d_ring_v_sc_[l])) {
                    return false;
                }
                dk(lb + 4);
                const uint32_t ao_cols = cfg_.num_attention_heads * cfg_.head_dim;
                q8_target(B, ao_cols, q8p, q8s);
                if (cfg_.head_dim != 128u) q8p = nullptr, q8s = nullptr;
                if (!dflash2_kernels::sliding_window_gqa(d_qo_, d_ring_k_[l], d_ring_v_[l], d_ao_,
                                                         B, 0, cfg_.sliding_window, ring_cap_, cfg_.is_causal,
                                                         cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.head_dim,
                                                         stream, err, d_anchor_pos_, d_logits_buf, swa_scratch_floats,
                                                         d_ring_k_sc_[l], d_ring_v_sc_[l], q8p, q8s)) {
                    return false;
                }
                q8_mark(q8p, d_ao_, B, ao_cols);
                dk(lb + 5);
                if (!ops::gemv_nvfp4_batch(L.o, d_ao_, d_tmp_, B, stream, err)) return false;
                dk(lb + 6);
                if (!dflash2_kernels::dyn_conv2_add_rmsnorm(d_tmp_, d_dyn_ + 2u * groups, conv_out, L.base_a + 2u * H,
                                                            d_x_, L.post_ln, d_xn_, B, H, cfg_.conv_group_size,
                                                            cfg_.rms_norm_eps, 0u, stream, err)) {
                    return false;
                }
                dk(lb + 7);

                if (nvfp4_all_active_) {
                    if (!ops::gemv_nvfp4_batch(L.conv_f_fp4, d_xn_, d_dyn_, B, stream, err)) return false;
                } else {
                    if (!ops::gemv_q6_batch(L.conv_f, d_xn_, d_dyn_, B, stream, err)) return false;
                }
                dk(lb + 8);
                q8_target(B, H, q8p, q8s);
                if (!dflash2_kernels::dyn_conv2(d_xn_, d_dyn_, conv_out, L.base_f, d_bh_, B, H, cfg_.conv_group_size, stream, err,
                                                q8p, q8s))
                    return false;
                q8_mark(q8p, d_bh_, B, H);
                dk(lb + 9);
                if (!ops::gemv_nvfp4_gate_up_swiglu_batch(L.gate, L.up, d_bh_, d_mlp_h_, B, stream, err)) return false;
                dk(lb + 10);
                if (!ops::gemv_nvfp4_batch(L.down, d_mlp_h_, d_tmp_, B, stream, err)) return false;
                dk(lb + 11);
                const bool is_last = (l + 1u == cfg_.num_hidden_layers);
                const float* next_ln = is_last ? norm_ : layers_[l + 1u].input_ln;
                const uint32_t out_row_start = is_last ? 1u : 0u;
                if (!dflash2_kernels::dyn_conv2_add_rmsnorm(d_tmp_, d_dyn_ + 2u * groups, conv_out, L.base_f + 2u * H,
                                                            d_x_, next_ln, d_xn_, B, H, cfg_.conv_group_size,
                                                            cfg_.rms_norm_eps, out_row_start, stream, err)) {
                    return false;
                }
                dk(lb + 12);
            }

            // 3. Score rows 1..7 through SpecVocab (opt-in EXTENSA_DF2_SPECVOCAB=1), or pruned Q6_32
            //    lm_head + dynamic 1024-token supplement!
            //    Note: d_xn_ ALREADY holds RMSNorm(d_x_[1..B-1]) * norm_ from final layer's fused dyn_conv2_add_rmsnorm!
            if (use_specvocab) {
                if (!ops::gemv_q6_draft_specvocab_topk_batch(target_w.lm_head, *lmhead_cluster_idx_, d_xn_, D1,
                                                             cand_stride, lmhead_cluster_scratch_dev_,
                                                             d_cand_ids_, d_cand_lp_, stream, err, /*keep_ratio=*/0.15f)) {
                    return false;
                }
                if (!dflash2_kernels::topk_vals_to_logprobs(d_cand_lp_, stochastic ? d_cand_lse_ : nullptr,
                                                            D1, cand_stride, stream, err)) {
                    return false;
                }
            } else if (use_pruned) {
                if (df2_hi4) {
                    if (!dflash2_kernels::draft_lmhead_hi4_batch(target_w.lm_head, d_xn_, d_logits_buf, eff_vocab, D1,
                                                                 stream, err)) {
                        return false;
                    }
                } else {
                    ops::Q6Matrix lm_lo = target_w.lm_head;
                    lm_lo.rows = eff_vocab;
                    if (!ops::gemv_q6_batch(lm_lo, d_xn_, d_logits_buf, D1, stream, err)) return false;
                }
                dk(200);
                if (!ops::gemv_q6_gather_batch(target_w.lm_head, d_supp_ids_, d_supp_count_, kMaxSuppTokens,
                                               d_xn_, d_sp_logits_, D1, stream, err)) {
                    return false;
                }
                dk(201);
                if (!dflash2_kernels::topk_logprobs(d_logits_buf, D1, eff_vocab, k_cand,
                                                    d_topk_scratch_, d_cand_ids_, d_cand_lp_, stream, err,
                                                    d_sp_logits_, 0u, kMaxSuppTokens,
                                                    d_supp_ids_, d_supp_count_, cfg_.vocab_size,
                                                    stochastic ? d_cand_lse_ : nullptr,
                                                    row0_k_cand)) {
                    return false;
                }
            } else {
                if (df2_hi4) {
                    if (!dflash2_kernels::draft_lmhead_hi4_batch(target_w.lm_head, d_xn_, d_logits_buf, cfg_.vocab_size,
                                                                 D1, stream, err)) {
                        return false;
                    }
                } else {
                    if (!ops::gemv_q6_batch(target_w.lm_head, d_xn_, d_logits_buf, D1, stream, err)) return false;
                }
                dk(200);
                if (!dflash2_kernels::topk_logprobs(d_logits_buf, D1, cfg_.vocab_size, k_cand,
                                                    d_topk_scratch_, d_cand_ids_, d_cand_lp_, stream, err,
                                                    nullptr, 0u, 0u, nullptr, nullptr, 0u,
                                                    stochastic ? d_cand_lse_ : nullptr,
                                                    row0_k_cand)) {
                    return false;
                }
            }
            dk(202);
            if (nvfp4_all_active_) {
                if (!ops::gemv_nvfp4_batch(sel_h_fp4_, d_xn_, d_sel_h_out_, D1, stream, err)) return false;
            } else {
                if (!ops::gemv_q6_batch(sel_h_, d_xn_, d_sel_h_out_, D1, stream, err)) return false;
            }
            dk(203);

            // 4. GPU Lazy Rank-256 Selector (reads 60.9 KB over PCIe, D2Hs only 128 B!) or CPU fallback
            if (gpu_sel_active) {
                if (stochastic) {
                    if (!dflash2_kernels::lazy_sample_candidate_path(
                            d_cand_ids_, d_cand_lp_, d_cand_lse_, d_sel_h_out_,
                            static_cast<const uint16_t*>(d_pred_cb_mapped_),
                            static_cast<const uint16_t*>(d_succ_cb_mapped_),
                            d_anchor_pos_ + 1, d_stoch_params_, pen_ids_dev, pen_counts_dev,
                            D1, cand_stride, cfg_.selector_rank, cfg_.vocab_size,
                            d_out_draft_, d_out_probs_, d_draft_dists_, stream, err,
                            d_tree_cfg_, d_out_tree_, d_out_conf_, d_out_conf_exp_,
                            d_online_bias_)) {
                        return false;
                    }
                    dk(204);
                    if (!zc && !cuda_copy_d2h_async(h_out_tree_, d_out_tree_, sizeof(TreeSpecDesc), stream, err))
                        return false;
                    dk(205);
                } else {
                    if (!dflash2_kernels::lazy_select_candidate_path(
                            d_cand_ids_, d_cand_lp_, d_sel_h_out_,
                            static_cast<const uint16_t*>(d_pred_cb_mapped_),
                            static_cast<const uint16_t*>(d_succ_cb_mapped_),
                            d_anchor_pos_ + 1, D1, cfg_.selector_top_k, cfg_.selector_rank, cfg_.vocab_size,
                            d_out_draft_, d_out_probs_, stream, err,
                            reanchor_active ? 2u : 0u, d_out_conf_, d_out_conf_exp_)) {
                        return false;
                    }
                    dk(204);
                }
                if (zc) {
                    // Results straight into the mapped pinned block (read by the host after the stream sync below).
                    static_assert(sizeof(TreeSpecDesc) <= 256u, "h_out_tree_ slot is 256 bytes");
                    dflash2_kernels::CopySegs16 out{};
                    out.src[0] = d_out_draft_;
                    out.dst[0] = d_hpin_ + (reinterpret_cast<const uint8_t*>(h_out_draft_) -
                                            static_cast<const uint8_t*>(h_pinned_));
                    out.n16[0] = (64u * sizeof(uint32_t)) / 16u;
                    out.n = 1u;
                    if (stochastic) {
                        out.src[1] = d_out_tree_;
                        out.dst[1] = d_hpin_ + (reinterpret_cast<const uint8_t*>(h_out_tree_) -
                                                static_cast<const uint8_t*>(h_pinned_));
                        out.n16[1] = static_cast<uint32_t>((sizeof(TreeSpecDesc) + 15u) / 16u);
                        out.n = 2u;
                    }
                    if (!dflash2_kernels::copy_segs16_kernel(out, stream, err)) return false;
                } else if (!cuda_copy_d2h_async(h_out_draft_, d_out_draft_, 64u * sizeof(uint32_t), stream, err)) {
                    return false;
                }
                dk(206);
            } else {
                const uint64_t cand_n = static_cast<uint64_t>(D1) * cand_stride;
                if (!cuda_copy_d2h_async(h_cand_ids_, d_cand_ids_, cand_n * sizeof(int32_t), stream, err)) return false;
                if (!cuda_copy_d2h_async(h_cand_lp_, d_cand_lp_, cand_n * sizeof(float), stream, err)) return false;
                if (stochastic) {
                    if (!cuda_copy_d2h_async(h_cand_lse_, d_cand_lse_, static_cast<uint64_t>(D1) * sizeof(float), stream, err))
                        return false;
                }
                if (!cuda_copy_d2h_async(h_sel_h_, d_sel_h_out_, static_cast<uint64_t>(D1) * cfg_.selector_rank * sizeof(float),
                                         stream, err)) {
                    return false;
                }
            }
            return true;
        };

        const bool ok = record_body();
        g_dk.building = nullptr;
        void* exec = nullptr;
        std::string end_err;
        const bool end_ok = cuda_stream_end_capture_instantiate(stream, exec, end_err);
        if (!ok) {
            if (exec) cuda_graph_exec_destroy(exec);
            return false;
        }
        if (!end_ok) {
            err = end_err;
            return false;
        }
        if (draft_graphs_.size() >= 12u) {
            if (draft_graphs_.front().exec) cuda_graph_exec_destroy(draft_graphs_.front().exec);
            draft_graphs_.erase(draft_graphs_.begin());
        }
        DraftGraphEntry entry;
        entry.exec = exec;
        entry.lm_head = static_cast<const void*>(target_w.lm_head.blocks);
        entry.eff_vocab = eff_vocab;
        entry.logits = static_cast<const void*>(d_logits_buf);
        entry.stream = stream;
        entry.gpu_sel = gpu_sel_active;
        entry.stochastic = stochastic;
        entry.pdl_active = pdl_active;
        entry.reanchor = reanchor_active;
        entry.df2_fast = df2_fast;
        entry.df2_hi4 = df2_hi4;
        entry.pen_ids = g_pen_ids;
        entry.pen_counts = g_pen_cnt;
        entry.k_cand = k_cand;
        entry.row0_k_cand = row0_k_cand;
        entry.fused_commit = fused_commit;
        entry.tree_mode = tree_mode;
        entry.specvocab = use_specvocab;
        draft_graphs_.push_back(entry);
        if (g_dk.enabled()) g_dk.per_exec.emplace_back(exec, std::move(dk_marks));
        graph_exec = exec;
    }

    round_trace_xmark(6);
    if (!cuda_graph_launch(graph_exec, stream, err)) return false;
    round_trace_xmark(7);
    if (g_dk.enabled()) {
        for (const auto& pe : g_dk.per_exec) {
            if (pe.first == graph_exec) g_dk.last = &pe.second;
        }
    }
    if (wait_hook_fn_ != nullptr) {
        // Wait for the draft graph itself, not for what the hook queues on the stream after it (the expert-map
        // upload): that work runs while the host prepares the verify, ahead of the verify kernels as before.
        if (ev_graph_done_ == nullptr && !cuda_event_create_disable_timing(ev_graph_done_, err)) return false;
        if (!cuda_event_record(ev_graph_done_, stream, err)) return false;
        wait_hook_fn_(wait_hook_ctx_);
        round_trace_xmark(19);
        if (!cuda_event_sync(ev_graph_done_, err)) return false;
    } else if (!cuda_stream_sync(stream, err)) {
        return false;
    }
    round_trace_xmark(8);
    if (ops::debug_exact_check_enabled()) {
        static uint32_t n_chk = 0u;
        if ((++n_chk & 63u) == 0u) {
            unsigned long long words = 0ull, diffs = 0ull;
            if (ops::debug_cmp_report(words, diffs)) {
                std::fprintf(stderr, "[extensa] exact-check: %llu words compared, %llu differ (%u drafts)\n", words,
                             diffs, n_chk);
            }
        }
    }

    if (gpu_sel_active) {
        std::memcpy(out_draft, h_out_draft_, static_cast<size_t>(D1) * sizeof(int32_t));
        if (out_probs) std::memcpy(out_probs, h_out_probs_, static_cast<size_t>(D1) * sizeof(float));
        if (out_conf) std::memcpy(out_conf, h_out_conf_, static_cast<size_t>(D1) * sizeof(float));
        if (out_conf_exp) std::memcpy(out_conf_exp, h_out_conf_exp_, static_cast<size_t>(D1) * sizeof(float));
        if (out_pos0_alt_tok) *out_pos0_alt_tok = h_out_draft_[D1];
        if (out_pos0_alt_prob) *out_pos0_alt_prob = h_out_probs_[D1];
        if (stochastic && out_tree != nullptr) *out_tree = *h_out_tree_;
        if (reanchor_active && D1 >= 3u && h_out_draft_[D1] >= 0 && D1 + 3u <= 16u) {
            last_alt_cont_[0] = h_out_draft_[D1 + 1u];
            last_alt_cont_[1] = h_out_draft_[D1 + 2u];
            last_alt_cont_probs_[0] = h_out_probs_[D1 + 1u];
            last_alt_cont_probs_[1] = h_out_probs_[D1 + 2u];
            last_alt_cont_len_ = (last_alt_cont_[0] >= 0) ? ((last_alt_cont_[1] >= 0) ? 2u : 1u) : 0u;
        }
        if (stochastic && out_gpu_stoch_used) *out_gpu_stoch_used = true;
    } else {
        const uint16_t* pred_ptr = h_pred_cb_mapped_
            ? static_cast<const uint16_t*>(h_pred_cb_mapped_)
            : host_pred_cb_.data();
        const uint16_t* succ_ptr = h_succ_cb_mapped_
            ? static_cast<const uint16_t*>(h_succ_cb_mapped_)
            : host_succ_cb_.data();
        if (stochastic) {
            dflash2_sample_candidate_path_cpu(h_cand_ids_, h_cand_lp_, h_cand_lse_, h_sel_h_,
                                              pred_ptr, succ_ptr,
                                              anchor_tok, pos, D1, cand_stride, eff_k_clamped, cfg_.selector_rank,
                                              draft_temp, draft_top_p, draft_seed,
                                              beta_low_h, beta_high_h, fixed_mult,
                                              beta_low_h_p1, beta_high_h_p1, kcand32,
                                              out_draft, out_probs, out_dists, out_conf, out_conf_exp,
                                              top_p_p0_high_h, eff_k_p0_clamped, p0_kcand40, slot_shaping_active,
                                              online_bias_active ? online_bias_host() : nullptr, online_alpha);
        } else {
            dflash2_select_candidate_path_cpu(h_cand_ids_, h_cand_lp_, h_sel_h_,
                                              pred_ptr, succ_ptr,
                                              anchor_tok, D1, cfg_.selector_top_k, cfg_.selector_rank,
                                              out_draft, out_probs, out_conf, out_conf_exp);
        }
    }
    return true;
}

bool DFlash2Drafter::save_ring_checkpoint(std::vector<uint8_t>& out_bytes, void* stream, std::string& err) const {
    if (!loaded_) {
        out_bytes.clear();
        return true;
    }
    out_bytes.resize(ring_total_bytes_);
    if (!cuda_copy_d2h_async(out_bytes.data(), d_ring_base_, ring_total_bytes_, stream, err)) return false;
    return cuda_stream_sync(stream, err);
}

bool DFlash2Drafter::restore_ring_checkpoint(const std::vector<uint8_t>& bytes, void* stream, std::string& err) {
    if (!loaded_) return true;
    if (bytes.size() != ring_total_bytes_) {
        err = "dflash2: ring checkpoint size mismatch";
        return false;
    }
    if (!cuda_copy_h2d_async(d_ring_base_, bytes.data(), ring_total_bytes_, stream, err)) return false;
    return cuda_stream_sync(stream, err);
}

}  // namespace extensa::models::qwen4_moe
