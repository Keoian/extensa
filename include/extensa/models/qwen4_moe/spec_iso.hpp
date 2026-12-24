#pragma once

// Isotonic acceptance tables for the DFlash2 verify window (EXTENSA_SPEC_ISO, default on for greedy rounds only) and the verify-round
// trace they are fitted from (EXTENSA_SPEC_TRACE=<path>).
//
// The tables map a per-slot confidence feature to the probability that the target accepts that draft slot, given
// that every earlier slot was accepted. They are piecewise-linear on a fixed 24-point grid and monotone
// non-decreasing, fitted by tools/spec_iso/fit_spec_iso.py on traced rounds that verified the full block
// (EXTENSA_SPEC_TRACE_FULLV=1), so slots the default rule would have cut still carry labels.
//
// Features (all already on the host after draft()):
//   pre  (slot k, before its token is drawn): greedy: top-1 probability (draft_probs[k]);
//                                             sampled: conf_exp[k] = sum_x q_k(x)^2.
//   post (slot i, after its token is drawn):  sampled only: conf[i] = q_i(x_i), the drawn token's probability.
//
// Exactness: in sampled rounds the decision to verify slot k reads post features of slots < k, the pre feature of
// slot k and state from earlier rounds only. It never reads slot k's drawn token or anything that depends on it
// (slot k+1's distribution does, through the drafter's previous-token selector), so the speculative-sampling output
// distribution stays exact under token-level and block verification. Greedy rounds are exact whatever the window,
// so the greedy path may look at every slot.

#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>

namespace extensa::models::qwen4_moe {

struct SpecCostModel;

inline constexpr uint32_t kSpecIsoPoints = 24u;
inline constexpr uint32_t kSpecIsoPosBuckets = 4u;  // slot 0, 1, 2, >= 3
inline constexpr uint32_t kSpecIsoModes = 3u;

enum class SpecIsoMode : uint32_t {
    kGreedy = 0u,       // T == 0
    kSampledMid = 1u,   // 0 < T <= 0.9
    kSampledHigh = 2u,  // T > 0.9
};

struct SpecIsoModeTables {
    float pre[kSpecIsoPosBuckets][kSpecIsoPoints];
    float post[kSpecIsoPosBuckets][kSpecIsoPoints];
};

extern const float kSpecIsoX[kSpecIsoPoints];
extern const SpecIsoModeTables kSpecIsoTables[kSpecIsoModes];

// Piecewise-linear lookup on kSpecIsoX (clamped at both ends).
float spec_iso_lookup(const float* table, float x);
inline uint32_t spec_iso_bucket(uint32_t slot) { return slot < kSpecIsoPosBuckets ? slot : kSpecIsoPosBuckets - 1u; }
float spec_iso_pre(SpecIsoMode mode, uint32_t slot, float feat);
float spec_iso_post(SpecIsoMode mode, uint32_t slot, float feat);

// EXTENSA_SPEC_ISO: unset = greedy only (default); 0 = off; 1 / all = every mode; else a comma list of greedy, mid, high.
uint32_t spec_iso_mode_mask_from_env(const char* raw);
uint32_t spec_iso_mode_mask();  // cached getenv
// Which table set a round uses, or false when the rule is off for it.
bool spec_iso_mode_for(bool stochastic_draft, float temperature, uint32_t mask, SpecIsoMode& out);

// Verify window W (anchor + W-1 drafts) from the isotonic estimates and the cost model's online linear step time.
//   greedy: maximise E[tokens(W)] / step_ms_linear(W) over W using every slot's pre feature.
//   sampled: causal stopping rule; slot k is added only if some window through k beats stopping before k, with
//            slots < k at their post estimates, slot k at its pre estimate and later slots at the live sigma[].
// pre_feat / post_feat hold max_V - 1 slots. out_q (optional) receives the per-slot pre estimates.
uint32_t spec_iso_choose_window(const SpecCostModel& cm,
                                SpecIsoMode mode,
                                const float* pre_feat,
                                const float* post_feat,
                                uint32_t max_V,
                                uint32_t min_V,
                                float* out_q = nullptr);

// ---- EXTENSA_SPEC_ACC (greedy rounds) ----
// Per-slot acceptance predictor for the greedy verify window: logistic regression on decision-time features only
// (draft prob, ISO estimate, drafter conf / conf_exp, slot, live sigma[] vs draft_p_ema[], SAM copy match lengths),
// fitted on 6,669 FULLV-traced greedy rounds (request-level CV; reports/ACCEPT.md). No position term: full-window
// traces at 16K..max (reports/ACCEPT2.md) put its weight at ~0 once the drafter features are in. The window is
// then chosen as in the greedy ISO rule: argmax E[tokens(W)] / step_ms_linear(W). Greedy verification is exact for
// any W, so this changes speed only. Default on; EXTENSA_SPEC_ACC=0 falls back to the ISO tables.
inline constexpr uint32_t kSpecAccFeatures = 20u;
extern const float kSpecAccCoef[kSpecAccFeatures];
bool spec_acc_enabled_from_env(const char* raw);  // unset / empty = on (default); "0" / "off" / "false" = off
bool spec_acc_enabled();                          // cached getenv("EXTENSA_SPEC_ACC")
// EXTENSA_SPEC_ACC_AB=1 (diagnostic, live A/B in one server): ACC on for requests whose sampling seed is odd, off for
// even seeds, whatever EXTENSA_SPEC_ACC says. Unset = EXTENSA_SPEC_ACC decides.
bool spec_acc_for_request(uint64_t seed);
// P(slot k accepted | slots < k accepted). ml_prev = SAM match length before slot k's token (ml_anchor for k = 0).
float spec_acc_slot_prob(const SpecCostModel& cm, uint32_t k, float dp, float conf, float conf_exp, uint32_t ml_prev,
                         uint32_t ml_k);
// dp / conf / conf_exp / ml hold max_V - 1 slots. out_p (optional) receives the per-slot estimates.
uint32_t spec_acc_choose_window(const SpecCostModel& cm,
                                const float* dp,
                                const float* conf,
                                const float* conf_exp,
                                uint32_t ml_anchor,
                                const uint32_t* ml,
                                uint32_t max_V,
                                uint32_t min_V,
                                float* out_p = nullptr);

// ---- EXTENSA_SPEC_TRACE ----
inline constexpr uint32_t kSpecTraceSlots = 7u;

struct SpecTraceRound {
    float temperature{0.0f};
    float top_p{1.0f};
    int32_t pos{0};
    uint32_t stochastic{0u};
    uint32_t ngram{0u};       // SAM / suffix-cache / grammar-forced round (no DFlash2 draft)
    uint32_t tree{0u};        // verify used a tree / Branch B
    uint32_t v_rule{0u};      // window the active rule chose (before EXTENSA_SPEC_TRACE_FULLV)
    uint32_t v_a{0u};         // verified linear chain incl. anchor
    uint32_t v_b{0u};
    uint32_t n_draft{0u};     // drafts verified on the linear chain
    uint32_t matched{0u};
    uint32_t win_branch{0u};
    uint32_t eos{0u};
    float verify_ms{0.0f};
    float cpu_ms{0.0f};
    float draft_ms{0.0f};
    float cm_draft_ms{0.0f};  // SpecCostModel state before this round: draft_overhead_ms, verify_fixed_ms,
    float cm_fixed_ms{0.0f};  // verify_var_unit_ms
    float cm_var_ms{0.0f};
    float dp[kSpecTraceSlots]{};     // draft_probs
    float conf[kSpecTraceSlots]{};   // drawn token probability
    float cexp[kSpecTraceSlots]{};   // sum q^2
    float calq[kSpecTraceSlots]{};   // SpecCostModel::calibrated_slot_prob before this round
    float ratio[kSpecTraceSlots]{};  // min(1, p/q) from the verify kernel, -1 when absent
    int32_t tok[kSpecTraceSlots]{};  // drafted token ids
    uint32_t ml_anchor{0u};          // longest suffix of history + anchor that occurs earlier in the history (SAM)
    uint32_t ml[kSpecTraceSlots]{};  // same, after appending drafts 0..j
    float top1[kSpecTraceSlots]{};   // sampled: max prob of slot j's sampling distribution (else -1)
    float ent[kSpecTraceSlots]{};    // sampled: entropy of slot j's distribution (else -1)
};

class SpecTrace {
public:
    static SpecTrace& get();
    bool on() const { return file_ != nullptr; }
    bool full_v() const { return full_v_; }
    void write(const SpecTraceRound& r);

private:
    SpecTrace();
    ~SpecTrace();
    std::FILE* file_{nullptr};
    bool full_v_{false};
    std::mutex mu_;
};

}  // namespace extensa::models::qwen4_moe
