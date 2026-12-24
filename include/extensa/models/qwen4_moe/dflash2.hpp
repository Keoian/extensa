#pragma once

#include "extensa/core/memory.hpp"
#include "extensa/models/qwen4_moe/spec_tree.hpp"
#include "extensa/models/qwen4_moe/weights.hpp"
#include "extensa/ops/fp8_pack.hpp"
#include "extensa/ops/gemv.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace extensa::tokenizer {
class TiktokenTokenizer;
}  // namespace extensa::tokenizer

namespace extensa::models::qwen4_moe {

struct DFlash2Config {
    uint32_t num_hidden_layers{5};
    uint32_t hidden_size{2048};
    uint32_t intermediate_size{6144};
    uint32_t vocab_size{248320};
    uint32_t num_attention_heads{16};
    uint32_t num_key_value_heads{2};
    uint32_t head_dim{128};
    uint32_t sliding_window{2048};
    bool is_causal{true};
    float rms_norm_eps{1e-6f};
    double rope_theta{1e7};

    uint32_t block_size{8};
    int32_t mask_token_id{248077};
    uint32_t conv_kernel_size{2};
    uint32_t conv_group_size{16};
    uint32_t selector_rank{256};
    uint32_t selector_top_k{16};
    std::vector<uint32_t> target_layer_ids;
};

struct DFlash2LayerWeights {
    ops::Nvfp4Matrix q;      // Four-over-Six NVFP4 [2048, 2048]
    ops::Q6Matrix kv;        // Fused Q6_32 K+V [512, 2048] (when EXTENSA_DF2_NVFP4_ALL=0)
    ops::Nvfp4Matrix kv_fp4; // Fused NVFP4 (4/6) K+V [512, 2048] (when EXTENSA_DF2_NVFP4_ALL=1)
    ops::Nvfp4Matrix o;      // Four-over-Six NVFP4 [2048, 2048]
    ops::Nvfp4Matrix gate;   // Four-over-Six NVFP4 [6144, 2048]
    ops::Nvfp4Matrix up;     // Four-over-Six NVFP4 [6144, 2048]
    ops::Nvfp4Matrix down;   // Four-over-Six NVFP4 [2048, 6144]
    ops::Q6Matrix conv_a;    // Q6_32 [4 * groups, hidden]
    ops::Nvfp4Matrix conv_a_fp4;
    ops::Q6Matrix conv_f;    // Q6_32 [4 * groups, hidden]
    ops::Nvfp4Matrix conv_f_fp4;
    float* input_ln{nullptr};
    float* post_ln{nullptr};
    float* q_norm{nullptr};
    float* k_norm{nullptr};
    float* base_a{nullptr};  // [4, hidden]
    float* base_f{nullptr};  // [4, hidden]
};

// DFlash2 block-diffusion speculative drafter (RadixArk/Qwen4-35B-A3B-Dflash2).
// Optimized for 8 GB VRAM:
//   - Linear projections quantized to FP8-E4M3 (~258 MiB VRAM)
//   - 5-layer sliding-window BF16 KV ring (~10.3 MiB VRAM)
//   - Rank-256 selector codebooks kept in host RAM (0 MiB VRAM; reads ~60 KB/round in ~20 us!)
struct DraftPosDist {
    static constexpr uint32_t kMaxK = 64u;
    int32_t ids[kMaxK]{};
    float probs[kMaxK]{};
    int32_t raw_ids[kMaxK]{};
    float raw_scores[kMaxK]{};
    uint32_t count{0};
    uint32_t raw_count{0};
    float entropy{0.0f};
    uint32_t pad{0};
};

struct alignas(16) DraftStochParams {
    uint64_t seed{42ull};
    int32_t base_pos{0};
    float target_temp{0.7f};
    float top_p{0.95f};
    uint32_t eff_k{40u};
    float rep_penalty{1.0f};
    uint32_t n_pen{0u};
    float beta_low_h{0.75f};
    float beta_high_h{0.85f};
    float fixed_mult{0.0f};      // > 0 overrides adaptive beta_low_h/beta_high_h
    float beta_low_h_p1{0.75f};  // B1: separate p >= 1 low-entropy multiplier
    float beta_high_h_p1{0.85f}; // B1: separate p >= 1 high-entropy multiplier
    uint32_t flags{0u};          // bit 0: kcand32, bit 1: tree_mode, bit 2: legacy_noncausal_out_probs,
                                 // bit 3: p0_kcand40, bit 4: slot_shaping, bit 5: online_spec_bias
    float top_p_p0_high_h{0.0f}; // > 0 overrides top_p specifically on p=0 high-entropy (H >= 1.2)
    uint32_t eff_k_p0{0u};       // Wave 2: p=0 candidate support (up to 40) when bit 3 is set
};
static_assert(sizeof(DraftStochParams) == 64u, "DraftStochParams must remain 64 bytes");

// Widened 7-warp counterfactual draft shaping multiplier grid (EXTENSA_DUAL_SHAPING_EMA=1).
inline constexpr float kDualShapingBetaGrid[kStochBetaGridSize] = {
    0.45f, 0.55f, 0.65f, 0.75f, 0.85f, 0.95f, 1.05f
};

// Phase 10A: Closed-Form Online Speculative Draft-Width Cost Model (EXTENSA_SPEC_COST_MODEL=1/0, default 1).
// Tracks live EMA per-slot conditional acceptance probabilities sigma[j] (calibrated against drafter probs)
// and measured step costs (fixed overhead D + fixed GPU verify cost + sublinear CPU MoE miss slope + N=8 TC stair).
// Picks W* = v* + 1 maximizing E[accepted(v) + 1] / (D + V(v + 1)).
struct SpecCostModel {
    static constexpr uint32_t kMaxSlots = 15u;
    static constexpr uint32_t kTcTileN = 8u;

    float sigma[kMaxSlots]{};
    float draft_p_ema[kMaxSlots]{};
    // EMA of the drafter's conf_exp (sum_x q_k(x)^2 of slot k's sampling distribution) on the same observed slots as
    // draft_p_ema; calibrates conf_exp for EXTENSA_SPEC_DEFX. Reset per request with sigma.
    float ce_ema[kMaxSlots]{};
    uint32_t slot_obs[kMaxSlots]{};

    float draft_overhead_ms{2.8f};
    float verify_fixed_ms{14.0f};
    float verify_var_unit_ms{2.2f};
    uint32_t cost_obs{0u};
    float dflash2_acc_ema{0.0f};
    uint32_t dflash2_acc_obs{0u};

    // Online linear step time t(W) = a + b * W (draft + verify ms of a round that verified W rows), least squares
    // over an exponentially weighted window of rounds plus a weak prior. Prices windows for EXTENSA_SPEC_ISO and,
    // with EXTENSA_SPEC_COST_LINEAR=1, for choose_verify_window: on the GTX 1070 a round costs ~29.5 ms + 5.8 ms
    // per row, close to linear, while predict_step_ms() is concave and understates the cost of wide windows.
    static constexpr float kLinPriorA = 29.5f;
    static constexpr float kLinPriorB = 5.75f;
    static constexpr float kLinPriorW = 4.0f;   // pseudo-rounds at W = 3 and at W = 8
    static constexpr float kLinDecay = 0.01f;   // ~100-round window
    float lin_s1{0.0f}, lin_sw{0.0f}, lin_sww{0.0f}, lin_st{0.0f}, lin_swt{0.0f};
    void lin_observe(uint32_t W, float step_ms);
    float step_ms_linear(uint32_t W) const;
    // EXTENSA_SPEC_LIN_PRIOR_SCALE (default 1): scale the prior line to the observed step-time level (see step_ms_linear).
    static bool lin_prior_scaled_enabled();
    bool lin_prior_scaled{lin_prior_scaled_enabled()};

    // EXTENSA_SPEC_COST_LINEAR (default 0): 1 = choose_verify_window prices W with step_ms_linear, not predict_step_ms.
    static bool linear_cost_enabled();
    bool linear_cost{linear_cost_enabled()};
    float step_ms(uint32_t W) const { return linear_cost ? step_ms_linear(W) : predict_step_ms(W); }

    SpecCostModel();
    void reset_acceptance();
    void reset_all();

    static bool enabled();

    float predict_step_ms(uint32_t W) const;
    float calibrated_slot_prob(uint32_t j, float raw_p) const;
    // calibrated_slot_prob with draft_p_ema replaced by ce_ema: acceptance estimate of slot j from its conf_exp.
    float calibrated_conf_exp(uint32_t j, float conf_exp) const;
    float expected_accepted_drafts(uint32_t max_drafts = 7u) const;
    float expected_accepted_ema() const;
    uint32_t choose_verify_window(const float* draft_probs,
                                  uint32_t max_V,
                                  uint32_t min_V = 3u,
                                  bool stochastic = false) const;
    // EXTENSA_SPEC_DEFX (sampled DFlash2 rounds): exact causal verify window. Myopic stopping rule priced with
    // step_ms_linear: W = 1, cum = 1, e = 1; for slot k: b = calibrated_conf_exp(k, conf_exp[k]); stop (k >= 1) when
    // (e + cum * b) / t(k + 2) <= e / t(W); else W = k + 2, cum *= calibrated_slot_prob(k, draft_probs[k]), e += cum.
    // Whether slot k is verified depends on conf_exp[<= k] (a function of each slot's distribution only) and
    // draft_probs[< k], never on slot k's drawn token, so block verification keeps the output distribution exact.
    // Minimum window 2, no floor.
    uint32_t choose_verify_window_defx(const float* draft_probs, const float* conf_exp, uint32_t max_V) const;
    // EXTENSA_SPEC_DEFX: unset/empty = kSpecDefxDefault, 0 = off (the old sampled rule), nonzero = on.
    static constexpr bool kSpecDefxDefault = true;
    static bool defx_enabled_from_env(const char* raw);
    static bool defx_enabled();  // cached getenv
    void observe_round(uint32_t W_verified,
                       uint32_t n_draft_verify,
                       uint32_t matched_drafts,
                       const float* draft_probs,
                       float draft_plus_commit_ms,
                       float verify_ms,
                       float cpu_miss_ms,
                       bool update_acceptance = true,
                       const float* conf_exp = nullptr);
};

// Phase 10B + Track C2: Rejected-row target argmax & stochastic distribution state for opt-in ReAnchor
// (EXTENSA_DFLASH_REANCHOR=1/0, default 0). In stochastic mode, feeds exact lossless mixture proposal
// q'_p = (1 - lambda) * q_{df2,p} + lambda * p_rej on 1-token insertion-shift triggers.
struct ReAnchorState {
    static constexpr uint32_t kMaxRej = 15u;
    int32_t rej_tokens[kMaxRej]{};
    int32_t rej_argmax[kMaxRej]{};
    uint32_t rej_count{0u};
    int32_t bonus_anchor{-1};

    // Stochastic rejected-row target distribution (top-8 normalized p_rej)
    int32_t stoch_rej_tok{-1};
    uint32_t stoch_rej_count{0u};
    int32_t stoch_rej_ids[8]{};
    float stoch_rej_probs[8]{};

    void clear() {
        rej_count = 0u;
        bonus_anchor = -1;
        stoch_rej_tok = -1;
        stoch_rej_count = 0u;
    }
    static bool enabled();
};

// Track C2: Device metadata for graph-fused commit+draft (zero loose commit launches!).
struct alignas(16) DFlashCommitMeta {
    uint32_t count{0u};
    int32_t pos0{0};
    uint64_t path_packed{0ull};
    uint32_t branch_b_start{0u};
    uint32_t pad[3]{};
};

// Phase 14B: Adaptive SAM-Skip DFlash2 controller (EXTENSA_SAM_SKIP_DRAFT=1/0, default 1;
// EXTENSA_SAM_SKIP_MIN_MATCH, default 5). Tracks live per-mode acceptance EMA, context-scaled
// match confidence, full-window verbatim streak (V<=8 -> V<=16 escalation), and fast backoff to
// hybrid DFlash2 + SAM Branch B when recent SAM-skip acceptance drops below 50%.
struct SamSkipController {
    float acc_ema{0.65f};
    uint32_t obs{0u};
    uint32_t cooldown_rounds{0u};
    uint32_t skip_rounds{0u};
    uint32_t backoff_events{0u};
    uint32_t consecutive_full_hits{0u};
    uint32_t momentum_rounds{0u};
    uint32_t miss_streak{0u};
    size_t prompt_len{0u};

    void reset() {
        acc_ema = 0.65f;
        obs = 0u;
        cooldown_rounds = 0u;
        skip_rounds = 0u;
        backoff_events = 0u;
        consecutive_full_hits = 0u;
        momentum_rounds = 0u;
        miss_streak = 0u;
        prompt_len = 0u;
    }

    static bool env_enabled();
    static uint32_t env_min_match();
    static bool env_min_match_explicit();

    // Decide whether a SAM match of `match_len` should skip DFlash2 GPU drafting this round.
    // `from_prompt` distinguishes prompt-sourced verbatim copies (code edits, refactoring, quoting)
    // from self-generated output template repeats (e.g. JSON arrays with changing IDs/IPs).
    bool should_skip(uint32_t match_len,
                     uint32_t min_match,
                     bool stochastic,
                     size_t context_len = 0u,
                     bool explicit_min = false,
                     bool from_prompt = true) const;

    // Only escalate verify window beyond the N=8 Blackwell TC sweet spot (up to V=16) after >=2
    // consecutive full-window (100% accepted) prompt-verbatim hits with match_len >= 12 (or >=3
    // hits with match_len >= 20 for self-generated repeats).
    bool allow_wide_window(uint32_t match_len, uint32_t min_match, bool stochastic, bool from_prompt = true) const;

    // Conservative cap for a cold marginal match (5..6 tokens without verified momentum) so prose
    // never forces a wide V=8 verify round on a weak coincidental n-gram.
    uint32_t max_skip_verify_window(uint32_t match_len,
                                    uint32_t min_match,
                                    bool stochastic,
                                    uint32_t max_v,
                                    uint32_t max_wide_v,
                                    bool from_prompt = true) const;

    // Record the outcome of a SAM-skip round (updating acc_ema, full-hit streak, and backoff).
    void observe_skip(uint32_t n_draft_verify, uint32_t matched_drafts);

    // Record a Hybrid DFlash2 + SAM Branch B win (immediately wakes from backoff and grants momentum).
    void observe_branch_b_win(uint32_t matched_drafts);

    // Tick down cooldown & momentum on non-SAM-skip rounds so prose -> code transitions re-probe cleanly.
    void tick_dflash_round();
};

// Phase 14B runtime toggles (read dynamically so tests and A/B harnesses can flip env vars cleanly).
bool df2_fast_enabled();
bool df2_zc_enabled();
bool df2_nvfp4_all_enabled();
bool df2_hi4_lmhead_enabled();
bool decode_fuse_v2_enabled();

// Operation Shatterhorizon Wave 1 strictly-lossless runtime toggles (default 1, toggleable for A/B/B/A gating):
bool causal_alpha_fix_enabled();       // EXTENSA_CAUSAL_ALPHA_FIX (default 1): causal alpha_hat + pin V=8 when CAUSAL_TRIM=0
bool no_det_branch_b_stoch_enabled();  // EXTENSA_NO_DET_BRANCH_B_STOCH (default 1): disable 1-tok det Branch B at T>0
bool dual_shaping_ema_enabled();       // EXTENSA_DUAL_SHAPING_EMA (default 1): 7-warp EMA alongside DRAFT_SHAPING=1
bool suffix_stoch_guard_enabled();     // EXTENSA_SUFFIX_STOCH_GUARD (default 1): guard T>0 suffix hijack + isolate cost model
bool ple_early_submit_enabled();       // EXTENSA_PLE_EARLY_SUBMIT (default 1 on Windows, else 0): async PLE submit before Layer 0
bool df2_specvocab_enabled();          // EXTENSA_DF2_SPECVOCAB (default 0): use Clustered CS SpecVocab for DFlash2 draft lm_head

class DFlash2Drafter {
public:
    DFlash2Drafter() = default;
    ~DFlash2Drafter();

    DFlash2Drafter(const DFlash2Drafter&) = delete;
    DFlash2Drafter& operator=(const DFlash2Drafter&) = delete;

    // Load config.json + model.safetensors from `dflash_dir`.
    bool load(const std::string& dflash_dir, std::string& err);
    void release();

    // Reset sliding-window KV ring (zeroes ring buffer).
    bool reset(void* stream, std::string& err);

    // Return tap slot [0..num_targets-1] if target layer `layer_idx` is tapped, else -1.
    int tap_slot(uint32_t layer_idx) const;

    // Record target taps from HC streams R_dev [batch, 4, hidden] into internal d_taps_ at `slot`.
    bool record_tap(const float* R_dev, uint32_t batch, uint32_t slot, void* stream, std::string& err);
    // Record target taps from pre-mixed HC attention input mixed_dev [batch, hidden] into internal d_taps_ at `slot`.
    bool record_tap_mixed(const float* mixed_dev, uint32_t batch, uint32_t slot, void* stream, std::string& err);
    // Record target taps from mixed_dev [batch, hidden] into an external buffer `dst_taps_dev [batch, NT, H]` at `slot`.
    bool record_tap_mixed_to(const float* mixed_dev, float* dst_taps_dev, uint32_t batch, uint32_t slot, void* stream, std::string& err);

    // Commit `count` recorded tap rows [0..count-1] (or [0, branch_b_start .. branch_b_start+count-2] when
    // branch_b_start > 0, or arbitrary tree `path_packed` when non-zero) at positions [pos0 .. pos0+count-1].
    bool commit(uint32_t count, int32_t pos0, void* stream, std::string& err,
                uint32_t branch_b_start = 0u, uint64_t path_packed = 0ull);
    // Track C2: Defer commit (1 <= count <= 8) so it fuses into the next draft() cudaGraphExec_t launch!
    // Automatically falls back to immediate commit() when count > 8 or EXTENSA_STOCH_TREE=0.
    bool defer_commit(uint32_t count, int32_t pos0, void* stream, std::string& err,
                      uint32_t branch_b_start = 0u, uint64_t path_packed = 0ull);
    // Flush any deferred commit before non-draft paths (SAM-skip, checkpoint save, single-token decode).
    bool flush_pending_commit(void* stream, std::string& err);
    bool has_pending_commit() const { return pending_commit_.count > 0u; }
    // Host work run by draft() after the draft graph is launched and before it waits for it (the GPU is busy then).
    // Set by the caller around one draft() call; nullptr = none.
    using WaitHookFn = void (*)(void* ctx);
    void set_wait_hook(WaitHookFn fn, void* ctx) { wait_hook_fn_ = fn; wait_hook_ctx_ = ctx; }
    // Commit `count` (<= 32) tap rows from an external device buffer `[count, NT, H]` into KV ring.
    bool commit_from_taps(const float* taps_dev, uint32_t count, int32_t pos0, void* stream, std::string& err);

    // Run 8-token parallel draft starting from `anchor_tok` at position `pos`,
    // writing `block_size - 1` (7) speculative draft token IDs to `out_draft`
    // and optional marginal probabilities `exp(cand_lp)` to `out_probs` (for adaptive verify window!).
    // When `draft_temp > 0.0f && out_dists != nullptr`, samples stochastic drafts from the conditional
    // top-16 distribution q(·; T, top_p) using Philox4x32-10 and populates `out_dists[0..B-2]` for
    // exact lossless Leviathan-Chen speculative rejection sampling (min(1, p/q) + max(0, p-q)).
    bool draft(int32_t anchor_tok,
               int32_t pos,
               const Qwen4Weights& target_w,
               float* d_logits_buf,
               void* stream,
               int32_t* out_draft,
               std::string& err,
               float* out_probs = nullptr,
               DraftPosDist* out_dists = nullptr,
               float draft_temp = 0.0f,
               float draft_top_p = 1.0f,
               uint64_t draft_seed = 42ull,
               uint32_t target_top_k = 40u,
               float rep_penalty = 1.0f,
               const int32_t* pen_ids_dev = nullptr,
               const uint32_t* pen_counts_dev = nullptr,
               uint32_t n_pen = 0u,
               float beta_low_h = 0.75f,
               float beta_high_h = 0.85f,
               float fixed_mult = 0.0f,
               bool* out_gpu_stoch_used = nullptr,
               int32_t* out_pos0_alt_tok = nullptr,
               float* out_pos0_alt_prob = nullptr,
               float beta_low_h_p1 = 0.75f,
               float beta_high_h_p1 = 0.85f,
               const DraftTreeConfig* tree_cfg = nullptr,
               TreeSpecDesc* out_tree = nullptr,
               float* out_conf = nullptr,
               float* out_conf_exp = nullptr,
               float top_p_p0_high_h = 0.0f);

    const DraftPosDist* draft_dists_dev() const { return d_draft_dists_; }
    const TreeSpecDesc* last_tree_dev() const { return d_out_tree_; }

    // Wave 2: Zero-VRAM 32 KB OnlineSPEC prompt-local logit-residual table & Shadow-View SAM
    OnlineSpecEntry* online_bias_dev() const { return d_online_bias_; }
    OnlineSpecEntry* online_bias_host() { return host_online_bias_.empty() ? nullptr : host_online_bias_.data(); }
    const OnlineSpecEntry* online_bias_host() const { return host_online_bias_.empty() ? nullptr : host_online_bias_.data(); }
    void reset_online_bias_host();
    ShadowViewSam& shadow_sam() { return shadow_sam_; }
    const ShadowViewSam& shadow_sam() const { return shadow_sam_; }
    void set_shadow_tokenizer(const tokenizer::TiktokenTokenizer* tok) { ext_shadow_tok_ = tok; }
    const tokenizer::TiktokenTokenizer* ensure_shadow_tokenizer(const std::string& model_dir);

    // Phase 10A online speculative draft-width cost models (separate acceptance EMAs for greedy vs stochastic).
    SpecCostModel& cost_model(bool stochastic) { return stochastic ? cost_model_stoch_ : cost_model_greedy_; }
    const SpecCostModel& cost_model(bool stochastic) const { return stochastic ? cost_model_stoch_ : cost_model_greedy_; }

    // Phase 10B opt-in rejected-row re-anchor state and Markov Branch-B continuation from last draft().
    ReAnchorState& reanchor_state() { return reanchor_state_; }
    const ReAnchorState& reanchor_state() const { return reanchor_state_; }

    // Phase 14B adaptive SAM-skip controllers (separate EMAs for greedy vs stochastic decode).
    SamSkipController& sam_skip(bool stochastic) { return stochastic ? sam_skip_stoch_ : sam_skip_greedy_; }
    const SamSkipController& sam_skip(bool stochastic) const { return stochastic ? sam_skip_stoch_ : sam_skip_greedy_; }
    bool nvfp4_all_active() const { return nvfp4_all_active_; }
    uint32_t last_pos0_alt_cont(int32_t out_ids[2], float out_probs[2]) const {
        if (out_ids) { out_ids[0] = last_alt_cont_[0]; out_ids[1] = last_alt_cont_[1]; }
        if (out_probs) { out_probs[0] = last_alt_cont_probs_[0]; out_probs[1] = last_alt_cont_probs_[1]; }
        return last_alt_cont_len_;
    }

    // Save/restore the compact ~10.3 MiB KV ring for server prefix-caching checkpoints.
    bool save_ring_checkpoint(std::vector<uint8_t>& out_bytes, void* stream, std::string& err) const;
    bool restore_ring_checkpoint(const std::vector<uint8_t>& bytes, void* stream, std::string& err);
    uint64_t ring_checkpoint_bytes() const { return loaded_ ? ring_total_bytes_ : 0ull; }

    // 0 = full 248K vocab; otherwise prune draft lm_head to [0..limit) + dynamic 1024-token supplement (64 specials + 1024 context).
    void set_draft_vocab_limit(uint32_t limit);
    void set_lmhead_cluster_index(const ops::Q6LmHeadClusterIndex* idx, void* scratch_dev) {
        lmhead_cluster_idx_ = idx;
        lmhead_cluster_scratch_dev_ = scratch_dev;
    }
    uint32_t draft_vocab_limit() const { return draft_vocab_limit_; }
    void reset_supplement();
    void add_supplement_tokens(const int32_t* ids, uint32_t count);
    bool in_supplement(int32_t tok) const;
    uint32_t supplement_count() const { return supp_count_; }
    bool using_gpu_selector() const { return use_gpu_selector_; }

    const DFlash2Config& config() const { return cfg_; }
    bool is_loaded() const { return loaded_; }
    uint32_t block_size() const { return cfg_.block_size; }
    uint32_t num_draft_tokens() const { return cfg_.block_size > 0 ? cfg_.block_size - 1u : 0u; }
    uint64_t vram_bytes() const { return weights_vram_.used() + runtime_vram_.used(); }
    double load_sec() const { return load_sec_; }

    static constexpr uint32_t kMaxTapBatch = 32;
    static constexpr uint32_t kSpecialBase = 248044;
    static constexpr uint32_t kSpecialCount = 64;
    static constexpr uint32_t kMaxDynamicSuppTokens = 1024;
    static constexpr uint32_t kMaxSuppTokens = kSpecialCount + kMaxDynamicSuppTokens;  // 1088 (<= kTopkChunk=2048)
    static constexpr uint32_t kDefaultDraftVocabLimit = 40960u;

private:
    struct DraftGraphEntry {
        void* exec{nullptr};
        const void* lm_head{nullptr};
        uint32_t eff_vocab{0};
        const void* logits{nullptr};
        const void* stream{nullptr};
        bool gpu_sel{false};
        bool stochastic{false};
        bool pdl_active{false};
        bool reanchor{false};
        bool df2_fast{false};
        bool df2_hi4{false};
        const void* pen_ids{nullptr};
        const void* pen_counts{nullptr};
        uint32_t k_cand{16u};
        uint32_t row0_k_cand{0u};
        bool fused_commit{false};
        bool tree_mode{false};
        bool specvocab{false};
    };

    DFlash2Config cfg_{};
    WaitHookFn wait_hook_fn_{nullptr};
    void* wait_hook_ctx_{nullptr};
    void* ev_graph_done_{nullptr};  // draft() with a wait hook: recorded after the graph, synced instead of the stream
    bool loaded_{false};
    bool nvfp4_all_active_{false};
    double load_sec_{0.0};
    uint32_t ring_cap_{2112};

    VramArena weights_vram_;
    VramArena runtime_vram_;

    ops::Q6Matrix fc_;
    ops::Nvfp4Matrix fc_fp4_;
    ops::Q6Matrix sel_h_;
    ops::Nvfp4Matrix sel_h_fp4_;
    float* hidden_norm_{nullptr};
    float* norm_{nullptr};
    std::vector<DFlash2LayerWeights> layers_;

    // Selector codebooks kept in host RAM (0 MiB VRAM!):
    // Prefer GPU-mapped pinned RAM so the GPU lazy selector reads ~60 KB/round directly inside draft_graph_exec_!
    // Falls back gracefully to pageable host vectors + CPU selector on low-RAM machines.
    void* h_pred_cb_mapped_{nullptr};
    void* d_pred_cb_mapped_{nullptr};
    void* h_succ_cb_mapped_{nullptr};
    void* d_succ_cb_mapped_{nullptr};
    bool use_gpu_selector_{false};
    std::vector<uint16_t> host_pred_cb_;  // Fallback BF16 [vocab, rank]
    std::vector<uint16_t> host_succ_cb_;  // Fallback BF16 [vocab, rank]

    // Contiguous BF16 or INT8+FP16-scale sliding-window KV ring (zeroed/checkpointed as one slab)
    bool kv_ring_int8_{false};
    uint8_t* d_ring_base_{nullptr};
    uint64_t ring_total_bytes_{0};
    std::vector<uint16_t*> d_ring_k_;      // uint16_t BF16 data when !kv_ring_int8_, else int8_t* cast to uint16_t*
    std::vector<uint16_t*> d_ring_v_;
    std::vector<uint16_t*> d_ring_k_sc_;   // per-(cell, kv_h) FP16 scale when kv_ring_int8_, else empty
    std::vector<uint16_t*> d_ring_v_sc_;

    // Device scratch buffers
    float* d_taps_{nullptr};      // [kMaxTapBatch, num_targets * hidden]
    float* d_ctx_raw_{nullptr};   // [kMaxTapBatch, hidden]
    float* d_ctx_{nullptr};       // [kMaxTapBatch, hidden]
    float* d_kvb_{nullptr};       // [kMaxTapBatch, 2 * kv_dim] (fused K+V output)
    float* d_kvb_commit_{nullptr};  // [num_layers, 8, 2 * kv_dim]: fused-commit K+V of all layers (one launch)

    uint16_t* d_emb_bf16_{nullptr};  // [block, hidden]
    float* d_x_{nullptr};            // [block, hidden]
    float* d_xn_{nullptr};           // [block, hidden]
    float* d_bh_{nullptr};           // [block, hidden]
    float* d_dyn_{nullptr};          // [block, 4 * groups]
    float* d_q_{nullptr};            // [block, q_dim]
    float* d_qo_{nullptr};           // [block, q_dim]
    float* d_ao_{nullptr};           // [block, q_dim]
    float* d_tmp_{nullptr};          // [block, hidden]
    float* d_gate_{nullptr};         // [block, ff]
    float* d_up_{nullptr};           // [block, ff]
    float* d_mlp_h_{nullptr};        // [block, ff]
    float* d_sel_h_out_{nullptr};    // [block, rank]
    int32_t* d_cand_ids_{nullptr};   // [block, 64]
    float* d_cand_lp_{nullptr};      // [block, 64]
    float* d_cand_lse_{nullptr};     // [block]
    DraftStochParams* d_stoch_params_{nullptr};
    DraftPosDist* d_draft_dists_{nullptr};  // [16]
    DraftTreeConfig* d_tree_cfg_{nullptr};
    TreeSpecDesc* d_out_tree_{nullptr};
    DFlashCommitMeta* d_commit_meta_{nullptr};
    OnlineSpecEntry* d_online_bias_{nullptr}; // 32 KB prompt-local OnlineSPEC table (fits inside runtime_vram_ slack = 0 MiB extra!)
    float* d_topk_scratch_{nullptr}; // 2-stage shared-memory topk_logprobs scratch (~160 KB)

    // Small pinned host staging for async D2H/H2D
    void* h_pinned_{nullptr};
    uint16_t* h_emb_{nullptr};
    int32_t* h_cand_ids_{nullptr};
    float* h_cand_lp_{nullptr};
    float* h_cand_lse_{nullptr};
    float* h_sel_h_{nullptr};
    DraftStochParams* h_stoch_params_{nullptr};
    DraftTreeConfig* h_tree_cfg_{nullptr};
    TreeSpecDesc* h_out_tree_{nullptr};
    DFlashCommitMeta* h_commit_meta_{nullptr};
    // Device address of h_pinned_ (mapped; nullptr when unmapped or EXTENSA_DF2_ZC=0): the draft graph reads its
    // per-round inputs from and writes its outputs to the pinned block with copy kernels instead of copy-engine copies.
    uint8_t* d_hpin_{nullptr};
    DFlashCommitMeta pending_commit_{};
    int32_t* h_anchor_pos_{nullptr};   // [0]=pos, [1]=anchor_tok
    int32_t* d_anchor_pos_{nullptr};   // [0]=pos, [1]=anchor_tok
    int32_t* h_supp_ids_{nullptr};     // [kMaxSuppTokens]
    uint32_t* h_supp_count_{nullptr};  // [1]
    int32_t* d_supp_ids_{nullptr};     // [kMaxSuppTokens]
    uint32_t* d_supp_count_{nullptr};  // [1]
    int32_t* h_out_draft_{nullptr};    // [16] followed by probs[16], conf[16], conf_exp[16] (256 B contiguous)
    float* h_out_probs_{nullptr};      // [16]
    float* h_out_conf_{nullptr};       // [16]
    float* h_out_conf_exp_{nullptr};   // [16]
    int32_t* d_out_draft_{nullptr};    // [16] followed by probs[16], conf[16], conf_exp[16] (256 B contiguous)
    float* d_out_probs_{nullptr};      // [16]
    float* d_out_conf_{nullptr};       // [16]
    float* d_out_conf_exp_{nullptr};   // [16]

    // Dynamic per-sequence supplement state (specials + prompt/history tokens >= draft_vocab_limit_)
    std::vector<uint8_t> supp_bitset_;
    uint32_t supp_count_{0};
    uint32_t supp_ring_cursor_{kSpecialCount};
    bool supp_dirty_{true};

    // Cached CUDA Graphs for up to 8 (eff_vocab, selector_mode, pdl) configurations (instant switching, zero recapture!)
    std::vector<DraftGraphEntry> draft_graphs_;
    const void* mask_init_emb_key_{nullptr};
    uint32_t draft_vocab_limit_{kDefaultDraftVocabLimit};  // Pruned [0..40960) + dynamic 1024-token supplement
    float* d_sp_logits_{nullptr};                          // [block, kMaxSuppTokens] dynamic supplement logits scratch
    const ops::Q6LmHeadClusterIndex* lmhead_cluster_idx_{nullptr};
    void* lmhead_cluster_scratch_dev_{nullptr};

    // Phase 10A online cost models & Phase 10B opt-in re-anchor / Markov Branch-B continuation state
    SpecCostModel cost_model_greedy_{};
    SpecCostModel cost_model_stoch_{};
    ReAnchorState reanchor_state_{};
    SamSkipController sam_skip_greedy_{};
    SamSkipController sam_skip_stoch_{};
    int32_t last_alt_cont_[2]{-1, -1};
    float last_alt_cont_probs_[2]{0.0f, 0.0f};
    uint32_t last_alt_cont_len_{0u};

    // Wave 2: Host OnlineSPEC fallback (32 KB) + Shadow-View SAM + non-owning/lazy tokenizer
    std::vector<OnlineSpecEntry> host_online_bias_;
    ShadowViewSam shadow_sam_{};
    const tokenizer::TiktokenTokenizer* ext_shadow_tok_{nullptr};
    std::unique_ptr<tokenizer::TiktokenTokenizer> shadow_tok_;
    std::string shadow_tok_dir_;
    bool shadow_tok_tried_{false};
};

// CUDA kernels used by DFlash2Drafter (also exported for unit testing).
namespace dflash2_kernels {

// Mean of 4 HC streams: taps[b, slot * H + d] = 0.25f * sum_{c=0..3} R[b, c, d].
bool tap_mean_4stream(const float* R_dev,
                      float* taps_dev,
                      uint32_t batch,
                      uint32_t num_slots,
                      uint32_t slot,
                      uint32_t hidden,
                      void* stream,
                      std::string& err);

bool tap_copy_mixed(const float* mixed_dev,
                    float* taps_dev,
                    uint32_t batch,
                    uint32_t num_slots,
                    uint32_t slot,
                    uint32_t hidden,
                    void* stream,
                    std::string& err);

// Convert BF16 [count] -> FP32 [count].
bool bf16_to_f32(const uint16_t* in_bf16, float* out_f32, uint32_t count, void* stream, std::string& err);

// Fused BF16->FP32 unpack + RMSNorm: writes FP32 residual to `out_f32` and RMSNorm(out_f32)*w to `out_norm`.
bool bf16_to_f32_rmsnorm(const uint16_t* in_bf16,
                         const float* w_dev,
                         float* out_f32,
                         float* out_norm,
                         uint32_t rows,
                         uint32_t cols,
                         float eps,
                         void* stream,
                         std::string& err);

// Standard RMSNorm (NO +1.0f): out[r, d] = x[r, d] * rsqrt(mean(x[r]^2) + eps) * weight[d].
bool rmsnorm_rows(const float* x_dev,
                  const float* w_dev,
                  float* out_dev,
                  uint32_t rows,
                  uint32_t cols,
                  float eps,
                  void* stream,
                  std::string& err);

// In-place residual add: dst[i] += src[i].
bool add_inplace(float* dst_dev, const float* src_dev, uint32_t count, void* stream, std::string& err);

// DFlash2 two-tap grouped dynamic convolution along a block's rows:
//   out[t, c] = (base[0, c] + dyn[t, c / group]) * x[t, c]
//             + (t > 0 ? (base[1, c] + dyn[t, groups + c / group]) * x[t - 1, c] : 0)
// Optional q8_out / q8_sc (here and in sliding_window_gqa): also write the output's per-32 int8 quantization
// (ops::q8_per32_warp_store) for the next sm_61 NVFP4 GEMV (ops::sm61_q8_prequant_target / _mark); needs H % 256 == 0.
bool dyn_conv2(const float* x_dev,
               const float* dyn_dev,
               uint32_t ld_dyn,
               const float* base_dev,
               float* out_dev,
               uint32_t T,
               uint32_t H,
               uint32_t group,
               void* stream,
               std::string& err,
               uint8_t* q8_out = nullptr,
               float* q8_sc = nullptr);

// Fused DFlash2 post-block dyn_conv2 + in-place residual add + next RMSNorm in ONE launch!
// Updates resid_inout_dev[t, :] += conv_out[t, :] for t in [out_row_start..T) and writes
// xn_out_dev[t - out_row_start, :] = RMSNorm(resid_inout_dev[t, :]) * ln_w_dev.
bool dyn_conv2_add_rmsnorm(const float* x_conv_dev,
                           const float* dyn_dev,
                           uint32_t ld_dyn,
                           const float* base_dev,
                           float* resid_inout_dev,
                           const float* ln_w_dev,
                           float* xn_out_dev,
                           uint32_t T,
                           uint32_t H,
                           uint32_t group,
                           float eps,
                           uint32_t out_row_start,
                           void* stream,
                           std::string& err);

// Q/K RMSNorm (NO +1) + full head_dim NeoX half-split RoPE + write K & V (BF16) into circular ring at (pos0+t) % cap.
// If q_in == nullptr (commit mode), only K and V are processed and written to the ring.
// If pos0_dev != nullptr, reads pos0 from device memory (for CUDA Graph capture!).
// If kv_row_stride > 0, k_in and v_in advance by kv_row_stride floats per token (for fused [T, 2*KV] projections).
bool qk_rope_ring_write(const float* q_in,
                        const float* k_in,
                        const float* v_in,
                        const float* q_norm,
                        const float* k_norm,
                        float* q_out,
                        uint16_t* ring_k,
                        uint16_t* ring_v,
                        uint32_t T,
                        int32_t pos0,
                        uint32_t ring_cap,
                        uint32_t n_q,
                        uint32_t n_kv,
                        uint32_t head_dim,
                        float eps,
                        double rope_theta,
                        void* stream,
                        std::string& err,
                        const int32_t* pos0_dev = nullptr,
                        uint32_t kv_row_stride = 0u,
                        uint16_t* ring_k_sc = nullptr,
                        uint16_t* ring_v_sc = nullptr,
                        const uint32_t* count_dev = nullptr);

// Track C2: Compact tap rows into dst_taps_dev[0..max_rows-1] according to device commit metadata
// (path_packed or branch_b_start) for graph-fused commit+draft!
bool compact_taps_by_meta(const float* src_taps_dev,
                          float* dst_taps_dev,
                          const DFlashCommitMeta* meta_dev,
                          uint32_t max_rows,
                          uint32_t row_floats,
                          void* stream,
                          std::string& err);

// Sliding-window GQA over BF16 or INT8 circular KV ring (4-warp parallel Split-KV, zero barriers inside KV loop).
// If pos0_dev != nullptr, reads pos0 from device memory (for CUDA Graph capture!).
// If split_scratch_floats > 0, dynamically selects up to 6 splits (192 CTAs on 26 SMs) for 2K windows.
// If ring_k_sc != nullptr && ring_v_sc != nullptr, reads per-head INT8+FP16-scale KV ring (-5.16 MiB VRAM!).
bool sliding_window_gqa(const float* q_dev,
                        const uint16_t* ring_k,
                        const uint16_t* ring_v,
                        float* out_dev,
                        uint32_t T,
                        int32_t pos0,
                        uint32_t window,
                        uint32_t ring_cap,
                        bool causal,
                        uint32_t n_q,
                        uint32_t n_kv,
                        uint32_t head_dim,
                        void* stream,
                        std::string& err,
                        const int32_t* pos0_dev = nullptr,
                        float* split_scratch_dev = nullptr,
                        uint32_t split_scratch_floats = 0u,
                        const uint16_t* ring_k_sc = nullptr,
                        const uint16_t* ring_v_sc = nullptr,
                        uint8_t* q8_out = nullptr,
                        float* q8_sc = nullptr);

// Exact 2-stage shared-memory log-softmax + top-K (id, log_prob) selection across vocab logits.
// Scratch size required: topk_logprobs_scratch_floats(rows, vocab, top_k) floats.
uint64_t topk_logprobs_scratch_floats(uint32_t rows, uint32_t vocab, uint32_t top_k);

bool topk_logprobs(const float* logits_dev,
                   uint32_t rows,
                   uint32_t vocab,
                   uint32_t top_k,
                   float* scratch_dev,
                   int32_t* out_ids_dev,
                   float* out_lp_dev,
                   void* stream,
                   std::string& err,
                   const float* sp_logits_dev = nullptr,
                   uint32_t sp_id_base = 0,
                   uint32_t sp_count = 0,
                   const int32_t* sp_ids_dev = nullptr,
                   const uint32_t* sp_count_dev = nullptr,
                   uint32_t total_vocab = 0,
                   float* out_lse_dev = nullptr,
                   uint32_t row0_top_k = 0u);

// GPU lazy rank-256 bilinear candidate path selector (1 block x 512 threads):
// Reads ONLY the ~119 needed BF16 rows (~60.9 KB) from GPU-mapped pinned host codebooks inside draft_graph_exec_!
bool lazy_select_candidate_path(const int32_t* cand_ids_dev,
                                const float* cand_lp_dev,
                                const float* sel_h_dev,
                                const uint16_t* pred_cb_dev,
                                const uint16_t* succ_cb_dev,
                                const int32_t* anchor_tok_dev,
                                uint32_t n_pos,
                                uint32_t top_k,
                                uint32_t rank,
                                uint32_t vocab_size,
                                int32_t* out_tokens_dev,
                                float* out_probs_dev,
                                void* stream,
                                std::string& err,
                                uint32_t alt_cont_steps = 0u,
                                float* out_conf_dev = nullptr,
                                float* out_conf_exp_dev = nullptr);

// GPU stochastic rank-256 bilinear candidate path sampler (1 block x 512 threads, zero graph recapture!):
// Computes top-16 bilinear dots + tail widening (up to 64), applies exact raw-logit repetition penalty
// (cand_lp + cand_lse), entropy-adaptive draft temperature + top-p, writes DraftPosDist to VRAM,
// samples via Philox4x32-10, and emits AdaEDL entropy acceptance proxy in out_probs_dev.
bool lazy_sample_candidate_path(const int32_t* cand_ids_dev,
                                const float* cand_lp_dev,
                                const float* cand_lse_dev,
                                const float* sel_h_dev,
                                const uint16_t* pred_cb_dev,
                                const uint16_t* succ_cb_dev,
                                const int32_t* anchor_tok_dev,
                                const DraftStochParams* stoch_params_dev,
                                const int32_t* pen_ids_dev,
                                const uint32_t* pen_counts_dev,
                                uint32_t n_pos,
                                uint32_t cand_stride,
                                uint32_t rank,
                                uint32_t vocab_size,
                                int32_t* out_tokens_dev,
                                float* out_probs_dev,
                                DraftPosDist* out_dists_dev,
                                void* stream,
                                std::string& err,
                                const DraftTreeConfig* tree_cfg_dev = nullptr,
                                TreeSpecDesc* out_tree_dev = nullptr,
                                float* out_conf_dev = nullptr,
                                float* out_conf_exp_dev = nullptr,
                                const OnlineSpecEntry* online_bias_dev = nullptr);

// Wave 2: Zero-VRAM 32 KB OnlineSPEC prompt-local logit-residual calibration kernels (< 3 us/round).
bool online_spec_reset(OnlineSpecEntry* table_dev, void* stream, std::string& err);

bool online_spec_update(OnlineSpecEntry* table_dev,
                        const int32_t* tk_ids_dev,
                        const float* tk_vals_dev,
                        uint32_t V,
                        uint32_t eff_k,
                        const DraftPosDist* draft_dists_dev,
                        uint32_t max_rows_to_update,
                        float temperature,
                        float top_p,
                        float alpha,
                        float eta,
                        void* stream,
                        std::string& err,
                        TreeSpecDesc tree = {});

// Phase 14B: Zero-extra-VRAM 4-bit Plane-0 draft lm_head GEMV over bit-plane Q6_32 lm_head.
// Reads ONLY Plane 0 (hi4 + gs = 68% of bytes, unbiased midpoint bias 1054.5f) on sm_80+; returns false
// only on CUDA error (falls back cleanly to ops::gemv_q6_batch when unsupported).
bool draft_lmhead_hi4_batch(const ops::Q6Matrix& w,
                            const float* x_dev,
                            float* y_dev,
                            uint32_t rows,
                            uint32_t batch,
                            void* stream,
                            std::string& err,
                            bool* out_used_hi4 = nullptr);

// Phase 14B: Decode Per-Layer Kernel Fusions (EXTENSA_DECODE_FUSE_V2=1/0, default 1; 100% bit-exact FP32):
// 1. Fused GDN 4-tap causal conv1d + SiLU + Q/K L2-norm + alpha/beta gate/beta preprocess in ONE launch!
//    Replaces gdn_conv_silu_window + gdn_preprocess_window across 30 GDN layers (-30 launches, -7.86 MB traffic/round).
bool gdn_conv_silu_preprocess_window(float* hist_dev,
                                     const float* qkv_in_dev,
                                     const float* conv_w_dev,
                                     float* qkv_out_dev,
                                     const float* alpha_dev,
                                     const float* beta_in_dev,
                                     const float* dt_bias_dev,
                                     const float* a_negexp_dev,
                                     float* gate_out_dev,
                                     float* beta_out_dev,
                                     uint32_t batch,
                                     uint32_t qkv_stride,
                                     uint32_t key_dim,
                                     uint32_t h_k,
                                     uint32_t h_v,
                                     uint32_t head_dim,
                                     float eps,
                                     void* stream,
                                     std::string& err,
                                     bool write_hist = true,
                                     uint32_t branch_split = 0u,
                                     TreeSpecDesc tree = {});

// 2. Fused MoE Router Top-8 + Device Route Plan in ONE 1-CTA x 256-thread PDL launch (1 <= batch <= 16).
//    Replaces moe_router_top8 + moe_plan_route_batch across 40 layers (-40 launches + zero router_ids/weights reload).
bool moe_router_top8_and_plan_batch(const float* logits_dev,
                                    int32_t* ids_dev,
                                    float* weights_dev,
                                    const int32_t* layer_expert_to_slot_dev,
                                    const uint8_t* cache_base,
                                    uint64_t slot_bytes,
                                    uint32_t batch,
                                    const uint8_t** out_unique_slots_dev,
                                    uint32_t* out_unique_off_dev,
                                    uint32_t* out_unique_cnt_dev,
                                    uint32_t* out_pair_tok_dev,
                                    float* out_pair_w_dev,
                                    uint32_t* out_num_unique_hits_dev,
                                    void* stream,
                                    std::string& err,
                                    bool pack_weights_after_ids = false,
                                    void* packed_mirror_dev = nullptr);

// 3. Fused MoE Combine (GPU hits + optional CPU misses + gated shared expert) + HC Post-Residual + Optional Next RMSNorm.
//    Replaces add_gated_shared_batch + gr_post_residual[_rmsnorm] across 40 layers (-40 launches, eliminates d_b_block_out_ R/W).
//    When next_gamma_dev == nullptr or xn_out_dev == nullptr, performs combine + post-residual write to R_dev only.
bool moe_combine_post_residual_rmsnorm(float* R_dev,
                                       const float* routed_out_dev,
                                       const float* shared_out_dev,
                                       const float* shared_gate_scalars_dev,
                                       const void* cpu_out_dev,
                                       uint32_t has_gpu_mask,
                                       uint32_t has_cpu_mask,
                                       const float* inject_dev,
                                       const float* next_gamma_dev,
                                       float* xn_out_dev,
                                       uint32_t hidden,
                                       uint32_t hc,
                                       float eps,
                                       uint32_t batch,
                                       void* stream,
                                       std::string& err,
                                       bool cpu_out_f16 = false);

// Small in-stream copy done by a kernel instead of the copy engine; either side may be mapped pinned host memory.
// Byte-exact. Pointers and size must be 16-byte aligned. On sm_61/WDDM a 512 B D2H or 12 KB H2D costs ~15-17 us of
// stream time through the copy engine and ~5-7 us this way.
bool copy_bytes_kernel(void* dst, const void* src, uint64_t bytes, void* stream, std::string& err);
// EXTENSA_MOE_SKIP: x[t * dim + i] *= scales[t] for t < batch (<= 16); rows with scale 1 are left untouched.
bool scale_rows16(float* x_dev, uint32_t dim, const float* scales, uint32_t batch, void* stream, std::string& err);
// Same copy, but the kernel first waits until the host stores a value >= seq (wrap-safe) to flag_dev[0] (mapped
// pinned memory). flag_dev[1] is set to seq if the wait gave up (~0.7 s).
bool copy_bytes_after_flag_kernel(void* dst, const void* src, uint64_t bytes, volatile uint32_t* flag_dev,
                                  uint32_t seq, void* stream, std::string& err);
// Up to 6 independent copies of n16 x 16 bytes (16-byte-aligned pointers) in one launch.
struct CopySegs16 {
    const void* src[6]{};
    void* dst[6]{};
    uint32_t n16[6]{};
    uint32_t n{0};
};
bool copy_segs16_kernel(const CopySegs16& segs, void* stream, std::string& err);

// Convert per-row top-K raw logits into normalized top-K log-probabilities + optional log-sum-exp (for SpecVocab).
bool topk_vals_to_logprobs(float* vals_inplace_dev,
                           float* out_lse_dev,
                           uint32_t batch,
                           uint32_t k,
                           void* stream,
                           std::string& err);

}  // namespace dflash2_kernels

// CPU rank-256 bilinear candidate path selector (reads ~60 KB from host codebooks in ~20 us).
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
                                       float* out_probs = nullptr,
                                       float* out_conf = nullptr,
                                       float* out_conf_exp = nullptr);

}  // namespace extensa::models::qwen4_moe
