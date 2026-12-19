#pragma once

#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#ifdef __CUDACC__
#define EXTENSA_TREE_HD __host__ __device__ __forceinline__
#else
#define EXTENSA_TREE_HD inline
#endif

namespace extensa::models::qwen4_moe {

// Runtime A/B/B/A env toggles (read dynamically so harnesses/tests can flip them cleanly).
bool stoch_calib_enabled();    // EXTENSA_STOCH_CALIB (default 1): B1 0.45f fix + dual-stratum 7-warp calibration
bool stoch_kcand32_enabled();  // EXTENSA_STOCH_KCAND32 (default 0): k_cand=32 (keep 16 by default)
bool stoch_tree_enabled();     // EXTENSA_STOCH_TREE (default 0): C1 V<=8 Sequoia+SpecTr-GBV tree (fixed, ready for A/B)
bool stoch_ema_enabled();      // EXTENSA_STOCH_EMA (default = stoch_calib_enabled())

// qwengine 2.0 strictly-lossless speculative breakthroughs (default ON, toggleable for A/B/B/A gating):
bool draft_shaping_enabled();     // EXTENSA_DRAFT_SHAPING (default 1): 0.6 temp scale + 0.9 top-p on k_cand=16
float draft_shaping_scale();      // EXTENSA_DRAFT_SCALE (default 0.6)
float draft_shaping_top_p();      // EXTENSA_DRAFT_TOPP (default 0.9)
bool causal_trim_enabled();       // EXTENSA_CAUSAL_TRIM (default 0, opt-in): causal prefix-confidence verify trim
float causal_trim_tau(bool greedy);  // EXTENSA_TRIM_TAU (0.35 sampled) / EXTENSA_TRIM_TAU_GREEDY (0.25 greedy)
uint32_t causal_trim_kmin();      // EXTENSA_TRIM_KMIN (default 2 drafts -> V>=3; kmin=1 -> V>=2)

// Operation Shatterhorizon Wave 2 strictly-lossless creative T=0.7 quad-stack toggles (all default 1,
// independently toggleable for ruthless A/B/B/A gating, 0 MiB extra VRAM, 0% TVD drift):
bool df2_p0_kcand40_enabled();      // EXTENSA_DF2_P0_KCAND40 (default 1): expand p=0 ONLY to k_cand=40
bool df2_slot_shaping_enabled();    // EXTENSA_DF2_SLOT_SHAPING (default 1): causal monotonic per-slot beta_p(H_p)
bool causal_6p2_tree_enabled();     // EXTENSA_CAUSAL_6P2_TREE (default 1): entropy-gated 5+2 SpecTr-GBV tree (H0 > thresh)
float causal_6p2_entropy_thresh();  // EXTENSA_6P2_ENTROPY_THRESH (default 2.0): H0 threshold for 5+2 tree
bool online_spec_bias_enabled();    // EXTENSA_ONLINE_SPEC_BIAS (default 1): 32 KB prompt-local OnlineSPEC logit calibration
float online_spec_alpha();          // EXTENSA_ONLINE_SPEC_ALPHA (default 0.35): OnlineSPEC bias scale alpha
bool sam_shadow_view_enabled();     // EXTENSA_SAM_SHADOW_VIEW (default 1): JSON/diff/poly-progression Shadow-View SAM
bool moe_tail_mask_enabled();       // EXTENSA_MOE_TAIL_MASK (default 1): lossless low-tau MoE tail masking
float moe_tail_mask_tau();          // EXTENSA_MOE_TAIL_TAU (default 0.10): causal survival threshold for tail slots p>=4
bool overlap_q8_router_enabled();   // EXTENSA_OVERLAP_Q8_ROUTER (default 1): overlap Q8 quant+D2H on copy_stream_ with router

// Strictly causal monotonic per-slot draft temperature multiplier beta_p(H_p):
// - On sharp/coding turns (H_p <= 1.2): p=0..2 stay at base_mult (0.60), p>=3 gently sharpen down to 0.48.
// - On high-entropy creative turns (H_p -> 2.5+): p=0 softens (+0.28 -> 0.88) to preserve creative ranks 17..40,
//   p=1..2 moderate (+0.12 / +0.06), and deeper block-diffusion slots p=3..6 sharpen monotonically.
// Strictly causal: depends ONLY on slot index `p` and pre-draw nominal entropy `H_p` -> 0% TVD drift!
EXTENSA_TREE_HD float compute_slot_shaped_beta(uint32_t p, float H_p, float base_mult) {
    const float h_hi = fminf(1.0f, fmaxf(0.0f, (H_p - 1.2f) * (1.0f / 1.3f)));
    float beta = base_mult;
    if (p == 0u) {
        beta = base_mult + h_hi * 0.28f;
    } else if (p == 1u) {
        beta = base_mult + h_hi * 0.12f;
    } else if (p == 2u) {
        beta = base_mult + h_hi * 0.06f;
    } else {
        const uint32_t dp = (p - 2u < 4u) ? (p - 2u) : 4u;
        beta = fmaxf(0.45f, base_mult - 0.03f * static_cast<float>(dp));
    }
    return fminf(1.25f, fmaxf(0.35f, beta));
}

// Strictly causal calibrated lossless MoE-only tail masking (0% TVD, 0.0000 KLD):
// Trims dead linear verify tail slots p >= min_tail_p (default 4 -> V >= 5 always) BEFORE Layer 0
// whenever causal cumulative survival prod_{j=0}^{p-1} causal_slot_probs[j] < tau.
uint32_t compute_moe_tail_mask_window(const float* causal_slot_probs,
                                      uint32_t current_V,
                                      float tau,
                                      uint32_t min_tail_p = 4u);

// Zero-VRAM 32 KB OnlineSPEC prompt-local logit-residual open-addressed hash table (4,096 x 8 B = 32,768 B exact).
// Reset on every new request/prompt; updated after each verified round with EMA of clip(log p - log q_raw, -2, +2).
inline constexpr uint32_t kOnlineSpecTableCap = 4096u;
inline constexpr uint32_t kOnlineSpecTableMask = kOnlineSpecTableCap - 1u;
inline constexpr uint32_t kOnlineSpecMaxProbe = 8u;
inline constexpr float kOnlineSpecEta = 0.25f;
inline constexpr float kOnlineSpecClip = 2.0f;

struct alignas(8) OnlineSpecEntry {
    int32_t key{-1};
    float bias{0.0f};
};
static_assert(sizeof(OnlineSpecEntry) == 8u, "OnlineSpecEntry must be 8 bytes");
static_assert(sizeof(OnlineSpecEntry) * kOnlineSpecTableCap == 32768u, "OnlineSPEC table must be exactly 32 KB");

EXTENSA_TREE_HD uint32_t online_spec_hash(int32_t tok) {
    return (static_cast<uint32_t>(tok) * 2654435761u) >> 20;
}

EXTENSA_TREE_HD float online_spec_lookup(const OnlineSpecEntry* table, int32_t tok) {
    if (table == nullptr || tok < 0) return 0.0f;
    const uint32_t h0 = online_spec_hash(tok);
    for (uint32_t probe = 0u; probe < kOnlineSpecMaxProbe; ++probe) {
        const OnlineSpecEntry e = table[(h0 + probe) & kOnlineSpecTableMask];
        if (e.key == tok) return e.bias;
        if (e.key < 0) return 0.0f;
    }
    return 0.0f;
}

EXTENSA_TREE_HD void online_spec_update_entry(OnlineSpecEntry* table,
                                              int32_t tok,
                                              float residual,
                                              float eta = kOnlineSpecEta) {
    if (table == nullptr || tok < 0) return;
    const float clipped = fminf(kOnlineSpecClip, fmaxf(-kOnlineSpecClip, residual));
    const uint32_t h0 = online_spec_hash(tok);
    uint32_t target_slot = h0 & kOnlineSpecTableMask;
    for (uint32_t probe = 0u; probe < kOnlineSpecMaxProbe; ++probe) {
        const uint32_t idx = (h0 + probe) & kOnlineSpecTableMask;
        const int32_t k = table[idx].key;
        if (k == tok) {
            table[idx].bias = (1.0f - eta) * table[idx].bias + eta * clipped;
            return;
        }
        if (k < 0) {
            target_slot = idx;
            break;
        }
    }
    table[target_slot].key = tok;
    table[target_slot].bias = eta * clipped;
}

// Causal prefix-confidence verify window trim (100% lossless, zero lookahead bias):
// Verifies draft slot j only while prod_{i<j} conf[i] * conf_expected[j] >= tau,
// keeping at least kmin drafts (clamped to max_V - 1).
uint32_t compute_causal_trim_window(const float* conf,
                                    const float* conf_expected,
                                    uint32_t max_V,
                                    bool greedy,
                                    float tau_override = -1.0f,
                                    uint32_t kmin_override = 0u);

// Opt-in FLy entropy-gated relaxed speculation (EXTENSA_SPEC_RELAXED=0 / --spec-relaxed, STRICTLY OFF by default).
struct SpecRelaxedConfig {
    float tau{0.0f};
    float min_entropy{1.2f};
    bool enabled() const { return tau > 0.0f; }
};
bool parse_spec_relaxed_spec(const char* raw, SpecRelaxedConfig& out);
SpecRelaxedConfig spec_relaxed_from_env();

// B1 widened 7-warp counterfactual draft temperature multiplier grid.
inline constexpr uint32_t kStochBetaGridSize = 7u;
inline constexpr float kStochBetaGrid[kStochBetaGridSize] = {
    0.55f, 0.65f, 0.75f, 0.85f, 0.95f, 1.05f, 1.15f
};

// Compact 64-byte by-value V<=8 speculative tree descriptor passed directly to CUDA kernels.
// Nodes are ordered in strict DFS topological order (node 0 = root anchor, parent[t] < t for t >= 1).
// Supports arbitrary root forks (2..7 branches) + internal depth>=2 forks using at most 2 recurrent fork slots
// (slot 0 = root node 0, slot 1 = active internal branching node e.g. A1), costing 0 B extra SMEM in FP16 GDN!
struct alignas(8) TreeSpecDesc {
    static constexpr uint32_t kMaxNodes = 8u;
    static constexpr uint32_t kNumTemplates = 6u;

    uint8_t n_nodes{1u};          // 1..8 (node 0 = root anchor)
    uint8_t root_fork_mask{0u};   // bit t=1 iff t > 1 && parent[t] == 0
    uint8_t save_slot0_mask{0u};  // bit t=1 -> save post-t recurrent state to fork slot 0
    uint8_t save_slot1_mask{0u};  // bit t=1 -> save post-t recurrent state to fork slot 1
    uint8_t load_slot0_mask{0u};  // bit t=1 -> load pre-t recurrent state from fork slot 0
    uint8_t load_slot1_mask{0u};  // bit t=1 -> load pre-t recurrent state from fork slot 1
    uint8_t det_mask{0u};         // bit t=1 -> deterministic point-mass proposal q = delta_{tok_t} (e.g. SAM)
    uint8_t flags{0u};            // bit 0: active non-linear tree, bit 1: uses slot 1 (depth>=2 fork)
    uint8_t parent[8]{};          // parent[0]=0; for t in 1..n_nodes-1, parent[t] < t
    uint8_t depth[8]{};           // depth[0]=0; depth[t] = depth[parent[t]] + 1
    uint8_t child_mask[8]{};      // bit c=1 iff c > 0 && parent[c] == u
    uint32_t anc_packed[8]{};     // nibble k (0..depth[t]) = node index at depth k along root->t path

    EXTENSA_TREE_HD uint32_t anc(uint32_t node, uint32_t d) const {
        return (anc_packed[node] >> (4u * d)) & 0xFu;
    }

    EXTENSA_TREE_HD bool is_linear() const {
        return (load_slot0_mask == 0u && load_slot1_mask == 0u);
    }

    EXTENSA_TREE_HD bool has_branch() const {
        return (n_nodes > 1u) && !is_linear();
    }

    EXTENSA_TREE_HD bool has_slot1() const {
        return (load_slot1_mask != 0u);
    }

    EXTENSA_TREE_HD bool is_det(uint32_t node) const {
        return ((det_mask >> node) & 1u) != 0u;
    }

    // Pack root->leaf physical node indices into bytes 0..depth[leaf] of a uint64_t.
    // Returns 0 if the path is strictly contiguous [0, 1, ..., depth[leaf]] (no compaction needed).
    EXTENSA_TREE_HD uint64_t pack_path_to(uint32_t leaf) const {
        if (leaf >= n_nodes) return 0ull;
        const uint32_t d = depth[leaf];
        bool linear_prefix = true;
        uint64_t packed = 0ull;
        for (uint32_t k = 0u; k <= d; ++k) {
            const uint32_t r = anc(leaf, k);
            if (r != k) linear_prefix = false;
            packed |= (static_cast<uint64_t>(r & 0xFFu) << (8u * k));
        }
        return linear_prefix ? 0ull : packed;
    }

    EXTENSA_TREE_HD uint64_t pack_path_to_always(uint32_t leaf) const {
        if (leaf >= n_nodes) return 0ull;
        const uint32_t d = depth[leaf];
        uint64_t packed = 0ull;
        for (uint32_t k = 0u; k <= d; ++k) {
            packed |= (static_cast<uint64_t>(anc(leaf, k) & 0xFFu) << (8u * k));
        }
        return packed;
    }

    // Convert byte-packed root->leaf path (8 bits/node) to 4-bit nibble packing required by
    // ops_gdn.cu's gdn_commit_all_layers[_f16]_inline kernels (node indices 0..15).
    EXTENSA_TREE_HD static uint64_t pack_path_nibbles(uint64_t byte_packed, uint32_t count) {
        if (byte_packed == 0ull || count == 0u) return 0ull;
        const uint32_t lim = (count > 8u) ? 8u : count;
        uint64_t nib = 0ull;
        for (uint32_t k = 0u; k < lim; ++k) {
            const uint64_t r = (byte_packed >> (8u * k)) & 0xFull;
            nib |= (r << (4u * k));
        }
        return nib;
    }

    // Build a valid TreeSpecDesc from topological parent array `parents[0..n-1]` (parent[0]=0, parent[t] < t).
    // Automatically computes depth, child_mask, anc_packed, root_fork_mask, and 2-slot DFS save/load masks!
    EXTENSA_TREE_HD static TreeSpecDesc from_parents(uint32_t n, const uint8_t* parents, uint8_t det_m = 0u) {
        TreeSpecDesc d{};
        if (n < 1u) n = 1u;
        if (n > kMaxNodes) n = kMaxNodes;
        d.n_nodes = static_cast<uint8_t>(n);
        d.det_mask = static_cast<uint8_t>(det_m & ((1u << n) - 1u) & ~1u);
        d.parent[0] = 0u;
        d.depth[0] = 0u;
        d.anc_packed[0] = 0u;

        // Pass 1: parent, depth, child_mask, anc_packed, root_fork_mask
        uint8_t child_cnt[8]{};
        for (uint32_t t = 1u; t < n; ++t) {
            uint8_t p = parents[t];
            if (p >= t) p = 0u;
            d.parent[t] = p;
            const uint8_t dep = static_cast<uint8_t>(d.depth[p] + 1u);
            d.depth[t] = dep;
            d.child_mask[p] |= static_cast<uint8_t>(1u << t);
            ++child_cnt[p];
            d.anc_packed[t] = d.anc_packed[p] | (static_cast<uint32_t>(t) << (4u * dep));
            if (p == 0u && t > 1u) {
                d.root_fork_mask |= static_cast<uint8_t>(1u << t);
            }
        }

        // Pass 2: assign 2 recurrent fork slots (slot 0 = node 0, slot 1 = reusable internal fork node p > 0)
        // Whenever t >= 1 has parent[t] != t - 1, we must restore state from parent[t]'s saved fork slot.
        bool any_branch = false;
        bool any_slot1 = false;
        for (uint32_t t = 1u; t < n; ++t) {
            const uint8_t p = d.parent[t];
            if (p != static_cast<uint8_t>(t - 1u)) {
                any_branch = true;
                if (p == 0u) {
                    d.save_slot0_mask |= 1u;  // save after t=0
                    d.load_slot0_mask |= static_cast<uint8_t>(1u << t);
                } else {
                    d.save_slot1_mask |= static_cast<uint8_t>(1u << p);
                    d.load_slot1_mask |= static_cast<uint8_t>(1u << t);
                    any_slot1 = true;
                }
            }
        }
        d.flags = static_cast<uint8_t>((any_branch ? 1u : 0u) | (any_slot1 ? 2u : 0u));
        return d;
    }

    EXTENSA_TREE_HD static TreeSpecDesc make_linear(uint32_t n) {
        uint8_t p[8] = {0, 0, 1, 2, 3, 4, 5, 6};
        return from_parents(n, p, 0u);
    }

    EXTENSA_TREE_HD static TreeSpecDesc make_two_branch(uint32_t V_A, uint32_t V_B) {
        if (V_A < 1u) V_A = 1u;
        if (V_A + V_B > kMaxNodes) {
            if (V_A >= kMaxNodes) { V_A = kMaxNodes; V_B = 0u; }
            else { V_B = kMaxNodes - V_A; }
        }
        uint8_t p[8]{};
        for (uint32_t i = 1u; i < V_A; ++i) p[i] = static_cast<uint8_t>(i - 1u);
        for (uint32_t j = 0u; j < V_B; ++j) {
            p[V_A + j] = (j == 0u) ? 0u : static_cast<uint8_t>(V_A + j - 1u);
        }
        return from_parents(V_A + V_B, p, 0u);
    }

    // 6 Pareto V<=8 templates (all in strict DFS order, requiring <= 2 recurrent fork slots):
    //   0: Deep Linear                 [A1-A2-A3-A4-A5-A6-A7]                  (H0 < 0.7)
    //   1: Asymmetric 2-Branch         [A1-A2-A3-A4-A5 | B1-B2]                (moderate H0)
    //   2: 2-Branch + Depth-2 Fork     [A1->{A2-A3-A4, A2'} | B1-B2]           (strong A1, uncertain A2 + B backup)
    //   3: 3-Branch + Depth-2 Fork     [A1->{A2-A3, A2'} | B1-B2 | C1]         (high H0 sweet spot)
    //   4: 3-Branch Balanced           [A1-A2-A3 | B1-B2 | C1-C2]              (3 competitive branches)
    //   5: 4-Branch Wide + Depth-2     [A1->{A2, A2'} | B1-B2 | C1 | D1]       (very high H0 >= 1.6)
    EXTENSA_TREE_HD static TreeSpecDesc make_template(uint32_t tpl_id, uint32_t max_nodes = 8u) {
        if (max_nodes < 1u) max_nodes = 1u;
        if (max_nodes > kMaxNodes) max_nodes = kMaxNodes;
        static constexpr uint8_t kTemplates[kNumTemplates][8] = {
            {0, 0, 1, 2, 3, 4, 5, 6},  // T0: linear A1..A7
            {0, 0, 1, 2, 3, 4, 0, 6},  // T1: A1..A5, B1..B2
            {0, 0, 1, 2, 3, 1, 0, 6},  // T2: A1->{A2..A4, A2'}, B1..B2
            {0, 0, 1, 2, 1, 0, 5, 0},  // T3: A1->{A2..A3, A2'}, B1..B2, C1
            {0, 0, 1, 2, 0, 4, 0, 6},  // T4: A1..A3, B1..B2, C1..C2
            {0, 0, 1, 1, 0, 4, 0, 0},  // T5: A1->{A2, A2'}, B1..B2, C1, D1
        };
        const uint32_t id = (tpl_id < kNumTemplates) ? tpl_id : 0u;
        return from_parents(max_nodes, kTemplates[id], 0u);
    }
};
static_assert(sizeof(TreeSpecDesc) == 64u, "TreeSpecDesc must be exactly 64 bytes");

// Configuration uploaded once per draft round alongside DraftStochParams so the GPU selector kernel
// runs the MoE-aware 6-template topology DP using live round-0 entropy H_0 + live SpecCostModel costs,
// optionally attaches deterministic Hybrid SAM Branch B and lossless ReAnchor mixture proposals!
struct alignas(16) DraftTreeConfig {
    uint32_t max_nodes{8u};          // upper bound on V (<= 8, clamped by max_V, max_new_tokens, rem_ctx)
    uint32_t tree_enabled{1u};       // EXTENSA_STOCH_TREE (0 -> linear / legacy 2-branch only)
    uint32_t kcand32_enabled{1u};    // EXTENSA_STOCH_KCAND32
    uint32_t sam_alt_len{0u};        // 0..3 tokens of Hybrid SAM Branch B continuation
    int32_t sam_alt_ids[3]{-1, -1, -1};
    int32_t reanchor_tok{-1};        // previous round's first rejected draft token (for 1-tok shift match)
    float draft_overhead_ms{2.8f};
    float verify_fixed_ms{14.0f};
    float verify_var_unit_ms{2.2f};
    float sibling_discount{0.72f};   // CPU MoE miss sharing discount for sibling nodes sharing same parent prefix
    float sigma[8]{0.70f, 0.65f, 0.60f, 0.55f, 0.50f, 0.45f, 0.40f, 0.35f};
    uint32_t reanchor_count{0u};     // 0..8 top probs of previous round's rejected row (EXTENSA_DFLASH_REANCHOR=1)
    float reanchor_lambda{0.35f};    // lossless mixture weight lambda in q' = (1-lambda)*q_df2 + lambda*p_rej
    uint32_t min_nodes{3u};          // minimum verify window V
    uint32_t causal_6p2_enabled{0u}; // Wave 2: entropy-gated asymmetric 5+2 SpecTr-GBV tree (H0 > thresh)
    int32_t reanchor_top_ids[8]{};
    float reanchor_top_probs[8]{};
    float causal_6p2_entropy_thresh{2.0f};
    float online_spec_alpha{0.0f};   // > 0 activates 32 KB OnlineSPEC prompt-local bias lookup
    float moe_tail_mask_tau{0.0f};   // > 0 allows causal tail trimming on 5+2 Branch A deep slots
    uint32_t pad1{0u};
};
static_assert(sizeof(DraftTreeConfig) <= 256u, "DraftTreeConfig must fit in 256-byte pinned staging slot");

// Wave 2: Strictly causal entropy-gated asymmetric 5+2 SpecTr-GBV tree selector (identical on GPU and CPU!).
// Computed from pre-draw slot-0 entropy H0 ONLY -> 0% TVD drift!
// - H0 <= thresh (coding & sharp tech): pure linear V=max_n (100% identical to baseline!)
// - H0 > thresh (creative turns): packs [anchor, a0..a4, b0, b1] (5+2 = V=8 exact, or (V-2)+2 for V<8)
//   with optional lossless low-tau tail trimming on Branch A's deepest dead slot while preserving b0, b1!
EXTENSA_TREE_HD TreeSpecDesc select_causal_6p2_tree(const DraftTreeConfig& cfg,
                                                    float H0,
                                                    uint32_t max_nodes_override = 0u) {
    const uint32_t raw_max = (max_nodes_override > 0u && max_nodes_override < cfg.max_nodes)
                                 ? max_nodes_override
                                 : cfg.max_nodes;
    const uint32_t max_n = (raw_max > TreeSpecDesc::kMaxNodes)
                               ? TreeSpecDesc::kMaxNodes
                               : ((raw_max < 2u) ? 2u : raw_max);
    if (cfg.causal_6p2_enabled == 0u || max_n < 5u || H0 <= cfg.causal_6p2_entropy_thresh) {
        return TreeSpecDesc::make_linear(max_n);
    }
    uint32_t v_a = max_n - 2u;  // 6 for max_n=8 -> [anchor, a0..a4] + [b0, b1] = 8 nodes exact
    if (cfg.moe_tail_mask_tau > 0.0f && v_a >= 6u) {
        const float a0 = fminf(0.99f, fmaxf(0.25f, 1.0f - 0.14f * H0));
        const float s0 = 0.5f * a0 + 0.5f * fminf(0.99f, fmaxf(0.05f, cfg.sigma[0]));
        float cum = s0;
        uint32_t keep_a = 1u;
        for (uint32_t d = 1u; d + 1u < v_a; ++d) {
            const float sd = fminf(0.99f, fmaxf(0.05f, cfg.sigma[d]));
            cum *= sd;
            if (d >= 3u && cum < cfg.moe_tail_mask_tau) {
                break;
            }
            ++keep_a;
        }
        const uint32_t eff_a_drafts = (keep_a < 3u) ? 3u : keep_a;
        if (eff_a_drafts + 1u < v_a) {
            v_a = eff_a_drafts + 1u;
        }
    }
    return TreeSpecDesc::make_two_branch(v_a, 2u);
}

// MoE-aware 6-template Pareto topology DP (identical on GPU and CPU!).
// Evaluates the 6 Pareto topologies (and trimmed V = min_nodes..max_nodes prefixes when MoE miss cost is high)
// using live H_0, top-4 nominal root probabilities, calibrated per-depth sigma[], and sibling-sharing MoE cost.
EXTENSA_TREE_HD TreeSpecDesc select_optimal_tree_topology(const DraftTreeConfig& cfg,
                                                          float H0,
                                                          const float* root_top_probs,
                                                          uint32_t root_top_cnt,
                                                          uint32_t max_nodes_override = 0u) {
    const uint32_t raw_max = (max_nodes_override > 0u && max_nodes_override < cfg.max_nodes)
                                 ? max_nodes_override
                                 : cfg.max_nodes;
    const uint32_t max_n = (raw_max > TreeSpecDesc::kMaxNodes)
                               ? TreeSpecDesc::kMaxNodes
                               : ((raw_max < 2u) ? 2u : raw_max);
    const uint32_t min_n = (cfg.min_nodes < 2u) ? 2u : ((cfg.min_nodes > max_n) ? max_n : cfg.min_nodes);
    if (!cfg.tree_enabled || max_n <= 2u) {
        return TreeSpecDesc::make_linear(max_n);
    }

    // Calibrated root acceptance probability alpha_0 and sibling marginal capture estimates
    const float alpha_h0 = fminf(0.98f, fmaxf(0.22f, 1.0f - 0.16f * H0));
    const float a0_base = fminf(0.98f, fmaxf(0.20f, 0.55f * alpha_h0 + 0.45f * cfg.sigma[0]));

    // Root top-k nominal probabilities (sorted descending) guide how much probability mass siblings capture!
    float rp[4] = {0.50f, 0.20f, 0.10f, 0.06f};
    if (root_top_probs != nullptr && root_top_cnt > 0u) {
        for (uint32_t i = 0u; i < 4u; ++i) {
            rp[i] = (i < root_top_cnt) ? fmaxf(0.0f, root_top_probs[i]) : 0.0f;
        }
    } else {
        // Fallback entropy-derived geometric mass decay
        rp[0] = fminf(0.95f, fmaxf(0.20f, expf(-0.45f * H0)));
        const float rem = 1.0f - rp[0];
        rp[1] = rem * 0.45f;
        rp[2] = rem * 0.25f;
        rp[3] = rem * 0.15f;
    }

    // Realistic marginal capture probability for the j-th root sibling under without-replacement Sequoia:
    // Sibling j >= 1 only fires on the rejected residual (1 - a0_base), capturing a conditional fraction
    // proportional to rp[j] / (1 - sum_{k<j} rp[k]) (never double-counting mass already accepted).
    float root_sib_cap[4]{};
    root_sib_cap[0] = a0_base;
    float rem_mass = fmaxf(0.0f, 0.96f - root_sib_cap[0]);
    float cum_rp = rp[0];
    for (uint32_t j = 1u; j < 4u; ++j) {
        const float denom = fmaxf(0.15f, 1.0f - cum_rp);
        const float frac = fminf(0.65f, (rp[j] / denom) * (1.0f + 0.15f * H0));
        const float cap = rem_mass * frac;
        root_sib_cap[j] = fminf(rem_mass, cap);
        rem_mass = fmaxf(0.0f, rem_mass - root_sib_cap[j]);
        cum_rp = fminf(0.99f, cum_rp + rp[j]);
    }

    // Depth-d continuation acceptance probability (first child) and depth-2 sibling capture
    float cont_p[8]{};
    for (uint32_t d = 0u; d < 8u; ++d) {
        const float s = (d < 8u) ? cfg.sigma[d] : 0.40f;
        cont_p[d] = fminf(0.95f, fmaxf(0.15f, s));
    }
    const float d2_fork_gain = fminf(0.35f, fmaxf(0.03f, (1.0f - cont_p[1]) * (0.20f + 0.10f * H0)));

    const float fixed_ov = fmaxf(0.1f, cfg.draft_overhead_ms + cfg.verify_fixed_ms);
    const float var_unit = fmaxf(0.0f, cfg.verify_var_unit_ms);
    // Conservative sibling discount (siblings share prefix context but still route distinct tokens through MoE)
    const float sib_disc = fminf(1.0f, fmaxf(0.85f, cfg.sibling_discount));

    auto eval_tree = [&](const TreeSpecDesc& t) -> float {
        float reach[8]{};
        reach[0] = 1.0f;
        uint8_t sib_rank_seen[8]{};
        float exp_tok = 1.0f;
        float w_eff = 1.0f;
        for (uint32_t v = 1u; v < t.n_nodes; ++v) {
            const uint32_t p = t.parent[v];
            const uint32_t dep = t.depth[v];
            const uint32_t rank = sib_rank_seen[p]++;
            float edge_p = 0.0f;
            if (p == 0u) {
                edge_p = (rank < 4u) ? root_sib_cap[rank] : (rem_mass * 0.20f);
            } else if (rank == 0u) {
                const float branch_disc = (t.anc(v, 1u) == 1u) ? 1.0f : 0.85f;
                edge_p = cont_p[(dep - 1u) < 8u ? (dep - 1u) : 7u] * branch_disc;
            } else {
                edge_p = d2_fork_gain;
            }
            reach[v] = reach[p] * edge_p;
            exp_tok += reach[v];
            w_eff += (rank == 0u) ? 1.0f : sib_disc;
        }
        const float gpu_lin = 0.015f * cfg.verify_fixed_ms * static_cast<float>(t.n_nodes > 2u ? (t.n_nodes - 2u) : 0u);
        const float cpu_var = var_unit * powf(w_eff, 0.75f);
        const float step_ms = fmaxf(0.1f, fixed_ov + gpu_lin + cpu_var);
        return exp_tok / step_ms;
    };

    TreeSpecDesc best = TreeSpecDesc::make_linear(min_n);
    float best_rate = eval_tree(best);

    // 1. Evaluate trimmed linear windows V = min_n..max_n (ensures low-H0 & high-CPU-miss regimes never bloat V)
    for (uint32_t n = min_n; n <= max_n; ++n) {
        const TreeSpecDesc cand = TreeSpecDesc::make_linear(n);
        const float r = eval_tree(cand);
        if (r > best_rate) {
            best_rate = r;
            best = cand;
        }
    }

    // 2. Only consider multi-branch topologies on genuinely uncertain root steps (H0 >= 1.15 && top-1 < 0.62)
    //    so confident steps never sacrifice deep A4..A7 chain acceptance for redundant root siblings!
    if (H0 >= 1.15f && rp[0] < 0.62f && max_n >= 4u) {
        const uint32_t v_lo = (min_n > 4u) ? min_n : 4u;
        for (uint32_t n = v_lo; n <= max_n; ++n) {
            for (uint32_t tpl = 1u; tpl < TreeSpecDesc::kNumTemplates; ++tpl) {
                const TreeSpecDesc cand = TreeSpecDesc::make_template(tpl, n);
                const float r = eval_tree(cand);
                if (r > best_rate) {
                    best_rate = r;
                    best = cand;
                }
            }
        }
    }
    return best;
}

// Host-side reference implementation of exact Sequoia + SpecTr-GBV Traversal Verification on any V<=8 tree
// (used by unit tests for GPU parity cross-checking & 50,000+ draw Monte-Carlo joint TVD verification).
struct TreeVerifyHostResult {
    uint32_t matched_drafts{0u};
    uint32_t accepted{1u};
    uint32_t win_leaf{0u};
    uint64_t win_path_packed{0ull};
    int32_t win_tokens[8]{};
    int32_t bonus_tok{-1};
    uint32_t stopped_on_eos{0u};
};

struct DraftPosDist;  // forward decl from dflash2.hpp

TreeVerifyHostResult verify_tree_spectr_gbv_host(const TreeSpecDesc& tree,
                                                 const int32_t* node_toks,
                                                 const int32_t* target_ids,
                                                 const float* target_probs,
                                                 const uint32_t* target_cnts,
                                                 uint32_t target_stride,
                                                 const DraftPosDist* draft_dists,
                                                 bool use_block_verify,
                                                 uint64_t seed,
                                                 int32_t base_pos,
                                                 int32_t eos_id,
                                                 int32_t eot_id);

// Wave 2: Shadow-View Suffix Automaton helpers & class (EXTENSA_SAM_SHADOW_VIEW=1 default).
// Supports:
//   1) JSON-escaped string unescaping / re-escaping (\" \\ \n \r \t \/) for write_file agent tool calls
//   2) Unified diff +/- prefix stripping & re-insertion for diff edits
//   3) Degree 0..3 Newton forward-difference numeric progression predictor (tables, arrays, line/item numbers)
// Strictly lossless: deterministic proposals verify against exact target logits (0% TVD, 0.0000 KLD).
std::string json_unescape_view(std::string_view src);
std::string json_escape_for_string(std::string_view src);
std::string diff_strip_prefix_view(std::string_view src, char* out_active_prefix = nullptr);
std::string diff_reapply_prefix(std::string_view src, char prefix);
bool predict_poly_progression(const int64_t* vals, size_t n, int64_t& out_next, uint32_t& out_degree);

class ShadowViewSam {
public:
    enum class MatchKind : uint8_t {
        None = 0,
        JsonEscaped = 1,
        UnifiedDiff = 2,
        NumericProg = 3,
    };

    struct Proposal {
        MatchKind kind{MatchKind::None};
        uint32_t count{0u};
        uint32_t match_bytes{0u};
        uint32_t poly_degree{0u};
        bool from_prompt{true};
    };

    static constexpr size_t kMaxRawBytes = 65536u;

    ShadowViewSam();
    void reset();
    void extend_raw_text(std::string_view text);
    void sync_tokens(const int32_t* history,
                     size_t count,
                     const std::function<std::string(int32_t)>& decode_tok);

    Proposal propose_text(std::string_view anchor_text,
                          std::string& out_continuation,
                          uint32_t max_bytes = 96u,
                          size_t prompt_bytes = 0u) const;

    Proposal propose_tokens(const int32_t* history,
                            size_t history_len,
                            int32_t anchor_tok,
                            int32_t* out_tokens,
                            uint32_t max_tokens,
                            const std::function<std::string(int32_t)>& decode_tok,
                            const std::function<std::vector<int32_t>(std::string_view)>& encode_text,
                            int32_t eos_id = -1,
                            int32_t eot_id = -1,
                            size_t prompt_tokens = 0u);

    size_t indexed_tokens() const { return indexed_tokens_; }
    size_t raw_bytes() const { return raw_text_.size(); }
    size_t canonical_bytes() const { return canon_text_.size(); }

private:
    struct ByteSamNode {
        int32_t link{-1};
        int32_t len{0};
        int32_t last_pos{-1};
        int32_t prev_pos{-1};
        uint8_t n_inline{0};
        uint8_t keys[4]{};
        int32_t dsts[4]{};
        int32_t overflow{-1};
    };

    int32_t find_edge(int32_t st, uint8_t ch) const;
    void set_edge(int32_t st, uint8_t ch, int32_t dst);
    void sam_extend_byte(uint8_t ch, int32_t pos);
    bool query_canon_suffix(std::string_view query,
                            int32_t max_valid_end_pos,
                            int32_t& out_end_pos,
                            uint32_t& out_match_len) const;
    void rebuild_canon_sam();

    std::string raw_text_;
    std::string canon_text_;
    std::vector<uint32_t> token_raw_end_;
    std::vector<ByteSamNode> nodes_;
    std::vector<std::vector<std::pair<uint8_t, int32_t>>> overflow_;
    int32_t last_{0};
    size_t indexed_tokens_{0u};
    bool has_diff_lines_{false};
    bool prev_at_line_start_{true};
    bool prev_escape_pending_{false};
};

namespace kernels {
struct VerifyAcceptResult;

// Extended GPU speculative verify entry point supporting opt-in FLy entropy-gated relaxed speculation
// (both greedy and sampled; spec_relaxed_tau == 0.0f is bit-identical to lossless verify_accept_stochastic_batch).
bool verify_accept_stochastic_batch_ex(const int32_t* tk_ids_dev,
                                       const float* tk_vals_dev,
                                       uint32_t V,
                                       uint32_t eff_k,
                                       const int32_t* draft_ids_dev,
                                       const DraftPosDist* draft_dists_dev,
                                       bool has_stoch_draft,
                                       bool use_block_verify,
                                       float temperature,
                                       float top_p,
                                       uint64_t seed,
                                       int32_t base_pos,
                                       int32_t eos_id,
                                       int32_t eot_id,
                                       VerifyAcceptResult* out_res_dev,
                                       void* stream,
                                       std::string& err,
                                       TreeSpecDesc tree = {},
                                       float spec_relaxed_tau = 0.0f,
                                       float spec_relaxed_entropy = 1.2f,
                                       bool greedy_relaxed = false);

// EXTENSA_SPEC_TRACE: when on, the verify kernel also writes VerifyAcceptResult::slot_ratio (off by default).
bool set_verify_slot_ratio_capture(bool on, std::string& err);
}  // namespace kernels

}  // namespace extensa::models::qwen4_moe
