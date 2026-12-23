#include "extensa/models/qwen4_moe/engine.hpp"
#include "extensa/models/qwen4_moe/vision_npu.hpp"

#include <future>

#include "extensa/core/assert.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/ops/philox.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/server/tool_choice.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <thread>

namespace extensa::models::qwen4_moe {

namespace {

// EXTENSA_RESIDENCY_DUMP=<file> (diagnostic, off by default): after each prompt-seeded restore of the borrowed
// expert slots, append "P batch n_slots active_slots" and one "gid prompt_hits pre_blend post_blend resident" line
// per expert with any nonzero value.
FILE* residency_dump_file() {
    static FILE* f = []() -> FILE* {
        const char* p = std::getenv("EXTENSA_RESIDENCY_DUMP");
        return (p && p[0]) ? std::fopen(p, "a") : nullptr;
    }();
    return f;
}

void residency_dump(uint32_t batch, uint32_t n_slots, uint32_t active_slots, const std::vector<float>& prompt_hits,
                    const std::vector<float>& pre, const std::vector<float>& post, const std::vector<int32_t>& e2s) {
    FILE* f = residency_dump_file();
    if (f == nullptr) return;
    std::fprintf(f, "P %u %u %u\n", batch, n_slots, active_slots);
    for (size_t g = 0; g < post.size(); ++g) {
        const float pre_g = g < pre.size() ? pre[g] : 0.0f;
        if (prompt_hits[g] != 0.0f || pre_g != 0.0f || post[g] != 0.0f || e2s[g] >= 0) {
            std::fprintf(f, "%zu %.0f %.4g %.4g %d\n", g, prompt_hits[g], pre_g, post[g], e2s[g] >= 0 ? 1 : 0);
        }
    }
    std::fflush(f);
}

// C++20 zero-overhead hook for Phase 13A NVMe cold-KV staging: compiles cleanly standalone on feat/p13b
// and binds directly to Qwen4Engine::has_nvme_spilled_kv() / stage_nvme_kv_pages() when merged with feat/p13a.
template <typename EngineT>
inline bool maybe_stage_nvme_kv_pages(EngineT* self,
                                      uint32_t qsa_layer,
                                      const int32_t* d_cells,
                                      uint32_t count,
                                      bool compact_blocks,
                                      uint32_t max_token_pos,
                                      std::string& err) {
    if constexpr (requires(EngineT& e) {
                      { e.has_nvme_spilled_kv() } -> std::convertible_to<bool>;
                      { e.stage_nvme_kv_pages(qsa_layer, d_cells, count, compact_blocks, max_token_pos, err) } -> std::convertible_to<bool>;
                  }) {
        if (self->has_nvme_spilled_kv()) {
            return self->stage_nvme_kv_pages(qsa_layer, d_cells, count, compact_blocks, max_token_pos, err);
        }
    }
    return true;
}

struct PrefillVramLayout {
    uint32_t T{0u};
    uint32_t n_stage_bufs{2u};
    uint32_t keep_taps{0u};
    uint32_t total_pairs_cap{0u};
    bool need_sparse_qsa{false};
    uint32_t sparse_scores_stride{0u};
    uint32_t idx_score_rows{0u};

    uint64_t off_stage[PrefillMegaBatchPlan::kMaxStageBufs]{};
    uint64_t off_R{0u};
    uint64_t off_mixed{0u};
    uint64_t off_mixed_16{0u};  // Aliased between d_m_mixed_bf16 (dense/router/shared) and d_m_mixed_f16 (MoE)
    uint64_t off_block_out{0u};
    uint64_t off_shared_out{0u};
    uint64_t off_shared_gate{0u};
    uint64_t off_hc_inject{0u};
    uint64_t off_router_ids{0u};
    uint64_t off_router_w{0u};
    uint64_t off_moe_inter{0u};
    uint64_t meta_slots_off{0u};
    uint64_t meta_uoff_off{2048u};
    uint64_t meta_ucnt_off{3072u};
    uint64_t meta_ptok_off{4096u};
    uint64_t meta_pw_off{0u};
    uint64_t meta_total_bytes{0u};
    uint64_t off_g_meta{0u};
    uint64_t off_taps{0u};

    uint64_t off_t_emb{0u};
    uint64_t off_t_ple{0u};
    uint64_t off_t_xn{0u};
    uint64_t off_t_hc_lo{0u};
    uint64_t off_t_hc_gate{0u};
    uint64_t off_t_tmp8192{0u};
    uint64_t off_t_tmp4096{0u};
    uint64_t off_t_tmp2048{0u};
    uint64_t off_t_tmp512{0u};
    uint64_t off_t_tmp512_b{0u};
    uint64_t off_t_tmp512_c{0u};
    uint64_t off_t_small_a{0u};
    uint64_t off_t_small_b{0u};
    uint64_t off_t_x_bf16{0u};
    uint64_t off_w_primary{0u};
    uint64_t off_w_extra{0u};
    uint64_t off_w_small_f32{0u};
    uint64_t off_blas_ws{0u};
    uint64_t off_t_idx_scores{0u};
    uint64_t off_t_idx_cells{0u};

    uint64_t total_bytes{0u};
    uint32_t n_borrow_slots{0u};
};

PrefillVramLayout compute_prefill_vram_layout(uint32_t batch,
                                              uint32_t n_stage_bufs,
                                              uint32_t cur_pos,
                                              uint32_t indexer_budget,
                                              uint32_t drafter_window,
                                              uint32_t drafter_num_taps,
                                              bool pf_f32 = false,
                                              uint64_t expert_slot_bytes = Qwen4A3BShape::kExpertSlotBytes) {
    using S = Qwen4A3BShape;
    PrefillVramLayout L{};
    L.T = std::min<uint32_t>(batch, PrefillMegaBatchPlan::kDenseTile);
    L.n_stage_bufs = std::clamp(n_stage_bufs, 2u, PrefillMegaBatchPlan::kMaxStageBufs);
    L.keep_taps = (drafter_num_taps > 0u) ? std::min<uint32_t>(batch, drafter_window) : 0u;
    L.total_pairs_cap = batch * S::kTopK;

    uint64_t b_off = 0;
    auto bump = [&](uint64_t bytes) -> uint64_t {
        b_off = (b_off + 255ull) & ~255ull;
        const uint64_t r = b_off;
        b_off += bytes;
        return r;
    };

    for (uint32_t s = 0u; s < L.n_stage_bufs; ++s) {
        L.off_stage[s] = bump(static_cast<uint64_t>(PrefillMegaBatchPlan::kStageHalf) * expert_slot_bytes);
    }
    L.off_R = bump(static_cast<uint64_t>(batch) * S::kHcStreamDim * sizeof(float));
    L.off_mixed = bump(static_cast<uint64_t>(batch) * S::kHiddenSize * sizeof(float));
    L.off_mixed_16 = bump(static_cast<uint64_t>(batch) * S::kHiddenSize * sizeof(uint16_t));
    L.off_block_out = bump(static_cast<uint64_t>(batch) * S::kHiddenSize * sizeof(float));
    L.off_shared_out = bump(static_cast<uint64_t>(batch) * S::kHiddenSize * sizeof(float));
    L.off_shared_gate = bump(static_cast<uint64_t>(batch) * sizeof(float));
    L.off_hc_inject = bump(static_cast<uint64_t>(batch) * S::kHcCount * sizeof(float));
    L.off_router_ids = bump(static_cast<uint64_t>(L.total_pairs_cap) * sizeof(int32_t));
    L.off_router_w = bump(static_cast<uint64_t>(L.total_pairs_cap) * sizeof(float));
    L.off_moe_inter = bump(static_cast<uint64_t>(PrefillMegaBatchPlan::kMaxWavePairs) * S::kMoeInter * sizeof(uint16_t));

    L.meta_slots_off = 0u;
    L.meta_uoff_off = 2048u;
    L.meta_ucnt_off = 3072u;
    L.meta_ptok_off = 4096u;
    L.meta_pw_off = 4096u + ((static_cast<uint64_t>(L.total_pairs_cap) * sizeof(uint32_t) + 255ull) & ~255ull);
    L.meta_total_bytes = L.meta_pw_off + static_cast<uint64_t>(L.total_pairs_cap) * sizeof(float);
    L.off_g_meta = bump(L.meta_total_bytes);

    L.off_taps = L.keep_taps > 0u
        ? bump(static_cast<uint64_t>(L.keep_taps) * drafter_num_taps * S::kHiddenSize * sizeof(float))
        : 0u;

    // Dense sub-tile scratch [T <= 256]
    const uint32_t T = L.T;
    L.off_t_emb = bump(static_cast<uint64_t>(T) * S::kHiddenSize * sizeof(uint16_t));
    L.off_t_ple = bump(static_cast<uint64_t>(T) * S::kPleEmbedDim);
    L.off_t_xn = bump(static_cast<uint64_t>(T) * S::kHcStreamDim * sizeof(float));
    L.off_t_hc_lo = bump(static_cast<uint64_t>(T) * S::kHcLowRank * sizeof(float));
    L.off_t_hc_gate = bump(static_cast<uint64_t>(T) * S::kHcStreamDim * sizeof(float));
    L.off_t_tmp8192 = bump(static_cast<uint64_t>(T) * S::kHcStreamDim * sizeof(float));
    L.off_t_tmp4096 = bump(static_cast<uint64_t>(T) * S::kGdnValDim * sizeof(float));
    L.off_t_tmp2048 = bump(static_cast<uint64_t>(T) * S::kHiddenSize * sizeof(float));
    L.off_t_tmp512 = bump(static_cast<uint64_t>(T) * S::kIdxProjOut * sizeof(float));
    L.off_t_tmp512_b = bump(static_cast<uint64_t>(T) * S::kQsaKvDim * sizeof(float));
    L.off_t_tmp512_c = bump(static_cast<uint64_t>(T) * S::kSharedInter * sizeof(float));
    L.off_t_small_a = bump(static_cast<uint64_t>(T) * S::kNumExperts * sizeof(float));
    L.off_t_small_b = bump(static_cast<uint64_t>(T) * S::kGdnValHeads * sizeof(float));
    L.off_t_x_bf16 = pf_f32 ? 0ull : bump(static_cast<uint64_t>(T) * S::kHcStreamDim * sizeof(uint16_t));

    // Borrowed weight dequant buffers: 2 x 64 MiB FP32 + 3 MiB small-weight FP32 (0 cuBLAS ws) on sm_61;
    // 2 x 32 MiB BF16/FP8 + 32 MiB cuBLASLt workspace on sm_80+.
    L.off_w_primary = bump(pf_f32 ? (64ull << 20) : (32ull << 20));
    L.off_w_extra = bump(pf_f32 ? (64ull << 20) : (32ull << 20));
    L.off_w_small_f32 = pf_f32 ? bump(3ull << 20) : 0ull;
    L.off_blas_ws = pf_f32 ? 0ull : bump(32ull << 20);

    L.need_sparse_qsa = (cur_pos + batch > indexer_budget);
    L.sparse_scores_stride = L.need_sparse_qsa
        ? ((cur_pos + batch) / S::kIdxCompressRatio + 16u)
        : 0u;
    // Phase 13B: Sub-tile d_t_idx_scores to 64 rows past 128K (256 -> 64 MiB at 1M, saving 114 slots!)
    // while keeping T=256 completely untouched at <= 128K (0.00% small-job tax).
    L.idx_score_rows = L.need_sparse_qsa
        ? (((cur_pos + batch) > 131072u) ? std::min<uint32_t>(T, 64u) : T)
        : 0u;
    L.off_t_idx_scores = L.need_sparse_qsa
        ? bump(static_cast<uint64_t>(L.idx_score_rows) * L.sparse_scores_stride * sizeof(float))
        : 0u;
    L.off_t_idx_cells = L.need_sparse_qsa
        ? bump(static_cast<uint64_t>(T) * indexer_budget * sizeof(int32_t))
        : 0u;

    L.total_bytes = b_off;
    L.n_borrow_slots = static_cast<uint32_t>((b_off + expert_slot_bytes - 1ull) / expert_slot_bytes);
    return L;
}

float read_prefill_cpu_share_env() {
    if (const char* env_cs = std::getenv("EXTENSA_PREFILL_CPU_SHARE"); env_cs && env_cs[0] != '\0') {
        char* end = nullptr;
        const float v = std::strtof(env_cs, &end);
        if (end != env_cs && *end == '\0' && std::isfinite(v)) {
            return std::clamp(v, 0.0f, 1.0f);
        }
    }
    return -1.0f;  // auto-tune
}

uint32_t read_prefill_max_batch_env() {
    if (const char* env_mb = std::getenv("EXTENSA_MAX_PREFILL_BATCH"); env_mb && env_mb[0] != '\0') {
        const int v = std::atoi(env_mb);
        if (v >= 256) {
            return std::min<uint32_t>(static_cast<uint32_t>(v), PrefillMegaBatchPlan::kHardMaxBatch);
        }
    }
    return PrefillMegaBatchPlan::kHardMaxBatch;
}

}  // namespace

PrefillMegaBatchPlan compute_prefill_megabatch_plan(uint32_t requested_batch,
                                                    uint32_t active_expert_slots,
                                                    uint32_t cur_pos,
                                                    uint32_t indexer_budget,
                                                    uint32_t drafter_window,
                                                    uint32_t drafter_num_taps,
                                                    bool hybrid_cpu_enabled,
                                                    uint32_t max_batch_cap,
                                                    bool pf_f32,
                                                    uint64_t expert_slot_bytes) {
    PrefillMegaBatchPlan plan{};
    const uint32_t cap = std::min<uint32_t>(max_batch_cap, PrefillMegaBatchPlan::kHardMaxBatch);
    const uint32_t req = std::min<uint32_t>(requested_batch, cap);
    if (req == 0u || active_expert_slots <= 64u) return plan;

    const uint32_t hard_max_borrow = active_expert_slots - 64u;
    // Preserve at least 25% of VRAM expert slots (min 64) when sizing large >4K mega-batches
    // so warm resident hits remain high while streaming cold experts once!
    const uint32_t soft_min_keep = std::max<uint32_t>(64u, active_expert_slots / 4u);
    const uint32_t soft_max_borrow = (active_expert_slots > soft_min_keep) ? (active_expert_slots - soft_min_keep) : hard_max_borrow;

    auto preferred_stage_bufs = [&](uint32_t b) -> uint32_t {
        // Keep stage buffers <= 4 for large >= 4K batches so 64 extra hot experts stay resident in VRAM
        // (saves 64 misses/layer + 64 slot restores while 4x32=128 staged experts still saturate PCIe!).
        if (hybrid_cpu_enabled || b >= 4096u) {
            return (b >= 1024u && active_expert_slots >= 768u) ? 4u : 2u;
        }
        if (b >= 2048u && active_expert_slots >= 1280u) return 6u;
        if (b >= 1024u && active_expert_slots >= 768u) return 4u;
        return 2u;
    };

    auto try_fit = [&](uint32_t b, uint32_t borrow_limit, PrefillVramLayout& out_lay) -> bool {
        const uint32_t pref = preferred_stage_bufs(b);
        const uint32_t candidates[3] = {pref, (pref > 4u) ? 4u : 2u, 2u};
        for (uint32_t ci = 0u; ci < 3u; ++ci) {
            const uint32_t nsb = candidates[ci];
            if (ci > 0u && nsb == candidates[ci - 1u]) continue;
            const PrefillVramLayout lay = compute_prefill_vram_layout(
                b, nsb, cur_pos, indexer_budget, drafter_window, drafter_num_taps, pf_f32, expert_slot_bytes);
            if (lay.n_borrow_slots <= borrow_limit) {
                out_lay = lay;
                return true;
            }
        }
        return false;
    };

    PrefillVramLayout chosen{};
    // 1. Try the full requested batch within soft headroom (for >4K) or hard headroom (for <=4K)
    const uint32_t req_limit = (req > 4096u) ? soft_max_borrow : hard_max_borrow;
    if (try_fit(req, req_limit, chosen)) {
        plan.mega_batch = req;
        plan.dense_tile = chosen.T;
        plan.n_stage_bufs = chosen.n_stage_bufs;
        plan.n_borrow_slots = chosen.n_borrow_slots;
        plan.borrow_bytes = chosen.total_bytes;
        return plan;
    }

    // 2. Binary search the largest batch <= req that fits in soft_max_borrow (then hard_max_borrow if < 1024)
    auto search_max_batch = [&](uint32_t limit, uint32_t& out_b, PrefillVramLayout& out_lay) -> bool {
        if (!try_fit(1u, limit, out_lay)) return false;
        uint32_t lo = 1u;
        uint32_t hi = req;
        PrefillVramLayout best_lay = out_lay;
        uint32_t best_b = 1u;
        while (lo <= hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1);
            PrefillVramLayout cand{};
            if (try_fit(mid, limit, cand)) {
                best_b = mid;
                best_lay = cand;
                lo = mid + 1u;
            } else {
                hi = mid - 1u;
            }
        }
        // Align large split chunks down to clean 256-token dense tile boundaries when splitting
        if (best_b < req && best_b >= 512u) {
            const uint32_t aligned = best_b & ~255u;
            if (aligned >= 256u && try_fit(aligned, limit, best_lay)) {
                best_b = aligned;
            }
        }
        out_b = best_b;
        out_lay = best_lay;
        return true;
    };

    uint32_t best_b = 0u;
    if (search_max_batch(soft_max_borrow, best_b, chosen) && best_b >= 1024u) {
        plan.mega_batch = best_b;
        plan.dense_tile = chosen.T;
        plan.n_stage_bufs = chosen.n_stage_bufs;
        plan.n_borrow_slots = chosen.n_borrow_slots;
        plan.borrow_bytes = chosen.total_bytes;
        return plan;
    }
    if (search_max_batch(hard_max_borrow, best_b, chosen)) {
        plan.mega_batch = best_b;
        plan.dense_tile = chosen.T;
        plan.n_stage_bufs = chosen.n_stage_bufs;
        plan.n_borrow_slots = chosen.n_borrow_slots;
        plan.borrow_bytes = chosen.total_bytes;
    }
    return plan;
}

PrefillMoeSplit plan_prefill_moe_split(const uint32_t* sorted_miss_cnts,
                                       uint32_t n_miss,
                                       uint32_t batch,
                                       uint32_t resident_pairs,
                                       float env_cpu_share,
                                       bool fp4_tc_active,
                                       bool experts_pinned,
                                       float s57_cpu_pace) {
    PrefillMoeSplit out{};
    if (n_miss == 0u || batch == 0u || sorted_miss_cnts == nullptr) return out;
    uint32_t total_miss_pairs = 0u;
    for (uint32_t i = 0u; i < n_miss; ++i) total_miss_pairs += sorted_miss_cnts[i];
    out.gpu_experts = n_miss;
    out.gpu_pairs = total_miss_pairs;

    if (env_cpu_share == 0.0f) return out;
    if (env_cpu_share > 0.0f) {
        const float pace = std::clamp(s57_cpu_pace, PrefillS57Pacer::kMinScale, PrefillS57Pacer::kMaxScale);
        const float clamped = std::clamp(env_cpu_share * pace, 0.0f, 1.0f);
        const uint32_t want = static_cast<uint32_t>(std::lround(static_cast<double>(n_miss) * clamped));
        const uint32_t n_cpu = std::min<uint32_t>(n_miss, want);
        uint32_t c_pairs = 0u;
        for (uint32_t i = 0u; i < n_cpu; ++i) c_pairs += sorted_miss_cnts[i];
        out.cpu_experts = n_cpu;
        out.gpu_experts = n_miss - n_cpu;
        out.cpu_pairs = c_pairs;
        out.gpu_pairs = total_miss_pairs - c_pairs;
        return out;
    }

    // Calibrated auto-tuned split:
    // - On pinned RAM + Blackwell FP4 TC at batch >= 1024, GPU MoE runs at ~70-100+ TFLOPS and 4x32=128 missed experts
    //   prefetch asynchronously during dense compute at ~24 GB/s; offloading low-multiplicity misses to CPU adds a
    //   2-way activation PCIe round-trip (BF16 D2H + FP16 H2D), steals 1 prefetch stage buffer (-32 free prefetched
    //   experts), and contends on host DDR5 with PCIe DMA. Keep 100% of misses on GPU in auto mode!
    // - On pageable/mmap host RAM (no async top-of-layer prefetch overlap, slower ~11 GB/s PCIe), offload up to 50%
    //   of low-multiplicity misses to CPU (budget_frac = 0.85), paced dynamically by Stage 57 closed-loop feedback.
    // - On pinned RAM without FP4 TC at large batches (>2048), cap CPU at <=25% of misses (<=48 experts) with strict
    //   0.55x wall-time headroom AND require saved weight bytes >= 1.5x the FP16 output H2D bytes.
    if (experts_pinned && fp4_tc_active && batch >= 1024u) {
        return out;
    }
    const double pace = static_cast<double>(
        std::clamp(s57_cpu_pace, PrefillS57Pacer::kMinScale, PrefillS57Pacer::kMaxScale));
    const bool pinned_large = experts_pinned && (batch > 2048u);
    const uint32_t max_cpu_exps = pinned_large
                                      ? std::min<uint32_t>(n_miss / 4u, 48u)
                                      : std::max<uint32_t>(1u, (n_miss + 1u) / 2u);
    const double gpu_ms_per_pair = fp4_tc_active ? 0.00010 : 0.00048;
    const double pcie_ms_per_exp = experts_pinned ? 0.068 : 0.145;
    const double budget_frac = std::clamp((pinned_large ? 0.55 : (experts_pinned ? 0.70 : 0.85)) * pace, 0.12, 1.15);
    const double cpu_base_ms = 0.0004 * static_cast<double>(batch);

    uint32_t best_cpu = 0u;
    uint32_t best_cpu_pairs = 0u;
    uint32_t run_cpu_pairs = 0u;
    for (uint32_t i = 0u; i < max_cpu_exps; ++i) {
        run_cpu_pairs += sorted_miss_cnts[i];
        const uint32_t c_exps = i + 1u;
        const uint32_t g_exps = n_miss - c_exps;
        const uint32_t g_pairs = resident_pairs + (total_miss_pairs - run_cpu_pairs);

        const double est_cpu_ms = cpu_base_ms + 0.055 * static_cast<double>(c_exps) +
                                  0.0042 * static_cast<double>(run_cpu_pairs);
        const double est_pcie_ms = pcie_ms_per_exp * static_cast<double>(g_exps);
        const double est_gpu_comp_ms = 0.012 * static_cast<double>(g_exps) +
                                       gpu_ms_per_pair * static_cast<double>(g_pairs);
        const double est_gpu_ms = std::max(est_pcie_ms, est_gpu_comp_ms);
        if (est_cpu_ms <= est_gpu_ms * budget_frac) {
            best_cpu = c_exps;
            best_cpu_pairs = run_cpu_pairs;
        } else {
            break;
        }
    }

    // On pinned RAM, require saved weight PCIe bytes to comfortably exceed the FP16 activation H2D copy.
    if (experts_pinned && best_cpu > 0u && batch > 512u) {
        const uint64_t saved_weight_bytes = static_cast<uint64_t>(best_cpu) * Qwen4A3BShape::kExpertSlotBytes;
        const uint64_t act_h2d_bytes = static_cast<uint64_t>(batch) * Qwen4A3BShape::kHiddenSize * sizeof(uint16_t);
        const uint64_t min_saved = pinned_large ? (act_h2d_bytes * 3ull / 2ull) : (act_h2d_bytes * 5ull / 4ull);
        if (saved_weight_bytes < min_saved) {
            best_cpu = 0u;
            best_cpu_pairs = 0u;
        }
    }

    out.cpu_experts = best_cpu;
    out.gpu_experts = n_miss - best_cpu;
    out.cpu_pairs = best_cpu_pairs;
    out.gpu_pairs = total_miss_pairs - best_cpu_pairs;
    return out;
}


// Safety net for >4K chunked prefill: streams any deferred low-water tail slots back from host
// so cancellation / error / fallback / reset exits never leave scratch-overwritten "resident" slots.
bool Qwen4Engine::flush_deferred_borrowed_slots(std::string& err) {
    if (promo_deferred_pos_ < promo_deferred_.size() && !promo_submit_gated(0u, /*all=*/true, err)) return false;
    if (deferred_active_slots_ == 0xFFFFFFFFu) return true;
    if (deferred_active_slots_ >= active_expert_slots_) {
        deferred_active_slots_ = 0xFFFFFFFFu;
        return true;
    }
    const uint8_t* host_base = w_->pinned_experts.host_base();
    uint8_t* cache_base = w_->expert_cache_vram.base();
    const uint64_t slot_bytes = w_->expert_layout.slot_bytes;
    const bool file_backed = w_->pinned_experts.is_file_backed();
    if (host_base == nullptr || cache_base == nullptr) {
        deferred_active_slots_ = 0xFFFFFFFFu;
        return true;
    }
    if (!cuda_stream_sync(stream_, err)) return false;
    arm_probe_pending_ = false;  // stream_ synced; ev_arm_start_/end_ free for Stage 57 prefill pacing
    if (!cuda_stream_sync(copy_stream_, err)) return false;
    for (uint32_t s = deferred_active_slots_; s < active_expert_slots_; ++s) {
        const int32_t gid = slot_to_expert_[s];
        if (gid < 0) continue;
        const uint64_t exp_off = static_cast<uint64_t>(gid) * slot_bytes;
        if (file_backed) {
            w_->pinned_experts.advise_willneed(exp_off, slot_bytes);
        }
        uint8_t* dst = cache_base + static_cast<uint64_t>(s) * slot_bytes;
        if (!w_->pinned_experts.copy_h2d_async(dst, exp_off, slot_bytes, copy_stream_, err)) return false;
    }
    device_expert_map_dirty_ = true;
    deferred_active_slots_ = 0xFFFFFFFFu;
    return cuda_stream_sync(copy_stream_, err);
}

bool Qwen4Engine::forward_prefill_gpu(const int32_t* token_ids,
                                      uint32_t batch,
                                      bool compute_last_logits,
                                      std::string& err,
                                      CancelCheck cancel,
                                      bool* out_cancelled,
                                      const uint16_t* vision_embs_bf16,
                                      uint32_t* vision_cursor,
                                      uint32_t vision_emb_count,
                                      const int32_t* d_mrope_pos3d_all,
                                      bool defer_restore) {
    using S = Qwen4A3BShape;
    if (!ple_anchor_prefetch_wait(err)) return false;
    constexpr uint32_t kMaxMegaBatch = PrefillMegaBatchPlan::kHardMaxBatch;
    constexpr uint32_t kStageHalf = PrefillMegaBatchPlan::kStageHalf;
    constexpr uint32_t kMaxStageBufs = PrefillMegaBatchPlan::kMaxStageBufs;
    constexpr uint32_t kMaxWavePairs = PrefillMegaBatchPlan::kMaxWavePairs;

    auto flush_ignore = [&]() {
        std::string ferr;
        (void) flush_deferred_borrowed_slots(ferr);
    };

    if (out_cancelled) *out_cancelled = false;
    if (batch == 0) return true;
    if (cancel.is_cancelled()) {
        if (out_cancelled) *out_cancelled = true;
        err = "cancelled";
        flush_ignore();
        return false;
    }
    if (batch > kMaxMegaBatch) {
        err = "forward_prefill_gpu batch exceeds kMaxMegaBatch";
        flush_ignore();
        return false;
    }
    if (pos_ < 0 || static_cast<uint32_t>(pos_) + batch > max_ctx_) {
        err = "context length exceeded in forward_prefill_gpu";
        flush_ignore();
        return false;
    }
    if (drafter_ && drafter_->has_pending_commit()) {
        if (!drafter_->flush_pending_commit(stream_, err)) {
            flush_ignore();
            return false;
        }
    }

    const auto pf_setup_t0 = std::chrono::steady_clock::now();

    // Phase 14C master toggle (default ON; EXTENSA_PREFILL_V2=0 restores exact v0.6.0 path for paired A/B/B/A).
    const bool prefill_v2 = []() {
        const char* env = std::getenv("EXTENSA_PREFILL_V2");
        return !(env != nullptr && env[0] == '0' && env[1] == '\0');
    }();
    const bool hc_v2 = prefill_v2 && []() {
        const char* env = std::getenv("EXTENSA_HC_V2");
        return !(env != nullptr && env[0] == '0' && env[1] == '\0');
    }();
    const bool restore_overlap_v2 = prefill_v2 && []() {
        const char* env = std::getenv("EXTENSA_RESTORE_OVERLAP");
        return !(env != nullptr && env[0] == '0' && env[1] == '\0');
    }();

    // Phase 14C: Validate tokens & launch async PLE NVMe fetch IMMEDIATELY at top of forward_prefill_gpu so it
    // overlaps with ALL of setup (stream syncs, KV page alloc, pinned alloc, embed H2D) + Layer 0!
    // Uses local copies of prev_tok1_/prev_tok2_ so any fallback to forward_chunk leaves member state untouched.
    std::vector<uint64_t> ple_rows;
    int32_t next_prev_tok1 = prev_tok1_;
    int32_t next_prev_tok2 = prev_tok2_;
    bool ple_fetch_ok = false;
    double ple_fetch_ms = 0.0;
    std::string ple_fetch_err;
    std::thread ple_fetch_thread;
    std::thread bounce_pref_thread;
    bool bounce_pref_ok = true;
    std::string bounce_pref_err;
    struct PrefillThreadJoinGuard {
        std::thread& t_ple;
        std::thread& t_bounce;
        ~PrefillThreadJoinGuard() {
            if (t_bounce.joinable()) t_bounce.join();
            if (t_ple.joinable()) t_ple.join();
        }
    } prefill_join_guard{ple_fetch_thread, bounce_pref_thread};

    auto start_ple_async = [&]() -> bool {
        ple_rows.resize(static_cast<size_t>(batch) * S::kPleNumHeads);
        next_prev_tok1 = prev_tok1_;
        next_prev_tok2 = prev_tok2_;
        for (uint32_t t = 0; t < batch; ++t) {
            const int32_t tok = token_ids[t];
            if (tok < 0 || static_cast<uint32_t>(tok) >= S::kVocabSize) {
                err = "token_id out of vocab range: " + std::to_string(tok);
                return false;
            }
            compute_ple_row_ids(tok, next_prev_tok1, next_prev_tok2, w_->ple,
                                ple_rows.data() + static_cast<size_t>(t) * S::kPleNumHeads);
            next_prev_tok2 = next_prev_tok1;
            next_prev_tok1 = tok;
        }
        const size_t ple_mega_bytes = static_cast<size_t>(batch) * S::kPleEmbedDim;
        if (ple_mega_buf_.size() < ple_mega_bytes) ple_mega_buf_.resize(ple_mega_bytes);
        ple_fetch_ok = false;
        ple_fetch_err.clear();
        // Reuse the rows chunk N-1 prefetched for us when their row ids match the head of this chunk.
        uint32_t pf_use = 0;
        ple_prefetch_join();
        if (ple_pf_n_ > 0u && ple_pf_ok_) {
            const uint32_t n = std::min(ple_pf_n_, batch);
            if (std::memcmp(ple_pf_rows_.data(), ple_rows.data(), static_cast<size_t>(n) * S::kPleNumHeads * sizeof(uint64_t)) == 0) {
                pf_use = n;
            }
        }
        ple_pf_n_ = 0u;
        if (pf_use > 0u) {
            std::memcpy(ple_mega_buf_.data(), ple_pf_buf_.data(), static_cast<size_t>(pf_use) * S::kPleEmbedDim);
        }
        ple_fetch_thread = std::thread([&, pf_use]() {
            const auto tf0 = std::chrono::steady_clock::now();
            ple_fetch_ok = (pf_use >= batch) ||
                           fetch_ple_batch_with_cache(ple_rows.data() + static_cast<size_t>(pf_use) * S::kPleNumHeads,
                                                      batch - pf_use,
                                                      ple_mega_buf_.data() + static_cast<size_t>(pf_use) * S::kPleEmbedDim,
                                                      ple_fetch_err);
            ple_fetch_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf0).count();
        });
        return true;
    };

    if (prefill_v2) {
        if (!start_ple_async()) {
            flush_ignore();
            return false;
        }
    }

    // Drain any in-flight overlapped state commit & LRFU promotions & ensure stream_ is done with tail expert slots before borrowing them!
    if (!sync_commit_stream(err)) { flush_ignore(); return false; }
    if (!drain_round_promotions(/*blocking=*/true, err)) { flush_ignore(); return false; }
    if (!cuda_stream_sync(copy_stream_, err)) { flush_ignore(); return false; }
    for (auto& ps : promo_ring_) {
        if (ps.active) {
            if (ps.vram_slot < active_expert_slots_) {
                slot_to_expert_[ps.vram_slot] = static_cast<int32_t>(ps.expert_gid);
                expert_to_slot_[ps.expert_gid] = static_cast<int32_t>(ps.vram_slot);
                heap_push(ps.vram_slot);
            }
            ps.active = false;
        }
    }
    if (!cuda_stream_sync(stream_, err)) return false;
    arm_probe_pending_ = false;  // stream_ synced; ev_arm_start_/end_ free for Stage 57 prefill pacing

    // Ensure KV pages for this chunk only so active_expert_slots_ reflects final borrowable VRAM
    // without pre-allocating empty future pages across a multi-chunk 512K-1M prompt!
    if (!ensure_kv_pages(static_cast<uint32_t>(pos_) + batch, err)) {
        flush_ignore();
        return false;
    }
    if (deferred_active_slots_ != 0xFFFFFFFFu && deferred_active_slots_ > active_expert_slots_) {
        deferred_active_slots_ = active_expert_slots_;
    }

    const bool pf_f32 = blas_.is_sm61();
    const float env_cpu_share = read_prefill_cpu_share_env();
    const bool experts_pinned = w_->pinned_experts.is_pinned() || w_->pinned_experts.is_partially_pinned();
    const bool auto_disable_hybrid_pinned_fp4 =
        (env_cpu_share < 0.0f) && !pf_f32 && (batch >= 1024u) &&
        w_->pinned_experts.is_pinned() && ops::prefill_fp4_tc_enabled();
    const bool has_sc6_outliers = (w_->sc6_outlier_count > 0u);
    const uint32_t hybrid_min_batch = (env_cpu_share > 0.0f) ? 96u : 256u;
    bool hybrid_cpu_enabled = (env_cpu_share != 0.0f) && !auto_disable_hybrid_pinned_fp4 &&
                              (cpu_pool_.num_threads() > 0u) &&
                              (w_->pinned_experts.host_base() != nullptr) && (batch >= hybrid_min_batch);
    const bool need_cpu_bufs = hybrid_cpu_enabled || has_sc6_outliers;
    if (need_cpu_bufs && h_prefill_cpu_cap_toks_ < batch) {
        const uint64_t each_bytes = static_cast<uint64_t>(batch) * S::kHiddenSize * sizeof(uint16_t);
        uint64_t mem_tot = 0, mem_avail = 0, swap_free = 0;
        compat::query_host_mem_bytes(mem_tot, mem_avail, swap_free);
        if (!has_sc6_outliers && mem_avail < each_bytes * 2ull + (1ull << 30)) {
            hybrid_cpu_enabled = false;
        } else {
            if (h_prefill_cpu_mixed_) {
                cuda_free_pinned_small(h_prefill_cpu_mixed_);
                h_prefill_cpu_mixed_ = nullptr;
            }
            if (h_prefill_cpu_out_) {
                cuda_free_pinned_small(h_prefill_cpu_out_);
                h_prefill_cpu_out_ = nullptr;
            }
            h_prefill_cpu_cap_toks_ = 0u;
            void* pm = nullptr;
            void* po = nullptr;
            std::string perr;
            if (alloc_pinned_small_dyn(pm, each_bytes, perr) && alloc_pinned_small_dyn(po, each_bytes, perr)) {
                h_prefill_cpu_mixed_ = static_cast<uint16_t*>(pm);
                h_prefill_cpu_out_ = static_cast<uint16_t*>(po);
                h_prefill_cpu_cap_toks_ = batch;
            } else {
                if (pm) cuda_free_pinned_small(pm);
                if (po) cuda_free_pinned_small(po);
                hybrid_cpu_enabled = false;
            }
        }
    }

    const auto& el = w_->expert_layout;
    const uint32_t NT = drafter_ ? static_cast<uint32_t>(drafter_->config().target_layer_ids.size()) : 0u;
    const uint32_t drafter_win = drafter_ ? drafter_->config().sliding_window : 0u;
    const uint32_t n_slots = active_expert_slots_;
    const PrefillMegaBatchPlan plan = compute_prefill_megabatch_plan(
        batch, n_slots, static_cast<uint32_t>(pos_), w_->config.indexer_budget,
        drafter_win, NT, hybrid_cpu_enabled, kMaxMegaBatch, pf_f32, el.slot_bytes);

    if (plan.mega_batch < batch || plan.n_borrow_slots + 64u > n_slots ||
        (w_->pinned_experts.host_base() == nullptr && n_slots >= S::kTotalExperts &&
         plan.n_borrow_slots > n_slots - S::kTotalExperts)) {
        // Fallback to standard chunked prefill if VRAM expert pool is tiny (join early PLE thread & flush deferred tail first).
        if (ple_fetch_thread.joinable()) ple_fetch_thread.join();
        if (!flush_deferred_borrowed_slots(err)) return false;
        uint32_t off = 0;
        while (off < batch) {
            if (cancel.is_cancelled()) {
                if (out_cancelled) *out_cancelled = true;
                err = "cancelled";
                return false;
            }
            const uint32_t c = std::min<uint32_t>(kMaxDecodeChunk, batch - off);
            if (!forward_chunk(token_ids + off, c, (off + c == batch) && compute_last_logits, err,
                               false, false, nullptr, nullptr, nullptr, 0u, 0u,
                               vision_embs_bf16, vision_cursor, vision_emb_count, d_mrope_pos3d_all)) return false;
            off += c;
        }
        return true;
    }

    const PrefillVramLayout L = compute_prefill_vram_layout(
        batch, plan.n_stage_bufs, static_cast<uint32_t>(pos_), w_->config.indexer_budget, drafter_win, NT, pf_f32, el.slot_bytes);
    const uint32_t T = L.T;
    const uint32_t n_stage_bufs = L.n_stage_bufs;
    const uint32_t keep_taps = L.keep_taps;
    const uint32_t tap_start = batch - keep_taps;
    const uint32_t total_pairs_cap = L.total_pairs_cap;
    const uint32_t n_borrow = L.n_borrow_slots;
    const bool need_sparse_qsa = L.need_sparse_qsa;
    const uint32_t sparse_scores_stride = L.sparse_scores_stride;
    const uint32_t idx_score_rows = L.idx_score_rows;
    const uint64_t meta_slots_off = L.meta_slots_off;
    const uint64_t meta_uoff_off = L.meta_uoff_off;
    const uint64_t meta_ucnt_off = L.meta_ucnt_off;
    const uint64_t meta_ptok_off = L.meta_ptok_off;
    const uint64_t meta_pw_off = L.meta_pw_off;
    const uint64_t meta_total_bytes = L.meta_total_bytes;

    // Dynamically size pinned host scratch for double-buffered embed/PLE + up to 16K router & MoE metadata!
    uint64_t hp_off = 0u;
    auto hp_bump = [&](uint64_t bytes) -> uint64_t {
        hp_off = (hp_off + 255ull) & ~255ull;
        const uint64_t r = hp_off;
        hp_off += bytes;
        return r;
    };
    const uint64_t hp_emb0 = hp_bump(static_cast<uint64_t>(T) * S::kHiddenSize * sizeof(uint16_t));
    const uint64_t hp_emb1 = hp_bump(static_cast<uint64_t>(T) * S::kHiddenSize * sizeof(uint16_t));
    const uint64_t hp_ple0 = hp_bump(static_cast<uint64_t>(T) * S::kPleEmbedDim);
    const uint64_t hp_ple1 = hp_bump(static_cast<uint64_t>(T) * S::kPleEmbedDim);
    const uint64_t hp_ids = hp_bump(static_cast<uint64_t>(total_pairs_cap) * sizeof(int32_t));
    const uint64_t hp_w = hp_bump(static_cast<uint64_t>(total_pairs_cap) * sizeof(float));
    const uint64_t hp_meta = hp_bump(meta_total_bytes);
    const uint64_t hp_need = (hp_off + 4095ull) & ~4095ull;
    if (!h_mega_pinned_ || h_mega_pinned_bytes_ < hp_need) {
        if (h_mega_pinned_) {
            cuda_free_pinned_small(h_mega_pinned_);
            h_mega_pinned_ = nullptr;
            h_mega_pinned_bytes_ = 0;
        }
        if (!alloc_pinned_small_dyn(h_mega_pinned_, hp_need, err)) {
            flush_ignore();
            return false;
        }
        h_mega_pinned_bytes_ = hp_need;
    }
    auto* hp = static_cast<uint8_t*>(h_mega_pinned_);
    uint16_t* h_emb_bufs[2] = {reinterpret_cast<uint16_t*>(hp + hp_emb0), reinterpret_cast<uint16_t*>(hp + hp_emb1)};
    uint8_t* h_ple_bufs[2] = {hp + hp_ple0, hp + hp_ple1};
    auto* h_ids = reinterpret_cast<int32_t*>(hp + hp_ids);
    auto* h_w = reinterpret_cast<float*>(hp + hp_w);
    auto* h_meta = hp + hp_meta;
    auto* h_all_slots = reinterpret_cast<const uint8_t**>(h_meta + meta_slots_off);
    auto* h_all_uoff = reinterpret_cast<uint32_t*>(h_meta + meta_uoff_off);
    auto* h_all_ucnt = reinterpret_cast<uint32_t*>(h_meta + meta_ucnt_off);
    auto* h_all_ptok = reinterpret_cast<uint32_t*>(h_meta + meta_ptok_off);
    auto* h_all_pw = reinterpret_cast<float*>(h_meta + meta_pw_off);

    // >4K deferred-restore low-water mark: a previous chunk may have left tail slots overwritten
    // with scratch while slot_to_expert_ still maps them. Clamp residency to the low-water line
    // until the final restore refills the whole range; place this chunk's scratch at its own borrow tail.
    const uint32_t active_slots = std::min(n_slots - n_borrow, deferred_active_slots_);
    const uint32_t eff_borrow = n_slots - active_slots;
    uint8_t* cache_base = w_->expert_cache_vram.base();
    const uint8_t* host_base = w_->pinned_experts.host_base();
    uint8_t* borrow_base = cache_base + static_cast<uint64_t>(n_slots - n_borrow) * el.slot_bytes;
    // --expert-store mmap maps experts with MADV_RANDOM; bulk H2D copies below queue readahead first.
    const bool file_backed_experts = w_->pinned_experts.is_file_backed();

    uint8_t* d_stage[kMaxStageBufs]{};
    for (uint32_t s = 0u; s < n_stage_bufs; ++s) d_stage[s] = borrow_base + L.off_stage[s];
    auto* d_m_R = reinterpret_cast<float*>(borrow_base + L.off_R);
    auto* d_m_mixed = reinterpret_cast<float*>(borrow_base + L.off_mixed);
    auto* d_m_mixed_bf16 = reinterpret_cast<uint16_t*>(borrow_base + L.off_mixed_16);
    auto* d_m_mixed_f16 = d_m_mixed_bf16;  // Disjoint lifetime: BF16 for dense/router/shared, FP16 for MoE!
    auto* d_m_block_out = reinterpret_cast<float*>(borrow_base + L.off_block_out);
    auto* d_m_shared_out = reinterpret_cast<float*>(borrow_base + L.off_shared_out);
    auto* d_m_shared_gate = reinterpret_cast<float*>(borrow_base + L.off_shared_gate);
    auto* d_m_hc_inject = reinterpret_cast<float*>(borrow_base + L.off_hc_inject);
    auto* d_m_router_ids = reinterpret_cast<int32_t*>(borrow_base + L.off_router_ids);
    auto* d_m_router_w = reinterpret_cast<float*>(borrow_base + L.off_router_w);
    auto* d_m_moe_inter = reinterpret_cast<float*>(borrow_base + L.off_moe_inter);
    uint8_t* d_m_g_meta = borrow_base + L.off_g_meta;
    auto* d_all_slots = reinterpret_cast<const uint8_t**>(d_m_g_meta + meta_slots_off);
    auto* d_all_uoff = reinterpret_cast<uint32_t*>(d_m_g_meta + meta_uoff_off);
    auto* d_all_ucnt = reinterpret_cast<uint32_t*>(d_m_g_meta + meta_ucnt_off);
    auto* d_all_ptok = reinterpret_cast<uint32_t*>(d_m_g_meta + meta_ptok_off);
    auto* d_all_pw = reinterpret_cast<float*>(d_m_g_meta + meta_pw_off);
    auto* d_m_taps = keep_taps > 0 ? reinterpret_cast<float*>(borrow_base + L.off_taps) : nullptr;

    auto* d_t_emb = reinterpret_cast<uint16_t*>(borrow_base + L.off_t_emb);
    auto* d_t_ple = borrow_base + L.off_t_ple;
    auto* d_t_xn = reinterpret_cast<float*>(borrow_base + L.off_t_xn);
    auto* d_t_hc_lo = reinterpret_cast<float*>(borrow_base + L.off_t_hc_lo);
    auto* d_t_hc_gate = reinterpret_cast<float*>(borrow_base + L.off_t_hc_gate);
    auto* d_t_tmp8192 = reinterpret_cast<float*>(borrow_base + L.off_t_tmp8192);
    auto* d_t_tmp4096 = reinterpret_cast<float*>(borrow_base + L.off_t_tmp4096);
    auto* d_t_tmp2048 = reinterpret_cast<float*>(borrow_base + L.off_t_tmp2048);
    auto* d_t_tmp512 = reinterpret_cast<float*>(borrow_base + L.off_t_tmp512);
    auto* d_t_tmp512_b = reinterpret_cast<float*>(borrow_base + L.off_t_tmp512_b);
    auto* d_t_tmp512_c = reinterpret_cast<float*>(borrow_base + L.off_t_tmp512_c);
    auto* d_t_small_a = reinterpret_cast<float*>(borrow_base + L.off_t_small_a);
    auto* d_t_small_b = reinterpret_cast<float*>(borrow_base + L.off_t_small_b);
    auto* d_t_x_bf16 = pf_f32 ? nullptr : reinterpret_cast<uint16_t*>(borrow_base + L.off_t_x_bf16);
    auto* d_w_bf16_primary = reinterpret_cast<uint16_t*>(borrow_base + L.off_w_primary);
    auto* d_w_bf16_extra = reinterpret_cast<uint16_t*>(borrow_base + L.off_w_extra);
    auto* d_w_f32_primary = reinterpret_cast<float*>(borrow_base + L.off_w_primary);
    auto* d_w_f32_extra = reinterpret_cast<float*>(borrow_base + L.off_w_extra);
    auto* d_w_small_f32 = pf_f32 ? reinterpret_cast<float*>(borrow_base + L.off_w_small_f32) : nullptr;
    auto* d_m_x_q8 = reinterpret_cast<uint8_t*>(borrow_base + L.off_mixed_16);
    const size_t m_x_q8_bytes = ((static_cast<size_t>(batch) * S::kHiddenSize) + 255ull) & ~255ull;
    auto* d_m_x_sc = reinterpret_cast<float*>(borrow_base + L.off_mixed_16 + m_x_q8_bytes);
    auto* d_m_inter_q8 = reinterpret_cast<uint8_t*>(borrow_base + L.off_moe_inter);
    const size_t m_inter_q8_bytes = ((static_cast<size_t>(kMaxWavePairs) * S::kMoeInter) + 255ull) & ~255ull;
    auto* d_m_inter_sc = reinterpret_cast<float*>(borrow_base + L.off_moe_inter + m_inter_q8_bytes);
    auto* d_t_idx_scores = need_sparse_qsa ? reinterpret_cast<float*>(borrow_base + L.off_t_idx_scores) : nullptr;
    auto* d_t_idx_cells = need_sparse_qsa ? reinterpret_cast<int32_t*>(borrow_base + L.off_t_idx_cells) : nullptr;

    // Bind borrowed 32 MiB cuBLASLt workspace on sm_80+ (0 bytes on sm_61; detached unconditionally in restore_borrowed_slots!)
    if (!blas_.set_workspace(pf_f32 ? nullptr : (borrow_base + L.off_blas_ws), pf_f32 ? 0ull : (32ull << 20), err)) {
        flush_ignore();
        return false;
    }

    // Stage 4 C2: Track per-expert prompt hits separately so long prefills never poison expert_lrfu_ scale,
    // and seed the n_borrow restored tail slots with the hottest prompt experts at 0 ms extra TTFT!
    std::vector<float> prompt_hits(S::kTotalExperts, 0.0f);

    // Guarantee borrowed tail expert slots are ALWAYS restored (or prompt-seeded!) and blas_ workspace detached!
    auto restore_borrowed_slots = [&](std::string& rerr, bool apply_prompt_seed) -> bool {
        if (!sync_commit_stream(rerr)) {
            std::string berr;
            (void) blas_.set_workspace(nullptr, 0, berr);
            return false;
        }
        if (!cuda_stream_sync(stream_, rerr)) {
            std::string berr;
            (void) blas_.set_workspace(nullptr, 0, berr);
            return false;
        }
        if (!cuda_stream_sync(copy_stream_, rerr)) {
            std::string berr;
            (void) blas_.set_workspace(nullptr, 0, berr);
            return false;
        }
        if (!blas_.set_workspace(nullptr, 0, rerr)) return false;
        deferred_active_slots_ = 0xFFFFFFFFu;

        if (!apply_prompt_seed) {
            if (file_backed_experts) {
                for (uint32_t s = active_slots; s < n_slots; ++s) {
                    const int32_t gid = slot_to_expert_[s];
                    if (gid >= 0) {
                        w_->pinned_experts.advise_willneed(static_cast<uint64_t>(gid) * el.slot_bytes,
                                                           el.slot_bytes);
                    }
                }
            }
            std::vector<PinnedArena::H2DBatchCopy> restore_copies;
            restore_copies.reserve(n_slots - active_slots);
            for (uint32_t s = active_slots; s < n_slots; ++s) {
                const int32_t gid = slot_to_expert_[s];
                if (gid >= 0) {
                    const uint64_t exp_off = static_cast<uint64_t>(gid) * el.slot_bytes;
                    uint8_t* dst_vram = cache_base + static_cast<uint64_t>(s) * el.slot_bytes;
                    restore_copies.push_back(PinnedArena::H2DBatchCopy{dst_vram, exp_off, el.slot_bytes});
                }
            }
            if (!restore_copies.empty()) {
                if (!w_->pinned_experts.copy_h2d_batch_async(restore_copies.data(), restore_copies.size(), copy_stream_, rerr))
                    return false;
            }
            return cuda_stream_sync(copy_stream_, rerr);
        }

        // Normalize prompt hits and blend with normalized warm/prior LRFU scores (bounded, scale-free!)
        std::vector<float> dump_pre;
        if (residency_dump_file() != nullptr) dump_pre = expert_lrfu_;
        float p_max = 0.0f;
        float w_max = 0.0f;
        for (uint32_t g = 0; g < S::kTotalExperts; ++g) {
            if (prompt_hits[g] > p_max) p_max = prompt_hits[g];
            if (expert_lrfu_[g] > w_max) w_max = expert_lrfu_[g];
        }
        if (p_max > 0.0f) {
            const float alpha = std::min(0.75f, static_cast<float>(batch) / 512.0f);
            const float inv_p = 1.0f / p_max;
            if (w_max > 0.0f) {
                const float inv_w = 1.0f / w_max;
                for (uint32_t g = 0; g < S::kTotalExperts; ++g) {
                    expert_lrfu_[g] = 12.0f * ((1.0f - alpha) * (expert_lrfu_[g] * inv_w) + alpha * (prompt_hits[g] * inv_p));
                }
            } else {
                for (uint32_t g = 0; g < S::kTotalExperts; ++g) {
                    expert_lrfu_[g] = 12.0f * (prompt_hits[g] * inv_p);
                }
            }
            lrfu_inv_decay_ = 1.0;
            rounds_since_prefill_ = 0;
            decode_miss_ema_ = 0.25f;
        }

        // Collect all non-resident candidates sorted descending by blended prompt+warm score.
        // First detach any previously occupied borrowed tail slots [active_slots .. n_slots-1].
        uint32_t borrowed_occupied = 0u;
        for (uint32_t s = active_slots; s < n_slots; ++s) {
            const int32_t old_gid = slot_to_expert_[s];
            if (old_gid >= 0) {
                expert_to_slot_[old_gid] = -1;
                slot_to_expert_[s] = -1;
                ++borrowed_occupied;
            }
        }
        std::vector<uint32_t> cand_nonres;
        cand_nonres.reserve(S::kTotalExperts);
        for (uint32_t g = 0; g < S::kTotalExperts; ++g) {
            if (expert_to_slot_[g] < 0 && !w_->is_expert_cpu_only(g) && expert_lrfu_[g] > 0.0f) cand_nonres.push_back(g);
        }

        if (free_slot_cursor_ < n_slots) {
            // Cold-start / partially-filled cache: NEVER jump free_slot_cursor_ over empty slots!
            // If free_slot_cursor_ overlapped borrowed tail [active_slots..n_slots-1], rewind to active_slots first.
            if (free_slot_cursor_ > active_slots) free_slot_cursor_ = active_slots;
            // Fill up to min(eff_borrow, remaining_free) contiguous slots starting at free_slot_cursor_
            // with the hottest prompt experts (~30 ms), keeping the rest genuinely free for decode!
            const uint32_t fill_n = std::min<uint32_t>({n_slots - free_slot_cursor_, eff_borrow,
                                                        static_cast<uint32_t>(cand_nonres.size())});
            if (fill_n > 0u) {
                std::partial_sort(cand_nonres.begin(), cand_nonres.begin() + fill_n, cand_nonres.end(),
                                  [&](uint32_t a, uint32_t b) { return expert_lrfu_[a] > expert_lrfu_[b]; });
                if (file_backed_experts) {
                    for (uint32_t i = 0u; i < fill_n; ++i) {
                        w_->pinned_experts.advise_willneed(static_cast<uint64_t>(cand_nonres[i]) * el.slot_bytes,
                                                           el.slot_bytes);
                    }
                }
                std::vector<PinnedArena::H2DBatchCopy> fill_copies;
                fill_copies.reserve(fill_n);
                for (uint32_t i = 0u; i < fill_n; ++i) {
                    const uint32_t s = free_slot_cursor_++;
                    const uint32_t gid = cand_nonres[i];
                    slot_to_expert_[s] = static_cast<int32_t>(gid);
                    expert_to_slot_[gid] = static_cast<int32_t>(s);
                    const uint64_t exp_off = static_cast<uint64_t>(gid) * el.slot_bytes;
                    uint8_t* dst_vram = cache_base + static_cast<uint64_t>(s) * el.slot_bytes;
                    fill_copies.push_back(PinnedArena::H2DBatchCopy{dst_vram, exp_off, el.slot_bytes});
                }
                if (!fill_copies.empty()) {
                    if (!w_->pinned_experts.copy_h2d_batch_async(fill_copies.data(), fill_copies.size(), copy_stream_, rerr))
                        return false;
                }
            }
        } else {
            // Full warm cache: refill the eff_borrow borrowed tail slots [active_slots .. n_slots-1]
            // with the top non-resident blended experts (0 ms extra TTFT vs naive restore!).
            const uint32_t want_top = std::min<uint32_t>(static_cast<uint32_t>(cand_nonres.size()), eff_borrow);
            if (want_top > 0u) {
                std::partial_sort(cand_nonres.begin(), cand_nonres.begin() + want_top, cand_nonres.end(),
                                  [&](uint32_t a, uint32_t b) { return expert_lrfu_[a] > expert_lrfu_[b]; });
            }
            if (file_backed_experts) {
                for (uint32_t i = 0u; i < want_top && active_slots + i < n_slots; ++i) {
                    w_->pinned_experts.advise_willneed(static_cast<uint64_t>(cand_nonres[i]) * el.slot_bytes,
                                                       el.slot_bytes);
                }
            }
            uint32_t c_idx = 0u;
            std::vector<PinnedArena::H2DBatchCopy> refill_copies;
            refill_copies.reserve(want_top);
            for (uint32_t s = active_slots; s < n_slots && c_idx < want_top; ++s, ++c_idx) {
                const uint32_t gid = cand_nonres[c_idx];
                slot_to_expert_[s] = static_cast<int32_t>(gid);
                expert_to_slot_[gid] = static_cast<int32_t>(s);
                const uint64_t exp_off = static_cast<uint64_t>(gid) * el.slot_bytes;
                uint8_t* dst_vram = cache_base + static_cast<uint64_t>(s) * el.slot_bytes;
                refill_copies.push_back(PinnedArena::H2DBatchCopy{dst_vram, exp_off, el.slot_bytes});
            }
            if (!refill_copies.empty()) {
                if (!w_->pinned_experts.copy_h2d_batch_async(refill_copies.data(), refill_copies.size(), copy_stream_, rerr))
                    return false;
            }
            (void) borrowed_occupied;
        }
        if (residency_dump_file() != nullptr) {
            residency_dump(batch, n_slots, active_slots, prompt_hits, dump_pre, expert_lrfu_, expert_to_slot_);
        }

        device_expert_map_dirty_ = true;
        heap_rebuild();
        if (cache_policy_v2_) seed_promo_backlog(prompt_hits);
        return cuda_stream_sync(copy_stream_, rerr);
    };

    const float eps = w_->config.rms_norm_eps;
    const int32_t base_pos = pos_;
    const int32_t budget = static_cast<int32_t>(w_->config.indexer_budget);

    // 1. Compute all PLE row IDs (or commit early-launched PLE token history) & upload embeddings into d_m_R [batch, 8192]
    if (prefill_v2) {
        prev_tok1_ = next_prev_tok1;
        prev_tok2_ = next_prev_tok2;
    } else {
        if (!start_ple_async()) {
            std::string tmp; restore_borrowed_slots(tmp, false);
            return false;
        }
        prev_tok1_ = next_prev_tok1;
        prev_tok2_ = next_prev_tok2;
    }

    void* ev_tile_h2d[2] = {ev_a_, ev_b_};
    for (uint32_t off = 0, tile_idx = 0; off < batch; off += T, ++tile_idx) {
        const uint32_t tc = std::min<uint32_t>(T, batch - off);
        const uint32_t buf_i = tile_idx & 1u;
        if (tile_idx >= 2u) {
            if (!cuda_event_sync(ev_tile_h2d[buf_i], err)) { std::string tmp; restore_borrowed_slots(tmp, false); return false; }
        }
        uint16_t* h_emb = h_emb_bufs[buf_i];
        for (uint32_t t = 0; t < tc; ++t) {
            const int32_t tok = token_ids[off + t];
            if (vision_embs_bf16 != nullptr && vision_cursor != nullptr &&
                tok == vision_.config().image_token_id) {
                if (*vision_cursor >= vision_emb_count) {
                    err = "vision embedding cursor overflow in forward_prefill_gpu";
                    std::string tmp; restore_borrowed_slots(tmp, false); return false;
                }
                std::memcpy(h_emb + static_cast<size_t>(t) * S::kHiddenSize,
                            vision_embs_bf16 + static_cast<size_t>((*vision_cursor)++) * S::kHiddenSize,
                            S::kHiddenSize * sizeof(uint16_t));
            } else {
                std::memcpy(h_emb + static_cast<size_t>(t) * S::kHiddenSize,
                            w_->host_embed_tokens.data() + static_cast<size_t>(tok) * S::kHiddenSize,
                            S::kHiddenSize * sizeof(uint16_t));
            }
        }
        if (!cuda_copy_h2d_async(d_t_emb, h_emb, static_cast<size_t>(tc) * S::kHiddenSize * sizeof(uint16_t), stream_, err)) {
            std::string tmp; restore_borrowed_slots(tmp, false); return false;
        }
        if (!cuda_event_record(ev_tile_h2d[buf_i], stream_, err)) {
            std::string tmp; restore_borrowed_slots(tmp, false); return false;
        }
        if (!kernels::replicate_embed_bf16_to_hc(d_t_emb,
                                                 d_m_R + static_cast<size_t>(off) * S::kHcStreamDim,
                                                 S::kHiddenSize, S::kHcCount, stream_, err, tc)) {
            std::string tmp; restore_borrowed_slots(tmp, false); return false;
        }
    }

    auto fail = [&]() -> bool {
        if (bounce_pref_thread.joinable()) bounce_pref_thread.join();
        if (ple_fetch_thread.joinable()) ple_fetch_thread.join();
        std::string tmp;
        restore_borrowed_slots(tmp, false);
        return false;
    };

    const bool dense_bf16_ref = (w_->layers[0].shared_gate.bf16_ref != nullptr);
    const bool use_fp8_tc = !pf_f32 && !dense_bf16_ref && blas_.fp8_tc_supported() && ops::prefill_fp8_tc_enabled();
    const bool use_l2_discard = !pf_f32 && ops::prefill_l2_discard_enabled();
    const bool use_hc_qmma_sf = use_fp8_tc && ops::prefill_hc_qmma_sf_enabled();
    const bool use_hc_fp8tc_pref = use_fp8_tc && !use_hc_qmma_sf && ops::prefill_hc_fp8tc_enabled();

    auto run_hc_tiled = [&](const HyperConnWeights& hc, bool has_inject, bool post_res_from_block_out,
                            uint16_t* mixed_bf16_out = nullptr,
                            uint8_t* mixed_fp8_out = nullptr,
                            float* mixed_scales_out = nullptr,
                            bool write_mixed_f32 = true) -> bool {
        if (pf_f32) {
            float* w_down = d_w_f32_primary;                                                      // 8 MiB
            float* w_up = d_w_f32_primary + static_cast<size_t>(S::kHcLowRank) * S::kHcStreamDim; // 8 MiB
            if (!blas_.dequant_q6_to_f32(hc.down, w_down, stream_, err)) return false;
            if (!blas_.dequant_fp8_to_f32(hc.up, w_up, stream_, err)) return false;
            if (has_inject) {
                if (!blas_.convert_bf16_to_f32(hc.block_inject, d_w_small_f32, S::kHcCount * S::kHcStreamDim, stream_, err))
                    return false;
            }
            for (uint32_t off = 0; off < batch; off += T) {
                const uint32_t tc = std::min<uint32_t>(T, batch - off);
                float* R_tile = d_m_R + static_cast<size_t>(off) * S::kHcStreamDim;
                if (post_res_from_block_out) {
                    if (!kernels::gr_post_residual_rmsnorm(R_tile,
                                                           d_m_block_out + static_cast<size_t>(off) * S::kHiddenSize,
                                                           d_m_hc_inject + static_cast<size_t>(off) * S::kHcCount,
                                                           hc.hc_norm, d_t_xn, S::kHiddenSize, S::kHcCount, eps, stream_, err, tc))
                        return false;
                } else {
                    if (!kernels::rmsnorm_per_stream(R_tile, hc.hc_norm, d_t_xn, S::kHiddenSize, S::kHcCount, eps, stream_, err, tc))
                        return false;
                }
                if (!blas_.gemm_f32_raw(w_down, d_t_xn, d_t_hc_lo, tc, S::kHcLowRank, S::kHcStreamDim, stream_, err))
                    return false;
                if (has_inject) {
                    if (!blas_.gemm_f32_raw(d_w_small_f32, d_t_xn, d_m_hc_inject + static_cast<size_t>(off) * S::kHcCount,
                                            tc, S::kHcCount, S::kHcStreamDim, stream_, err))
                        return false;
                }
                if (!kernels::gr_down_silu(d_t_hc_lo, tc * S::kHcLowRank, S::kHcCount, stream_, err)) return false;
                if (!blas_.gemm_f32_raw(w_up, d_t_hc_lo, d_t_hc_gate, tc, S::kHcStreamDim, S::kHcLowRank, stream_, err))
                    return false;
                if (!kernels::gr_pre_gated_mix(d_t_xn, d_t_hc_gate,
                                               d_m_mixed + static_cast<size_t>(off) * S::kHiddenSize,
                                               S::kHiddenSize, S::kHcCount, stream_, err, tc))
                    return false;
            }
            return true;
        }
        auto* d_t_hc_gate_bf16 = reinterpret_cast<uint16_t*>(d_t_hc_gate);
        if (use_fp8_tc) {
            // Wave 2: T_hc=512 + Full-Rate QMMA.SF (2.0x FP8-TC) Basalt-Style BM=128, BD=32 Fused hc.up Prefill
            // (EXTENSA_PREFILL_HC_QMMA_SF=1 default on sm_120a):
            // - Doubles tile to T_hc=512 (halves hc.down & hc.up weight reloads & launches).
            // - Pre-quantizes silu(hc_lo/4) ONCE per tile (128 KiB L2-hot; 0 redundant expf inside CTA!).
            // - Eliminates 24.5 GB d_t_hc_gate_bf16 materialization across 80 HC calls at 9.36K!
            const bool use_hc_qmma_cur =
                use_hc_qmma_sf && !hc.up.is_nvfp4() && !hc.up.is_q6_256() && (hc.up.bf16_ref == nullptr);
            if (use_hc_qmma_cur) {
                auto* w_base = reinterpret_cast<uint8_t*>(d_w_bf16_primary);
                uint8_t* w_down_fp8 = w_base;                                         // 2 MiB (256 x 8192)
                uint8_t* d_hc_x_fp8 = w_base + (2ull << 20);                          // up to 4 MiB (512 x 8192)
                auto* d_hc_lo_f32 = reinterpret_cast<float*>(w_base + (6ull << 20));  // up to 512 KiB (512 x 256 F32)
                uint8_t* d_hc_lo_fp8 = w_base + (6ull << 20) + (512ull << 10);        // up to 128 KiB (512 x 256 FP8)
                auto* d_hc_x_sc = reinterpret_cast<float*>(w_base + (7ull << 20));    // up to 2 KiB (512 F32)
                auto* d_hc_lo_sc = reinterpret_cast<float*>(w_base + (7ull << 20) + 4096ull);  // up to 2 KiB
                auto* d_t_xn_bf16 = reinterpret_cast<uint16_t*>(d_t_xn);              // 8 MiB buffer = 512 x 8192 BF16!
                if (!blas_.dequant_q6_to_fp8(hc.down, w_down_fp8, stream_, err)) return false;

                const uint32_t T_hc = std::min<uint32_t>(T * 2u, 512u);
                for (uint32_t off = 0; off < batch; off += T_hc) {
                    const uint32_t tc = std::min<uint32_t>(T_hc, batch - off);
                    float* R_tile = d_m_R + static_cast<size_t>(off) * S::kHcStreamDim;
                    float* inj_tile = d_m_hc_inject + static_cast<size_t>(off) * S::kHcCount;
                    if (!kernels::gr_rmsnorm_fp8_inject(
                            R_tile,
                            post_res_from_block_out ? (d_m_block_out + static_cast<size_t>(off) * S::kHiddenSize) : nullptr,
                            post_res_from_block_out ? inj_tile : nullptr,
                            hc.hc_norm, d_t_xn_bf16, d_hc_x_fp8, d_hc_x_sc,
                            has_inject ? hc.block_inject : nullptr,
                            has_inject ? inj_tile : nullptr,
                            S::kHiddenSize, S::kHcCount, eps, stream_, err, tc,
                            /*streaming_r=*/hc_v2))
                        return false;
                    if (!blas_.gemm_fp8_raw(w_down_fp8, hc.down.row_scales, d_hc_x_fp8, d_hc_x_sc, d_hc_lo_f32,
                                            tc, S::kHcLowRank, S::kHcStreamDim, ops::BlasContext::kQ6Fp8Alpha, stream_, err))
                        return false;
                    if (!blas_.silu_scale_quantize_f32_to_fp8(d_hc_lo_f32, d_hc_lo_fp8, d_hc_lo_sc,
                                                              tc, S::kHcLowRank, 1.0f / static_cast<float>(S::kHcCount), stream_, err))
                        return false;
                    if (!ops::hc_up_mix_quant_prefill_qmma_sf(
                            hc.up, d_hc_lo_fp8, d_hc_lo_sc, d_t_xn_bf16,
                            (write_mixed_f32 || !hc_v2) ? (d_m_mixed + static_cast<size_t>(off) * S::kHiddenSize) : nullptr,
                            mixed_bf16_out ? (mixed_bf16_out + static_cast<size_t>(off) * S::kHiddenSize) : nullptr,
                            (hc_v2 && mixed_fp8_out != nullptr) ? (mixed_fp8_out + static_cast<size_t>(off) * S::kHiddenSize) : nullptr,
                            (hc_v2 && mixed_scales_out != nullptr) ? (mixed_scales_out + off) : nullptr,
                            d_t_hc_gate_bf16,
                            tc, S::kHiddenSize, S::kHcCount, stream_, err,
                            /*discard_xn_l2=*/use_l2_discard))
                        return false;
                }
                if (use_l2_discard) {
                    const size_t x_fp8_bytes = static_cast<size_t>(std::min<uint32_t>(batch, T_hc)) * S::kHcStreamDim;
                    if (!ops::discard_l2_buffer(d_hc_x_fp8, x_fp8_bytes, stream_, err)) return false;
                }
                return true;
            }

            // Track D1: Fused FP8-TC HC prefill (eliminates 21+ GB hc_gate_bf16 R/W + 2 launches/tile, T_hc up to 512!).
            // Strictly guards native FP8 up weights (!is_nvfp4 && !is_q6_256 && !bf16_ref) per v0.7.2 rule.
            const bool use_hc_fused_cur =
                use_hc_fp8tc_pref && !hc.up.is_nvfp4() && !hc.up.is_q6_256() && (hc.up.bf16_ref == nullptr);
            if (use_hc_fused_cur) {
                auto* w_base = reinterpret_cast<uint8_t*>(d_w_bf16_primary);
                uint8_t* w_down_fp8 = w_base;                                      // 2 MiB (256 x 8192)
                uint8_t* d_hc_x_fp8 = w_base + (2ull << 20);                       // up to 4 MiB (512 x 8192)
                auto* d_hc_lo_f32 = reinterpret_cast<float*>(w_base + (6ull << 20)); // up to 512 KiB (512 x 256 F32)
                auto* d_hc_x_sc = reinterpret_cast<float*>(w_base + (7ull << 20)); // up to 2 KiB (512 F32)
                auto* d_t_xn_bf16 = reinterpret_cast<uint16_t*>(d_t_xn);           // 8 MiB buffer = 512 x 8192 BF16!
                if (!blas_.dequant_q6_to_fp8(hc.down, w_down_fp8, stream_, err)) return false;

                const uint32_t T_hc = std::min<uint32_t>(T * 2u, 512u);
                for (uint32_t off = 0; off < batch; off += T_hc) {
                    const uint32_t tc = std::min<uint32_t>(T_hc, batch - off);
                    float* R_tile = d_m_R + static_cast<size_t>(off) * S::kHcStreamDim;
                    float* inj_tile = d_m_hc_inject + static_cast<size_t>(off) * S::kHcCount;
                    if (!kernels::gr_rmsnorm_fp8_inject(
                            R_tile,
                            post_res_from_block_out ? (d_m_block_out + static_cast<size_t>(off) * S::kHiddenSize) : nullptr,
                            post_res_from_block_out ? inj_tile : nullptr,
                            hc.hc_norm, d_t_xn_bf16, d_hc_x_fp8, d_hc_x_sc,
                            has_inject ? hc.block_inject : nullptr,
                            has_inject ? inj_tile : nullptr,
                            S::kHiddenSize, S::kHcCount, eps, stream_, err, tc,
                            /*streaming_r=*/hc_v2))
                        return false;
                    if (!blas_.gemm_fp8_raw(w_down_fp8, hc.down.row_scales, d_hc_x_fp8, d_hc_x_sc, d_hc_lo_f32,
                                            tc, S::kHcLowRank, S::kHcStreamDim, ops::BlasContext::kQ6Fp8Alpha, stream_, err))
                        return false;
                    if (!ops::hc_up_silu_mix_quant_prefill_fp8_tc(
                            hc.up, d_hc_lo_f32, d_t_xn_bf16,
                            (write_mixed_f32 || !hc_v2) ? (d_m_mixed + static_cast<size_t>(off) * S::kHiddenSize) : nullptr,
                            mixed_bf16_out ? (mixed_bf16_out + static_cast<size_t>(off) * S::kHiddenSize) : nullptr,
                            (hc_v2 && mixed_fp8_out != nullptr) ? (mixed_fp8_out + static_cast<size_t>(off) * S::kHiddenSize) : nullptr,
                            (hc_v2 && mixed_scales_out != nullptr) ? (mixed_scales_out + off) : nullptr,
                            d_t_hc_gate_bf16,
                            tc, S::kHiddenSize, S::kHcCount, stream_, err,
                            /*discard_xn_l2=*/use_l2_discard))
                        return false;
                }
                if (use_l2_discard) {
                    const size_t x_fp8_bytes = static_cast<size_t>(std::min<uint32_t>(batch, T_hc)) * S::kHcStreamDim;
                    if (!ops::discard_l2_buffer(d_hc_x_fp8, x_fp8_bytes, stream_, err)) return false;
                }
                return true;
            }

            // Phase 7C: L2-resident fused FP8-E4M3 Tensor Core HC prefill:
            // - Dequant hc.down Q6 -> 2 MiB FP8 ONCE; reuse hc.up.data directly (ZERO weight dequant!)
            // - Single fused gr_rmsnorm_fp8_inject emits L2-compact xn_bf16 (4 MiB) + x_fp8 (2 MiB) + block_inject
            //   in ONE read of R (working set ~14 MiB << 32 MiB L2; cuts ~100 GB DRAM traffic + 2 launches/tile!)
            auto* w_base = reinterpret_cast<uint8_t*>(d_w_bf16_primary);
            uint8_t* w_down_fp8 = w_base;                                         // 2 MiB (256 x 8192)
            uint8_t* d_hc_x_fp8 = w_base + (2ull << 20);                          // 2 MiB (256 x 8192)
            auto* d_hc_x_sc = reinterpret_cast<float*>(w_base + (4ull << 20));    // 1 KiB
            uint8_t* d_hc_lo_fp8 = w_base + (4ull << 20) + 4096ull;               // 64 KiB (256 x 256)
            auto* d_hc_lo_sc = reinterpret_cast<float*>(w_base + (4ull << 20) + 69632ull);  // 1 KiB
            auto* d_t_xn_bf16 = reinterpret_cast<uint16_t*>(d_t_xn);              // 4 MiB (256 x 8192 BF16)
            if (!blas_.dequant_q6_to_fp8(hc.down, w_down_fp8, stream_, err)) return false;

            const uint32_t T_hc = std::min<uint32_t>(T, 256u);
            for (uint32_t off = 0; off < batch; off += T_hc) {
                const uint32_t tc = std::min<uint32_t>(T_hc, batch - off);
                float* R_tile = d_m_R + static_cast<size_t>(off) * S::kHcStreamDim;
                float* inj_tile = d_m_hc_inject + static_cast<size_t>(off) * S::kHcCount;
                if (!kernels::gr_rmsnorm_fp8_inject(
                        R_tile,
                        post_res_from_block_out ? (d_m_block_out + static_cast<size_t>(off) * S::kHiddenSize) : nullptr,
                        post_res_from_block_out ? inj_tile : nullptr,
                        hc.hc_norm, d_t_xn_bf16, d_hc_x_fp8, d_hc_x_sc,
                        has_inject ? hc.block_inject : nullptr,
                        has_inject ? inj_tile : nullptr,
                        S::kHiddenSize, S::kHcCount, eps, stream_, err, tc,
                        /*streaming_r=*/hc_v2))
                    return false;
                if (!blas_.gemm_fp8_raw(w_down_fp8, hc.down.row_scales, d_hc_x_fp8, d_hc_x_sc, d_t_hc_lo,
                                        tc, S::kHcLowRank, S::kHcStreamDim, ops::BlasContext::kQ6Fp8Alpha, stream_, err))
                    return false;
                if (!blas_.silu_scale_quantize_f32_to_fp8(d_t_hc_lo, d_hc_lo_fp8, d_hc_lo_sc,
                                                          tc, S::kHcLowRank, 1.0f / static_cast<float>(S::kHcCount), stream_, err))
                    return false;
                if (!blas_.gemm_fp8_raw_to_bf16(hc.up.data, hc.up.row_scales, d_hc_lo_fp8, d_hc_lo_sc, d_t_hc_gate_bf16,
                                                tc, S::kHcStreamDim, S::kHcLowRank, 1.0f, stream_, err))
                    return false;
                if (hc_v2 && (mixed_fp8_out != nullptr || !write_mixed_f32)) {
                    if (!kernels::gr_pre_gated_mix_bf16_xn_gate_quant(
                            d_t_xn_bf16, d_t_hc_gate_bf16,
                            write_mixed_f32 ? (d_m_mixed + static_cast<size_t>(off) * S::kHiddenSize) : nullptr,
                            mixed_bf16_out ? (mixed_bf16_out + static_cast<size_t>(off) * S::kHiddenSize) : nullptr,
                            mixed_fp8_out ? (mixed_fp8_out + static_cast<size_t>(off) * S::kHiddenSize) : nullptr,
                            mixed_scales_out ? (mixed_scales_out + off) : nullptr,
                            S::kHiddenSize, S::kHcCount, stream_, err, tc))
                        return false;
                } else {
                    if (!kernels::gr_pre_gated_mix_bf16_xn_gate(
                            d_t_xn_bf16, d_t_hc_gate_bf16,
                            d_m_mixed + static_cast<size_t>(off) * S::kHiddenSize,
                            S::kHiddenSize, S::kHcCount, stream_, err, tc,
                            mixed_bf16_out ? (mixed_bf16_out + static_cast<size_t>(off) * S::kHiddenSize) : nullptr))
                        return false;
                }
            }
            return true;
        }

        // Phase 2 BF16 HC fallback path (sm_86 / EXTENSA_PREFILL_FP8_TC=0 / EXTENSA_DENSE_BF16=1)
        uint16_t* w_down = d_w_bf16_primary;
        uint16_t* w_up = d_w_bf16_primary + static_cast<size_t>(S::kHcLowRank) * S::kHcStreamDim;
        if (!blas_.dequant_q6_to_bf16(hc.down, w_down, stream_, err)) return false;
        if (!blas_.dequant_fp8_to_bf16(hc.up, w_up, stream_, err)) return false;

        const uint32_t T_hc = std::min<uint32_t>(T, 128u);
        for (uint32_t off = 0; off < batch; off += T_hc) {
            const uint32_t tc = std::min<uint32_t>(T_hc, batch - off);
            float* R_tile = d_m_R + static_cast<size_t>(off) * S::kHcStreamDim;
            if (post_res_from_block_out) {
                if (!kernels::gr_post_residual_rmsnorm(R_tile,
                                                       d_m_block_out + static_cast<size_t>(off) * S::kHiddenSize,
                                                       d_m_hc_inject + static_cast<size_t>(off) * S::kHcCount,
                                                       hc.hc_norm, d_t_xn, S::kHiddenSize, S::kHcCount, eps, stream_, err, tc,
                                                       d_t_x_bf16))
                    return false;
            } else {
                if (!kernels::rmsnorm_per_stream(R_tile, hc.hc_norm, d_t_xn, S::kHiddenSize, S::kHcCount, eps, stream_, err, tc,
                                                 d_t_x_bf16))
                    return false;
            }
            if (!blas_.gemm_bf16_raw(w_down, d_t_x_bf16, d_t_hc_lo, tc, S::kHcLowRank, S::kHcStreamDim, stream_, err)) return false;
            if (has_inject) {
                if (!blas_.gemm_bf16_raw(hc.block_inject, d_t_x_bf16, d_m_hc_inject + static_cast<size_t>(off) * S::kHcCount,
                                         tc, S::kHcCount, S::kHcStreamDim, stream_, err))
                    return false;
            }
            if (!kernels::gr_down_silu_to_bf16(d_t_hc_lo, d_t_x_bf16, tc * S::kHcLowRank, S::kHcCount, stream_, err))
                return false;
            if (!blas_.gemm_bf16_raw_to_bf16(w_up, d_t_x_bf16, d_t_hc_gate_bf16, tc, S::kHcStreamDim, S::kHcLowRank, stream_, err))
                return false;
            if (!kernels::gr_pre_gated_mix_bf16_gate(
                    d_t_xn, d_t_hc_gate_bf16,
                    d_m_mixed + static_cast<size_t>(off) * S::kHiddenSize,
                    S::kHiddenSize, S::kHcCount, stream_, err, tc,
                    mixed_bf16_out ? (mixed_bf16_out + static_cast<size_t>(off) * S::kHiddenSize) : nullptr))
                return false;
        }
        return true;
    };

    // Host scratch vectors for per-layer MoE routing (reused across all 40 layers, zero per-layer heap allocs!)
    std::vector<uint32_t> exp_toks[S::kNumExperts];
    std::vector<float> exp_ws[S::kNumExperts];
    for (uint32_t e = 0; e < S::kNumExperts; ++e) {
        exp_toks[e].reserve(64);
        exp_ws[e].reserve(64);
    }

    struct MoeWave {
        uint32_t u0{0};
        uint32_t nu{0};
        uint32_t p0{0};
        uint32_t np{0};
        uint32_t min_cnt{0xFFFFFFFFu};
        uint32_t stage_buf{0};
        bool prefetched{false};
        bool first_for_buf{true};
        bool last_for_buf{true};
        bool h2d_enqueued{false};
        std::array<uint32_t, kStageHalf> gids{};
    };
    std::vector<MoeWave> res_waves;
    std::vector<MoeWave> miss_waves;
    res_waves.reserve(8);
    miss_waves.reserve(16);

    // Reusable host arrays for hybrid CPU prefill MoE (zero per-layer heap allocations!)
    std::vector<const uint8_t*> cpu_slots;
    std::vector<uint32_t> cpu_uoff;
    std::vector<uint32_t> cpu_ucnt;
    std::vector<uint32_t> cpu_ptok;
    std::vector<float> cpu_pw;
    if (hybrid_cpu_enabled || has_sc6_outliers) {
        cpu_slots.reserve(S::kNumExperts);
        cpu_uoff.reserve(S::kNumExperts);
        cpu_ucnt.reserve(S::kNumExperts);
        cpu_ptok.reserve(total_pairs_cap);
        cpu_pw.reserve(total_pairs_cap);
    }
    std::array<uint8_t, S::kNumLayers> layer_has_cpu_only{};
    if (has_sc6_outliers) {
        for (uint32_t l = 0u; l < S::kNumLayers; ++l) {
            for (uint32_t e = 0u; e < S::kNumExperts; ++e) {
                if (w_->is_expert_cpu_only(l * S::kNumExperts + e)) {
                    layer_has_cpu_only[l] = 1u;
                    break;
                }
            }
        }
    }

    void* ev_h2d[kMaxStageBufs] = {promo_ring_[0].ev_done, promo_ring_[1].ev_done, promo_ring_[2].ev_done,
                                   promo_ring_[3].ev_done, promo_ring_[4].ev_done, promo_ring_[5].ev_done};
    void* ev_comp[kMaxStageBufs] = {promo_ring_[0].ev_wait, promo_ring_[1].ev_wait, promo_ring_[2].ev_wait,
                                    promo_ring_[3].ev_wait, promo_ring_[4].ev_wait, promo_ring_[5].ev_wait};
    void* ev_bounce[2] = {promo_ring_[6].ev_done, promo_ring_[7].ev_done};
    uint64_t total_streamed_bytes = 0;
    double pf_cpu_moe_ms = 0.0;
    uint64_t total_cpu_miss_exps = 0;
    uint64_t total_gpu_miss_exps = 0;
    const bool s57_pace_on = prefill_s57_pace_enabled();
    PrefillS57Pacer s57_pacer;
    bool s57_probe_pending = false;
    double s57_pending_cpu_ms = 0.0;

    static const bool cross_layer_prefetch_enabled = []() {
        const char* env = std::getenv("EXTENSA_CROSS_LAYER_PREFETCH");
        return !(env != nullptr && env[0] == '0' && env[1] == '\0');
    }();
    static const bool unpinned_bounce_enabled = []() {
        const char* env = std::getenv("EXTENSA_UNPINNED_BOUNCE_PREFETCH");
        return !(env != nullptr && env[0] == '0' && env[1] == '\0');
    }();
    static const bool ple_overlap_enabled = []() {
        const char* env = std::getenv("EXTENSA_PLE_OVERLAP");
        return !(env != nullptr && env[0] == '0' && env[1] == '\0');
    }();
    static const bool ple_fused_enabled = []() {
        const char* env = std::getenv("EXTENSA_PLE_FUSED");
        return !(env != nullptr && env[0] == '0' && env[1] == '\0');
    }();
    static const bool moe_sort_heavy_enabled = []() {
        const char* env = std::getenv("EXTENSA_MOE_SORT_HEAVY");
        return !(env != nullptr && env[0] == '0' && env[1] == '\0');
    }();
    static const bool hc_fuse_interlayer_enabled = []() {
        const char* env = std::getenv("EXTENSA_HC_FUSE_INTERLAYER");
        return !(env != nullptr && env[0] == '0' && env[1] == '\0');
    }();
    static const bool moe_subprofile = []() {
        const char* env = std::getenv("EXTENSA_MOE_SUBPROFILE");
        return (env != nullptr && env[0] != '\0' && env[0] != '0');
    }();

    int cur_cuda_dev = 0;
    {
        std::string derr;
        (void) cuda_get_device(cur_cuda_dev, derr);
    }

    auto enqueue_gids_h2d = [&](const uint32_t* gids, uint32_t count, uint32_t stage_buf) -> bool {
        uint8_t* dst_base = d_stage[stage_buf];
        if (file_backed_experts) {
            // --expert-store mmap (MADV_RANDOM): queue readahead for the whole wave before the copies fault it in.
            for (uint32_t j = 0; j < count; ++j) {
                w_->pinned_experts.advise_willneed(static_cast<uint64_t>(gids[j]) * el.slot_bytes,
                                                   el.slot_bytes);
            }
        }
        PinnedArena::H2DBatchCopy copies[kStageHalf];
        size_t n_copies = 0u;
        uint32_t i = 0;
        while (i < count) {
            uint32_t run_end = i + 1u;
            while (run_end < count && gids[run_end] == gids[run_end - 1u] + 1u) ++run_end;
            const uint32_t run_len = run_end - i;
            const uint64_t bytes = static_cast<uint64_t>(run_len) * el.slot_bytes;
            const uint64_t off0 = static_cast<uint64_t>(gids[i]) * el.slot_bytes;
            uint8_t* dst = dst_base + static_cast<uint64_t>(i) * el.slot_bytes;
            copies[n_copies++] = PinnedArena::H2DBatchCopy{dst, off0, bytes};
            total_streamed_bytes += bytes;
            i = run_end;
        }
        if (n_copies > 0u) {
            if (!w_->pinned_experts.copy_h2d_batch_async(copies, n_copies, copy_stream_, err)) return false;
        }
        return cuda_event_record(ev_h2d[stage_buf], copy_stream_, err);
    };

    auto enqueue_gids_bounced = [&](const uint32_t* gids, uint32_t count, uint32_t stage_buf) -> bool {
        constexpr uint32_t kBounceHalf = 4u;
        uint8_t* dst_base = d_stage[stage_buf];
        uint32_t half = 0u;
        uint32_t chunk_idx = 0u;
        for (uint32_t i = 0u; i < count; i += kBounceHalf, ++chunk_idx) {
            const uint32_t n = std::min<uint32_t>(kBounceHalf, count - i);
            if (chunk_idx >= 2u) {
                if (!cuda_event_sync(ev_bounce[half], err)) return false;
            }
            uint8_t* hb = h_promo_bounce_ + static_cast<size_t>(half) * kBounceHalf * el.slot_bytes;
            for (uint32_t j = 0u; j < n; ++j) {
                const uint64_t exp_off = static_cast<uint64_t>(gids[i + j]) * el.slot_bytes;
                std::memcpy(hb + static_cast<size_t>(j) * el.slot_bytes,
                            host_base + exp_off, el.slot_bytes);
            }
            const size_t cbytes = static_cast<size_t>(n) * el.slot_bytes;
            uint8_t* dst = dst_base + static_cast<size_t>(i) * el.slot_bytes;
            if (!cuda_copy_h2d_async(dst, hb, cbytes, copy_stream_, err)) return false;
            if (!cuda_event_record(ev_bounce[half], copy_stream_, err)) return false;
            total_streamed_bytes += cbytes;
            half ^= 1u;
        }
        if (!cuda_event_record(ev_h2d[stage_buf], copy_stream_, err)) return false;
        if (chunk_idx >= 1u) {
            if (!cuda_event_sync(ev_bounce[(chunk_idx - 1u) & 1u], err)) return false;
        }
        if (chunk_idx >= 2u) {
            if (!cuda_event_sync(ev_bounce[(chunk_idx - 2u) & 1u], err)) return false;
        }
        return true;
    };

    uint32_t gdn_idx = 0;
    uint32_t qsa_idx = 0;

    double pf_setup_ms = 0.0, pf_pref_ms = 0.0;
    double pf_ple_ms = 0.0, pf_hc_ms = 0.0, pf_gdn_ms = 0.0, pf_qsa_ms = 0.0, pf_moe_ms = 0.0, pf_rest_ms = 0.0;

    double sub_ple_wait_ms = 0.0, sub_ple_gpu_ms = 0.0, sub_moe_group_ms = 0.0, sub_moe_waves_ms = 0.0;
    uint32_t sub_unpinned_bounce_layers = 0u;
    uint32_t sub_cross_layer_bufs = 0u;

    const bool qsa_subprofile = []() -> bool {
        if (const char* e = std::getenv("EXTENSA_QSA_SUBPROFILE"); e && e[0] == '1' && e[1] == '\0') return true;
        return false;
    }();
    const bool qsa_legacy = []() -> bool {
        if (const char* e = std::getenv("EXTENSA_QSA_LEGACY"); e && e[0] == '1' && e[1] == '\0') return true;
        return false;
    }();
    double qsa_sub_deq_ms = 0.0, qsa_sub_proj_ms = 0.0, qsa_sub_kv_ms = 0.0;
    double qsa_sub_idx_score_ms = 0.0, qsa_sub_idx_topk_ms = 0.0;
    double qsa_sub_attn_dense_ms = 0.0, qsa_sub_attn_sparse_ms = 0.0, qsa_sub_out_ms = 0.0;

    auto pf_t0 = [&]() { return std::chrono::steady_clock::now(); };
    auto pf_add = [&](std::chrono::steady_clock::time_point t0, double& acc) {
        if (profile_) {
            std::string te;
            (void) cuda_stream_sync(stream_, te);
            acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
    };
    auto qsa_sub_add = [&](std::chrono::steady_clock::time_point t0, double& acc) {
        if (qsa_subprofile) {
            std::string te;
            (void) cuda_stream_sync(stream_, te);
            acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
    };
    pf_add(pf_setup_t0, pf_setup_ms);

    const bool use_fp4_tc = !pf_f32 && (batch >= 1024u) && ops::prefill_fp4_tc_enabled();
    const bool use_fp4_2term =
        use_fp4_tc && !el.sc6 && ops::moe_prefill_fp4_2term_enabled() &&
        ((S::kHiddenSize & 127u) == 0u) && ((S::kMoeInter & 127u) == 0u) &&
        (ops::nvfp4_2term_act_scratch_bytes(batch, S::kHiddenSize) <= (32ull << 20)) &&
        (ops::nvfp4_2term_inter_scratch_bytes(kMaxWavePairs, S::kMoeInter, 1024u) <= (32ull << 20));
    const bool use_fp4_opt =
        use_fp4_tc && !use_fp4_2term && ops::prefill_moe_opt_enabled() &&
        ((S::kHiddenSize & 127u) == 0u) && ((S::kMoeInter & 127u) == 0u) &&
        (ops::nvfp4_opt_act_scratch_bytes(batch, S::kHiddenSize) <= (32ull << 20)) &&
        (ops::nvfp4_opt_inter_scratch_bytes(kMaxWavePairs, S::kMoeInter, 2048u) <= (32ull << 20));
    if (use_fp4_tc) {
        EXTENSA_ASSERT(ops::nvfp4_act_scratch_bytes(batch, S::kHiddenSize) <= (32ull << 20));
        EXTENSA_ASSERT(ops::nvfp4_act_scratch_bytes(kMaxWavePairs, S::kMoeInter) <= (32ull << 20));
    }

    // Only run speculative top-of-layer prefetch when host experts are truly pinned (true async DMA),
    // OR for unpinned tail layers via the 2x4-slot pinned h_promo_bounce_ background feeder thread!
    const bool enable_expert_prefetch = (batch >= 512u) && experts_pinned;
    const bool can_unpinned_bounce =
        unpinned_bounce_enabled && !file_backed_experts && (batch >= 512u) && (h_promo_bounce_ != nullptr);

    struct LayerPrefetchPlan {
        bool layer_pinned{false};
        bool layer_hybrid_cpu{false};
        bool use_bounce{false};
        uint32_t layer_pref_bufs{0u};
        uint32_t pref_gids[kMaxStageBufs][kStageHalf]{};
        uint32_t pref_n[kMaxStageBufs]{};
        int8_t pref_buf_of_e[S::kNumExperts]{};
    };

    auto build_layer_prefetch_plan = [&](uint32_t layer_idx, LayerPrefetchPlan& out) {
        out.layer_pinned = w_->pinned_experts.is_range_fully_pinned(
            static_cast<uint64_t>(layer_idx) * S::kNumExperts * el.slot_bytes,
            static_cast<uint64_t>(S::kNumExperts) * el.slot_bytes);
        out.layer_hybrid_cpu =
            hybrid_cpu_enabled && !(env_cpu_share < 0.0f && out.layer_pinned && use_fp4_tc && batch >= 1024u);
        out.use_bounce = (!out.layer_pinned && can_unpinned_bounce);
        const bool allow_pref = (enable_expert_prefetch && out.layer_pinned) || out.use_bounce;
        out.layer_pref_bufs = (!allow_pref)
                                  ? 0u
                                  : ((out.layer_hybrid_cpu && env_cpu_share >= 0.999f)
                                         ? 0u
                                         : (out.layer_hybrid_cpu
                                                ? ((n_stage_bufs >= 4u) ? (n_stage_bufs - 1u) : 1u)
                                                : n_stage_bufs));
        std::memset(out.pref_n, 0, sizeof(out.pref_n));
        std::memset(out.pref_buf_of_e, -1, sizeof(out.pref_buf_of_e));
        if (out.layer_pref_bufs == 0u) return;

        std::array<uint32_t, S::kNumExperts> nonres_e{};
        uint32_t n_nonres = 0u;
        bool any_warm_score = false;
        for (uint32_t e = 0; e < S::kNumExperts; ++e) {
            const uint32_t gid = layer_idx * S::kNumExperts + e;
            if (w_->is_expert_cpu_only(gid)) continue;
            const int32_t slot = expert_to_slot_[gid];
            if (slot >= 0 && static_cast<uint32_t>(slot) < active_slots) continue;
            nonres_e[n_nonres++] = e;
            if (expert_lrfu_[gid] > 0.0f) any_warm_score = true;
        }
        const uint32_t want_pref = std::min<uint32_t>(n_nonres, out.layer_pref_bufs * kStageHalf);
        if (want_pref == 0u) return;
        if (any_warm_score && want_pref < n_nonres) {
            std::partial_sort(nonres_e.begin(), nonres_e.begin() + want_pref, nonres_e.begin() + n_nonres,
                              [&](uint32_t a, uint32_t b) {
                                  const float sa = expert_lrfu_[layer_idx * S::kNumExperts + a];
                                  const float sb = expert_lrfu_[layer_idx * S::kNumExperts + b];
                                  return (sa != sb) ? (sa > sb) : (a < b);
                              });
            std::sort(nonres_e.begin(), nonres_e.begin() + want_pref);
        }
        uint32_t cur_b = 0u;
        for (uint32_t i = 0u; i < want_pref; ++i) {
            const uint32_t e = nonres_e[i];
            const uint32_t gid = layer_idx * S::kNumExperts + e;
            while (cur_b < out.layer_pref_bufs && out.pref_n[cur_b] >= kStageHalf) ++cur_b;
            if (cur_b >= out.layer_pref_bufs) break;
            const uint32_t p_idx = out.pref_n[cur_b]++;
            out.pref_gids[cur_b][p_idx] = gid;
            out.pref_buf_of_e[e] = static_cast<int8_t>(cur_b);
        }
    };

    LayerPrefetchPlan cur_plan{};
    LayerPrefetchPlan next_plan{};
    build_layer_prefetch_plan(0u, cur_plan);
    bool cur_buf_prefetched[kMaxStageBufs]{};
    bool pending_mlp_post_res = false;

    // 2. Layer-major pass across all 40 layers (stream each missed expert ONCE per layer over PCIe!)
    for (uint32_t l = 0; l < S::kNumLayers; ++l) {
        const auto& lw = w_->layers[l];
        const bool layer_pinned = cur_plan.layer_pinned;
        const bool layer_hybrid_cpu = cur_plan.layer_hybrid_cpu;
        const uint32_t layer_pref_bufs = cur_plan.layer_pref_bufs;
        auto& pref_gids = cur_plan.pref_gids;
        auto& pref_n = cur_plan.pref_n;
        auto& pref_buf_of_e = cur_plan.pref_buf_of_e;

        // Pre-plan Layer l+1 so cross-layer PCIe prefetch can start as soon as each d_stage[b] finishes Layer l!
        const bool has_next_layer = (l + 1u < S::kNumLayers);
        if (has_next_layer) {
            build_layer_prefetch_plan(l + 1u, next_plan);
        }

        // Phase 8C: Start streaming any not-yet-cross-layer-prefetched buffers of layer `l` on copy_stream_!
        // For unpinned tail layers, stream through the 2x4-slot pinned h_promo_bounce_ on a background feeder thread
        // overlapped with Layer l's dense compute (joined before MoE waves touch copy_stream_ or cpu_pool_!).
        const auto tpref0 = pf_t0();
        if (layer_pref_bufs > 0u) {
            if (cur_plan.use_bounce) {
                uint64_t bounce_bytes = 0u;
                for (uint32_t b_idx = 0u; b_idx < layer_pref_bufs; ++b_idx) {
                    bounce_bytes += static_cast<uint64_t>(pref_n[b_idx]) * el.slot_bytes;
                }
                if (bounce_bytes > 0u) {
                    total_streamed_bytes += bounce_bytes;
                    ++sub_unpinned_bounce_layers;
                    bounce_pref_ok = true;
                    bounce_pref_err.clear();
                    bounce_pref_thread = std::thread([&, layer_pref_bufs]() {
                        if (!cuda_set_device(cur_cuda_dev, bounce_pref_err)) {
                            bounce_pref_ok = false;
                            return;
                        }
                        constexpr uint32_t kBounceHalf = 4u;
                        uint32_t half = 0u;
                        uint32_t chunk_idx = 0u;
                        for (uint32_t b_idx = 0u; b_idx < layer_pref_bufs; ++b_idx) {
                            const uint32_t cnt = pref_n[b_idx];
                            if (cnt == 0u) continue;
                            uint8_t* dst_base = d_stage[b_idx];
                            for (uint32_t i = 0u; i < cnt; i += kBounceHalf, ++chunk_idx) {
                                const uint32_t n = std::min<uint32_t>(kBounceHalf, cnt - i);
                                if (chunk_idx >= 2u) {
                                    if (!cuda_event_sync(ev_bounce[half], bounce_pref_err)) {
                                        bounce_pref_ok = false;
                                        return;
                                    }
                                }
                                uint8_t* hb = h_promo_bounce_ +
                                              static_cast<size_t>(half) * kBounceHalf * el.slot_bytes;
                                for (uint32_t j = 0u; j < n; ++j) {
                                    const uint64_t exp_off =
                                        static_cast<uint64_t>(pref_gids[b_idx][i + j]) * el.slot_bytes;
                                    std::memcpy(hb + static_cast<size_t>(j) * el.slot_bytes,
                                                host_base + exp_off, el.slot_bytes);
                                }
                                const size_t cbytes = static_cast<size_t>(n) * el.slot_bytes;
                                uint8_t* dst = dst_base + static_cast<size_t>(i) * el.slot_bytes;
                                if (!cuda_copy_h2d_async(dst, hb, cbytes, copy_stream_, bounce_pref_err)) {
                                    bounce_pref_ok = false;
                                    return;
                                }
                                if (!cuda_event_record(ev_bounce[half], copy_stream_, bounce_pref_err)) {
                                    bounce_pref_ok = false;
                                    return;
                                }
                                half ^= 1u;
                            }
                            if (!cuda_event_record(ev_h2d[b_idx], copy_stream_, bounce_pref_err)) {
                                bounce_pref_ok = false;
                                return;
                            }
                        }
                        if (chunk_idx >= 1u) {
                            if (!cuda_event_sync(ev_bounce[(chunk_idx - 1u) & 1u], bounce_pref_err)) {
                                bounce_pref_ok = false;
                                return;
                            }
                        }
                        if (chunk_idx >= 2u) {
                            if (!cuda_event_sync(ev_bounce[(chunk_idx - 2u) & 1u], bounce_pref_err)) {
                                bounce_pref_ok = false;
                                return;
                            }
                        }
                    });
                }
            } else {
                for (uint32_t b_idx = 0u; b_idx < layer_pref_bufs; ++b_idx) {
                    if (pref_n[b_idx] > 0u && !cur_buf_prefetched[b_idx]) {
                        if (!enqueue_gids_h2d(pref_gids[b_idx], pref_n[b_idx], b_idx)) return fail();
                    }
                }
            }
        }
        if (profile_) {
            pf_pref_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tpref0).count();
        }

        // Layer 1 PLE block (coalesced io_uring fetch + double-buffered commit_stream_ H2D + fused norm-gate-conv!)
        if (l == S::kPleLayerIndex) {
            const auto tp0 = pf_t0();
            uint8_t* w_ple_k_fp8 = reinterpret_cast<uint8_t*>(d_w_bf16_primary);  // 16 MiB
            uint8_t* w_ple_v_fp8 = w_ple_k_fp8 + (16ull << 20);                   // 4 MiB
            auto* d_ple_x_sc = reinterpret_cast<float*>(w_ple_k_fp8 + (20ull << 20));
            uint16_t* w_ple_k_bf16 = d_w_bf16_primary;                            // 32 MiB
            uint16_t* w_ple_v_bf16 = d_w_bf16_extra;                              // 8 MiB
            float* w_ple_k_f32 = d_w_f32_primary;                                 // 64 MiB
            float* w_ple_v_f32 = d_w_f32_extra;                                   // 16 MiB
            if (pf_f32) {
                if (!blas_.dequant_q6_to_f32(w_->ple_key_proj, w_ple_k_f32, stream_, err)) return fail();
                if (!blas_.dequant_q6_to_f32(w_->ple_val_proj, w_ple_v_f32, stream_, err)) return fail();
            } else if (use_fp8_tc) {
                if (!blas_.dequant_q6_to_fp8(w_->ple_key_proj, w_ple_k_fp8, stream_, err)) return fail();
                if (!blas_.dequant_q6_to_fp8(w_->ple_val_proj, w_ple_v_fp8, stream_, err)) return fail();
                if (!blas_.fill_f32(d_ple_x_sc, w_->ple.weight_scale, T, stream_, err)) return fail();
            } else {
                if (!blas_.dequant_q6_to_bf16(w_->ple_key_proj, w_ple_k_bf16, stream_, err)) return fail();
                if (!blas_.dequant_q6_to_bf16(w_->ple_val_proj, w_ple_v_bf16, stream_, err)) return fail();
            }

            // Join background deduplicated+coalesced mega-batch PLE fetch launched at top of forward_prefill_gpu!
            const auto t_ple_join0 = moe_subprofile ? pf_t0() : std::chrono::steady_clock::time_point{};
            if (ple_fetch_thread.joinable()) ple_fetch_thread.join();
            if (moe_subprofile) {
                sub_ple_wait_ms += std::chrono::duration<double, std::milli>(pf_t0() - t_ple_join0).count();
            }
            if (!ple_fetch_ok) {
                err = ple_fetch_err.empty() ? "async PLE fetch failed" : ple_fetch_err;
                return fail();
            }
            // Prefetch the next chunk's rows while this chunk runs layers 2..L (no other PLE fetch runs until the
            // next forward_prefill_gpu joins this thread).
            static const bool ple_prefetch_next = []() {
                const char* env = std::getenv("EXTENSA_PLE_PREFETCH_NEXT");
                return !(env != nullptr && env[0] == '0' && env[1] == '\0');
            }();
            if (ple_prefetch_next && ple_next_tokens_ != nullptr && ple_next_count_ > 0u) {
                const int32_t* nt = ple_next_tokens_;
                const uint32_t nn = ple_next_count_;
                ple_next_tokens_ = nullptr;
                ple_next_count_ = 0u;
                bool valid = true;
                for (uint32_t t = 0; t < nn; ++t) {
                    if (nt[t] < 0 || static_cast<uint32_t>(nt[t]) >= S::kVocabSize) { valid = false; break; }
                }
                if (valid) {
                    ple_pf_rows_.resize(static_cast<size_t>(nn) * S::kPleNumHeads);
                    int32_t p1 = next_prev_tok1, p2 = next_prev_tok2;
                    for (uint32_t t = 0; t < nn; ++t) {
                        compute_ple_row_ids(nt[t], p1, p2, w_->ple, ple_pf_rows_.data() + static_cast<size_t>(t) * S::kPleNumHeads);
                        p2 = p1;
                        p1 = nt[t];
                    }
                    if (ple_pf_buf_.size() < static_cast<size_t>(nn) * S::kPleEmbedDim) {
                        ple_pf_buf_.resize(static_cast<size_t>(nn) * S::kPleEmbedDim);
                    }
                    ple_pf_ok_ = false;
                    ple_pf_err_.clear();
                    ple_pf_n_ = nn;
                    ple_pf_thread_ = std::thread([this, nn]() {
                        ple_pf_ok_ = fetch_ple_batch_with_cache(ple_pf_rows_.data(), nn, ple_pf_buf_.data(), ple_pf_err_);
                    });
                }
            }

            const auto t_ple_gpu0 = moe_subprofile ? pf_t0() : std::chrono::steady_clock::time_point{};
            const uint32_t n_ple_tiles = (batch + T - 1u) / T;
            uint8_t* d_ple_alt = use_fp8_tc
                                     ? reinterpret_cast<uint8_t*>(d_w_bf16_extra)
                                     : (pf_f32 ? (reinterpret_cast<uint8_t*>(d_w_f32_extra) + (16ull << 20))
                                               : (reinterpret_cast<uint8_t*>(d_w_bf16_extra) + (8ull << 20)));
            uint8_t* d_ple_dev[2] = {d_t_ple, d_ple_alt};
            void* ev_tile_comp[2] = {ev_commit_fork_, ev_commit_done_};
            const bool use_ple_overlap = ple_overlap_enabled && (commit_stream_ != nullptr) && (n_ple_tiles > 1u);

            auto enqueue_ple_tile_commit = [&](uint32_t tile_idx) -> bool {
                const uint32_t buf_i = tile_idx & 1u;
                const uint32_t off = tile_idx * T;
                const uint32_t tc = std::min<uint32_t>(T, batch - off);
                if (tile_idx >= 2u) {
                    if (!cuda_event_sync(ev_tile_h2d[buf_i], err)) return false;
                    if (!cuda_stream_wait_event(commit_stream_, ev_tile_comp[buf_i], err)) return false;
                }
                uint8_t* h_ple = h_ple_bufs[buf_i];
                std::memcpy(h_ple, ple_mega_buf_.data() + static_cast<size_t>(off) * S::kPleEmbedDim,
                            static_cast<size_t>(tc) * S::kPleEmbedDim);
                if (!cuda_copy_h2d_async(d_ple_dev[buf_i], h_ple, static_cast<size_t>(tc) * S::kPleEmbedDim,
                                         commit_stream_, err)) {
                    return false;
                }
                return cuda_event_record(ev_tile_h2d[buf_i], commit_stream_, err);
            };

            if (use_ple_overlap) {
                // Ensure stream_ finished Layer 0's d_w_bf16_extra use before commit_stream_ stages tile 1 into d_ple_alt!
                if (!cuda_event_record(ev_commit_fork_, stream_, err)) return fail();
                if (!cuda_stream_wait_event(commit_stream_, ev_commit_fork_, err)) return fail();
                if (!enqueue_ple_tile_commit(0u)) return fail();
            }

            for (uint32_t tile_idx = 0; tile_idx < n_ple_tiles; ++tile_idx) {
                const uint32_t off = tile_idx * T;
                const uint32_t tc = std::min<uint32_t>(T, batch - off);
                const uint32_t buf_i = tile_idx & 1u;
                uint8_t* d_cur_ple = use_ple_overlap ? d_ple_dev[buf_i] : d_t_ple;
                if (use_ple_overlap) {
                    if (!cuda_stream_wait_event(stream_, ev_tile_h2d[buf_i], err)) return fail();
                } else {
                    if (tile_idx >= 2u) {
                        if (!cuda_event_sync(ev_tile_h2d[buf_i], err)) return fail();
                    }
                    uint8_t* h_ple = h_ple_bufs[buf_i];
                    std::memcpy(h_ple, ple_mega_buf_.data() + static_cast<size_t>(off) * S::kPleEmbedDim,
                                static_cast<size_t>(tc) * S::kPleEmbedDim);
                    if (!cuda_copy_h2d_async(d_cur_ple, h_ple, static_cast<size_t>(tc) * S::kPleEmbedDim, stream_, err))
                        return fail();
                    if (!cuda_event_record(ev_tile_h2d[buf_i], stream_, err)) return fail();
                }

                float* val_tile = d_m_block_out + static_cast<size_t>(off) * S::kHiddenSize;
                if (pf_f32) {
                    if (!kernels::ple_dequant_fp8(d_cur_ple, w_->ple.weight_scale, d_t_tmp2048, tc * S::kPleEmbedDim, stream_, err))
                        return fail();
                    if (!blas_.gemm_f32_raw(w_ple_k_f32, d_t_tmp2048, d_t_tmp8192, tc, S::kHcStreamDim, S::kPleEmbedDim, stream_, err))
                        return fail();
                    if (!blas_.gemm_f32_raw(w_ple_v_f32, d_t_tmp2048, val_tile, tc, S::kHiddenSize, S::kPleEmbedDim, stream_, err))
                        return fail();
                } else if (use_fp8_tc) {
                    // d_cur_ple is ALREADY FP8-E4M3 with uniform scale w_->ple.weight_scale (skips dequant + BF16 convert!)
                    if (!blas_.gemm_fp8_raw(w_ple_k_fp8, w_->ple_key_proj.row_scales, d_cur_ple, d_ple_x_sc, d_t_tmp8192,
                                            tc, S::kHcStreamDim, S::kPleEmbedDim, ops::BlasContext::kQ6Fp8Alpha, stream_, err))
                        return fail();
                    if (!blas_.gemm_fp8_raw(w_ple_v_fp8, w_->ple_val_proj.row_scales, d_cur_ple, d_ple_x_sc,
                                            val_tile, tc, S::kHiddenSize, S::kPleEmbedDim, ops::BlasContext::kQ6Fp8Alpha, stream_, err))
                        return fail();
                } else {
                    if (!kernels::ple_dequant_fp8(d_cur_ple, w_->ple.weight_scale, d_t_tmp2048, tc * S::kPleEmbedDim, stream_, err))
                        return fail();
                    if (!blas_.convert_f32_to_bf16(d_t_tmp2048, d_t_x_bf16, tc * S::kPleEmbedDim, stream_, err)) return fail();
                    if (!blas_.gemm_bf16_raw(w_ple_k_bf16, d_t_x_bf16, d_t_tmp8192, tc, S::kHcStreamDim, S::kPleEmbedDim, stream_, err))
                        return fail();
                    if (!blas_.gemm_bf16_raw(w_ple_v_bf16, d_t_x_bf16, val_tile, tc, S::kHiddenSize, S::kPleEmbedDim, stream_, err))
                        return fail();
                }

                if (use_ple_overlap) {
                    if (!cuda_event_record(ev_tile_comp[buf_i], stream_, err)) return fail();
                    if (tile_idx + 1u < n_ple_tiles) {
                        if (!enqueue_ple_tile_commit(tile_idx + 1u)) return fail();
                    }
                }

                float* R_tile = d_m_R + static_cast<size_t>(off) * S::kHcStreamDim;
                if (ple_fused_enabled) {
                    // Phase 8C fused PLE post-GEMM: 1 register-cached norm+gate+conv_norm kernel + gated dilated conv
                    // (eliminates 3 kernel launches and 275 MiB materialized gated buffer!).
                    if (!kernels::ple_norm_gate_conv_norm(d_t_tmp8192, R_tile, val_tile,
                                                          w_->ple_norm_key, w_->ple_norm_query, w_->ple_norm_conv,
                                                          d_t_xn, d_t_small_b, S::kHiddenSize, S::kHcCount,
                                                          eps, stream_, err, tc))
                        return fail();
                    if (!kernels::ple_dilated_conv_residual_gated_window(d_ple_hist_, d_t_xn, w_->ple_conv1d,
                                                                         val_tile, d_t_small_b, R_tile,
                                                                         S::kHiddenSize, S::kHcCount, tc, stream_, err))
                        return fail();
                } else {
                    if (!kernels::rmsnorm_per_stream(d_t_tmp8192, w_->ple_norm_key, d_t_xn,
                                                     S::kHiddenSize, S::kHcCount, eps, stream_, err, tc))
                        return fail();
                    if (!kernels::rmsnorm_per_stream(R_tile, w_->ple_norm_query, d_t_hc_gate,
                                                     S::kHiddenSize, S::kHcCount, eps, stream_, err, tc))
                        return fail();
                    if (!kernels::ple_gate_broadcast(d_t_xn, d_t_hc_gate, val_tile,
                                                     d_t_tmp8192, S::kHiddenSize, S::kHcCount, stream_, err, tc))
                        return fail();
                    if (!kernels::rmsnorm_per_stream(d_t_tmp8192, w_->ple_norm_conv, d_t_xn,
                                                     S::kHiddenSize, S::kHcCount, eps, stream_, err, tc))
                        return fail();
                    if (!kernels::ple_dilated_conv_residual_window(d_ple_hist_, d_t_xn, w_->ple_conv1d, d_t_tmp8192,
                                                                   R_tile, S::kHcStreamDim, tc, stream_, err))
                        return fail();
                }
            }
            if (moe_subprofile) {
                pf_add(t_ple_gpu0, sub_ple_gpu_ms);
            }
            pf_add(tp0, pf_ple_ms);
        }

        // Attn HC Read (fuses previous layer's MLP HC Write on 38 layers l=1..38 + Phase 14C fused FP8/BF16 output!)
        const auto thc0 = pf_t0();
        const bool attn_fp8_prequant = hc_v2 && use_fp8_tc;
        const size_t attn_fp8_bytes = (static_cast<size_t>(batch) * S::kHiddenSize + 255ull) & ~255ull;
        uint8_t* d_m_attn_fp8 = attn_fp8_prequant ? reinterpret_cast<uint8_t*>(d_m_shared_out) : nullptr;
        auto* d_m_attn_sc = attn_fp8_prequant ? reinterpret_cast<float*>(d_m_attn_fp8 + attn_fp8_bytes) : nullptr;
        const bool need_attn_f32 =
            !attn_fp8_prequant || (drafter_ && l > 0u && keep_taps > 0u && drafter_->tap_slot(l - 1u) >= 0);
        uint16_t* attn_mixed_bf16 =
            ((!pf_f32 && !use_fp8_tc) || (attn_fp8_prequant && !lw.is_qsa)) ? d_m_mixed_bf16 : nullptr;
        if (!run_hc_tiled(lw.attn_hc, /*has_inject=*/true, /*post_res_from_block_out=*/pending_mlp_post_res,
                          attn_mixed_bf16, d_m_attn_fp8, d_m_attn_sc, need_attn_f32))
            return fail();
        pending_mlp_post_res = false;
        pf_add(thc0, pf_hc_ms);

        // DFlash2 learned HC mixed-input taps (only last sliding_window tokens!)
        if (drafter_ && l > 0 && keep_taps > 0) {
            const int slot = drafter_->tap_slot(l - 1u);
            if (slot >= 0) {
                if (!drafter_->record_tap_mixed_to(d_m_mixed + static_cast<size_t>(tap_start) * S::kHiddenSize,
                                                   d_m_taps, keep_taps, static_cast<uint32_t>(slot), stream_, err))
                    return fail();
            }
        }

        // Attention (GDN or QSA), tiled with dequant-once + Phase 7A FP8 TC & 512-token super-tiles (or sm_61 FP32)!
        if (!lw.is_qsa) {
            const auto tg0 = pf_t0();
            // Alias Chunk-64 WY GDN prefill scratch onto idle 16 MiB d_m_moe_inter (needs <= 9.0 MiB for T<=256; 0 extra VRAM!).
            EXTENSA_ASSERT(kernels::gdn_wy_prefill_scratch_bytes(T, S::kGdnValHeads) <=
                           static_cast<uint64_t>(kMaxWavePairs) * S::kMoeInter * sizeof(uint16_t));
            if (pf_f32) {
                float* w_qkv_f32 = d_w_f32_primary;                                                     // 64 MiB
                float* w_z_f32 = d_w_f32_extra;                                                         // 32 MiB
                float* w_out_f32 = d_w_f32_extra + static_cast<size_t>(S::kGdnValDim) * S::kHiddenSize; // 32 MiB
                float* w_in_a_f32 = d_w_small_f32;
                float* w_in_b_f32 = d_w_small_f32 + static_cast<size_t>(S::kGdnValHeads) * S::kHiddenSize;
                if (!blas_.dequant_q6_to_f32(lw.gdn_qkv, w_qkv_f32, stream_, err)) return fail();
                if (!blas_.dequant_q6_to_f32(lw.gdn_z, w_z_f32, stream_, err)) return fail();
                if (!blas_.dequant_q6_to_f32(lw.gdn_out, w_out_f32, stream_, err)) return fail();
                if (!blas_.convert_bf16_to_f32(lw.gdn_in_a, w_in_a_f32, S::kGdnValHeads * S::kHiddenSize, stream_, err)) return fail();
                if (!blas_.convert_bf16_to_f32(lw.gdn_in_b, w_in_b_f32, S::kGdnValHeads * S::kHiddenSize, stream_, err)) return fail();
                for (uint32_t off = 0; off < batch; off += T) {
                    const uint32_t tc = std::min<uint32_t>(T, batch - off);
                    const float* mx_f32 = d_m_mixed + static_cast<size_t>(off) * S::kHiddenSize;
                    if (!blas_.gemm_f32_raw(w_qkv_f32, mx_f32, d_t_tmp8192, tc, S::kGdnQkvDim, S::kHiddenSize, stream_, err)) return fail();
                    if (!blas_.gemm_f32_raw(w_z_f32, mx_f32, d_t_tmp4096, tc, S::kGdnValDim, S::kHiddenSize, stream_, err)) return fail();
                    if (!blas_.gemm_f32_raw(w_in_a_f32, mx_f32, d_t_small_a, tc, S::kGdnValHeads, S::kHiddenSize, stream_, err)) return fail();
                    if (!blas_.gemm_f32_raw(w_in_b_f32, mx_f32, d_t_small_b, tc, S::kGdnValHeads, S::kHiddenSize, stream_, err)) return fail();
                    if (!kernels::gdn_conv_silu_prefill_par(d_gdn_conv_hist_[gdn_idx], d_t_tmp8192, lw.gdn_conv1d, d_t_xn,
                                                            tc, S::kGdnQkvDim, stream_, err))
                        return fail();
                    if (!kernels::gdn_preprocess_window(d_t_xn, d_t_small_a, d_t_small_b, lw.gdn_dt_bias, lw.gdn_a_negexp,
                                                        d_t_small_a, d_t_small_b, tc, S::kGdnQkvDim, S::kGdnKeyDim,
                                                        S::kGdnKeyHeads, S::kGdnValHeads, S::kGdnHeadDim, eps, stream_, err))
                        return fail();
                    if (gdn_state_fp16_) {
                        if (!kernels::gdn_recurrent_window_f16(static_cast<uint16_t*>(d_gdn_state_[gdn_idx]),
                                                               d_t_xn, d_t_small_a, d_t_small_b, d_t_tmp4096,
                                                               tc, S::kGdnQkvDim, S::kGdnKeyDim, S::kGdnKeyHeads, S::kGdnValHeads,
                                                               stream_, err, d_t_tmp4096, lw.gdn_norm, eps, /*write_state=*/true,
                                                               /*raw_out_scratch_dev=*/d_t_tmp8192))
                            return fail();
                    } else {
                        if (!kernels::gdn_recurrent_window(static_cast<float*>(d_gdn_state_[gdn_idx]),
                                                           d_t_xn, d_t_small_a, d_t_small_b, d_t_tmp4096,
                                                           tc, S::kGdnQkvDim, S::kGdnKeyDim, S::kGdnKeyHeads, S::kGdnValHeads,
                                                           stream_, err, d_t_tmp4096, lw.gdn_norm, eps, /*write_state=*/true))
                            return fail();
                    }
                    if (!blas_.gemm_f32_raw(w_out_f32, d_t_tmp4096, d_m_block_out + static_cast<size_t>(off) * S::kHiddenSize,
                                            tc, S::kHiddenSize, S::kGdnValDim, stream_, err))
                        return fail();
                }
            } else if (use_fp8_tc) {
                // All 3 FP8 weights fit in 32 MiB d_w_bf16_primary, freeing ALL 32 MiB d_w_bf16_extra for 512-token super-tiles!
                auto* wp = reinterpret_cast<uint8_t*>(d_w_bf16_primary);
                uint8_t* w_qkv = wp;                                                              // 16 MiB (8192 x 2048)
                uint8_t* w_z = wp + (16ull << 20);                                                //  8 MiB (4096 x 2048)
                uint8_t* w_out = wp + (24ull << 20);                                              //  8 MiB (2048 x 4096)
                if (!blas_.dequant_q6_to_fp8(lw.gdn_qkv, w_qkv, stream_, err)) return fail();
                if (!blas_.dequant_q6_to_fp8(lw.gdn_z, w_z, stream_, err)) return fail();
                if (!blas_.dequant_q6_to_fp8(lw.gdn_out, w_out, stream_, err)) return fail();

                const bool wy_legacy = kernels::gdn_wy_use_legacy();
                auto* ex = reinterpret_cast<uint8_t*>(d_w_bf16_extra);
                if (!wy_legacy) {
                    // Phase 8B: 1024-token FP16 super-tile cuts GDN FP8 weight reloads 2x (17 -> 9 waves @ 8.4K)
                    // AND halves post-conv QKV + raw_out DRAM traffic at ZERO extra VRAM!
                    //   d_w_bf16_extra (32 MiB):
                    //     0.00..2.00 MiB: d_mx_fp8       (1024 x 2048 FP8)
                    //     2.00..2.26 MiB: d_mx_sc, d_in_a, d_in_b
                    //     2.50..6.50 MiB: d_out_in_fp8   (1024 x 4096 FP8)
                    //     6.50..6.51 MiB: d_out_in_sc
                    //     6.75..14.75MiB: d_z_super_bf16 (1024 x 4096 BF16)
                    //    15.00..19.00MiB: d_mx_bf16      (1024 x 2048 BF16; dead after gdn_in_a/b)
                    //    15.00..31.00MiB: d_qkv_conv_f16 (1024 x 8192 FP16; aliases dead d_mx_bf16!)
                    //   d_m_moe_inter (16 MiB, idle during GDN):
                    //     Phase 1: 0..16 MiB = d_qkv_super_bf16 (1024 x 8192 BF16; dead after conv!)
                    //     Phase 2: 0..5 MiB  = d_wy_scratch (V3 needs 4.75 MiB @ 1024)
                    //              5..13 MiB = d_gdn_raw_f16 (1024 x 4096 FP16)
                    constexpr uint32_t kGdnSuper = 1024u;
                    uint8_t* d_mx_fp8 = ex;                                                            //  2.00 MiB
                    auto* d_mx_sc = reinterpret_cast<float*>(ex + (2ull << 20));                       //  4 KiB
                    auto* d_in_a = reinterpret_cast<float*>(ex + (2ull << 20) + 4096ull);              // 128 KiB
                    auto* d_in_b = reinterpret_cast<float*>(ex + (2ull << 20) + 135168ull);            // 128 KiB
                    uint8_t* d_out_in_fp8 = ex + (2560ull << 10);                                      //  4.00 MiB @ 2.50M
                    auto* d_out_in_sc = reinterpret_cast<float*>(ex + (6656ull << 10));                //  4 KiB    @ 6.50M
                    auto* d_z_super_bf16 = reinterpret_cast<uint16_t*>(ex + (6912ull << 10));          //  8.00 MiB @ 6.75M
                    auto* d_mx_bf16 = reinterpret_cast<uint16_t*>(ex + (15ull << 20));                 //  4.00 MiB @ 15.0M
                    auto* d_qkv_conv_f16 = reinterpret_cast<uint16_t*>(ex + (15ull << 20));            // 16.00 MiB @ 15.0M
                    auto* d_moe_u8 = reinterpret_cast<uint8_t*>(d_m_moe_inter);
                    auto* d_qkv_super_bf16 = reinterpret_cast<uint16_t*>(d_moe_u8);                    // 16.00 MiB
                    uint8_t* d_wy_scratch_super = d_moe_u8;                                            //  5.00 MiB (<= 4.75M)
                    auto* d_gdn_raw_f16 = reinterpret_cast<uint16_t*>(d_moe_u8 + (5ull << 20));        //  8.00 MiB @ 5.0M
                    EXTENSA_ASSERT(kernels::gdn_wy_prefill_scratch_bytes(kGdnSuper, S::kGdnValHeads, 0) <= (5ull << 20));
                    EXTENSA_ASSERT(static_cast<uint64_t>(kGdnSuper) * S::kGdnQkvDim * sizeof(uint16_t) <=
                                   static_cast<uint64_t>(kMaxWavePairs) * S::kMoeInter * sizeof(uint16_t));

                    for (uint32_t off = 0u; off < batch; off += kGdnSuper) {
                        const uint32_t sc = std::min<uint32_t>(kGdnSuper, batch - off);
                        const uint8_t* cur_mx_fp8 = d_mx_fp8;
                        const float* cur_mx_sc = d_mx_sc;
                        const uint16_t* cur_mx_bf16 = d_mx_bf16;
                        if (attn_fp8_prequant) {
                            cur_mx_fp8 = d_m_attn_fp8 + static_cast<size_t>(off) * S::kHiddenSize;
                            cur_mx_sc = d_m_attn_sc + off;
                            cur_mx_bf16 = d_m_mixed_bf16 + static_cast<size_t>(off) * S::kHiddenSize;
                        } else {
                            if (!blas_.quantize_f32_to_fp8_and_bf16(d_m_mixed + static_cast<size_t>(off) * S::kHiddenSize,
                                                                    d_mx_fp8, d_mx_sc, d_mx_bf16, sc, S::kHiddenSize, stream_, err))
                                return fail();
                        }
                        if (!blas_.gemm_fp8_raw_to_bf16(w_qkv, lw.gdn_qkv.row_scales, cur_mx_fp8, cur_mx_sc, d_qkv_super_bf16,
                                                        sc, S::kGdnQkvDim, S::kHiddenSize, ops::BlasContext::kQ6Fp8Alpha, stream_, err))
                            return fail();
                        if (!blas_.gemm_fp8_raw_to_bf16(w_z, lw.gdn_z.row_scales, cur_mx_fp8, cur_mx_sc, d_z_super_bf16,
                                                        sc, S::kGdnValDim, S::kHiddenSize, ops::BlasContext::kQ6Fp8Alpha, stream_, err))
                            return fail();
                        if (!blas_.gemm_bf16_raw(lw.gdn_in_a, cur_mx_bf16, d_in_a, sc, S::kGdnValHeads, S::kHiddenSize, stream_, err))
                            return fail();
                        if (!blas_.gemm_bf16_raw(lw.gdn_in_b, cur_mx_bf16, d_in_b, sc, S::kGdnValHeads, S::kHiddenSize, stream_, err))
                            return fail();

                        if (sc >= 16u) {
                            if (!kernels::gdn_conv_silu_prefill_par_bf16in_f16out(d_gdn_conv_hist_[gdn_idx], d_qkv_super_bf16,
                                                                                  lw.gdn_conv1d, d_qkv_conv_f16, sc, S::kGdnQkvDim,
                                                                                  stream_, err))
                                return fail();
                            if (!kernels::gdn_wy_prefill_f16io(d_gdn_state_[gdn_idx], gdn_state_fp16_,
                                                               d_qkv_conv_f16, d_in_a, d_in_b,
                                                               lw.gdn_dt_bias, lw.gdn_a_negexp,
                                                               d_wy_scratch_super, d_gdn_raw_f16,
                                                               sc, S::kGdnQkvDim, S::kGdnKeyDim,
                                                               S::kGdnKeyHeads, S::kGdnValHeads,
                                                               eps, stream_, err, /*write_state=*/true))
                                return fail();
                            if (!kernels::gdn_out_norm_gate_f16in_bf16z_to_fp8(d_gdn_raw_f16, d_z_super_bf16, lw.gdn_norm,
                                                                               d_out_in_fp8, d_out_in_sc,
                                                                               S::kGdnValHeads, S::kGdnHeadDim, eps, stream_, err, sc))
                                return fail();
                        } else {
                            if (!kernels::gdn_conv_silu_prefill_par_bf16in(d_gdn_conv_hist_[gdn_idx], d_qkv_super_bf16,
                                                                           lw.gdn_conv1d, d_t_xn, sc, S::kGdnQkvDim, stream_, err))
                                return fail();
                            if (!kernels::gdn_preprocess_window(d_t_xn, d_in_a, d_in_b, lw.gdn_dt_bias, lw.gdn_a_negexp,
                                                                d_in_a, d_in_b, sc, S::kGdnQkvDim, S::kGdnKeyDim,
                                                                S::kGdnKeyHeads, S::kGdnValHeads, S::kGdnHeadDim, eps, stream_, err))
                                return fail();
                            if (gdn_state_fp16_) {
                                if (!kernels::gdn_recurrent_window_f16(static_cast<uint16_t*>(d_gdn_state_[gdn_idx]),
                                                                       d_t_xn, d_in_a, d_in_b, d_t_tmp8192,
                                                                       sc, S::kGdnQkvDim, S::kGdnKeyDim, S::kGdnKeyHeads, S::kGdnValHeads,
                                                                       stream_, err, /*z_dev=*/nullptr, /*gamma_dev=*/nullptr, eps, /*write_state=*/true))
                                    return fail();
                            } else {
                                if (!kernels::gdn_recurrent_window(static_cast<float*>(d_gdn_state_[gdn_idx]),
                                                                   d_t_xn, d_in_a, d_in_b, d_t_tmp8192,
                                                                   sc, S::kGdnQkvDim, S::kGdnKeyDim, S::kGdnKeyHeads, S::kGdnValHeads,
                                                                   stream_, err, /*z_dev=*/nullptr, /*gamma_dev=*/nullptr, eps, /*write_state=*/true))
                                    return fail();
                            }
                            if (!kernels::gdn_out_norm_gate_bf16z_to_fp8(d_t_tmp8192, d_z_super_bf16, lw.gdn_norm,
                                                                         d_out_in_fp8, d_out_in_sc,
                                                                         S::kGdnValHeads, S::kGdnHeadDim, eps, stream_, err, sc))
                                return fail();
                        }
                        if (!blas_.gemm_fp8_raw(w_out, lw.gdn_out.row_scales, d_out_in_fp8, d_out_in_sc,
                                                d_m_block_out + static_cast<size_t>(off) * S::kHiddenSize,
                                                sc, S::kHiddenSize, S::kGdnValDim, ops::BlasContext::kQ6Fp8Alpha, stream_, err))
                            return fail();
                    }
                } else {
                    // Legacy EXTENSA_GDN_WY_LEGACY=1 path: 512-token super-tile with 256-token Chunk-64 BF16 WY sub-tiles!
                    constexpr uint32_t kGdnSuper = 512u;
                    uint8_t* d_mx_fp8 = ex;                                                           //  1 MiB (512 x 2048)
                    auto* d_mx_sc = reinterpret_cast<float*>(ex + (1ull << 20));                      //  2 KiB
                    auto* d_in_a = reinterpret_cast<float*>(ex + (1ull << 20) + 4096ull);             // 64 KiB (512 x 32)
                    auto* d_in_b = reinterpret_cast<float*>(ex + (1ull << 20) + 69632ull);            // 64 KiB (512 x 32)
                    uint8_t* d_out_in_fp8 = ex + (2ull << 20);                                        //  2 MiB (512 x 4096)
                    auto* d_out_in_sc = reinterpret_cast<float*>(ex + (4ull << 20));                  //  2 KiB
                    auto* d_mx_bf16 = reinterpret_cast<uint16_t*>(ex + (5ull << 20));                 //  2 MiB (512 x 2048 BF16)
                    auto* d_z_super_bf16 = reinterpret_cast<uint16_t*>(ex + (7ull << 20));            //  4 MiB (512 x 4096 BF16)
                    auto* d_qkv_super_bf16 = reinterpret_cast<uint16_t*>(ex + (11ull << 20));         //  8 MiB (512 x 8192 BF16)

                    for (uint32_t off = 0u; off < batch; off += kGdnSuper) {
                        const uint32_t sc = std::min<uint32_t>(kGdnSuper, batch - off);
                        const uint8_t* cur_mx_fp8 = d_mx_fp8;
                        const float* cur_mx_sc = d_mx_sc;
                        const uint16_t* cur_mx_bf16 = d_mx_bf16;
                        if (attn_fp8_prequant) {
                            cur_mx_fp8 = d_m_attn_fp8 + static_cast<size_t>(off) * S::kHiddenSize;
                            cur_mx_sc = d_m_attn_sc + off;
                            cur_mx_bf16 = d_m_mixed_bf16 + static_cast<size_t>(off) * S::kHiddenSize;
                        } else {
                            if (!blas_.quantize_f32_to_fp8_and_bf16(d_m_mixed + static_cast<size_t>(off) * S::kHiddenSize,
                                                                    d_mx_fp8, d_mx_sc, d_mx_bf16, sc, S::kHiddenSize, stream_, err))
                                return fail();
                        }
                        if (!blas_.gemm_fp8_raw_to_bf16(w_qkv, lw.gdn_qkv.row_scales, cur_mx_fp8, cur_mx_sc, d_qkv_super_bf16,
                                                        sc, S::kGdnQkvDim, S::kHiddenSize, ops::BlasContext::kQ6Fp8Alpha, stream_, err))
                            return fail();
                        if (!blas_.gemm_fp8_raw_to_bf16(w_z, lw.gdn_z.row_scales, cur_mx_fp8, cur_mx_sc, d_z_super_bf16,
                                                        sc, S::kGdnValDim, S::kHiddenSize, ops::BlasContext::kQ6Fp8Alpha, stream_, err))
                            return fail();
                        if (!blas_.gemm_bf16_raw(lw.gdn_in_a, cur_mx_bf16, d_in_a, sc, S::kGdnValHeads, S::kHiddenSize, stream_, err))
                            return fail();
                        if (!blas_.gemm_bf16_raw(lw.gdn_in_b, cur_mx_bf16, d_in_b, sc, S::kGdnValHeads, S::kHiddenSize, stream_, err))
                            return fail();

                        for (uint32_t sub = 0u; sub < sc; sub += T) {
                            const uint32_t tc = std::min<uint32_t>(T, sc - sub);
                            const uint16_t* qkv_sub = d_qkv_super_bf16 + static_cast<size_t>(sub) * S::kGdnQkvDim;
                            const uint16_t* z_sub = d_z_super_bf16 + static_cast<size_t>(sub) * S::kGdnValDim;
                            float* a_sub = d_in_a + static_cast<size_t>(sub) * S::kGdnValHeads;
                            float* b_sub = d_in_b + static_cast<size_t>(sub) * S::kGdnValHeads;
                            if (!kernels::gdn_conv_silu_prefill_par_bf16in(d_gdn_conv_hist_[gdn_idx], qkv_sub, lw.gdn_conv1d, d_t_xn,
                                                                           tc, S::kGdnQkvDim, stream_, err))
                                return fail();
                            if (tc >= 16u) {
                                if (!kernels::gdn_wy_prep(d_t_xn, a_sub, b_sub, lw.gdn_dt_bias, lw.gdn_a_negexp,
                                                          d_m_moe_inter, tc, S::kGdnQkvDim, S::kGdnKeyDim,
                                                          S::kGdnKeyHeads, S::kGdnValHeads, eps, stream_, err))
                                    return fail();
                                if (gdn_state_fp16_) {
                                    if (!kernels::gdn_wy_state_and_out_f16(static_cast<uint16_t*>(d_gdn_state_[gdn_idx]),
                                                                           d_m_moe_inter, d_t_tmp8192,
                                                                           tc, S::kGdnValHeads, stream_, err, /*write_state=*/true))
                                        return fail();
                                } else {
                                    if (!kernels::gdn_wy_state_and_out(static_cast<float*>(d_gdn_state_[gdn_idx]),
                                                                       d_m_moe_inter, d_t_tmp8192,
                                                                       tc, S::kGdnValHeads, stream_, err, /*write_state=*/true))
                                        return fail();
                                }
                            } else {
                                if (!kernels::gdn_preprocess_window(d_t_xn, a_sub, b_sub, lw.gdn_dt_bias, lw.gdn_a_negexp,
                                                                    a_sub, b_sub, tc, S::kGdnQkvDim, S::kGdnKeyDim,
                                                                    S::kGdnKeyHeads, S::kGdnValHeads, S::kGdnHeadDim, eps, stream_, err))
                                    return fail();
                                if (gdn_state_fp16_) {
                                    if (!kernels::gdn_recurrent_window_f16(static_cast<uint16_t*>(d_gdn_state_[gdn_idx]),
                                                                           d_t_xn, a_sub, b_sub, d_t_tmp8192,
                                                                           tc, S::kGdnQkvDim, S::kGdnKeyDim, S::kGdnKeyHeads, S::kGdnValHeads,
                                                                           stream_, err, /*z_dev=*/nullptr, /*gamma_dev=*/nullptr, eps, /*write_state=*/true))
                                        return fail();
                                } else {
                                    if (!kernels::gdn_recurrent_window(static_cast<float*>(d_gdn_state_[gdn_idx]),
                                                                       d_t_xn, a_sub, b_sub, d_t_tmp8192,
                                                                       tc, S::kGdnQkvDim, S::kGdnKeyDim, S::kGdnKeyHeads, S::kGdnValHeads,
                                                                       stream_, err, /*z_dev=*/nullptr, /*gamma_dev=*/nullptr, eps, /*write_state=*/true))
                                        return fail();
                                }
                            }
                            if (!kernels::gdn_out_norm_gate_bf16z_to_fp8(d_t_tmp8192, z_sub, lw.gdn_norm,
                                                                         d_out_in_fp8 + static_cast<size_t>(sub) * S::kGdnValDim,
                                                                         d_out_in_sc + sub, S::kGdnValHeads, S::kGdnHeadDim,
                                                                         eps, stream_, err, tc))
                                return fail();
                        }
                        if (!blas_.gemm_fp8_raw(w_out, lw.gdn_out.row_scales, d_out_in_fp8, d_out_in_sc,
                                                d_m_block_out + static_cast<size_t>(off) * S::kHiddenSize,
                                                sc, S::kHiddenSize, S::kGdnValDim, ops::BlasContext::kQ6Fp8Alpha, stream_, err))
                            return fail();
                    }
                }
            } else {
                uint16_t* w_qkv = d_w_bf16_primary;                                            // 32 MiB (8192 x 2048)
                uint16_t* w_z = d_w_bf16_extra;                                                 // 16 MiB (4096 x 2048)
                uint16_t* w_out = d_w_bf16_extra + static_cast<size_t>(S::kGdnValDim) * S::kHiddenSize;  // 16 MiB (2048 x 4096)
                if (!blas_.dequant_q6_to_bf16(lw.gdn_qkv, w_qkv, stream_, err)) return fail();
                if (!blas_.dequant_q6_to_bf16(lw.gdn_z, w_z, stream_, err)) return fail();
                if (!blas_.dequant_q6_to_bf16(lw.gdn_out, w_out, stream_, err)) return fail();

                for (uint32_t off = 0; off < batch; off += T) {
                    const uint32_t tc = std::min<uint32_t>(T, batch - off);
                    const uint16_t* mx_bf16 = d_m_mixed_bf16 + static_cast<size_t>(off) * S::kHiddenSize;
                    if (!blas_.gemm_bf16_raw(w_qkv, mx_bf16, d_t_tmp8192, tc, S::kGdnQkvDim, S::kHiddenSize, stream_, err)) return fail();
                    if (!blas_.gemm_bf16_raw(w_z, mx_bf16, d_t_tmp4096, tc, S::kGdnValDim, S::kHiddenSize, stream_, err)) return fail();
                    if (!blas_.gemm_bf16_raw(lw.gdn_in_a, mx_bf16, d_t_small_a, tc, S::kGdnValHeads, S::kHiddenSize, stream_, err))
                        return fail();
                    if (!blas_.gemm_bf16_raw(lw.gdn_in_b, mx_bf16, d_t_small_b, tc, S::kGdnValHeads, S::kHiddenSize, stream_, err))
                        return fail();
                    if (!kernels::gdn_conv_silu_prefill_par(d_gdn_conv_hist_[gdn_idx], d_t_tmp8192, lw.gdn_conv1d, d_t_xn,
                                                            tc, S::kGdnQkvDim, stream_, err))
                        return fail();
                    if (tc >= 16u) {
                        if (gdn_state_fp16_) {
                            if (!kernels::gdn_wy_prefill_f16(static_cast<uint16_t*>(d_gdn_state_[gdn_idx]),
                                                             d_t_xn, d_t_small_a, d_t_small_b,
                                                             lw.gdn_dt_bias, lw.gdn_a_negexp, d_t_tmp4096,
                                                             d_m_moe_inter, tc, S::kGdnQkvDim, S::kGdnKeyDim,
                                                             S::kGdnKeyHeads, S::kGdnValHeads, stream_, err,
                                                             d_t_tmp4096, lw.gdn_norm, eps, /*write_state=*/true,
                                                             /*raw_out_scratch_dev=*/d_t_tmp8192))
                                return fail();
                        } else {
                            if (!kernels::gdn_wy_prefill(static_cast<float*>(d_gdn_state_[gdn_idx]),
                                                         d_t_xn, d_t_small_a, d_t_small_b,
                                                         lw.gdn_dt_bias, lw.gdn_a_negexp, d_t_tmp4096,
                                                         d_m_moe_inter, tc, S::kGdnQkvDim, S::kGdnKeyDim,
                                                         S::kGdnKeyHeads, S::kGdnValHeads, stream_, err,
                                                         d_t_tmp4096, lw.gdn_norm, eps, /*write_state=*/true,
                                                         /*raw_out_scratch_dev=*/d_t_tmp8192))
                                return fail();
                        }
                    } else {
                        if (!kernels::gdn_preprocess_window(d_t_xn, d_t_small_a, d_t_small_b, lw.gdn_dt_bias, lw.gdn_a_negexp,
                                                            d_t_small_a, d_t_small_b, tc, S::kGdnQkvDim, S::kGdnKeyDim,
                                                            S::kGdnKeyHeads, S::kGdnValHeads, S::kGdnHeadDim, eps, stream_, err))
                            return fail();
                        if (gdn_state_fp16_) {
                            if (!kernels::gdn_recurrent_window_f16(static_cast<uint16_t*>(d_gdn_state_[gdn_idx]),
                                                                   d_t_xn, d_t_small_a, d_t_small_b, d_t_tmp4096,
                                                                   tc, S::kGdnQkvDim, S::kGdnKeyDim, S::kGdnKeyHeads, S::kGdnValHeads,
                                                                   stream_, err, d_t_tmp4096, lw.gdn_norm, eps, /*write_state=*/true,
                                                                   /*raw_out_scratch_dev=*/d_t_tmp8192))
                                return fail();
                        } else {
                            if (!kernels::gdn_recurrent_window(static_cast<float*>(d_gdn_state_[gdn_idx]),
                                                               d_t_xn, d_t_small_a, d_t_small_b, d_t_tmp4096,
                                                               tc, S::kGdnQkvDim, S::kGdnKeyDim, S::kGdnKeyHeads, S::kGdnValHeads,
                                                               stream_, err, d_t_tmp4096, lw.gdn_norm, eps, /*write_state=*/true))
                                return fail();
                        }
                    }
                    if (!blas_.convert_f32_to_bf16(d_t_tmp4096, d_t_x_bf16, tc * S::kGdnValDim, stream_, err)) return fail();
                    if (!blas_.gemm_bf16_raw(w_out, d_t_x_bf16, d_m_block_out + static_cast<size_t>(off) * S::kHiddenSize,
                                             tc, S::kHiddenSize, S::kGdnValDim, stream_, err))
                        return fail();
                }
            }
            pf_add(tg0, pf_gdn_ms);
            ++gdn_idx;
        } else {
            const auto tq0 = pf_t0();
            if (pf_f32) {
                float* w_q_f32 = d_w_f32_primary;                                                                 // 64 MiB
                float* w_o_f32 = d_w_f32_extra;                                                                   // 32 MiB
                float* w_k_f32 = w_o_f32 + static_cast<size_t>(S::kHiddenSize) * (S::kQsaQHeads * S::kQsaHeadDim); // 4 MiB
                float* w_v_f32 = w_k_f32 + static_cast<size_t>(S::kQsaKvDim) * S::kHiddenSize;                    // 4 MiB
                float* w_idx_f32 = w_v_f32 + static_cast<size_t>(S::kQsaKvDim) * S::kHiddenSize;                  // 5 MiB (total 45 MiB <= 64 MiB!)
                const auto ts_deq = pf_t0();
                if (!blas_.dequant_q6_to_f32(lw.qsa_q, w_q_f32, stream_, err)) return fail();
                if (!blas_.dequant_q6_to_f32(lw.qsa_o, w_o_f32, stream_, err)) return fail();
                if (!blas_.dequant_q6_to_f32(lw.qsa_k, w_k_f32, stream_, err)) return fail();
                if (!blas_.dequant_q6_to_f32(lw.qsa_v, w_v_f32, stream_, err)) return fail();
                if (!blas_.dequant_q6_to_f32(lw.idx_qk, w_idx_f32, stream_, err)) return fail();
                qsa_sub_add(ts_deq, qsa_sub_deq_ms);

                for (uint32_t off = 0; off < batch; off += T) {
                    const uint32_t tc = std::min<uint32_t>(T, batch - off);
                    const int32_t cur_base = base_pos + static_cast<int32_t>(off);
                    const float* mx_f32 = d_m_mixed + static_cast<size_t>(off) * S::kHiddenSize;
                    const auto ts_proj = pf_t0();
                    if (!blas_.gemm_f32_raw(w_q_f32, mx_f32, d_t_tmp8192, tc, lw.qsa_q.rows, S::kHiddenSize, stream_, err)) return fail();
                    if (!blas_.gemm_f32_raw(w_k_f32, mx_f32, d_t_tmp512_c, tc, S::kQsaKvDim, S::kHiddenSize, stream_, err)) return fail();
                    if (!blas_.gemm_f32_raw(w_v_f32, mx_f32, d_t_tmp512_b, tc, S::kQsaKvDim, S::kHiddenSize, stream_, err)) return fail();
                    if (!blas_.gemm_f32_raw(w_idx_f32, mx_f32, d_t_tmp512, tc, S::kIdxProjOut, S::kHiddenSize, stream_, err)) return fail();
                    qsa_sub_add(ts_proj, qsa_sub_proj_ms);
                    const auto ts_kv = pf_t0();
                    const auto kv = kv_view(qsa_idx);
                    if (!kernels::qsa_prep_qkv_rope_i8_window(d_t_tmp8192, d_t_tmp512_c, d_t_tmp512_b,
                                                              lw.qsa_q_norm, lw.qsa_k_norm, d_t_hc_gate,
                                                              nullptr, nullptr, nullptr, nullptr,
                                                              cur_base, tc, S::kQsaQHeads, S::kQsaKvHeads,
                                                              S::kQsaHeadDim, S::kQsaRopeDim, eps, w_->config.rope_theta,
                                                              stream_, err, kv, 0u, rope_delta_, d_mrope_pos3d_all))
                        return fail();
                    if (!kernels::qsa_indexer_append_k_window(d_t_tmp512, S::kIdxProjOut, S::kIdxQHeads * S::kIdxHeadDim,
                                                              lw.idx_k_ln, d_idx_tail_[qsa_idx], nullptr,
                                                              cur_base, tc, S::kIdxHeadDim, S::kQsaRopeDim,
                                                              eps, w_->config.rope_theta, nullptr, 0, 0, stream_, err, kv,
                                                              0u, nullptr, rope_delta_, d_mrope_pos3d_all))
                        return fail();
                    qsa_sub_add(ts_kv, qsa_sub_kv_ms);
                    const uint32_t pf_split_floats = T * S::kHcStreamDim;
                    if (cur_base + static_cast<int32_t>(tc) <= budget) {
                        const auto ts_att = pf_t0();
                        if (!maybe_stage_nvme_kv_pages(this, qsa_idx, nullptr, 0u, false,
                                                       static_cast<uint32_t>(cur_base + static_cast<int32_t>(tc) - 1), err))
                            return fail();
                        if (!kernels::qsa_gqa_decode_i8_gated_window(d_t_hc_gate, nullptr, nullptr, nullptr, nullptr,
                                                                     d_t_tmp8192, d_t_tmp4096,
                                                                     cur_base, tc, S::kQsaQHeads, S::kQsaKvHeads,
                                                                     S::kQsaHeadDim, stream_, err, nullptr, 0, kv,
                                                                     d_t_xn, 0u, pf_split_floats))
                            return fail();
                        qsa_sub_add(ts_att, qsa_sub_attn_dense_ms);
                    } else {
                        const auto ts_is = pf_t0();
                        const uint32_t isub_cap = std::max<uint32_t>(1u, idx_score_rows);
                        for (uint32_t isub = 0u; isub < tc; isub += isub_cap) {
                            const uint32_t ic = std::min<uint32_t>(isub_cap, tc - isub);
                            if (!kernels::qsa_indexer_select_window(
                                    d_t_tmp512 + static_cast<size_t>(isub) * S::kIdxProjOut, S::kIdxProjOut,
                                    lw.idx_q_ln, nullptr, d_t_idx_scores, sparse_scores_stride,
                                    d_t_idx_cells + static_cast<size_t>(isub) * static_cast<uint32_t>(budget),
                                    cur_base + static_cast<int32_t>(isub), ic, budget,
                                    S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim,
                                    eps, w_->config.rope_theta, stream_, err, kv,
                                    0u, rope_delta_, d_mrope_pos3d_all,
                                    /*scores_full_batch=*/true, /*compact_blocks=*/false, d_t_xn))
                                return fail();
                        }
                        qsa_sub_add(ts_is, qsa_sub_idx_score_ms);
                        const auto ts_att = pf_t0();
                        if (!maybe_stage_nvme_kv_pages(this, qsa_idx, d_t_idx_cells, tc * static_cast<uint32_t>(budget),
                                                       false, static_cast<uint32_t>(cur_base + static_cast<int32_t>(tc) - 1), err))
                            return fail();
                        if (!kernels::qsa_gqa_decode_i8_gated_window(d_t_hc_gate, nullptr, nullptr, nullptr, nullptr,
                                                                     d_t_tmp8192, d_t_tmp4096,
                                                                     cur_base, tc, S::kQsaQHeads, S::kQsaKvHeads,
                                                                     S::kQsaHeadDim, stream_, err,
                                                                     d_t_idx_cells, budget, kv,
                                                                     d_t_xn, 0u, pf_split_floats))
                            return fail();
                        qsa_sub_add(ts_att, qsa_sub_attn_sparse_ms);
                    }
                    const auto ts_out = pf_t0();
                    if (!blas_.gemm_f32_raw(w_o_f32, d_t_tmp4096, d_m_block_out + static_cast<size_t>(off) * S::kHiddenSize,
                                            tc, S::kHiddenSize, S::kQsaQHeads * S::kQsaHeadDim, stream_, err))
                        return fail();
                    qsa_sub_add(ts_out, qsa_sub_out_ms);
                }
            } else if (use_fp8_tc) {
                EXTENSA_ASSERT(lw.qsa_q.rows <= S::kHcStreamDim);
                // All 5 QSA FP8 weights (27.25 MiB) fit in 32 MiB d_w_bf16_primary, freeing d_w_bf16_extra for 512-token super-tiles!
                auto* wp = reinterpret_cast<uint8_t*>(d_w_bf16_primary);
                uint8_t* w_q = wp;                                                                // 16 MiB (8192 x 2048)
                uint8_t* w_o = wp + (16ull << 20);                                                //  8 MiB (2048 x 4096)
                uint8_t* w_k = wp + (24ull << 20);                                                //  1 MiB ( 512 x 2048)
                uint8_t* w_v = wp + (25ull << 20);                                                //  1 MiB ( 512 x 2048)
                uint8_t* w_idx = wp + (26ull << 20);                                              // 1.25 MiB (640 x 2048)
                const auto ts_deq = pf_t0();
                if (!blas_.dequant_q6_to_fp8(lw.qsa_q, w_q, stream_, err)) return fail();
                if (!blas_.dequant_q6_to_fp8(lw.qsa_o, w_o, stream_, err)) return fail();
                if (!blas_.dequant_q6_to_fp8(lw.qsa_k, w_k, stream_, err)) return fail();
                if (!blas_.dequant_q6_to_fp8(lw.qsa_v, w_v, stream_, err)) return fail();
                if (!blas_.dequant_q6_to_fp8(lw.idx_qk, w_idx, stream_, err)) return fail();
                qsa_sub_add(ts_deq, qsa_sub_deq_ms);

                constexpr uint32_t kQsaSuper = 512u;
                auto* ex = reinterpret_cast<uint8_t*>(d_w_bf16_extra);
                const auto kv = kv_view(qsa_idx);
                if (kv.q4_kv && !qsa_legacy) {
                    // Phase 8A: L2-compact BF16 Q/gate + pre-quantized FP8 Q + BF16 attn out + 512-tok batched 16x64 indexer!
                    // Total active layout: 21.00 MiB <= 32 MiB, leaving 11.00 MiB for 512-tok indexer scores (0 extra n_borrow!).
                    uint8_t* d_mx_fp8 = ex;                                                       //  1.00 MiB (512 x 2048)
                    auto* d_mx_sc = reinterpret_cast<float*>(ex + (1ull << 20));                  //  2 KiB
                    auto* d_q_super_bf16 = reinterpret_cast<uint16_t*>(ex + (1ull << 20) + (256ull << 10));  // 8.00 MiB
                    auto* d_k_super = reinterpret_cast<float*>(ex + (9ull << 20) + (256ull << 10));          // 1.00 MiB
                    auto* d_v_super = reinterpret_cast<float*>(ex + (10ull << 20) + (256ull << 10));         // 1.00 MiB
                    auto* d_idx_super = reinterpret_cast<float*>(ex + (11ull << 20) + (256ull << 10));       // 1.25 MiB
                    uint8_t* d_q_fp8_super = ex + (12ull << 20) + (512ull << 10);                            // 2.00 MiB
                    auto* d_q_sc_super = reinterpret_cast<float*>(ex + (14ull << 20) + (512ull << 10));      // 32 KiB
                    auto* d_o_bf16_super = reinterpret_cast<uint16_t*>(ex + (14ull << 20) + (768ull << 10)); // 4.00 MiB
                    uint8_t* d_o_in_fp8 = ex + (18ull << 20) + (768ull << 10);                               // 2.00 MiB
                    auto* d_o_in_sc = reinterpret_cast<float*>(ex + (20ull << 20) + (768ull << 10));         // 2 KiB
                    auto* d_idx_scores_extra = reinterpret_cast<float*>(ex + (21ull << 20));                 // 11.00 MiB
                    constexpr uint64_t kIdxScoresExtraBytes = 11ull << 20;

                    for (uint32_t off = 0u; off < batch; off += kQsaSuper) {
                        const uint32_t sc = std::min<uint32_t>(kQsaSuper, batch - off);
                        const int32_t cur_base = base_pos + static_cast<int32_t>(off);

                        const auto ts_proj = pf_t0();
                        const uint8_t* cur_mx_fp8 = d_mx_fp8;
                        const float* cur_mx_sc = d_mx_sc;
                        if (attn_fp8_prequant) {
                            cur_mx_fp8 = d_m_attn_fp8 + static_cast<size_t>(off) * S::kHiddenSize;
                            cur_mx_sc = d_m_attn_sc + off;
                        } else {
                            if (!blas_.quantize_f32_to_fp8_rowwise(d_m_mixed + static_cast<size_t>(off) * S::kHiddenSize,
                                                                   d_mx_fp8, d_mx_sc, sc, S::kHiddenSize, stream_, err))
                                return fail();
                        }
                        if (!blas_.gemm_fp8_raw_to_bf16(w_q, lw.qsa_q.row_scales, cur_mx_fp8, cur_mx_sc, d_q_super_bf16,
                                                        sc, lw.qsa_q.rows, S::kHiddenSize, ops::BlasContext::kQ6Fp8Alpha,
                                                        stream_, err))
                            return fail();
                        if (!blas_.gemm_fp8_raw(w_k, lw.qsa_k.row_scales, cur_mx_fp8, cur_mx_sc, d_k_super,
                                                sc, S::kQsaKvDim, S::kHiddenSize, ops::BlasContext::kQ6Fp8Alpha, stream_, err))
                            return fail();
                        if (!blas_.gemm_fp8_raw(w_v, lw.qsa_v.row_scales, cur_mx_fp8, cur_mx_sc, d_v_super,
                                                sc, S::kQsaKvDim, S::kHiddenSize, ops::BlasContext::kQ6Fp8Alpha, stream_, err))
                            return fail();
                        if (!blas_.gemm_fp8_raw(w_idx, lw.idx_qk.row_scales, cur_mx_fp8, cur_mx_sc, d_idx_super,
                                                sc, S::kIdxProjOut, S::kHiddenSize, ops::BlasContext::kQ6Fp8Alpha, stream_, err))
                            return fail();
                        qsa_sub_add(ts_proj, qsa_sub_proj_ms);

                        const auto ts_kv = pf_t0();
                        if (!kernels::qsa_prep_qkv_rope_bf16q_fp8_window(
                                d_q_super_bf16, d_k_super, d_v_super, lw.qsa_q_norm, lw.qsa_k_norm,
                                d_q_fp8_super, d_q_sc_super, nullptr, nullptr, nullptr, nullptr,
                                cur_base, sc, S::kQsaQHeads, S::kQsaKvHeads,
                                S::kQsaHeadDim, S::kQsaRopeDim, eps, w_->config.rope_theta,
                                stream_, err, kv, rope_delta_, d_mrope_pos3d_all))
                            return fail();
                        if (!kernels::qsa_indexer_append_k_window(
                                d_idx_super, S::kIdxProjOut, S::kIdxQHeads * S::kIdxHeadDim,
                                lw.idx_k_ln, d_idx_tail_[qsa_idx], nullptr,
                                cur_base, sc, S::kIdxHeadDim, S::kQsaRopeDim,
                                eps, w_->config.rope_theta, nullptr, 0, 0, stream_, err, kv,
                                0u, nullptr, rope_delta_, d_mrope_pos3d_all))
                            return fail();
                        qsa_sub_add(ts_kv, qsa_sub_kv_ms);

                        if (cur_base + static_cast<int32_t>(sc) <= budget) {
                            const auto ts_att = pf_t0();
                            if (!maybe_stage_nvme_kv_pages(this, qsa_idx, nullptr, 0u, false,
                                                           static_cast<uint32_t>(cur_base + static_cast<int32_t>(sc) - 1), err))
                                return fail();
                            if (!kernels::qsa_prefill_i4_tc_fp8q_bf16_window(
                                    d_q_fp8_super, d_q_sc_super, nullptr, nullptr, nullptr, nullptr,
                                    d_q_super_bf16, d_o_bf16_super, cur_base, sc,
                                    S::kQsaQHeads, S::kQsaKvHeads, S::kQsaHeadDim,
                                    stream_, err, nullptr, 0, kv, true))
                                return fail();
                            qsa_sub_add(ts_att, qsa_sub_attn_dense_ms);
                        } else {
                            EXTENSA_ASSERT(need_sparse_qsa && d_t_idx_cells != nullptr && sparse_scores_stride > 0u);
                            const uint32_t blk_stride = static_cast<uint32_t>(budget) >> 2;
                            EXTENSA_ASSERT(static_cast<uint64_t>(sc) * blk_stride <=
                                           static_cast<uint64_t>(T) * static_cast<uint32_t>(budget));
                            const uint32_t extra_rows =
                                static_cast<uint32_t>(kIdxScoresExtraBytes / (static_cast<uint64_t>(sparse_scores_stride) * sizeof(float)));
                            const bool use_extra = (extra_rows >= sc) ||
                                                   (extra_rows >= idx_score_rows && (extra_rows & ~15u) >= idx_score_rows);
                            float* idx_scores_buf = use_extra ? d_idx_scores_extra : d_t_idx_scores;
                            const uint32_t idx_chunk_cap = std::max<uint32_t>(
                                1u, (extra_rows >= sc) ? sc : (use_extra ? (extra_rows & ~15u) : idx_score_rows));
                            for (uint32_t isub = 0u; isub < sc; isub += idx_chunk_cap) {
                                const uint32_t ic = std::min<uint32_t>(idx_chunk_cap, sc - isub);
                                const int32_t ibase = cur_base + static_cast<int32_t>(isub);
                                const auto ts_is = pf_t0();
                                if (!kernels::qsa_indexer_score_fp8_prefill(
                                        d_idx_super + static_cast<size_t>(isub) * S::kIdxProjOut, S::kIdxProjOut,
                                        lw.idx_q_ln, idx_scores_buf, sparse_scores_stride, ibase, ic, budget,
                                        S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim,
                                        eps, w_->config.rope_theta, stream_, err, kv, rope_delta_, d_mrope_pos3d_all))
                                    return fail();
                                qsa_sub_add(ts_is, qsa_sub_idx_score_ms);

                                const auto ts_it = pf_t0();
                                if (!kernels::qsa_indexer_topk_prefill(
                                        idx_scores_buf, sparse_scores_stride,
                                        d_t_idx_cells + static_cast<size_t>(isub) * blk_stride,
                                        ibase, ic, budget, /*compact_blocks=*/true, stream_, err, d_t_xn))
                                    return fail();
                                qsa_sub_add(ts_it, qsa_sub_idx_topk_ms);
                            }

                            const auto ts_att = pf_t0();
                            if (!maybe_stage_nvme_kv_pages(this, qsa_idx, d_t_idx_cells, sc * blk_stride,
                                                           /*compact_blocks=*/true,
                                                           static_cast<uint32_t>(cur_base + static_cast<int32_t>(sc) - 1), err))
                                return fail();
                            if (!kernels::qsa_prefill_i4_tc_fp8q_bf16_window(
                                    d_q_fp8_super, d_q_sc_super, nullptr, nullptr, nullptr, nullptr,
                                    d_q_super_bf16, d_o_bf16_super, cur_base, sc,
                                    S::kQsaQHeads, S::kQsaKvHeads, S::kQsaHeadDim,
                                    stream_, err, d_t_idx_cells, budget, kv, /*compact_blocks=*/true))
                                return fail();
                            qsa_sub_add(ts_att, qsa_sub_attn_sparse_ms);
                        }

                        const auto ts_out = pf_t0();
                        if (!blas_.quantize_bf16_to_fp8_rowwise(d_o_bf16_super, d_o_in_fp8, d_o_in_sc,
                                                                sc, S::kQsaQHeads * S::kQsaHeadDim, stream_, err))
                            return fail();
                        if (!blas_.gemm_fp8_raw(w_o, lw.qsa_o.row_scales, d_o_in_fp8, d_o_in_sc,
                                                d_m_block_out + static_cast<size_t>(off) * S::kHiddenSize,
                                                sc, S::kHiddenSize, S::kQsaQHeads * S::kQsaHeadDim, ops::BlasContext::kQ6Fp8Alpha,
                                                stream_, err))
                            return fail();
                        qsa_sub_add(ts_out, qsa_sub_out_ms);
                    }
                } else {
                    uint8_t* d_mx_fp8 = ex;                                                           //  1 MiB (512 x 2048)
                    auto* d_mx_sc = reinterpret_cast<float*>(ex + (1ull << 20));                      //  2 KiB
                    auto* d_q_super = reinterpret_cast<float*>(ex + (2ull << 20));                    // 16 MiB (512 x 8192)
                    auto* d_k_super = reinterpret_cast<float*>(ex + (18ull << 20));                   //  1 MiB (512 x 512)
                    auto* d_v_super = reinterpret_cast<float*>(ex + (19ull << 20));                   //  1 MiB (512 x 512)
                    auto* d_idx_super = reinterpret_cast<float*>(ex + (20ull << 20));                 // 1.25 MiB (512 x 640)
                    uint8_t* d_o_in_fp8 = ex + (22ull << 20);                                         //  2 MiB (512 x 4096)
                    auto* d_o_in_sc = reinterpret_cast<float*>(ex + (24ull << 20));                   //  2 KiB -> 24.01 MiB <= 32 MiB

                    const uint32_t pf_split_floats = T * S::kHcStreamDim;
                    for (uint32_t off = 0u; off < batch; off += kQsaSuper) {
                        const uint32_t sc = std::min<uint32_t>(kQsaSuper, batch - off);
                        const auto ts_proj = pf_t0();
                        const uint8_t* cur_mx_fp8 = d_mx_fp8;
                        const float* cur_mx_sc = d_mx_sc;
                        if (attn_fp8_prequant) {
                            cur_mx_fp8 = d_m_attn_fp8 + static_cast<size_t>(off) * S::kHiddenSize;
                            cur_mx_sc = d_m_attn_sc + off;
                        } else {
                            if (!blas_.quantize_f32_to_fp8_rowwise(d_m_mixed + static_cast<size_t>(off) * S::kHiddenSize,
                                                                   d_mx_fp8, d_mx_sc, sc, S::kHiddenSize, stream_, err))
                                return fail();
                        }
                        if (!blas_.gemm_fp8_raw(w_q, lw.qsa_q.row_scales, cur_mx_fp8, cur_mx_sc, d_q_super,
                                                sc, lw.qsa_q.rows, S::kHiddenSize, ops::BlasContext::kQ6Fp8Alpha, stream_, err))
                            return fail();
                        if (!blas_.gemm_fp8_raw(w_k, lw.qsa_k.row_scales, cur_mx_fp8, cur_mx_sc, d_k_super,
                                                sc, S::kQsaKvDim, S::kHiddenSize, ops::BlasContext::kQ6Fp8Alpha, stream_, err))
                            return fail();
                        if (!blas_.gemm_fp8_raw(w_v, lw.qsa_v.row_scales, cur_mx_fp8, cur_mx_sc, d_v_super,
                                                sc, S::kQsaKvDim, S::kHiddenSize, ops::BlasContext::kQ6Fp8Alpha, stream_, err))
                            return fail();
                        if (!blas_.gemm_fp8_raw(w_idx, lw.idx_qk.row_scales, cur_mx_fp8, cur_mx_sc, d_idx_super,
                                                sc, S::kIdxProjOut, S::kHiddenSize, ops::BlasContext::kQ6Fp8Alpha, stream_, err))
                            return fail();
                        qsa_sub_add(ts_proj, qsa_sub_proj_ms);

                        for (uint32_t sub = 0u; sub < sc; sub += T) {
                            const uint32_t tc = std::min<uint32_t>(T, sc - sub);
                            const int32_t cur_base = base_pos + static_cast<int32_t>(off + sub);
                            float* q_sub = d_q_super + static_cast<size_t>(sub) * lw.qsa_q.rows;
                            float* k_sub = d_k_super + static_cast<size_t>(sub) * S::kQsaKvDim;
                            float* v_sub = d_v_super + static_cast<size_t>(sub) * S::kQsaKvDim;
                            float* idx_sub = d_idx_super + static_cast<size_t>(sub) * S::kIdxProjOut;
                            const auto ts_kv = pf_t0();
                            if (!kernels::qsa_prep_qkv_rope_i8_window(q_sub, k_sub, v_sub,
                                                                      lw.qsa_q_norm, lw.qsa_k_norm, d_t_hc_gate,
                                                                      nullptr, nullptr, nullptr, nullptr,
                                                                      cur_base, tc, S::kQsaQHeads, S::kQsaKvHeads,
                                                                      S::kQsaHeadDim, S::kQsaRopeDim, eps, w_->config.rope_theta,
                                                                      stream_, err, kv, 0u, rope_delta_, d_mrope_pos3d_all))
                                return fail();
                            if (!kernels::qsa_indexer_append_k_window(idx_sub, S::kIdxProjOut, S::kIdxQHeads * S::kIdxHeadDim,
                                                                      lw.idx_k_ln, d_idx_tail_[qsa_idx], nullptr,
                                                                      cur_base, tc, S::kIdxHeadDim, S::kQsaRopeDim,
                                                                      eps, w_->config.rope_theta, nullptr, 0, 0, stream_, err, kv,
                                                                      0u, nullptr, rope_delta_, d_mrope_pos3d_all))
                                return fail();
                            qsa_sub_add(ts_kv, qsa_sub_kv_ms);
                            if (cur_base + static_cast<int32_t>(tc) <= budget) {
                                const auto ts_att = pf_t0();
                                if (!maybe_stage_nvme_kv_pages(this, qsa_idx, nullptr, 0u, false,
                                                               static_cast<uint32_t>(cur_base + static_cast<int32_t>(tc) - 1), err))
                                    return fail();
                                if (!kernels::qsa_gqa_decode_i8_gated_window(d_t_hc_gate, nullptr, nullptr, nullptr, nullptr,
                                                                             q_sub, d_t_tmp4096,
                                                                             cur_base, tc, S::kQsaQHeads, S::kQsaKvHeads,
                                                                             S::kQsaHeadDim, stream_, err, nullptr, 0, kv,
                                                                             d_t_xn, 0u, pf_split_floats))
                                    return fail();
                                qsa_sub_add(ts_att, qsa_sub_attn_dense_ms);
                            } else {
                                const uint32_t isub_cap = std::max<uint32_t>(1u, idx_score_rows);
                                for (uint32_t isub = 0u; isub < tc; isub += isub_cap) {
                                    const uint32_t ic = std::min<uint32_t>(isub_cap, tc - isub);
                                    const int32_t ibase = cur_base + static_cast<int32_t>(isub);
                                    const float* idx_isub = idx_sub + static_cast<size_t>(isub) * S::kIdxProjOut;
                                    int32_t* cells_isub = d_t_idx_cells + static_cast<size_t>(isub) * static_cast<uint32_t>(budget);
                                    if (qsa_subprofile && kv.idx_fp8 && ic > 8u) {
                                        const auto ts_is = pf_t0();
                                        if (!kernels::qsa_indexer_score_fp8_prefill(
                                                idx_isub, S::kIdxProjOut, lw.idx_q_ln, d_t_idx_scores, sparse_scores_stride,
                                                ibase, ic, budget, S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim,
                                                eps, w_->config.rope_theta, stream_, err, kv, rope_delta_, d_mrope_pos3d_all))
                                            return fail();
                                        qsa_sub_add(ts_is, qsa_sub_idx_score_ms);
                                        const auto ts_it = pf_t0();
                                        if (!kernels::qsa_indexer_topk_prefill(
                                                d_t_idx_scores, sparse_scores_stride, cells_isub,
                                                ibase, ic, budget, /*compact_blocks=*/false, stream_, err, d_t_xn))
                                            return fail();
                                        qsa_sub_add(ts_it, qsa_sub_idx_topk_ms);
                                    } else {
                                        const auto ts_is = pf_t0();
                                        if (!kernels::qsa_indexer_select_window(idx_isub, S::kIdxProjOut, lw.idx_q_ln, nullptr,
                                                                                d_t_idx_scores, sparse_scores_stride, cells_isub,
                                                                                ibase, ic, budget,
                                                                                S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim,
                                                                                eps, w_->config.rope_theta, stream_, err, kv,
                                                                                0u, rope_delta_, d_mrope_pos3d_all,
                                                                                /*scores_full_batch=*/true, /*compact_blocks=*/false, d_t_xn))
                                            return fail();
                                        qsa_sub_add(ts_is, qsa_sub_idx_score_ms);
                                    }
                                }
                                const auto ts_att = pf_t0();
                                if (!maybe_stage_nvme_kv_pages(this, qsa_idx, d_t_idx_cells, tc * static_cast<uint32_t>(budget),
                                                               false, static_cast<uint32_t>(cur_base + static_cast<int32_t>(tc) - 1), err))
                                    return fail();
                                if (!kernels::qsa_gqa_decode_i8_gated_window(d_t_hc_gate, nullptr, nullptr, nullptr, nullptr,
                                                                             q_sub, d_t_tmp4096,
                                                                             cur_base, tc, S::kQsaQHeads, S::kQsaKvHeads,
                                                                             S::kQsaHeadDim, stream_, err,
                                                                             d_t_idx_cells, budget, kv,
                                                                             d_t_xn, 0u, pf_split_floats))
                                    return fail();
                                qsa_sub_add(ts_att, qsa_sub_attn_sparse_ms);
                            }
                            const auto ts_qout = pf_t0();
                            if (!blas_.quantize_f32_to_fp8_rowwise(d_t_tmp4096,
                                                                   d_o_in_fp8 + static_cast<size_t>(sub) * (S::kQsaQHeads * S::kQsaHeadDim),
                                                                   d_o_in_sc + sub, tc, S::kQsaQHeads * S::kQsaHeadDim, stream_, err))
                                return fail();
                            qsa_sub_add(ts_qout, qsa_sub_out_ms);
                        }
                        const auto ts_out = pf_t0();
                        if (!blas_.gemm_fp8_raw(w_o, lw.qsa_o.row_scales, d_o_in_fp8, d_o_in_sc,
                                                d_m_block_out + static_cast<size_t>(off) * S::kHiddenSize,
                                                sc, S::kHiddenSize, S::kQsaQHeads * S::kQsaHeadDim, ops::BlasContext::kQ6Fp8Alpha,
                                                stream_, err))
                            return fail();
                        qsa_sub_add(ts_out, qsa_sub_out_ms);
                    }
                }
            } else {
                uint16_t* w_q = d_w_bf16_primary;  // 32 MiB (8192 x 2048)
                uint16_t* w_o = d_w_bf16_extra;     // 16 MiB (2048 x 4096)
                uint16_t* w_k = w_o + static_cast<size_t>(S::kHiddenSize) * (S::kQsaQHeads * S::kQsaHeadDim);  // 2 MiB
                uint16_t* w_v = w_k + static_cast<size_t>(S::kQsaKvDim) * S::kHiddenSize;                      // 2 MiB
                uint16_t* w_idx = w_v + static_cast<size_t>(S::kQsaKvDim) * S::kHiddenSize;                    // 2.5 MiB (total 22.5 MiB <= 32 MiB!)
                if (!blas_.dequant_q6_to_bf16(lw.qsa_q, w_q, stream_, err)) return fail();
                if (!blas_.dequant_q6_to_bf16(lw.qsa_o, w_o, stream_, err)) return fail();
                if (!blas_.dequant_q6_to_bf16(lw.qsa_k, w_k, stream_, err)) return fail();
                if (!blas_.dequant_q6_to_bf16(lw.qsa_v, w_v, stream_, err)) return fail();
                if (!blas_.dequant_q6_to_bf16(lw.idx_qk, w_idx, stream_, err)) return fail();

                for (uint32_t off = 0; off < batch; off += T) {
                    const uint32_t tc = std::min<uint32_t>(T, batch - off);
                    const int32_t cur_base = base_pos + static_cast<int32_t>(off);
                    const uint16_t* mx_bf16 = d_m_mixed_bf16 + static_cast<size_t>(off) * S::kHiddenSize;
                    if (!blas_.gemm_bf16_raw(w_q, mx_bf16, d_t_tmp8192, tc, lw.qsa_q.rows, S::kHiddenSize, stream_, err)) return fail();
                    if (!blas_.gemm_bf16_raw(w_k, mx_bf16, d_t_tmp512_c, tc, S::kQsaKvDim, S::kHiddenSize, stream_, err)) return fail();
                    if (!blas_.gemm_bf16_raw(w_v, mx_bf16, d_t_tmp512_b, tc, S::kQsaKvDim, S::kHiddenSize, stream_, err)) return fail();
                    if (!blas_.gemm_bf16_raw(w_idx, mx_bf16, d_t_tmp512, tc, S::kIdxProjOut, S::kHiddenSize, stream_, err)) return fail();
                    const auto kv = kv_view(qsa_idx);
                    if (!kernels::qsa_prep_qkv_rope_i8_window(d_t_tmp8192, d_t_tmp512_c, d_t_tmp512_b,
                                                              lw.qsa_q_norm, lw.qsa_k_norm, d_t_hc_gate,
                                                              nullptr, nullptr, nullptr, nullptr,
                                                              cur_base, tc, S::kQsaQHeads, S::kQsaKvHeads,
                                                              S::kQsaHeadDim, S::kQsaRopeDim, eps, w_->config.rope_theta,
                                                              stream_, err, kv, 0u, rope_delta_, d_mrope_pos3d_all))
                        return fail();
                    if (!kernels::qsa_indexer_append_k_window(d_t_tmp512, S::kIdxProjOut, S::kIdxQHeads * S::kIdxHeadDim,
                                                              lw.idx_k_ln, d_idx_tail_[qsa_idx], nullptr,
                                                              cur_base, tc, S::kIdxHeadDim, S::kQsaRopeDim,
                                                              eps, w_->config.rope_theta, nullptr, 0, 0, stream_, err, kv,
                                                              0u, nullptr, rope_delta_, d_mrope_pos3d_all))
                        return fail();
                    const uint32_t pf_split_floats = T * S::kHcStreamDim;
                    if (cur_base + static_cast<int32_t>(tc) <= budget) {
                        if (!maybe_stage_nvme_kv_pages(this, qsa_idx, nullptr, 0u, false,
                                                       static_cast<uint32_t>(cur_base + static_cast<int32_t>(tc) - 1), err))
                            return fail();
                        if (!kernels::qsa_gqa_decode_i8_gated_window(d_t_hc_gate, nullptr, nullptr, nullptr, nullptr,
                                                                     d_t_tmp8192, d_t_tmp4096,
                                                                     cur_base, tc, S::kQsaQHeads, S::kQsaKvHeads,
                                                                     S::kQsaHeadDim, stream_, err, nullptr, 0, kv,
                                                                     d_t_xn, 0u, pf_split_floats))
                            return fail();
                    } else {
                        const uint32_t isub_cap = std::max<uint32_t>(1u, idx_score_rows);
                        for (uint32_t isub = 0u; isub < tc; isub += isub_cap) {
                            const uint32_t ic = std::min<uint32_t>(isub_cap, tc - isub);
                            if (!kernels::qsa_indexer_select_window(
                                    d_t_tmp512 + static_cast<size_t>(isub) * S::kIdxProjOut, S::kIdxProjOut,
                                    lw.idx_q_ln, nullptr, d_t_idx_scores, sparse_scores_stride,
                                    d_t_idx_cells + static_cast<size_t>(isub) * static_cast<uint32_t>(budget),
                                    cur_base + static_cast<int32_t>(isub), ic, budget,
                                    S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim,
                                    eps, w_->config.rope_theta, stream_, err, kv,
                                    0u, rope_delta_, d_mrope_pos3d_all,
                                    /*scores_full_batch=*/true, /*compact_blocks=*/false, d_t_xn))
                                return fail();
                        }
                        if (!maybe_stage_nvme_kv_pages(this, qsa_idx, d_t_idx_cells, tc * static_cast<uint32_t>(budget),
                                                       false, static_cast<uint32_t>(cur_base + static_cast<int32_t>(tc) - 1), err))
                            return fail();
                        if (!kernels::qsa_gqa_decode_i8_gated_window(d_t_hc_gate, nullptr, nullptr, nullptr, nullptr,
                                                                     d_t_tmp8192, d_t_tmp4096,
                                                                     cur_base, tc, S::kQsaQHeads, S::kQsaKvHeads,
                                                                     S::kQsaHeadDim, stream_, err,
                                                                     d_t_idx_cells, budget, kv,
                                                                     d_t_xn, 0u, pf_split_floats))
                            return fail();
                    }
                    if (!blas_.convert_f32_to_bf16(d_t_tmp4096, d_t_x_bf16, tc * (S::kQsaQHeads * S::kQsaHeadDim), stream_, err))
                        return fail();
                    if (!blas_.gemm_bf16_raw(w_o, d_t_x_bf16, d_m_block_out + static_cast<size_t>(off) * S::kHiddenSize,
                                             tc, S::kHiddenSize, S::kQsaQHeads * S::kQsaHeadDim, stream_, err))
                        return fail();
                }
            }
            pf_add(tq0, pf_qsa_ms);
            ++qsa_idx;
        }

        // Attn HC Write + MLP HC Read (emits d_m_mixed_bf16 + Phase 14C pre-quantized FP8 for Shared Expert!)
        const auto thc1 = pf_t0();
        const bool mlp_fp8_prequant = hc_v2 && use_fp8_tc;
        // Safe in-place alias: each MLP HC tile off reads d_m_block_out[off*8192..(off+tc)*8192) before writing
        // d_m_mlp_fp8[off*2048..(off+tc)*2048), strictly behind future tile reads; scales live at idle primary+12MiB.
        uint8_t* d_m_mlp_fp8 = mlp_fp8_prequant ? reinterpret_cast<uint8_t*>(d_m_block_out) : nullptr;
        auto* d_m_mlp_sc = mlp_fp8_prequant
            ? reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_w_bf16_primary) + (12ull << 20))
            : nullptr;
        if (!run_hc_tiled(lw.mlp_hc, /*has_inject=*/true, /*post_res_from_block_out=*/true,
                          (!pf_f32) ? d_m_mixed_bf16 : nullptr, d_m_mlp_fp8, d_m_mlp_sc, /*write_mixed_f32=*/true))
            return fail();
        pf_add(thc1, pf_hc_ms);

        // Mega-Batch Layerwise Hybrid CPU + GPU Streaming MoE!
        const auto tm0 = pf_t0();
        // Only run standalone F32->BF16 conversion on sm_61 FP32 hybrid CPU (non-pf_f32 already emitted it fused above!).
        const bool need_cpu_d2h = layer_hybrid_cpu || (layer_has_cpu_only[l] != 0u && h_prefill_cpu_mixed_ != nullptr);
        if (pf_f32 && need_cpu_d2h) {
            if (!blas_.convert_f32_to_bf16(d_m_mixed, d_m_mixed_bf16, batch * S::kHiddenSize, stream_, err)) return fail();
        }

        // Start async BF16 D2H of d_m_mixed_bf16 on idle commit_stream_ (2x smaller PCIe transfer, overlaps Router + Shared!)
        bool d2h_mixed_in_flight = false;
        if (need_cpu_d2h) {
            if (!cuda_event_record(ev_commit_fork_, stream_, err)) return fail();
            if (!cuda_stream_wait_event(commit_stream_, ev_commit_fork_, err)) return fail();
            if (!cuda_copy_d2h_async(h_prefill_cpu_mixed_, d_m_mixed_bf16,
                                     static_cast<size_t>(batch) * S::kHiddenSize * sizeof(uint16_t), commit_stream_, err)) {
                return fail();
            }
            if (!cuda_event_record(ev_commit_done_, commit_stream_, err)) return fail();
            d2h_mixed_in_flight = true;
        }

        // 1. Router + top-8 using idle d_w_bf16_extra (4096-token tile -> 16x fewer launches!)
        {
            constexpr uint32_t kRouterTile = 4096u;  // 4096 * 256 * 4 = 4 MiB <= 32 MiB d_w_bf16_extra
            auto* d_r_logits = reinterpret_cast<float*>(d_w_bf16_extra);
            auto* d_r_w_bf16 = d_w_bf16_extra + (4ull << 20) / sizeof(uint16_t);  // 1 MiB scratch inside 32 MiB extra
            const uint16_t* router_w_bf16 = lw.router_gate;
            if (lw.router_gate_q6.blocks != nullptr) {
                if (pf_f32) {
                    if (!blas_.dequant_q6_to_f32(lw.router_gate_q6, d_w_small_f32, stream_, err)) return fail();
                } else {
                    if (!blas_.dequant_q6_to_bf16(lw.router_gate_q6, d_r_w_bf16, stream_, err)) return fail();
                    router_w_bf16 = d_r_w_bf16;
                }
            } else if (pf_f32) {
                if (!blas_.convert_bf16_to_f32(lw.router_gate, d_w_small_f32, S::kNumExperts * S::kHiddenSize, stream_, err))
                    return fail();
            }
            for (uint32_t off = 0u; off < batch; off += kRouterTile) {
                const uint32_t tc = std::min<uint32_t>(kRouterTile, batch - off);
                if (pf_f32) {
                    const float* mx_f32 = d_m_mixed + static_cast<size_t>(off) * S::kHiddenSize;
                    if (!blas_.gemm_f32_raw(d_w_small_f32, mx_f32, d_r_logits, tc, S::kNumExperts, S::kHiddenSize, stream_, err))
                        return fail();
                } else {
                    const uint16_t* mx_bf16 = d_m_mixed_bf16 + static_cast<size_t>(off) * S::kHiddenSize;
                    if (!blas_.gemm_bf16_raw(router_w_bf16, mx_bf16, d_r_logits, tc, S::kNumExperts, S::kHiddenSize, stream_, err))
                        return fail();
                }
                if (!kernels::moe_router_top8(d_r_logits,
                                              d_m_router_ids + static_cast<size_t>(off) * S::kTopK,
                                              d_m_router_w + static_cast<size_t>(off) * S::kTopK,
                                              stream_, err, tc))
                    return fail();
            }
        }
        if (!cuda_copy_d2h_async(h_ids, d_m_router_ids, static_cast<size_t>(total_pairs_cap) * sizeof(int32_t), stream_, err))
            return fail();
        if (!cuda_copy_d2h_async(h_w, d_m_router_w, static_cast<size_t>(total_pairs_cap) * sizeof(float), stream_, err))
            return fail();
        if (!cuda_event_record(ev_router_, stream_, err)) return fail();

        // 2. Shared Expert (Phase 7A: FP8-TC + 4096-token tile / sm_61 FP32 raw Sgemm, overlapping router D2H & host grouping!)
        if (pf_f32) {
            float* w_sg_f32 = d_w_f32_primary;                                                     // 4 MiB
            float* w_su_f32 = w_sg_f32 + static_cast<size_t>(S::kSharedInter) * S::kHiddenSize;    // 4 MiB
            float* w_sd_f32 = w_su_f32 + static_cast<size_t>(S::kSharedInter) * S::kHiddenSize;    // 4 MiB
            if (!blas_.dequant_mxfp8_to_f32(lw.shared_gate, w_sg_f32, stream_, err)) return fail();
            if (!blas_.dequant_mxfp8_to_f32(lw.shared_up, w_su_f32, stream_, err)) return fail();
            if (!blas_.dequant_mxfp8_to_f32(lw.shared_down, w_sd_f32, stream_, err)) return fail();
            if (!blas_.convert_bf16_to_f32(lw.shared_expert_gate, d_w_small_f32, S::kHiddenSize, stream_, err)) return fail();
            if (!blas_.gemm_f32_raw(d_w_small_f32, d_m_mixed, d_m_shared_gate, batch, 1u, S::kHiddenSize, stream_, err))
                return fail();
            for (uint32_t off = 0; off < batch; off += T) {
                const uint32_t tc = std::min<uint32_t>(T, batch - off);
                const float* mx_f32 = d_m_mixed + static_cast<size_t>(off) * S::kHiddenSize;
                if (!blas_.gemm_f32_raw(w_sg_f32, mx_f32, d_t_tmp512, tc, S::kSharedInter, S::kHiddenSize, stream_, err)) return fail();
                if (!blas_.gemm_f32_raw(w_su_f32, mx_f32, d_t_tmp512_b, tc, S::kSharedInter, S::kHiddenSize, stream_, err)) return fail();
                if (!kernels::swiglu(d_t_tmp512, d_t_tmp512_b, d_t_tmp512_c, tc * S::kSharedInter, stream_, err)) return fail();
                if (!blas_.gemm_f32_raw(w_sd_f32, d_t_tmp512_c, d_m_shared_out + static_cast<size_t>(off) * S::kHiddenSize,
                                        tc, S::kHiddenSize, S::kSharedInter, stream_, err))
                    return fail();
            }
        } else {
            // Full-batch shared_expert_gate in ONE call (BF16)!
            if (!blas_.gemm_bf16_raw(lw.shared_expert_gate, d_m_mixed_bf16, d_m_shared_gate, batch, 1u, S::kHiddenSize, stream_, err))
                return fail();
            if (use_fp8_tc) {
            auto* wp = reinterpret_cast<uint8_t*>(d_w_bf16_primary);
            uint8_t* w_sg = wp;                                                               //  1 MiB (512 x 2048)
            uint8_t* w_su = wp + (1ull << 20);                                                //  1 MiB (512 x 2048)
            uint8_t* w_sd = wp + (2ull << 20);                                                //  1 MiB (2048 x 512)
            auto* w_sg_sc = reinterpret_cast<float*>(wp + (3ull << 20));                      //  2 KiB
            auto* w_su_sc = reinterpret_cast<float*>(wp + (3ull << 20) + 4096ull);            //  2 KiB
            auto* w_sd_sc = reinterpret_cast<float*>(wp + (3ull << 20) + 8192ull);            //  8 KiB
            uint8_t* d_mx_fp8 = wp + (4ull << 20);                                            //  8 MiB (4096 x 2048)
            auto* d_mx_sc = reinterpret_cast<float*>(wp + (12ull << 20));                     // 16 KiB
            if (!blas_.dequant_mxfp8_to_fp8(lw.shared_gate, w_sg, w_sg_sc, stream_, err)) return fail();
            if (!blas_.dequant_mxfp8_to_fp8(lw.shared_up, w_su, w_su_sc, stream_, err)) return fail();
            if (!blas_.dequant_mxfp8_to_fp8(lw.shared_down, w_sd, w_sd_sc, stream_, err)) return fail();

            constexpr uint32_t kSharedTile = 4096u;
            auto* ex = reinterpret_cast<uint8_t*>(d_w_bf16_extra);
            auto* d_sg_out = reinterpret_cast<float*>(ex);                                    //  8 MiB (4096 x 512)
            auto* d_su_out = reinterpret_cast<float*>(ex + (8ull << 20));                     //  8 MiB (4096 x 512)
            auto* d_si_f32 = reinterpret_cast<float*>(ex + (16ull << 20));                    //  8 MiB (4096 x 512)
            uint8_t* d_si_fp8 = ex + (24ull << 20);                                           //  2 MiB (4096 x 512)
            auto* d_si_sc = reinterpret_cast<float*>(ex + (26ull << 20));                     // 16 KiB -> 26.02 MiB <= 32 MiB
            for (uint32_t off = 0u; off < batch; off += kSharedTile) {
                const uint32_t tc = std::min<uint32_t>(kSharedTile, batch - off);
                const uint8_t* cur_mx_fp8 = d_mx_fp8;
                const float* cur_mx_sc = d_mx_sc;
                if (mlp_fp8_prequant) {
                    cur_mx_fp8 = d_m_mlp_fp8 + static_cast<size_t>(off) * S::kHiddenSize;
                    cur_mx_sc = d_m_mlp_sc + off;
                } else {
                    const uint16_t* mx_bf16 = d_m_mixed_bf16 + static_cast<size_t>(off) * S::kHiddenSize;
                    if (!blas_.quantize_bf16_to_fp8_rowwise(mx_bf16, d_mx_fp8, d_mx_sc, tc, S::kHiddenSize, stream_, err))
                        return fail();
                }
                if (!blas_.gemm_fp8_raw(w_sg, w_sg_sc, cur_mx_fp8, cur_mx_sc, d_sg_out,
                                        tc, S::kSharedInter, S::kHiddenSize, 1.0f, stream_, err))
                    return fail();
                if (!blas_.gemm_fp8_raw(w_su, w_su_sc, cur_mx_fp8, cur_mx_sc, d_su_out,
                                        tc, S::kSharedInter, S::kHiddenSize, 1.0f, stream_, err))
                    return fail();
                if (hc_v2) {
                    if (!kernels::swiglu_quantize_f32_to_fp8_rowwise(d_sg_out, d_su_out, d_si_fp8, d_si_sc,
                                                                     tc, S::kSharedInter, stream_, err))
                        return fail();
                } else {
                    if (!kernels::swiglu(d_sg_out, d_su_out, d_si_f32, tc * S::kSharedInter, stream_, err)) return fail();
                    if (!blas_.quantize_f32_to_fp8_rowwise(d_si_f32, d_si_fp8, d_si_sc, tc, S::kSharedInter, stream_, err))
                        return fail();
                }
                if (ops::prefill_moe_opt_enabled() && tc >= 256u) {
                    if (!ops::gemm_fp8_qmma_sf_dense(w_sd, w_sd_sc, d_si_fp8, d_si_sc,
                                                     d_m_shared_out + static_cast<size_t>(off) * S::kHiddenSize,
                                                     /*out_bf16=*/false,
                                                     tc, S::kHiddenSize, S::kSharedInter, 1.0f, stream_, err))
                        return fail();
                } else if (!blas_.gemm_fp8_raw(w_sd, w_sd_sc, d_si_fp8, d_si_sc,
                                               d_m_shared_out + static_cast<size_t>(off) * S::kHiddenSize,
                                               tc, S::kHiddenSize, S::kSharedInter, 1.0f, stream_, err)) {
                    return fail();
                }
            }
        } else {
            uint16_t* w_sg = d_w_bf16_primary;                                                      // 2 MiB
            uint16_t* w_su = w_sg + static_cast<size_t>(S::kSharedInter) * S::kHiddenSize;           // 2 MiB
            uint16_t* w_sd = w_su + static_cast<size_t>(S::kSharedInter) * S::kHiddenSize;           // 2 MiB
            if (!blas_.dequant_mxfp8_to_bf16(lw.shared_gate, w_sg, stream_, err)) return fail();
            if (!blas_.dequant_mxfp8_to_bf16(lw.shared_up, w_su, stream_, err)) return fail();
            if (!blas_.dequant_mxfp8_to_bf16(lw.shared_down, w_sd, stream_, err)) return fail();
            for (uint32_t off = 0; off < batch; off += T) {
                const uint32_t tc = std::min<uint32_t>(T, batch - off);
                const uint16_t* mx_bf16 = d_m_mixed_bf16 + static_cast<size_t>(off) * S::kHiddenSize;
                if (!blas_.gemm_bf16_raw(w_sg, mx_bf16, d_t_tmp512, tc, S::kSharedInter, S::kHiddenSize, stream_, err)) return fail();
                if (!blas_.gemm_bf16_raw(w_su, mx_bf16, d_t_tmp512_b, tc, S::kSharedInter, S::kHiddenSize, stream_, err)) return fail();
                if (!kernels::swiglu(d_t_tmp512, d_t_tmp512_b, d_t_tmp512_c, tc * S::kSharedInter, stream_, err)) return fail();
                if (!blas_.convert_f32_to_bf16(d_t_tmp512_c, d_t_x_bf16, tc * S::kSharedInter, stream_, err)) return fail();
                if (!blas_.gemm_bf16_raw(w_sd, d_t_x_bf16, d_m_shared_out + static_cast<size_t>(off) * S::kHiddenSize,
                                         tc, S::kHiddenSize, S::kSharedInter, stream_, err))
                    return fail();
            }
        }
        }

        if (!cuda_event_sync(ev_router_, err)) return fail();
        // Join background unpinned bounce feeder thread before touching copy_stream_, h_promo_bounce_, or cpu_pool_!
        if (bounce_pref_thread.joinable()) {
            bounce_pref_thread.join();
            if (!bounce_pref_ok) {
                err = bounce_pref_err.empty() ? "async unpinned expert bounce prefetch failed" : bounce_pref_err;
                return fail();
            }
        }
        const auto t_mg0 = moe_subprofile ? pf_t0() : std::chrono::steady_clock::time_point{};

        // 3. Group all routed pairs by expert e (ascending for DMA, heaviest-first for GPU CTA launch balance!)
        for (uint32_t e = 0; e < S::kNumExperts; ++e) {
            exp_toks[e].clear();
            exp_ws[e].clear();
        }
        for (uint32_t t = 0; t < batch; ++t) {
            for (uint32_t k = 0; k < S::kTopK; ++k) {
                const uint32_t e = static_cast<uint32_t>(h_ids[static_cast<size_t>(t) * S::kTopK + k]);
                const float w = h_w[static_cast<size_t>(t) * S::kTopK + k];
                exp_toks[e].push_back(t);
                exp_ws[e].push_back(w);
            }
        }

        // Split active missed experts into low-multiplicity CPU misses vs high-multiplicity GPU misses!
        // Stage 57 Closed-Loop Pacing: harvest previous layer's GPU wave time (zero extra stream sync!)
        if (s57_pace_on && s57_probe_pending && ev_arm_start_ != nullptr && ev_arm_end_ != nullptr &&
            cuda_event_query_ready(ev_arm_end_)) {
            const double prev_gpu_ms = static_cast<double>(cuda_event_elapsed_ms(ev_arm_start_, ev_arm_end_));
            s57_pacer.observe(s57_pending_cpu_ms, prev_gpu_ms);
            s57_probe_pending = false;
        }
        uint8_t is_cpu_miss[S::kNumExperts]{};
        uint32_t n_cpu_exps = 0u;
        uint32_t cpu_total_pairs = 0u;
        cpu_slots.clear();
        cpu_uoff.clear();
        cpu_ucnt.clear();
        cpu_ptok.clear();
        cpu_pw.clear();
        if (layer_has_cpu_only[l] != 0u && host_base != nullptr) {
            for (uint32_t e = 0u; e < S::kNumExperts; ++e) {
                const uint32_t cnt = static_cast<uint32_t>(exp_toks[e].size());
                if (cnt == 0u) continue;
                const uint32_t gid = l * S::kNumExperts + e;
                if (!w_->is_expert_cpu_only(gid)) continue;
                is_cpu_miss[e] = 1u;
                prompt_hits[gid] += static_cast<float>(cnt);
                expert_session_hits_[gid] += static_cast<double>(cnt);
                stats_.expert_cache_misses += cnt;
                cpu_slots.push_back(host_base + static_cast<uint64_t>(gid) * el.slot_bytes);
                cpu_uoff.push_back(cpu_total_pairs);
                cpu_ucnt.push_back(cnt);
                cpu_ptok.insert(cpu_ptok.end(), exp_toks[e].begin(), exp_toks[e].end());
                cpu_pw.insert(cpu_pw.end(), exp_ws[e].begin(), exp_ws[e].end());
                cpu_total_pairs += cnt;
                ++n_cpu_exps;
                ++total_cpu_miss_exps;
            }
        }
        if (layer_hybrid_cpu) {
            struct MissCand {
                uint32_t cnt;
                uint32_t e;
            };
            std::array<MissCand, S::kNumExperts> miss_cands{};
            uint32_t n_miss_cands = 0u;
            uint32_t resident_pairs = 0u;
            for (uint32_t e = 0; e < S::kNumExperts; ++e) {
                if (is_cpu_miss[e]) continue;
                const uint32_t cnt = static_cast<uint32_t>(exp_toks[e].size());
                if (cnt == 0u) continue;
                const uint32_t gid = l * S::kNumExperts + e;
                const int32_t slot = expert_to_slot_[gid];
                if (slot >= 0 && static_cast<uint32_t>(slot) < active_slots) {
                    resident_pairs += cnt;
                } else if (pref_buf_of_e[e] >= 0 && env_cpu_share < 0.999f) {
                    // Already prefetched into VRAM d_stage during dense compute — never discard free prefetched weights!
                    resident_pairs += cnt;
                } else {
                    miss_cands[n_miss_cands++] = {cnt, e};
                }
            }
            if (n_miss_cands > 0u) {
                std::sort(miss_cands.begin(), miss_cands.begin() + n_miss_cands,
                          [](const MissCand& a, const MissCand& b) {
                              return (a.cnt != b.cnt) ? (a.cnt < b.cnt) : (a.e < b.e);
                          });
                std::array<uint32_t, S::kNumExperts> sorted_cnts{};
                for (uint32_t i = 0u; i < n_miss_cands; ++i) sorted_cnts[i] = miss_cands[i].cnt;
                const PrefillMoeSplit split = plan_prefill_moe_split(
                    sorted_cnts.data(), n_miss_cands, batch, resident_pairs, env_cpu_share,
                    /*fp4_tc_active=*/use_fp4_tc, /*experts_pinned=*/layer_pinned,
                    /*s57_cpu_pace=*/s57_pace_on ? s57_pacer.pace_scale : 1.0f);
                const uint32_t n_split_cpu = split.cpu_experts;
                for (uint32_t i = 0u; i < n_split_cpu; ++i) {
                    const uint32_t e = miss_cands[i].e;
                    const uint32_t cnt = miss_cands[i].cnt;
                    const uint32_t gid = l * S::kNumExperts + e;
                    is_cpu_miss[e] = 1u;
                    prompt_hits[gid] += static_cast<float>(cnt);
                    expert_session_hits_[gid] += static_cast<double>(cnt);
                    stats_.expert_cache_misses += cnt;
                    cpu_slots.push_back(host_base + static_cast<uint64_t>(gid) * el.slot_bytes);
                    if (file_backed_experts) {
                        // --expert-store mmap: queue async readahead for CPU-routed prefill misses before GPU waves run.
                        w_->pinned_experts.advise_willneed(static_cast<uint64_t>(gid) * el.slot_bytes,
                                                           el.slot_bytes);
                    }
                    cpu_uoff.push_back(cpu_total_pairs);
                    cpu_ucnt.push_back(cnt);
                    cpu_ptok.insert(cpu_ptok.end(), exp_toks[e].begin(), exp_toks[e].end());
                    cpu_pw.insert(cpu_pw.end(), exp_ws[e].begin(), exp_ws[e].end());
                    cpu_total_pairs += cnt;
                }
                n_cpu_exps += n_split_cpu;
                total_cpu_miss_exps += n_split_cpu;
                total_gpu_miss_exps += split.gpu_experts;
            }
        }

        res_waves.clear();
        miss_waves.clear();
        uint32_t u_cur = 0;
        uint32_t p_cur = 0;

        // Pack resident hit waves first (heaviest-first ordering crushes Zipf tail-wave stalls!)
        {
            std::array<uint32_t, S::kNumExperts> res_order{};
            uint32_t n_res = 0u;
            for (uint32_t e = 0; e < S::kNumExperts; ++e) {
                if (exp_toks[e].empty()) continue;
                const uint32_t gid = l * S::kNumExperts + e;
                const int32_t slot = expert_to_slot_[gid];
                if (slot < 0 || static_cast<uint32_t>(slot) >= active_slots) continue;
                res_order[n_res++] = e;
            }
            if (moe_sort_heavy_enabled && n_res > 1u) {
                std::sort(res_order.begin(), res_order.begin() + n_res, [&](uint32_t a, uint32_t b) {
                    const size_t ca = exp_toks[a].size();
                    const size_t cb = exp_toks[b].size();
                    return (ca != cb) ? (ca > cb) : (a < b);
                });
            }
            MoeWave cur{};
            cur.u0 = u_cur;
            cur.p0 = p_cur;
            for (uint32_t ri = 0u; ri < n_res; ++ri) {
                const uint32_t e = res_order[ri];
                const uint32_t cnt = static_cast<uint32_t>(exp_toks[e].size());
                const uint32_t gid = l * S::kNumExperts + e;
                const int32_t slot = expert_to_slot_[gid];
                prompt_hits[gid] += static_cast<float>(cnt);
                expert_session_hits_[gid] += static_cast<double>(cnt);
                stats_.expert_cache_hits += cnt;

                if (cur.nu > 0 && cur.np + cnt > kMaxWavePairs) {
                    res_waves.push_back(cur);
                    cur = MoeWave{};
                    cur.u0 = u_cur;
                    cur.p0 = p_cur;
                }
                h_all_slots[u_cur] = cache_base + static_cast<uint64_t>(slot) * el.slot_bytes;
                h_all_uoff[u_cur] = cur.np;  // 0-based within this wave's pair slice!
                h_all_ucnt[u_cur] = cnt;
                std::memcpy(h_all_ptok + p_cur, exp_toks[e].data(), cnt * sizeof(uint32_t));
                std::memcpy(h_all_pw + p_cur, exp_ws[e].data(), cnt * sizeof(float));
                ++u_cur;
                p_cur += cnt;
                ++cur.nu;
                cur.np += cnt;
                cur.min_cnt = std::min(cur.min_cnt, cnt);
            }
            if (cur.nu > 0) res_waves.push_back(cur);
        }

        // Pack prefetched GPU miss waves (already streamed into d_stage[0..layer_pref_bufs-1] during dense compute!)
        bool buf_has_pref_wave[kMaxStageBufs]{};
        for (uint32_t b_idx = 0u; b_idx < layer_pref_bufs; ++b_idx) {
            if (pref_n[b_idx] == 0u) continue;
            std::array<uint32_t, kStageHalf> pref_ord{};
            uint32_t n_active_pref = 0u;
            for (uint32_t pi = 0u; pi < pref_n[b_idx]; ++pi) {
                const uint32_t e = pref_gids[b_idx][pi] - l * S::kNumExperts;
                if (is_cpu_miss[e] || exp_toks[e].empty()) continue;
                pref_ord[n_active_pref++] = pi;
            }
            if (n_active_pref == 0u) continue;
            if (moe_sort_heavy_enabled && n_active_pref > 1u) {
                std::sort(pref_ord.begin(), pref_ord.begin() + n_active_pref, [&](uint32_t a, uint32_t b) {
                    const uint32_t ea = pref_gids[b_idx][a] - l * S::kNumExperts;
                    const uint32_t eb = pref_gids[b_idx][b] - l * S::kNumExperts;
                    const size_t ca = exp_toks[ea].size();
                    const size_t cb = exp_toks[eb].size();
                    return (ca != cb) ? (ca > cb) : (a < b);
                });
            }
            const size_t first_wave_idx = miss_waves.size();
            MoeWave cur{};
            cur.u0 = u_cur;
            cur.p0 = p_cur;
            cur.stage_buf = b_idx;
            cur.prefetched = true;
            cur.h2d_enqueued = true;
            for (uint32_t oi = 0u; oi < n_active_pref; ++oi) {
                const uint32_t pi = pref_ord[oi];
                const uint32_t gid = pref_gids[b_idx][pi];
                const uint32_t e = gid - l * S::kNumExperts;
                const uint32_t cnt = static_cast<uint32_t>(exp_toks[e].size());
                prompt_hits[gid] += static_cast<float>(cnt);
                expert_session_hits_[gid] += static_cast<double>(cnt);
                stats_.expert_cache_misses += cnt;

                if (cur.nu > 0u && cur.np + cnt > kMaxWavePairs) {
                    cur.last_for_buf = false;
                    miss_waves.push_back(cur);
                    cur = MoeWave{};
                    cur.u0 = u_cur;
                    cur.p0 = p_cur;
                    cur.stage_buf = b_idx;
                    cur.prefetched = true;
                    cur.first_for_buf = false;
                    cur.h2d_enqueued = true;
                }
                h_all_slots[u_cur] = d_stage[b_idx] + static_cast<uint64_t>(pi) * el.slot_bytes;
                h_all_uoff[u_cur] = cur.np;
                h_all_ucnt[u_cur] = cnt;
                std::memcpy(h_all_ptok + p_cur, exp_toks[e].data(), cnt * sizeof(uint32_t));
                std::memcpy(h_all_pw + p_cur, exp_ws[e].data(), cnt * sizeof(float));
                ++u_cur;
                p_cur += cnt;
                ++cur.nu;
                cur.np += cnt;
                cur.min_cnt = std::min(cur.min_cnt, cnt);
            }
            if (cur.nu > 0u) {
                cur.last_for_buf = true;
                miss_waves.push_back(cur);
                buf_has_pref_wave[b_idx] = true;
            } else if (miss_waves.size() > first_wave_idx) {
                miss_waves.back().last_for_buf = true;
                buf_has_pref_wave[b_idx] = true;
            }
        }

        // Pack remaining non-prefetched GPU missed expert waves, prioritizing immediately-free stage buffers first!
        // Keep cur.gids ascending for contiguous PCIe DMA while packing GPU metadata heaviest-first!
        {
            uint32_t buf_order[kMaxStageBufs]{};
            uint32_t n_ord = 0u;
            for (uint32_t b_idx = 0u; b_idx < n_stage_bufs; ++b_idx) {
                if (!buf_has_pref_wave[b_idx]) buf_order[n_ord++] = b_idx;
            }
            for (uint32_t b_idx = 0u; b_idx < n_stage_bufs; ++b_idx) {
                if (buf_has_pref_wave[b_idx]) buf_order[n_ord++] = b_idx;
            }
            uint32_t rem_wave_seq = 0u;
            MoeWave cur{};
            cur.stage_buf = buf_order[0];
            auto flush_nonpref_wave = [&]() {
                if (cur.nu == 0u) return;
                cur.u0 = u_cur;
                cur.p0 = p_cur;
                std::array<uint32_t, kStageHalf> local_ord{};
                for (uint32_t k = 0u; k < cur.nu; ++k) local_ord[k] = k;
                if (moe_sort_heavy_enabled && cur.nu > 1u) {
                    std::sort(local_ord.begin(), local_ord.begin() + cur.nu, [&](uint32_t a, uint32_t b) {
                        const uint32_t ea = cur.gids[a] - l * S::kNumExperts;
                        const uint32_t eb = cur.gids[b] - l * S::kNumExperts;
                        const size_t ca = exp_toks[ea].size();
                        const size_t cb = exp_toks[eb].size();
                        return (ca != cb) ? (ca > cb) : (a < b);
                    });
                }
                uint32_t local_np = 0u;
                for (uint32_t oi = 0u; oi < cur.nu; ++oi) {
                    const uint32_t slot_pos = local_ord[oi];
                    const uint32_t e = cur.gids[slot_pos] - l * S::kNumExperts;
                    const uint32_t cnt = static_cast<uint32_t>(exp_toks[e].size());
                    h_all_slots[u_cur] = d_stage[cur.stage_buf] + static_cast<uint64_t>(slot_pos) * el.slot_bytes;
                    h_all_uoff[u_cur] = local_np;
                    h_all_ucnt[u_cur] = cnt;
                    std::memcpy(h_all_ptok + p_cur, exp_toks[e].data(), cnt * sizeof(uint32_t));
                    std::memcpy(h_all_pw + p_cur, exp_ws[e].data(), cnt * sizeof(float));
                    ++u_cur;
                    p_cur += cnt;
                    local_np += cnt;
                }
                miss_waves.push_back(cur);
            };
            for (uint32_t e = 0; e < S::kNumExperts; ++e) {
                if (pref_buf_of_e[e] >= 0 || is_cpu_miss[e]) continue;
                const uint32_t cnt = static_cast<uint32_t>(exp_toks[e].size());
                if (cnt == 0) continue;
                const uint32_t gid = l * S::kNumExperts + e;
                const int32_t slot = expert_to_slot_[gid];
                if (slot >= 0 && static_cast<uint32_t>(slot) < active_slots) continue;
                prompt_hits[gid] += static_cast<float>(cnt);
                expert_session_hits_[gid] += static_cast<double>(cnt);
                stats_.expert_cache_misses += cnt;

                if (cur.nu > 0 && (cur.nu >= kStageHalf || cur.np + cnt > kMaxWavePairs)) {
                    flush_nonpref_wave();
                    ++rem_wave_seq;
                    cur = MoeWave{};
                    cur.stage_buf = buf_order[rem_wave_seq % n_stage_bufs];
                }
                cur.gids[cur.nu] = gid;
                ++cur.nu;
                cur.np += cnt;
                cur.min_cnt = std::min(cur.min_cnt, cnt);
            }
            flush_nonpref_wave();
        }

        if (moe_subprofile) {
            sub_moe_group_ms += std::chrono::duration<double, std::milli>(pf_t0() - t_mg0).count();
        }
        const auto t_mw0 = moe_subprofile ? pf_t0() : std::chrono::steady_clock::time_point{};

        auto enqueue_layer_wave = [&](const uint32_t* gids, uint32_t count, uint32_t stage_buf) -> bool {
            if (cur_plan.use_bounce) {
                return enqueue_gids_bounced(gids, count, stage_buf);
            }
            return enqueue_gids_h2d(gids, count, stage_buf);
        };

        // 4. Upload ALL GPU metadata for this layer in ONE H2D copy on stream_, AND kick off any free stage_bufs on copy_stream_!
        if (u_cur > 0u) {
            if (!cuda_copy_h2d_async(d_m_g_meta, h_meta, meta_total_bytes, stream_, err)) return fail();
        }
        const uint32_t fp4_min_cnt = use_fp4_tc ? ops::prefill_fp4_tc_min_cnt() : 32u;
        bool any_wave_needs_f16 = !pf_f32 && !use_fp4_tc && (!res_waves.empty() || !miss_waves.empty());
        if (!pf_f32 && use_fp4_tc && !use_fp4_2term && !use_fp4_opt) {
            for (const auto& rw : res_waves) {
                if (rw.min_cnt < fp4_min_cnt) { any_wave_needs_f16 = true; break; }
            }
            if (!any_wave_needs_f16) {
                for (const auto& mw : miss_waves) {
                    if (mw.min_cnt < fp4_min_cnt) { any_wave_needs_f16 = true; break; }
                }
            }
        }
        // Ensure commit_stream_ BF16 D2H of d_m_mixed_bf16 completes only if MoE will overwrite aliased d_m_mixed_f16!
        if (d2h_mixed_in_flight && any_wave_needs_f16) {
            if (!cuda_stream_wait_event(stream_, ev_commit_done_, err)) return fail();
        }

        const bool cross_layer_ok = cross_layer_prefetch_enabled && has_next_layer &&
                                    next_plan.layer_pinned && (next_plan.layer_pref_bufs > 0u);
        bool next_buf_prefetched[kMaxStageBufs]{};

        // If a stage_buf has no prefetched GPU compute wave, kick off its first non-prefetched wave immediately;
        // if completely unused by Layer l, kick off Layer l+1's cross-layer prefetch immediately!
        for (uint32_t b_idx = 0u; b_idx < n_stage_bufs; ++b_idx) {
            if (buf_has_pref_wave[b_idx]) continue;
            bool enqueued_cur = false;
            for (auto& mw : miss_waves) {
                if (!mw.h2d_enqueued && mw.stage_buf == b_idx) {
                    if (!enqueue_layer_wave(mw.gids.data(), mw.nu, b_idx)) return fail();
                    mw.h2d_enqueued = true;
                    enqueued_cur = true;
                    break;
                }
            }
            if (!enqueued_cur && cross_layer_ok && b_idx < next_plan.layer_pref_bufs && next_plan.pref_n[b_idx] > 0u) {
                if (!enqueue_gids_h2d(next_plan.pref_gids[b_idx], next_plan.pref_n[b_idx], b_idx)) return fail();
                next_buf_prefetched[b_idx] = true;
                ++sub_cross_layer_bufs;
            }
        }

        bool out_zeroed = false;
        bool x_f16_ready = false;
        bool x_fp4_ready = false;
        bool x_q8_ready = false;
        auto* d_x_fp4_scratch = use_fp4_tc ? reinterpret_cast<uint8_t*>(d_w_bf16_extra) : nullptr;
        auto* d_inter_fp4_scratch = use_fp4_tc ? reinterpret_cast<uint8_t*>(d_w_bf16_primary) : nullptr;

        auto launch_moe_wave = [&](const MoeWave& w) -> bool {
            const bool has_small = (w.min_cnt < fp4_min_cnt);
            if (pf_f32) {
                if (!ops::nvfp4_experts_batch_grouped_q8(d_all_slots + w.u0, d_all_uoff + w.u0, d_all_ucnt + w.u0, w.nu,
                                                         d_all_ptok + w.p0, d_all_pw + w.p0,
                                                         d_m_mixed, d_m_x_q8, d_m_x_sc, d_m_inter_q8, d_m_inter_sc, d_m_block_out,
                                                         batch, S::kHiddenSize, S::kMoeInter,
                                                         el.gate_data_off, el.gate_scale_off,
                                                         el.up_data_off, el.up_scale_off,
                                                         el.down_data_off, el.down_scale_off,
                                                         el.meta_off, stream_, err,
                                                         /*zero_out=*/!out_zeroed,
                                                         /*x_q8_ready=*/x_q8_ready)) {
                    return false;
                }
                out_zeroed = true;
                x_q8_ready = true;
                return true;
            }
            if (use_fp4_2term) {
                if (!ops::nvfp4_experts_batch_grouped_2term(
                        d_all_slots + w.u0, d_all_uoff + w.u0, d_all_ucnt + w.u0, w.nu,
                        d_all_ptok + w.p0, d_all_pw + w.p0,
                        d_m_mixed, d_m_block_out,
                        batch, S::kHiddenSize, S::kMoeInter,
                        el.gate_data_off, el.gate_scale_off,
                        el.up_data_off, el.up_scale_off,
                        el.down_data_off, el.down_scale_off,
                        el.meta_off, stream_, err,
                        /*zero_out=*/!out_zeroed,
                        /*gate_softcap=*/0.0f,
                        /*up_softcap=*/0.0f,
                        /*x_2term_scratch_dev=*/d_x_fp4_scratch,
                        /*x_2term_ready=*/x_fp4_ready,
                        /*inter_2term_scratch_dev=*/d_inter_fp4_scratch,
                        /*wave_total_pairs=*/w.np)) {
                    return false;
                }
                out_zeroed = true;
                x_fp4_ready = true;
                return true;
            }
            if (use_fp4_opt) {
                if (!ops::nvfp4_experts_batch_grouped_opt(
                        d_all_slots + w.u0, d_all_uoff + w.u0, d_all_ucnt + w.u0, w.nu,
                        d_all_ptok + w.p0, d_all_pw + w.p0,
                        d_m_mixed, d_m_block_out,
                        batch, S::kHiddenSize, S::kMoeInter,
                        el.gate_data_off, el.gate_scale_off,
                        el.up_data_off, el.up_scale_off,
                        el.down_data_off, el.down_scale_off,
                        el.meta_off, stream_, err,
                        /*zero_out=*/!out_zeroed,
                        /*gate_softcap=*/0.0f,
                        /*up_softcap=*/0.0f,
                        /*x_opt_scratch_dev=*/d_x_fp4_scratch,
                        /*x_opt_ready=*/x_fp4_ready,
                        /*inter_opt_scratch_dev=*/d_inter_fp4_scratch,
                        /*wave_total_pairs=*/w.np)) {
                    return false;
                }
                out_zeroed = true;
                x_fp4_ready = true;
                return true;
            }
            if (!ops::nvfp4_experts_batch_grouped(d_all_slots + w.u0, d_all_uoff + w.u0, d_all_ucnt + w.u0, w.nu,
                                                  d_all_ptok + w.p0, d_all_pw + w.p0,
                                                  d_m_mixed, d_m_moe_inter, d_m_block_out,
                                                  batch, S::kHiddenSize, S::kMoeInter,
                                                  el.gate_data_off, el.gate_scale_off,
                                                  el.up_data_off, el.up_scale_off,
                                                  el.down_data_off, el.down_scale_off,
                                                  el.meta_off, stream_, err,
                                                  /*zero_out=*/!out_zeroed,
                                                  /*x_f16_dev=*/d_m_mixed_f16,
                                                  /*x_f16_ready=*/x_f16_ready,
                                                  /*num_unique_dev=*/nullptr,
                                                  /*gate_softcap=*/0.0f,
                                                  /*up_softcap=*/0.0f,
                                                  /*x_fp4_scratch_dev=*/d_x_fp4_scratch,
                                                  /*x_fp4_ready=*/x_fp4_ready,
                                                  /*inter_fp4_scratch_dev=*/d_inter_fp4_scratch,
                                                  /*wave_total_pairs=*/w.np,
                                                  /*wave_has_small_cnt=*/has_small)) {
                return false;
            }
            out_zeroed = true;
            if (use_fp4_tc) {
                x_fp4_ready = true;
                if (has_small) x_f16_ready = true;
            } else {
                x_f16_ready = true;
            }
            return true;
        };

        // 5. Optimal PCIe-hiding wave order + Cross-Layer PCIe Expert Prefetch:
        //    5a) Prefetched miss waves FIRST -> frees d_stage[0] immediately so copy_stream_ begins streaming
        //        remaining non-prefetched misses at t ≈ 0.7 ms instead of sitting idle during res_waves!
        //    5b) Resident hit waves SECOND -> overlaps 100% of remaining PCIe H2D with zero VRAM-stage dependency!
        //    5c) Non-prefetched miss waves THIRD -> as each d_stage[b] finishes its final Layer l wave, copy_stream_
        //        waits ONLY on ev_comp[b] and immediately prefetches Layer l+1's experts into d_stage[b]!
        size_t n_pref_waves = 0u;
        while (n_pref_waves < miss_waves.size() && miss_waves[n_pref_waves].prefetched) ++n_pref_waves;

        bool buf_comp_recorded[kMaxStageBufs]{};
        auto run_miss_wave = [&](size_t wi) -> bool {
            auto& mw = miss_waves[wi];
            if (mw.first_for_buf) {
                if (!cuda_stream_wait_event(stream_, ev_h2d[mw.stage_buf], err)) return false;
            }
            if (!launch_moe_wave(mw)) return false;
            if (mw.last_for_buf) {
                if (!cuda_event_record(ev_comp[mw.stage_buf], stream_, err)) return false;
                buf_comp_recorded[mw.stage_buf] = true;
                // Immediately enqueue the next unqueued Layer l wave targeting this freed stage_buf!
                bool enqueued_more_cur = false;
                for (size_t nj = std::max(wi + 1u, n_pref_waves); nj < miss_waves.size(); ++nj) {
                    if (!miss_waves[nj].h2d_enqueued && miss_waves[nj].stage_buf == mw.stage_buf) {
                        if (!cuda_stream_wait_event(copy_stream_, ev_comp[mw.stage_buf], err)) return false;
                        if (!enqueue_layer_wave(miss_waves[nj].gids.data(), miss_waves[nj].nu, mw.stage_buf)) return false;
                        miss_waves[nj].h2d_enqueued = true;
                        enqueued_more_cur = true;
                        break;
                    }
                }
                // If this was the LAST wave on mw.stage_buf in Layer l, start Layer l+1's prefetch RIGHT NOW!
                if (!enqueued_more_cur && cross_layer_ok &&
                    mw.stage_buf < next_plan.layer_pref_bufs && next_plan.pref_n[mw.stage_buf] > 0u &&
                    !next_buf_prefetched[mw.stage_buf]) {
                    if (!cuda_stream_wait_event(copy_stream_, ev_comp[mw.stage_buf], err)) return false;
                    if (!enqueue_gids_h2d(next_plan.pref_gids[mw.stage_buf], next_plan.pref_n[mw.stage_buf], mw.stage_buf))
                        return false;
                    next_buf_prefetched[mw.stage_buf] = true;
                    ++sub_cross_layer_bufs;
                }
            }
            return true;
        };

        const bool record_s57_probe =
            s57_pace_on && (n_cpu_exps > 0u) && !s57_probe_pending &&
            (ev_arm_start_ != nullptr) && (ev_arm_end_ != nullptr);
        if (record_s57_probe) {
            if (!cuda_event_record(ev_arm_start_, stream_, err)) return fail();
        }
        for (size_t wi = 0u; wi < n_pref_waves; ++wi) {
            if (!run_miss_wave(wi)) return fail();
        }
        for (const auto& rw : res_waves) {
            if (!launch_moe_wave(rw)) return fail();
        }
        for (size_t wi = n_pref_waves; wi < miss_waves.size(); ++wi) {
            if (!run_miss_wave(wi)) return fail();
        }
        if (record_s57_probe) {
            if (!cuda_event_record(ev_arm_end_, stream_, err)) return fail();
        }
        // Make copy_stream_ wait for this layer's last compute on any used stage_buf not yet cross-layer prefetched!
        for (uint32_t b_idx = 0u; b_idx < n_stage_bufs; ++b_idx) {
            if (buf_comp_recorded[b_idx] && !next_buf_prefetched[b_idx]) {
                if (!cuda_stream_wait_event(copy_stream_, ev_comp[b_idx], err)) return fail();
            }
        }
        if (moe_subprofile) {
            pf_add(t_mw0, sub_moe_waves_ms);
        }
        // Drop dead MoE activation/intermediate scratch from L2 without DRAM write-back before next layer!
        if (use_l2_discard && use_fp4_tc && x_fp4_ready) {
            const size_t x_sc_b = use_fp4_2term
                ? static_cast<size_t>(ops::nvfp4_2term_act_scratch_bytes(batch, S::kHiddenSize))
                : (use_fp4_opt
                       ? static_cast<size_t>(ops::nvfp4_opt_act_scratch_bytes(batch, S::kHiddenSize))
                       : static_cast<size_t>(ops::nvfp4_act_scratch_bytes(batch, S::kHiddenSize)));
            if (!ops::discard_l2_buffer(d_x_fp4_scratch, x_sc_b, stream_, err)) return fail();
            const size_t i_sc_b = use_fp4_2term
                ? static_cast<size_t>(ops::nvfp4_2term_inter_scratch_bytes(std::min<uint32_t>(total_pairs_cap, kMaxWavePairs), S::kMoeInter, 1024u))
                : (use_fp4_opt
                       ? static_cast<size_t>(ops::nvfp4_opt_inter_scratch_bytes(std::min<uint32_t>(total_pairs_cap, kMaxWavePairs), S::kMoeInter, 2048u))
                       : static_cast<size_t>(ops::nvfp4_act_scratch_bytes(std::min<uint32_t>(total_pairs_cap, kMaxWavePairs), S::kMoeInter)));
            if (!ops::discard_l2_buffer(d_inter_fp4_scratch, i_sc_b, stream_, err)) return fail();
        }

        // 6b. Concurrently compute low-multiplicity missed experts on CPU pool while GPU + PCIe DMA run!
        if (n_cpu_exps > 0u) {
            if (d2h_mixed_in_flight) {
                if (!cuda_event_sync(ev_commit_done_, err)) return fail();
                d2h_mixed_in_flight = false;
            }
            const bool time_cpu = profile_ || record_s57_probe;
            const auto t_c0 = time_cpu ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            cpu_pool_.run_prefill_misses_bf16_f16(cpu_slots.data(), cpu_uoff.data(), cpu_ucnt.data(), n_cpu_exps,
                                                  cpu_ptok.data(), cpu_pw.data(), cpu_total_pairs,
                                                  h_prefill_cpu_mixed_, h_prefill_cpu_out_,
                                                  batch, S::kHiddenSize, S::kMoeInter,
                                                  el.gate_data_off, el.gate_scale_off,
                                                  el.up_data_off, el.up_scale_off,
                                                  el.down_data_off, el.down_scale_off,
                                                  el.meta_off);
            if (time_cpu) {
                const double c_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_c0).count();
                if (profile_) pf_cpu_moe_ms += c_ms;
                if (record_s57_probe) {
                    s57_pending_cpu_ms = c_ms;
                    s57_probe_pending = true;
                }
            }
        } else if (d2h_mixed_in_flight) {
            if (!cuda_stream_wait_event(stream_, ev_commit_done_, err)) return fail();
            d2h_mixed_in_flight = false;
        }

        // 7. Combine GPU routed + FP16 CPU routed (if any, tiled through idle 32 MiB d_w_bf16_primary!) + gated shared expert + MLP HC Write!
        const uint32_t gpu_mask = out_zeroed ? 0xFFFFFFFFu : 0u;
        if (n_cpu_exps > 0u) {
            constexpr uint32_t kCpuOutTile = 8192u;  // 8192 * 2048 * 2 = 32 MiB == d_w_bf16_primary (0 extra VRAM!)
            uint16_t* d_cpu_tile = d_w_bf16_primary;
            for (uint32_t off = 0u; off < batch; off += kCpuOutTile) {
                const uint32_t tc = std::min<uint32_t>(kCpuOutTile, batch - off);
                if (!cuda_copy_h2d_async(d_cpu_tile,
                                         h_prefill_cpu_out_ + static_cast<size_t>(off) * S::kHiddenSize,
                                         static_cast<size_t>(tc) * S::kHiddenSize * sizeof(uint16_t), stream_, err)) {
                    return fail();
                }
                if (!kernels::add_gated_shared_batch_f16_cpu(d_m_block_out + static_cast<size_t>(off) * S::kHiddenSize,
                                                             d_m_shared_out + static_cast<size_t>(off) * S::kHiddenSize,
                                                             d_m_shared_gate + off, d_cpu_tile,
                                                             gpu_mask, 0xFFFFFFFFu, S::kHiddenSize, tc, stream_, err)) {
                    return fail();
                }
            }
        } else {
            if (!kernels::add_gated_shared_batch(d_m_block_out, d_m_shared_out, d_m_shared_gate, nullptr,
                                                 gpu_mask, 0u, S::kHiddenSize, batch, stream_, err))
                return fail();
        }
        // d_m_shared_out (batch * 8 KiB, up to 32 MiB) is dead until next layer's shared expert overwrites it.
        if (use_l2_discard) {
            if (!ops::discard_l2_buffer(d_m_shared_out, static_cast<size_t>(batch) * S::kHiddenSize * sizeof(float),
                                        stream_, err))
                return fail();
        }
        // Phase 9D: Fuse MLP HC Write into next layer's Attn HC Read on 38 layers (l=1..38; excluding l=0 before PLE
        // and l=39 final layer), saving 38 kernel launches and 10.5 GB GDDR7 R traffic!
        if (hc_fuse_interlayer_enabled && has_next_layer && (l + 1u) != S::kPleLayerIndex) {
            pending_mlp_post_res = true;
        } else {
            if (!kernels::gr_post_residual(d_m_R, d_m_block_out, d_m_hc_inject, S::kHiddenSize, S::kHcCount, stream_, err, batch))
                return fail();
            pending_mlp_post_res = false;
        }
        pf_add(tm0, pf_moe_ms);

        // Fallback tap if target_layer_ids includes final layer
        if (drafter_ && l + 1u == S::kNumLayers && keep_taps > 0) {
            const int slot = drafter_->tap_slot(l);
            if (slot >= 0) {
                // Only needed if a custom drafter taps layer 39 (Qwen4-DFlash2 taps 19,23,27,31,35)
                if (!drafter_->record_tap(d_m_R + static_cast<size_t>(tap_start) * S::kHcStreamDim,
                                          std::min<uint32_t>(keep_taps, 32u), static_cast<uint32_t>(slot), stream_, err))
                    return fail();
            }
        }
        if (has_next_layer) {
            cur_plan = next_plan;
            std::memcpy(cur_buf_prefetched, next_buf_prefetched, sizeof(cur_buf_prefetched));
        }
    }

    // Phase 14C: Overlap ~91% of borrowed-slot PCIe restore on copy_stream_ with DFlash2 commit_from_taps + final_logits on stream_!
    const bool can_overlap_restore = restore_overlap_v2 && !defer_restore && experts_pinned && !file_backed_experts &&
                                     (eff_borrow > 0u) && ((drafter_ && keep_taps > 0u) || compute_last_logits);
    if (can_overlap_restore) {
        const auto tr0 = pf_t0();
        if (!sync_commit_stream(err)) return fail();
        if (compute_last_logits) {
            const float* last_R = d_m_R + static_cast<size_t>(batch - 1u) * S::kHcStreamDim;
            if (!cuda_copy_d2d_async(d_R_, last_R, static_cast<size_t>(S::kHcStreamDim) * sizeof(float), stream_, err))
                return fail();
        }
        if (!cuda_event_record(ev_comp[0], stream_, err)) return fail();
        if (!blas_.set_workspace(nullptr, 0, err)) return fail();

        // Plan prompt-seeded tail slots on host while GPU finishes Layer 39 tail.
        std::vector<float> dump_pre;
        if (residency_dump_file() != nullptr) dump_pre = expert_lrfu_;
        float p_max = 0.0f;
        float w_max = 0.0f;
        for (uint32_t g = 0; g < S::kTotalExperts; ++g) {
            if (prompt_hits[g] > p_max) p_max = prompt_hits[g];
            if (expert_lrfu_[g] > w_max) w_max = expert_lrfu_[g];
        }
        if (p_max > 0.0f) {
            const float alpha = std::min(0.75f, static_cast<float>(batch) / 512.0f);
            const float inv_p = 1.0f / p_max;
            if (w_max > 0.0f) {
                const float inv_w = 1.0f / w_max;
                for (uint32_t g = 0; g < S::kTotalExperts; ++g) {
                    expert_lrfu_[g] = 12.0f * ((1.0f - alpha) * (expert_lrfu_[g] * inv_w) + alpha * (prompt_hits[g] * inv_p));
                }
            } else {
                for (uint32_t g = 0; g < S::kTotalExperts; ++g) {
                    expert_lrfu_[g] = 12.0f * (prompt_hits[g] * inv_p);
                }
            }
            lrfu_inv_decay_ = 1.0;
            rounds_since_prefill_ = 0;
            decode_miss_ema_ = 0.25f;
        }
        for (uint32_t s = active_slots; s < n_slots; ++s) {
            const int32_t old_gid = slot_to_expert_[s];
            if (old_gid >= 0) {
                expert_to_slot_[old_gid] = -1;
                slot_to_expert_[s] = -1;
            }
        }
        std::vector<uint32_t> cand_nonres;
        cand_nonres.reserve(S::kTotalExperts);
        for (uint32_t g = 0; g < S::kTotalExperts; ++g) {
            if (expert_to_slot_[g] < 0 && !w_->is_expert_cpu_only(g) && expert_lrfu_[g] > 0.0f) cand_nonres.push_back(g);
        }

        const uint64_t borrow_byte_off = static_cast<uint64_t>(n_slots - n_borrow) * el.slot_bytes;
        const uint64_t taps_lo = (drafter_ && keep_taps > 0u) ? (borrow_byte_off + L.off_taps) : 0ull;
        const uint64_t taps_hi = (drafter_ && keep_taps > 0u)
            ? (taps_lo + static_cast<uint64_t>(keep_taps) * NT * S::kHiddenSize * sizeof(float))
            : 0ull;

        std::vector<PinnedArena::H2DBatchCopy> early_copies;
        std::vector<PinnedArena::H2DBatchCopy> late_copies;
        early_copies.reserve(eff_borrow);
        late_copies.reserve(64u);
        auto push_slot_copy = [&](uint32_t s, uint32_t gid) {
            slot_to_expert_[s] = static_cast<int32_t>(gid);
            expert_to_slot_[gid] = static_cast<int32_t>(s);
            const uint64_t exp_off = static_cast<uint64_t>(gid) * el.slot_bytes;
            const uint64_t s_lo = static_cast<uint64_t>(s) * el.slot_bytes;
            const uint64_t s_hi = s_lo + el.slot_bytes;
            uint8_t* dst_vram = cache_base + s_lo;
            const bool overlaps_taps = (taps_hi > taps_lo) && (s_lo < taps_hi) && (s_hi > taps_lo);
            if (overlaps_taps) {
                late_copies.push_back(PinnedArena::H2DBatchCopy{dst_vram, exp_off, el.slot_bytes});
            } else {
                early_copies.push_back(PinnedArena::H2DBatchCopy{dst_vram, exp_off, el.slot_bytes});
            }
        };

        if (free_slot_cursor_ < n_slots) {
            if (free_slot_cursor_ > active_slots) free_slot_cursor_ = active_slots;
            const uint32_t fill_n = std::min<uint32_t>({n_slots - free_slot_cursor_, eff_borrow,
                                                        static_cast<uint32_t>(cand_nonres.size())});
            if (fill_n > 0u) {
                std::partial_sort(cand_nonres.begin(), cand_nonres.begin() + fill_n, cand_nonres.end(),
                                  [&](uint32_t a, uint32_t b) { return expert_lrfu_[a] > expert_lrfu_[b]; });
                for (uint32_t i = 0u; i < fill_n; ++i) {
                    push_slot_copy(free_slot_cursor_++, cand_nonres[i]);
                }
            }
        } else {
            const uint32_t want_top = std::min<uint32_t>(static_cast<uint32_t>(cand_nonres.size()), eff_borrow);
            if (want_top > 0u) {
                std::partial_sort(cand_nonres.begin(), cand_nonres.begin() + want_top, cand_nonres.end(),
                                  [&](uint32_t a, uint32_t b) { return expert_lrfu_[a] > expert_lrfu_[b]; });
            }
            for (uint32_t i = 0u; i < want_top && active_slots + i < n_slots; ++i) {
                push_slot_copy(active_slots + i, cand_nonres[i]);
            }
        }
        if (residency_dump_file() != nullptr) {
            residency_dump(batch, n_slots, active_slots, prompt_hits, dump_pre, expert_lrfu_, expert_to_slot_);
        }
        deferred_active_slots_ = 0xFFFFFFFFu;
        device_expert_map_dirty_ = true;

        bool ok_ov = true;
        if (!early_copies.empty()) {
            if (!cuda_stream_wait_event(copy_stream_, ev_comp[0], err) ||
                !w_->pinned_experts.copy_h2d_batch_async(early_copies.data(), early_copies.size(), copy_stream_, err)) {
                ok_ov = false;
            }
        }

        // 3. Commit DFlash2 taps on stream_ CONCURRENTLY with early_copies PCIe DMA on copy_stream_!
        if (ok_ov && drafter_ && keep_taps > 0) {
            for (uint32_t off = 0; off < keep_taps; off += 32u) {
                const uint32_t cnt = std::min<uint32_t>(32u, keep_taps - off);
                if (!drafter_->commit_from_taps(d_m_taps + static_cast<size_t>(off) * NT * S::kHiddenSize,
                                                cnt, base_pos + static_cast<int32_t>(tap_start + off), stream_, err)) {
                    ok_ov = false;
                    break;
                }
            }
        }
        if (ok_ov && !late_copies.empty()) {
            if (!cuda_event_record(ev_comp[1], stream_, err) ||
                !cuda_stream_wait_event(copy_stream_, ev_comp[1], err) ||
                !w_->pinned_experts.copy_h2d_batch_async(late_copies.data(), late_copies.size(), copy_stream_, err)) {
                ok_ov = false;
            }
        }

        // 4. Final logits on stream_ (from persistent d_R_) CONCURRENTLY with copy_stream_ restore!
        if (ok_ov && compute_last_logits) {
            const auto& hc = w_->final_hc_mixer;
            if (!kernels::rmsnorm_per_stream(d_R_, hc.hc_norm, d_xn_, S::kHiddenSize, S::kHcCount, eps, stream_, err) ||
                !ops::gemv_q6(hc.down, d_xn_, d_hc_lo_, stream_, err) ||
                !kernels::gr_down_silu(d_hc_lo_, S::kHcLowRank, S::kHcCount, stream_, err) ||
                !ops::gemv_fp8(hc.up, d_hc_lo_, d_hc_gate_, stream_, err) ||
                !kernels::gr_pre_gated_mix(d_xn_, d_hc_gate_, d_mixed_, S::kHiddenSize, S::kHcCount, stream_, err) ||
                !ops::gemv_q6(w_->lm_head, d_mixed_, d_logits_, stream_, err)) {
                ok_ov = false;
            }
        }

        // Rebuild host LRFU heap while GPU + PCIe DMA run in parallel!
        heap_rebuild();
        if (cache_policy_v2_) seed_promo_backlog(prompt_hits);

        // Always finish late_copies & drain both streams so VRAM cache stays 100% consistent even on error.
        if (!ok_ov && !late_copies.empty()) {
            std::string lerr;
            (void) cuda_stream_sync(stream_, lerr);
            (void) w_->pinned_experts.copy_h2d_batch_async(late_copies.data(), late_copies.size(), copy_stream_, lerr);
        }
        std::string serr;
        if (!cuda_stream_sync(stream_, serr) && ok_ov) { err = serr; ok_ov = false; }
        if (!cuda_stream_sync(copy_stream_, serr) && ok_ov) { err = serr; ok_ov = false; }
        if (!ok_ov) return false;
        pf_add(tr0, pf_rest_ms);
    } else {
        // 3. Commit DFlash2 taps in 32-token slices (100% bit-exact sliding-window KV ring!)
        if (drafter_ && keep_taps > 0) {
            for (uint32_t off = 0; off < keep_taps; off += 32u) {
                const uint32_t cnt = std::min<uint32_t>(32u, keep_taps - off);
                if (!drafter_->commit_from_taps(d_m_taps + static_cast<size_t>(off) * NT * S::kHiddenSize,
                                                cnt, base_pos + static_cast<int32_t>(tap_start + off), stream_, err))
                    return fail();
            }
        }

        // 4. Final logits for the last token if requested
        if (compute_last_logits) {
            const float* last_R = d_m_R + static_cast<size_t>(batch - 1u) * S::kHcStreamDim;
            const auto& hc = w_->final_hc_mixer;
            if (!kernels::rmsnorm_per_stream(last_R, hc.hc_norm, d_xn_, S::kHiddenSize, S::kHcCount, eps, stream_, err)) return fail();
            if (!ops::gemv_q6(hc.down, d_xn_, d_hc_lo_, stream_, err)) return fail();
            if (!kernels::gr_down_silu(d_hc_lo_, S::kHcLowRank, S::kHcCount, stream_, err)) return fail();
            if (!ops::gemv_fp8(hc.up, d_hc_lo_, d_hc_gate_, stream_, err)) return fail();
            if (!kernels::gr_pre_gated_mix(d_xn_, d_hc_gate_, d_mixed_, S::kHiddenSize, S::kHcCount, stream_, err)) return fail();
            if (!ops::gemv_q6(w_->lm_head, d_mixed_, d_logits_, stream_, err)) return fail();
        }

        // 5. Restore / prompt-seed borrowed tail expert slots (~16-30 ms over PCIe, 0 ms extra TTFT!)
        //    Deferred between consecutive >4K GPU-prefill chunks so the PCIe restore only runs once.
        const auto tr0 = pf_t0();
        if (!defer_restore) {
            if (!restore_borrowed_slots(err, /*apply_prompt_seed=*/true)) return false;
        } else {
            deferred_active_slots_ = active_slots;
            if (!cuda_stream_sync(stream_, err)) { flush_ignore(); return false; }
            if (!cuda_stream_sync(copy_stream_, err)) { flush_ignore(); return false; }
            if (!blas_.set_workspace(nullptr, 0, err)) { flush_ignore(); return false; }
        }
        pf_add(tr0, pf_rest_ms);
    }
    if (profile_) {
        std::fprintf(stderr,
                     "[prefill-gpu B=%u borrow=%u streamed=%.2fGB%s%s%s%s] setup=%.1fms pref=%.1fms ple=%.1fms hc=%.1fms gdn=%.1fms qsa=%.1fms moe=%.1fms restore=%.1fms",
                     batch, n_borrow, static_cast<double>(total_streamed_bytes) / 1e9,
                     use_fp8_tc ? (use_hc_qmma_sf ? " fp8tc+hc_qmma_sf" : (use_hc_fp8tc_pref ? " fp8tc+hc" : " fp8tc")) : (pf_f32 ? " f32+q8" : ""),
                     use_fp4_2term ? " fp4_2term" : (use_fp4_opt ? " fp4_opt" : (use_fp4_tc ? " fp4tc" : "")),
                     use_l2_discard ? " l2disc" : "",
                     experts_pinned ? "" : " pageable",
                     pf_setup_ms, pf_pref_ms, pf_ple_ms, pf_hc_ms, pf_gdn_ms, pf_qsa_ms, pf_moe_ms, pf_rest_ms);
        if (total_cpu_miss_exps > 0u) {
            std::fprintf(stderr, " (cpu_miss=%llu/%llu %.1fms)",
                         static_cast<unsigned long long>(total_cpu_miss_exps),
                         static_cast<unsigned long long>(total_cpu_miss_exps + total_gpu_miss_exps),
                         pf_cpu_moe_ms);
        }
        std::fprintf(stderr, "\n");
        if (moe_subprofile) {
            std::fprintf(stderr,
                         "[prefill-sub] ple_wait=%.1fms ple_gpu=%.1fms moe_group=%.1fms moe_waves=%.1fms "
                         "cross_layer_bufs=%u unpinned_bounce_layers=%u ple_fetch=%.1fms\n",
                         sub_ple_wait_ms, sub_ple_gpu_ms, sub_moe_group_ms, sub_moe_waves_ms,
                         sub_cross_layer_bufs, sub_unpinned_bounce_layers, ple_fetch_ms);
        }
    }
    if (qsa_subprofile) {
        std::fprintf(stderr,
                     "[qsa-sub B=%u%s] deq=%.1fms proj=%.1fms kv_pack=%.1fms idx_score=%.1fms idx_topk=%.1fms attn_dense=%.1fms attn_sparse=%.1fms o_gemm=%.1fms\n",
                     batch, pf_f32 ? " f32" : (qsa_legacy ? " legacy" : " p8a"),
                     qsa_sub_deq_ms, qsa_sub_proj_ms, qsa_sub_kv_ms,
                     qsa_sub_idx_score_ms, qsa_sub_idx_topk_ms,
                     qsa_sub_attn_dense_ms, qsa_sub_attn_sparse_ms, qsa_sub_out_ms);
    }

    pos_ += static_cast<int32_t>(batch);
    const size_t old_hist = history_tokens_.size();
    history_tokens_.insert(history_tokens_.end(), token_ids, token_ids + batch);
    ngram_index_range(old_hist, history_tokens_.size());
    return true;
}

bool Qwen4Engine::forward_batch(const int32_t* token_ids,
                                uint32_t count,
                                bool compute_last_logits,
                                std::string& err,
                                CancelCheck cancel,
                                bool* out_cancelled) {
    if (out_cancelled) *out_cancelled = false;
    if (!ple_anchor_prefetch_wait(err)) return false;
    if (promo_deferred_pos_ < promo_deferred_.size() && !promo_submit_gated(0u, /*all=*/true, err)) return false;
    auto check_cancelled = [&]() -> bool {
        if (cancel.is_cancelled()) {
            if (out_cancelled) *out_cancelled = true;
            err = "cancelled";
            return true;
        }
        return false;
    };
    if (check_cancelled()) return false;
    if (static_cast<uint64_t>(pos_) + count > static_cast<uint64_t>(max_ctx_)) {
        err = "KV cache context limit (" + std::to_string(max_ctx_) + ") exceeded";
        return false;
    }
    shadow_presync_start(token_ids, count);

    // Auto-select full 248K draft vocab for non-ASCII / multilingual prompts, 40960 + dynamic 1024-token supplement otherwise!
    if (drafter_) {
        uint32_t high_toks = 0;
        for (uint32_t i = 0; i < count; ++i) {
            if (token_ids[i] >= 81920 && token_ids[i] < 248044) ++high_toks;
        }
        if (const char* env_v = std::getenv("EXTENSA_DRAFT_VOCAB")) {
            const int v = std::atoi(env_v);
            if (v >= 0 && v <= 248320) drafter_->set_draft_vocab_limit(static_cast<uint32_t>(v));
        } else if (high_toks >= 48u && high_toks * 10u >= count) {
            drafter_->set_draft_vocab_limit(0u);  // full 248K for genuinely non-ASCII / multilingual prompts
        } else if (pos_ == 0) {
            drafter_->set_draft_vocab_limit(DFlash2Drafter::kDefaultDraftVocabLimit);
        }
        drafter_->add_supplement_tokens(token_ids, count);
    }

    // Layerwise PCIe streaming GPU prefill for prompts >= 96 tokens (1,000-2,500+ tok/s vs ~220 tok/s!)
    uint32_t gpu_prefill_min = 96u;
    if (const char* env_m = std::getenv("EXTENSA_GPU_PREFILL_MIN")) {
        const int v = std::atoi(env_m);
        gpu_prefill_min = (v <= 0) ? 0xFFFFFFFFu : static_cast<uint32_t>(v);
    }
    const bool all_vram_prefill_ok =
        (w_->pinned_experts.host_base() == nullptr &&
         active_expert_slots_ >= Qwen4A3BShape::kTotalExperts + 1024u &&
         free_slot_cursor_ >= Qwen4A3BShape::kTotalExperts);
    if (count >= gpu_prefill_min && (w_->pinned_experts.host_base() != nullptr || all_vram_prefill_ok) && active_expert_slots_ >= 320u) {
        // Phase 13B: Allocate KV pages per chunk inside forward_prefill_gpu() / forward_chunk() rather than
        // upfront for all `count` tokens so 512K-1M prefills never trigger NVMe spill on empty future pages!
        const uint32_t max_mega_cap = read_prefill_max_batch_env();
        const float env_cpu_share = read_prefill_cpu_share_env();
        const bool pinned_fp4_tc = !blas_.is_sm61() && w_->pinned_experts.is_pinned() && ops::prefill_fp4_tc_enabled();
        const uint32_t nt = drafter_ ? static_cast<uint32_t>(drafter_->config().target_layer_ids.size()) : 0u;
        const uint32_t dwin = drafter_ ? drafter_->config().sliding_window : 0u;
        struct PlePrefetchGuard {
            Qwen4Engine* e;
            ~PlePrefetchGuard() {
                e->ple_prefetch_join();
                e->ple_pf_n_ = 0u;
                e->ple_next_tokens_ = nullptr;
                e->ple_next_count_ = 0u;
            }
        } ple_pf_guard{this};
        uint32_t off = 0;
        while (off < count) {
            if (check_cancelled()) {
                std::string ferr;
                (void) flush_deferred_borrowed_slots(ferr);
                return false;
            }
            const uint32_t rem = count - off;
            const bool hybrid_cpu = (env_cpu_share != 0.0f) && (cpu_pool_.num_threads() > 0u) &&
                                    !(env_cpu_share < 0.0f && pinned_fp4_tc && rem >= 1024u);
            const PrefillMegaBatchPlan plan = compute_prefill_megabatch_plan(
                rem, active_expert_slots_, static_cast<uint32_t>(pos_), w_->config.indexer_budget,
                dwin, nt, hybrid_cpu, max_mega_cap, blas_.is_sm61(), w_->expert_layout.slot_bytes);
            const uint32_t chunk = (plan.mega_batch >= gpu_prefill_min) ? plan.mega_batch : rem;
            const bool is_last = (off + chunk == count);
            const bool next_uses_gpu_pf = (!is_last && (rem - chunk) >= gpu_prefill_min);
            if (plan.mega_batch >= gpu_prefill_min && chunk >= gpu_prefill_min) {
                ple_next_tokens_ = next_uses_gpu_pf ? token_ids + off + chunk : nullptr;
                ple_next_count_ = next_uses_gpu_pf ? std::min(rem - chunk, chunk) : 0u;
                if (!forward_prefill_gpu(token_ids + off, chunk, is_last && compute_last_logits, err,
                                         cancel, out_cancelled, nullptr, nullptr, 0u, nullptr,
                                         /*defer_restore=*/next_uses_gpu_pf)) {
                    return false;
                }
            } else {
                uint32_t sub = 0;
                while (sub < chunk) {
                    if (check_cancelled()) return false;
                    const uint32_t c = std::min<uint32_t>(kMaxDecodeChunk, chunk - sub);
                    if (!forward_chunk(token_ids + off + sub, c, is_last && (sub + c == chunk) && compute_last_logits, err))
                        return false;
                    sub += c;
                }
            }
            off += chunk;
        }
        return true;
    }

    uint32_t off = 0;
    while (off < count) {
        if (check_cancelled()) return false;
        const uint32_t chunk = std::min<uint32_t>(kMaxDecodeChunk, count - off);
        const bool is_last = (off + chunk == count);
        if (!forward_chunk(token_ids + off, chunk, is_last && compute_last_logits, err)) return false;
        off += chunk;
    }
    return true;
}

void Qwen4Engine::shadow_presync_start(const int32_t* token_ids, uint32_t count) {
    shadow_presync_join();
    static const bool on = [] {
        const char* env = std::getenv("EXTENSA_SHADOW_PRESYNC");
        return !(env != nullptr && env[0] == '0');
    }();
    if (!on || drafter_ == nullptr || w_ == nullptr || w_->model_dir.empty() || !sam_shadow_view_enabled()) return;
    if (count < 4096u) return;  // short batches: the first-round sync is already cheap
    const auto* tok = drafter_->ensure_shadow_tokenizer(w_->model_dir);
    if (tok == nullptr) return;
    ShadowViewSam* sam = &drafter_->shadow_sam();
    // The history as it will be after this batch (forward_prefill_gpu appends the tokens at its end).
    std::vector<int32_t> ids;
    ids.reserve(history_tokens_.size() + count);
    ids.assign(history_tokens_.begin(), history_tokens_.end());
    ids.insert(ids.end(), token_ids, token_ids + count);
    shadow_presync_thread_ = std::thread([sam, tok, ids = std::move(ids)]() {
        const auto t0 = std::chrono::steady_clock::now();
        sam->sync_tokens(ids.data(), ids.size(), [tok](int32_t id) { return tok->decode_token(id); });
        if (std::getenv("EXTENSA_ROUND_TRACE")) {
            std::fprintf(stderr, "[extensa] shadow presync %zu tok in %.1f ms\n", ids.size(),
                         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
    });
}

bool Qwen4Engine::prefill_cached(const std::vector<int32_t>& prompt_ids,
                                 uint32_t& out_cached_tokens,
                                 std::string& err,
                                 uint32_t sys_prefix_hint,
                                 const std::vector<uint32_t>& extra_ckpt_hints,
                                 CancelCheck cancel,
                                 bool* out_cancelled) {
    out_cached_tokens = 0;
    if (out_cancelled) *out_cancelled = false;
    if (prompt_ids.empty()) {
        err = "empty prompt";
        return false;
    }
    if (cancel.is_cancelled()) {
        if (out_cancelled) *out_cancelled = true;
        err = "cancelled";
        return false;
    }

    const bool use_logit_cache = prefix_logit_cache_enabled();
    const bool no_oversplit = prefix_no_oversplit_enabled();

    // Build sorted unique intermediate checkpoint boundaries (system prompt + multi-turn boundaries)
    std::vector<uint32_t> ckpt_bounds;
    if (sys_prefix_hint >= 8u && sys_prefix_hint < prompt_ids.size()) {
        ckpt_bounds.push_back(sys_prefix_hint);
    }
    for (uint32_t h : extra_ckpt_hints) {
        if (h >= 32u && h < prompt_ids.size()) ckpt_bounds.push_back(h);
    }
    std::sort(ckpt_bounds.begin(), ckpt_bounds.end());
    ckpt_bounds.erase(std::unique(ckpt_bounds.begin(), ckpt_bounds.end()), ckpt_bounds.end());

    auto upload_cached_logits = [&](const float* logits_host) -> bool {
        const size_t vocab = Qwen4A3BShape::kVocabSize;
        const size_t nbytes = vocab * sizeof(float);
        if (h_logits_.size() != vocab) h_logits_.resize(vocab);
        std::memcpy(h_logits_.data(), logits_host, nbytes);
        if (!cuda_copy_h2d_async(d_logits_, logits_host, nbytes, stream_, err)) return false;
        return cuda_stream_sync(stream_, err);
    };

    auto capture_boundary_logits = [&]() -> bool {
        if (!use_logit_cache || has_multimodal_history_ || prompt_ids.size() < 16u || d_logits_ == nullptr) {
            return true;
        }
        const size_t vocab = Qwen4A3BShape::kVocabSize;
        if (h_logits_.size() != vocab) h_logits_.resize(vocab);
        if (!cuda_copy_d2h_async(h_logits_.data(), d_logits_, vocab * sizeof(float), stream_, err)) return false;
        if (!cuda_stream_sync(stream_, err)) return false;
        prefix_logit_cache_.store(prompt_ids, h_logits_.data(), vocab);
        if (disk_cache_.enabled() && !disk_cache_.is_lazy_write_mode() &&
            !disk_cache_dir_.empty() && prompt_ids.size() >= disk_cache_.min_persist_tokens()) {
            std::string lerr;
            if (!prefix_logit_cache_.save_to_disk(disk_cache_dir_, disk_cache_fingerprint_,
                                                  prompt_ids, h_logits_.data(), vocab, lerr)) {
                std::fprintf(stderr, "[extensa] prefix-cache logit sidecar save warning: %s\n", lerr.c_str());
            }
        }
        return true;
    };

    auto prefill_tail_with_checkpoints = [&](size_t start_off) -> bool {
        // Wave 2 (EXTENSA_PREFIX_NO_OVERSPLIT=1): compact multi-turn boundaries to <= 1 intermediate split
        // (<= 2 contiguous forward_batch calls total!) so cold multi-turn prompts never re-stream 13 GB per turn.
        const std::vector<uint32_t> planned_bounds = compact_prefill_ckpt_bounds(
            static_cast<uint32_t>(start_off), static_cast<uint32_t>(prompt_ids.size()),
            sys_prefix_hint, ckpt_bounds, no_oversplit);
        for (uint32_t bound : planned_bounds) {
            if (bound <= start_off || bound >= prompt_ids.size()) continue;
            if (cancel.is_cancelled()) {
                if (out_cancelled) *out_cancelled = true;
                err = "cancelled";
                return false;
            }
            if (!forward_batch(prompt_ids.data() + start_off,
                               static_cast<uint32_t>(bound - start_off),
                               /*compute_last_logits=*/false, err, cancel, out_cancelled)) {
                return false;
            }
            if (!save_checkpoint_entry(err)) return false;
            start_off = bound;
        }
        if (cancel.is_cancelled()) {
            if (out_cancelled) *out_cancelled = true;
            err = "cancelled";
            return false;
        }
        const uint32_t rem = static_cast<uint32_t>(prompt_ids.size() - start_off);
        if (!forward_batch(prompt_ids.data() + start_off, rem, /*compute_last_logits=*/true, err,
                           cancel, out_cancelled)) {
            return false;
        }
        // Snapshot the completed prompt + compact 992 KB raw FP32 logits BEFORE generation tokens diverge!
        if (rem >= 32u || (use_logit_cache && prompt_ids.size() >= 16u)) {
            if (!capture_boundary_logits()) return false;
            if (!save_checkpoint_entry(err)) return false;
        }
        return true;
    };

    // 1a. Wave 2 Exact-Retry Live Hit (0 tokens prefilled, bit-exact 992 KB raw FP32 logits restored in <0.1 ms!)
    if (use_logit_cache && !has_multimodal_history_ && !history_tokens_.empty() &&
        prompt_ids.size() == history_tokens_.size() &&
        std::equal(history_tokens_.begin(), history_tokens_.end(), prompt_ids.begin())) {
        if (const std::vector<float>* cached_logits = prefix_logit_cache_.find_exact(prompt_ids);
            cached_logits != nullptr && cached_logits->size() == Qwen4A3BShape::kVocabSize) {
            if (!upload_cached_logits(cached_logits->data())) return false;
            out_cached_tokens = static_cast<uint32_t>(prompt_ids.size());
            radix_cache_.record_hit(out_cached_tokens);
            return true;
        }
        if (disk_cache_.enabled() && !disk_cache_dir_.empty()) {
            std::vector<float> disk_logits;
            if (prefix_logit_cache_.load_from_disk(disk_cache_dir_, disk_cache_fingerprint_,
                                                   prompt_ids, Qwen4A3BShape::kVocabSize, disk_logits)) {
                prefix_logit_cache_.store(prompt_ids, disk_logits.data(), disk_logits.size());
                if (!upload_cached_logits(disk_logits.data())) return false;
                out_cached_tokens = static_cast<uint32_t>(prompt_ids.size());
                radix_cache_.record_hit(out_cached_tokens);
                return true;
            }
        }
    }

    // 1b. Check exact live continuation (zero-copy instant continuation!)
    if (!has_multimodal_history_ && !history_tokens_.empty() && prompt_ids.size() > history_tokens_.size() &&
        std::equal(history_tokens_.begin(), history_tokens_.end(), prompt_ids.begin())) {
        out_cached_tokens = static_cast<uint32_t>(history_tokens_.size());
        radix_cache_.record_hit(out_cached_tokens);
        return prefill_tail_with_checkpoints(out_cached_tokens);
    }

    // 2. Auto-park the current live chat into the Radix Tree before switching away (~1-5 ms with KV page dedup!)
    if (!has_multimodal_history_ && history_tokens_.size() >= 16u) {
        if (!save_checkpoint_entry(err)) return false;
    } else if (has_multimodal_history_ && history_tokens_.size() >= 16u) {
        if (!save_multimodal_checkpoint_entry(err)) return false;
    }

    // 3a. Wave 2 Exact-Retry Radix RAM / Disk Hit (<5 ms TTFT, 0 prefill, bit-exact 0.00e+00 logits!)
    if (use_logit_cache) {
        if (PrefixCheckpoint* exact_cp = radix_cache_.find_exact(prompt_ids)) {
            const std::vector<float>* cached_logits = prefix_logit_cache_.find_exact(prompt_ids);
            std::vector<float> disk_logits;
            if (cached_logits == nullptr && disk_cache_.enabled() && !disk_cache_dir_.empty()) {
                if (prefix_logit_cache_.load_from_disk(disk_cache_dir_, disk_cache_fingerprint_,
                                                       prompt_ids, Qwen4A3BShape::kVocabSize, disk_logits)) {
                    prefix_logit_cache_.store(prompt_ids, disk_logits.data(), disk_logits.size());
                    cached_logits = &disk_logits;
                }
            }
            if (cached_logits != nullptr && cached_logits->size() == Qwen4A3BShape::kVocabSize) {
                if (!restore_checkpoint_entry(*exact_cp, err)) return false;
                if (!upload_cached_logits(cached_logits->data())) return false;
                out_cached_tokens = static_cast<uint32_t>(prompt_ids.size());
                radix_cache_.record_hit(out_cached_tokens);
                return true;
            }
        } else if (disk_cache_.enabled() && !disk_cache_dir_.empty() &&
                   disk_cache_.find_longest_prefix_len(prompt_ids, /*allow_exact=*/true) == prompt_ids.size()) {
            std::vector<float> disk_logits;
            if (prefix_logit_cache_.load_from_disk(disk_cache_dir_, disk_cache_fingerprint_,
                                                   prompt_ids, Qwen4A3BShape::kVocabSize, disk_logits)) {
                uint32_t disk_toks = 0u;
                err.clear();
                const uint32_t min_excl = (prompt_ids.size() > 0u) ? static_cast<uint32_t>(prompt_ids.size() - 1u) : 0u;
                if (try_restore_disk_prefix(prompt_ids, /*allow_exact=*/true, min_excl, disk_toks, err) &&
                    disk_toks == prompt_ids.size()) {
                    prefix_logit_cache_.store(prompt_ids, disk_logits.data(), disk_logits.size());
                    if (!upload_cached_logits(disk_logits.data())) return false;
                    out_cached_tokens = disk_toks;
                    radix_cache_.record_hit(out_cached_tokens);
                    return true;
                }
                if (!err.empty()) return false;
            }
        }
    }

    // 3b. O(prompt_len) Radix Tree longest-prefix lookup across RAM and optional persistent NVMe disk cache!
    {
        PrefixCheckpoint* best = radix_cache_.find_longest_prefix(prompt_ids, /*allow_exact=*/false);
        const uint32_t ram_len = best ? static_cast<uint32_t>(best->tokens.size()) : 0u;
        uint32_t disk_toks = 0u;
        err.clear();
        if (try_restore_disk_prefix(prompt_ids, /*allow_exact=*/false, ram_len, disk_toks, err)) {
            out_cached_tokens = disk_toks;
            radix_cache_.record_hit(out_cached_tokens);
            return prefill_tail_with_checkpoints(out_cached_tokens);
        }
        if (!err.empty()) return false;
        if (best) {
            if (!restore_checkpoint_entry(*best, err)) return false;
            out_cached_tokens = static_cast<uint32_t>(best->tokens.size());
            radix_cache_.record_hit(out_cached_tokens);
            return prefill_tail_with_checkpoints(out_cached_tokens);
        }
    }

    // 4. Cold start: reset, infer system boundary if omitted, and prefill into Radix Tree!
    radix_cache_.record_miss();
    if (!reset(err)) return false;
    if (sys_prefix_hint == 0) {
        for (size_t i = 0; i + 1 < prompt_ids.size(); ++i) {
            if (prompt_ids[i] == Qwen4A3BShape::kEosTokenId) {
                sys_prefix_hint = static_cast<uint32_t>(i + 1);
                ckpt_bounds.insert(ckpt_bounds.begin(), sys_prefix_hint);
                break;
            }
        }
    }
    return prefill_tail_with_checkpoints(0);
}

bool Qwen4Engine::encode_images(const std::vector<PreprocessedImage>& images,
                                VisionEmbeddingBatch& out,
                                std::string& err,
                                bool allow_npu) {
    out = VisionEmbeddingBatch{};
    if (images.empty()) return true;
    if (promo_deferred_pos_ < promo_deferred_.size() && !promo_submit_gated(0u, /*all=*/true, err)) return false;
    if (!vision_.is_available()) {
        err = "this checkpoint does not include Qwen4 vision weights";
        return false;
    }

    // Opt-in zero-VRAM Intel NPU path (EXTENSA_NPU_VISION=1): 0 MiB borrowed, 0 expert evictions.
    if (allow_npu && vision_.can_encode_on_npu(images)) {
        std::string nerr;
        if (vision_.encode_images_npu(images, out, nullptr, nerr)) {
            return true;
        }
        std::fprintf(stderr, "[extensa] npu-vision warning (%s); falling back to CUDA GPU vision\n", nerr.c_str());
        out = VisionEmbeddingBatch{};
    }

    const uint64_t slot_bytes = w_->expert_layout.slot_bytes;
    const uint32_t n_slots = active_expert_slots_;
    uint8_t* cache_base = w_->expert_cache_vram.base();
    const uint8_t* host_base = w_->pinned_experts.host_base();

    const uint64_t avail_borrow_bytes = (cache_base != nullptr && host_base != nullptr && n_slots > 64u)
                                            ? (static_cast<uint64_t>(n_slots - 64u) * slot_bytes)
                                            : (256ull << 20);
    const uint64_t usable_act = (avail_borrow_bytes > (180ull << 20)) ? (avail_borrow_bytes - (180ull << 20))
                                                                      : (64ull << 20);
    const uint32_t max_batch_patches =
        static_cast<uint32_t>(std::clamp<uint64_t>(usable_act / 43008ull, 256ull, 16384ull));

    std::vector<uint32_t> img_patches;
    img_patches.reserve(images.size());
    for (const auto& im : images) img_patches.push_back(im.grid.num_patches());
    const auto chunks = plan_vision_gpu_chunks(img_patches, max_batch_patches);

    uint64_t max_chunk_need_bytes = 0ull;
    for (const auto& ch : chunks) {
        max_chunk_need_bytes = std::max(max_chunk_need_bytes, vision_.estimate_workspace_bytes(ch.total_patches));
    }
    const uint32_t n_borrow = static_cast<uint32_t>((max_chunk_need_bytes + slot_bytes - 1ull) / slot_bytes);

    auto run_chunks = [&](uint8_t* borrow_base, uint64_t borrow_bytes) -> bool {
        if (chunks.size() == 1u) {
            return vision_.encode_images(images, out, &blas_, stream_, copy_stream_, borrow_base, borrow_bytes, err);
        }
        out = VisionEmbeddingBatch{};
        out.grids.reserve(images.size());
        for (const auto& ch : chunks) {
            std::vector<PreprocessedImage> sub(
                images.begin() + static_cast<ptrdiff_t>(ch.start),
                images.begin() + static_cast<ptrdiff_t>(ch.start + ch.count));
            VisionEmbeddingBatch sub_out;
            if (!vision_.encode_images(sub, sub_out, &blas_, stream_, copy_stream_, borrow_base, borrow_bytes, err)) {
                return false;
            }
            out.grids.insert(out.grids.end(), sub_out.grids.begin(), sub_out.grids.end());
            out.total_tokens += sub_out.total_tokens;
            out.embeddings_bf16.insert(out.embeddings_bf16.end(),
                                       sub_out.embeddings_bf16.begin(), sub_out.embeddings_bf16.end());
        }
        return true;
    };

    // Drain any in-flight promotions before touching tail expert slots!
    if (!drain_round_promotions(/*blocking=*/true, err)) return false;
    if (!cuda_stream_sync(copy_stream_, err)) return false;
    for (auto& ps : promo_ring_) {
        if (ps.active) {
            if (ps.vram_slot < active_expert_slots_) {
                slot_to_expert_[ps.vram_slot] = static_cast<int32_t>(ps.expert_gid);
                expert_to_slot_[ps.expert_gid] = static_cast<int32_t>(ps.vram_slot);
                heap_push(ps.vram_slot);
                device_expert_map_dirty_ = true;
            }
            ps.active = false;
        }
    }
    if (!cuda_stream_sync(stream_, err)) return false;
    arm_probe_pending_ = false;  // stream_ synced; ev_arm_start_/end_ free for Stage 57 prefill pacing

    if (cache_base != nullptr && host_base != nullptr && n_borrow + 64u <= n_slots) {
        const uint32_t active_slots = n_slots - n_borrow;
        uint8_t* borrow_base = cache_base + static_cast<uint64_t>(active_slots) * slot_bytes;
        const uint64_t borrow_bytes = static_cast<uint64_t>(n_borrow) * slot_bytes;

        const bool ok = run_chunks(borrow_base, borrow_bytes);

        // Always restore borrowed tail expert slots so text-only/decode VRAM expert cache is 100% preserved!
        std::string rerr;
        bool restore_ok = true;
        if (w_->pinned_experts.is_file_backed()) {
            for (uint32_t s = active_slots; s < n_slots; ++s) {
                const int32_t gid = slot_to_expert_[s];
                if (gid >= 0) {
                    w_->pinned_experts.advise_willneed(static_cast<uint64_t>(gid) * slot_bytes,
                                                       slot_bytes);
                }
            }
        }
        for (uint32_t s = active_slots; s < n_slots; ++s) {
            const int32_t gid = slot_to_expert_[s];
            if (gid >= 0) {
                const uint64_t exp_off = static_cast<uint64_t>(gid) * slot_bytes;
                uint8_t* dst_vram = cache_base + static_cast<uint64_t>(s) * slot_bytes;
                if (!w_->pinned_experts.copy_h2d_async(dst_vram, exp_off, slot_bytes, copy_stream_, rerr)) {
                    restore_ok = false;
                    break;
                }
            }
        }
        if (restore_ok) restore_ok = cuda_stream_sync(copy_stream_, rerr);
        if (!ok) return false;
        if (!restore_ok) {
            err = rerr;
            return false;
        }
        return true;
    }

    // Fallback: transient VRAM allocation (e.g. when expert cache is tiny or disabled).
    return run_chunks(nullptr, 0);
}

bool Qwen4Engine::forward_multimodal_batch(const int32_t* token_ids,
                                           uint32_t count,
                                           const uint16_t* vision_embs_bf16,
                                           uint32_t vision_emb_count,
                                           const std::vector<RopePos3D>& full_pos3d,
                                           int32_t rope_delta_after,
                                           bool compute_last_logits,
                                           std::string& err,
                                           CancelCheck cancel,
                                           bool* out_cancelled) {
    if (out_cancelled) *out_cancelled = false;
    if (!ple_anchor_prefetch_wait(err)) return false;
    if (promo_deferred_pos_ < promo_deferred_.size() && !promo_submit_gated(0u, /*all=*/true, err)) return false;
    auto check_cancelled = [&]() -> bool {
        if (cancel.is_cancelled()) {
            if (out_cancelled) *out_cancelled = true;
            err = "cancelled";
            return true;
        }
        return false;
    };
    if (check_cancelled()) return false;
    if (count == 0u) return true;
    if (static_cast<uint64_t>(pos_) + count > static_cast<uint64_t>(max_ctx_)) {
        err = "KV cache context limit (" + std::to_string(max_ctx_) + ") exceeded";
        return false;
    }
    if (full_pos3d.size() < static_cast<size_t>(pos_) + count) {
        err = "full_pos3d shorter than target KV range";
        return false;
    }

    // Upload compact 3D mRoPE table [total_len, 3] (48 KiB for 4K tokens) into a transient VRAM buffer.
    std::vector<int32_t> flat_pos3d(full_pos3d.size() * 3u);
    for (size_t i = 0; i < full_pos3d.size(); ++i) {
        flat_pos3d[i * 3u + 0u] = full_pos3d[i].t;
        flat_pos3d[i * 3u + 1u] = full_pos3d[i].h;
        flat_pos3d[i * 3u + 2u] = full_pos3d[i].w;
    }
    VramArena mrope_arena;
    const uint64_t pos_bytes = static_cast<uint64_t>(flat_pos3d.size()) * sizeof(int32_t);
    if (!mrope_arena.init(align_up(pos_bytes, 256ull), err)) return false;
    auto* d_pos3d = reinterpret_cast<int32_t*>(mrope_arena.base());
    if (!cuda_copy_h2d_async(d_pos3d, flat_pos3d.data(), pos_bytes, stream_, err)) return false;

    // Mark multimodal history BEFORE mutating any KV/GDN state so even a cancelled or failed
    // multimodal prefill can never be parked into the text-only radix_cache_ by a later request.
    has_multimodal_history_ = true;

    if (drafter_) {
        drafter_->add_supplement_tokens(token_ids, count);
    }

    uint32_t vision_cursor = 0;
    uint32_t gpu_prefill_min = 96u;
    if (const char* env_m = std::getenv("EXTENSA_GPU_PREFILL_MIN")) {
        const int v = std::atoi(env_m);
        gpu_prefill_min = (v <= 0) ? 0xFFFFFFFFu : static_cast<uint32_t>(v);
    }

    bool ok = true;
    const bool all_vram_prefill_ok =
        (w_->pinned_experts.host_base() == nullptr &&
         active_expert_slots_ >= Qwen4A3BShape::kTotalExperts + 1024u &&
         free_slot_cursor_ >= Qwen4A3BShape::kTotalExperts);
    if (count >= gpu_prefill_min && (w_->pinned_experts.host_base() != nullptr || all_vram_prefill_ok) && active_expert_slots_ >= 320u) {
        // Phase 13B: Allocate KV pages per chunk inside forward_prefill_gpu() / forward_chunk()!
        const uint32_t max_mega_cap = read_prefill_max_batch_env();
        const float env_cpu_share = read_prefill_cpu_share_env();
        const bool pinned_fp4_tc = !blas_.is_sm61() && w_->pinned_experts.is_pinned() && ops::prefill_fp4_tc_enabled();
        const uint32_t nt = drafter_ ? static_cast<uint32_t>(drafter_->config().target_layer_ids.size()) : 0u;
        const uint32_t dwin = drafter_ ? drafter_->config().sliding_window : 0u;
        uint32_t off = 0;
        while (ok && off < count) {
            if (check_cancelled()) {
                std::string ferr;
                (void) flush_deferred_borrowed_slots(ferr);
                ok = false;
                break;
            }
            const uint32_t rem = count - off;
            const bool hybrid_cpu = (env_cpu_share != 0.0f) && (cpu_pool_.num_threads() > 0u) &&
                                    !(env_cpu_share < 0.0f && pinned_fp4_tc && rem >= 1024u);
            const PrefillMegaBatchPlan plan = compute_prefill_megabatch_plan(
                rem, active_expert_slots_, static_cast<uint32_t>(pos_), w_->config.indexer_budget,
                dwin, nt, hybrid_cpu, max_mega_cap, blas_.is_sm61(), w_->expert_layout.slot_bytes);
            const uint32_t chunk = (plan.mega_batch >= gpu_prefill_min) ? plan.mega_batch : rem;
            const bool is_last = (off + chunk == count);
            const bool next_uses_gpu_pf = (!is_last && (rem - chunk) >= gpu_prefill_min);
            if (plan.mega_batch >= gpu_prefill_min && chunk >= gpu_prefill_min) {
                if (!forward_prefill_gpu(token_ids + off, chunk, is_last && compute_last_logits, err,
                                         cancel, out_cancelled,
                                         vision_embs_bf16, &vision_cursor, vision_emb_count, d_pos3d,
                                         /*defer_restore=*/next_uses_gpu_pf)) {
                    ok = false;
                    break;
                }
            } else {
                uint32_t sub = 0;
                while (sub < chunk) {
                    if (check_cancelled()) { ok = false; break; }
                    const uint32_t c = std::min<uint32_t>(kMaxDecodeChunk, chunk - sub);
                    if (!forward_chunk(token_ids + off + sub, c, is_last && (sub + c == chunk) && compute_last_logits,
                                       err, false, false, nullptr, nullptr, nullptr, 0u, 0u,
                                       vision_embs_bf16, &vision_cursor, vision_emb_count, d_pos3d)) {
                        ok = false;
                        break;
                    }
                    sub += c;
                }
                if (!ok) break;
            }
            off += chunk;
        }
    } else {
        uint32_t off = 0;
        while (off < count) {
            if (check_cancelled()) { ok = false; break; }
            const uint32_t chunk = std::min<uint32_t>(kMaxDecodeChunk, count - off);
            const bool is_last = (off + chunk == count);
            if (!forward_chunk(token_ids + off, chunk, is_last && compute_last_logits, err,
                               false, false, nullptr, nullptr, nullptr, 0u, 0u,
                               vision_embs_bf16, &vision_cursor, vision_emb_count, d_pos3d)) {
                ok = false;
                break;
            }
            off += chunk;
        }
    }

    // Sync before mrope_arena goes out of scope so no kernel reads freed d_pos3d.
    std::string serr;
    if (!cuda_stream_sync(stream_, serr)) {
        if (ok) { err = serr; ok = false; }
    }
    if (!ok) return false;

    if (vision_cursor != vision_emb_count) {
        err = "vision embedding count mismatch: consumed " + std::to_string(vision_cursor) + " of " +
              std::to_string(vision_emb_count);
        return false;
    }
    rope_delta_ = rope_delta_after;
    has_multimodal_history_ = true;
    return true;
}

bool Qwen4Engine::prefill_multimodal_cached(const std::vector<int32_t>& unexpanded_prompt_ids,
                                            const std::vector<RgbImage>& images,
                                            std::vector<int32_t>& out_expanded_ids,
                                            uint32_t& out_cached_tokens,
                                            std::string& err,
                                            uint32_t sys_prefix_hint,
                                            CancelCheck cancel,
                                            bool* out_cancelled) {
    out_cached_tokens = 0;
    if (out_cancelled) *out_cancelled = false;
    if (images.empty()) {
        out_expanded_ids = unexpanded_prompt_ids;
        return prefill_cached(out_expanded_ids, out_cached_tokens, err, sys_prefix_hint, {}, cancel, out_cancelled);
    }
    if (!vision_.is_available()) {
        err = "this checkpoint does not include Qwen4 vision weights";
        return false;
    }

    bool mm_cache_on = true;
    if (const char* env_mm = std::getenv("EXTENSA_MULTIMODAL_CACHE")) {
        if (std::string(env_mm) == "0" || std::string(env_mm) == "false" || std::string(env_mm) == "off") {
            mm_cache_on = false;
        }
    }

    // Compute a deterministic, conversation-length-invariant per-image max_pixels cap.
    // Using initial expert_cache_slots and NOT dividing by images.size() ensures earlier images
    // keep identical grids and 128-bit ImageSpanKeys across 6, 10, 50+ screenshots (preserving
    // both KV prefix cache and per-image RAM vision embedding cache). Both NPU (per-image) and
    // CUDA GPU (chunked in encode_images) bound peak ViT workspace independently of total image count.
    const auto& vcfg = vision_.config();
    const uint64_t ms = vcfg.spatial_merge_size;
    const uint64_t px_per_tok = static_cast<uint64_t>(vcfg.patch_size) * vcfg.patch_size * ms * ms;  // 1024
    const uint32_t init_slots = (w_ != nullptr && w_->expert_cache_slots > 0u)
                                    ? w_->expert_cache_slots
                                    : active_expert_slots_;
    const uint64_t init_avail_vram = (init_slots > 128u)
        ? (static_cast<uint64_t>(init_slots - 64u) * w_->expert_layout.slot_bytes)
        : (256ull << 20);
    uint64_t stable_px_cap = compute_stable_image_max_pixels(vcfg, max_ctx_, init_avail_vram);
    // Cap every image at 1080p of area by default (1920x1080 = 2,073,600 px, aspect kept).
    // A 4K picture ran out of VRAM on an 8 GB GTX 1070 without it. EXTENSA_IMAGE_MAX_PIXELS overrides (0 = no extra cap).
    // Read once per process, so the cap stays conversation-invariant (image span keys / vision cache hits keep working).
    {
        static const uint64_t cap_px = []() {
            const char* ev = std::getenv("EXTENSA_IMAGE_MAX_PIXELS");
            return (ev != nullptr && *ev) ? static_cast<uint64_t>(std::strtoull(ev, nullptr, 10)) : 2073600ull;
        }();
        if (cap_px > 0) stable_px_cap = std::min<uint64_t>(stable_px_cap, std::max<uint64_t>(cap_px, vcfg.min_pixels));
    }

    std::vector<PreprocessedImage> preproc(images.size());
    std::vector<ImageGridTHW> grids(images.size());
    for (size_t i = 0; i < images.size(); ++i) {
        if (!preprocess_image(images[i], vcfg, preproc[i], err, stable_px_cap)) return false;
        grids[i] = preproc[i].grid;
    }

    out_expanded_ids = unexpanded_prompt_ids;
    if (!expand_image_pads(out_expanded_ids, grids, vcfg, err)) return false;
    // Overflow safety fallback (only when a small --ctx genuinely overflows with full-resolution images).
    if (out_expanded_ids.size() >= max_ctx_) {
        const uint64_t ctx_tok_budget =
            std::max<uint64_t>(64ull, (static_cast<uint64_t>(max_ctx_) / 2ull) / images.size());
        const uint64_t fallback_px_cap = std::max<uint64_t>(
            vcfg.min_pixels, std::min<uint64_t>(stable_px_cap, ctx_tok_budget * px_per_tok));
        if (fallback_px_cap < stable_px_cap) {
            for (size_t i = 0; i < images.size(); ++i) {
                if (!preprocess_image(images[i], vcfg, preproc[i], err, fallback_px_cap)) return false;
                grids[i] = preproc[i].grid;
            }
            out_expanded_ids = unexpanded_prompt_ids;
            if (!expand_image_pads(out_expanded_ids, grids, vcfg, err)) return false;
        }
    }
    if (out_expanded_ids.empty() || out_expanded_ids.size() >= max_ctx_) {
        err = "multimodal prompt empty or exceeds context length (" + std::to_string(out_expanded_ids.size()) +
              " >= " + std::to_string(max_ctx_) + ")";
        return false;
    }

    std::vector<RopePos3D> full_pos3d;
    int32_t rope_delta = 0;
    if (!compute_mrope_positions(out_expanded_ids, grids, vcfg, full_pos3d, rope_delta, err)) return false;

    // Build deterministic 128-bit content-addressed spans for every image in `out_expanded_ids`.
    // Hashing post-preprocess `preproc[i]` ensures any resolution/max_px_cap change invalidates cleanly.
    std::vector<ImageSpanKey> cur_spans;
    cur_spans.reserve(images.size());
    {
        size_t scan = 0u;
        for (size_t i = 0; i < images.size(); ++i) {
            const uint32_t cnt = grids[i].merged_tokens(vcfg.spatial_merge_size);
            while (scan < out_expanded_ids.size() && out_expanded_ids[scan] != vcfg.image_token_id) ++scan;
            if (scan + cnt > out_expanded_ids.size()) {
                err = "expanded image token span out of bounds";
                return false;
            }
            FastHash64 h1(0x9E3779B97F4A7C15ull);
            FastHash64 h2(0xD1B54A32D192ED03ull);
            h1.update_pod(grids[i].t);
            h1.update_pod(grids[i].h);
            h1.update_pod(grids[i].w);
            h2.update_pod(grids[i].t);
            h2.update_pod(grids[i].h);
            h2.update_pod(grids[i].w);
            if (!preproc[i].patches.empty()) {
                const size_t pbytes = preproc[i].patches.size() * sizeof(float);
                h1.update(preproc[i].patches.data(), pbytes);
                h2.update(preproc[i].patches.data(), pbytes);
            }
            ImageSpanKey sp;
            sp.start_pos = static_cast<uint32_t>(scan);
            sp.token_count = cnt;
            sp.hash_lo = h1.finish();
            sp.hash_hi = h2.finish();
            cur_spans.push_back(sp);
            scan += cnt;
        }
    }

    size_t first_vision_idx = out_expanded_ids.size();
    for (size_t i = 0; i < out_expanded_ids.size(); ++i) {
        if (out_expanded_ids[i] == vcfg.vision_start_token_id || out_expanded_ids[i] == vcfg.image_token_id) {
            first_vision_idx = i;
            break;
        }
    }

    // 1. Prefix-cache lookup BEFORE touching NPU/GPU vision (skips vision completely for cached images!).
    size_t start_off = 0u;
    if (mm_cache_on && has_multimodal_history_ && !history_tokens_.empty() &&
        history_tokens_.size() < out_expanded_ids.size() &&
        std::equal(history_tokens_.begin(), history_tokens_.end(), out_expanded_ids.begin()) &&
        image_spans_match_prefix(history_image_spans_, cur_spans, history_tokens_.size())) {
        // Direct live multimodal continuation: 0 ms restore, 0 ms vision for cached images!
        start_off = history_tokens_.size();
        out_cached_tokens = static_cast<uint32_t>(start_off);
        radix_cache_.record_hit(out_cached_tokens);
    } else if (!has_multimodal_history_ && !history_tokens_.empty() &&
               history_tokens_.size() <= first_vision_idx &&
               std::equal(history_tokens_.begin(), history_tokens_.end(), out_expanded_ids.begin())) {
        // Direct live pure-text continuation right up to the first image!
        start_off = history_tokens_.size();
        out_cached_tokens = static_cast<uint32_t>(start_off);
        radix_cache_.record_hit(out_cached_tokens);
    } else {
        // Park active live state (text or multimodal) before restoring another prefix.
        if (!has_multimodal_history_ && history_tokens_.size() >= 16u) {
            if (!save_checkpoint_entry(err)) return false;
        } else if (mm_cache_on && has_multimodal_history_ && history_tokens_.size() >= 16u) {
            if (!save_multimodal_checkpoint_entry(err)) return false;
        }

        PrefixCheckpoint* mm_best =
            mm_cache_on ? find_longest_multimodal_checkpoint(out_expanded_ids, cur_spans, /*allow_exact=*/false)
                        : nullptr;
        std::vector<int32_t> text_prefix;
        PrefixCheckpoint* text_best = nullptr;
        if (first_vision_idx > 0u) {
            text_prefix.assign(out_expanded_ids.begin(),
                               out_expanded_ids.begin() + static_cast<ptrdiff_t>(first_vision_idx));
            text_best = radix_cache_.find_longest_prefix(text_prefix, /*allow_exact=*/true);
        }

        const uint32_t mm_len = mm_best ? static_cast<uint32_t>(mm_best->tokens.size()) : 0u;
        const uint32_t text_len = text_best ? static_cast<uint32_t>(text_best->tokens.size()) : 0u;
        const uint32_t best_ram_len = std::max(mm_len, text_len);

        uint32_t disk_toks = 0u;
        err.clear();
        if (!text_prefix.empty() && mm_len < first_vision_idx &&
            try_restore_disk_prefix(text_prefix, /*allow_exact=*/true, best_ram_len, disk_toks, err)) {
            start_off = disk_toks;
            out_cached_tokens = disk_toks;
            radix_cache_.record_hit(out_cached_tokens);
        } else if (!err.empty()) {
            return false;
        } else if (mm_best && mm_len >= text_len) {
            if (!restore_checkpoint_entry(*mm_best, err)) return false;
            start_off = mm_best->tokens.size();
            out_cached_tokens = static_cast<uint32_t>(start_off);
            radix_cache_.record_hit(out_cached_tokens);
        } else if (text_best) {
            if (!restore_checkpoint_entry(*text_best, err)) return false;
            start_off = text_best->tokens.size();
            out_cached_tokens = static_cast<uint32_t>(start_off);
            radix_cache_.record_hit(out_cached_tokens);
        } else {
            radix_cache_.record_miss();
            if (!reset(err)) return false;
            if (sys_prefix_hint >= 8u && sys_prefix_hint < first_vision_idx) {
                if (!forward_batch(out_expanded_ids.data(), sys_prefix_hint, /*compute_last_logits=*/false,
                                   err, cancel, out_cancelled)) {
                    return false;
                }
                if (!save_checkpoint_entry(err)) return false;
                start_off = sys_prefix_hint;
            }
        }
    }

    // 2. Identify only the images strictly at/after `start_off`, and check RAM embedding LRU cache!
    std::vector<size_t> needed_indices;
    std::vector<size_t> miss_indices;
    std::vector<const VisionEmbCacheEntry*> cached_emb_ptrs(images.size(), nullptr);
    uint32_t needed_vision_tokens = 0u;
    for (size_t i = 0; i < cur_spans.size(); ++i) {
        if (cur_spans[i].start_pos < start_off) continue;
        needed_indices.push_back(i);
        needed_vision_tokens += cur_spans[i].token_count;
        const VisionEmbCacheEntry* hit = nullptr;
        if (mm_cache_on) {
            for (auto& e : vision_emb_cache_) {
                if (e.grid.t == grids[i].t && e.grid.h == grids[i].h && e.grid.w == grids[i].w &&
                    e.hash_lo == cur_spans[i].hash_lo && e.hash_hi == cur_spans[i].hash_hi &&
                    e.token_count == cur_spans[i].token_count) {
                    e.last_used_seq = ++vision_emb_lru_seq_;
                    hit = &e;
                    break;
                }
            }
        }
        if (hit) {
            cached_emb_ptrs[i] = hit;
        } else {
            miss_indices.push_back(i);
        }
    }

    std::vector<PreprocessedImage> miss_preproc;
    miss_preproc.reserve(miss_indices.size());
    for (size_t idx : miss_indices) miss_preproc.push_back(preproc[idx]);

    // Launch async Intel NPU Vision ONLY for uncached images (0 ms when all images are already cached!).
    const bool launch_npu_async = !miss_preproc.empty() && vision_.can_encode_on_npu(miss_preproc);
    VisionEmbeddingBatch miss_vbatch;
    NpuVisionStats npu_stats{};
    std::string npu_err;
    const auto tv0 = std::chrono::steady_clock::now();
    struct NpuAsyncGuard {
        std::future<bool> fut;
        ~NpuAsyncGuard() {
            if (fut.valid()) fut.wait();
        }
    } npu_async;
    if (launch_npu_async) {
        npu_async.fut = std::async(std::launch::async, [&]() {
            return vision_.encode_images_npu(miss_preproc, miss_vbatch, &npu_stats, npu_err);
        });
    }

    // 3. Prefill any remaining pure-text prefix before `first_vision_idx` (overlapping async NPU when active)
    // and checkpoint at `first_vision_idx` so pre-image conversation history is NEVER lost on thinking switches!
    if (first_vision_idx > start_off) {
        const size_t text_rem = first_vision_idx - start_off;
        if (!forward_batch(out_expanded_ids.data() + start_off, static_cast<uint32_t>(text_rem),
                           /*compute_last_logits=*/false, err, cancel, out_cancelled)) {
            return false;
        }
        start_off = first_vision_idx;
        if (first_vision_idx >= 32u) {
            if (!save_checkpoint_entry(err)) return false;
        }
    }

    // 4. Finish vision encoding for any uncached images and store them in the per-image RAM LRU cache.
    if (!miss_preproc.empty()) {
        if (launch_npu_async) {
            const auto tw0 = std::chrono::steady_clock::now();
            const bool npu_ok = npu_async.fut.get();
            const double wait_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
            if (npu_ok) {
                const double tv_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tv0).count();
                const char* cache_tag = npu_stats.cache_hit_mem
                                            ? "mem"
                                            : (npu_stats.cache_hit_disk ? "blob" : "compiled");
                std::fprintf(stderr,
                             "[extensa] vision: %zu/%zu image(s), %u vision tokens encoded on NPU (%s, bucket=%u, %s) "
                             "in %.2fs (infer=%.0fms, wait=%.0fms, 0 MiB VRAM)\n",
                             miss_preproc.size(), images.size(), miss_vbatch.total_tokens,
                             (npu_stats.precision == NpuVisionPrecision::FP16) ? "fp16" : "w8a16",
                             npu_stats.last_bucket, cache_tag, tv_sec, npu_stats.infer_ms, wait_ms);
            } else {
                std::fprintf(stderr, "[extensa] npu-vision fallback (%s); encoding on CUDA GPU\n", npu_err.c_str());
                const auto tg0 = std::chrono::steady_clock::now();
                if (!encode_images(miss_preproc, miss_vbatch, err, /*allow_npu=*/false)) return false;
                const double tg_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tg0).count();
                std::fprintf(stderr, "[extensa] vision: %zu/%zu image(s), %u vision tokens encoded on GPU in %.2fs\n",
                             miss_preproc.size(), images.size(), miss_vbatch.total_tokens, tg_sec);
            }
        } else {
            const auto tg0 = std::chrono::steady_clock::now();
            if (!encode_images(miss_preproc, miss_vbatch, err, /*allow_npu=*/false)) return false;
            const double tg_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tg0).count();
            std::fprintf(stderr, "[extensa] vision: %zu/%zu image(s), %u vision tokens encoded on GPU in %.2fs\n",
                         miss_preproc.size(), images.size(), miss_vbatch.total_tokens, tg_sec);
        }

        const size_t hidden = Qwen4A3BShape::kHiddenSize;
        size_t expected_miss_tokens = 0u;
        for (size_t idx : miss_indices) expected_miss_tokens += cur_spans[idx].token_count;
        if (expected_miss_tokens * hidden > miss_vbatch.embeddings_bf16.size()) {
            err = "encoded vision batch smaller than expected image tokens";
            return false;
        }
    } else if (!needed_indices.empty()) {
        std::fprintf(stderr,
                     "[extensa] vision: 0/%zu image(s) encoded (%zu needed served from RAM embedding cache, 0 ms)\n",
                     images.size(), needed_indices.size());
    }

    // 5. Assemble contiguous vision embeddings BEFORE mutating `vision_emb_cache_` so LRU eviction
    // during insertion can never invalidate a cached entry needed by the current request.
    std::vector<uint16_t> needed_embs_bf16;
    if (needed_vision_tokens > 0u) {
        const size_t hidden = Qwen4A3BShape::kHiddenSize;
        needed_embs_bf16.reserve(static_cast<size_t>(needed_vision_tokens) * hidden);
        size_t miss_tok_off = 0u;
        size_t miss_cursor = 0u;
        for (size_t idx : needed_indices) {
            const uint32_t cnt = cur_spans[idx].token_count;
            const bool was_miss = (miss_cursor < miss_indices.size() && miss_indices[miss_cursor] == idx);
            if (was_miss) {
                needed_embs_bf16.insert(
                    needed_embs_bf16.end(),
                    miss_vbatch.embeddings_bf16.begin() + static_cast<ptrdiff_t>(miss_tok_off * hidden),
                    miss_vbatch.embeddings_bf16.begin() + static_cast<ptrdiff_t>((miss_tok_off + cnt) * hidden));
                miss_tok_off += cnt;
                ++miss_cursor;
            } else {
                const VisionEmbCacheEntry* hit = cached_emb_ptrs[idx];
                if (!hit) {
                    err = "vision embedding cache entry missing during assembly";
                    return false;
                }
                needed_embs_bf16.insert(needed_embs_bf16.end(),
                                        hit->embeddings_bf16.begin(), hit->embeddings_bf16.end());
            }
        }
    }

    // 6. Populate per-image RAM embedding LRU cache (bounded by both entry count and byte budget).
    if (mm_cache_on && !miss_indices.empty()) {
        const size_t hidden = Qwen4A3BShape::kHiddenSize;
        auto current_cache_bytes = [&]() -> uint64_t {
            uint64_t total = 0ull;
            for (const auto& e : vision_emb_cache_) {
                total += static_cast<uint64_t>(e.embeddings_bf16.size()) * sizeof(uint16_t);
            }
            return total;
        };
        size_t tok_off = 0u;
        for (size_t mi = 0; mi < miss_indices.size(); ++mi) {
            const size_t idx = miss_indices[mi];
            const uint32_t cnt = cur_spans[idx].token_count;
            const uint64_t entry_bytes = static_cast<uint64_t>(cnt) * hidden * sizeof(uint16_t);
            bool already_cached = false;
            for (auto& e : vision_emb_cache_) {
                if (e.grid.t == grids[idx].t && e.grid.h == grids[idx].h && e.grid.w == grids[idx].w &&
                    e.hash_lo == cur_spans[idx].hash_lo && e.hash_hi == cur_spans[idx].hash_hi &&
                    e.token_count == cnt) {
                    e.last_used_seq = ++vision_emb_lru_seq_;
                    already_cached = true;
                    break;
                }
            }
            if (!already_cached && entry_bytes <= kMaxVisionEmbCacheBytes) {
                while (!vision_emb_cache_.empty() &&
                       (vision_emb_cache_.size() >= kMaxVisionEmbCacheEntries ||
                        current_cache_bytes() + entry_bytes > kMaxVisionEmbCacheBytes)) {
                    auto oldest = std::min_element(
                        vision_emb_cache_.begin(), vision_emb_cache_.end(),
                        [](const VisionEmbCacheEntry& a, const VisionEmbCacheEntry& b) {
                            return a.last_used_seq < b.last_used_seq;
                        });
                    vision_emb_cache_.erase(oldest);
                }
                VisionEmbCacheEntry entry;
                entry.grid = grids[idx];
                entry.hash_lo = cur_spans[idx].hash_lo;
                entry.hash_hi = cur_spans[idx].hash_hi;
                entry.token_count = cnt;
                entry.last_used_seq = ++vision_emb_lru_seq_;
                entry.embeddings_bf16.assign(
                    miss_vbatch.embeddings_bf16.begin() + static_cast<ptrdiff_t>(tok_off * hidden),
                    miss_vbatch.embeddings_bf16.begin() + static_cast<ptrdiff_t>((tok_off + cnt) * hidden));
                vision_emb_cache_.push_back(std::move(entry));
            }
            tok_off += cnt;
        }
    }

    const uint32_t rem = static_cast<uint32_t>(out_expanded_ids.size() - start_off);
    if (!forward_multimodal_batch(out_expanded_ids.data() + start_off, rem,
                                  needed_embs_bf16.empty() ? nullptr : needed_embs_bf16.data(),
                                  needed_vision_tokens, full_pos3d, rope_delta,
                                  /*compute_last_logits=*/true, err, cancel, out_cancelled)) {
        return false;
    }

    history_image_spans_ = std::move(cur_spans);
    if (mm_cache_on && (!needed_indices.empty() || rem >= 1024u)) {
        if (!save_multimodal_checkpoint_entry(err)) return false;
    }
    return true;
}


}  // namespace extensa::models::qwen4_moe
